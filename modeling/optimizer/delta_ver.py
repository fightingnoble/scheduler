from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Mapping

import pyro
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .ops import (allocate_hard, allocate_relaxed, predict_completion_duration,
                  update_finish_time, update_remaining)
from .scheduler_base import SchedulerBase


_ASSIGN_MODES = ("soft", "det_st", "gumbel_st")
_PARAM_MODES = ("e_only", "cap_only", "cap_e", "joint")
_OBJECTIVES = ("tardiness", "cvar", "workload_debt")


def _metric_key(m: Mapping) -> tuple[float, float, float, float]:
    return (m["miss_rate"], m["mean_tardiness"], m["p99"], m["worst"])


def _assignment_matrix(assign_logits: Tensor, temp_s: float, assign_mode: str) -> Tensor:
    """Return soft assignments or one-hot assignments with relaxed gradients."""
    if assign_mode == "gumbel_st":
        return pyro.distributions.RelaxedOneHotCategoricalStraightThrough(
            temperature=assign_logits.new_tensor(temp_s), logits=assign_logits).rsample()
    s_soft = F.softmax(assign_logits / temp_s, dim=-1)
    if assign_mode == "soft":
        return s_soft
    if assign_mode == "det_st":
        s_hard = F.one_hot(s_soft.argmax(-1), s_soft.shape[-1]).to(s_soft.dtype)
        return s_hard - s_soft.detach() + s_soft
    raise ValueError(f"Unknown assignment mode: {assign_mode}")


@torch.no_grad()
def legalize_partition(assign_probs: Tensor, cap_cont: Tensor, total_cores: int,
                       min_cores: int = 1) -> tuple[list[int], list[int]]:
    """Compact occupied bins and apportion the residual budget by largest remainder."""
    hard = assign_probs.argmax(-1).tolist()
    occupied = sorted(set(hard))
    count = len(occupied)
    if not count or count > total_cores:
        raise ValueError("Need at least one operator and one core per occupied bin")
    remap = {p: i for i, p in enumerate(occupied)}
    hard = [remap[p] for p in hard]
    if count == 1:
        return hard, [total_cores]
    if min_cores < 1 or count * min_cores > total_cores:
        min_cores = 1
    return hard, _apportion_caps(cap_cont[occupied], total_cores, min_cores)


def _apportion_caps(weights: Tensor, total_cores: int, min_cores: int = 1) -> list[int]:
    budget = total_cores - len(weights) * min_cores
    weights = weights.double().clamp_min(0)
    if not weights.sum():
        weights = torch.ones_like(weights)
    quota = budget * weights / weights.sum()
    whole = quota.floor().long()
    order = (quota - whole).argsort(descending=True, stable=True)
    whole[order[:budget - int(whole.sum())]] += 1
    return (whole + min_cores).tolist()


def tardiness_loss(sink_latencies: Tensor, sink_deadlines: Tensor, beta: float = 0.5,
                   mean_weight: float = 0.05, normalize: bool = True) -> Tensor:
    """Expected sum over sinks. beta is in the same time units as latency."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    costs = beta * F.softplus((sink_latencies - sink_deadlines) / beta) + mean_weight * sink_latencies
    if normalize:
        costs = costs / sink_deadlines.clamp_min(torch.finfo(costs.dtype).eps)
    return costs.sum(-1).mean()


def cvar_loss(sink_latencies: Tensor, sink_deadlines: Tensor, eta: float = 0.95,
              nu: Tensor | None = None) -> Tensor:
    """CVaR of worst signed lateness, with trainable threshold or sample quantile."""
    if not 0 <= eta < 1:
        raise ValueError("eta must lie in [0, 1)")
    worst = (sink_latencies - sink_deadlines).amax(-1)
    if nu is None:
        nu = torch.quantile(worst.detach(), eta)
    return nu + (worst - nu).relu().mean() / (1 - eta)


def workload_debt_loss(remaining: Tensor, activated: Tensor, workload: Tensor) -> Tensor:
    """Future optim.tex ablation, using per-task snapshots at each deadline."""
    return torch.where(activated, remaining, workload).sum(-1).mean()


class SchedulingBayesNet(SchedulerBase):
    """One unfolded DAG, direct sensor completion, fixed ideal compute partitions."""

    _ids = itertools.count()

    def __init__(self, graph, M: int | None = None, cap_map: Mapping | None = None,
                 time_scale: float = 1., dtype: torch.dtype = torch.float64,
                 mode: str = "per_task", tau: float = 0.15, T_hp: float | None = None,
                 e_max_mode: str = "ddl", task_partition: Mapping[str, int] | None = None,
                 swt_lat_per_core: float = 0., guided_spec: Mapping | None = None):
        super().__init__(graph, M, cap_map, time_scale, dtype, T_hp=T_hp, e_max_mode=e_max_mode,
                         task_partition=task_partition, swt_lat_per_core=swt_lat_per_core,
                         guided_spec=guided_spec)
        self.tau = tau
        self._init_params(mode)

    def _init_params(self, mode: str) -> None:
        if mode not in ("per_task", "scale"):
            raise ValueError("mode must be per_task or scale")
        self.mode = mode
        # Start slightly inside the bounds to avoid saturating the sigmoid.
        span = self.e_max - self.e_min
        fraction = (self.e_init - self.e_min) / torch.where(span > 0, span, 1.)
        if mode == "scale":
            fraction = fraction[span > 0].mean() if (span > 0).any() else span.new_tensor(0.5)
        self.u = nn.Parameter(torch.logit(fraction.clamp(0.02, 0.98)))
        self._param_name = f"scheduler_{next(self._ids)}.u"

    def decode_parameters(self, u: Tensor | None = None) -> Tensor:
        """Relative sub-deadlines, with an optional common window fraction."""
        return self.e_min + (self.e_max - self.e_min) * (self.u if u is None else u).sigmoid()

    def _deadlines(self, e_params: Tensor | Mapping | None) -> Tensor:
        if e_params is None:
            return self.decode_parameters()
        if isinstance(e_params, Mapping):
            return torch.stack([torch.as_tensor(e_params.get(n, self.e_init[i]), dtype=self.dtype)
                                for i, n in enumerate(self.op_nodes)])
        return torch.as_tensor(e_params, dtype=self.dtype)

    def rollout(self, inputs: Mapping[str, Tensor], e_params: Tensor | Mapping | None = None,
                relaxed: bool = False) -> dict[str, Tensor]:
        """Batched event clocks. Only allocated jobs make progress.

        Sensors have no queue here. Their absolute finish times and operator
        ERTs are timers. Zero-work chains close at the same event timestamp.
        """
        s = self.num_src
        src = inputs["src_finish"][:, :s].to(self.dtype)
        work = inputs["op_workload"][:, s:].to(self.dtype)
        release = self.op_offsets + self.ert
        deadlines = self.op_offsets + self._deadlines(e_params)
        timers = torch.cat((src, self.src_offsets.expand_as(src), release.expand_as(work)), -1)
        t = timers.amin(-1, keepdim=True)
        finish = torch.full_like(work, torch.inf)
        done = torch.zeros_like(work, dtype=torch.bool)

        # Priority is local to allocation. Scatter back before updating DAG state.
        groups = []
        for cap, ids in self.partitions:
            order = ids[deadlines[ids].argsort(stable=True)]
            groups.append((cap, order))

        for _ in range(2 * self.num_tasks + 1):
            while True:
                completed = torch.cat((src <= t, done), -1).to(self.dtype)
                ready = completed @ self.adj_mat[s:].T == self.in_degree[s:]
                active = ready & (release <= t) & ~done
                instant = active & (work <= 0)
                if not instant.any():
                    break
                finish = update_finish_time(finish, instant, t)
                done = done | instant
            if done.all():
                break

            q = torch.zeros_like(work)
            for cap, order in groups:
                # Avoid building a batch x all-tasks x cores sigmoid tensor.
                ids = order[active[:, order].any(0)]
                if not ids.numel():
                    continue
                args = (work[:, ids], t, deadlines[ids], cap)
                if relaxed:
                    allocation = allocate_relaxed(*args, tau=self.tau, active_mask=active[:, ids])
                else:
                    allocation = allocate_hard(*args, active_mask=active[:, ids])
                q = q.index_copy(1, ids, allocation)

            durations = predict_completion_duration(work, q)
            dt = durations.amin(-1, keepdim=True)
            timer = timers.masked_fill(timers <= t, torch.inf).amin(-1, keepdim=True)
            # A finished row stays frozen while longer samples continue.
            frozen = done.all(-1, keepdim=True)
            next_t = torch.where(frozen, t, torch.minimum(t + dt, timer))
            if (~torch.isfinite(next_t) | ((next_t <= t) & ~frozen)).any():
                raise RuntimeError("No advancing event for unfinished jobs")
            newly = (durations == dt) & (t + dt <= timer) & ~frozen
            finish = update_finish_time(finish, newly, next_t)
            done = done | newly
            work = update_remaining(work, q, next_t - t).masked_fill(done, 0.)
            t = next_t
        else:
            raise RuntimeError("Exceeded the DAG release and completion event bound")

        times = torch.cat((src, finish), -1)
        sinks = torch.stack([times[:, preds].amax(-1) for preds in self.sink_preds], -1)
        return {"finish_times": times, "sink_latencies": sinks - self.sink_offsets}

    def rollout_multi_hp(self, inputs_seq, e_params=None, n_warm_up: int = 1,
                         num_hp_eval: int = 2, n_drain: int = 1, relaxed: bool = False,
                         collect_deadline_snapshots: bool = False,
                         snapshot_deadlines: Tensor | Mapping | None = None,
                         cap_override: Tensor | None = None, assign_probs: Tensor | None = None,
                         use_swt_lat: bool = False, swt_lat_per_core: float | None = None) -> dict[str, Tensor]:
        """Share EDF partitions across periods and stop when the evaluation window finishes.

        Switching overrides here and in train_multi_hp use the scheduler's scaled time units.
        """
        if n_warm_up < 0 or num_hp_eval < 1 or n_drain < 0:
            raise ValueError("Expected nonnegative warm-up and drain and at least one evaluation HP")
        eval_start, eval_end = n_warm_up, n_warm_up + num_hp_eval
        K = eval_end + n_drain
        if len(inputs_seq) != K:
            raise ValueError(f"Expected {K} hyperperiod inputs")
        B = inputs_seq[0]["src_finish"].shape[0]
        if any(inputs[key].shape[0] != B for inputs in inputs_seq
               for key in ("src_finish", "op_workload")):
            raise ValueError("All hyperperiod inputs must share a batch size")

        s, m = self.num_src, self.num_mids
        rel_e = self._deadlines(e_params)
        hp_start = torch.arange(K, dtype=self.dtype) * self.T_hp
        src = torch.stack([x["src_finish"][:, :s] for x in inputs_seq], 1).to(self.dtype)
        work = torch.stack([x["op_workload"][:, s:] for x in inputs_seq], 1).to(self.dtype)
        src_abs = src + hp_start[None, :, None]
        src_off_abs = hp_start[:, None] + self.src_offsets[None, :]
        op_start = hp_start[:, None] + self.op_offsets[None, :]
        release = op_start + self.ert[None, :]
        deadlines_flat = (op_start + rel_e[None, :]).flatten()
        all_timers = torch.cat((src_abs, src_off_abs.expand_as(src), release.expand_as(work)), -1).flatten(1)
        t = all_timers.amin(-1).view(B, 1, 1)
        finish = torch.full_like(work, torch.inf)
        done = torch.zeros_like(work, dtype=torch.bool)

        if collect_deadline_snapshots:
            snap_rel = self.e_init if snapshot_deadlines is None else self._deadlines(snapshot_deadlines)
            snap_d = op_start + snap_rel[None, :]
            snap_timers = snap_d[eval_start:eval_end].reshape(1, -1)
            orig_work = work
            snap_remaining = torch.zeros_like(work)
            snap_activated = torch.zeros_like(done)
            snap_captured = torch.zeros_like(done)

        # Stable EDF ties follow period, then topological operator index.
        caps = self.partition_caps if cap_override is None else cap_override
        P = len(caps)
        if assign_probs is not None and assign_probs.shape != (m, P):
            raise ValueError("Expected an assignment matrix of shape [num_mids, num_bins]")
        if assign_probs is None and P != len(self.partitions):
            raise ValueError("Expected one capacity per partition")
        joint = relaxed and assign_probs is not None
        per_core = self.swt_lat_per_core if swt_lat_per_core is None else swt_lat_per_core
        switching = use_swt_lat and per_core > 0
        if switching:
            realloc_rem = work.new_zeros(B, P)
            prev_active = torch.zeros_like(done.flatten(1))
            if not relaxed:
                prev_q = torch.zeros_like(work.flatten(1))

        groups = []
        hp_base = torch.arange(K)[:, None] * m
        if joint:
            caps = torch.as_tensor(caps, dtype=self.dtype)
            order_all = deadlines_flat.argsort(stable=True)
        else:
            if assign_probs is None:
                parts = [ids for _, ids in self.partitions]
            else:
                hard = assign_probs.argmax(-1)
                parts = [(hard == p).nonzero(as_tuple=True)[0] for p in range(P)]
            for cap, part_ids in zip(caps, parts):
                flat_ids = (hp_base + part_ids.sort().values).flatten()
                order = flat_ids[deadlines_flat[flat_ids].argsort(stable=True)]
                groups.append((cap if relaxed else int(cap), order))
            if switching and not relaxed:
                bin_ids = self._fixed_assignment() if assign_probs is None else hard
                job_bins = bin_ids.repeat(K)

        adj_op, in_deg_op = self.adj_mat[s:], self.in_degree[s:]
        first_release = release.amin(-1) if m else hp_start
        event_bound = K * (3 * self.num_tasks + (m if collect_deadline_snapshots else 0)) + 1
        if switching:
            # Each arrival can start at most one switch per bin, plus hard starvation releases.
            event_bound += K * m * (P if joint else 2)
        for _ in range(event_bound):
            t_flat = t.squeeze(-1)
            hp_alive = (first_release[None, :] <= t_flat) & ~done.all(-1)
            hp_ids = hp_alive.any(0).nonzero(as_tuple=False).squeeze(-1)
            active = torch.zeros_like(done)
            if hp_ids.numel():
                # Dependencies are local to each HP, even when allocations compete globally.
                src_done = src_abs[:, hp_ids] <= t
                released = (release[hp_ids] <= t) & hp_alive[:, hp_ids, None]
                while True:
                    local_done = done[:, hp_ids]
                    completed = torch.cat((src_done, local_done), -1).to(self.dtype)
                    ready = completed @ adj_op.T == in_deg_op
                    local_active = ready & released & ~local_done
                    instant = local_active & (work[:, hp_ids] <= 0)
                    if not instant.any():
                        active = active.index_copy(1, hp_ids, local_active)
                        break
                    local_finish = update_finish_time(finish[:, hp_ids], instant, t)
                    finish = finish.index_copy(1, hp_ids, local_finish)
                    done = done.index_copy(1, hp_ids, local_done | instant)

            if collect_deadline_snapshots:
                snap_hit = (snap_d[None, :, :] <= t) & ~snap_captured
                snap_remaining = torch.where(snap_hit, work.masked_fill(done, 0.), snap_remaining)
                snap_activated = torch.where(snap_hit, done | active, snap_activated)
                snap_captured = snap_captured | snap_hit

            frozen = done[:, eval_start:eval_end, :].flatten(1).all(-1).view(B, 1, 1)
            if frozen.all():
                break

            work_flat, active_flat = work.flatten(1), active.flatten(1)
            q_flat = torch.zeros_like(work_flat)
            if switching:
                newly_active = active_flat & ~prev_active & ~frozen.squeeze(-1)
                if newly_active.any():
                    times_all = torch.cat((src_abs, finish), -1)
                    pred_t = times_all[:, :, None, :].masked_fill(
                        adj_op[None, None, :, :] == 0, -torch.inf).amax(-1)
                    pred_t = torch.where(in_deg_op[None, None, :] == 0,
                                         hp_start[None, :, None].expand_as(pred_t), pred_t)
                    # Match approach_sim (policy="reserv"): on-time ert releases do not trigger "R".
                    arrivals = newly_active & (
                        pred_t.flatten(1) >= release.flatten()[None, :] - 1e-12 * self.time_scale)
                else:
                    arrivals = newly_active
                prev_active = active_flat
            if joint:
                # Share the EDF order and staircase across bins: [batch, bin, active job].
                ids = order_all[active_flat[:, order_all].any(0)]
                if ids.numel():
                    weights = assign_probs[ids % m].T
                    if switching:
                        # Keep the exact union. Multiple certain arrivals saturate it.
                        trigger = 1 - (1 - weights * arrivals[:, None, ids]).prod(-1)
                        realloc_rem = realloc_rem + trigger * (per_core * caps)
                    local_t = t_flat + realloc_rem if switching else t_flat
                    mask = active_flat[:, None, ids]
                    if switching:
                        mask = mask & (local_t <= t_flat).unsqueeze(-1)
                    allocation = allocate_relaxed(
                        work_flat[:, None, ids], local_t.unsqueeze(-1),
                        deadlines_flat[ids], caps, tau=self.tau, active_mask=mask,
                        max_cap=self.M, weights=weights)
                    q_flat = q_flat.index_copy(1, ids, allocation.sum(1))
            elif switching:
                delays = list(realloc_rem.unbind(1))
            for p, (cap, order) in enumerate(groups):
                ids = order[active_flat[:, order].any(0)]
                if not ids.numel():
                    continue
                mask = active_flat[:, ids]
                local_t = t_flat
                if switching:
                    new = arrivals[:, ids]
                    trigger = new.any(-1)
                    if not relaxed:
                        # Completed jobs release their cores before the EDF preemption test.
                        running = prev_q[:, ids] * mask
                        idle = running.sum(-1) < cap
                        ddl = deadlines_flat[ids].expand_as(running)
                        preempt = (ddl.masked_fill(~new, torch.inf).amin(-1) <
                                   ddl.masked_fill(running == 0, -torch.inf).amax(-1))
                        freed = ((prev_q[:, order] > 0) & ~active_flat[:, order]).any(-1)
                        waiting = (mask & ~new & (running == 0)).any(-1)
                        trigger = (trigger & (idle | preempt)) | (idle & freed & waiting)
                        trigger = trigger & (delays[p] <= 0)
                    delays[p] = delays[p] + trigger.to(self.dtype) * (per_core * cap)
                    # At unblock the clock has already consumed the switching slack.
                    local_t = t_flat + delays[p][:, None]
                    if relaxed:
                        mask = mask & (local_t <= t_flat)
                args = (work_flat[:, ids], local_t, deadlines_flat[ids], cap)
                if relaxed:
                    allocation = allocate_relaxed(*args, tau=self.tau, active_mask=mask,
                                                  max_cap=self.M if cap_override is not None else None)
                else:
                    allocation = allocate_hard(*args, active_mask=mask)
                q_flat = q_flat.index_copy(1, ids, allocation)

            if switching:
                if not joint:
                    realloc_rem = torch.stack(delays, 1)
                switch_end = t_flat + realloc_rem
                if not relaxed:
                    # Keep the planned reservations for EDF, but block actual service.
                    prev_q = q_flat
                    q_flat = q_flat.masked_fill(switch_end[:, job_bins] > t_flat, 0.)
                switch_timer = switch_end.masked_fill(switch_end <= t_flat, torch.inf).amin(1)
            durations = predict_completion_duration(work_flat, q_flat).view(B, K, m)
            sub_ulp = torch.isfinite(durations) & ((t + durations) <= t) & ~frozen
            if sub_ulp.any():
                # Remaining work below half a timestamp ULP completes at the current event.
                finish = update_finish_time(finish, sub_ulp, t)
                done = done | sub_ulp
                work = work.masked_fill(done, 0.)
                continue
            dt = durations.flatten(1).amin(-1).view(B, 1, 1)
            timer = all_timers.masked_fill(all_timers <= t_flat, torch.inf).amin(-1).view(B, 1, 1)
            if switching:
                timer = torch.minimum(timer, switch_timer.view(B, 1, 1))
            if collect_deadline_snapshots:
                snap_timer = snap_timers.masked_fill(snap_timers <= t_flat, torch.inf).amin(-1)
                timer = torch.minimum(timer, snap_timer.view(B, 1, 1))
            next_t = torch.where(frozen, t, torch.minimum(t + dt, timer))
            if (~torch.isfinite(next_t) | ((next_t <= t) & ~frozen)).any():
                raise RuntimeError("No advancing event for unfinished jobs")
            newly = (durations == dt) & (t + dt <= timer) & ~frozen
            finish = update_finish_time(finish, newly, next_t)
            done = done | newly
            work = update_remaining(work, q_flat.view_as(work), next_t - t).masked_fill(done, 0.)
            if switching:
                realloc_rem = (switch_end - next_t.squeeze(-1)).clamp_min(0)
            t = next_t
        else:
            raise RuntimeError("Exceeded the DAG release and completion event bound")

        times = torch.cat((src_abs, finish), -1)
        sinks = torch.stack([times[:, :, preds].amax(-1) for preds in self.sink_preds], -1)
        sink_latencies = sinks - (hp_start[None, :, None] + self.sink_offsets[None, None, :])
        result = {"finish_times": times, "sink_latencies": sink_latencies,
                  "eval_sink_latencies": sink_latencies[:, eval_start:eval_end, :]}
        if collect_deadline_snapshots:
            # Uncaptured jobs that finished early retain zero remaining work.
            snap_activated = snap_activated | (~snap_captured & done)
            result["deadline_snapshots"] = {
                "remaining": snap_remaining[:, eval_start:eval_end, :],
                "activated": snap_activated[:, eval_start:eval_end, :],
                "workload": orig_work[:, eval_start:eval_end, :],
                "deadlines": snap_d[eval_start:eval_end, :],
            }
        return result

    def model(self, inputs=None, e_params=None, relaxed: bool = True) -> dict[str, Tensor]:
        if e_params is None:
            e_params = self.decode_parameters(pyro.param(self._param_name, self.u))
        if inputs is None:
            inputs = self.sample_inputs(use_pyro=True)
        result = self.rollout(inputs, e_params, relaxed)
        for name, value in result.items():
            pyro.deterministic(name, value)
        return result

    def loss(self, sink_latencies: Tensor, beta: float = 0.5, mean_weight: float = 0.05,
             cvar_weight: float = 0., cvar_eta: float = 0.95, nu: Tensor | None = None) -> Tensor:
        value = tardiness_loss(sink_latencies, self.sink_deadlines, beta, mean_weight)
        if cvar_weight:
            value = value + cvar_weight * cvar_loss(sink_latencies, self.sink_deadlines, cvar_eta, nu)
        return value

    @torch.no_grad()
    def hard_metrics(self, inputs: Mapping[str, Tensor], e_params: Tensor | Mapping) -> dict:
        latency = self.rollout(inputs, e_params, relaxed=False)["sink_latencies"]
        late = latency - self.sink_deadlines
        return {"mean": latency.mean().item(),
                "p95": torch.quantile(latency, 0.95, interpolation="higher").item(),
                "p99": torch.quantile(latency, 0.99, interpolation="higher").item(),
                "worst": latency.max().item(),
                "miss_rate": (late > 0).to(self.dtype).mean().item(),
                "mean_tardiness": late.relu().mean().item()}

    def train(self, num_epochs: int = 150, lr: float = 0.1, batch_size: int = 16, seed: int = 0,
              mode: str = "per_task", cvar_weight: float = 0., cvar_eta: float = 0.95,
              beta: float = 0.5, mean_weight: float = 0.05, tau: float = 0.15,
              exact_inputs: Mapping[str, Tensor] | None = None, verbose: bool = False) -> dict:
        """Optimize relaxed risk. Pair hard evaluations on one fixed sample batch."""
        self._init_params(mode)
        self.tau = tau
        validation = exact_inputs if exact_inputs is not None else self.sample_inputs(batch_size, seed)
        before = self.hard_metrics(validation, self.e_init)
        params = [self.u]
        nu = None
        if cvar_weight > 0:
            nu = nn.Parameter(self.e_init.new_zeros(()))
            params.append(nu)
        optimizer = torch.optim.Adam(params, lr=lr)
        history = []
        for epoch in range(num_epochs):
            inputs = exact_inputs if exact_inputs is not None else self.sample_inputs(batch_size, seed + epoch + 1)
            optimizer.zero_grad()
            latency = self.rollout(inputs, relaxed=True)["sink_latencies"]
            loss = self.loss(latency, beta, mean_weight, cvar_weight, cvar_eta, nu)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite scheduling loss")
            if loss.requires_grad:
                loss.backward()
                nn.utils.clip_grad_norm_(params, 10., error_if_nonfinite=True)
                optimizer.step()
            history.append(loss.item())
            if verbose:
                print(f"epoch={epoch + 1} loss={history[-1]:.8g}")
        e = self.decode_parameters().detach()
        self.result = {
            "history": history, "mode": mode,
            "e_i": dict(zip(self.op_nodes, e.tolist())),
            "e_overrides": dict(zip(self.op_nodes, (e / self.time_scale).tolist())),
            "metrics_before": before, "metrics_after": self.hard_metrics(validation, e),
            "config": dict(graph_path=self.graph_path, e_max_mode=self.e_max_mode,
                           M=self.M, cap_map=self.cap_map, time_scale=self.time_scale,
                           num_epochs=num_epochs, lr=lr, seed=seed,
                           batch_size=validation["op_workload"].shape[0],
                           cvar_weight=cvar_weight, cvar_eta=cvar_eta, beta=beta,
                           mean_weight=mean_weight, tau=tau),
        }
        return self.result

    @torch.no_grad()
    def hard_metrics_multi_hp(self, inputs_seq, e_params, n_warm_up: int = 1,
                              num_hp_eval: int = 2, n_drain: int = 1, **rollout_kwargs) -> dict:
        rollout = self.rollout_multi_hp(inputs_seq, e_params, n_warm_up, num_hp_eval, n_drain,
                                        relaxed=False, **rollout_kwargs)
        latency = rollout["eval_sink_latencies"]
        late = latency - self.sink_deadlines
        return {"mean": latency.mean().item(),
                "p95": torch.quantile(latency, 0.95, interpolation="higher").item(),
                "p99": torch.quantile(latency, 0.99, interpolation="higher").item(),
                "worst": latency.max().item(),
                "miss_rate": (late > 0).to(self.dtype).mean().item(),
                "mean_tardiness": late.relu().mean().item()}

    def _fixed_assignment(self) -> Tensor:
        bins = torch.empty(self.num_mids, dtype=torch.long)
        for p, (_, ids) in enumerate(self.partitions):
            bins[ids] = p
        return bins

    def _partition_result(self, bins, caps, param_mode="e_only", keys=None):
        keys = range(len(caps)) if keys is None else keys
        return dict(param_mode=param_mode, num_bins=len(caps),
                    cap_map={str(k): c for k, c in zip(keys, caps)},
                    task_partition={str(n): keys[p] for n, p in zip(self.op_nodes, bins)})

    def _multi_hp_loss(self, rollout: Mapping, objective: str, beta: float, mean_weight: float,
                       cvar_weight: float = 0.5, cvar_eta: float = 0.95, nu: Tensor | None = None) -> Tensor:
        if objective == "workload_debt":
            snap = rollout["deadline_snapshots"]
            return workload_debt_loss(snap["remaining"].flatten(1), snap["activated"].flatten(1),
                                      snap["workload"].flatten(1))
        latency = rollout["eval_sink_latencies"].reshape(-1, self.num_sink)
        if objective == "cvar":
            return self.loss(latency, beta, mean_weight, cvar_weight, cvar_eta, nu)
        return tardiness_loss(latency, self.sink_deadlines, beta, mean_weight)

    def train_multi_hp(self, num_epochs: int = 40, lr: float = 0.1, batch_size: int = 8,
                       seed: int = 0, mode: str = "per_task", n_warm_up: int = 1,
                       num_hp_eval: int = 2, n_drain: int = 1, objective: str = "tardiness",
                       cvar_weight: float = 0.5, cvar_eta: float = 0.95, beta: float = 2.0,
                       mean_weight: float = 0.0, tau: float = 0.5, exact_inputs_seq=None,
                       select_best: bool = True, verbose: bool = False,
                       param_mode: str = "e_only", use_swt_lat: bool = False,
                       swt_lat_per_core: float | None = None, init_from_guided: bool = True,
                       guided_logit_strength: float = 3., temp_start: float = 1.,
                       temp_end: float = .25, entropy_weight: float = 0.,
                       assign_mode: str = "soft", merge_weight: float = 0.,
                       exact_inputs=None) -> dict:
        """Train on a shared window. A single exact_inputs batch repeats each HP."""
        if objective not in _OBJECTIVES:
            raise ValueError("objective must be tardiness, cvar or workload_debt")
        if param_mode not in _PARAM_MODES:
            raise ValueError("param_mode must be e_only, cap_only, cap_e or joint")
        if assign_mode not in _ASSIGN_MODES:
            raise ValueError(f"Unknown assignment mode: {assign_mode}")
        if min(temp_start, temp_end) <= 0:
            raise ValueError("Assignment temperatures must be positive")
        t0 = time.perf_counter()
        self._init_params(mode)
        self.tau = tau
        K = n_warm_up + num_hp_eval + n_drain
        if exact_inputs is not None:
            if exact_inputs_seq is not None:
                raise ValueError("Provide only one of exact_inputs and exact_inputs_seq")
            exact_inputs_seq = [exact_inputs] * K if isinstance(exact_inputs, Mapping) else exact_inputs
        window = (n_warm_up, num_hp_eval, n_drain)
        validation = (exact_inputs_seq if exact_inputs_seq is not None
                      else self.sample_multi_hp_inputs(K, batch_size, seed))
        per_core = self.swt_lat_per_core if swt_lat_per_core is None else swt_lat_per_core
        switch = dict(use_swt_lat=use_swt_lat, swt_lat_per_core=per_core)
        P = len(self.partitions)
        guided_bins = self._fixed_assignment()
        guided = F.one_hot(guided_bins, P).to(self.dtype)
        fixed_e = self.e_init if param_mode == "cap_only" else None
        params = [] if fixed_e is not None else [self.u]
        self.v = self.assign_logits = None
        if param_mode != "e_only":
            if P > self.M:
                raise ValueError("Need at least one core per trainable partition")
            v = self.e_init.new_zeros(P)
            if init_from_guided:
                fractions = (v.new_tensor(self.partition_caps) - 1) / max(1, self.M - P)
                v = fractions.clamp_min(1e-3).log()
            self.v = nn.Parameter(v)
            params.append(self.v)
        if param_mode == "joint":
            logits = guided * guided_logit_strength
            if not init_from_guided:
                logits = torch.randn(guided.shape, generator=torch.Generator().manual_seed(seed),
                                     dtype=self.dtype) * 1e-3
            self.assign_logits = nn.Parameter(logits)
            params.append(self.assign_logits)

        def decode_partition(temp, assignment="soft"):
            caps = None if self.v is None else 1 + (self.M - P) * self.v.softmax(0)
            probs = None if self.assign_logits is None else _assignment_matrix(
                self.assign_logits, temp, assignment)
            return caps, probs

        fixed = self._partition_result(guided_bins.tolist(), self.partition_caps, param_mode,
                                       self.partition_ids)
        fixed["moved_ops"] = 0

        @torch.no_grad()
        def evaluate(e, baseline=False):
            if baseline or self.v is None:
                return self.hard_metrics_multi_hp(validation, e, *window, **switch), fixed
            # Evaluate the deterministic argmax and count moves before bin compaction.
            caps, probs = decode_partition(1.)
            if fixed_e is not None:
                # Keep even idle Guided bins. Only the budget above one core per bin is learned.
                sizes = _apportion_caps(caps - 1, self.M)
                metrics = self.hard_metrics_multi_hp(validation, e, *window,
                                                     cap_override=torch.tensor(sizes), **switch)
                return metrics, {**fixed, "cap_map": dict(zip(fixed["cap_map"], sizes))}
            probs = guided if probs is None else probs
            raw_bins = probs.argmax(-1)
            moved_ops = (raw_bins != guided_bins).sum().item()
            bins, sizes = legalize_partition(probs, caps, self.M)
            metrics = self.hard_metrics_multi_hp(
                validation, e, *window, cap_override=torch.tensor(sizes),
                assign_probs=F.one_hot(torch.tensor(bins), len(sizes)), **switch)
            keys = [self.partition_ids[p] for p in raw_bins.unique(sorted=True).tolist()]
            partition = self._partition_result(bins, sizes, param_mode, keys)
            partition["moved_ops"] = moved_ops
            return metrics, partition

        # Epoch zero must preserve the original deadlines and exact integer capacities.
        before, best_partition = evaluate(self.e_init, baseline=True)

        best_e = self.e_init.detach().clone()
        best_metrics = before
        if self.v is not None and (not init_from_guided or sum(self.partition_caps) != self.M):
            best_metrics, best_partition = evaluate(self.e_init)
        best_key = _metric_key(best_metrics)
        best_epoch = 0
        history_eval = [{"epoch": 0, **best_metrics}]
        nu = None
        if objective == "cvar" and cvar_weight > 0 and fixed_e is None:
            nu = nn.Parameter(self.e_init.new_zeros(()))
            params.append(nu)
        optimizer = torch.optim.Adam(params, lr=lr)
        history = []
        for epoch in range(num_epochs):
            inputs_seq = (exact_inputs_seq if exact_inputs_seq is not None
                          else self.sample_multi_hp_inputs(K, batch_size, seed + (epoch + 1) * K))
            optimizer.zero_grad()
            temp = temp_start + (temp_end - temp_start) * epoch / max(1, num_epochs - 1)
            if self.assign_logits is not None and assign_mode == "gumbel_st":
                # Keep assignment draws reproducible and independent of input sampling.
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed + epoch)
                    caps, probs = decode_partition(temp, assign_mode)
            else:
                caps, probs = decode_partition(temp, assign_mode)
            rollout = self.rollout_multi_hp(inputs_seq, fixed_e, *window, relaxed=True,
                                            collect_deadline_snapshots=objective == "workload_debt",
                                            cap_override=caps, assign_probs=probs, **switch)
            loss = self._multi_hp_loss(rollout, objective, beta, mean_weight, cvar_weight, cvar_eta, nu)
            if self.assign_logits is not None and (entropy_weight or merge_weight > 0):
                soft = probs if assign_mode == "soft" else F.softmax(self.assign_logits / temp, dim=-1)
                if entropy_weight:
                    loss = loss - entropy_weight * (soft * soft.clamp_min(1e-12).log()).sum(-1).mean()
                if merge_weight > 0:
                    active_bins = torch.sigmoid((soft.sum(0) - 0.5) / 0.2).sum()
                    loss = loss + merge_weight * active_bins / max(1, P)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite scheduling loss")
            if loss.requires_grad:
                loss.backward()
                nn.utils.clip_grad_norm_(params, 10., error_if_nonfinite=True)
                optimizer.step()
            history.append(loss.item())
            if select_best and ((epoch + 1) % 10 == 0 or epoch + 1 == num_epochs):
                cur_e = fixed_e if fixed_e is not None else self.decode_parameters().detach()
                cur_m, cur_partition = evaluate(cur_e)
                history_eval.append({"epoch": epoch + 1, **cur_m})
                cur_key = _metric_key(cur_m)
                if cur_key < best_key:
                    best_key = cur_key
                    if fixed_e is None:
                        best_e = cur_e.clone()
                    best_metrics = cur_m
                    best_partition = cur_partition
                    best_epoch = epoch + 1
            if verbose:
                print(f"epoch={epoch + 1} loss={history[-1]:.8g}")

        if select_best:
            e = best_e
            after = best_metrics
        else:
            e = fixed_e if fixed_e is not None else self.decode_parameters().detach()
            after, best_partition = evaluate(e)
            best_epoch = num_epochs
            history_eval.append({"epoch": num_epochs, **after})
        self.result = {
            "history": history, "history_eval": history_eval, "best_epoch": best_epoch,
            **best_partition,
            "mode": mode,
            "e_i": dict(zip(self.op_nodes, e.tolist())),
            "e_overrides": dict(zip(self.op_nodes, (e / self.time_scale).tolist())),
            "metrics_before": before, "metrics_after": after,
            "wall_time_s": time.perf_counter() - t0,
            "config": dict(graph_path=self.graph_path, e_max_mode=self.e_max_mode,
                           M=self.M, cap_map=self.cap_map, time_scale=self.time_scale,
                           T_hp=self.T_hp / self.time_scale, num_epochs=num_epochs, lr=lr,
                           seed=seed, batch_size=validation[0]["op_workload"].shape[0],
                           n_warm_up=n_warm_up, num_hp_eval=num_hp_eval, n_drain=n_drain,
                           num_hp_train=K, objective=objective,
                           cvar_weight=float(cvar_weight) if objective == "cvar" else 0.0,
                           cvar_eta=cvar_eta, beta=beta, mean_weight=mean_weight, tau=tau,
                           select_best=select_best, best_epoch=best_epoch,
                           task_partition=self.task_partition, use_swt_lat=use_swt_lat,
                           swt_lat_per_core_s=per_core / self.time_scale if use_swt_lat else None,
                           init_from_guided=init_from_guided, guided_logit_strength=guided_logit_strength,
                           assign_mode=assign_mode, merge_weight=merge_weight,
                           moved_ops=best_partition["moved_ops"],
                           temp_start=temp_start, temp_end=temp_end, entropy_weight=entropy_weight),
        }
        return self.result

    def local_search_partition(
        self,
        init_result: Mapping | None = None,
        rounds: int = 3,
        top_k: int = 6,
        refit_epochs: int = 15,
        refit_lr: float = 0.05,
        refit_mode: str = "cap_e",
        batch_size: int = 8,
        seed: int = 0,
        n_warm_up: int = 1,
        num_hp_eval: int = 2,
        n_drain: int = 1,
        objective: str = "tardiness",
        beta: float = 2.0,
        mean_weight: float = 0.0,
        tau: float = 0.5,
        use_swt_lat: bool = False,
        swt_lat_per_core: float | None = None,
        exact_inputs_seq=None,
        verbose: bool = False,
    ) -> dict:
        """Rank single-operator moves by relaxed gradients and accept strict hard improvements."""
        if refit_mode not in ("cap_only", "cap_e"):
            raise ValueError("refit_mode must be cap_only or cap_e")
        if rounds < 1 or top_k < 1 or refit_epochs < 0:
            raise ValueError("rounds and top_k must be positive and refit_epochs nonnegative")
        if objective not in _OBJECTIVES:
            raise ValueError("objective must be tardiness, cvar or workload_debt")
        t0 = time.perf_counter()
        window = (n_warm_up, num_hp_eval, n_drain)
        validation = (exact_inputs_seq if exact_inputs_seq is not None
                      else self.sample_multi_hp_inputs(sum(window), batch_size, seed))
        per_core = self.swt_lat_per_core if swt_lat_per_core is None else swt_lat_per_core
        switch = dict(use_swt_lat=use_swt_lat, swt_lat_per_core=per_core)

        def deadlines(data: Mapping | None) -> Tensor:
            if data is None or ("e_i" not in data and "e_overrides" not in data):
                return self.e_init.detach().clone()
            values = data["e_i"] if "e_i" in data else data["e_overrides"]
            e = self.e_init.new_tensor([values[n] if n in values else values[str(n)]
                                        for n in self.op_nodes])
            return e if "e_i" in data else e * self.time_scale

        def bin_indices(labels: list[int], keys: list[int]) -> Tensor:
            columns = {k: p for p, k in enumerate(keys)}
            return torch.tensor([columns[k] for k in labels], dtype=torch.long)

        def evaluate(bins: Tensor, caps: list[int], e: Tensor) -> dict:
            return self.hard_metrics_multi_hp(
                validation, e, *window, assign_probs=F.one_hot(bins, len(caps)),
                cap_override=torch.tensor(caps), **switch)

        def refit(labels: list[int], keys: list[int], caps: list[int], e: Tensor, fit_seed: int) -> dict:
            # NetworkX copies node attributes independently without deep-copying their payloads.
            graph = self.graph.copy()
            for node, label in zip(self.op_nodes, labels):
                graph.nodes[node]["partition"] = label
            inner = SchedulingBayesNet(
                graph, M=self.M, cap_map={str(k): c for k, c in zip(keys, caps)},
                time_scale=self.time_scale, dtype=self.dtype, mode=self.mode, tau=tau,
                T_hp=self.T_hp / self.time_scale, e_max_mode=self.e_max_mode,
                swt_lat_per_core=per_core / self.time_scale)
            inner.e_init = (self.e_init if refit_mode == "cap_only" else e).detach().clone()
            return inner.train_multi_hp(
                num_epochs=refit_epochs, lr=refit_lr, batch_size=batch_size,
                seed=fit_seed, mode=self.mode, n_warm_up=n_warm_up,
                num_hp_eval=num_hp_eval, n_drain=n_drain, objective=objective, beta=beta,
                mean_weight=mean_weight, tau=tau, exact_inputs_seq=validation,
                select_best=True, param_mode=refit_mode, init_from_guided=True, **switch)

        # Tensor columns are compact. External partition IDs survive column removal.
        cur_bins = self._fixed_assignment()
        orig_labels = [self.partition_ids[p] for p in cur_bins.tolist()]
        cur_labels = orig_labels.copy()
        cur_keys = list(self.partition_ids)
        cur_caps = list(self.partition_caps)
        cur_e = deadlines(init_result)
        if init_result is not None:
            cur_labels = [int(init_result["task_partition"][str(n)]) for n in self.op_nodes]
            cap_map = {int(k): int(c) for k, c in init_result["cap_map"].items()}
            cur_keys = sorted(set(cur_labels))
            cur_bins = bin_indices(cur_labels, cur_keys)
            cur_caps = [cap_map[k] for k in cur_keys]
            # A fixed assignment can include idle bins with reserved cores.
            if len(cap_map) > len(cur_keys) and sum(cap_map.values()) == self.M:
                cur_caps = _apportion_caps(self.e_init.new_tensor(cur_caps), self.M)
        if sum(cur_caps) != self.M or any(c < 1 for c in cur_caps):
            raise ValueError("Partition capacities must be positive and sum to M")

        moved_ops = sum(a != b for a, b in zip(cur_labels, orig_labels))
        initial_metrics = best_metrics = evaluate(cur_bins, cur_caps, cur_e)
        best_key = _metric_key(best_metrics)
        search_trace = []
        for r in range(1, rounds + 1):
            if best_key[:2] == (0., 0.) or len(cur_keys) < 2:
                break
            P = len(cur_keys)
            assign_w = F.one_hot(cur_bins, P).to(self.dtype).detach().requires_grad_(True)
            caps_t = self.e_init.new_tensor(cur_caps)
            old_tau = self.tau
            try:
                self.tau = tau
                rollout = self.rollout_multi_hp(
                    validation, cur_e, *window, relaxed=True, cap_override=caps_t,
                    assign_probs=assign_w, collect_deadline_snapshots=objective == "workload_debt",
                    **switch)
            finally:
                self.tau = old_tau
            loss = self._multi_hp_loss(rollout, objective, beta, mean_weight)
            if not loss.requires_grad or not torch.isfinite(loss):
                break
            loss.backward()
            grad = assign_w.grad
            if grad is None or not grad.isfinite().all():
                break
            # The source has zero delta, so a negative minimum always changes bins.
            deltas, dsts = (grad - grad.gather(1, cur_bins[:, None])).min(dim=1)
            candidates = sorted((delta, i, int(cur_bins[i]), int(dsts[i]))
                                for i, delta in enumerate(deltas.tolist()) if delta < 0)[:top_k]
            best_cand = None
            for idx, (delta, i, src, dst) in enumerate(candidates):
                labels = cur_labels.copy()
                labels[i] = cur_keys[dst]
                bins = cur_bins.clone()
                bins[i] = dst
                keys, caps = cur_keys.copy(), cur_caps.copy()
                if cur_keys[src] not in labels:
                    occupied = set(labels)
                    keys = [k for k in cur_keys if k in occupied]
                    compact, caps = legalize_partition(F.one_hot(bins, P).to(self.dtype), caps_t, self.M)
                    bins = torch.tensor(compact, dtype=torch.long)

                metrics, e, source = evaluate(bins, caps, cur_e), cur_e, "direct"
                if refit_epochs:
                    fitted = refit(labels, keys, caps, cur_e, seed + r * 100 + idx)
                    if _metric_key(fitted["metrics_after"]) < _metric_key(metrics):
                        metrics, e, source = fitted["metrics_after"], deadlines(fitted), "refit"
                        # A capacity/deadline refit can compact other previously idle bins.
                        keys = [int(k) for k in fitted["cap_map"]]
                        caps = list(fitted["cap_map"].values())
                        bins = bin_indices(labels, keys)

                key = _metric_key(metrics)
                if best_cand is None or key < best_cand[0]:
                    move = dict(op=self.op_nodes[i], src=cur_keys[src], dst=cur_keys[dst], delta_g=delta)
                    best_cand = (key, move, source, metrics, (labels, keys, bins, caps, e))

            if best_cand is None:
                break
            key, move, source, metrics, best_state = best_cand
            accepted = key < best_key
            entry = dict(round=r, accepted=accepted, tested_count=len(candidates),
                         metrics_before=best_metrics, source=source)
            search_trace.append(entry)
            if verbose:
                print(f"round={r} tested={len(candidates)} accepted={accepted} move={move}")
            if not accepted:
                entry["best_candidate"] = {**move, "metrics": metrics}
                break
            cur_labels, cur_keys, cur_bins, cur_caps, cur_e = best_state
            best_key, best_metrics = key, metrics
            moved_ops = sum(a != b for a, b in zip(cur_labels, orig_labels))
            entry.update(chosen_move=move, metrics_after=best_metrics, caps=cur_caps,
                         num_bins=len(cur_caps), moved_ops=moved_ops)

        result = {
            **self._partition_result(cur_bins.tolist(), cur_caps, f"ls_{refit_mode}", cur_keys),
            "mode": self.mode, "moved_ops": moved_ops,
            "e_i": dict(zip(self.op_nodes, cur_e.tolist())),
            "e_overrides": dict(zip(self.op_nodes, (cur_e / self.time_scale).tolist())),
            "metrics_before": initial_metrics, "metrics_after": best_metrics,
            "search_trace": search_trace, "rounds_accepted": sum(row["accepted"] for row in search_trace),
            "wall_time_s": time.perf_counter() - t0,
            "config": dict(graph_path=self.graph_path, M=self.M, time_scale=self.time_scale,
                           T_hp=self.T_hp / self.time_scale, e_max_mode=self.e_max_mode,
                           rounds=rounds, top_k=top_k, refit_epochs=refit_epochs, refit_lr=refit_lr,
                           refit_mode=refit_mode, seed=seed, batch_size=validation[0]["op_workload"].shape[0],
                           n_warm_up=n_warm_up, num_hp_eval=num_hp_eval, n_drain=n_drain,
                           objective=objective, beta=beta, mean_weight=mean_weight, tau=tau,
                           use_swt_lat=use_swt_lat,
                           swt_lat_per_core_s=per_core / self.time_scale if use_swt_lat else None),
        }
        self.result = result
        return result

    def export_params(self, path: str | Path, result: dict | None = None) -> None:
        """Write native, offset-relative deadlines suitable for simulator replay."""
        data = self.result if result is None else result
        if "task_partition" not in data:
            fixed = self._partition_result(self._fixed_assignment().tolist(), self.partition_caps,
                                           keys=self.partition_ids)
            data = {**fixed, **data}
        keys = ("mode", "e_overrides", "metrics_before", "metrics_after", "config",
                "param_mode", "num_bins", "cap_map", "task_partition")
        keys += tuple(k for k in ("moved_ops", "search_trace") if k in data)
        Path(path).write_text(json.dumps({k: data[k] for k in keys}, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize reservation sub-deadlines")
    parser.add_argument("--graph")
    parser.add_argument("--guided-spec", type=Path)
    parser.add_argument("--param-mode", choices=_PARAM_MODES, default="e_only")
    parser.add_argument("--local-search-rounds", type=int, default=0)
    parser.add_argument("--local-search-top-k", type=int, default=6)
    parser.add_argument("--local-search-refit-epochs", type=int, default=15)
    parser.add_argument("--local-search-refit-lr", type=float, default=0.05)
    parser.add_argument("--local-search-refit-mode", choices=["cap_only", "cap_e"])
    parser.add_argument("--use-swt-lat", action="store_true")
    parser.add_argument("--swt-lat-per-core", type=float, help="Switching time per core in native units")
    parser.add_argument("--no-init-from-guided", action="store_true")
    parser.add_argument("--assign-mode", choices=_ASSIGN_MODES, default="soft")
    parser.add_argument("--guided-logit-strength", type=float, default=3.)
    parser.add_argument("--merge-weight", type=float, default=0.)
    parser.add_argument("--temp-start", type=float, default=1.)
    parser.add_argument("--temp-end", type=float, default=.25)
    parser.add_argument("--entropy-weight", type=float, default=0.)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cores", type=int)
    parser.add_argument("--cap-map", type=json.loads, help="JSON object mapping partitions to capacities")
    parser.add_argument("--time-scale", type=float, default=1.)
    parser.add_argument("--T-hp", type=float, help="Hyperperiod in native graph units")
    parser.add_argument("--num-hp-train", type=int, default=1)
    parser.add_argument("--n-warm-up", type=int)
    parser.add_argument("--num-hp-eval", type=int)
    parser.add_argument("--n-drain", type=int)
    parser.add_argument("--objective", choices=_OBJECTIVES, default="tardiness")
    parser.add_argument("--mode", choices=["per_task", "scale"], default="per_task")
    parser.add_argument("--e-max-mode", choices=["ddl", "sink_ddl"], default="ddl")
    parser.add_argument("--no-select-best", action="store_true")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tau", type=float, default=0.15)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--mean-weight", type=float)
    parser.add_argument("--cvar-weight", type=float)
    parser.add_argument("--cvar-eta", type=float, default=0.95)
    args = parser.parse_args()
    if not args.graph and not args.guided_spec:
        parser.error("Provide --graph or --guided-spec")
    K = args.num_hp_train
    if K < 1:
        parser.error("--num-hp-train must be positive")
    window = (args.n_warm_up, args.num_hp_eval, args.n_drain)
    explicit_window = any(value is not None for value in window)
    search = args.local_search_rounds > 0
    multi = (search or K > 1 or args.objective == "workload_debt" or explicit_window
             or args.param_mode != "e_only" or args.use_swt_lat or args.guided_spec is not None)
    if explicit_window:
        window = tuple(default if value is None else value
                       for value, default in zip(window, (1, 2, 1)))
        if K != 1 and sum(window) != K:
            parser.error("Warm-up, evaluation and drain counts must sum to --num-hp-train")
    else:
        window = (1, K - 2, 1) if K >= 3 else (0, K, 0)

    setup = dict(time_scale=args.time_scale, T_hp=args.T_hp, e_max_mode=args.e_max_mode, mode=args.mode)
    for key, value in (("graph", args.graph), ("M", args.cores), ("cap_map", args.cap_map),
                       ("swt_lat_per_core", args.swt_lat_per_core)):
        if value is not None:
            setup[key] = value
    if args.guided_spec:
        net = SchedulingBayesNet.from_guided_spec(args.guided_spec, **setup)
    else:
        if args.use_swt_lat and args.swt_lat_per_core is None:
            from modeling.hardware.reallocation.static_bound import StaticReallocationBound
            setup["swt_lat_per_core"] = StaticReallocationBound().upper_bound(1)
        net = SchedulingBayesNet(**setup)
    shared = dict(batch_size=args.batch_size, seed=args.seed, tau=args.tau, beta=args.beta)
    if args.mean_weight is not None:
        shared["mean_weight"] = args.mean_weight
    options = dict(num_epochs=args.epochs, lr=args.lr, mode=args.mode, cvar_eta=args.cvar_eta)
    if args.cvar_weight is not None:
        options["cvar_weight"] = args.cvar_weight
    if multi:
        shared.update(n_warm_up=window[0], num_hp_eval=window[1], n_drain=window[2],
                      objective=args.objective, use_swt_lat=args.use_swt_lat)
    if search and args.epochs == 0:
        result = None
    elif multi:
        result = net.train_multi_hp(select_best=not args.no_select_best, param_mode=args.param_mode,
                                    init_from_guided=not args.no_init_from_guided,
                                    assign_mode=args.assign_mode, merge_weight=args.merge_weight,
                                    guided_logit_strength=args.guided_logit_strength,
                                    temp_start=args.temp_start, temp_end=args.temp_end,
                                    entropy_weight=args.entropy_weight,
                                    **shared, **options)
    else:
        result = net.train(**shared, **options)
    if search:
        default_refit = "cap_only" if args.param_mode == "cap_only" else "cap_e"
        result = net.local_search_partition(
            init_result=result, rounds=args.local_search_rounds, top_k=args.local_search_top_k,
            refit_epochs=args.local_search_refit_epochs, refit_lr=args.local_search_refit_lr,
            refit_mode=args.local_search_refit_mode or default_refit, **shared)
    net.export_params(args.out)
    keys = ("metrics_before", "metrics_after", "best_epoch", "wall_time_s",
            "moved_ops", "num_bins", "rounds_accepted")
    print(json.dumps({k: result[k] for k in keys if k in result}, indent=2))


if __name__ == "__main__":
    main()
