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
                 e_max_mode: str = "ddl"):
        super().__init__(graph, M, cap_map, time_scale, dtype, T_hp=T_hp, e_max_mode=e_max_mode)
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
                         snapshot_deadlines: Tensor | Mapping | None = None) -> dict[str, Tensor]:
        """Share EDF partitions across periods and stop when the evaluation window finishes."""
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
        groups = []
        hp_base = torch.arange(K)[:, None] * m
        for cap, part_ids in self.partitions:
            flat_ids = (hp_base + part_ids.sort().values).flatten()
            order = flat_ids[deadlines_flat[flat_ids].argsort(stable=True)]
            groups.append((cap, order))

        adj_op, in_deg_op = self.adj_mat[s:], self.in_degree[s:]
        first_release = release.amin(-1) if m else hp_start
        event_bound = K * (3 * self.num_tasks + (m if collect_deadline_snapshots else 0)) + 1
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
            for cap, order in groups:
                ids = order[active_flat[:, order].any(0)]
                if not ids.numel():
                    continue
                args = (work_flat[:, ids], t_flat, deadlines_flat[ids], cap)
                if relaxed:
                    allocation = allocate_relaxed(*args, tau=self.tau, active_mask=active_flat[:, ids])
                else:
                    allocation = allocate_hard(*args, active_mask=active_flat[:, ids])
                q_flat = q_flat.index_copy(1, ids, allocation)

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
                              num_hp_eval: int = 2, n_drain: int = 1) -> dict:
        rollout = self.rollout_multi_hp(inputs_seq, e_params, n_warm_up, num_hp_eval, n_drain,
                                        relaxed=False)
        latency = rollout["eval_sink_latencies"]
        late = latency - self.sink_deadlines
        return {"mean": latency.mean().item(),
                "p95": torch.quantile(latency, 0.95, interpolation="higher").item(),
                "p99": torch.quantile(latency, 0.99, interpolation="higher").item(),
                "worst": latency.max().item(),
                "miss_rate": (late > 0).to(self.dtype).mean().item(),
                "mean_tardiness": late.relu().mean().item()}

    def train_multi_hp(self, num_epochs: int = 40, lr: float = 0.1, batch_size: int = 8,
                       seed: int = 0, mode: str = "per_task", n_warm_up: int = 1,
                       num_hp_eval: int = 2, n_drain: int = 1, objective: str = "tardiness",
                       cvar_weight: float = 0.5, cvar_eta: float = 0.95, beta: float = 2.0,
                       mean_weight: float = 0.0, tau: float = 0.5, exact_inputs_seq=None,
                       select_best: bool = True, verbose: bool = False) -> dict:
        """Train shared deadlines and compare hard schedules on the same evaluation window."""
        if objective not in ("tardiness", "cvar", "workload_debt"):
            raise ValueError("objective must be tardiness, cvar or workload_debt")
        t0 = time.perf_counter()
        self._init_params(mode)
        self.tau = tau
        K = n_warm_up + num_hp_eval + n_drain
        window = (n_warm_up, num_hp_eval, n_drain)
        validation = (exact_inputs_seq if exact_inputs_seq is not None
                      else self.sample_multi_hp_inputs(K, batch_size, seed))
        before = self.hard_metrics_multi_hp(validation, self.e_init, *window)

        def metric_key(m: dict) -> tuple[float, float, float, float]:
            return (m["miss_rate"], m["mean_tardiness"], m["p99"], m["worst"])

        best_e = self.e_init.detach().clone()
        best_metrics = before
        best_key = metric_key(before)
        best_epoch = 0
        history_eval = [{"epoch": 0, **before}]
        params = [self.u]
        nu = None
        if objective == "cvar" and cvar_weight > 0:
            nu = nn.Parameter(self.e_init.new_zeros(()))
            params.append(nu)
        optimizer = torch.optim.Adam(params, lr=lr)
        history = []
        for epoch in range(num_epochs):
            inputs_seq = (exact_inputs_seq if exact_inputs_seq is not None
                          else self.sample_multi_hp_inputs(K, batch_size, seed + (epoch + 1) * K))
            optimizer.zero_grad()
            rollout = self.rollout_multi_hp(inputs_seq, None, *window, relaxed=True,
                                            collect_deadline_snapshots=objective == "workload_debt")
            if objective == "workload_debt":
                snap = rollout["deadline_snapshots"]
                loss = workload_debt_loss(snap["remaining"].flatten(1), snap["activated"].flatten(1),
                                          snap["workload"].flatten(1))
            else:
                latency = rollout["eval_sink_latencies"].reshape(-1, self.num_sink)
                if objective == "cvar":
                    loss = self.loss(latency, beta, mean_weight, cvar_weight, cvar_eta, nu)
                else:
                    loss = tardiness_loss(latency, self.sink_deadlines, beta, mean_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite scheduling loss")
            if loss.requires_grad:
                loss.backward()
                nn.utils.clip_grad_norm_(params, 10., error_if_nonfinite=True)
                optimizer.step()
            history.append(loss.item())
            if select_best and ((epoch + 1) % 10 == 0 or epoch + 1 == num_epochs):
                cur_e = self.decode_parameters().detach()
                cur_m = self.hard_metrics_multi_hp(validation, cur_e, *window)
                history_eval.append({"epoch": epoch + 1, **cur_m})
                cur_key = metric_key(cur_m)
                if cur_key < best_key:
                    best_key = cur_key
                    best_e = cur_e.clone()
                    best_metrics = cur_m
                    best_epoch = epoch + 1
            if verbose:
                print(f"epoch={epoch + 1} loss={history[-1]:.8g}")

        if select_best:
            e = best_e
            after = best_metrics
        else:
            e = self.decode_parameters().detach()
            after = self.hard_metrics_multi_hp(validation, e, *window)
            best_epoch = num_epochs
            history_eval.append({"epoch": num_epochs, **after})
        self.result = {
            "history": history, "history_eval": history_eval, "best_epoch": best_epoch,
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
                           select_best=select_best, best_epoch=best_epoch),
        }
        return self.result

    def export_params(self, path: str | Path, result: dict | None = None) -> None:
        """Write native, offset-relative deadlines suitable for simulator replay."""
        data = self.result if result is None else result
        keys = ("mode", "e_overrides", "metrics_before", "metrics_after", "config")
        Path(path).write_text(json.dumps({k: data[k] for k in keys}, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize reservation sub-deadlines")
    parser.add_argument("--graph", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cores", type=int)
    parser.add_argument("--cap-map", type=json.loads, help="JSON object mapping partitions to capacities")
    parser.add_argument("--time-scale", type=float, default=1.)
    parser.add_argument("--T-hp", type=float, help="Hyperperiod in native graph units")
    parser.add_argument("--num-hp-train", type=int, default=1)
    parser.add_argument("--n-warm-up", type=int)
    parser.add_argument("--num-hp-eval", type=int)
    parser.add_argument("--n-drain", type=int)
    parser.add_argument("--objective", choices=["tardiness", "cvar", "workload_debt"], default="tardiness")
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
    K = args.num_hp_train
    if K < 1:
        parser.error("--num-hp-train must be positive")
    window = (args.n_warm_up, args.num_hp_eval, args.n_drain)
    explicit_window = any(value is not None for value in window)
    multi = K > 1 or args.objective == "workload_debt" or explicit_window
    if explicit_window:
        window = tuple(default if value is None else value
                       for value, default in zip(window, (1, 2, 1)))
        if K != 1 and sum(window) != K:
            parser.error("Warm-up, evaluation and drain counts must sum to --num-hp-train")
    else:
        window = (1, K - 2, 1) if K >= 3 else (0, K, 0)

    net = SchedulingBayesNet(args.graph, args.cores, args.cap_map, args.time_scale,
                             T_hp=args.T_hp, e_max_mode=args.e_max_mode)
    options = dict(num_epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                   seed=args.seed, mode=args.mode, tau=args.tau, beta=args.beta, cvar_eta=args.cvar_eta)
    if args.mean_weight is not None:
        options["mean_weight"] = args.mean_weight
    if args.cvar_weight is not None:
        options["cvar_weight"] = args.cvar_weight
    if multi:
        result = net.train_multi_hp(n_warm_up=window[0], num_hp_eval=window[1], n_drain=window[2],
                                    objective=args.objective, select_best=not args.no_select_best,
                                    **options)
    else:
        result = net.train(**options)
    net.export_params(args.out)
    keys = ("metrics_before", "metrics_after", "best_epoch", "wall_time_s")
    print(json.dumps({k: result[k] for k in keys if k in result}, indent=2))


if __name__ == "__main__":
    main()
