from __future__ import annotations

import argparse
import itertools
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Mapping

import pyro
import torch
from torch import Tensor, nn

from .ablation_modes import (ASSIGN_MODES as _ASSIGN_MODES, OBJECTIVES as _OBJECTIVES,
                             apportion_caps as _apportion_caps, assignment_matrix as _assignment_matrix,
                             MultiHPTraining, PARAM_MODES as _PARAM_MODES, _single_hp,
                             compute_multi_hp_loss, cvar_loss, legalize_partition,
                             metric_key as _metric_key, miss_prob_loss, tardiness_loss, workload_debt_loss)
from .local_search import local_search_partition as run_local_search_partition
from .ops import (allocate_hard, allocate_relaxed, predict_completion_duration,
                  update_finish_time, update_remaining)
from .scheduler_base import SchedulerBase
from .swt_trigger import SwitchState


@contextmanager
def _single_window(net):
    """Keep legacy tie and timing rules scoped to rollout/train, even on exceptions."""
    token = _single_hp.set(net)
    try:
        yield
    finally:
        _single_hp.reset(token)


class SchedulingBayesNet(SchedulerBase, MultiHPTraining):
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
        """Run a single period and remove its singleton HP axis."""
        with _single_window(self):
            out = self.rollout_multi_hp([inputs], e_params, n_warm_up=0, num_hp_eval=1,
                                        n_drain=0, relaxed=relaxed)
        return {"finish_times": out["finish_times"][:, 0, :], "sink_latencies": out["sink_latencies"][:, 0, :]}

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
        window = slice(n_warm_up, n_warm_up + num_hp_eval)
        K = window.stop + n_drain
        if len(inputs_seq) != K:
            raise ValueError(f"Expected {K} hyperperiod inputs")
        B = inputs_seq[0]["src_finish"].shape[0]
        if any(x[k].shape[0] != B for x in inputs_seq for k in ("src_finish", "op_workload")):
            raise ValueError("All hyperperiod inputs must share a batch size")

        single = _single_hp.get() is self
        s, m = self.num_src, self.num_mids
        rel_e = self._deadlines(e_params)
        hp_start = torch.arange(K, dtype=self.dtype) * self.T_hp
        src = torch.stack([x["src_finish"][:, :s] for x in inputs_seq], 1).to(self.dtype)
        work = torch.stack([x["op_workload"][:, s:] for x in inputs_seq], 1).to(self.dtype)
        src_abs = src if single else src + hp_start[None, :, None]
        src_off_abs = hp_start[:, None] + self.src_offsets[None, :]
        op_start = hp_start[:, None] + self.op_offsets[None, :]
        release = op_start + self.ert[None, :]
        deadlines_flat = (op_start + (rel_e if single else rel_e[None, :])).flatten()
        all_timers = torch.cat((src_abs, src_off_abs.expand_as(src), release.expand_as(work)), -1).flatten(1)
        t = all_timers.amin(-1).view(B, 1, 1)
        finish = torch.full_like(work, torch.inf)
        done = torch.zeros_like(work, dtype=torch.bool)

        if collect_deadline_snapshots:
            snap_rel = self.e_init if snapshot_deadlines is None else self._deadlines(snapshot_deadlines)
            snap_d = op_start + snap_rel[None, :]
            snap_timers = snap_d[window].reshape(1, -1)
            orig_work = work
            snap_remaining = torch.zeros_like(work)
            snap_activated, snap_captured = torch.zeros_like(done), torch.zeros_like(done)

        caps = self.partition_caps if cap_override is None else cap_override
        P = len(caps)
        if assign_probs is not None and assign_probs.shape != (m, P):
            raise ValueError("Expected an assignment matrix of shape [num_mids, num_bins]")
        if assign_probs is None and P != len(self.partitions):
            raise ValueError("Expected one capacity per partition")
        joint = relaxed and assign_probs is not None
        per_core = self.swt_lat_per_core if swt_lat_per_core is None else swt_lat_per_core
        switching = use_swt_lat and per_core > 0
        groups, job_bins = [], None
        hp_base = torch.arange(K)[:, None] * m
        if joint:
            caps = torch.as_tensor(caps, dtype=self.dtype)
            groups.append((caps, deadlines_flat.argsort(stable=True)))
        else:
            if assign_probs is None:
                parts = [ids for _, ids in self.partitions]
            else:
                hard = assign_probs.argmax(-1)
                parts = [(hard == p).nonzero(as_tuple=True)[0] for p in range(P)]
            for cap, part_ids in zip(caps, parts):
                # Legacy rollout breaks EDF ties in partition order, multi-HP in topological order.
                flat_ids = part_ids if single else (hp_base + part_ids.sort().values).flatten()
                order = flat_ids[deadlines_flat[flat_ids].argsort(stable=True)]
                groups.append((cap if relaxed else int(cap), order))
            if switching and not relaxed:
                bin_ids = self._fixed_assignment() if assign_probs is None else hard
                job_bins = bin_ids.repeat(K)

        switch = SwitchState(work, P, per_core, job_bins) if switching else None
        adj_op, in_deg_op = self.adj_mat[s:], self.in_degree[s:]
        first_release = release.amin(-1) if m else hp_start
        event_bound = K * ((2 if single else 3) * self.num_tasks + (m if collect_deadline_snapshots else 0)) + 1
        if switch:
            # Each arrival can start at most one switch per bin, plus hard starvation releases.
            event_bound += K * m * (P if joint else 2)
        for _ in range(event_bound):
            # Algorithm 1: update_ready, including zero-work chains at this timestamp.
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

            frozen = done[:, window, :].flatten(1).all(-1).view(B, 1, 1)
            if frozen.all():
                break

            # swt_trigger: classify arrivals once, then test them per partition.
            work_flat, active_flat = work.flatten(1), active.flatten(1)
            q_flat = torch.zeros_like(work_flat)
            if switch:
                switch.begin(active_flat, frozen, src_abs, finish, adj_op, in_deg_op, hp_start, release, self.time_scale)

            # alloc: apply EDF after accounting for the switching delay.
            for p, (cap, order) in enumerate(groups):
                ids = order[active_flat[:, order].any(0)]
                if not ids.numel():
                    continue
                local_t, mask = t_flat, active_flat[:, ids]
                weights = assign_probs[ids % m].T if joint else None
                if switch:
                    local_t = (switch.joint_time(t_flat, ids, weights, cap) if joint else
                               switch.partition_time(t_flat, p, mask, ids, order, deadlines_flat, cap, relaxed))
                # Joint EDF broadcasts the same staircase over all bins.
                demand = work_flat[:, ids]
                if joint:
                    demand, mask, local_t = demand[:, None, :], mask[:, None, :], local_t.unsqueeze(-1)
                args = (demand, local_t, deadlines_flat[ids], cap)
                if relaxed:
                    if switch:
                        mask = mask & (local_t <= (t if joint else t_flat))
                    allocation = allocate_relaxed(*args, tau=self.tau, active_mask=mask, weights=weights,
                                                  max_cap=self.M if joint or cap_override is not None else None)
                else:
                    allocation = allocate_hard(*args, active_mask=mask)
                q_flat = q_flat.index_copy(1, ids, allocation.sum(1) if joint else allocation)

            if switch:
                q_flat, switch_timer = switch.service(q_flat, t_flat)

            # execute: predict completion from the actual service allocation.
            durations = predict_completion_duration(work_flat, q_flat).view(B, K, m)
            sub_ulp = torch.isfinite(durations) & ((t + durations) <= t) & ~frozen
            if not single and sub_ulp.any():
                # Remaining work below half a timestamp ULP completes at the current event.
                finish = update_finish_time(finish, sub_ulp, t)
                done = done | sub_ulp
                work = work.masked_fill(done, 0.)
                continue

            # next_t: advance to the earliest completion or timer and commit progress.
            dt = durations.flatten(1).amin(-1).view(B, 1, 1)
            timer = all_timers.masked_fill(all_timers <= t_flat, torch.inf).amin(-1).view(B, 1, 1)
            if switch:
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
            if switch:
                switch.advance(next_t)
            t = next_t
        else:
            raise RuntimeError("Exceeded the DAG release and completion event bound")

        times = torch.cat((src_abs, finish), -1)
        sinks = torch.stack([times[:, :, preds].amax(-1) for preds in self.sink_preds], -1)
        sink_latencies = sinks - (hp_start[None, :, None] + self.sink_offsets[None, None, :])
        result = {"finish_times": times, "sink_latencies": sink_latencies,
                  "eval_sink_latencies": sink_latencies[:, window, :]}
        if collect_deadline_snapshots:
            # Uncaptured jobs that finished early retain zero remaining work.
            snap_activated = snap_activated | (~snap_captured & done)
            result["deadline_snapshots"] = dict(remaining=snap_remaining[:, window], activated=snap_activated[:, window],
                                                workload=orig_work[:, window], deadlines=snap_d[window])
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
        return self._metrics(self.rollout(inputs, e_params, relaxed=False)["sink_latencies"])

    def train(self, num_epochs: int = 150, lr: float = 0.1, batch_size: int = 16, seed: int = 0,
              mode: str = "per_task", cvar_weight: float = 0., cvar_eta: float = 0.95,
              beta: float = 0.5, mean_weight: float = 0.05, tau: float = 0.15,
              exact_inputs: Mapping[str, Tensor] | None = None, verbose: bool = False) -> dict:
        """Optimize relaxed risk. Pair hard evaluations on one fixed sample batch."""
        with _single_window(self):
            result = self.train_multi_hp(
                num_epochs=num_epochs, lr=lr, batch_size=batch_size, seed=seed, mode=mode,
                n_warm_up=0, num_hp_eval=1, n_drain=0, objective="cvar" if cvar_weight > 0 else "tardiness",
                cvar_weight=cvar_weight, cvar_eta=cvar_eta, beta=beta, mean_weight=mean_weight, tau=tau,
                exact_inputs_seq=[exact_inputs] if exact_inputs is not None else None,
                select_best=False, verbose=verbose, param_mode="e_only", use_swt_lat=False)
        keys = ("history", "mode", "e_i", "e_overrides", "metrics_before", "metrics_after")
        config = ("graph_path", "e_max_mode", "M", "cap_map", "time_scale", "num_epochs", "lr", "seed",
                  "batch_size", "cvar_weight", "cvar_eta", "beta", "mean_weight", "tau")
        self.result = {k: result[k] for k in keys}
        self.result["config"] = {k: result["config"][k] for k in config}
        self.result["config"]["cvar_weight"] = cvar_weight
        return self.result

    @torch.no_grad()
    def hard_metrics_multi_hp(self, inputs_seq, e_params, n_warm_up: int = 1,
                              num_hp_eval: int = 2, n_drain: int = 1, **rollout_kwargs) -> dict:
        rollout = self.rollout_multi_hp(inputs_seq, e_params, n_warm_up, num_hp_eval, n_drain,
                                        relaxed=False, **rollout_kwargs)
        return self._metrics(rollout["eval_sink_latencies"])

    def _metrics(self, latency):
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
        return compute_multi_hp_loss(rollout, self.sink_deadlines, objective, beta, mean_weight,
                                     cvar_weight, cvar_eta, nu)

    def local_search_partition(
        self, init_result: Mapping | None = None, rounds: int = 3, top_k: int = 6,
        refit_epochs: int = 15, refit_lr: float = 0.05, refit_mode: str = "cap_e",
        batch_size: int = 8, seed: int = 0, n_warm_up: int = 1, num_hp_eval: int = 2,
        n_drain: int = 1, objective: str = "tardiness", beta: float = 2.0,
        mean_weight: float = 0.0, tau: float = 0.5, use_swt_lat: bool = False,
        swt_lat_per_core: float | None = None, exact_inputs_seq=None, verbose: bool = False,
        tail_tol: float | None = None, top_k_swap: int = 0,
    ) -> dict:
        """Rank moves and swaps by relaxed gradients and accept strict hard improvements."""
        return run_local_search_partition(
            self, init_result, rounds, top_k, refit_epochs, refit_lr, refit_mode, batch_size, seed,
            n_warm_up, num_hp_eval, n_drain, objective, beta, mean_weight, tau, use_swt_lat,
            swt_lat_per_core, exact_inputs_seq, verbose, tail_tol=tail_tol, top_k_swap=top_k_swap)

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
    parser.add_argument("--local-search-tail-tol", type=float, default=None)
    parser.add_argument("--local-search-top-k-swap", type=int, default=0)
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
    multi = (search or K > 1 or args.objective in ("workload_debt", "miss_prob") or explicit_window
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
            tail_tol=args.local_search_tail_tol, top_k_swap=args.local_search_top_k_swap,
            refit_epochs=args.local_search_refit_epochs, refit_lr=args.local_search_refit_lr,
            refit_mode=args.local_search_refit_mode or default_refit, **shared)
    net.export_params(args.out)
    keys = ("metrics_before", "metrics_after", "best_epoch", "wall_time_s",
            "moved_ops", "num_bins", "rounds_accepted")
    print(json.dumps({k: result[k] for k in keys if k in result}, indent=2))


if __name__ == "__main__":
    main()
