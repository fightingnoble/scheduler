from __future__ import annotations

import argparse
import itertools
import json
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
                 mode: str = "per_task", tau: float = 0.15):
        super().__init__(graph, M, cap_map, time_scale, dtype)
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
            "config": dict(M=self.M, cap_map=self.cap_map, time_scale=self.time_scale,
                           num_epochs=num_epochs, lr=lr, seed=seed,
                           batch_size=validation["op_workload"].shape[0],
                           cvar_weight=cvar_weight, cvar_eta=cvar_eta, beta=beta,
                           mean_weight=mean_weight, tau=tau),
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
    parser.add_argument("--mode", choices=["per_task", "scale"], default="per_task")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tau", type=float, default=0.15)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--mean-weight", type=float, default=0.05)
    parser.add_argument("--cvar-weight", type=float, default=0.)
    parser.add_argument("--cvar-eta", type=float, default=0.95)
    args = parser.parse_args()
    net = SchedulingBayesNet(args.graph, args.cores, args.cap_map, args.time_scale)
    result = net.train(num_epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                       seed=args.seed, mode=args.mode, tau=args.tau, beta=args.beta,
                       mean_weight=args.mean_weight, cvar_weight=args.cvar_weight, cvar_eta=args.cvar_eta)
    net.export_params(args.out)
    print(json.dumps({k: result[k] for k in ("metrics_before", "metrics_after")}, indent=2))


if __name__ == "__main__":
    main()
