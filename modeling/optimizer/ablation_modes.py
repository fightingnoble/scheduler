from __future__ import annotations

import time
from contextvars import ContextVar
from typing import Mapping

import pyro
import torch
from torch import Tensor, nn
from torch.nn import functional as F

_single_hp = ContextVar("single_hp", default=None)
PARAM_MODES = ("e_only", "cap_only", "cap_e", "joint")
ASSIGN_MODES = ("soft", "det_st", "gumbel_st")
OBJECTIVES = ("tardiness", "cvar", "workload_debt", "miss_prob")


def metric_key(m: Mapping) -> tuple[float, float, float, float]:
    return (m["miss_rate"], m["mean_tardiness"], m["p99"], m["worst"])


def assignment_matrix(assign_logits: Tensor, temp_s: float, assign_mode: str) -> Tensor:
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
    return hard, apportion_caps(cap_cont[occupied], total_cores, min_cores)


def apportion_caps(weights: Tensor, total_cores: int, min_cores: int = 1) -> list[int]:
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


def miss_prob_loss(sink_latencies: Tensor, sink_deadlines: Tensor, beta: float = 2.0,
                   mean_weight: float = 0.0, tail_weight: float = 0.1) -> Tensor:
    """Bounded smooth timeout probability plus a small per-sink tardiness tail anchor."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    prob = torch.sigmoid((sink_latencies - sink_deadlines) / beta).mean()
    if tail_weight:
        tail = tardiness_loss(sink_latencies, sink_deadlines, beta, mean_weight) / max(1, sink_deadlines.numel())
        return prob + tail_weight * tail
    return prob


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


def compute_multi_hp_loss(rollout, sink_deadlines, objective, beta, mean_weight,
                          cvar_weight=0.5, cvar_eta=0.95, nu=None) -> Tensor:
    if objective == "workload_debt":
        snap = rollout["deadline_snapshots"]
        return workload_debt_loss(snap["remaining"].flatten(1), snap["activated"].flatten(1),
                                  snap["workload"].flatten(1))
    latency = rollout["eval_sink_latencies"].reshape(-1, sink_deadlines.numel())
    if objective == "miss_prob":
        return miss_prob_loss(latency, sink_deadlines, beta, mean_weight)
    value = tardiness_loss(latency, sink_deadlines, beta, mean_weight)
    if objective == "cvar" and cvar_weight:
        value = value + cvar_weight * cvar_loss(latency, sink_deadlines, cvar_eta, nu)
    return value


def assignment_regularization(assign_logits, probs, temp, assign_mode, entropy_weight,
                              merge_weight, num_bins, *, loss=0.) -> Tensor:
    """Apply penalties in order to avoid regrouping floating-point additions."""
    if assign_logits is not None and (entropy_weight or merge_weight > 0):
        soft = probs if assign_mode == "soft" else F.softmax(assign_logits / temp, dim=-1)
        if entropy_weight:
            loss = loss - entropy_weight * (soft * soft.clamp_min(1e-12).log()).sum(-1).mean()
        if merge_weight > 0:
            active_bins = torch.sigmoid((soft.sum(0) - 0.5) / 0.2).sum()
            loss = loss + merge_weight * active_bins / max(1, num_bins)
    return loss


class _PartitionParameters:
    """Trainable capacities and assignments, with deterministic hard evaluation."""

    def __init__(self, net, mode, init_from_guided, strength, seed, single):
        self.net, self.mode = net, mode
        self.bins, self.count = net._fixed_assignment(), len(net.partitions)
        self.v = self.logits = None
        # Only the multi-HP API initializes partition parameters and validates bins.
        if single:
            return
        self.guided = F.one_hot(self.bins, self.count).to(net.dtype)
        net.v = net.assign_logits = None
        if mode == "e_only":
            return
        if self.count > net.M:
            raise ValueError("Need at least one core per trainable partition")
        v = net.e_init.new_zeros(self.count)
        if init_from_guided:
            fractions = (v.new_tensor(net.partition_caps) - 1) / max(1, net.M - self.count)
            v = fractions.clamp_min(1e-3).log()
        self.v = net.v = nn.Parameter(v)
        if mode == "joint":
            logits = self.guided * strength
            if not init_from_guided:
                logits = torch.randn(self.guided.shape, generator=torch.Generator().manual_seed(seed),
                                     dtype=net.dtype) * 1e-3
            self.logits = net.assign_logits = nn.Parameter(logits)

    def decode(self, temp, mode="soft", seed=None):
        if self.v is None:
            return None, None
        caps = 1 + (self.net.M - self.count) * self.v.softmax(0)
        if self.logits is None:
            return caps, None
        if mode == "gumbel_st":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                return caps, assignment_matrix(self.logits, temp, mode)
        return caps, assignment_matrix(self.logits, temp, mode)

    @torch.no_grad()
    def hard(self, baseline=False):
        """Return rollout overrides and the matching external partition labels."""
        net = self.net
        bins, sizes, keys = self.bins.tolist(), net.partition_caps, net.partition_ids
        overrides, moved = {}, 0
        if self.v is not None and not baseline:
            caps, probs = self.decode(1.)
            if self.mode == "cap_only":
                # Retain idle bins and apportion only the cores above their minimum.
                sizes = apportion_caps(caps - 1, net.M)
            else:
                probs = self.guided if probs is None else probs
                raw = probs.argmax(-1)
                moved = (raw != self.bins).sum().item()
                bins, sizes = legalize_partition(probs, caps, net.M)
                keys = [net.partition_ids[p] for p in raw.unique(sorted=True).tolist()]
                overrides["assign_probs"] = F.one_hot(torch.tensor(bins), len(sizes))
            overrides["cap_override"] = torch.tensor(sizes)
        partition = net._partition_result(bins, sizes, self.mode, keys)
        partition["moved_ops"] = moved
        return overrides, partition


class MultiHPTraining:
    """Shared optimizer for deadline, capacity and joint assignment ablations."""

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
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}")
        if param_mode not in PARAM_MODES:
            raise ValueError("param_mode must be e_only, cap_only, cap_e or joint")
        if assign_mode not in ASSIGN_MODES:
            raise ValueError(f"Unknown assignment mode: {assign_mode}")
        if min(temp_start, temp_end) <= 0:
            raise ValueError("Assignment temperatures must be positive")
        t0 = time.perf_counter()
        self._init_params(mode)
        self.tau = tau
        K = n_warm_up + num_hp_eval + n_drain
        single = _single_hp.get() is self
        if single and exact_inputs_seq is None and batch_size < 1:
            raise ValueError("batch_size must be positive")
        if exact_inputs is not None:
            if exact_inputs_seq is not None:
                raise ValueError("Provide only one of exact_inputs and exact_inputs_seq")
            exact_inputs_seq = [exact_inputs] * K if isinstance(exact_inputs, Mapping) else exact_inputs
        window = (n_warm_up, num_hp_eval, n_drain)
        validation = (exact_inputs_seq if exact_inputs_seq is not None
                      else self.sample_multi_hp_inputs(K, batch_size, seed))
        per_core = self.swt_lat_per_core if swt_lat_per_core is None else swt_lat_per_core
        switch = dict(use_swt_lat=use_swt_lat, swt_lat_per_core=per_core)
        partition = _PartitionParameters(self, param_mode, init_from_guided, guided_logit_strength, seed, single)
        fixed_e = self.e_init if param_mode == "cap_only" else None
        params = [] if fixed_e is not None else [self.u]
        params.extend(p for p in (partition.v, partition.logits) if p is not None)

        def evaluate(e, baseline=False):
            overrides, labels = partition.hard(baseline)
            if single:
                return self.hard_metrics(validation[0], e), labels
            return self.hard_metrics_multi_hp(validation, e, *window, **overrides, **switch), labels

        # Epoch zero must preserve the original deadlines and exact integer capacities.
        before, best_partition = evaluate(self.e_init, baseline=True)

        e, after = self.e_init.detach().clone(), before
        if partition.v is not None and (not init_from_guided or sum(self.partition_caps) != self.M):
            after, best_partition = evaluate(self.e_init)
        best_epoch, history_eval = 0, [{"epoch": 0, **after}]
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
            draw = partition.logits is not None and assign_mode == "gumbel_st"
            caps, probs = partition.decode(temp, assign_mode, seed + epoch if draw else None)
            rollout = self.rollout_multi_hp(inputs_seq, fixed_e, *window, relaxed=True,
                                            collect_deadline_snapshots=objective == "workload_debt",
                                            cap_override=caps, assign_probs=probs, **switch)
            if single:
                loss = self.loss(rollout["eval_sink_latencies"][:, 0], beta, mean_weight, cvar_weight, cvar_eta, nu)
            else:
                loss = self._multi_hp_loss(rollout, objective, beta, mean_weight, cvar_weight, cvar_eta, nu)
            loss = assignment_regularization(partition.logits, probs, temp, assign_mode, entropy_weight,
                                             merge_weight, partition.count, loss=loss)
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
                if metric_key(cur_m) < metric_key(after):
                    if fixed_e is None:
                        e = cur_e.clone()
                    best_epoch, after, best_partition = epoch + 1, cur_m, cur_partition
            if verbose:
                print(f"epoch={epoch + 1} loss={history[-1]:.8g}")

        if not select_best:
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
