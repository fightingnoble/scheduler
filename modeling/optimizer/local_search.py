from __future__ import annotations

import math
import time
from typing import Mapping

import torch
from torch import Tensor
from torch.nn import functional as F

from .ablation_modes import (OBJECTIVES, apportion_caps, compute_multi_hp_loss,
                             legalize_partition, metric_key)


def local_search_partition(
    net, init_result: Mapping | None = None, rounds: int = 3, top_k: int = 6,
    refit_epochs: int = 15, refit_lr: float = 0.05, refit_mode: str = "cap_e",
    batch_size: int = 8, seed: int = 0, n_warm_up: int = 1, num_hp_eval: int = 2,
    n_drain: int = 1, objective: str = "tardiness", beta: float = 2.0,
    mean_weight: float = 0.0, tau: float = 0.5, use_swt_lat: bool = False,
    swt_lat_per_core: float | None = None, exact_inputs_seq=None, verbose: bool = False,
    tail_tol: float | None = None, top_k_swap: int = 0,
) -> dict:
    """Rank moves and swaps by relaxed gradients and accept strict hard improvements."""
    if refit_mode not in ("cap_only", "cap_e"):
        raise ValueError("refit_mode must be cap_only or cap_e")
    if rounds < 1 or top_k < 1 or refit_epochs < 0:
        raise ValueError("rounds and top_k must be positive and refit_epochs nonnegative")
    if top_k_swap < 0 or (tail_tol is not None and (tail_tol < 0 or math.isnan(tail_tol))):
        raise ValueError("top_k_swap and tail_tol must be nonnegative")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    t0 = time.perf_counter()
    window = (n_warm_up, num_hp_eval, n_drain)
    validation = (exact_inputs_seq if exact_inputs_seq is not None
                  else net.sample_multi_hp_inputs(sum(window), batch_size, seed))
    per_core = net.swt_lat_per_core if swt_lat_per_core is None else swt_lat_per_core
    switch = dict(use_swt_lat=use_swt_lat, swt_lat_per_core=per_core)

    def deadlines(data: Mapping | None) -> Tensor:
        if data is None or ("e_i" not in data and "e_overrides" not in data):
            return net.e_init.detach().clone()
        values = data["e_i"] if "e_i" in data else data["e_overrides"]
        e = net.e_init.new_tensor([values[n] if n in values else values[str(n)]
                                    for n in net.op_nodes])
        return e if "e_i" in data else e * net.time_scale

    def bin_indices(labels: list[int], keys: list[int]) -> Tensor:
        columns = {k: p for p, k in enumerate(keys)}
        return torch.tensor([columns[k] for k in labels], dtype=torch.long)

    def evaluate(bins: Tensor, caps: list[int], e: Tensor) -> dict:
        return net.hard_metrics_multi_hp(
            validation, e, *window, assign_probs=F.one_hot(bins, len(caps)),
            cap_override=torch.tensor(caps), **switch)

    def refit(labels: list[int], keys: list[int], caps: list[int], e: Tensor, fit_seed: int) -> dict:
        # NetworkX copies node attributes independently without deep-copying their payloads.
        graph = net.graph.copy()
        for node, label in zip(net.op_nodes, labels):
            graph.nodes[node]["partition"] = label
        inner = type(net)(
            graph, M=net.M, cap_map={str(k): c for k, c in zip(keys, caps)},
            time_scale=net.time_scale, dtype=net.dtype, mode=net.mode, tau=tau,
            T_hp=net.T_hp / net.time_scale, e_max_mode=net.e_max_mode,
            swt_lat_per_core=per_core / net.time_scale)
        inner.e_init = (net.e_init if refit_mode == "cap_only" else e).detach().clone()
        return inner.train_multi_hp(
            num_epochs=refit_epochs, lr=refit_lr, batch_size=batch_size,
            seed=fit_seed, mode=net.mode, n_warm_up=n_warm_up,
            num_hp_eval=num_hp_eval, n_drain=n_drain, objective=objective, beta=beta,
            mean_weight=mean_weight, tau=tau, exact_inputs_seq=validation,
            select_best=True, param_mode=refit_mode, init_from_guided=True, **switch)

    # Tensor columns are compact. External partition IDs survive column removal.
    cur_bins = net._fixed_assignment()
    orig_labels = [net.partition_ids[p] for p in cur_bins.tolist()]
    cur_labels = orig_labels.copy()
    cur_keys = list(net.partition_ids)
    cur_caps = list(net.partition_caps)
    cur_e = deadlines(init_result)
    if init_result is not None:
        cur_labels = [int(init_result["task_partition"][str(n)]) for n in net.op_nodes]
        cap_map = {int(k): int(c) for k, c in init_result["cap_map"].items()}
        cur_keys = sorted(set(cur_labels))
        cur_bins = bin_indices(cur_labels, cur_keys)
        cur_caps = [cap_map[k] for k in cur_keys]
        # A fixed assignment can include idle bins with reserved cores.
        if len(cap_map) > len(cur_keys) and sum(cap_map.values()) == net.M:
            cur_caps = apportion_caps(net.e_init.new_tensor(cur_caps), net.M)
    if sum(cur_caps) != net.M or any(c < 1 for c in cur_caps):
        raise ValueError("Partition capacities must be positive and sum to M")

    moved_ops = sum(a != b for a, b in zip(cur_labels, orig_labels))
    initial_metrics = best_metrics = evaluate(cur_bins, cur_caps, cur_e)
    p99_lim = worst_lim = tard_lim = None
    if tail_tol is not None:
        ddl_ref = float(net.sink_deadlines.max().item())
        p99_lim = max(initial_metrics["p99"] * (1.0 + tail_tol), ddl_ref)
        worst_lim = max(initial_metrics["worst"] * (1.0 + tail_tol), ddl_ref)
        tard_lim = initial_metrics["mean_tardiness"] * (1.0 + tail_tol) + 1e-9

    def guard_ok(m):
        return tail_tol is None or (
            all(math.isfinite(m[k]) for k in ("mean", "p99", "worst", "mean_tardiness"))
            and m["p99"] <= p99_lim and m["worst"] <= worst_lim and m["mean_tardiness"] <= tard_lim)

    best_key = metric_key(best_metrics)
    search_trace = []
    for r in range(1, rounds + 1):
        if best_key[:2] == (0., 0.) or len(cur_keys) < 2:
            break
        P = len(cur_keys)
        assign_w = F.one_hot(cur_bins, P).to(net.dtype).detach().requires_grad_(True)
        caps_t = net.e_init.new_tensor(cur_caps)
        old_tau = net.tau
        try:
            net.tau = tau
            rollout = net.rollout_multi_hp(
                validation, cur_e, *window, relaxed=True, cap_override=caps_t,
                assign_probs=assign_w, collect_deadline_snapshots=objective == "workload_debt",
                **switch)
        finally:
            net.tau = old_tau
        loss = compute_multi_hp_loss(rollout, net.sink_deadlines, objective, beta, mean_weight)
        if not loss.requires_grad or not torch.isfinite(loss):
            break
        loss.backward()
        grad = assign_w.grad
        if grad is None or not grad.isfinite().all():
            break
        # The source has zero delta, so a negative minimum always changes bins.
        cur_g = grad.gather(1, cur_bins[:, None])
        deltas, dsts = (grad - cur_g).min(dim=1)
        candidates = sorted(("move", delta, i, int(cur_bins[i]), int(dsts[i]))
                            for i, delta in enumerate(deltas.tolist()) if delta < 0)[:top_k]
        if top_k_swap:
            diff_to_other = grad[:, cur_bins] - cur_g
            swap_delta = diff_to_other + diff_to_other.T
            rows, cols = ((cur_bins[:, None] != cur_bins) & (swap_delta < 0)).triu(1).nonzero(as_tuple=True)
            used = set()
            for delta, i, j in sorted(zip(swap_delta[rows, cols].tolist(), rows.tolist(), cols.tolist())):
                if i not in used and j not in used:
                    candidates.append(("swap", delta, i, j))
                    used.update((i, j))
                    if len(used) == 2 * top_k_swap:
                        break
        best_cand = None
        entry = dict(round=r, accepted=False, tested_count=len(candidates),
                     rejected_by_guard=0, metrics_before=best_metrics)
        for idx, (kind, delta, i, *targets) in enumerate(candidates):
            labels = cur_labels.copy()
            bins = cur_bins.clone()
            keys, caps = cur_keys.copy(), cur_caps.copy()
            if kind == "swap":
                j, = targets
                labels[i], labels[j] = labels[j], labels[i]
                bins[[i, j]] = bins[[j, i]]
                move = dict(kind=kind, ops=[net.op_nodes[i], net.op_nodes[j]],
                            bins=[cur_labels[i], cur_labels[j]], delta_g=delta)
            else:
                src, dst = targets
                labels[i], bins[i] = cur_keys[dst], dst
                move = dict(kind=kind, op=net.op_nodes[i], src=cur_keys[src], dst=cur_keys[dst], delta_g=delta)
            if kind == "move" and cur_labels[i] not in labels:
                occupied = set(labels)
                keys = [k for k in cur_keys if k in occupied]
                compact, caps = legalize_partition(F.one_hot(bins, P).to(net.dtype), caps_t, net.M)
                bins = torch.tensor(compact, dtype=torch.long)

            metrics, e, source = evaluate(bins, caps, cur_e), cur_e, "direct"
            if refit_epochs:
                fitted = refit(labels, keys, caps, cur_e, seed + r * 100 + idx)
                fitted_m = fitted["metrics_after"]
                if guard_ok(fitted_m) and (not guard_ok(metrics) or metric_key(fitted_m) < metric_key(metrics)):
                    metrics, e, source = fitted["metrics_after"], deadlines(fitted), "refit"
                    # A capacity/deadline refit can compact other previously idle bins.
                    keys = [int(k) for k in fitted["cap_map"]]
                    caps = list(fitted["cap_map"].values())
                    bins = bin_indices(labels, keys)

            key = metric_key(metrics)
            if not guard_ok(metrics):
                entry["rejected_by_guard"] += 1
            elif best_cand is None or key < best_cand[0]:
                best_cand = (key, move, source, metrics, (labels, keys, bins, caps, e))

        if candidates:
            search_trace.append(entry)
        if best_cand is None:
            break
        key, move, source, metrics, best_state = best_cand
        accepted = key < best_key
        entry.update(accepted=accepted, source=source)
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
        **net._partition_result(cur_bins.tolist(), cur_caps, f"ls_{refit_mode}", cur_keys),
        "mode": net.mode, "moved_ops": moved_ops,
        "e_i": dict(zip(net.op_nodes, cur_e.tolist())),
        "e_overrides": dict(zip(net.op_nodes, (cur_e / net.time_scale).tolist())),
        "metrics_before": initial_metrics, "metrics_after": best_metrics,
        "search_trace": search_trace, "rounds_accepted": sum(row["accepted"] for row in search_trace),
        "wall_time_s": time.perf_counter() - t0,
        "config": dict(graph_path=net.graph_path, M=net.M, time_scale=net.time_scale,
                       T_hp=net.T_hp / net.time_scale, e_max_mode=net.e_max_mode,
                       rounds=rounds, top_k=top_k, refit_epochs=refit_epochs, refit_lr=refit_lr,
                       top_k_swap=top_k_swap, tail_tol=tail_tol, p99_lim=p99_lim, worst_lim=worst_lim,
                       refit_mode=refit_mode, seed=seed, batch_size=validation[0]["op_workload"].shape[0],
                       n_warm_up=n_warm_up, num_hp_eval=num_hp_eval, n_drain=n_drain,
                       objective=objective, beta=beta, mean_weight=mean_weight, tau=tau,
                       use_swt_lat=use_swt_lat,
                       swt_lat_per_core_s=per_core / net.time_scale if use_swt_lat else None),
    }
    net.result = result
    return result
