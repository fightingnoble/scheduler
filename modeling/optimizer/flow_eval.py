from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Mapping

import networkx as nx
import numpy as np
import torch
from torch import Tensor

from cfgs.hardware.hw_params import FLOPS_PER_CORE
from .dag_flow import DAGCompletionTransform, build_dag_completion_flow
from .dist_custom import TruncatedNormal
from .validate_sim import load_graph, load_table, sensor_parameters


DEFAULT_TARGET = "Lidar_based_3dDet_0_0"


def extract_ancestor_subgraph(graph_source: str | Path | dict | nx.DiGraph,
                              target: str = DEFAULT_TARGET) -> nx.DiGraph:
    """Extract the target operator and all ancestor src/op nodes."""
    graph = load_graph(graph_source)
    if target not in graph:
        raise KeyError(f"Target node {target!r} not found in graph")
    keep = {target} | nx.ancestors(graph, target)
    return graph.subgraph(keep).copy()


def _lognormal_from_moments(mean: float, var: float, eps: float = 1e-12) -> tuple[float, float]:
    """Match positive mean and variance to LogNormal(mu, sigma)."""
    m = max(float(mean), eps)
    v = max(float(var), 0.0)
    sigma2 = math.log1p(v / (m * m))
    sigma = max(math.sqrt(sigma2), 1e-6)
    mu = math.log(m) - 0.5 * sigma2
    return mu, sigma


def _sensor_dist_and_moments(node: dict, time_scale: float, dtype: torch.dtype) -> tuple[TruncatedNormal | None, float, float, float]:
    """Return TruncatedNormal (before clamp_min(0)), clamped mean, var, and point mass."""
    loc, scale, a, b, truncate = sensor_parameters(node)
    loc_s = float(loc) * time_scale
    scale_s = float(scale) * time_scale
    if scale_s <= 0.0:
        val = max(loc_s, 0.0)
        return None, val, 0.0, val
    if not truncate:
        a, b = -6.0, 6.0
    lower = torch.tensor(loc_s + a * scale_s, dtype=dtype)
    upper = torch.tensor(loc_s + b * scale_s, dtype=dtype)
    dist_tn = TruncatedNormal(
        torch.tensor(loc_s, dtype=dtype),
        torch.tensor(scale_s, dtype=dtype),
        lower,
        upper,
    )
    # Estimate clamped (X >= 0) moments deterministically via fine midpoint quadrature.
    grid = torch.linspace(lower.item(), upper.item(), 4001, dtype=dtype)
    mids = 0.5 * (grid[:-1] + grid[1:])
    dx = grid[1:] - grid[:-1]
    weights = dist_tn.log_prob(mids).exp() * dx
    weights = weights / weights.sum()
    clamped = mids.clamp_min(0.0)
    mean = (weights * clamped).sum().item()
    var = (weights * (clamped - mean).square()).sum().item()
    return dist_tn, mean, var, max(loc_s, 0.0)


def _sensor_cdf(dist_tn: TruncatedNormal | None, point_val: float, x: Tensor) -> Tensor:
    """Exact CDF of clamp_min(X, 0) evaluated at tensor x."""
    if dist_tn is None:
        return (x >= point_val).to(x.dtype)
    return torch.where(x < 0.0, torch.zeros_like(x), dist_tn.cdf(x))


def _ks_distance(samples: np.ndarray, cdf_fn, tol: float = 1e-9) -> float:
    """One-sample KS distance with cluster brackets for discrete atoms and float64 ULPs."""
    ordered = np.sort(samples)
    n = float(ordered.size)
    if n == 0:
        return 0.0
    splits = np.flatnonzero(np.diff(ordered) > tol) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits - 1, [ordered.size - 1]))
    ecdf_lo = starts / n
    ecdf_hi = (ends + 1) / n
    lo_t = torch.as_tensor(ordered[starts] - tol, dtype=torch.float64)
    hi_t = torch.as_tensor(ordered[ends] + tol, dtype=torch.float64)
    cdf_lo = cdf_fn(lo_t).numpy()
    cdf_hi = cdf_fn(hi_t).numpy()
    return float(np.maximum(np.abs(ecdf_hi - cdf_hi), np.abs(ecdf_lo - cdf_lo)).max())


def _two_sample_ks(a: np.ndarray, b: np.ndarray, tol: float = 1e-9) -> float:
    """Two-sample KS statistic bracketing float64 ULPs within tol."""
    sa = np.sort(a)
    sb = np.sort(b)
    merged = np.sort(np.concatenate((sa, sb)))
    splits = np.flatnonzero(np.diff(merged) > tol) + 1
    ends = np.concatenate((splits - 1, [merged.size - 1]))
    probe = merged[ends] + tol
    cdf_a = np.searchsorted(sa, probe, side="right") / sa.size
    cdf_b = np.searchsorted(sb, probe, side="right") / sb.size
    return float(np.abs(cdf_a - cdf_b).max())


def _sample_stats(samples: np.ndarray, deadline: float) -> dict[str, float]:
    return {
        "mean": float(np.mean(samples)),
        "p95": float(np.quantile(samples, 0.95, method="higher")),
        "p99": float(np.quantile(samples, 0.99, method="higher")),
        "worst": float(np.max(samples)),
        "tail_prob": float(np.mean(samples > deadline)),
    }


def _invert_cdf(cdf_fn, prob: float, lo: float, hi: float, iters: int = 80) -> float:
    """Bisect an increasing analytical CDF to compute quantiles."""
    a, b = float(lo), float(hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        val = float(cdf_fn(torch.tensor([mid], dtype=torch.float64)).item())
        if val < prob:
            a = mid
        else:
            b = mid
    return 0.5 * (a + b)


def _node_exact_cdf_expr(idx: int, t: Tensor, loads_row: Tensor, releases: Tensor,
                         rates: Tensor, preds: list[list[int]],
                         sensors: dict[int, tuple[TruncatedNormal | None, float]]) -> Tensor:
    """Exact P(F_idx <= t | fixed op loads) for a tree/join DAG with independent roots."""
    if idx in sensors:
        dist_tn, pt = sensors[idx]
        return _sensor_cdf(dist_tn, pt, (t - releases[idx]) * rates[idx])
    rem = t - loads_row[idx] / rates[idx]
    prob = (rem >= releases[idx]).to(t.dtype)
    for p in preds[idx]:
        prob = prob * _node_exact_cdf_expr(p, rem, loads_row, releases, rates, preds, sensors)
    return prob


def _has_independent_ancestor_subgraphs(preds: list[list[int]], node_idx: int) -> bool:
    """Verify predecessors of each join have disjoint ancestor sets (exact product rule)."""
    memo: dict[int, set[int]] = {}

    def ancestors(i: int) -> set[int]:
        if i not in memo:
            s = {i}
            for p in preds[i]:
                s |= ancestors(p)
            memo[i] = s
        return memo[i]

    for i in range(node_idx + 1):
        seen: set[int] = set()
        for p in preds[i]:
            anc = ancestors(p)
            if seen & anc:
                return False
            seen |= anc
    return True


def evaluate_lidar_flow(graph_source: str | Path | dict | nx.DiGraph,
                        target: str = DEFAULT_TARGET,
                        time_scale: float = 1000.0,
                        num_mc: int = 50000,
                        seed: int = 0,
                        rate_mode: str = "mean",
                        rates_override: Mapping[str, float] | None = None,
                        deadline: float | None = None) -> dict:
    """Compare exact mixture Flow, moment-matched LogNormal surrogate Flow, and MC."""
    if rate_mode not in ("mean", "max"):
        raise ValueError("rate_mode must be 'mean' or 'max'")
    if num_mc < 1:
        raise ValueError("num_mc must be positive")
    dtype = torch.float64
    sub = extract_ancestor_subgraph(graph_source, target)
    topo = list(nx.topological_sort(sub))
    node_idx = {n: i for i, n in enumerate(topo)}
    preds = [[node_idx[p] for p in sub.predecessors(n)] for n in topo]
    target_idx = node_idx[target]
    if not _has_independent_ancestor_subgraphs(preds, target_idx):
        raise ValueError("Exact product CDF requires disjoint predecessor ancestor sets")

    releases_list: list[float] = []
    rates_list: list[float] = []
    node_means: list[float] = []
    node_vars: list[float] = []
    sensors: dict[int, tuple[TruncatedNormal | None, float]] = {}
    op_indices: list[int] = []
    op_tables: list[tuple[list[float], list[float]]] = []
    node_specs: dict[str, dict] = {}

    for i, name in enumerate(topo):
        d = sub.nodes[name]
        offset = float(d.get("offset", 0.0)) * time_scale
        if d["type"] == "src":
            dist_tn, mean, var, pt = _sensor_dist_and_moments(d, time_scale, dtype)
            sensors[i] = (dist_tn, pt)
            releases_list.append(offset)
            rates_list.append(1.0)
            node_means.append(mean)
            node_vars.append(var)
            node_specs[name] = {
                "type": "src",
                "release_ms": offset,
                "rate": 1.0,
                "mean_ms": mean,
                "var_ms2": var,
            }
        elif d["type"] == "op":
            ert = float(d.get("ert", 0.0)) * time_scale
            ddl = float(d["ddl"]) * time_scale
            release = offset + ert
            vals_raw, probs_raw = load_table(d)
            vals = [float(v) * (time_scale / FLOPS_PER_CORE) for v in vals_raw]
            probs = [float(p) for p in probs_raw]
            prob_sum = sum(probs)
            probs = [p / prob_sum for p in probs]
            mean_w = sum(v * p for v, p in zip(vals, probs))
            var_w = sum(p * (v - mean_w) ** 2 for v, p in zip(vals, probs))
            if rates_override and name in rates_override:
                rate = float(rates_override[name])
            else:
                window = max(ddl - ert, 1e-9)
                ref_w = mean_w if rate_mode == "mean" else max(vals)
                rate = ref_w / window
            if not (math.isfinite(rate) and rate > 0.0):
                raise ValueError(f"Invalid rate for operator {name}: {rate}")
            op_indices.append(i)
            op_tables.append((vals, probs))
            releases_list.append(release)
            rates_list.append(rate)
            node_means.append(mean_w)
            node_vars.append(var_w)
            node_specs[name] = {
                "type": "op",
                "release_ms": release,
                "ddl_ms": offset + ddl,
                "rate_cores": rate,
                "work_values_core_ms": vals,
                "probs": probs,
                "mean_work_core_ms": mean_w,
                "var_work_core_ms2": var_w,
            }
        else:
            raise ValueError(f"Unexpected node type {d['type']!r} in ancestor subgraph")

    releases = torch.tensor(releases_list, dtype=dtype)
    rates = torch.tensor(rates_list, dtype=dtype)
    target_node = sub.nodes[target]
    sink_deadline = (float(target_node.get("offset", 0.0)) + float(target_node["ddl"])) * time_scale if deadline is None else float(deadline)

    # Enumerate exact discrete combinations across all operators.
    combo_ranges = [range(len(vals)) for vals, _ in op_tables]
    combos: list[Tensor] = []
    combo_probs: list[float] = []
    for choice in itertools.product(*combo_ranges):
        p = 1.0
        load_vec = torch.zeros(len(topo), dtype=dtype)
        for op_pos, state_idx in enumerate(choice):
            vals, probs = op_tables[op_pos]
            load_vec[op_indices[op_pos]] = vals[state_idx]
            p *= probs[state_idx]
        combos.append(load_vec)
        combo_probs.append(p)
    combo_probs_t = torch.tensor(combo_probs, dtype=dtype)
    prob_sum = float(combo_probs_t.sum().item())

    # Exact mixture CDF using DAG-structure product formula (matches DAGCompletionTransform).
    def mixture_cdf(t: Tensor) -> Tensor:
        total = torch.zeros_like(t, dtype=dtype)
        for load_vec, prob in zip(combos, combo_probs):
            total = total + prob * _node_exact_cdf_expr(
                target_idx, t, load_vec, releases, rates, preds, sensors
            )
        return total.clamp(0.0, 1.0)

    # Exact mixture mean via numerical integration of survival function P(F_sink > t).
    max_sensor_hi = [
        (dist_tn.upper.item() if dist_tn is not None else pt) for dist_tn, pt in sensors.values()
    ]
    support_hi = releases_list[target_idx] + max(max_sensor_hi, default=0.0) + sum(
        max(vals) / rates_list[idx] for idx, (vals, _) in zip(op_indices, op_tables)
    ) + 1.0
    support_lo = releases_list[target_idx]
    grid = torch.linspace(support_lo, support_hi, 8001, dtype=dtype)
    mids = 0.5 * (grid[:-1] + grid[1:])
    dx = grid[1:] - grid[:-1]
    exact_mean = support_lo + float(((1.0 - mixture_cdf(mids)) * dx).sum().item())
    exact_p95 = _invert_cdf(mixture_cdf, 0.95, support_lo, support_hi)
    exact_p99 = _invert_cdf(mixture_cdf, 0.99, support_lo, support_hi)
    exact_tail_prob = float((1.0 - mixture_cdf(torch.tensor([sink_deadline], dtype=dtype))).item())

    # True joint Monte Carlo pushed through DAGCompletionTransform.
    transform = DAGCompletionTransform(preds, releases, rates)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x_mc = torch.zeros(num_mc, len(topo), dtype=dtype)
        for idx, (dist_tn, pt) in sensors.items():
            if dist_tn is None:
                x_mc[:, idx] = pt
            else:
                x_mc[:, idx] = dist_tn.sample((num_mc,)).clamp_min(0.0)
        for idx, (vals, probs) in zip(op_indices, op_tables):
            vals_t = torch.tensor(vals, dtype=dtype)
            choice = torch.distributions.Categorical(probs=torch.tensor(probs, dtype=dtype)).sample((num_mc,))
            x_mc[:, idx] = vals_t[choice]
        y_mc = transform(x_mc)
        # Verify exact bijection roundtrip on a small slice.
        bijection_max_err = float((transform.inv(y_mc[:256]) - x_mc[:256]).abs().max().item())

    mc_sink = y_mc[:, target_idx].numpy()
    mc_stats = _sample_stats(mc_sink, sink_deadline)
    mixture_ks = _ks_distance(mc_sink, mixture_cdf)

    # Also verify exact conditional DAGCompletionTransform Flow log_prob on strictly positive paths.
    cond_flow_checks = []
    for k in range(min(3, len(combos))):
        load_vec = combos[k]
        # Construct one strictly interior sample per sensor.
        x_pos = load_vec.clone().unsqueeze(0)
        lp_sensor = 0.0
        for idx, (dist_tn, pt) in sensors.items():
            if dist_tn is not None:
                mid = (max(0.0, dist_tn.lower.item()) + dist_tn.upper.item()) * 0.5
                val = torch.tensor(mid, dtype=dtype)
                x_pos[0, idx] = val
                lp_sensor += float(dist_tn.log_prob(val).item())
        y_pos = transform(x_pos)
        logdet = float(transform.log_abs_det_jacobian(x_pos, y_pos).item())
        cond_flow_checks.append({
            "combo_index": k,
            "flow_log_prob_sensors": lp_sensor - logdet,
            "bijection_err": float((transform.inv(y_pos) - x_pos).abs().max().item()),
        })

    # Continuous moment-matched LogNormal surrogate Flow (5D DAGCompletionTransform).
    ln_locs = []
    ln_scales = []
    for m_i, v_i in zip(node_means, node_vars):
        mu, sigma = _lognormal_from_moments(m_i, v_i)
        ln_locs.append(mu)
        ln_scales.append(sigma)
    base_ln = torch.distributions.Independent(
        torch.distributions.LogNormal(
            torch.tensor(ln_locs, dtype=dtype),
            torch.tensor(ln_scales, dtype=dtype),
        ),
        1,
    )
    surrogate_flow = build_dag_completion_flow(base_ln, preds, releases, rates)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 1)
        y_surr = surrogate_flow.sample((num_mc,))
    surr_sink = y_surr[:, target_idx].numpy()
    surr_stats = _sample_stats(surr_sink, sink_deadline)
    # Evaluate surrogate log_prob on strictly positive interior of MC samples (sensor > 0).
    pos_mask = (x_mc > 0.0).all(-1)
    if pos_mask.any():
        surr_lp = surrogate_flow.log_prob(y_mc[pos_mask])
        surr_mean_lp = float(surr_lp.mean().item())
        surr_lp_frac = float(pos_mask.to(dtype).mean().item())
    else:
        surr_mean_lp = float("nan")
        surr_lp_frac = 0.0
    # Also evaluate surrogate log_prob on its own samples (always strictly positive).
    surr_self_lp = float(surrogate_flow.log_prob(y_surr).mean().item())
    surr_ks = _two_sample_ks(mc_sink, surr_sink)

    return {
        "graph_path": str(graph_source) if isinstance(graph_source, (str, Path)) else None,
        "target": target,
        "nodes": topo,
        "edges": [[topo[p], topo[i]] for i, row in enumerate(preds) for p in row],
        "time_scale": time_scale,
        "rate_mode": rate_mode,
        "deadline_ms": sink_deadline,
        "num_mc": num_mc,
        "seed": seed,
        "num_discrete_combos": len(combos),
        "combo_prob_sum": prob_sum,
        "node_specs": node_specs,
        "bijection_max_err": bijection_max_err,
        "conditional_flow_checks": cond_flow_checks,
        "monte_carlo": mc_stats,
        "exact_mixture_flow": {
            "mean": exact_mean,
            "p95": exact_p95,
            "p99": exact_p99,
            "tail_prob": exact_tail_prob,
            "ks_vs_mc": mixture_ks,
            "tail_prob_abs_err_vs_mc": abs(exact_tail_prob - mc_stats["tail_prob"]),
            "mean_abs_err_vs_mc": abs(exact_mean - mc_stats["mean"]),
        },
        "lognormal_surrogate_flow": {
            **surr_stats,
            "ks_vs_mc": surr_ks,
            "tail_prob_abs_err_vs_mc": abs(surr_stats["tail_prob"] - mc_stats["tail_prob"]),
            "mean_abs_err_vs_mc": abs(surr_stats["mean"] - mc_stats["mean"]),
            "mean_log_prob_on_positive_mc": surr_mean_lp,
            "positive_mc_fraction": surr_lp_frac,
            "mean_log_prob_on_self": surr_self_lp,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate E4 real-subgraph DAGCompletionTransform Flow")
    parser.add_argument("--graph", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--time-scale", type=float, default=1000.0)
    parser.add_argument("--num-mc", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rate-mode", choices=["mean", "max"], default="mean")
    parser.add_argument("--rates", type=json.loads, help="Optional JSON mapping op names to core rates")
    parser.add_argument("--deadline-ms", type=float)
    args = parser.parse_args()
    report = evaluate_lidar_flow(
        args.graph,
        target=args.target,
        time_scale=args.time_scale,
        num_mc=args.num_mc,
        seed=args.seed,
        rate_mode=args.rate_mode,
        rates_override=args.rates,
        deadline=args.deadline_ms,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "target": report["target"],
        "deadline_ms": report["deadline_ms"],
        "combo_prob_sum": report["combo_prob_sum"],
        "monte_carlo": report["monte_carlo"],
        "exact_mixture_flow": report["exact_mixture_flow"],
        "lognormal_surrogate_flow": report["lognormal_surrogate_flow"],
    }, indent=2))


if __name__ == "__main__":
    main()
