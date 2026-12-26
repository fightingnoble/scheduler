from __future__ import annotations

import argparse
import copy
import io
import json
import math
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Iterable, Mapping

import networkx as nx
import numpy as np


def _nodes(graph: dict | nx.DiGraph) -> Iterable[tuple[Any, dict]]:
    if isinstance(graph, nx.DiGraph):
        return graph.nodes(data=True)
    nodes = graph["nodes"]
    if isinstance(nodes, dict):
        return nodes.items()
    return ((node["id"], node) for node in nodes)


def load_graph(source: str | Path | dict | nx.DiGraph) -> nx.DiGraph:
    """Read node-link JSON (links or edges) without importing the simulator."""
    if isinstance(source, nx.DiGraph):
        graph = source
    else:
        data = source if isinstance(source, dict) else json.loads(Path(source).read_text())
        graph = nx.DiGraph(**data.get("graph", {}))
        graph.add_nodes_from(_nodes(data))
        for edge in data.get("links", data.get("edges", [])):
            if isinstance(edge, dict):
                graph.add_edge(edge["source"], edge["target"])
            else:
                graph.add_edge(*edge)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Expected a DAG")
    if any(d.get("type") not in ("src", "op", "sink") for _, d in graph.nodes(data=True)):
        raise ValueError("Each node needs type src, op or sink")
    return graph


def export_guided_spec(graph_path, bin_list_pkl_path, out_path=None) -> dict:
    """Translate Guided's offline bin tables to a portable simulator-free spec."""
    from approach.approach_def import MyGraph
    from approach.approach_initiator import get_partition_info, load_graph_from_json
    from cfgs.hardware import BW_DRAM, GLB_BUFFER_SIZE_PER_CORE
    from modeling.hardware.reallocation.static_bound import StaticReallocationBound
    from utils import load_pickle

    *graph_args, pid2name = load_graph_from_json(str(graph_path), 1.)
    graph = MyGraph(*graph_args)
    count, caps, _, groups, _ = get_partition_info(load_pickle(bin_list_pkl_path), graph, pid2name)
    ops = graph_args[1]
    tasks = {str(n): i for i, group in enumerate(groups) for n in group if n in ops}
    if len(tasks) != len(ops):
        raise ValueError("Guided bins do not cover every operator")
    bound = StaticReallocationBound(BW_DRAM, GLB_BUFFER_SIZE_PER_CORE)
    spec = dict(graph_path=str(graph_path), bin_list_path=str(bin_list_pkl_path),
                total_cores=int(sum(caps)), num_bins=count,
                cap_map={str(i): int(c) for i, c in enumerate(caps)},
                task_partition=tasks, swt_lat_per_core_s=bound.upper_bound(1))
    if out_path is not None:
        Path(out_path).write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")
    return spec


def _apply_op_values(graph_dict_or_nx, overrides, field, convert):
    result = copy.deepcopy(graph_dict_or_nx)
    ops = {str(n): d for n, d in _nodes(result) if d["type"] == "op"}
    ids = {str(d["node_id"]): d for d in ops.values() if "node_id" in d}
    for key, value in overrides.items():
        node = ops.get(str(key)) or ids.get(str(key))
        if node is None:
            raise KeyError(f"Unknown operator {key}")
        node[field] = convert(value)
    return result


def apply_e_overrides(graph_dict_or_nx: dict | nx.DiGraph, e_overrides: Mapping) -> dict | nx.DiGraph:
    """Apply relative deadlines in native graph units to a private copy."""
    return _apply_op_values(graph_dict_or_nx, e_overrides, "ddl", float)


def apply_task_partition(graph_dict_or_nx, task_partition: Mapping[str, int]):
    return _apply_op_values(graph_dict_or_nx, task_partition, "partition", int)


def partition_groups(graph: nx.DiGraph, cap_map: Mapping | None, default_cap: int) -> dict:
    """Without a capacity map all operators share one pool."""
    caps = {str(k): int(v) for k, v in (cap_map or {}).items()}
    groups = {k: (cap, []) for k, cap in caps.items()}
    for n, d in graph.nodes(data=True):
        if d["type"] == "op":
            key = str(d.get("partition", 0)) if caps else "0"
            cap = caps.get(key, default_cap)
            groups.setdefault(key, (cap, []))[1].append(n)
    for key, (cap, _) in groups.items():
        if cap < 1:
            raise ValueError(f"Invalid capacity for partition {key}")
    order = sorted(groups, key=lambda k: (0, int(k)) if k.lstrip("-").isdigit() else (1, k))
    return {k: groups[k] for k in order}


def distribution_info(node: dict) -> dict:
    info = node.get("var_dist") or node.get("dist_info") or {}
    return info if isinstance(info, dict) else info.to_dict()


def sensor_parameters(node: dict) -> tuple[float, float, float, float, bool]:
    """Standardized bounds and native duration parameters, including point masses."""
    info = distribution_info(node)
    base = node.get("flops", node.get("exp_comp_t", node.get("duration", 0.)))
    loc, scale = info.get("loc", base), info.get("scale", 0.)
    a, b = info.get("a", -3.), info.get("b", 3.)
    truncate = info.get("truncate", True)
    if scale <= 0 or (truncate and loc + a * scale >= loc + b * scale):
        scale = 0.
    return loc, scale, a, b, truncate


def load_table(node: dict) -> tuple[list, list]:
    """Serialized load distributions take precedence over Poisson(1) factors."""
    info = distribution_info(node)
    load = info.get("load_dist", info)
    if "values" in load:
        return load["values"], load["probs"]
    base = node.get("flops", node.get("exp_comp_t", 0.))
    factors = node.get("var_factor")
    if factors is None or len(factors) == 0:
        factors = [1.]
    weights = [math.exp(-math.lgamma(i + 1)) for i in range(len(factors))]
    total = sum(weights)
    return [base * f for f in factors], [w / total for w in weights]


class LightweightCollector:
    """Count missing jobs against all requested hyperperiods, even on early stop."""

    def __init__(self, sink_names: Iterable[str] = (), num_hp: int = 1):
        self.samples = {str(n): [] for n in sink_names}
        self.num_hp = num_hp
        self.late = dict.fromkeys(self.samples, 0)
        self.realloc_count = 0
        self.realloc_total_ld = 0.
        self.realloc_denominator = None

    def record_e2e_finish(self, G: Any, sink_name: str, finish_t: float) -> None:
        name = sink_name.rsplit("_", 1)[0]
        latency = round(finish_t - G.nodes[sink_name]["offset"], 12)
        self.samples.setdefault(name, []).append(latency)
        self.late[name] = self.late.get(name, 0) + int(round(finish_t - G.ddl_map[sink_name], 12) > 0)

    @staticmethod
    def _metrics(values: list, expected: int, late: int) -> dict:
        missing = expected - len(values)
        misses = missing + late
        ordered = sorted(values)

        def percentile(p):
            # Match torch.quantile(..., interpolation="higher") on small samples.
            return ordered[math.ceil(p * (len(values) - 1))] if ordered else None

        return dict(expected_count=expected, completed_count=len(values), missing_count=missing,
                    miss_count=misses, miss_rate=misses / expected if expected else 0.,
                    mean=float(np.mean(values)) if values else None,
                    p95=percentile(.95), p99=percentile(.99), worst=max(values, default=None))

    def summary(self) -> dict:
        values = [x for row in self.samples.values() for x in row]
        count = len(self.samples)
        result = self._metrics(values, count * self.num_hp, sum(self.late.values()))
        result["expected_per_hp"] = count
        denom = self.realloc_denominator
        result.update(realloc_count=self.realloc_count, realloc_total_ld=self.realloc_total_ld,
                      realloc_ratio=self.realloc_total_ld / denom if denom and denom > 0 else 0.)
        result["per_sink"] = {
            n: dict(self._metrics(row, self.num_hp, self.late[n]), samples=row)
            for n, row in self.samples.items()
        }
        return result

    def init_partition_stats(self, partition_id: str, cap: int, base_pwr: float) -> None:
        pass

    def record_task_start(self, process_id: str, start_time: float) -> None:
        pass

    def record_task_finish(self, G: Any, process_id: str, finish_t: float) -> None:
        pass

    def record_realloc(self, partition_id: str, delta_ld: float, task_list: list[str],
                       affected_cores: int | None = None) -> None:
        self.realloc_total_ld += float(delta_ld)

    def record_realloc_num(self, partition_id: str, task_list: list[str]) -> None:
        self.realloc_count += 1

    def record_sched_overhead(self, partition_id: str, elapsed_s: float, swt_lat_s: float) -> None:
        pass

    def record_compute_progress(self, task_name: str, delta_compute_t: float,
                                delta_load: float = None) -> None:
        pass

    def record_period_load_arrival(self, load: float) -> None:
        pass

    def record_idle_capacity(self, idle_ld: float, sys_state: str) -> None:
        pass

    def record_miss(self, timeout_iter: Iterable[tuple[str, float]]) -> None:
        # Exhaust the simulator's lazy iterator. Op timeouts are not sink misses.
        for _ in timeout_iter:
            pass

    def forward_hyperperiod(self, T_hp: float = 1.0) -> None:
        pass


def _simulation_graph(graph: nx.DiGraph, factor: float, base_seed: int, var_en: bool):
    from approach.approach_def import MyGraph
    from modeling.workload_dist import LoadVarDist, SenVarDist

    class SeededGraph(MyGraph):
        # HyperperiodDriver always supplies zero as the base seed.
        def duplicate_for_hyperperiod(self, hp_idx, seed, T_hp=0.1, var_en=False):
            super().duplicate_for_hyperperiod(hp_idx, base_seed + seed, T_hp, var_en)

    edges = {"src": {}, "op": {}, "sink": {}}
    attrs = {"src": {}, "op": {}, "sink": {}}
    for n, d in graph.nodes(data=True):
        kind = d["type"]
        edges[kind][n] = list(graph.successors(n))
        offset = d.get("offset", 0.)
        base = d.get("flops", d.get("exp_comp_t", d.get("duration", 0.)))
        attr = dict(offset=offset, exp_comp_t=base / factor, base_size=1)
        if kind == "src" and var_en:
            loc, scale, a, b, truncate = sensor_parameters(d)
            if scale:
                attr["var_dist"] = SenVarDist(a, b, loc / factor, scale / factor, truncate)
            else:
                attr["exp_comp_t"] = loc / factor
        elif kind != "src":
            attr["ddl"] = offset + d["ddl"]
            if kind == "op":
                values, probs = load_table(d)
                attr.update(ert=offset + d.get("ert", 0.), exp_io_t=0.,
                            var_dist=LoadVarDist(np.asarray(values) / factor, probs))
        attrs[kind][n] = attr
    return SeededGraph(edges["src"], edges["op"], edges["sink"],
                       attrs["op"], attrs["src"], attrs["sink"])


def evaluate_in_approach_sim(graph_source, e_overrides=None, policy="reserv", realloc_mode="off",
                             num_hp=5, var_en=True, cap_map=None, default_cap=None, seed=0,
                             time_norm_factor=None, sim_end_t=None,
                             task_partition: Mapping[str, int] | None = None,
                             use_hw_swt_lat: bool = False, swt_lat_per_core: float | None = None,
                             swt_lat_list: list[float] | None = None) -> dict:
    """Replay native graph times with ideal compute, zero I/O and no dropping."""
    from approach.approach_initiator import initialize_events, instantiate_processors
    from approach.approach_sched import PartitionConfig
    from approach.approach_sim import HyperperiodDriver, run_simulation
    from modeling import sim_time
    from modeling.hardware.selector import create_compute_model

    graph = load_graph(graph_source)
    if task_partition is not None:
        graph = apply_task_partition(graph, task_partition)
    if e_overrides:
        graph = apply_e_overrides(graph, e_overrides)
    period = graph.graph.get("T_hp", 0.1)
    if default_cap is None:
        default_cap = graph.graph.get("M", 256)
    groups = partition_groups(graph, cap_map, default_cap)
    sinks = [n for n, d in graph.nodes(data=True) if d["type"] == "sink"]
    for sink in sinks:
        pred = next(graph.predecessors(sink))
        group = next(group for _, group in groups.values() if pred in group)
        group.append(sink)
    G = _simulation_graph(graph, 1. if time_norm_factor is None else time_norm_factor, seed, var_en)
    collector = LightweightCollector(sinks, num_hp)
    model = create_compute_model("ideal")
    count = len(groups)
    caps = [cap for cap, _ in groups.values()]
    collector.realloc_denominator = sum(caps) * num_hp * period * model.base_power
    if swt_lat_list is None:
        if swt_lat_per_core is not None:
            swt_lat_list = [c * swt_lat_per_core for c in caps]
        elif use_hw_swt_lat:
            from modeling.hardware.reallocation.static_bound import StaticReallocationBound
            bound = StaticReallocationBound()
            swt_lat_list = [bound.upper_bound(c) for c in caps]
        else:
            swt_lat_list = [0.] * count
    if len(swt_lat_list) != count:
        raise ValueError("Expected one switching latency per partition")
    cfg = PartitionConfig(count, caps, [model.base_power] * count,
                          G, mapped_node_list=[nodes for _, nodes in groups.values()],
                          swt_lat_list=swt_lat_list, T_hp=period, compute_model=model,
                          realloc_mode=realloc_mode)
    previous_unit = sim_time.time_unit
    try:
        sim_time.set_time_unit(1e-6, False)
        with redirect_stdout(io.StringIO()):
            events = initialize_events(policy, G, []) | {(0., "external")}
            processors, timers, _ = instantiate_processors(cfg, events, policy, stats_collector=collector)
            for proc in processors[1:]:
                proc.drop_timeout = False
            driver = HyperperiodDriver(processors, timers, G, num_hp, period, var_en, collector)
            if sim_end_t is not None:
                driver.sim_end_t = sim_end_t
            run_simulation(processors, timers, G, num_hp, period, var_en=var_en,
                           hyperperiod_driver=driver)
    finally:
        sim_time.time_unit = previous_unit
    return dict(collector.summary(), num_bins=count, caps=caps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare deadlines in approach_sim")
    parser.add_argument("--graph")
    parser.add_argument("--guided-spec", type=Path)
    parser.add_argument("--params", type=Path)
    parser.add_argument("--use-hw-swt-lat", action="store_true")
    parser.add_argument("--swt-lat-per-core", type=float)
    parser.add_argument("--num-hp", type=int, default=5)
    parser.add_argument("--policy", default="reserv")
    parser.add_argument("--realloc-mode", default="off")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.guided_spec and not (args.graph and args.params):
        parser.error("Provide --guided-spec or both --graph and --params")
    spec = json.loads(args.guided_spec.read_text()) if args.guided_spec else {}
    params = json.loads(args.params.read_text()) if args.params else {}
    config = params.get("config", {})
    graph = args.graph or spec["graph_path"]
    per_core = args.swt_lat_per_core
    if per_core is None:
        per_core = spec.get("swt_lat_per_core_s", config.get("swt_lat_per_core_s"))
    kwargs = dict(policy=args.policy, realloc_mode=args.realloc_mode, num_hp=args.num_hp,
                  seed=args.seed, cap_map=spec.get("cap_map", config.get("cap_map")),
                  task_partition=spec.get("task_partition", config.get("task_partition")),
                  default_cap=spec.get("total_cores", config.get("M")),
                  use_hw_swt_lat=args.use_hw_swt_lat, swt_lat_per_core=per_core)
    with redirect_stdout(io.StringIO()):
        baseline = evaluate_in_approach_sim(graph, **kwargs)
        for key in ("cap_map", "task_partition"):
            if key in params:
                kwargs[key] = params[key]
            elif config.get(key) is not None:
                kwargs[key] = config[key]
        overridden = (evaluate_in_approach_sim(graph, params.get("e_overrides"), **kwargs)
                      if args.params else baseline)
    report = {"baseline": baseline, "overridden": overridden}
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
