from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Mapping

import networkx as nx
import pyro
import pyro.distributions as dist
import torch
from torch import Tensor

from cfgs.hardware.hw_params import FLOPS_PER_CORE
from .dist_custom import TruncatedNormal
from .validate_sim import apply_task_partition, load_graph, load_table, partition_groups, sensor_parameters


def build_synthetic_4node_dag() -> nx.DiGraph:
    """Four executing tasks plus a virtual sink. Native units are ms and core-ms."""
    graph = nx.DiGraph(M=4, T_hp=100., time_unit="ms")
    graph.add_node("src", type="src", offset=0., exp_comp_t=1.)
    for name, work, lower, ddl, factors in (
        ("A", 6., 4.2, 9.2, [1., 8 / 6]),
        ("B", 2., 5.5, 5.5, [1.]),
        ("C", 6., 9.9, 9.9, [1.]),
    ):
        graph.add_node(name, type="op", offset=0., ert=0., partition=0,
                       flops=work * FLOPS_PER_CORE, var_factor=factors,
                       e_min=lower, e_max=ddl, ddl=ddl)
    graph.add_node("sink", type="sink", offset=0., ddl=10.)
    graph.add_edges_from([("src", "A"), ("src", "B"), ("A", "C"), ("B", "C"), ("C", "sink")])
    return graph


class SchedulerBase:
    """Fixed task columns, then virtual sinks. Times scale from native graph units.

    For a seconds graph use time_scale=1000 to work in ms. Deadlines and ERTs
    are relative to each operator's offset. Work is measured in core-time.
    """

    def __init__(self, graph: nx.DiGraph | dict | str | Path, M: int | None = None,
                 cap_map: Mapping | None = None, time_scale: float = 1.,
                 dtype: torch.dtype = torch.float64, T_hp: float | None = None,
                 e_max_mode: str = "ddl", task_partition: Mapping[str, int] | None = None,
                 swt_lat_per_core: float = 0., guided_spec: Mapping | None = None):
        if time_scale <= 0:
            raise ValueError("time_scale must be positive")
        if e_max_mode not in ("ddl", "sink_ddl"):
            raise ValueError("e_max_mode must be 'ddl' or 'sink_ddl'")
        self.graph_path = str(graph) if isinstance(graph, (str, Path)) else None
        self.e_max_mode = e_max_mode
        self.graph = load_graph(graph)
        self.guided_spec = guided_spec
        self.task_partition = task_partition
        self.swt_lat_per_core = float(swt_lat_per_core) * time_scale
        if task_partition is not None:
            self.graph = apply_task_partition(self.graph, task_partition)
        raw_T_hp = self.graph.graph.get("T_hp", 0.1) if T_hp is None else T_hp
        if not raw_T_hp > 0:
            raise ValueError("T_hp must be positive")
        self.T_hp = float(raw_T_hp) * time_scale
        self.M = self.graph.graph.get("M", 256) if M is None else M
        self.cap_map = cap_map
        self.time_scale = time_scale
        self.dtype = dtype
        nodes = self.graph.nodes
        topo = list(nx.topological_sort(self.graph))
        self.src_nodes = [n for n in topo if nodes[n]["type"] == "src"]
        self.op_nodes = [n for n in topo if nodes[n]["type"] == "op"]
        self.sink_nodes = [n for n in topo if nodes[n]["type"] == "sink"]
        self.num_src, self.num_mids, self.num_sink = map(len, (self.src_nodes, self.op_nodes, self.sink_nodes))
        self.num_tasks = self.num_src + self.num_mids
        self.node_list = self.src_nodes + self.op_nodes + self.sink_nodes
        self.node_map = {n: i for i, n in enumerate(self.node_list)}
        self.adj_mat = torch.zeros(self.num_tasks, self.num_tasks, dtype=dtype)
        for src, dst in self.graph.edges:
            if nodes[dst]["type"] != "sink":
                self.adj_mat[self.node_map[dst], self.node_map[src]] = 1
        self.in_degree = self.adj_mat.sum(-1)
        self.sink_preds = [[self.node_map[p] for p in self.graph.predecessors(n)] for n in self.sink_nodes]
        if not self.sink_preds or not all(self.sink_preds):
            raise ValueError("Expected sinks with predecessors")

        def times(names, key, fallback=None):
            return torch.tensor([nodes[n].get(key, nodes[n].get(fallback, 0.)) for n in names],
                                dtype=dtype) * time_scale

        self.src_offsets = times(self.src_nodes, "offset")
        self.op_offsets = times(self.op_nodes, "offset")
        self.ert = times(self.op_nodes, "ert")
        self.e_init = times(self.op_nodes, "ddl")
        self.e_min = times(self.op_nodes, "e_min", "ert")
        self.e_max = times(self.op_nodes, "e_max", "ddl")
        self.sink_offsets = times(self.sink_nodes, "offset")
        self.sink_deadlines = times(self.sink_nodes, "ddl")
        if e_max_mode == "sink_ddl":
            sink_abs_ddl = {
                n: float(nodes[n].get("offset", 0.) + nodes[n]["ddl"]) * time_scale
                for n in self.sink_nodes
            }
            updated = self.e_max.clone()
            for i, n in enumerate(self.op_nodes):
                desc = [x for x in nx.descendants(self.graph, n) if x in sink_abs_ddl]
                if desc:
                    op_off = float(nodes[n].get("offset", 0.)) * time_scale
                    tightest = min(sink_abs_ddl[x] - op_off for x in desc)
                    updated[i] = max(float(self.e_init[i].item()), tightest)
            self.e_max = updated
        if (self.e_min > self.e_max).any():
            raise ValueError("Empty operator deadline interval")
        groups = partition_groups(self.graph, cap_map, self.M)
        self.partition_caps: list[int] = [cap for cap, _ in groups.values()]
        self.partition_ids: list[int] = ([int(k) for k in groups]
                                         if all(k.lstrip("-").isdigit() for k in groups)
                                         else list(range(len(groups))))
        self.partitions = [(cap, torch.tensor([self.node_map[n] - self.num_src for n in names],
                                              dtype=torch.long))
                           for cap, names in groups.values()]
        self.sources = [self._sensor(nodes[n]) for n in self.src_nodes]
        self.loads = []
        for n in self.op_nodes:
            values, probs = load_table(nodes[n])
            work = torch.as_tensor(values, dtype=dtype) * (time_scale / FLOPS_PER_CORE)
            self.loads.append((work, dist.Categorical(probs=torch.as_tensor(probs, dtype=dtype))))

    @classmethod
    def from_guided_spec(cls, spec_path_or_dict, time_scale=1., T_hp=None, use_swt_lat=True,
                         swt_lat_per_core=None, **kwargs):
        spec = (spec_path_or_dict if isinstance(spec_path_or_dict, Mapping)
                else json.loads(Path(spec_path_or_dict).read_text()))
        if swt_lat_per_core is None:
            swt_lat_per_core = spec.get("swt_lat_per_core_s", 0.)
        kwargs.setdefault("graph", spec["graph_path"])
        kwargs.setdefault("M", spec["total_cores"])
        kwargs.setdefault("task_partition", spec["task_partition"])
        kwargs.setdefault("cap_map", spec["cap_map"])
        return cls(time_scale=time_scale, T_hp=T_hp, guided_spec=spec,
                   swt_lat_per_core=swt_lat_per_core if use_swt_lat else 0., **kwargs)

    def _sensor(self, node: dict) -> Tensor | dist.Normal | TruncatedNormal:
        loc, scale, a, b, truncate = sensor_parameters(node)
        loc = torch.tensor(loc * self.time_scale, dtype=self.dtype)
        scale = torch.tensor(scale * self.time_scale, dtype=self.dtype)
        if scale <= 0:
            return loc
        if not truncate:
            return dist.Normal(loc, scale)
        lower, upper = loc + a * scale, loc + b * scale
        if upper <= lower:
            return loc
        return TruncatedNormal(loc, scale, lower, upper)

    def sample_inputs(self, batch_size: int = 1, seed: int | None = None,
                      use_pyro: bool = False) -> dict[str, Tensor]:
        """All three fields have shape [batch, num_tasks], zero outside their kind."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        def draw(name, distribution):
            batched = distribution.expand((batch_size,))
            return pyro.sample(name, batched.to_event(1)) if use_pyro else batched.sample()

        with torch.random.fork_rng(devices=[]) if seed is not None else nullcontext():
            if seed is not None:
                torch.random.default_generator.manual_seed(seed)
            duration = torch.zeros(batch_size, self.num_tasks, dtype=self.dtype)
            finish = torch.zeros_like(duration)
            work = torch.zeros_like(duration)
            for i, sensor in enumerate(self.sources):
                sample = sensor if isinstance(sensor, Tensor) else draw(f"src_{i}", sensor)
                duration[:, i] = sample.clamp_min(0)
            finish[:, :self.num_src] = self.src_offsets + duration[:, :self.num_src]
            for i, (values, distribution) in enumerate(self.loads, self.num_src):
                work[:, i] = values[0] if values.numel() == 1 else values[draw(f"load_{i}", distribution)]
        return {"src_duration": duration, "src_finish": finish, "op_workload": work}

    def sample_multi_hp_inputs(self, num_hp: int, batch_size: int = 1,
                               seed: int | None = None) -> list[dict[str, Tensor]]:
        if num_hp < 1 or batch_size < 1:
            raise ValueError("num_hp and batch_size must be positive")
        return [self.sample_inputs(batch_size, None if seed is None else seed + c)
                for c in range(num_hp)]

    def get_sink_metadata(self) -> dict:
        return {"indices": [self.node_map[n] for n in self.sink_nodes],
                "offsets": self.sink_offsets, "deadlines": self.sink_deadlines,
                "predecessors": dict(zip(self.sink_nodes, self.sink_preds))}


def draw_computational_graph(model):
    """Optional Pyro visualization, with Graphviz needed only at call time."""
    import graphviz

    return pyro.render_model(model, render_params=True)
