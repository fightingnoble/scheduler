from __future__ import annotations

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
from .validate_sim import load_graph, load_table, partition_groups, sensor_parameters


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
                 dtype: torch.dtype = torch.float64):
        if time_scale <= 0:
            raise ValueError("time_scale must be positive")
        self.graph = load_graph(graph)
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
        if (self.e_min > self.e_max).any():
            raise ValueError("Empty operator deadline interval")
        self.sink_offsets = times(self.sink_nodes, "offset")
        self.sink_deadlines = times(self.sink_nodes, "ddl")
        groups = partition_groups(self.graph, cap_map, self.M)
        self.partitions = [(cap, torch.tensor([self.node_map[n] - self.num_src for n in names]))
                           for cap, names in groups.values()]
        self.sources = [self._sensor(nodes[n]) for n in self.src_nodes]
        self.loads = []
        for n in self.op_nodes:
            values, probs = load_table(nodes[n])
            work = torch.as_tensor(values, dtype=dtype) * (time_scale / FLOPS_PER_CORE)
            self.loads.append((work, dist.Categorical(probs=torch.as_tensor(probs, dtype=dtype))))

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

    def get_sink_metadata(self) -> dict:
        return {"indices": [self.node_map[n] for n in self.sink_nodes],
                "offsets": self.sink_offsets, "deadlines": self.sink_deadlines,
                "predecessors": dict(zip(self.sink_nodes, self.sink_preds))}


def draw_computational_graph(model):
    """Optional Pyro visualization, with Graphviz needed only at call time."""
    import graphviz

    return pyro.render_model(model, render_params=True)
