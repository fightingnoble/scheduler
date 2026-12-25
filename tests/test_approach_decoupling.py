"""Tests for event-loop, collector protocol, policy read-only, and hw-hook decoupling."""

from __future__ import annotations

import pytest

from approach.approach_collector import StatisticsCollector
from approach.approach_def import (
    CollectorProtocol,
    MyGraph,
    PolicyDecision,
    set_realloc_mode,
)
from approach.approach_initiator import initialize_events, instantiate_processors
from approach.approach_sched import (
    PartitionConfig,
    acc_p_factory,
    alloc_fn_pglb,
    alloc_fn_sglb,
    trigger_cond_dyn,
)
from approach.approach_sim import HyperperiodDriver, run_simulation
from modeling import sim_time
from modeling.hardware.interfaces import PlacementResult
from modeling.hardware.selector import (
    create_comm_model,
    create_compute_model,
    create_execution_backend,
    create_reallocation_bound,
)


class _MinimalCollector:
    """Write-only CollectorProtocol stub without StatisticsCollector/TDigest."""

    def __init__(self) -> None:
        self.events = []

    def init_partition_stats(self, partition_id: str, cap: int, base_pwr: float) -> None:
        self.events.append(("init", partition_id, cap, base_pwr))

    def record_task_start(self, process_id: str, start_time: float) -> None:
        self.events.append(("start", process_id, start_time))

    def record_task_finish(self, G, process_id: str, finish_t: float) -> None:
        self.events.append(("finish", process_id, finish_t))

    def record_e2e_finish(self, G, sink_name: str, finish_t: float) -> None:
        self.events.append(("e2e", sink_name, finish_t))

    def record_realloc(self, partition_id: str, delta_ld: float, task_list, affected_cores=None) -> None:
        self.events.append(("realloc", partition_id, delta_ld, affected_cores))

    def record_realloc_num(self, partition_id: str, task_list) -> None:
        self.events.append(("realloc_num", partition_id, tuple(task_list)))

    def record_sched_overhead(self, partition_id: str, elapsed_s: float, swt_lat_s: float) -> None:
        self.events.append(("sched_ovh", partition_id, swt_lat_s))

    def record_compute_progress(self, task_name: str, delta_compute_t: float, delta_load=None) -> None:
        self.events.append(("progress", task_name, delta_load))

    def record_period_load_arrival(self, load: float) -> None:
        self.events.append(("arrival", load))

    def record_idle_capacity(self, idle_ld: float, sys_state: str) -> None:
        self.events.append(("idle", idle_ld, sys_state))

    def record_miss(self, timeout_iter) -> None:
        self.events.append(("miss", list(timeout_iter)))

    def forward_hyperperiod(self, T_hp: float = 1.0) -> None:
        self.events.append(("forward", T_hp))


class _DummyPlacement:
    def feasible(self, partition_id, target_alloc) -> bool:
        return True

    def commit(self, partition_id, target_alloc) -> PlacementResult:
        return PlacementResult(accepted=True, moved_tiles=0, layout=dict(target_alloc))


def _simple_graph() -> MyGraph:
    return MyGraph(
        {"SA": ["A"]},
        {"A": ["TA"]},
        {"TA": []},
        {"A": dict(offset=0, exp_comp_t=12, base_size=1, exp_io_t=0, ddl=15)},
        {"SA": dict(offset=0, exp_comp_t=0, base_size=1)},
        {"TA": dict(offset=0, ddl=15)},
    )


def test_collector_protocol_and_minimal_sink_simulation(monkeypatch):
    monkeypatch.setattr(sim_time, "unit_align", False)
    set_realloc_mode(None)
    assert isinstance(StatisticsCollector(), CollectorProtocol)
    sink = _MinimalCollector()
    assert isinstance(sink, CollectorProtocol)

    graph = _simple_graph()
    mapped = [n for n, a in graph.logical_graph.nodes(data=True) if a["type"] != "src"]
    cfg = PartitionConfig(
        1, [4], [1.0], graph, mapped_node_list=[mapped], swt_lat_list=[1.0],
        compute_model=create_compute_model("ideal", base_power=1.0),
    )
    events = initialize_events("sglb", graph, cfg.TSmap_list)
    processors, timer, collector = instantiate_processors(cfg, events, policy="sglb", stats_collector=sink)
    assert collector is sink
    run_simulation(processors, timer, graph, num_hp=1, T_hp=10)
    assert not graph.nodes
    kinds = {e[0] for e in sink.events}
    assert {"init", "start", "finish", "e2e", "forward"}.issubset(kinds)


def test_none_collector_and_unified_sched_signature(monkeypatch):
    monkeypatch.setattr(sim_time, "unit_align", False)
    graph = _simple_graph()
    mapped = [n for n, a in graph.logical_graph.nodes(data=True) if a["type"] != "src"]
    cfg = PartitionConfig(
        1, [4], [1.0], graph, mapped_node_list=[mapped], swt_lat_list=[1.0],
        compute_model=create_compute_model("ideal", base_power=1.0),
    )
    events = initialize_events("sglb", graph, cfg.TSmap_list)
    processors, timer, _ = instantiate_processors(cfg, events, policy="sglb")
    for p in processors:
        p.stats_collector = None
    run_simulation(processors, timer, graph, num_hp=1, T_hp=10)
    assert not graph.nodes
    assert processors[0].sched(0.0, False, []) == float("inf")
    assert processors[1].sched(0.0, False, []) == float("inf")


@pytest.mark.parametrize("policy, alloc_fn, mode", [
    ("glb", alloc_fn_pglb, "partition"),
    ("sglb", alloc_fn_sglb, "subset"),
])
def test_policy_functions_are_read_only_and_return_decision(monkeypatch, policy, alloc_fn, mode):
    monkeypatch.setattr(sim_time, "unit_align", False)
    graph = MyGraph({}, {}, {}, {}, {})
    graph.add_node("A", type="op", offset=0, exp_io_t=0.0, exp_comp_t=8, base_size=1)
    graph.ops.append("A")
    graph.ddl_map["A"] = 10.0
    graph.n_pred_map["A"] = 0
    cfg = PartitionConfig(
        1, [4], [1.0], graph, mapped_node_list=[["A"]], swt_lat_list=[1.0],
        compute_model=create_compute_model("ideal", base_power=1.0),
        realloc_mode=mode,
    )
    acc = acc_p_factory(policy, cfg, _MinimalCollector())[0]
    acc.mapped_node.add("A")
    new_ready = acc.update_ready(0.0)
    assert acc.sys_state == "S" and "R" not in acc.running

    triggered = trigger_cond_dyn(acc, False, new_ready, 0.0)
    assert triggered is True
    assert acc.sys_state == "S"
    assert "R" not in acc.running

    acc.slack_map = {"sentinel": 42.0}
    acc.starving = True
    decision = alloc_fn(acc, 0.0, True)
    assert isinstance(decision, PolicyDecision)
    expected_cores = 4 if policy == "glb" else 1
    assert decision.alloc_map == {"A": expected_cores}
    assert acc.slack_map == {"sentinel": 42.0}
    assert acc.starving is True

    acc.sched(0.0, False, new_ready)
    assert acc.slack_map == decision.slack_map
    assert acc.starving == decision.starving
    if mode == "partition":
        assert acc.sys_state == "R" and "R" in acc.running
    else:
        assert acc.sys_state == "S" and "A" in acc.realloc_rem


def test_hardware_hooks_passthrough_without_silent_drop():
    comp = create_compute_model("ideal", base_power=2.0)
    comm = create_comm_model("noc_ideal", ideal_bw=128.0)
    realloc = create_reallocation_bound("static", tile_buffer_size=1.0, dram_bw=4.0)
    place = _DummyPlacement()

    backend = create_execution_backend(
        "ideal",
        compute_model=comp,
        comm_model=comm,
        realloc_bound=realloc,
        placement_hook=place,
    )
    assert backend.compute_model is comp
    assert backend.comm_model is comm
    assert backend.realloc_bound is realloc
    assert backend.placement_hook is place

    graph = _simple_graph()
    mapped = [n for n, a in graph.logical_graph.nodes(data=True) if a["type"] != "src"]
    cfg = PartitionConfig(
        1, [4], [2.0], graph, mapped_node_list=[mapped], swt_lat_list=[1.0],
        hw_backend=backend,
    )
    acc = acc_p_factory("sglb", cfg, _MinimalCollector())[0]
    assert acc.compute_model is comp
    assert acc.comm_model is comm
    assert acc.realloc_bound is realloc
    assert acc.placement_hook is place


def test_hyperperiod_driver_hook_is_injectable(monkeypatch):
    monkeypatch.setattr(sim_time, "unit_align", False)
    graph = _simple_graph()
    mapped = [n for n, a in graph.logical_graph.nodes(data=True) if a["type"] != "src"]
    cfg = PartitionConfig(
        1, [4], [1.0], graph, mapped_node_list=[mapped], swt_lat_list=[1.0],
        compute_model=create_compute_model("ideal", base_power=1.0),
    )
    events = initialize_events("sglb", graph, cfg.TSmap_list)
    processors, timer, _ = instantiate_processors(cfg, events, policy="sglb", stats_collector=_MinimalCollector())

    calls = []

    class _SpyDriver(HyperperiodDriver):
        def on_boundary(self, curr_t: float, pred_t: float) -> None:
            calls.append(curr_t)
            super().on_boundary(curr_t, pred_t)

    driver = _SpyDriver(processors, timer, graph, num_hp=1, T_hp=10)
    run_simulation(processors, timer, graph, num_hp=1, T_hp=10, hyperperiod_driver=driver)
    assert -10 in calls and 0 in calls and 13.0 in calls
    assert driver.curr_hp == 1
    assert not graph.nodes
