"""Deterministic reallocation tests with one unit of work per core per second."""

import pytest

from approach import approach_def
from approach.approach_collector import StatisticsCollector
from approach.approach_def import (
    MyGraph, get_realloc_disabled, get_realloc_mode, set_realloc_disabled, set_realloc_mode,
)
from approach.approach_initiator import initialize_events, instantiate_processors
from approach.approach_sched import PartitionConfig, acc_p_factory
from approach.approach_sim import run_simulation
from modeling import sim_time
from modeling.hardware.selector import create_compute_model, create_reallocation_bound


@pytest.fixture(autouse=True)
def reset_mode(monkeypatch):
    prev_disabled = get_realloc_disabled()
    # get_realloc_mode() conflates the policy default (None) with an explicit partition override.
    prev_mode = approach_def._REALLOC_MODE_OVERRIDE
    set_realloc_mode(None)
    monkeypatch.setattr(sim_time, "unit_align", False)
    try:
        yield
    finally:
        set_realloc_mode(prev_mode)
        set_realloc_disabled(prev_disabled)


def _config(graph, mode, bound=None, swt_lat=1.0):
    mapped = [n for n, attrs in graph.logical_graph.nodes(data=True) if attrs["type"] != "src"]
    return PartitionConfig(
        1, [8], [1.0], graph, mapped_node_list=[mapped],
        swt_lat_list=[swt_lat], compute_model=create_compute_model("ideal", base_power=1.0),
        realloc_mode=mode, realloc_bound=bound,
    )


def _processor(mode=None, policy="sglb", bound=None, swt_lat=1.0):
    cfg = _config(MyGraph({}, {}, {}, {}, {}), mode, bound, swt_lat)
    stats = StatisticsCollector(compute_model=cfg.compute_model)
    return acc_p_factory(policy, cfg, stats)[0]


def _release(acc, now, **jobs):
    """Release independent operations given as (load, absolute deadline)."""
    graph = acc.G_ptr
    for name, (load, deadline) in jobs.items():
        graph.add_node(name, type="op", offset=now, exp_io_t=0.0, exp_comp_t=load, base_size=1)
        graph.ops.append(name)
        graph.ddl_map[name] = deadline
        graph.n_pred_map[name] = 0
        acc.mapped_node.add(name)
    return acc.sched(now, False, acc.update_ready(now))


def _advance(acc, now, end):
    """Process internal events before the next external event or period boundary."""
    while now < end:
        event = min(end, now + acc.predict_next(now))
        assert event > now
        finished = acc.update_run(now, event)
        acc.sched(event, finished, [])
        now = event


@pytest.mark.parametrize("mode", ["off", "partition", "subset"])
def test_sglb_midflight_arrival(mode):
    solo = _processor(mode)
    _release(solo, 0, A=(16, 11))
    _advance(solo, 0, 16)
    solo_finish = solo.stats_collector.dist_per_task_ft["A"].get_mean()
    assert solo_finish == (8 if mode == "off" else 9)

    acc = _processor(mode)
    stats = acc.stats_collector
    _release(acc, 0, A=(16, 11))
    _advance(acc, 0, 4)
    assert acc.res_map == {"A": 2}
    before = dict(stats.task_curr_stat["A"])
    initial_cost = stats.system_realloc_cost
    _release(acc, 4, B=(18, 12))
    assert acc.res_map == {"A": 2, "B": 3}
    _advance(acc, 4, 5)

    a_stall = int(mode == "partition")
    b_stall = int(mode != "off")
    assert stats.task_curr_stat["A"]["realloc_num"] == before["realloc_num"] + a_stall
    assert stats.task_curr_stat["A"]["realloc"] == before["realloc"] + a_stall
    assert stats.task_curr_stat["B"]["realloc_num"] == b_stall
    assert stats.task_curr_stat["B"]["realloc"] == b_stall
    assert stats.system_realloc_cost - initial_cost == {"off": 0, "partition": 8, "subset": 3}[mode]

    _advance(acc, 5, 16)
    assert not acc.has_action()
    assert stats.dist_per_task_ft["A"].get_mean() == solo_finish + a_stall
    assert stats.dist_per_task_realloc["A"].total_processed_count >= 1
    assert stats.dist_per_task_realloc["B"].total_processed_count >= 1
    assert stats.dist_per_task_realloc["A"].get_mean() == b_stall + a_stall
    assert stats.dist_per_task_realloc["B"].get_mean() == b_stall
    stats.forward_hyperperiod(16)
    assert stats.dist_overall_realloc.total_processed_count >= 1
    assert stats.dist_overall_realloc.get_mean() == {"off": 0, "partition": 16, "subset": 5}[mode] / 128


def test_subset_capacity_conservation():
    acc = _processor("subset")
    stats = acc.stats_collector
    _release(acc, 0, A=(16, 11))
    _advance(acc, 0, 4)
    _release(acc, 4, B=(18, 12))
    used, idle = stats.hp_used_curr, stats.hp_idle_curr
    _advance(acc, 4, 5)
    assert stats.hp_used_curr - used == 2
    assert stats.hp_idle_curr - idle == 3
    assert stats.part_realloc_curr[acc.id] == (2 + 3) / 8
    _advance(acc, 5, 16)
    stats.forward_hyperperiod(16)
    ratios = [d.get_mean() for d in (
        stats.dist_overall_used, stats.dist_overall_realloc, stats.dist_overall_idle,
    )]
    assert ratios == [34 / 128, 5 / 128, 89 / 128]
    assert sum(ratios) == pytest.approx(1.0, abs=1e-9)


def test_contention_preserves_high_priority_task():
    acc = _processor()
    _release(acc, 0, A=(16, 11), B=(58, 26))
    _advance(acc, 0, 4)
    assert acc.res_map == {"A": 2, "B": 3}
    _release(acc, 4, C=(45, 15))
    assert acc.res_map == {"A": 2, "C": 5, "B": 1}
    assert acc.starving
    assert acc.realloc_rem == {"B": 1, "C": 1}
    _advance(acc, 4, 32)
    assert not acc.has_action() and not acc.G_ptr.nodes
    stats = acc.stats_collector
    assert stats.dist_per_task_ft["A"].get_mean() == 9
    assert stats.dist_per_task_realloc["A"].get_mean() == 1
    for name in ("A", "B", "C"):
        assert stats.dist_per_task_ft[name].total_processed_count == 1


def test_reclaim_only_surplus_before_preempting():
    acc = _processor()
    _release(acc, 0, A=(16, 11), B=(18, 12))
    _advance(acc, 0, 4)
    acc.res_map.update(A=3, B=4)
    _release(acc, 4, C=(10, 14))
    assert acc.res_map == {"A": 3, "B": 3, "C": 2}
    assert set(acc.realloc_rem) == {"B", "C"}
    assert not acc.starving


@pytest.mark.parametrize("name", ["A", "Z"])
def test_subset_preemption_is_independent_of_task_name(name):
    acc = _processor("subset")
    _release(acc, 0, M=(72, 10))
    _advance(acc, 0, 2)
    assert acc.res_map == {"M": 8}
    _release(acc, 2, **{name: (12, 6)})
    assert acc.res_map == {name: 4, "M": 4}
    assert acc.realloc_rem == {name: 1, "M": 1}


def test_switch_completion_keeps_committed_allocation(monkeypatch):
    acc = _processor("subset")
    _release(acc, 0, A=(19, 7))
    _advance(acc, 0, 2)
    _release(acc, 2, B=(45, 12))
    committed = acc.res_map.copy()
    assert acc.realloc_rem == {"B": 1}
    assert not acc.update_run(2, 3)
    assert not acc.realloc_rem
    assert acc.running == {"A": 11, "B": 45}
    monkeypatch.setattr(acc, "alloc_fn", lambda *args: pytest.fail("unexpected reallocation"))
    assert acc.sched(3, False, []) == 11 / 4
    assert acc.res_map == committed
    assert acc.stats_collector.task_curr_stat["B"]["realloc"] == 1


def test_shrink_requires_post_switch_minimum():
    acc = _processor("subset")
    _release(acc, 0, A=(19, 7))
    _advance(acc, 0, 2)
    # A needs 3 cores over 5 seconds, but 4 if a switch consumes one second.
    assert acc.running == {"A": 15}
    _release(acc, 2, B=(45, 12))
    assert acc.res_map == {"A": 4, "B": 4}
    assert acc.realloc_rem == {"B": 1}
    assert acc.starving
    _advance(acc, 2, 7)
    assert acc.stats_collector.dist_per_task_ft["A"].get_mean() == 5.75


def test_contention_uses_absolute_deadlines():
    acc = _processor("subset")
    _release(acc, 0, A=(40, 11))
    _advance(acc, 0, 2)
    _release(acc, 2, B=(56, 11.5))
    assert acc.slack_map["B"] < acc.slack_map["A"]
    assert acc.res_map == {"A": 4, "B": 4}
    assert acc.realloc_rem == {"B": 1}
    assert acc.starving


def test_compute_finishes_before_pending_switch():
    acc = _processor()
    _release(acc, 0, A=(16, 11))
    _advance(acc, 0, 8.5)
    assert _release(acc, 8.5, B=(18, 16)) == 0.5
    _advance(acc, 8.5, 9)
    assert acc.stats_collector.dist_per_task_ft["A"].get_mean() == 9
    assert acc.realloc_rem == {"B": 0.5}
    assert acc.running == {"B": 18}
    _advance(acc, 9, 16)
    assert not acc.has_action()


def test_preempted_switch_is_cancelled_and_waiter_restarts():
    acc = _processor()
    _release(acc, 0, B=(24, 20))
    _advance(acc, 0, 0.5)
    assert acc.realloc_rem == {"B": 0.5}
    _release(acc, 0.5, A=(32, 5.5))
    assert acc.res_map == {"A": 8}
    assert acc.realloc_rem == {"A": 1}
    assert acc.ready == {"B": 24}
    _advance(acc, 0.5, 5.5)
    assert acc.realloc_rem == {"B": 1}
    _advance(acc, 5.5, 20)
    assert acc.stats_collector.dist_per_task_realloc["B"].get_mean() == 1.5
    assert not acc.has_action()


def test_timeout_removes_pending_switch():
    acc = _processor()
    _release(acc, 0, A=(16, 11))
    assert acc.realloc_rem == {"A": 1}
    acc.clear_timeout("A")
    assert not acc.realloc_rem and not acc.has_action()
    assert acc.predict_next(0) == float("inf")


@pytest.mark.parametrize("mode", ["subset", "off"])
def test_glb_explicit_mode(mode):
    acc = _processor(mode, policy="glb")
    _release(acc, 0, A=(16, 11))
    assert acc.sys_state == "S" and "R" not in acc.running
    assert acc.realloc_rem == ({"A": 1} if mode == "subset" else {})
    _advance(acc, 0, 4)
    assert acc.stats_collector.dist_per_task_ft["A"].get_mean() == (3 if mode == "subset" else 2)


def test_glb_subset_leaves_zero_core_task_ready():
    acc = _processor("subset", policy="glb")
    _release(acc, 0, A=(32, 5), B=(8, 10))
    assert acc.res_map == {"A": 8}
    assert acc.realloc_rem == {"A": 1}
    _advance(acc, 0, 2)
    assert acc.running == {"A": 24}
    assert acc.ready == {"B": 8}
    assert acc.stats_collector.task_curr_stat["B"]["compute"] == 0


@pytest.mark.parametrize("initial, target, message", [
    ("partition", "subset", "Cannot switch to subset mode while a partition switch is active"),
    ("subset", "partition", "Cannot leave subset mode while subset switches are active"),
    ("subset", "off", "Cannot leave subset mode while subset switches are active"),
])
def test_incompatible_mode_change_during_switch(initial, target, message):
    acc = _processor()
    set_realloc_mode(initial)
    _release(acc, 0, A=(16, 11))
    set_realloc_mode(target)
    with pytest.raises(RuntimeError, match=message):
        acc.sched(0, False, [])


def test_subset_switch_rejects_negative_elapsed_time():
    acc = _processor("subset")
    _release(acc, 0, A=(16, 11))
    assert acc.update_run(0, 0) is False
    with pytest.raises(ValueError, match="Elapsed time dt must be non-negative, got -1"):
        acc.update_run(1, 0)
    assert acc.realloc_rem == {"A": 1}


def test_mode_precedence_and_validation():
    sglb, glb = _processor(), _processor(policy="glb")
    explicit = _processor("partition")
    assert get_realloc_mode() == glb.effective_realloc_mode() == "partition"
    assert sglb.effective_realloc_mode() == "subset"
    set_realloc_mode("partition")
    assert sglb.effective_realloc_mode() == "partition"
    set_realloc_mode("subset")
    set_realloc_disabled(False)
    assert get_realloc_mode() == glb.effective_realloc_mode() == "subset"
    set_realloc_disabled(True)
    assert get_realloc_disabled() and get_realloc_mode() == "off"
    assert sglb.effective_realloc_mode() == glb.effective_realloc_mode() == "off"
    assert explicit.effective_realloc_mode() == "partition"
    set_realloc_disabled(False)
    assert sglb.effective_realloc_mode() == "subset"
    assert glb.effective_realloc_mode() == "partition"
    set_realloc_mode("off")
    assert get_realloc_disabled()
    with pytest.raises(ValueError):
        set_realloc_mode("invalid")
    with pytest.raises(ValueError):
        _processor("invalid")
    assert get_realloc_mode() == "off"
    set_realloc_mode(None)
    assert not get_realloc_disabled()


@pytest.mark.parametrize("mode", ["off", "partition", "subset"])
def test_sglb_simulation_with_scaled_bound(mode):
    bound = create_reallocation_bound("static", tile_buffer_size=1, dram_bw=8)
    assert bound.upper_bound(3) < bound.upper_bound(8)
    graph = MyGraph(
        {"SA": ["A"], "SB": ["B"]}, {"A": ["TA"], "B": ["TB"]}, {"TA": [], "TB": []},
        {
            "A": dict(offset=0, exp_comp_t=16, base_size=1, exp_io_t=0, ddl=11),
            "B": dict(offset=4, exp_comp_t=18, base_size=1, exp_io_t=0, ddl=12),
        },
        {"SA": dict(offset=0, exp_comp_t=0, base_size=1), "SB": dict(offset=4, exp_comp_t=0, base_size=1)},
        {"TA": dict(offset=0, ddl=11), "TB": dict(offset=4, ddl=12)},
    )
    cfg = _config(graph, mode, bound, bound.upper_bound(8))
    events = initialize_events("sglb", graph, cfg.TSmap_list)
    processors, timer, stats = instantiate_processors(cfg, events, policy="sglb")
    run_simulation(processors, timer, graph, num_hp=1, T_hp=16)
    assert not graph.nodes and not any(p.has_action() for p in processors)
    a_switch = {"off": 0, "partition": 2, "subset": bound.upper_bound(2)}[mode]
    b_switch = {"off": 0, "partition": 1, "subset": bound.upper_bound(3)}[mode]
    assert stats.dist_per_task_ft["TA"].get_mean() == 8 + a_switch
    assert stats.dist_per_task_ft["TB"].get_mean() == 6 + b_switch
    assert stats.dist_per_task_realloc["B"].total_processed_count >= 1
    assert stats.dist_per_task_realloc["B"].get_mean() == b_switch


def test_zero_latency_switch_count_is_settled():
    acc = _processor("subset", swt_lat=0)
    stats = acc.stats_collector
    _release(acc, 0, A=(16, 11))
    assert not acc.realloc_rem
    assert acc.id not in stats.part_realloc_curr
    assert stats.part_realloc_num[acc.id] == 1
    stats.forward_hyperperiod(8)
    assert acc.id not in stats.part_realloc_num
    counts = stats.dist_per_part_realloc_count[acc.id]
    assert counts.total_processed_count == 1
    assert counts.get_mean() == 1
    times = stats.dist_per_part_realloc[acc.id]
    assert times.total_processed_count >= 1
    assert times.get_mean() == 0


def test_switch_spanning_hyperperiod_counts_only_once():
    """Manually settle two periods and count the switch only in the period it started."""
    acc = _processor("subset", swt_lat=2)
    stats = acc.stats_collector
    _advance(acc, 0, 7)
    _release(acc, 7, A=(16, 20))
    _advance(acc, 7, 8)
    assert acc.realloc_rem == {"A": 1}
    stats.forward_hyperperiod(8)
    _advance(acc, 8, 16)
    assert stats.system_realloc_cost == 2
    assert acc.id not in stats.part_realloc_num
    stats.forward_hyperperiod(8)
    counts = stats.dist_per_part_realloc_count[acc.id]
    assert counts.total_processed_count == 2
    assert counts.get_mean() == 0.5
    assert stats.dist_overall_realloc.get_mean() == 2 / 64
