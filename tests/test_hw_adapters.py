"""Regression tests for the hardware models and their event-loop adapters."""

from unittest.mock import Mock

import pytest

from approach.exec_backend import (
    CommBackend, CommEventQueue, ExecutionBackend, PlacementMemoryHook,
    ReallocContext, ReallocOverheadBackend,
)
from approach.hw_adapters import (
    BufferMemoryHook, CompositeHardwareBackend, MeshReallocAdapter, NoCCommAdapter,
)
from global_var import BW_DRAM, GLB_BUFFER_SIZE_PER_CORE
from modeling.buffer import Buffer, Data, LifeTimeModel
from modeling.noc import aggregate_model, ideal_model
from modeling.mapper.tile_2d_mesh_mapper_fixed import Tile2DMeshMapper


def test_aggregate_drains_from_last_absolute_timestamp():
    noc = aggregate_model(([0, 100], [20, 10]))
    noc.update_overtime(2.0)
    noc.update_inject(100, "a", "b", 5.0)
    assert noc.query_bw(10, "a", "b", 7.0) == pytest.approx(12)
    assert noc.state["remained_packets_size"] == pytest.approx(80)
    noc.update_overtime(7.0)
    noc.update_overtime(8.0)
    assert noc.state["remained_packets_size"] == pytest.approx(68)
    noc.update_overtime(20.0)
    assert noc.state["remained_packets_size"] == 0
    assert noc.curr_time == 20
    with pytest.raises(ValueError):
        noc.update_overtime(19.0)


def test_comm_charges_bytes_before_injection_and_honors_zero_override():
    comm = NoCCommAdapter(aggregate_model(([0, 100], [20, 10])), default_payload_bytes=50)
    assert isinstance(comm, CommBackend)
    edges = comm.schedule_transfers("a", ["b", "c", "d"], 2, {"b": 100, "d": 0})
    assert [e.payload_bytes for e in edges] == [100, 50, 0]
    assert [e.arrival_time for e in edges] == pytest.approx([7, 7, 2])
    assert comm.noc.state["remained_packets_size"] == 150
    ideal = NoCCommAdapter(ideal_model(128))
    assert ideal.schedule_transfers("a", ["b"], 2, {"b": 64})[0].arrival_time == 2.5


@pytest.mark.parametrize("verbose", [False, True])
def test_buffer_reclaims_every_evicted_byte(verbose):
    buf = Buffer(10)
    old = Data(1, 4, (1,), "input", processed_done_time=1, life_time=1)
    recent = Data(1, 6, (1,), "input", processed_done_time=2, life_time=1)
    assert buf.put(old) and buf.put(recent)
    assert buf.remain_cap == 0
    assert not buf.put(Data(2, 1, (2,), "input"))
    buf.retain_most_recent("input", verbose=verbose)
    assert buf.get(1, "input") is recent
    assert buf.remain_cap == 4
    assert buf.put(old)
    assert LifeTimeModel.pop_timeout(buf, "input", 5, at_least_one=True, verbose=verbose)
    assert buf.remain_cap == 4
    recent.ref_pid.append(2)
    assert buf.put(Data(1, 2, (2,), "input"))
    assert buf.put(Data(1, 2, (3,), "input"))
    buf.recyle_no_ref("input", verbose=verbose)
    assert buf.buffer_i[1] == [recent]
    assert buf.remain_cap == 4
    buf.pop(1, "input")
    assert buf.remain_cap == buf.capacity


def test_mem_map_split_merge_and_fit_indices():
    from modeling.mapper.mem_planner import Block, MemMap

    mem = MemMap(30)
    mem.alloc(0, 2, 3, 0)
    assert [(r.offset, r.nextoffset) for r in mem.free_interv] == [(0, 2), (5, 30)]
    mem.alloc(1, 15, 3, 1)
    mem.alloc(2, 25, 5, 2)
    block = Block(s=6, r=0, c=1, idx=3)
    assert mem.best_fit_placement(block) == (18, 2)
    assert mem.worst_fit_placement(block) == (5, 1)
    mem.release(2)
    assert [(r.offset, r.size) for r in mem.free_interv] == [(0, 2), (5, 10), (18, 12)]
    mem.release(1)
    mem.release(0)
    assert [(r.offset, r.size) for r in mem.free_interv] == [(0, 30)]


def test_mesh_reserves_continuing_tasks_and_releases_surplus():
    mapper = Tile2DMeshMapper(3, 2)
    prev = {}
    for demand in ({"a": 3, "b": 3}, {"c": 1, "a": 2, "b": 3},
                   {"a": 4, "b": 0, "c": 2}, {"a": 4}, {"a": 4}, {}):
        result = mapper.find_optimal_allocation(demand, prev)
        assert {k: len(v) for k, v in result.items()} == {k: n for k, n in demand.items() if n}
        assert mapper.current_allocation == result
        assert mapper.tile_occupancy == {pos: k for k, tiles in result.items() for pos in tiles}
        assert len(mapper.tile_occupancy) == sum(demand.values())
        for task in prev.keys() & result.keys():
            assert len(prev[task] & result[task]) == min(len(prev[task]), demand[task])
        prev = result


def test_mesh_prices_actual_changes_and_checks_memory():
    hook = BufferMemoryHook(capacity_bytes=10, task_bytes={"a": 4, "b": 6, "c": 1})
    mesh = MeshReallocAdapter(Tile2DMeshMapper(3, 2), memory_hook=hook)
    assert isinstance(mesh, PlacementMemoryHook)
    assert isinstance(mesh, ReallocOverheadBackend)
    assert mesh.check_memory_feasible("p", ["a", "b"])
    assert not mesh.check_memory_feasible("p", ["a", "b", "c"])
    assert mesh.check_memory_feasible("p", ["b"])
    other = mesh.apply_placement("q", {}, {"c": 1})["allocation"]
    before = {"a": 3, "b": 1}
    after = {"a": 2, "b": 2}
    ctx = ReallocContext("p", 5, 128, 64, 0.5, before, after)
    assert mesh.compute_realloc_latency(ctx) == 2 * 128 / 64 / 0.5
    assert mesh.mapper.current_allocation["c"] == other["c"]
    assert len(mesh.mapper.tile_occupancy) == 5
    with pytest.raises(ValueError):
        mesh.apply_placement("p", {}, {"a": 6})
    assert len(mesh.mapper.tile_occupancy) == 5
    assert mesh.apply_placement("p", after, after)["moved_tiles"] == 0
    assert mesh.apply_placement("p", after, {})["moved_tiles"] == 4
    assert mesh.mapper.current_allocation == other


def test_real_hardware_drives_comm_queue_and_dynamic_switches(monkeypatch):
    from approach import approach_Eq, approach_def
    from approach.approach_def import GlobalEvent_t, MyGraph
    from approach.approach_sched import PartitionConfig, acc_p_factory
    from approach.approach_sim import run_simulation

    # Preserve sub-microsecond switch durations in the event clock.
    monkeypatch.setattr(approach_Eq, "unit_align", False)
    monkeypatch.setattr(approach_def, "REALLOC_DISABLED", False)
    ops = {"t0": ["t1"], "t1": ["t2"], "t2": []}
    attrs = {
        task: dict(exp_comp_t=load, exp_io_t=0.0, base_size=1, ert=0.0, ddl=ddl)
        for task, load, ddl in [("t0", 1, 10), ("t1", 1, 10), ("t2", 2, 4)]
    }
    graph = MyGraph({}, ops, {}, attrs, {})
    noc = aggregate_model(([0, 64], [256, 32]))
    mapper = Tile2DMeshMapper(2, 2)
    backend = CompositeHardwareBackend(
        comm_backend=NoCCommAdapter(noc, default_payload_bytes=64),
        realloc_backend=MeshReallocAdapter(mapper),
    )
    assert isinstance(backend, ExecutionBackend)
    queue = CommEventQueue()
    cfg = PartitionConfig(
        1, [4], [1.0], graph, mapped_node_list=[list(ops)], swt_lat_list=[0.1],
        exec_backend=backend, comm_queue=queue,
    )
    stats = Mock()
    processors = acc_p_factory("reserv", cfg, stats)
    run_simulation(processors, GlobalEvent_t([(0.0, "external")]), graph, T_hp=10.0)

    assert not queue and not graph
    ready = dict(call.args for call in stats.record_task_start.call_args_list)
    finished = dict(call.args[1:] for call in stats.record_task_finish.call_args_list)
    assert list(finished) == ["t0_0", "t1_0", "t2_0"]
    assert ready["t1_0"] > finished["t0_0"]
    assert ready["t1_0"] - finished["t0_0"] == pytest.approx(64 / 256)
    # The first injection leaves the link draining at 32 B/s until t1 finishes.
    backlog = 64 - 32 * (finished["t1_0"] - finished["t0_0"])
    assert 0 < backlog < 64
    second_bw = 256 + (32 - 256) * backlog / 64
    assert ready["t2_0"] - finished["t1_0"] == pytest.approx(64 / second_bw)
    # Reservation starts t0 at time zero. Subsequent releases need 1 then 2
    # tiles, both smaller than the partition and different from swt_lat_list.
    per_tile = GLB_BUFFER_SIZE_PER_CORE / BW_DRAM
    switches = [call.args[1] for call in stats.record_realloc.call_args_list]
    assert switches == pytest.approx([per_tile, 2 * per_tile])
    assert len(mapper.current_allocation["t2_0"]) == 2
    expected = 3 + 64 / 256 + 64 / second_bw + 3 * per_tile
    assert finished["t2_0"] == pytest.approx(expected, abs=1e-12)


def test_performance_compute_adapter_matches_predict_and_advance():
    from approach.exec_backend import ComputeBackend, TaskExecSpec, TaskExecState
    from approach.hw_adapters import PerformanceComputeAdapter, create_execution_backend

    spec = TaskExecSpec(task_id="t0", flops=10.0, exp_io_t=0.25)
    state = TaskExecState(remaining_load=10.0, remaining_io_t=0.25)

    det = PerformanceComputeAdapter(var_sl=0.2, var_ld=1.5, lat_jitter=0.1, exec_var_en=False)
    assert isinstance(det, ComputeBackend)
    pred = det.predict_next_completion(spec, 2, 2.5, state)
    assert pred == pytest.approx((2.0 + 0.25) / 0.8 * 1.5 + 0.1)
    mid = det.advance(spec, 2, 2.5, pred / 2.0, state)
    assert not mid.finished and mid.state.remaining_load > 0
    done = det.advance(spec, 2, 2.5, pred, state)
    assert done.finished and done.state.remaining_load == 0.0 and done.state.remaining_io_t == 0.0

    var = PerformanceComputeAdapter(var_sl=0.1, var_ld=1.2, lat_jitter=0.05, exec_var_en=True, exec_var_para={"scale": 0.1}, seed=7)
    vpred = var.predict_next_completion(spec, 2, 2.5, state)
    assert vpred > 0
    vdone = var.advance(spec, 2, 2.5, vpred, state)
    assert vdone.finished and vdone.state.remaining_load == 0.0

    assert isinstance(create_execution_backend("ideal"), ExecutionBackend)
    hw = create_execution_backend("hw", cap_list=[4], var_sl=0.1)
    assert isinstance(hw, ExecutionBackend)
    with pytest.raises(ValueError):
        create_execution_backend("unknown")


def test_hw_factory_drives_run_simulation_with_performance_compute(monkeypatch):
    from approach import approach_Eq, approach_def
    from approach.approach_def import GlobalEvent_t, MyGraph
    from approach.approach_sched import PartitionConfig, acc_p_factory
    from approach.approach_sim import run_simulation
    from approach.exec_backend import CommEventQueue
    from approach.hw_adapters import create_execution_backend

    monkeypatch.setattr(approach_Eq, "unit_align", False)
    monkeypatch.setattr(approach_def, "REALLOC_DISABLED", True)
    ops = {"t0": []}
    attrs = {"t0": dict(exp_comp_t=1.0, exp_io_t=0.0, base_size=1, ert=0.0, ddl=10.0)}
    graph = MyGraph({}, ops, {}, attrs, {})
    backend = create_execution_backend("hw", cap_list=[2], var_sl=0.2, var_ld=1.0, lat_jitter=0.0)
    cfg = PartitionConfig(
        1, [2], [1.0], graph, mapped_node_list=[["t0"]], swt_lat_list=[0.0],
        exec_backend=backend, comm_queue=CommEventQueue(),
    )
    stats = Mock()
    procs = acc_p_factory("reserv", cfg, stats)
    run_simulation(procs, GlobalEvent_t([(0.0, "external")]), graph, T_hp=10.0)
    finished = dict(call.args[1:] for call in stats.record_task_finish.call_args_list)
    assert finished["t0_0"] == pytest.approx(1.0 / 0.8)
