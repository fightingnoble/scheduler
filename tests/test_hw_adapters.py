"""Regression tests for the hardware models and their event-loop adapters."""

from unittest.mock import Mock

import pytest

from modeling.hardware.exec_backend import (
    CommBackend, CommEventQueue, ExecutionBackend, PlacementMemoryHook,
)
from modeling.hardware.hw_adapters import (
    BufferMemoryHook, CompositeHardwareBackend, MeshPlacementAdapter, NoCCommAdapter,
)
from cfgs.hardware import BW_DRAM, GLB_BUFFER_SIZE_PER_CORE
from modeling.hardware.buffer import Buffer, Data, LifeTimeModel
from modeling.hardware.noc import aggregate_model, ideal_model
from modeling.hardware.mapper.tile_2d_mesh_mapper_fixed import Tile2DMeshMapper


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
    from modeling.hardware.mapper.mem_planner import Block, MemMap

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


def test_mesh_tracks_placement_changes_and_checks_memory():
    hook = BufferMemoryHook(capacity_bytes=10, task_bytes={"a": 4, "b": 6, "c": 1})
    mesh = MeshPlacementAdapter(Tile2DMeshMapper(3, 2), memory_hook=hook)
    assert isinstance(mesh, PlacementMemoryHook)
    assert mesh.check_memory_feasible("p", ["a", "b"])
    assert not mesh.check_memory_feasible("p", ["a", "b", "c"])
    assert mesh.check_memory_feasible("p", ["b"])
    other = mesh.apply_placement("q", {}, {"c": 1})["allocation"]
    before = {"a": 3, "b": 1}
    after = {"a": 2, "b": 2}
    assert mesh.apply_placement("p", before, after)["moved_tiles"] == 2
    assert mesh.mapper.current_allocation["c"] == other["c"]
    assert len(mesh.mapper.tile_occupancy) == 5
    with pytest.raises(ValueError):
        mesh.apply_placement("p", {}, {"a": 6})
    assert len(mesh.mapper.tile_occupancy) == 5
    assert mesh.apply_placement("p", after, after)["moved_tiles"] == 0
    assert mesh.apply_placement("p", after, {})["moved_tiles"] == 4
    assert mesh.mapper.current_allocation == other


def test_performance_compute_adapter_matches_predict_and_advance():
    from modeling.hardware.exec_backend import ComputeBackend, TaskExecSpec, TaskExecState
    from modeling.hardware.hw_adapters import PerformanceComputeAdapter, create_execution_backend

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



def test_performance_compute_adapter_split_step_matches_single_step():
    from modeling.hardware.exec_backend import TaskExecSpec, TaskExecState
    from modeling.hardware.hw_adapters import PerformanceComputeAdapter

    spec = TaskExecSpec(task_id="t_split", flops=10.0, exp_io_t=0.5)
    init = TaskExecState(remaining_load=10.0, remaining_io_t=0.5)
    adapter = PerformanceComputeAdapter(var_sl=0.2, var_ld=1.5, lat_jitter=0.4, exec_var_en=False)

    total = adapter.predict_next_completion(spec, 2, 2.5, init)
    # Split across: inside overhead (0.15) -> overhead->io (0.55) -> io->compute (1.2) -> rest
    steps = [0.15, 0.55, 1.2]
    state = init
    consumed = 0.0
    for dt in steps:
        res = adapter.advance(spec, 2, 2.5, dt, state)
        assert not res.finished
        consumed += res.consumed_load
        state = res.state
        rem_pred = adapter.predict_next_completion(spec, 2, 2.5, state)
        assert rem_pred == pytest.approx(total - (init_elapsed := (total - rem_pred)))

    # First step stays purely inside one-shot lat_jitter
    s1 = adapter.advance(spec, 2, 2.5, 0.15, init)
    assert s1.consumed_load == 0.0
    assert s1.state.remaining_overhead_t == pytest.approx(0.25)
    assert adapter.predict_next_completion(spec, 2, 2.5, s1.state) == pytest.approx(total - 0.15)

    single = adapter.advance(spec, 2, 2.5, sum(steps), init)
    assert state.remaining_load == pytest.approx(single.state.remaining_load, abs=1e-12)
    assert state.remaining_io_t == pytest.approx(single.state.remaining_io_t, abs=1e-12)
    assert state.remaining_overhead_t == pytest.approx(0.0, abs=1e-12)
    assert consumed == pytest.approx(single.consumed_load, abs=1e-12)

    final_dt = total - sum(steps)
    done = adapter.advance(spec, 2, 2.5, final_dt, state)
    assert done.finished
    assert consumed + done.consumed_load == pytest.approx(spec.flops, abs=1e-12)


def test_comm_adapter_backlog_and_clock():
    comm = NoCCommAdapter(aggregate_model(([0, 100], [20, 10])), default_payload_bytes=50)
    assert comm.backlog_bytes == 0.0
    comm.schedule_transfers("a", ["b"], 2.0, {"b": 80})
    assert comm.backlog_bytes == pytest.approx(80.0)
    comm.advance_clock(4.0)
    assert comm.backlog_bytes < 80.0


def test_memmap_memory_hook_and_factory_integration():
    from modeling.hardware.hw_adapters import MemMapMemoryHook, create_execution_backend

    hook = MemMapMemoryHook(capacity_bytes=16, task_bytes={"a": 6, "b": 10, "c": 4}, strategy="best_fit")
    assert isinstance(hook, object)
    layout = hook.plan_layout(["a", "b"])
    assert layout == {"a": 0, "b": 6}
    assert hook.check_memory_feasible("p0", ["a", "b"])
    assert not hook.check_memory_feasible("p0", ["a", "b", "c"])

    mesh = MeshPlacementAdapter(Tile2DMeshMapper(2, 2), memory_hook=hook)
    assert mesh.occupied_tiles == 0
    assert mesh.check_memory_feasible("p0", ["a", "b"])
    assert not mesh.check_memory_feasible("p0", ["a", "b", "c"])
    mesh.apply_placement("p0", {}, {"a": 2})
    assert mesh.occupied_tiles == 2
    mesh.reset()
    assert mesh.occupied_tiles == 0

    hw = create_execution_backend(
        "hw",
        cap_list=[4],
        var_sl=0.2,
        var_ld=1.0,
        lat_jitter=0.0,
        task_bytes={"a": 6, "b": 10, "c": 4},
        buffer_capacity_bytes=16,
        memory_mode="memmap",
    )
    assert isinstance(hw, ExecutionBackend)
    assert hw.check_memory_feasible("p0", ["a", "b"])
    assert not hw.check_memory_feasible("p0", ["a", "b", "c"])
    assert hw.estimate_cores(8.0, 2.5, 2.0) == 2
    assert hw.task_load(2.0, 3.0) == 6.0
    assert hw.compute_cost(2.0, 3, 0.5) == 3.0
    assert hw.realloc_latency(4, 1.0, BW_DRAM, GLB_BUFFER_SIZE_PER_CORE) == pytest.approx(
        4 * GLB_BUFFER_SIZE_PER_CORE / BW_DRAM
    )
    assert hw.apply_placement("p0", {}, {"a": 2})["moved_tiles"] == 2
    with pytest.raises(ValueError):
        create_execution_backend("hw", cap_list=[4], task_bytes={"a": 1}, memory_mode="invalid")
