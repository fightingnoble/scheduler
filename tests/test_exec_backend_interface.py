"""Contract tests for the v2 scheduling-vs-hardware modeling protocols."""

from __future__ import annotations

import pytest

from modeling import sim_time
from modeling.hardware.comm.ideal import IdealCommModel
from modeling.hardware.compute.ideal import (
    IdealComputeModel,
    cal_cost,
    estimate_resource_requirement,
    sim_comp_time,
    update_task_progress,
)
from modeling.hardware.interfaces import (
    CommEventQueue,
    CommModel,
    CommTransfer,
    ComputeModel,
    LinearDemand,
    LinearPlanningModel,
    ReallocationBound,
    StepResult,
    TaskExecSpec,
    TaskExecState,
)
from modeling.hardware.reallocation.static_bound import (
    StaticReallocationBound,
    trasfer_realloc_as_task,
)
from modeling.hardware.simulators.composite import IdealExecutionBackend


class _DelayedMockCompute:
    """Minimal non-ideal ComputeModel verifying phased I/O + compute."""

    def predict_duration(
        self, spec: TaskExecSpec, cores: int, rem_state: TaskExecState | None = None
    ) -> float:
        load = spec.flops if rem_state is None else rem_state.remaining_load
        io_t = spec.exp_io_t if rem_state is None else rem_state.remaining_io_t
        return load / cores + io_t

    def advance(
        self, spec: TaskExecSpec, cores: int, elapsed_s: float, rem_state: TaskExecState
    ) -> StepResult:
        io_rem = max(0.0, rem_state.remaining_io_t - elapsed_s)
        compute_dt = max(0.0, elapsed_s - rem_state.remaining_io_t)
        consumed = compute_dt * cores
        load_rem = max(0.0, rem_state.remaining_load - consumed)
        return StepResult(
            state=TaskExecState(remaining_load=load_rem, remaining_io_t=io_rem),
            consumed_load=consumed,
            finished=(load_rem == 0.0 and io_rem == 0.0),
        )

    def estimate_cores(self, spec: TaskExecSpec, budget_s: float) -> int | None:
        return None if budget_s <= spec.exp_io_t else 1

    def capacity(self, cores: int, duration_s: float) -> float:
        return float(cores * duration_s)


def test_ideal_backend_satisfies_v2_protocols():
    backend = IdealExecutionBackend()
    assert isinstance(backend, ComputeModel)
    assert isinstance(backend, LinearPlanningModel)
    assert isinstance(backend, CommModel)
    assert isinstance(backend, ReallocationBound)
    assert isinstance(IdealComputeModel(), ComputeModel)
    assert isinstance(IdealComputeModel(), LinearPlanningModel)
    assert isinstance(IdealCommModel(), CommModel)
    assert isinstance(StaticReallocationBound(), ReallocationBound)


def test_ideal_compute_model_matches_approach_eq_and_linear_demand():
    model = IdealComputeModel(base_power=2.0)
    spec = TaskExecSpec(task_id="t0", flops=10.0, exp_io_t=0.5)
    state = TaskExecState(remaining_load=10.0, remaining_io_t=0.5)

    assert model.predict_duration(spec, 2) == sim_comp_time(10.0, 2, 2.0, 0.5)
    assert model.predict_duration(spec, 2, state) == sim_comp_time(10.0, 2, 2.0, 0.5)

    step = model.advance(spec, 2, 1.5, state)
    expected_load, expected_consumed = update_task_progress(10.0, 1.5, 2, 2.0)
    assert step.state.remaining_load == expected_load
    assert step.consumed_load == expected_consumed
    assert step.finished is False

    assert model.estimate_cores(spec, 3.0) == estimate_resource_requirement(10.0, 3.0, 2.0, 0.5)
    assert model.estimate_cores(spec, 0.5) is None
    assert model.capacity(4, 1.5) == cal_cost(1.5, 4, 2.0)

    demand = model.linear_demand(spec)
    assert demand == LinearDemand(fixed_s=0.5, core_seconds=5.0)
    assert demand.fixed_s + demand.core_seconds / 2 == pytest.approx(model.predict_duration(spec, 2))


def test_unaligned_compute_model_ignores_global_sim_time_unit():
    old_unit, old_align = sim_time.time_unit, sim_time.unit_align
    try:
        sim_time.set_time_unit(0.1, int_slot=False)
        sim_time.unit_align = True
        spec = TaskExecSpec(task_id="t1", flops=1.0, exp_io_t=0.0)
        unaligned = IdealComputeModel(base_power=0.5, unit_align=False)
        aligned = IdealComputeModel(base_power=0.5, unit_align=None)
        assert unaligned.predict_duration(spec, 3) == pytest.approx(1.0 / 1.5, abs=1e-9)
        assert aligned.predict_duration(spec, 3) == pytest.approx(0.7, abs=1e-9)
    finally:
        sim_time.time_unit, sim_time.unit_align = old_unit, old_align


def test_static_reallocation_bound_matches_formula():
    bound = StaticReallocationBound(dram_bw=256.0, tile_buffer_size=1024.0, time_norm_factor=2.0)
    assert bound.upper_bound(8) == trasfer_realloc_as_task(256.0, 8, 1024.0, 2.0)


def test_delayed_mock_compute_model_contract():
    model = _DelayedMockCompute()
    assert isinstance(model, ComputeModel)
    spec = TaskExecSpec(task_id="t0", flops=4.0, exp_io_t=0.5)
    state = TaskExecState(remaining_load=4.0, remaining_io_t=0.5)
    step1 = model.advance(spec, 2, 0.5, state)
    assert step1.state.remaining_io_t == pytest.approx(0.0)
    assert step1.state.remaining_load == pytest.approx(4.0)
    assert step1.finished is False
    step2 = model.advance(spec, 2, 2.0, step1.state)
    assert step2.finished is True


def test_comm_event_queue_ordering_and_due():
    queue = CommEventQueue()
    assert not queue
    assert queue.peek_next_time() == float("inf")
    late = CommTransfer("t0", "t3", 1.0)
    first = CommTransfer("t0", "t2", 0.1 + 0.2)
    second = CommTransfer("t0", "t1", 0.1 + 0.2)
    for transfer in (late, first, second):
        queue.push(transfer)
    assert queue.peek_next_time() == first.arrival_time
    assert queue.pop_due(0.29) == []
    assert queue.pop_due(0.3) == [first, second]
    assert queue.peek_next_time() == 1.0
    assert queue.pop_due(1.0) == [late]
    assert not queue
