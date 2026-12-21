"""Contract tests for the scheduling-vs-execution backend isolation layer."""

from __future__ import annotations

from typing import Dict, List, Sequence
from unittest.mock import Mock

import pytest

from modeling.hardware.approach_Eq import (
    cal_cost,
    cal_load,
    estimate_resource_requirement,
    sim_comp_time,
    trasfer_realloc_as_task,
    update_task_progress,
)
from modeling.hardware.exec_backend import (
    CommBackend,
    CommEventQueue,
    CommTransfer,
    ComputeBackend,
    ExecutionBackend,
    IdealExecutionBackend,
    StepAdvanceResult,
    TaskExecSpec,
    TaskExecState,
)


class _DelayedMockBackend(IdealExecutionBackend):
    """Minimal non-ideal backend verifying delayed comm and phased compute."""

    def __init__(self, comm_delay: float):
        self.comm_delay = comm_delay

    def predict_next_completion(
        self,
        spec: TaskExecSpec,
        allocated_cores: int,
        base_power: float,
        state: TaskExecState,
    ) -> float:
        return state.remaining_load / (allocated_cores * base_power) + state.remaining_io_t

    def advance(
        self,
        spec: TaskExecSpec,
        allocated_cores: int,
        base_power: float,
        elapsed_time: float,
        state: TaskExecState,
    ) -> StepAdvanceResult:
        # Consume I/O phase first, then compute load.
        io_rem = max(0.0, state.remaining_io_t - elapsed_time)
        compute_dt = max(0.0, elapsed_time - state.remaining_io_t)
        consumed = compute_dt * allocated_cores * base_power
        load_rem = max(0.0, state.remaining_load - consumed)
        return StepAdvanceResult(
            state=TaskExecState(remaining_load=load_rem, remaining_io_t=io_rem),
            consumed_load=consumed,
            finished=(load_rem == 0.0 and io_rem == 0.0),
        )

    def schedule_transfers(
        self,
        src_task: str,
        dst_tasks: Sequence[str],
        curr_t: float,
        payload_bytes: Dict[str, float] | None = None,
    ) -> List[CommTransfer]:
        payload_map = payload_bytes or {}
        return [
            CommTransfer(
                src_task=src_task,
                dst_task=dst,
                arrival_time=curr_t + self.comm_delay,
                payload_bytes=payload_map.get(dst, 0.0),
            )
            for dst in dst_tasks
        ]


def test_ideal_backend_satisfies_protocols():
    backend = IdealExecutionBackend()
    assert isinstance(backend, ComputeBackend)
    assert isinstance(backend, CommBackend)
    assert isinstance(backend, ExecutionBackend)


def test_ideal_backend_matches_approach_eq():
    backend = IdealExecutionBackend()
    spec = TaskExecSpec(task_id="t0", flops=10.0, exp_io_t=0.5)
    state = TaskExecState(remaining_load=10.0, remaining_io_t=0.5)

    assert backend.predict_next_completion(spec, 2, 1.0, state) == sim_comp_time(
        10.0, 2, 1.0, 0.5
    )

    step = backend.advance(spec, 2, 1.0, 1.5, state)
    expected_load, expected_consumed = update_task_progress(10.0, 1.5, 2, 1.0)
    assert step.state.remaining_load == expected_load
    assert step.consumed_load == expected_consumed
    assert step.finished is False

    assert backend.estimate_cores(10.0, 3.0, 2.0, 0.5) == estimate_resource_requirement(10.0, 3.0, 2.0, 0.5)
    assert backend.task_load(4.0, 2.0) == cal_load(4.0, 2.0)
    assert backend.compute_cost(1.5, 4, 0.5) == cal_cost(1.5, 4, 0.5)
    assert backend.realloc_latency(8, 2.0, 256.0, 1024.0) == trasfer_realloc_as_task(256.0, 8, 1024.0, 2.0)

    transfers = backend.schedule_transfers("t0", ["t1", "t2"], 3.0, {"t1": 64.0})
    assert [(tr.dst_task, tr.arrival_time, tr.payload_bytes) for tr in transfers] == [
        ("t1", 3.0, 64.0),
        ("t2", 3.0, 0.0),
    ]


def test_delayed_mock_backend_contract():
    backend = _DelayedMockBackend(comm_delay=0.25)
    assert isinstance(backend, ExecutionBackend)

    spec = TaskExecSpec(task_id="t0", flops=4.0, exp_io_t=0.5)
    state = TaskExecState(remaining_load=4.0, remaining_io_t=0.5)

    # First advance only drains I/O phase.
    step1 = backend.advance(spec, 2, 1.0, 0.5, state)
    assert step1.state.remaining_io_t == pytest.approx(0.0)
    assert step1.state.remaining_load == pytest.approx(4.0)
    assert step1.finished is False

    # Second advance finishes compute phase.
    step2 = backend.advance(spec, 2, 1.0, 2.0, step1.state)
    assert step2.finished is True

    transfers = backend.schedule_transfers("t0", ["t1"], curr_t=2.5)
    assert transfers[0].arrival_time == pytest.approx(2.75)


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

