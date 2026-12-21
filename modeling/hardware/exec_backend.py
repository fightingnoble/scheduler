"""Execution backend isolation protocols and ideal default implementation.

Separates the scheduling layer from underlying compute and communication/NoC
execution simulators, with an optional hook for physical placement and memory
checks. Reallocation switching latency uses the static partition-level upper
bound owned by the scheduling layer (see doc/spec/model/reallocation_latency_spec.md).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Protocol, Sequence, runtime_checkable

from cfgs.hardware import BW_DRAM, GLB_BUFFER_SIZE_PER_CORE
from modeling.hardware.approach_Eq import (
    cal_cost,
    cal_load,
    elim_nume_error,
    estimate_resource_requirement,
    sim_comp_time,
    time_ltq,
    trasfer_realloc_as_task,
    update_task_progress,
)


@dataclass(frozen=True)
class TaskExecSpec:
    """Immutable execution parameters for a single task instance."""

    task_id: str
    flops: float
    exp_io_t: float = 0.0


@dataclass(frozen=True)
class TaskExecState:
    """Mutable progress snapshot for a running task instance."""

    remaining_load: float
    remaining_io_t: float = 0.0
    remaining_overhead_t: float | None = None


@dataclass(frozen=True)
class StepAdvanceResult:
    """Result of advancing a task execution state over an elapsed interval."""

    state: TaskExecState
    consumed_load: float
    finished: bool


@dataclass(frozen=True)
class CommTransfer:
    """Scheduled dependency/data transfer completion event between two tasks."""

    src_task: str
    dst_task: str
    arrival_time: float
    payload_bytes: float = 0.0


class CommEventQueue:
    """Order transfers by absolute arrival time, preserving FIFO for ties."""

    def __init__(self):
        self._heap = []
        self._seq = 0

    def push(self, transfer: CommTransfer) -> None:
        heapq.heappush(self._heap, (transfer.arrival_time, self._seq, transfer))
        self._seq += 1

    def peek_next_time(self) -> float:
        return self._heap[0][0] if self._heap else float("inf")

    def pop_due(self, curr_t: float) -> List[CommTransfer]:
        due = []
        while self._heap and time_ltq(self._heap[0][0], curr_t):
            due.append(heapq.heappop(self._heap)[2])
        return due

    def __bool__(self) -> bool:
        return bool(self._heap)


@runtime_checkable
class ComputeBackend(Protocol):
    """Models task compute and memory-access duration and progress."""

    def predict_next_completion(
        self,
        spec: TaskExecSpec,
        allocated_cores: int,
        base_power: float,
        state: TaskExecState,
    ) -> float: ...

    def advance(
        self,
        spec: TaskExecSpec,
        allocated_cores: int,
        base_power: float,
        elapsed_time: float,
        state: TaskExecState,
    ) -> StepAdvanceResult: ...

    def estimate_cores(
        self,
        task_load: float,
        slack_time: float,
        base_power: float,
        exp_io_t: float = 0.0,
    ) -> int: ...

    def task_load(self, exp_comp_t: float, base_size: float) -> float: ...

    def compute_cost(
        self,
        elapsed_time: float,
        allocated_cores: int,
        base_power: float,
    ) -> float: ...

    def realloc_latency(
        self,
        partition_cap: int,
        time_norm_factor: float = 1.0,
        dram_bw: float = BW_DRAM,
        tile_buffer_size: float = GLB_BUFFER_SIZE_PER_CORE,
    ) -> float: ...


@runtime_checkable
class CommBackend(Protocol):
    """Models inter-task communication/NoC transfer latency."""

    def schedule_transfers(
        self,
        src_task: str,
        dst_tasks: Sequence[str],
        curr_t: float,
        payload_bytes: Dict[str, float] | None = None,
    ) -> List[CommTransfer]: ...


@runtime_checkable
class PlacementMemoryHook(Protocol):
    """Optional hook for physical tile placement and on-chip memory checks."""

    def apply_placement(
        self,
        partition_id: str,
        prev_alloc: Dict[str, int],
        next_alloc: Dict[str, int],
    ) -> Dict[str, object]: ...

    def check_memory_feasible(
        self,
        partition_id: str,
        active_tasks: Sequence[str],
    ) -> bool: ...


@runtime_checkable
class ExecutionBackend(ComputeBackend, CommBackend, Protocol):
    """Composite protocol required by the event-driven scheduling loop."""


class IdealExecutionBackend:
    """Default execution backend matching existing approach_Eq ideal formulas."""

    def predict_next_completion(
        self,
        spec: TaskExecSpec,
        allocated_cores: int,
        base_power: float,
        state: TaskExecState,
    ) -> float:
        return sim_comp_time(
            task_load=state.remaining_load,
            allocated_resources=allocated_cores,
            base_power=base_power,
            exp_io_t=state.remaining_io_t,
        )

    def advance(
        self,
        spec: TaskExecSpec,
        allocated_cores: int,
        base_power: float,
        elapsed_time: float,
        state: TaskExecState,
    ) -> StepAdvanceResult:
        next_load, consumed = update_task_progress(
            init_load=state.remaining_load,
            elapsed_time=elapsed_time,
            res=allocated_cores,
            base_pwr=base_power,
        )
        finished = next_load <= 0
        return StepAdvanceResult(
            state=TaskExecState(
                remaining_load=max(0.0, next_load),
                remaining_io_t=0.0 if finished else state.remaining_io_t,
            ),
            consumed_load=consumed,
            finished=finished,
        )

    def estimate_cores(
        self,
        task_load: float,
        slack_time: float,
        base_power: float,
        exp_io_t: float = 0.0,
    ) -> int:
        return estimate_resource_requirement(
            task_load, slack_time, base_power, exp_io_t=exp_io_t
        )

    def task_load(self, exp_comp_t: float, base_size: float) -> float:
        return cal_load(exp_comp_t, base_size)

    def compute_cost(
        self,
        elapsed_time: float,
        allocated_cores: int,
        base_power: float,
    ) -> float:
        return cal_cost(elapsed_time, allocated_cores, base_power)

    def realloc_latency(
        self,
        partition_cap: int,
        time_norm_factor: float = 1.0,
        dram_bw: float = BW_DRAM,
        tile_buffer_size: float = GLB_BUFFER_SIZE_PER_CORE,
    ) -> float:
        return trasfer_realloc_as_task(
            dram_bw, partition_cap, tile_buffer_size, time_norm_factor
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
                arrival_time=elim_nume_error(curr_t),
                payload_bytes=payload_map.get(dst, 0.0),
            )
            for dst in dst_tasks
        ]
