"""Execution backend isolation protocols and ideal default implementation.

Separates the scheduling layer (approach/, sched/) from underlying compute,
communication/NoC, and reallocation-overhead execution simulators.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Protocol, Sequence, runtime_checkable

from modeling.hardware.approach_Eq import (
    elim_nume_error,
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


@dataclass(frozen=True)
class ReallocContext:
    """Context passed to the reallocation-overhead backend."""

    partition_id: str
    partition_cap: int
    tile_buffer_size: float
    dram_bw: float
    time_norm_factor: float = 1.0
    prev_alloc: Dict[str, int] = field(default_factory=dict)
    next_alloc: Dict[str, int] = field(default_factory=dict)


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
class ReallocOverheadBackend(Protocol):
    """Models partition blocking latency incurred by resource reallocation."""

    def compute_realloc_latency(self, ctx: ReallocContext) -> float: ...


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
class ExecutionBackend(ComputeBackend, CommBackend, ReallocOverheadBackend, Protocol):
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

    def compute_realloc_latency(self, ctx: ReallocContext) -> float:
        return trasfer_realloc_as_task(
            BW_DRAM=ctx.dram_bw,
            cap=ctx.partition_cap,
            tile_buffer_size=ctx.tile_buffer_size,
            time_norm_factor=ctx.time_norm_factor,
        )
