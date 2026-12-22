"""v2 hardware modeling protocols and data transfer objects.

Global clock, event queues, and task running state stay in the upper
event-driven simulator (no ``ExecutionEngine``). Hardware models answer
physical queries and update only their own physical state (such as link
backlog bytes or optional tile layouts). See
``doc/spec/sim/execution_backend_interface.md``.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Protocol, runtime_checkable

from modeling.sim_time import time_ltq


@dataclass(frozen=True)
class TaskExecSpec:
    """Immutable execution parameters for a single task instance."""

    task_id: str
    flops: float
    exp_io_t: float = 0.0


@dataclass(frozen=True)
class TaskExecState:
    """Remaining execution progress snapshot owned by the scheduling layer."""

    remaining_load: float
    remaining_io_t: float = 0.0
    remaining_overhead_t: float | None = None


@dataclass(frozen=True)
class StepResult:
    """Result of advancing a task execution state over an elapsed interval."""

    state: TaskExecState
    consumed_load: float
    finished: bool


@dataclass(frozen=True)
class LinearDemand:
    """Linear planning demand: duration = fixed_s + core_seconds / cores."""

    fixed_s: float
    core_seconds: float


@dataclass(frozen=True)
class ContextSample:
    """Single coherent sample of legacy context-switch payload and latency."""

    payload_bytes: float
    latency_s: float


@dataclass(frozen=True)
class PlacementResult:
    """Outcome of an atomic placement + memory-feasibility commit."""

    accepted: bool
    moved_tiles: int = 0
    layout: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CommTransfer:
    """Scheduled dependency/data transfer completion event between two tasks."""

    src_task: str
    dst_task: str
    arrival_time: float
    payload_bytes: float = 0.0


class CommEventQueue:
    """Order transfers by absolute arrival time, preserving FIFO for ties."""

    def __init__(self) -> None:
        self._heap: List[tuple[float, int, CommTransfer]] = []
        self._seq = 0

    def push(self, transfer: CommTransfer) -> None:
        heapq.heappush(self._heap, (transfer.arrival_time, self._seq, transfer))
        self._seq += 1

    def peek_next_time(self) -> float:
        return self._heap[0][0] if self._heap else float("inf")

    def pop_due(self, curr_t: float) -> List[CommTransfer]:
        due: List[CommTransfer] = []
        while self._heap and time_ltq(self._heap[0][0], curr_t):
            due.append(heapq.heappop(self._heap)[2])
        return due

    def __bool__(self) -> bool:
        return bool(self._heap)


@runtime_checkable
class ComputeModel(Protocol):
    """Pure physical compute model with instance-bound hardware parameters."""

    def predict_duration(
        self,
        spec: TaskExecSpec,
        cores: int,
        rem_state: TaskExecState | None = None,
    ) -> float: ...

    def advance(
        self,
        spec: TaskExecSpec,
        cores: int,
        elapsed_s: float,
        rem_state: TaskExecState,
    ) -> StepResult: ...

    def estimate_cores(
        self,
        spec: TaskExecSpec,
        budget_s: float,
    ) -> int | None: ...

    def capacity(
        self,
        cores: int,
        duration_s: float,
    ) -> float: ...


@runtime_checkable
class LinearPlanningModel(Protocol):
    """Optional extension supplying numerical coefficients for MIQCP solvers."""

    def linear_demand(self, spec: TaskExecSpec) -> LinearDemand: ...


@runtime_checkable
class CommModel(Protocol):
    """Physical communication latency and optional congestion-backlog model."""

    def estimate_latency(
        self,
        src: str,
        dst: str,
        payload_bytes: float,
        curr_t: float = 0.0,
    ) -> float: ...

    def on_inject(
        self,
        src: str,
        dst: str,
        payload_bytes: float,
        curr_t: float,
    ) -> None: ...

    def sync_clock(self, curr_t: float) -> None: ...


@runtime_checkable
class ReallocationBound(Protocol):
    """Static partition-level reallocation switching upper bound (seconds)."""

    def upper_bound(self, partition_cores: int) -> float: ...


@runtime_checkable
class LegacyContextModel(Protocol):
    """Isolated legacy stochastic context-switch model for offline/legacy paths."""

    def sample(self, core_equivalents: float = 1.0) -> ContextSample: ...


@runtime_checkable
class PlacementMemoryHook(Protocol):
    """Optional hook for joint physical placement and on-chip memory checks."""

    def feasible(
        self,
        partition_id: str,
        target_alloc: Mapping[Any, int],
    ) -> bool: ...

    def commit(
        self,
        partition_id: str,
        target_alloc: Mapping[Any, int],
    ) -> PlacementResult: ...
