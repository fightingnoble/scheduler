"""v2 hardware modeling protocols and ideal baseline implementations.

Global clock, event queues, and task running state stay in the upper
event-driven simulator (no ``ExecutionEngine``). Hardware models answer
physical queries and update only their own physical state (such as link
backlog bytes or optional tile layouts). See
``doc/spec/sim/execution_backend_interface.md``.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Protocol, Sequence, runtime_checkable

from cfgs.hardware import BW_DRAM, FLOPS_PER_CORE, GLB_BUFFER_SIZE_PER_CORE, elim_nume_error
from modeling.hardware.approach_Eq import (
    cal_cost,
    cal_load,
    estimate_resource_requirement,
    sim_comp_time,
    trasfer_realloc_as_task,
    update_task_progress,
)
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


# Transitional alias kept for tests/callers migrating in Commit 3.
StepAdvanceResult = StepResult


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


class IdealComputeModel:
    """Linear analytical ComputeModel + LinearPlanningModel with bound hardware params."""

    def __init__(
        self,
        base_power: float = FLOPS_PER_CORE,
        unit_align: bool | None = None,
        time_unit: float | None = None,
    ) -> None:
        self.base_power = float(base_power)
        self.unit_align = unit_align
        self.time_unit = time_unit

    def predict_duration(
        self,
        spec: TaskExecSpec,
        cores: int,
        rem_state: TaskExecState | None = None,
    ) -> float:
        load = spec.flops if rem_state is None else rem_state.remaining_load
        io_t = spec.exp_io_t if rem_state is None else rem_state.remaining_io_t
        return sim_comp_time(
            task_load=load,
            allocated_resources=cores,
            base_power=self.base_power,
            exp_io_t=io_t,
            unit_align=self.unit_align,
            time_unit=self.time_unit,
        )

    def advance(
        self,
        spec: TaskExecSpec,
        cores: int,
        elapsed_s: float,
        rem_state: TaskExecState,
    ) -> StepResult:
        next_load, consumed = update_task_progress(
            init_load=rem_state.remaining_load,
            elapsed_time=elapsed_s,
            res=cores,
            base_pwr=self.base_power,
        )
        finished = next_load <= 0
        return StepResult(
            state=TaskExecState(
                remaining_load=max(0.0, next_load),
                remaining_io_t=0.0 if finished else rem_state.remaining_io_t,
            ),
            consumed_load=consumed,
            finished=finished,
        )

    def estimate_cores(
        self,
        spec: TaskExecSpec,
        budget_s: float,
    ) -> int | None:
        cores = estimate_resource_requirement(
            task_load=spec.flops,
            slack_time=budget_s,
            base_power=self.base_power,
            exp_io_t=spec.exp_io_t,
        )
        return None if cores <= 0 else int(cores)

    def capacity(self, cores: int, duration_s: float) -> float:
        return cal_cost(elapsed_time=duration_s, res=cores, base_pwr=self.base_power)

    def linear_demand(self, spec: TaskExecSpec) -> LinearDemand:
        if self.base_power <= 0:
            raise ValueError("base_power must be positive for LinearPlanningModel")
        return LinearDemand(
            fixed_s=float(spec.exp_io_t),
            core_seconds=float(spec.flops) / self.base_power,
        )


class IdealCommModel:
    """Zero-delay, zero-contention CommModel."""

    def estimate_latency(
        self,
        src: str,
        dst: str,
        payload_bytes: float,
        curr_t: float = 0.0,
    ) -> float:
        return 0.0

    def on_inject(
        self,
        src: str,
        dst: str,
        payload_bytes: float,
        curr_t: float,
    ) -> None:
        return None

    def sync_clock(self, curr_t: float) -> None:
        return None

    def schedule_transfers(
        self,
        src_task: str,
        dst_tasks: Sequence[str],
        curr_t: float,
        payload_bytes: Dict[str, float] | None = None,
    ) -> List[CommTransfer]:
        sizes = payload_bytes or {}
        return [
            CommTransfer(
                src_task=src_task,
                dst_task=dst,
                arrival_time=curr_t,
                payload_bytes=float(sizes.get(dst, 0.0)),
            )
            for dst in dst_tasks
        ]


class StaticReallocationBound:
    """Partition-level static conservative switching upper bound."""

    def __init__(
        self,
        dram_bw: float = BW_DRAM,
        tile_buffer_size: float = GLB_BUFFER_SIZE_PER_CORE,
        time_norm_factor: float = 1.0,
    ) -> None:
        if dram_bw <= 0 or time_norm_factor <= 0 or tile_buffer_size < 0:
            raise ValueError("Invalid hardware parameters for StaticReallocationBound")
        self.dram_bw = float(dram_bw)
        self.tile_buffer_size = float(tile_buffer_size)
        self.time_norm_factor = float(time_norm_factor)

    def upper_bound(self, partition_cores: int) -> float:
        return float(
            trasfer_realloc_as_task(
                self.dram_bw,
                partition_cores,
                self.tile_buffer_size,
                self.time_norm_factor,
            )
        )


class IdealExecutionBackend:
    """Convenience bundle exposing default v2 ideal compute/comm/reallocation models.

    Transitional v1 forwarding methods remain briefly until Commit 3 completes
    migration of ``approach/``.
    """

    def __init__(
        self,
        base_power: float = FLOPS_PER_CORE,
        dram_bw: float = BW_DRAM,
        tile_buffer_size: float = GLB_BUFFER_SIZE_PER_CORE,
        time_norm_factor: float = 1.0,
        unit_align: bool | None = None,
        time_unit: float | None = None,
    ) -> None:
        self.compute_model = IdealComputeModel(
            base_power=base_power,
            unit_align=unit_align,
            time_unit=time_unit,
        )
        self.comm_model = IdealCommModel()
        self.realloc_bound = StaticReallocationBound(
            dram_bw=dram_bw,
            tile_buffer_size=tile_buffer_size,
            time_norm_factor=time_norm_factor,
        )
        self.base_power = self.compute_model.base_power

    # --- v2 ComputeModel + LinearPlanningModel ---
    def predict_duration(
        self, spec: TaskExecSpec, cores: int, rem_state: TaskExecState | None = None
    ) -> float:
        return self.compute_model.predict_duration(spec, cores, rem_state)

    def advance(
        self, spec: TaskExecSpec, cores: int, elapsed_s: float, rem_state: Any, state: Any = None
    ) -> StepResult:
        # Transitional v1 signature (spec, cores, base_power, elapsed_time, state) removed in Commit 3.
        if state is not None:
            base_power = float(elapsed_s)
            dt = float(rem_state)
            next_load, consumed = update_task_progress(state.remaining_load, dt, cores, base_power)
            finished = next_load <= 0
            return StepResult(
                TaskExecState(max(0.0, next_load), 0.0 if finished else state.remaining_io_t),
                consumed,
                finished,
            )
        return self.compute_model.advance(spec, cores, elapsed_s, rem_state)

    def estimate_cores(
        self, spec: Any, budget_s: float, base_power: float | None = None, exp_io_t: float = 0.0
    ) -> int | None:
        # Transitional v1 signature (task_load, slack, base_power, exp_io_t) removed in Commit 3.
        if base_power is not None:
            return estimate_resource_requirement(float(spec), float(budget_s), float(base_power), exp_io_t=exp_io_t)
        return self.compute_model.estimate_cores(spec, budget_s)

    def capacity(self, cores: int, duration_s: float) -> float:
        return self.compute_model.capacity(cores, duration_s)

    def linear_demand(self, spec: TaskExecSpec) -> LinearDemand:
        return self.compute_model.linear_demand(spec)

    # --- v2 CommModel ---
    def estimate_latency(
        self, src: str, dst: str, payload_bytes: float, curr_t: float = 0.0
    ) -> float:
        return self.comm_model.estimate_latency(src, dst, payload_bytes, curr_t)

    def on_inject(
        self, src: str, dst: str, payload_bytes: float, curr_t: float
    ) -> None:
        self.comm_model.on_inject(src, dst, payload_bytes, curr_t)

    def sync_clock(self, curr_t: float) -> None:
        self.comm_model.sync_clock(curr_t)

    def schedule_transfers(
        self,
        src_task: str,
        dst_tasks: Sequence[str],
        curr_t: float,
        payload_bytes: Dict[str, float] | None = None,
    ) -> List[CommTransfer]:
        return self.comm_model.schedule_transfers(src_task, dst_tasks, curr_t, payload_bytes)

    # --- v2 ReallocationBound ---
    def upper_bound(self, partition_cores: int) -> float:
        return self.realloc_bound.upper_bound(partition_cores)

    # --- Transitional v1 aliases (removed once approach/ migrates in Commit 3) ---
    def predict_next_completion(
        self, spec: TaskExecSpec, allocated_cores: int, base_power: float, state: TaskExecState
    ) -> float:
        return sim_comp_time(
            task_load=state.remaining_load,
            allocated_resources=allocated_cores,
            base_power=base_power,
            exp_io_t=state.remaining_io_t,
            unit_align=self.compute_model.unit_align,
            time_unit=self.compute_model.time_unit,
        )

    def task_load(self, exp_comp_t: float, base_size: float) -> float:
        return cal_load(exp_comp_t, base_size)

    def compute_cost(self, elapsed_time: float, allocated_cores: int, base_power: float) -> float:
        return cal_cost(elapsed_time, allocated_cores, base_power)

    def realloc_latency(
        self,
        partition_cap: int,
        time_norm_factor: float = 1.0,
        dram_bw: float = BW_DRAM,
        tile_buffer_size: float = GLB_BUFFER_SIZE_PER_CORE,
    ) -> float:
        return trasfer_realloc_as_task(dram_bw, partition_cap, tile_buffer_size, time_norm_factor)

# Transitional alias removed in Commit 3 once approach/ migrates.
ComputeBackend = ComputeModel
