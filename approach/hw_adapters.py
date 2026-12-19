"""Hardware adapters for the event-driven scheduler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, cast

from approach.exec_backend import (
    CommBackend, CommTransfer, ComputeBackend, IdealExecutionBackend,
    ReallocContext, ReallocOverheadBackend, StepAdvanceResult, TaskExecSpec, TaskExecState,
)
from model.buffer import Buffer, Data
from model.noc import NoC_model
from tile_2d_mesh_mapper_fixed import Tile2DMeshMapper


@dataclass
class NoCCommAdapter:
    """Price each outgoing edge at the bandwidth just before its injection."""

    noc: NoC_model
    default_payload_bytes: float = 0.0

    def schedule_transfers(
        self, src_task: str, dst_tasks: Sequence[str], curr_t: float,
        payload_bytes: Dict[str, float] | None = None,
    ) -> List[CommTransfer]:
        sizes = payload_bytes or {}
        self.noc.update_overtime(curr_t)
        transfers = []
        for dst in dst_tasks:
            size = sizes.get(dst, self.default_payload_bytes)
            duration = self.noc.get_comm_latency(src_task, dst, size)
            if size:
                self.noc.update_inject(size, src_task, dst, curr_t)
            transfers.append(CommTransfer(src_task, dst, curr_t + duration, size))
        return transfers


@dataclass
class BufferMemoryHook:
    """Check a fresh partition buffer against the active tasks' byte footprints."""

    capacity_bytes: int
    task_bytes: Dict[str, int]

    def __post_init__(self):
        if self.capacity_bytes < 0 or any(size < 0 for size in self.task_bytes.values()):
            raise ValueError("Buffer capacity and task sizes must be nonnegative")

    def check_memory_feasible(self, partition_id: str, active_tasks: Sequence[str]) -> bool:
        buffer = Buffer(self.capacity_bytes)
        for pid, task in enumerate(dict.fromkeys(active_tasks)):
            size = self.task_bytes.get(task)
            if size is None or not buffer.put(Data(pid, size, (task,), "input")):
                return False
        return True


class MeshReallocAdapter:
    """Share a physical mesh across partitions with graph-wide task IDs."""

    def __init__(self, mapper: Tile2DMeshMapper, memory_hook: BufferMemoryHook | None = None):
        self.mapper = mapper
        self.memory_hook = memory_hook
        self._tasks: Dict[str, set[str]] = {}

    def check_memory_feasible(self, partition_id: str, active_tasks: Sequence[str]) -> bool:
        return self.memory_hook is None or self.memory_hook.check_memory_feasible(partition_id, active_tasks)

    def apply_placement(
        self, partition_id: str, prev_alloc: Dict[str, int], next_alloc: Dict[str, int],
    ) -> Dict[str, object]:
        # Hold the other partitions fixed while reconciling changes made by
        # the scheduler between switches (e.g. it removes completed tasks).
        current = self.mapper.current_allocation
        fixed = {
            task: len(current[task])
            for part, tasks in self._tasks.items() if part != partition_id
            for task in tasks
        }
        if fixed.keys() & (prev_alloc.keys() | next_alloc.keys()):
            raise ValueError("Task is already placed in another partition")
        target = {**fixed, **next_alloc}
        previous = {**fixed, **prev_alloc}
        before = current
        if {task: len(tiles) for task, tiles in current.items()} != previous:
            # Reject an impossible target before changing the stored layout.
            self.mapper.validate_requirements(target)
            before = self.mapper.find_optimal_allocation(previous, current)
        after = self.mapper.find_optimal_allocation(target, before)
        allocation = {task: after[task] for task, count in next_alloc.items() if count}
        self._tasks[partition_id] = set(allocation)
        # Charge each task once for the larger of its incoming and outgoing sets.
        moved = sum(
            self.mapper.calculate_movement_cost(task, after.get(task, set()), before)
            for task in prev_alloc.keys() | next_alloc.keys()
        )
        return {"allocation": allocation, "moved_tiles": moved}

    def compute_realloc_latency(self, ctx: ReallocContext) -> float:
        if ctx.dram_bw <= 0 or ctx.time_norm_factor <= 0 or ctx.tile_buffer_size < 0:
            raise ValueError("Invalid DRAM bandwidth, time scale or tile buffer size")
        if max(sum(ctx.prev_alloc.values()), sum(ctx.next_alloc.values())) > ctx.partition_cap:
            raise ValueError("Tile demand exceeds partition capacity")
        placement = self.apply_placement(ctx.partition_id, ctx.prev_alloc, ctx.next_alloc)
        moved = cast(int, placement["moved_tiles"])
        return moved * ctx.tile_buffer_size / ctx.dram_bw / ctx.time_norm_factor


@dataclass
class CompositeHardwareBackend:
    """Delegate the execution protocol to independent hardware models."""

    comm_backend: CommBackend
    realloc_backend: ReallocOverheadBackend
    compute_backend: ComputeBackend = field(default_factory=IdealExecutionBackend)

    def predict_next_completion(
        self, spec: TaskExecSpec, allocated_cores: int, base_power: float, state: TaskExecState,
    ) -> float:
        return self.compute_backend.predict_next_completion(spec, allocated_cores, base_power, state)

    def advance(
        self, spec: TaskExecSpec, allocated_cores: int, base_power: float,
        elapsed_time: float, state: TaskExecState,
    ) -> StepAdvanceResult:
        return self.compute_backend.advance(spec, allocated_cores, base_power, elapsed_time, state)

    def schedule_transfers(
        self, src_task: str, dst_tasks: Sequence[str], curr_t: float,
        payload_bytes: Dict[str, float] | None = None,
    ) -> List[CommTransfer]:
        return self.comm_backend.schedule_transfers(src_task, dst_tasks, curr_t, payload_bytes)

    def compute_realloc_latency(self, ctx: ReallocContext) -> float:
        return self.realloc_backend.compute_realloc_latency(ctx)
