"""On-chip memory feasibility hooks backed by Buffer or MemMap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

from modeling.hardware.legacy.buffer import Buffer, Data
from modeling.hardware.placement.mem_planner import Block, MemMap


@dataclass
class BufferMemoryHook:
    """Check a fresh partition buffer against the active tasks' byte footprints."""

    capacity_bytes: int
    task_bytes: Dict[str, int]

    def __post_init__(self) -> None:
        if self.capacity_bytes < 0 or any(size < 0 for size in self.task_bytes.values()):
            raise ValueError("Buffer capacity and task sizes must be nonnegative")

    def check_memory_feasible(self, partition_id: str, active_tasks: Sequence[str]) -> bool:
        buffer = Buffer(self.capacity_bytes)
        for pid, task in enumerate(dict.fromkeys(active_tasks)):
            size = self.task_bytes.get(task)
            if size is None or not buffer.put(Data(pid, size, (task,), "input")):
                return False
        return True


@dataclass
class MemMapMemoryHook:
    """Contiguous on-chip address-space feasibility check backed by MemMap."""

    capacity_bytes: int
    task_bytes: Dict[str, int]
    strategy: str = "best_fit"

    def __post_init__(self) -> None:
        if self.capacity_bytes < 0 or any(size < 0 for size in self.task_bytes.values()):
            raise ValueError("MemMap capacity and task sizes must be nonnegative")
        if self.strategy not in ("first_fit", "best_fit", "worst_fit"):
            raise ValueError(f"Unsupported MemMap strategy: {self.strategy!r}")

    def plan_layout(self, active_tasks: Sequence[str]) -> Dict[str, int] | None:
        mem = MemMap(self.capacity_bytes)
        placement_fn = {
            "first_fit": mem.first_fit_placement,
            "best_fit": mem.best_fit_placement,
            "worst_fit": mem.worst_fit_placement,
        }[self.strategy]
        offsets: Dict[str, int] = {}
        for pid, task in enumerate(dict.fromkeys(active_tasks)):
            size = self.task_bytes.get(task)
            if size is None or size > self.capacity_bytes:
                return None
            if size == 0:
                offsets[task] = 0
                continue
            block = Block(s=size, r=0.0, c=1.0, idx=pid, info=task)
            try:
                offset, interv_idx = placement_fn(block)
            except ValueError:
                return None
            mem.alloc(pid, offset, size, interv_idx)
            offsets[task] = offset
        return offsets

    def check_memory_feasible(self, partition_id: str, active_tasks: Sequence[str]) -> bool:
        return self.plan_layout(active_tasks) is not None
