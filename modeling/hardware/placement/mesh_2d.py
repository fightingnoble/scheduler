"""2D Mesh PlacementMemoryHook with read-only feasibility and atomic commit."""

from __future__ import annotations

import copy
from typing import Any, Dict, Mapping, Sequence, Tuple

from modeling.hardware.interfaces import PlacementResult
from modeling.hardware.placement.tile_2d_mesh import Tile2DMeshMapper


class MeshPlacementAdapter:
    """2D Mesh PlacementMemoryHook with read-only feasibility and atomic commit."""

    def __init__(self, mapper: Tile2DMeshMapper, memory_hook: Any | None = None) -> None:
        self.mapper = mapper
        self.memory_hook = memory_hook
        self._tasks: Dict[str, set[str]] = {}

    @property
    def occupied_tiles(self) -> int:
        return len(self.mapper.tile_occupancy)

    def reset(self) -> None:
        self.mapper.current_allocation.clear()
        self.mapper.tile_occupancy.clear()
        self._tasks.clear()

    def check_memory_feasible(self, partition_id: str, active_tasks: Sequence[str]) -> bool:
        return self.memory_hook is None or self.memory_hook.check_memory_feasible(partition_id, active_tasks)

    def _build_full_target(self, partition_id: str, target_alloc: Mapping[Any, int]) -> Tuple[Dict[str, int], bool]:
        current = self.mapper.current_allocation
        clean_target = {str(k): int(v) for k, v in target_alloc.items() if int(v) >= 0}
        if len(clean_target) != len(target_alloc):
            return {}, False
        fixed = {
            task: len(current[task])
            for part, tasks in self._tasks.items()
            if part != partition_id
            for task in tasks
            if task in current
        }
        if fixed.keys() & {k for k, v in clean_target.items() if v > 0}:
            return {}, False
        merged = {**fixed, **{k: v for k, v in clean_target.items() if v > 0}}
        return merged, True

    def feasible(self, partition_id: str, target_alloc: Mapping[Any, int]) -> bool:
        merged, ok = self._build_full_target(partition_id, target_alloc)
        if not ok:
            return False
        try:
            self.mapper.validate_requirements(merged)
        except ValueError:
            return False
        if self.memory_hook is not None:
            active = [str(k) for k, v in target_alloc.items() if int(v) > 0]
            if not self.memory_hook.check_memory_feasible(partition_id, active):
                return False
        return True

    def commit(self, partition_id: str, target_alloc: Mapping[Any, int]) -> PlacementResult:
        prev_alloc_map = copy.deepcopy(self.mapper.current_allocation)
        prev_occ = dict(self.mapper.tile_occupancy)
        prev_tasks = {p: set(ts) for p, ts in self._tasks.items()}
        if not self.feasible(partition_id, target_alloc):
            return PlacementResult(
                accepted=False,
                moved_tiles=0,
                layout={t: set(prev_alloc_map[t]) for t in prev_tasks.get(partition_id, set()) if t in prev_alloc_map},
            )
        clean_target = {str(k): int(v) for k, v in target_alloc.items() if int(v) > 0}
        merged, _ = self._build_full_target(partition_id, clean_target)
        try:
            after = self.mapper.find_optimal_allocation(merged, prev_alloc_map)
        except ValueError:
            self.mapper.current_allocation = prev_alloc_map
            self.mapper.tile_occupancy = prev_occ
            self._tasks = prev_tasks
            return PlacementResult(
                accepted=False,
                moved_tiles=0,
                layout={t: set(prev_alloc_map[t]) for t in prev_tasks.get(partition_id, set()) if t in prev_alloc_map},
            )
        allocation = {task: after[task] for task in clean_target}
        affected = prev_tasks.get(partition_id, set()) | set(allocation.keys())
        moved = sum(
            self.mapper.calculate_movement_cost(task, after.get(task, set()), prev_alloc_map)
            for task in affected
        )
        self._tasks[partition_id] = set(allocation.keys())
        return PlacementResult(accepted=True, moved_tiles=moved, layout=allocation)

    def apply_placement(
        self, partition_id: str, prev_alloc: Dict[str, int], next_alloc: Dict[str, int]
    ) -> Dict[str, object]:
        result = self.commit(partition_id, next_alloc)
        if not result.accepted:
            raise ValueError("Placement rejected by MeshPlacementAdapter")
        return {"allocation": result.layout, "moved_tiles": result.moved_tiles}
