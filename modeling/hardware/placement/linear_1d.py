"""Unified 1D physical core placement shared by plotting and legacy runtime."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from modeling.hardware.interfaces import PlacementResult


def build_1d_core_map(core_num_list: Sequence[int]) -> Dict[int, List[int]]:
    """Map partition index to contiguous 1D physical core indices."""
    core_mapping: Dict[int, List[int]] = {}
    start = 0
    for idx, count in enumerate(core_num_list):
        end = start + int(count)
        core_mapping[idx] = list(range(start, end))
        start = end
    return core_mapping


def _positions_to_runs(positions: Sequence[int]) -> Tuple[List[int], List[int]]:
    """Convert sorted core indices into contiguous (starts, sizes) runs."""
    if not positions:
        return [], []
    ordered = sorted(positions)
    starts = [ordered[0]]
    sizes: List[int] = []
    for i in range(len(ordered) - 1):
        if ordered[i + 1] != ordered[i] + 1:
            sizes.append(ordered[i] - starts[-1] + 1)
            starts.append(ordered[i + 1])
    sizes.append(ordered[-1] - starts[-1] + 1)
    return starts, sizes


def _runs_to_positions(starts: Sequence[int], sizes: Sequence[int]) -> List[int]:
    out: List[int] = []
    for s, sz in zip(starts, sizes):
        out.extend(range(s, s + sz))
    return out


class LinearCorePlacementAdapter:
    """Unified 1D physical core placement shared by plotting and legacy runtime."""

    def __init__(
        self,
        partition_cores: Dict[str, List[int]] | None = None,
        memory_hook: Any | None = None,
    ) -> None:
        self._partition_cores: Dict[str, List[int]] = {
            k: list(v) for k, v in (partition_cores or {}).items()
        }
        self.memory_hook = memory_hook
        # Per-partition task -> [starts, sizes, is_new]
        self._layouts: Dict[str, Dict[Any, List[Any]]] = {}

    def _cores_for(self, partition_id: str, target_alloc: Mapping[Any, int]) -> List[int]:
        if partition_id not in self._partition_cores:
            return list(range(sum(int(v) for v in target_alloc.values() if v > 0)))
        return list(self._partition_cores[partition_id])

    def _compute_next_layout(
        self,
        partition_id: str,
        target_alloc: Mapping[Any, int],
        core_pool: Sequence[int],
        current_layout: Dict[Any, List[Any]],
        preserve_order: bool = False,
    ) -> Tuple[bool, Dict[Any, List[Any]], int]:
        clean_target = {k: int(v) for k, v in target_alloc.items() if int(v) > 0}
        if any(int(v) < 0 for v in target_alloc.values()):
            return False, {}, 0
        if sum(clean_target.values()) > len(core_pool):
            return False, {}, 0

        if not current_layout and clean_target:
            new_layout: Dict[Any, List[Any]] = {}
            idx = 0
            for pid, sz in clean_target.items():
                picked = list(core_pool[idx : idx + sz])
                starts, sizes = _positions_to_runs(picked)
                new_layout[pid] = [starts, sizes, True]
                idx += sz
            return True, new_layout, sum(clean_target.values())

        new_layout = copy.deepcopy(current_layout)
        expired_pids = [pid for pid in list(new_layout.keys()) if pid not in clean_target]
        old_pids = [pid for pid in list(new_layout.keys()) if pid in clean_target]
        new_pids = [pid for pid in clean_target.keys() if pid not in current_layout]

        for pid in expired_pids:
            new_layout.pop(pid, None)

        used: set[int] = set()
        for pid, entry in new_layout.items():
            used.update(_runs_to_positions(entry[0], entry[1]))
        aval_pos = [c for c in core_pool if c not in used]

        size_minus: List[Any] = []
        size_plus: List[Any] = []
        iterable_old = sorted(old_pids) if preserve_order else old_pids
        for pid in iterable_old:
            old_pos = _runs_to_positions(current_layout[pid][0], current_layout[pid][1])
            old_size = len(old_pos)
            new_size = clean_target[pid]
            if new_size < old_size:
                size_minus.append(pid)
            elif new_size > old_size:
                size_plus.append(pid)

        for group in (size_minus, size_plus):
            for pid in group:
                new_size = clean_target[pid]
                old_entry = new_layout[pid]
                released = _runs_to_positions(old_entry[0], old_entry[1])
                aval_pos = sorted(aval_pos + released)
                cum_pos = old_entry[0][0]
                anchor = aval_pos.index(cum_pos)
                left_pos = aval_pos[:anchor]
                picked = aval_pos[anchor : anchor + new_size]
                if len(picked) < new_size:
                    picked = left_pos[-(new_size - len(picked)) :] + picked
                picked_set = set(picked)
                aval_pos = [c for c in aval_pos if c not in picked_set]
                starts, sizes = _positions_to_runs(picked)
                new_layout[pid] = [starts, sizes, old_entry[2]]

        for pid in new_pids:
            p_size = clean_target[pid]
            gap_start = None
            gap_size = 0
            aval_set = set(aval_pos)
            for pos in aval_pos:
                if gap_start is None:
                    gap_start = pos
                gap_size += 1
                if gap_size == p_size:
                    break
                if pos + 1 not in aval_set:
                    gap_start = None
                    gap_size = 0
            if gap_start is not None and gap_size == p_size:
                picked = list(range(gap_start, gap_start + gap_size))
                new_layout[pid] = [[gap_start], [gap_size], True]
            else:
                picked = aval_pos[:p_size]
                starts, sizes = _positions_to_runs(picked)
                new_layout[pid] = [starts, sizes, True]
            picked_set = set(picked)
            aval_pos = [c for c in aval_pos if c not in picked_set]

        moved = 0
        for pid in set(current_layout.keys()) | set(new_layout.keys()):
            old_set = set(_runs_to_positions(current_layout[pid][0], current_layout[pid][1])) if pid in current_layout else set()
            new_set = set(_runs_to_positions(new_layout[pid][0], new_layout[pid][1])) if pid in new_layout else set()
            moved += max(len(old_set - new_set), len(new_set - old_set))
        return True, new_layout, moved

    def feasible(self, partition_id: str, target_alloc: Mapping[Any, int]) -> bool:
        core_pool = self._cores_for(partition_id, target_alloc)
        if sum(int(v) for v in target_alloc.values() if v > 0) > len(core_pool):
            return False
        if any(int(v) < 0 for v in target_alloc.values()):
            return False
        if self.memory_hook is not None:
            active = [str(k) for k, v in target_alloc.items() if int(v) > 0]
            if not self.memory_hook.check_memory_feasible(partition_id, active):
                return False
        return True

    def commit(
        self,
        partition_id: str,
        target_alloc: Mapping[Any, int],
        preserve_order: bool = False,
    ) -> PlacementResult:
        if not self.feasible(partition_id, target_alloc):
            return PlacementResult(
                accepted=False,
                moved_tiles=0,
                layout=copy.deepcopy(self._layouts.get(partition_id, {})),
            )
        core_pool = self._cores_for(partition_id, target_alloc)
        ok, new_layout, moved = self._compute_next_layout(
            partition_id,
            target_alloc,
            core_pool,
            self._layouts.get(partition_id, {}),
            preserve_order=preserve_order,
        )
        if not ok:
            return PlacementResult(
                accepted=False,
                moved_tiles=0,
                layout=copy.deepcopy(self._layouts.get(partition_id, {})),
            )
        self._layouts[partition_id] = new_layout
        return PlacementResult(accepted=True, moved_tiles=moved, layout=copy.deepcopy(new_layout))

    def sync_position_dict(
        self,
        partition_id: str,
        position_dict: Dict[Any, List[Any]],
        target_alloc: Mapping[Any, int],
        core_pool: Sequence[int] | None = None,
        preserve_order: bool = False,
    ) -> PlacementResult:
        """Update an existing ``position_dict`` in place using the unified 1D algorithm."""
        if core_pool is not None:
            self._partition_cores[partition_id] = list(core_pool)
        self._layouts[partition_id] = copy.deepcopy(position_dict)
        result = self.commit(partition_id, target_alloc, preserve_order=preserve_order)
        if result.accepted:
            position_dict.clear()
            position_dict.update(result.layout)
        return result
