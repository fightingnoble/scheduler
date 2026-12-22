"""v2 hardware model adapters and unified 1D/2D/SRAM placement hooks."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from cfgs.hardware import (
    AVG_HOP_NUM,
    BROADCAST_SCALER,
    BW_DRAM,
    FLOPS_PER_CORE,
    GLB_BUFFER_SIZE_PER_CORE,
    LAT_PER_HOP,
)
from modeling import sim_time as _sim_time
from modeling.event_gen.e2e_latency import exp_jitter, jitter_gen_biside
from modeling.hardware.approach_Eq import (
    cal_cost,
    estimate_resource_requirement,
    trasfer_realloc_as_task,
)
from modeling.hardware.buffer import Buffer, Data
from modeling.hardware.exec_backend import (
    CommModel,
    CommTransfer,
    ComputeModel,
    ContextSample,
    IdealComputeModel,
    IdealExecutionBackend,
    LegacyContextModel,
    PlacementMemoryHook,
    PlacementResult,
    ReallocationBound,
    StaticReallocationBound,
    StepResult,
    TaskExecSpec,
    TaskExecState,
)
from modeling.hardware.mapper.mem_planner import Block, MemMap
from modeling.hardware.mapper.tile_2d_mesh_mapper_fixed import Tile2DMeshMapper
from modeling.hardware.noc import NoC_model, ideal_model
from modeling.hardware.performance import avg_trasfer_time, cal_lat, slack_comp
from modeling.hardware.resource_agent import Resource_model_int
from modeling.sim_time import normalize_time_to_unit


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


@dataclass
class NoCCommAdapter:
    """CommModel backed by a NoC_model with monotonic clock synchronization."""

    noc: NoC_model
    default_payload_bytes: float = 0.0
    _last_t: float | None = field(default=None, init=False, repr=False)

    def _validate_monotonic(self, curr_t: float) -> float:
        t = float(curr_t)
        if not math.isfinite(t) or (self._last_t is not None and t < self._last_t):
            raise ValueError("CommModel time must be finite and nondecreasing")
        return t

    def sync_clock(self, curr_t: float) -> None:
        t = self._validate_monotonic(curr_t)
        self.noc.update_overtime(t)
        self._last_t = t

    def estimate_latency(
        self, src: str, dst: str, payload_bytes: float, curr_t: float = 0.0
    ) -> float:
        if curr_t is not None and (self._last_t is not None or curr_t != 0.0):
            self.sync_clock(curr_t)
        return float(self.noc.get_comm_latency(src, dst, payload_bytes))

    def on_inject(
        self, src: str, dst: str, payload_bytes: float, curr_t: float
    ) -> None:
        t = self._validate_monotonic(curr_t)
        if payload_bytes:
            self.noc.update_inject(payload_bytes, src, dst, t)
        else:
            self.noc.update_overtime(t)
        self._last_t = t

    def schedule_transfers(
        self,
        src_task: str,
        dst_tasks: Sequence[str],
        curr_t: float,
        payload_bytes: Dict[str, float] | None = None,
    ) -> List[CommTransfer]:
        sizes = payload_bytes or {}
        self.sync_clock(curr_t)
        transfers: List[CommTransfer] = []
        for dst in dst_tasks:
            size = sizes.get(dst, self.default_payload_bytes)
            duration = self.noc.get_comm_latency(src_task, dst, size)
            if size:
                self.noc.update_inject(size, src_task, dst, curr_t)
            transfers.append(CommTransfer(src_task, dst, curr_t + duration, size))
        return transfers

    @property
    def backlog_bytes(self) -> float:
        state = getattr(self.noc, "state", None)
        if isinstance(state, dict):
            return float(state.get("remained_packets_size", 0.0))
        return 0.0

    def advance_clock(self, curr_t: float) -> None:
        self.sync_clock(curr_t)


class LegacyPerfCommAdapter:
    """CommModel encapsulating legacy avg_trasfer_time, exp_jitter, and multicast scaler."""

    def __init__(
        self,
        ideal: bool = True,
        jitter_sim_para: Any = None,
        seed: int = 0,
        broadcast_scaler: float = BROADCAST_SCALER,
    ) -> None:
        self.ideal = bool(ideal)
        self.broadcast_scaler = float(broadcast_scaler)
        self._curr_t: float = 0.0
        self._comm_lat_gen = (
            exp_jitter(1, jitter_sim_para, size=1, seed=seed) if not self.ideal else None
        )

    def estimate_latency(
        self, src: str, dst: str, payload_bytes: float, curr_t: float = 0.0
    ) -> float:
        slow_down = 0 if self.ideal else self._comm_lat_gen()
        lat = float(avg_trasfer_time(payload_bytes, slow_down))
        if dst == "broadcast":
            lat *= self.broadcast_scaler
        return lat

    def on_inject(
        self, src: str, dst: str, payload_bytes: float, curr_t: float
    ) -> None:
        self.sync_clock(curr_t)

    def sync_clock(self, curr_t: float) -> None:
        t = float(curr_t)
        if not math.isfinite(t) or t < self._curr_t:
            raise ValueError("LegacyPerfCommAdapter time must be finite and nondecreasing")
        self._curr_t = t


class LegacyStochasticContextModel:
    """Single-sample legacy stochastic context-switch model for offline/legacy paths."""

    def __init__(
        self,
        seed: int = 0,
        scale: float = 0.2,
        dram_bw: float = BW_DRAM,
        tile_buffer_size: float = GLB_BUFFER_SIZE_PER_CORE,
        head_latency: float = AVG_HOP_NUM * LAT_PER_HOP,
    ) -> None:
        self.dram_bw = float(dram_bw)
        self.tile_buffer_size = float(tile_buffer_size)
        self.head_latency = float(head_latency)
        self._ctx_size_gen = jitter_gen_biside(1, {"scale": scale}, size=1, seed=seed)

    def roll_payload_bytes(self) -> float:
        return float((self._ctx_size_gen() + 0.8) * self.tile_buffer_size)

    def sample(self, core_equivalents: float = 1.0) -> ContextSample:
        payload = self.roll_payload_bytes() * float(core_equivalents)
        latency = payload / self.dram_bw + self.head_latency
        return ContextSample(payload_bytes=payload, latency_s=latency)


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


@dataclass
class MemMapMemoryHook:
    """Contiguous on-chip address-space feasibility check backed by MemMap."""

    capacity_bytes: int
    task_bytes: Dict[str, int]
    strategy: str = "best_fit"

    def __post_init__(self):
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


class MeshPlacementAdapter:
    """2D Mesh PlacementMemoryHook with read-only feasibility and atomic commit."""

    def __init__(self, mapper: Tile2DMeshMapper, memory_hook: Any | None = None):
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


class PerformanceComputeAdapter:
    """ComputeModel backed by model.performance and optional Resource_model_int variance."""

    def __init__(
        self,
        var_sl: float = 0.0,
        var_ld: float = 1.0,
        lat_jitter: float = 0.0,
        exec_var_en: bool = False,
        exec_var_para: Dict[str, Any] | None = None,
        seed: int = 0,
        base_power: float = FLOPS_PER_CORE,
        unit_align: bool | None = None,
        time_unit: float | None = None,
    ):
        if not math.isfinite(var_sl) or not (0.0 <= var_sl < 1.0):
            raise ValueError("var_sl must be finite and in [0, 1)")
        if not math.isfinite(var_ld) or var_ld <= 0.0:
            raise ValueError("var_ld must be finite and positive")
        if not math.isfinite(lat_jitter) or lat_jitter < 0.0:
            raise ValueError("lat_jitter must be finite and nonnegative")
        self.base_power = float(base_power)
        self.unit_align = unit_align
        self.time_unit = time_unit
        self.var_sl = float(var_sl)
        self.var_ld = float(var_ld)
        self.lat_jitter = float(lat_jitter)
        self.exec_var_en = bool(exec_var_en)
        self._rsc = (
            Resource_model_int(size=1, exec_var_en=True, exec_var_para=exec_var_para or {}, seed=seed)
            if self.exec_var_en
            else None
        )
        self._task_var_sl: Dict[str, float] = {}

    def _effective_var_sl(self, task_id: str) -> float:
        if not self.exec_var_en or self._rsc is None:
            return self.var_sl
        if task_id not in self._task_var_sl:
            sampled = float(self._rsc.var_gen())
            clamped = min(max(self.var_sl + sampled, 0.0), 1.0 - 1e-6)
            self._task_var_sl[task_id] = clamped
        return self._task_var_sl[task_id]

    def _validate_rate(self, allocated_cores: int, base_power: float) -> float:
        rate = allocated_cores * base_power
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("allocated_cores * base_power must be finite and positive")
        return rate

    def _remaining_overhead(self, state: TaskExecState) -> float:
        return self.lat_jitter if state.remaining_overhead_t is None else max(0.0, state.remaining_overhead_t)

    def predict_duration(
        self,
        spec: TaskExecSpec,
        cores: int,
        rem_state: TaskExecState | None = None,
    ) -> float:
        state = (
            TaskExecState(remaining_load=spec.flops, remaining_io_t=spec.exp_io_t)
            if rem_state is None
            else rem_state
        )
        rem_overhead = self._remaining_overhead(state)
        if state.remaining_load <= 0.0 and state.remaining_io_t <= 0.0 and rem_overhead <= 0.0:
            return 0.0
        rate = self._validate_rate(cores, self.base_power)
        raw_dur = max(0.0, state.remaining_load) / rate + max(0.0, state.remaining_io_t)
        eff_sl = self._effective_var_sl(spec.task_id)
        dur = float(cal_lat(raw_dur, lat_jitter=rem_overhead, var_sl=eff_sl, var_ld=self.var_ld))
        if self.unit_align:
            unit = _sim_time.time_unit if self.time_unit is None else self.time_unit
            return normalize_time_to_unit(dur, unit)
        return dur

    def advance(
        self,
        spec: TaskExecSpec,
        cores: int,
        elapsed_s: float,
        rem_state: TaskExecState,
    ) -> StepResult:
        if not math.isfinite(elapsed_s) or elapsed_s < 0.0:
            raise ValueError("elapsed_s must be finite and nonnegative")
        rem_overhead = self._remaining_overhead(rem_state)
        if rem_state.remaining_load <= 0.0 and rem_state.remaining_io_t <= 0.0 and rem_overhead <= 0.0:
            return StepResult(TaskExecState(0.0, 0.0, 0.0), 0.0, True)
        rate = self._validate_rate(cores, self.base_power)
        if elapsed_s < rem_overhead:
            return StepResult(
                TaskExecState(rem_state.remaining_load, rem_state.remaining_io_t, rem_overhead - elapsed_s),
                0.0,
                False,
            )
        post_overhead = elapsed_s - rem_overhead
        eff_sl = self._effective_var_sl(spec.task_id)
        raw_dur = max(0.0, rem_state.remaining_load) / rate + max(0.0, rem_state.remaining_io_t)
        eff_elapsed = max(0.0, float(slack_comp(post_overhead, lat_jitter=0.0, var_sl=eff_sl, var_ld=self.var_ld)))
        if eff_elapsed + 1e-12 >= raw_dur:
            return StepResult(TaskExecState(0.0, 0.0, 0.0), float(rem_state.remaining_load), True)
        rem_io = max(0.0, rem_state.remaining_io_t - eff_elapsed)
        comp_elapsed = max(0.0, eff_elapsed - max(0.0, rem_state.remaining_io_t))
        consumed = min(rem_state.remaining_load, comp_elapsed * rate)
        rem_load = max(0.0, rem_state.remaining_load - consumed)
        finished = rem_load <= 0.0
        if finished:
            rem_io = 0.0
        return StepResult(TaskExecState(rem_load, rem_io, 0.0), float(consumed), finished)

    def estimate_cores(self, spec: TaskExecSpec, budget_s: float) -> int | None:
        eff_slack = max(0.0, float(slack_comp(budget_s, lat_jitter=self.lat_jitter, var_sl=self.var_sl, var_ld=self.var_ld)))
        cores = estimate_resource_requirement(spec.flops, eff_slack, self.base_power, exp_io_t=spec.exp_io_t)
        return None if cores <= 0 else int(cores)

    def capacity(self, cores: int, duration_s: float) -> float:
        return cal_cost(duration_s, cores, self.base_power)


@dataclass
class CompositeHardwareBackend:
    """Delegate v2 modeling protocols to independent hardware model instances."""

    comm_model: CommModel
    compute_model: ComputeModel = field(default_factory=IdealComputeModel)
    realloc_bound: ReallocationBound = field(default_factory=StaticReallocationBound)
    placement_hook: PlacementMemoryHook | None = None

    @property
    def base_power(self) -> float:
        return float(getattr(self.compute_model, "base_power", FLOPS_PER_CORE))

    def predict_duration(
        self, spec: TaskExecSpec, cores: int, rem_state: TaskExecState | None = None
    ) -> float:
        return self.compute_model.predict_duration(spec, cores, rem_state)

    def advance(
        self, spec: TaskExecSpec, cores: int, elapsed_s: float, rem_state: TaskExecState
    ) -> StepResult:
        return self.compute_model.advance(spec, cores, elapsed_s, rem_state)

    def estimate_cores(self, spec: TaskExecSpec, budget_s: float) -> int | None:
        return self.compute_model.estimate_cores(spec, budget_s)

    def capacity(self, cores: int, duration_s: float) -> float:
        return self.compute_model.capacity(cores, duration_s)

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

    def upper_bound(self, partition_cores: int) -> float:
        return self.realloc_bound.upper_bound(partition_cores)

    def feasible(self, partition_id: str, target_alloc: Mapping[Any, int]) -> bool:
        return self.placement_hook is None or self.placement_hook.feasible(partition_id, target_alloc)

    def commit(self, partition_id: str, target_alloc: Mapping[Any, int]) -> PlacementResult:
        if self.placement_hook is None:
            raise RuntimeError("No placement_hook configured on CompositeHardwareBackend")
        return self.placement_hook.commit(partition_id, target_alloc)

    # Transitional v1 aliases removed once approach/ migrates in Commit 3.
    def predict_next_completion(
        self, spec: TaskExecSpec, allocated_cores: int, base_power: float, state: TaskExecState
    ) -> float:
        old = getattr(self.compute_model, "base_power", None)
        if old is not None and base_power != old:
            self.compute_model.base_power = base_power
            try:
                return self.compute_model.predict_duration(spec, allocated_cores, state)
            finally:
                self.compute_model.base_power = old
        return self.compute_model.predict_duration(spec, allocated_cores, state)

    def task_load(self, exp_comp_t: float, base_size: float) -> float:
        return exp_comp_t * base_size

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


def create_offline_models(
    base_power: float = FLOPS_PER_CORE,
    dram_bw: float = BW_DRAM,
) -> Tuple[IdealComputeModel, NoCCommAdapter]:
    """Return unaligned ideal compute model and DRAM-bandwidth comm model for offline paths."""
    return (
        IdealComputeModel(base_power=base_power, unit_align=False),
        NoCCommAdapter(noc=ideal_model(ideal_bw=dram_bw)),
    )


def create_execution_backend(mode: str = "ideal", **kwargs: Any):
    """Unified factory selecting 'ideal' or 'hw' v2 hardware model bundle."""
    base_power = kwargs.get("base_power", FLOPS_PER_CORE)
    dram_bw = kwargs.get("dram_bw", BW_DRAM)
    tile_buffer_size = kwargs.get("tile_buffer_size", GLB_BUFFER_SIZE_PER_CORE)
    time_norm_factor = kwargs.get("time_norm_factor", 1.0)
    if mode == "ideal":
        return IdealExecutionBackend(
            base_power=base_power,
            dram_bw=dram_bw,
            tile_buffer_size=tile_buffer_size,
            time_norm_factor=time_norm_factor,
            unit_align=kwargs.get("unit_align"),
            time_unit=kwargs.get("time_unit"),
        )
    if mode == "hw":
        compute = kwargs.get("compute_model") or kwargs.get("compute_backend")
        if compute is None:
            compute = PerformanceComputeAdapter(
                var_sl=kwargs.get("var_sl", 0.0),
                var_ld=kwargs.get("var_ld", 1.0),
                lat_jitter=kwargs.get("lat_jitter", 0.0),
                exec_var_en=kwargs.get("exec_var_en", False),
                exec_var_para=kwargs.get("exec_var_para"),
                seed=kwargs.get("seed", 0),
                base_power=base_power,
                unit_align=kwargs.get("unit_align"),
                time_unit=kwargs.get("time_unit"),
            )
        comm = kwargs.get("comm_model") or kwargs.get("comm_backend")
        if comm is None:
            noc = kwargs.get("noc") or ideal_model(ideal_bw=kwargs.get("ideal_bw", dram_bw))
            comm = NoCCommAdapter(noc=noc, default_payload_bytes=kwargs.get("default_payload_bytes", 0.0))
        realloc_bound = kwargs.get("realloc_bound") or StaticReallocationBound(
            dram_bw=dram_bw,
            tile_buffer_size=tile_buffer_size,
            time_norm_factor=time_norm_factor,
        )
        placement_hook = kwargs.get("placement_hook")
        if placement_hook is None and any(k in kwargs for k in ("mapper", "cap_list", "memory_hook", "task_bytes")):
            mapper = kwargs.get("mapper")
            if mapper is None:
                cap_list = kwargs.get("cap_list") or [1]
                total_tiles = max(1, sum(int(c) for c in cap_list))
                h = max(1, math.isqrt(total_tiles))
                w = max(1, math.ceil(total_tiles / h))
                mapper = Tile2DMeshMapper(w, h)
            memory_hook = kwargs.get("memory_hook")
            if memory_hook is None and kwargs.get("task_bytes") is not None:
                memory_mode = kwargs.get("memory_mode", "buffer")
                if memory_mode == "buffer":
                    memory_hook = BufferMemoryHook(
                        capacity_bytes=kwargs.get("buffer_capacity_bytes", 0),
                        task_bytes=kwargs["task_bytes"],
                    )
                elif memory_mode == "memmap":
                    memory_hook = MemMapMemoryHook(
                        capacity_bytes=kwargs.get("buffer_capacity_bytes", 0),
                        task_bytes=kwargs["task_bytes"],
                        strategy=kwargs.get("memmap_strategy", "best_fit"),
                    )
                else:
                    raise ValueError(f"Unsupported memory_mode: {memory_mode!r}. Expected 'buffer' or 'memmap'.")
            placement_hook = MeshPlacementAdapter(mapper=mapper, memory_hook=memory_hook)
        return CompositeHardwareBackend(
            comm_model=comm,
            compute_model=compute,
            realloc_bound=realloc_bound,
            placement_hook=placement_hook,
        )
    raise ValueError(f"Unsupported execution backend mode: {mode!r}. Expected 'ideal' or 'hw'.")
