"""Hardware adapters for the event-driven scheduler."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, cast

from modeling.hardware.exec_backend import (
    CommBackend, CommTransfer, ComputeBackend, IdealExecutionBackend,
    ReallocContext, ReallocOverheadBackend, StepAdvanceResult, TaskExecSpec, TaskExecState,
)
from modeling.hardware.buffer import Buffer, Data
from cfgs.hardware import BW_DRAM
from modeling.hardware.noc import NoC_model, ideal_model
from modeling.hardware.performance import cal_lat, slack_comp
from modeling.hardware.resource_agent import Resource_model_int
from modeling.hardware.mapper.tile_2d_mesh_mapper_fixed import Tile2DMeshMapper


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


class PerformanceComputeAdapter:
    """ComputeBackend backed by model.performance and optional Resource_model_int variance."""

    def __init__(
        self,
        var_sl: float = 0.0,
        var_ld: float = 1.0,
        lat_jitter: float = 0.0,
        exec_var_en: bool = False,
        exec_var_para: Dict[str, Any] | None = None,
        seed: int = 0,
    ):
        if not math.isfinite(var_sl) or not (0.0 <= var_sl < 1.0):
            raise ValueError("var_sl must be finite and in [0, 1)")
        if not math.isfinite(var_ld) or var_ld <= 0.0:
            raise ValueError("var_ld must be finite and positive")
        if not math.isfinite(lat_jitter) or lat_jitter < 0.0:
            raise ValueError("lat_jitter must be finite and nonnegative")
        self.var_sl = float(var_sl)
        self.var_ld = float(var_ld)
        self.lat_jitter = float(lat_jitter)
        self.exec_var_en = bool(exec_var_en)
        self._rsc = (
            Resource_model_int(size=1, exec_var_en=True, exec_var_para=exec_var_para or {}, seed=seed)
            if self.exec_var_en else None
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

    def predict_next_completion(
        self,
        spec: TaskExecSpec,
        allocated_cores: int,
        base_power: float,
        state: TaskExecState,
    ) -> float:
        rem_overhead = self._remaining_overhead(state)
        if state.remaining_load <= 0.0 and state.remaining_io_t <= 0.0 and rem_overhead <= 0.0:
            return 0.0
        rate = self._validate_rate(allocated_cores, base_power)
        raw_dur = max(0.0, state.remaining_load) / rate + max(0.0, state.remaining_io_t)
        eff_sl = self._effective_var_sl(spec.task_id)
        return float(cal_lat(raw_dur, lat_jitter=rem_overhead, var_sl=eff_sl, var_ld=self.var_ld))

    def advance(
        self,
        spec: TaskExecSpec,
        allocated_cores: int,
        base_power: float,
        elapsed_time: float,
        state: TaskExecState,
    ) -> StepAdvanceResult:
        if not math.isfinite(elapsed_time) or elapsed_time < 0.0:
            raise ValueError("elapsed_time must be finite and nonnegative")
        rem_overhead = self._remaining_overhead(state)
        if state.remaining_load <= 0.0 and state.remaining_io_t <= 0.0 and rem_overhead <= 0.0:
            return StepAdvanceResult(TaskExecState(0.0, 0.0, 0.0), 0.0, True)
        rate = self._validate_rate(allocated_cores, base_power)
        if elapsed_time < rem_overhead:
            return StepAdvanceResult(
                TaskExecState(state.remaining_load, state.remaining_io_t, rem_overhead - elapsed_time),
                0.0,
                False,
            )
        post_overhead = elapsed_time - rem_overhead
        eff_sl = self._effective_var_sl(spec.task_id)
        raw_dur = max(0.0, state.remaining_load) / rate + max(0.0, state.remaining_io_t)
        eff_elapsed = max(0.0, float(slack_comp(post_overhead, lat_jitter=0.0, var_sl=eff_sl, var_ld=self.var_ld)))
        if eff_elapsed + 1e-12 >= raw_dur:
            return StepAdvanceResult(TaskExecState(0.0, 0.0, 0.0), float(state.remaining_load), True)
        rem_io = max(0.0, state.remaining_io_t - eff_elapsed)
        comp_elapsed = max(0.0, eff_elapsed - max(0.0, state.remaining_io_t))
        consumed = min(state.remaining_load, comp_elapsed * rate)
        rem_load = max(0.0, state.remaining_load - consumed)
        finished = rem_load <= 0.0
        if finished:
            rem_io = 0.0
        return StepAdvanceResult(TaskExecState(rem_load, rem_io, 0.0), float(consumed), finished)


def create_execution_backend(mode: str = "ideal", **kwargs: Any):
    """Unified factory selecting 'ideal' or 'hw' ExecutionBackend."""
    if mode == "ideal":
        return IdealExecutionBackend()
    if mode == "hw":
        compute = kwargs.get("compute_backend")
        if compute is None:
            compute = PerformanceComputeAdapter(
                var_sl=kwargs.get("var_sl", 0.0),
                var_ld=kwargs.get("var_ld", 1.0),
                lat_jitter=kwargs.get("lat_jitter", 0.0),
                exec_var_en=kwargs.get("exec_var_en", False),
                exec_var_para=kwargs.get("exec_var_para"),
                seed=kwargs.get("seed", 0),
            )
        comm = kwargs.get("comm_backend")
        if comm is None:
            noc = kwargs.get("noc") or ideal_model(ideal_bw=kwargs.get("ideal_bw", BW_DRAM))
            comm = NoCCommAdapter(noc=noc, default_payload_bytes=kwargs.get("default_payload_bytes", 0.0))
        realloc = kwargs.get("realloc_backend")
        if realloc is None:
            mapper = kwargs.get("mapper")
            if mapper is None:
                cap_list = kwargs.get("cap_list") or [1]
                total_tiles = max(1, sum(int(c) for c in cap_list))
                h = max(1, math.isqrt(total_tiles))
                w = max(1, math.ceil(total_tiles / h))
                mapper = Tile2DMeshMapper(w, h)
            memory_hook = kwargs.get("memory_hook")
            if memory_hook is None and kwargs.get("task_bytes") is not None:
                memory_hook = BufferMemoryHook(
                    capacity_bytes=kwargs.get("buffer_capacity_bytes", 0),
                    task_bytes=kwargs["task_bytes"],
                )
            realloc = MeshReallocAdapter(mapper=mapper, memory_hook=memory_hook)
        return CompositeHardwareBackend(
            compute_backend=compute,
            comm_backend=comm,
            realloc_backend=realloc,
        )
    raise ValueError(f"Unsupported execution backend mode: {mode!r}. Expected 'ideal' or 'hw'.")
