"""Non-ideal performance compute backend with jitter/slowdown scaling."""

from __future__ import annotations

import math
from typing import Any, Dict

from cfgs.hardware import FLOPS_PER_CORE
from modeling import sim_time as _sim_time
from modeling.event_gen.e2e_latency import exp_jitter
from modeling.hardware.compute.ideal import cal_cost, estimate_resource_requirement
from modeling.hardware.interfaces import StepResult, TaskExecSpec, TaskExecState
from modeling.sim_time import normalize_time_to_unit

cal_lat = lambda lat, lat_jitter=0, var_sl=0, var_ld=1: lat / (1 - var_sl) * var_ld + lat_jitter
slack_comp = lambda slack, lat_jitter=0, var_sl=1, var_ld=1: (slack - lat_jitter) * (1 - var_sl) / var_ld


class PerformanceComputeAdapter:
    """ComputeModel backed by cal_lat/slack_comp and optional exponential jitter."""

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
    ) -> None:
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
        self._var_gen = (
            exp_jitter(1, exec_var_para or {}, size=1, seed=seed)
            if self.exec_var_en
            else None
        )
        self._task_var_sl: Dict[str, float] = {}

    def _effective_var_sl(self, task_id: str) -> float:
        if not self.exec_var_en or self._var_gen is None:
            return self.var_sl
        if task_id not in self._task_var_sl:
            sampled = float(self._var_gen())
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
