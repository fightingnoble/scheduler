"""Ideal linear analytical compute backend and formulas."""

from __future__ import annotations

import math

from cfgs.hardware import FLOPS_PER_CORE, elim_nume_error
from modeling import sim_time as _sim_time
from modeling.hardware.interfaces import (
    LinearDemand,
    StepResult,
    TaskExecSpec,
    TaskExecState,
)
from modeling.sim_time import normalize_time_to_unit


def update_task_progress(init_load: float, elapsed_time: float, res: float, base_pwr: float) -> tuple:
    """Advance task load linearly over ``elapsed_time``."""
    consumed = elapsed_time * res * base_pwr
    return elim_nume_error(init_load - consumed), elim_nume_error(consumed)


def cal_cost(elapsed_time: float, res: float, base_pwr: float) -> float:
    """Theoretical service capacity consumed over ``elapsed_time``."""
    return elim_nume_error(elapsed_time * res * base_pwr)


def sim_comp_time(
    task_load: float,
    allocated_resources: int,
    base_power: float,
    exp_io_t: float = 0.0,
    unit_align: bool | None = None,
    time_unit: float | None = None,
) -> float:
    """Estimate execution duration using optional per-call clock alignment."""
    if allocated_resources <= 0 or base_power <= 0:
        return float("inf")
    execution_time = task_load / (allocated_resources * base_power) + exp_io_t
    align = _sim_time.unit_align if unit_align is None else unit_align
    if align:
        unit = _sim_time.time_unit if time_unit is None else time_unit
        return normalize_time_to_unit(execution_time, unit)
    return elim_nume_error(execution_time)


def estimate_resource_requirement(
    task_load: float, slack_time: float, base_power: float, exp_io_t: float = 0.0
) -> int:
    """Minimum integer cores needed to finish ``task_load`` within ``slack_time``."""
    eff_slack = slack_time - float(exp_io_t)
    if eff_slack <= 0 or base_power <= 0:
        return 0
    return math.ceil(task_load / (eff_slack * base_power))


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
        if self.unit_align is False:
            if cores <= 0 or self.base_power <= 0:
                return float("inf")
            return float(load / (cores * self.base_power) + io_t)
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
