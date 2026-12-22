"""Ideal analytical compute/reallocation formulas.

Clock alignment utilities live in ``modeling.sim_time`` and task workload
distributions live in ``modeling.workload_dist``.
"""

from __future__ import annotations

import math

from cfgs.hardware import elim_nume_error
from modeling import sim_time as _sim_time
from modeling.sim_time import (
    calculate_slack_time,
    normalize_time_to_unit,
    set_time_unit,
    time_add,
    time_eq,
    time_gt,
    time_gtq,
    time_lt,
    time_ltq,
    time_sub,
)
from modeling.workload_dist import (
    AccVarDist,
    IOVarDist,
    LoadVarDist,
    SenVarDist,
    Variation,
    cal_load,
    descrete_closure,
    discrete_quantile,
    dist_from_dict,
    expon_closure,
    get_discrete_param,
    get_task_load_and_base_size,
    get_truncexpon_param,
    get_truncnorm_para,
    init_var_dist,
    norm_closure,
    truncexpon_closure,
    truncnorm_closure,
)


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


def trasfer_realloc_as_task(BW_DRAM, cap, tile_buffer_size, time_norm_factor: float = 1.0):
    """Static partition-level reallocation switching upper bound."""
    return cap * tile_buffer_size / BW_DRAM / time_norm_factor
