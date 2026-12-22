"""Simulation clock alignment and numerical-tolerance comparison utilities.

Neutral module shared by scheduling, hardware modeling, and simulation loops.
"""

from __future__ import annotations

import math
from cfgs.hardware import elim_nume_error

time_unit = 1 
unit_align = True


def set_time_unit(timestep, int_slot):
    global time_unit
    if int_slot:
        time_unit = 1
        normalize_factor = timestep
    else:
        time_unit = timestep
        normalize_factor = 1
    return time_unit, normalize_factor


def normalize_time_to_unit(time_value: float, time_unit: float, mod:str='up') -> float:
    """
    将时间值标准化到时间单位
    
    Args:
        time_value: 原始时间值
        time_unit: 时间单位
    
    Returns:
        标准化后的时间值
    """
    assert mod in ['round', 'up', 'down']
    assert time_unit <= 1
    n_bit = round(math.log10(1/time_unit))
    if mod == 'round':
        return round(time_value, n_bit)
    elif mod == 'up':
        return math.ceil(time_value / time_unit) * time_unit
    elif mod == 'down':
        return math.floor(time_value / time_unit) * time_unit
    else:
        raise ValueError(f"Invalid mode: {mod}")



def calculate_slack_time(deadline: float, current_time: float, reallocation_slack: float = 0) -> float:
    """Calculate task slack time using current clock alignment settings."""
    if unit_align:
        return normalize_time_to_unit(deadline - current_time - reallocation_slack, time_unit, mod='down')
    return elim_nume_error(deadline - current_time - reallocation_slack)


# 专门的时间比较函数
def time_eq(time1: float, time2: float) -> bool:
    return elim_nume_error(time1) == elim_nume_error(time2)

def time_gt(time1: float, time2: float) -> bool:
    return elim_nume_error(time1) > elim_nume_error(time2)

def time_gtq(time1: float, time2: float) -> bool:
    return elim_nume_error(time1) >= elim_nume_error(time2)

def time_lt(time1: float, time2: float) -> bool:
    return elim_nume_error(time1) < elim_nume_error(time2)

def time_ltq(time1: float, time2: float) -> bool:
    return elim_nume_error(time1) <= elim_nume_error(time2)

def time_add(time1: float, time2: float) -> float:
    return elim_nume_error(time1 + time2)

def time_sub(time1: float, time2: float) -> float:
    return elim_nume_error(time1 - time2)
