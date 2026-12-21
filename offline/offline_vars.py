"""Constants used exclusively by offline planning and legacy runtime."""

from cfgs.hardware import FLOPS_PER_CORE

trace_list = []
numerical_error_tol_rel = 0.01

flop1n_error_tol_abs = FLOPS_PER_CORE * 1e-9
flop1u_error_tol_bit = 7
time1n_error_tol_abs = 1e-9

fork_pid_base = 1000
max_fork_candi_num = 20
max_fork_pid = 100

partition_max = 9999
