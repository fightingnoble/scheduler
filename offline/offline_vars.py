"""Constants used exclusively by offline planning and legacy runtime."""

from modeling.hardware.exec_backend import IdealComputeModel

trace_list = []
numerical_error_tol_rel = 0.01

flop1n_error_tol_abs = IdealComputeModel(unit_align=False).capacity(1, 1e-9)
flop1u_error_tol_bit = 7
time1n_error_tol_abs = 1e-9

fork_pid_base = 1000
max_fork_candi_num = 20
max_fork_pid = 100

partition_max = 9999
