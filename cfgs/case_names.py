"""Scheduling strategy and test-case naming constants."""

case_name_bp = r"bin_pack_new"
case_name_glb = r"glb_dyn"
case_name_dyn = r"dyn"
case_name_cyc = r"cyclic"
case_name_fifo = r"fifo"
case_name_pglb = r"pglb"
case_suffix_N_barrier = r"_barrier_dis"

case_name_bp_input = r"bin_pack_new"
case_name_glb_input = r"glb_dynamic"
one_stage_case_coll = [case_name_glb_input]

case_name_dyn_input = r"dynamic"
case_name_cyc_input = r"cyclic"
case_name_fifo_input = r"fifo"
case_name_pglb_input = r"partitioned_glb_dynamic"
two_stage_case_coll = [
    case_name_dyn_input,
    case_name_cyc_input,
    case_name_pglb_input,
    case_name_fifo_input,
]
