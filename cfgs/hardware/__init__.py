"""Global hardware parameters and numerical precision constants."""

from .hw_params import (
    AVG_HEAD_LAT,
    AVG_HOP_NUM,
    BROADCAST_SCALER,
    BW_DRAM,
    FLOPS_PER_CORE,
    GLB_BUFFER_SIZE_PER_CORE,
    LAT_PER_HOP,
)
from .numerical import (
    elim_error,
    elim_nume_error,
    numerical_error_tol_abs,
    numerical_tol_bit,
)

__all__ = [
    "AVG_HEAD_LAT",
    "AVG_HOP_NUM",
    "BROADCAST_SCALER",
    "BW_DRAM",
    "FLOPS_PER_CORE",
    "GLB_BUFFER_SIZE_PER_CORE",
    "LAT_PER_HOP",
    "elim_error",
    "elim_nume_error",
    "numerical_error_tol_abs",
    "numerical_tol_bit",
]
