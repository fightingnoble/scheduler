"""Shared hardware platform parameters."""

FLOPS_PER_CORE = 0.5
GLB_BUFFER_SIZE_PER_CORE = 156.25E3  # Bytes
BW_DRAM = 100E9  # Bytes/s
LAT_PER_HOP = 10e-9  # Seconds
AVG_HOP_NUM = 10
AVG_HEAD_LAT = AVG_HOP_NUM * LAT_PER_HOP
BROADCAST_SCALER = 1
