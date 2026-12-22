"""Static partition-level reallocation switching upper bound."""

from __future__ import annotations

from cfgs.hardware import BW_DRAM, GLB_BUFFER_SIZE_PER_CORE


def trasfer_realloc_as_task(BW_DRAM, cap, tile_buffer_size, time_norm_factor: float = 1.0):
    """Static partition-level reallocation switching upper bound."""
    return cap * tile_buffer_size / BW_DRAM / time_norm_factor


class StaticReallocationBound:
    """Partition-level static conservative switching upper bound."""

    def __init__(
        self,
        dram_bw: float = BW_DRAM,
        tile_buffer_size: float = GLB_BUFFER_SIZE_PER_CORE,
        time_norm_factor: float = 1.0,
    ) -> None:
        if dram_bw <= 0 or time_norm_factor <= 0 or tile_buffer_size < 0:
            raise ValueError("Invalid hardware parameters for StaticReallocationBound")
        self.dram_bw = float(dram_bw)
        self.tile_buffer_size = float(tile_buffer_size)
        self.time_norm_factor = float(time_norm_factor)

    def upper_bound(self, partition_cores: int) -> float:
        return float(
            trasfer_realloc_as_task(
                self.dram_bw,
                partition_cores,
                self.tile_buffer_size,
                self.time_norm_factor,
            )
        )
