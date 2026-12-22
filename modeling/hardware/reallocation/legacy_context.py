"""Isolated legacy stochastic context-switch model for offline/legacy paths."""

from __future__ import annotations

from cfgs.hardware import AVG_HOP_NUM, BW_DRAM, GLB_BUFFER_SIZE_PER_CORE, LAT_PER_HOP
from modeling.event_gen.e2e_latency import jitter_gen_biside
from modeling.hardware.interfaces import ContextSample


class LegacyStochasticContextModel:
    """Single-sample legacy stochastic context-switch model for offline/legacy paths."""

    def __init__(
        self,
        seed: int = 0,
        scale: float = 0.2,
        dram_bw: float = BW_DRAM,
        tile_buffer_size: float = GLB_BUFFER_SIZE_PER_CORE,
        head_latency: float = AVG_HOP_NUM * LAT_PER_HOP,
    ) -> None:
        self.dram_bw = float(dram_bw)
        self.tile_buffer_size = float(tile_buffer_size)
        self.head_latency = float(head_latency)
        self._ctx_size_gen = jitter_gen_biside(1, {"scale": scale}, size=1, seed=seed)

    def roll_payload_bytes(self) -> float:
        return float((self._ctx_size_gen() + 0.8) * self.tile_buffer_size)

    def sample(self, core_equivalents: float = 1.0) -> ContextSample:
        payload = self.roll_payload_bytes() * float(core_equivalents)
        latency = payload / self.dram_bw + self.head_latency
        return ContextSample(payload_bytes=payload, latency_s=latency)
