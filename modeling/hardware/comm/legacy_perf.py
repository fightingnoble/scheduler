"""Legacy avg_trasfer_time communication backend with optional exponential jitter."""

from __future__ import annotations

import math
from typing import Any

from cfgs.hardware import AVG_HEAD_LAT, BROADCAST_SCALER, BW_DRAM
from modeling.event_gen.e2e_latency import exp_jitter
from modeling.hardware.compute.performance import cal_lat


def avg_trasfer_time(size, slow_down=0):
    return cal_lat(AVG_HEAD_LAT + size / BW_DRAM, 0, slow_down, 1)


def multicast_lat_scaler(data):
    data.io_time *= BROADCAST_SCALER


class LegacyPerfCommAdapter:
    """CommModel encapsulating legacy avg_trasfer_time, exp_jitter, and multicast scaler."""

    def __init__(
        self,
        ideal: bool = True,
        jitter_sim_para: Any = None,
        seed: int = 0,
        broadcast_scaler: float = BROADCAST_SCALER,
    ) -> None:
        self.ideal = bool(ideal)
        self.broadcast_scaler = float(broadcast_scaler)
        self._curr_t: float = 0.0
        self._comm_lat_gen = (
            exp_jitter(1, jitter_sim_para, size=1, seed=seed) if not self.ideal else None
        )

    def estimate_latency(
        self, src: str, dst: str, payload_bytes: float, curr_t: float = 0.0
    ) -> float:
        slow_down = 0 if self.ideal else self._comm_lat_gen()
        lat = float(avg_trasfer_time(payload_bytes, slow_down))
        if dst == "broadcast":
            lat *= self.broadcast_scaler
        return lat

    def on_inject(
        self, src: str, dst: str, payload_bytes: float, curr_t: float
    ) -> None:
        self.sync_clock(curr_t)

    def sync_clock(self, curr_t: float) -> None:
        t = float(curr_t)
        if not math.isfinite(t) or t < self._curr_t:
            raise ValueError("LegacyPerfCommAdapter time must be finite and nondecreasing")
        self._curr_t = t
