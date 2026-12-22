"""Zero-delay, zero-contention communication backend."""

from __future__ import annotations

from typing import Dict, List, Sequence

from modeling.hardware.interfaces import CommTransfer


class IdealCommModel:
    """Zero-delay, zero-contention CommModel."""

    def estimate_latency(
        self,
        src: str,
        dst: str,
        payload_bytes: float,
        curr_t: float = 0.0,
    ) -> float:
        return 0.0

    def on_inject(
        self,
        src: str,
        dst: str,
        payload_bytes: float,
        curr_t: float,
    ) -> None:
        return None

    def sync_clock(self, curr_t: float) -> None:
        return None

    def schedule_transfers(
        self,
        src_task: str,
        dst_tasks: Sequence[str],
        curr_t: float,
        payload_bytes: Dict[str, float] | None = None,
    ) -> List[CommTransfer]:
        sizes = payload_bytes or {}
        return [
            CommTransfer(
                src_task=src_task,
                dst_task=dst,
                arrival_time=curr_t,
                payload_bytes=float(sizes.get(dst, 0.0)),
            )
            for dst in dst_tasks
        ]
