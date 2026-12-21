"""NoC bandwidth in bytes per simulation time unit."""

from math import isfinite
from typing import List, Sequence, Union

import numpy as np
from scipy import interpolate


class NoC_model:
    def __init__(self) -> None:
        self.state = None
        self.curr_time = None

    def update_overtime(self, time_stamp):
        if not isfinite(time_stamp) or (self.curr_time is not None and time_stamp < self.curr_time):
            raise ValueError("NoC time must be finite and nondecreasing")
        self.curr_time = time_stamp

    def update_inject(self, packet_size, src, dest, current_time):
        self.update_overtime(current_time)

    def query_bw(self, packet_size, src, dest, current_time):
        self.update_overtime(current_time)
        return self.get_equiv_bw(packet_size, src, dest)

    def get_equiv_bw(self, packet_size=None, src=None, dest=None):
        raise NotImplementedError

    def get_comm_latency(self, s_id, d_id, packet_size):
        if not isfinite(packet_size) or packet_size < 0:
            raise ValueError("Packet size must be finite and nonnegative")
        if not packet_size:
            return 0.0
        bw = self.get_equiv_bw(packet_size, s_id, d_id)
        if not isfinite(bw) or bw <= 0:
            raise ValueError("Effective bandwidth must be finite and positive")
        return packet_size / bw


class ideal_model(NoC_model):
    def __init__(self, ideal_bw) -> None:
        super().__init__()
        self.ideal_bw = ideal_bw

    def get_equiv_bw(self, packet_size=None, src=None, dest=None):
        return self.ideal_bw


class aggregate_model(NoC_model):
    def __init__(self, transfer_curve: Sequence[Union[np.ndarray, List[float]]]) -> None:
        super().__init__()
        x, y = transfer_curve
        self.state = {
            "remained_packets_size": 0.0,
            "transfer_curve": interpolate.splrep(x, y, k=min(3, len(x) - 1), s=0),
        }

    def update_overtime(self, time_stamp):
        previous = self.curr_time
        super().update_overtime(time_stamp)
        if previous is None or previous == time_stamp:
            return
        remaining = self.state["remained_packets_size"]
        if remaining:
            dt = time_stamp - previous
            self.state["remained_packets_size"] = max(0.0, remaining - self.get_equiv_bw() * dt)

    def update_inject(self, packet_size, src, dest, current_time):
        self.update_overtime(current_time)
        self.state["remained_packets_size"] += packet_size

    def get_equiv_bw(self, packet_size=None, src=None, dest=None):
        # Saturate at the measured endpoints outside the sampled backlog range.
        bw = float(interpolate.splev(
            self.state["remained_packets_size"], self.state["transfer_curve"], ext=3
        ))
        if not isfinite(bw) or bw < 0:
            raise ValueError("Invalid bandwidth on the transfer curve")
        return bw
