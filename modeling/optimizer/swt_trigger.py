from __future__ import annotations

__doc__ = """Switching triggers for approach_sim with policy="reserv".

Paper tex/3_model.tex Eq. (6) triggers only when a higher-priority new task
preempts a running task. To align surrogate metrics with approach_sim, we
also model quiet admission from task_filter(..., reserv_en=True). Only
pred_t >= release (within the scaled tolerance) counts as a new arrival.
The hard trigger includes the idle and starving cases of trigger_cond_dyn.
"""

import torch
from torch import Tensor


def detect_late_arrivals(active_flat, prev_active, frozen, src_abs, finish, adj_op,
                         in_deg_op, hp_start, release, time_scale) -> Tensor:
    """Exclude frozen rows and tasks whose predecessors finished before ERT."""
    newly_active = active_flat & ~prev_active & ~frozen.squeeze(-1)
    if not newly_active.any():
        return newly_active
    times_all = torch.cat((src_abs, finish), -1)
    pred_t = times_all[:, :, None, :].masked_fill(
        adj_op[None, None, :, :] == 0, -torch.inf).amax(-1)
    pred_t = torch.where(in_deg_op[None, None, :] == 0,
                         hp_start[None, :, None].expand_as(pred_t), pred_t)
    return newly_active & (pred_t.flatten(1) >= release.flatten()[None, :] - 1e-12 * time_scale)


def joint_switch_trigger(weights, arrivals_ids) -> Tensor:
    """Exact union over jobs for each batch row and bin."""
    return 1 - (1 - weights * arrivals_ids[:, None, :]).prod(-1)


def partition_switch_trigger(new, mask, prev_q, ids, order, active_flat,
                             deadlines_flat, cap, delay, relaxed) -> Tensor:
    """Relaxed partitions switch on any arrival. Hard ones also check reservations."""
    trigger = new.any(-1)
    if relaxed:
        return trigger
    # Completed jobs release their cores before the EDF preemption test.
    running = prev_q[:, ids] * mask
    idle = running.sum(-1) < cap
    ddl = deadlines_flat[ids].expand_as(running)
    preempt = (ddl.masked_fill(~new, torch.inf).amin(-1) <
               ddl.masked_fill(running == 0, -torch.inf).amax(-1))
    freed = ((prev_q[:, order] > 0) & ~active_flat[:, order]).any(-1)
    waiting = (mask & ~new & (running == 0)).any(-1)
    trigger = (trigger & (idle | preempt)) | (idle & freed & waiting)
    return trigger & (delay <= 0)


class SwitchState:
    """Track outstanding delays and hard EDF reservations across events."""

    def __init__(self, work, count, per_core, job_bins):
        self.per_core, self.job_bins, self.dtype = per_core, job_bins, work.dtype
        self.remaining = work.new_zeros(work.size(0), count)
        self.prev_active = torch.zeros_like(work.flatten(1), dtype=torch.bool)
        self.prev_q = torch.zeros_like(work.flatten(1)) if job_bins is not None else None

    def begin(self, active, frozen, src, finish, adj, degree, hp_start, release, time_scale):
        self.arrivals = detect_late_arrivals(active, self.prev_active, frozen, src, finish, adj,
                                             degree, hp_start, release, time_scale)
        self.prev_active = active
        self.delays = None

    def joint_time(self, t, ids, weights, caps):
        trigger = joint_switch_trigger(weights, self.arrivals[:, ids])
        self.remaining = self.remaining + trigger * (self.per_core * caps)
        return t + self.remaining

    def partition_time(self, t, p, mask, ids, order, deadlines, cap, relaxed):
        if self.delays is None:
            self.delays = list(self.remaining.unbind(1))
        trigger = partition_switch_trigger(self.arrivals[:, ids], mask, self.prev_q, ids, order,
                                           self.prev_active, deadlines, cap, self.delays[p], relaxed)
        self.delays[p] = self.delays[p] + trigger.to(self.dtype) * (self.per_core * cap)
        return t + self.delays[p][:, None]

    def service(self, q, t):
        if self.delays is not None:
            self.remaining = torch.stack(self.delays, 1)
        self.end = t + self.remaining
        if self.job_bins is not None:
            # Reserve cores for EDF but block service until the switch ends.
            self.prev_q = q
            q = q.masked_fill(self.end[:, self.job_bins] > t, 0.)
        return q, self.end.masked_fill(self.end <= t, torch.inf).amin(1)

    def advance(self, next_t):
        self.remaining = (self.end - next_t.squeeze(-1)).clamp_min(0)
