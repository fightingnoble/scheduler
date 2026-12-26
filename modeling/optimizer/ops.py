from __future__ import annotations

import math

import torch
from torch import Tensor


def predict_completion_duration(w_rem: Tensor, q: Tensor, rate: float = 1.0) -> Tensor:
    """Remaining core-time divided by service rate, never an absolute timestamp."""
    service = q * rate
    running = (w_rem > 0) & (service > 0)
    duration = w_rem / torch.where(running, service, 1.)
    return duration.masked_fill(~running, torch.inf)


def _requests(w_rem: Tensor, demand: Tensor, active_mask: Tensor | None,
              is_source: Tensor | None) -> Tensor:
    active = w_rem > 0
    if active_mask is not None:
        active = active & active_mask
    if is_source is not None:
        demand = torch.where(is_source, 1., demand)
    return torch.where(active, demand, 0.)


def allocate_hard(w_rem: Tensor, t_curr: Tensor, e_i: Tensor, cap: int,
                  active_mask: Tensor | None = None, is_source: Tensor | None = None) -> Tensor:
    """Reserve integer cores in the given order on the last axis."""
    slack = (e_i - t_curr).clamp_min(1e-12)
    demand = (w_rem / slack).ceil().clamp(min=1, max=max(1, cap))
    requests = _requests(w_rem, demand, active_mask, is_source)
    used = requests.cumsum(-1).clamp_max(cap)
    return torch.diff(used, prepend=torch.zeros_like(used[..., :1]))


def allocate_relaxed(w_rem: Tensor, t_curr: Tensor, e_i: Tensor, cap: int | Tensor,
                     tau: float = 0.15, active_mask: Tensor | None = None,
                     is_source: Tensor | None = None, slack_eps: float = 1e-4,
                     max_cap: int | None = None, weights: Tensor | None = None) -> Tensor:
    """Apply optional assignment weights to staircase demand before EDF allocation."""
    if tau <= 0 or slack_eps <= 0:
        raise ValueError("tau and slack_eps must be positive")
    continuous = isinstance(cap, Tensor)
    if not continuous and cap <= 0 and weights is None:
        return torch.zeros_like(w_rem)
    if max_cap is None:
        max_cap = math.ceil(cap.detach().max().item()) if continuous else cap
    x = w_rem / (e_i - t_curr).clamp_min(slack_eps)
    steps = torch.arange(1, max(1, int(max_cap)), device=x.device, dtype=x.dtype)
    demand = 1 + torch.sigmoid((x.unsqueeze(-1) - steps) / tau).sum(-1)
    # Keep active jobs differentiable even in bins with zero assignment weight.
    base_requests = _requests(w_rem, demand, active_mask, is_source)
    requests = base_requests if weights is None else base_requests * weights
    # A learned capacity also needs a smooth tie for the first request.
    width = min(tau, 0.5)
    if continuous:
        remaining = cap.to(device=x.device, dtype=x.dtype).clamp_min(0).expand_as(requests[..., 0])
        if is_source is None and weights is None:
            # Positive requests are >= 1 and width <= 1/2. Only one prefix can
            # be in the blend, and the next positive request takes its residue.
            # Differencing smoothed prefixes avoids a Python loop over jobs.
            req = requests.cumsum(-1)
            remaining = remaining.unsqueeze(-1)
            gap = (remaining - req).abs()
            correction = (width - gap).clamp_min(0).square() / (4 * width)
            used = torch.minimum(remaining, req) - torch.where(req > 0, correction, 0.)
            return torch.diff(used, prepend=torch.zeros_like(used[..., :1]))
    else:
        remaining = torch.full_like(requests[..., 0], float(cap))
    allocated = []
    for i, req in enumerate(requests.unbind(-1)):
        gap = (remaining - req).abs()
        correction = (width - gap).clamp_min(0).square() / (4 * width)
        blend = req > 0 if continuous else (req > 0) & (remaining < cap)
        if is_source is not None:
            blend = blend & ~is_source[..., i]
        q_cap = torch.minimum(remaining, req)
        if weights is None:
            q = q_cap - torch.where(blend, correction, 0.)
        else:
            # At req == 0 only a free bin should pass the request derivative.
            free = remaining > 1e-9
            q_raw = torch.where(free, q_cap, torch.zeros_like(req))
            # Fractional requests can be smaller than the blend correction.
            q = torch.where(free & blend, (q_raw - correction).clamp_min(0), q_raw)
        allocated.append(q)
        remaining = remaining - q
    return torch.stack(allocated, -1)


def update_remaining(w_prev: Tensor, q: Tensor, delta_t: Tensor, rate: float = 1.0,
                     relaxed: bool = False, eps: float = 1e-6) -> Tensor:
    """Keep linear progress exact even when q is fractional."""
    processed = torch.where(q > 0, q * rate * delta_t, 0.)
    return (w_prev - processed).clamp_min(0)


def update_finish_time(finish_time: Tensor, newly_finished: Tensor, t_curr: Tensor) -> Tensor:
    """The caller supplies the rising edge of the completion mask."""
    return torch.where(newly_finished, t_curr, finish_time)
