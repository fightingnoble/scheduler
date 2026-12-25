from __future__ import annotations

from typing import Sequence

import pyro.distributions as dist
import torch
from torch import Tensor
from torch.distributions import Distribution, constraints
from torch.distributions.transforms import Transform


class DAGCompletionTransform(Transform):
    """Map positive workloads to completion times at fixed rates.

    Each start can be recovered from earlier completions and the release time.
    Away from max ties the Jacobian is lower triangular with diagonal 1/rate,
    hence unit determinant at unit rates. This macroscopic map is bijective
    even though microscopic activation w += N_t * load loses the load when
    N_t = 0 (zero determinant with respect to the injected load).
    """

    domain = codomain = constraints.real_vector
    bijective = True
    event_dim = 1
    sign = 1

    def __init__(self, topo_preds: Sequence[Sequence[int]], release_times: Tensor,
                 rates: Tensor | None = None):
        super().__init__()
        self.preds = tuple(tuple(row) for row in topo_preds)
        if any(not 0 <= j < i for i, row in enumerate(self.preds) for j in row):
            raise ValueError("Predecessors must be strictly lower triangular")
        self.release_times = release_times
        self.rates = torch.ones_like(release_times) if rates is None else rates
        if release_times.shape != (len(self.preds),) or self.rates.shape != release_times.shape:
            raise ValueError("Expected one release time and rate per node")
        if not (torch.isfinite(self.rates) & (self.rates > 0)).all():
            raise ValueError("Rates must be finite and positive")

    def _start(self, i: int, finishes: Sequence[Tensor]) -> Tensor:
        start = self.release_times[i]
        for j in self.preds[i]:
            start = torch.maximum(start, finishes[j])
        return start

    def _call(self, x: Tensor) -> Tensor:
        finishes = []
        for i, duration in enumerate((x / self.rates).unbind(-1)):
            finishes.append(self._start(i, finishes) + duration)
        return torch.stack(finishes, -1)

    def _inverse(self, y: Tensor) -> Tensor:
        finishes = y.unbind(-1)
        work = [f - self._start(i, finishes) for i, f in enumerate(finishes)]
        return torch.stack(work, -1) * self.rates

    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        return -self.rates.log().sum().expand(x.shape[:-1])


def build_dag_completion_flow(base_dist: Distribution, topo_preds: Sequence[Sequence[int]],
                              release_times: Tensor, rates: Tensor | None = None):
    transform = DAGCompletionTransform(topo_preds, release_times, rates)
    return dist.TransformedDistribution(base_dist, [transform])
