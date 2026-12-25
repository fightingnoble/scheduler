from __future__ import annotations

import math

import torch
from pyro.distributions.torch_distribution import TorchDistributionMixin
from torch import Tensor
from torch.distributions import Distribution, Normal, constraints
from torch.distributions.utils import broadcast_all


def _Phi(x: Tensor) -> Tensor:
    return 0.5 * (1 + torch.erf(x / math.sqrt(2)))


def _phi(x: Tensor) -> Tensor:
    return torch.exp(-0.5 * x.square()) / math.sqrt(2 * math.pi)


class TruncatedNormal(Distribution, TorchDistributionMixin):
    """Normal conditioned on physical bounds lower <= X <= upper."""

    has_rsample = True
    support = constraints.real
    arg_constraints = {"loc": constraints.real, "scale": constraints.positive,
                       "lower": constraints.real, "upper": constraints.real}

    def __init__(self, loc, scale, lower, upper, validate_args=None):
        self.loc, self.scale, self.lower, self.upper = broadcast_all(loc, scale, lower, upper)
        if (self.lower >= self.upper).any() or (self.scale <= 0).any():
            raise ValueError("Expected lower < upper and scale > 0")
        super().__init__(self.loc.shape, validate_args=validate_args)
        self.base_dist = Normal(self.loc, self.scale, validate_args=validate_args)
        self.alpha = (self.lower - self.loc) / self.scale
        self.beta = (self.upper - self.loc) / self.scale
        self._left = _Phi(self.alpha)
        self.z = _Phi(self.beta) - self._left
        if (self.z <= 0).any():
            raise ValueError("Truncation interval has zero mass at this precision")

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(TruncatedNormal, _instance)
        args = (v.expand(batch_shape) for v in (self.loc, self.scale, self.lower, self.upper))
        TruncatedNormal.__init__(new, *args, validate_args=self._validate_args)
        return new

    def rsample(self, sample_shape=torch.Size()) -> Tensor:
        u = torch.rand(self._extended_shape(sample_shape), dtype=self.z.dtype, device=self.z.device)
        eps = torch.finfo(u.dtype).eps
        p = (self._left + u * self.z).clamp(eps, 1 - eps)
        x = self.loc + self.scale * math.sqrt(2) * torch.erfinv(2 * p - 1)
        return x.clamp(self.lower, self.upper)

    def log_prob(self, value: Tensor) -> Tensor:
        value = torch.as_tensor(value, dtype=self.z.dtype, device=self.z.device)
        lp = self.base_dist.log_prob(value) - self.z.log()
        return lp.masked_fill((value < self.lower) | (value > self.upper), -torch.inf)

    def cdf(self, value: Tensor) -> Tensor:
        value = torch.as_tensor(value, dtype=self.z.dtype, device=self.z.device)
        return ((_Phi((value - self.loc) / self.scale) - self._left) / self.z).clamp(0, 1)

    @property
    def mean(self) -> Tensor:
        return self.loc + self.scale * (_phi(self.alpha) - _phi(self.beta)) / self.z

    @property
    def variance(self) -> Tensor:
        a, b = self.alpha, self.beta
        pa, pb = _phi(a), _phi(b)
        correction = (a.nan_to_num() * pa - b.nan_to_num() * pb) / self.z
        return self.scale.square() * (1 + correction - ((pa - pb) / self.z).square()).clamp_min(0)


if __name__ == "__main__":
    d = TruncatedNormal(0., 1., -1., 1.)
    expected = -0.5 * math.log(2 * math.pi) - math.log(math.erf(1 / math.sqrt(2)))
    assert d.mean.item() == 0 and math.isclose(d.log_prob(0.).item(), expected, abs_tol=1e-6)
    print(f"mean={d.mean.item():.4f}, log_prob(0)={d.log_prob(0.).item():.4f}")
