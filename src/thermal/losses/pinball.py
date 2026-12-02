"""Pinball (quantile) loss for the upper-bound head, tau = 0.95 (the specification V3, §4.1.7, §14).

Upper head with stop-gradient (``thermal.models.sfan.SFANOutput.upper``)::

    y+_t = stopgrad(yhat_mean,t) + margin_t        (+ c_conf, the conformal offset, added after training)

so the pinball term trains only the margin and never moves the mean head. ``upper_from_margin``
builds y+ with that convention; a model that already returns y+ (SFAN) passes it directly.

Pinball loss with u_t = y_t - y+_t (u > 0: the bound is violated)::

    rho_tau(u) = max(tau u, (tau - 1) u) = tau u if u >= 0 else (tau - 1) u

Its minimiser over a constant is the tau-quantile of y, so at tau = 0.95 about 95 % of the valid steps
of the training data lie below y+. Per profile: (weighted) mean over valid steps; then mean over
profiles (``thermal.losses.common``).

Coverage (``coverage``, a metric, no gradient): per profile, the fraction of valid steps with
y_t <= y+_t; NaN for an empty profile (an empty profile has no coverage, it is not 0 % or 100 %).
"""

from __future__ import annotations

import torch
from torch import Tensor

from thermal.losses.common import bool_mask, expand_mask, masked_mean, reduce_profiles


def upper_from_margin(yhat_mean: Tensor, margin: Tensor) -> Tensor:
    """y+ = yhat_mean.detach() + margin: only ``margin`` receives gradient."""
    return yhat_mean.detach() + margin


def pinball_elementwise(y: Tensor, yhat_upper: Tensor, tau: float = 0.95) -> Tensor:
    """rho_tau(y - y+) element-wise (>= 0)."""
    if not 0.0 < tau < 1.0:
        raise ValueError(f"tau must be in (0, 1), got {tau}")
    u = y - yhat_upper
    return torch.maximum(tau * u, (tau - 1.0) * u)


def pinball_loss(
    y: Tensor,
    yhat_upper: Tensor,
    mask: Tensor,
    tau: float = 0.95,
    weights: Tensor | None = None,
    reduction: str = "mean",
) -> Tensor:
    """Per-profile (weighted) mean pinball loss over valid steps; ``reduction`` 'none' | 'mean'.

    ``y`` and ``yhat_upper`` are [B, T] or [B, T, O] in the same units.
    """
    per = masked_mean(pinball_elementwise(y, yhat_upper, tau), mask, weights)
    return reduce_profiles(per, mask, reduction)


def coverage(y: Tensor, yhat_upper: Tensor, mask: Tensor) -> Tensor:
    """Per-profile fraction of valid steps with y <= y+ ([B] or [B, O]); NaN for empty profiles."""
    with torch.no_grad():
        m = expand_mask(bool_mask(mask), y)
        ok = (y <= yhat_upper) & m
        n = m.sum(dim=1).to(y.dtype)
        cov = ok.sum(dim=1).to(y.dtype) / n.clamp_min(1)
        return torch.where(n > 0, cov, torch.full((), float("nan"), dtype=y.dtype, device=y.device))
