"""Hot-region weighting and asymmetric under-prediction penalty (V2).

Error convention: ``e = yhat - y`` (``e < 0`` = under-prediction, yhat below the measurement).

Hot-region weights (``hot_region_weights``), per profile p and output, on valid steps::

    w_t = 1 + A * sigmoid((y_t - T_hot,p) / width),   T_hot,p = frac_hot * max_{t valid} y_t   (or t_hot)

with A = 2, width = 2 K, frac_hot = 0.85 (plan). **y must be in deg C** (not standardised, not kelvin):
0.85 * max y only means "the top 15 % of the profile's range above 0 deg C" on the Celsius scale
(pm max 105.9 deg C -> T_hot = 90 deg C); on a zero-mean standardised scale it can even be negative.
The composite loss therefore rebuilds y_degC = y_std * target_scale + target_offset. T_hot and the
weights are detached (no gradient into the targets' statistics); weights are 0 on padded steps and
1 + A * sigmoid(...) in [1, 1 + A] elsewhere. Profiles with a low maximum get T_hot from their own
maximum, so every profile has its own "hot region" (a cool profile is weighted by its own peaks).
``hot_threshold`` computes this T_hot; ``hot_region_mask`` is its hard counterpart (valid steps with
y_t >= T_hot), the sample set of the step-15 under-prediction hinge (``composite``).

Asymmetric penalty (``asymmetric_under_penalty`` / ``asymmetric_loss``)::

    c_t = rho  if e_t < 0 (under-prediction)  else 1,      loss_t = c_t * e_t^2   (or c_t * |e_t|)

**Use it on the upper head only** (y+ = stopgrad(yhat_mean) + margin): there it pushes the bound up,
which is its purpose. On a mean head it biases the estimate upward: for Gaussian errors of standard
deviation sigma, the constant offset d minimising E[c (d - Y)^2] solves d = (rho - 1) psi(d),
psi(d) = E[(Y - d)_+] (``asymmetric_bias``); linearised at d = 0 this is d ~ (rho - 1)/(rho + 1) *
sqrt(2/pi) * sigma, which the plan rounds to (rho - 1)/(rho + 1) * sigma. For rho = 4: exact 0.549 sigma
(squared), plan approximation 0.6 sigma; with the absolute loss the offset is the rho/(1 + rho) = 0.8
quantile, 0.842 sigma.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from thermal.losses.common import bool_mask, expand_mask, per_output


def hot_region_weights(
    y: Tensor,
    mask: Tensor,
    t_hot: float | Tensor | None = None,
    frac_hot: float = 0.85,
    width: float = 2.0,
    amplitude: float = 2.0,
) -> Tensor:
    """w_t = 1 + amplitude * sigmoid((y_t - T_hot) / width) per profile (module docstring); detached.

    Parameters
    ----------
    y : [B, T] or [B, T, O] targets in deg C.
    mask : [B, T] validity mask.
    t_hot : fixed T_hot in deg C (scalar or per-output [O]); None -> frac_hot * max over valid steps of
        each profile (and output).
    width : sigmoid width in K (> 0).
    Returns weights shaped like ``y``; 0 on padded steps.
    """
    if width <= 0:
        raise ValueError("width must be > 0")
    with torch.no_grad():
        m = expand_mask(bool_mask(mask), y)
        th = hot_threshold(y, mask, t_hot, frac_hot)
        w = 1.0 + amplitude * torch.sigmoid((y - th) / width)
        return torch.where(m, w, torch.zeros((), dtype=y.dtype, device=y.device))


def hot_threshold(
    y: Tensor,
    mask: Tensor,
    t_hot: float | Tensor | None = None,
    frac_hot: float = 0.85,
) -> Tensor:
    """T_hot of the hot region (detached), shared by ``hot_region_weights`` (V2) and ``hot_region_mask``.

    y : [B, T] or [B, T, O] targets in deg C; mask : [B, T] validity mask.
    t_hot None -> frac_hot * max over the valid steps of each profile (and output), shape [B, 1(, O)]
    (an empty profile gets T_hot = 0); else the fixed T_hot in deg C (scalar or per-output [O]) as a
    tensor broadcastable to ``y``.
    """
    with torch.no_grad():
        if t_hot is None:
            m = expand_mask(bool_mask(mask), y)
            neg_inf = torch.full((), float("-inf"), dtype=y.dtype, device=y.device)
            ymax = torch.where(m, y, neg_inf).amax(dim=1, keepdim=True)          # [B, 1(, O)]
            ymax = torch.where(torch.isfinite(ymax), ymax, torch.zeros_like(ymax))  # empty profile
            return frac_hot * ymax
        return per_output(t_hot, y)


def hot_region_mask(
    y: Tensor,
    mask: Tensor,
    t_hot: float | Tensor | None = None,
    frac_hot: float = 0.85,
) -> Tensor:
    """Bool hot-region samples (detached): valid steps with y_t >= T_hot (``hot_threshold``; y in deg C).

    The hard counterpart of ``hot_region_weights`` (same T_hot), used by the step-15 under-prediction hinge
    of the composite loss. False on padded steps (also where y is NaN there).
    """
    with torch.no_grad():
        m = expand_mask(bool_mask(mask), y)
        return m & (y >= hot_threshold(y, mask, t_hot, frac_hot))


def asymmetric_under_penalty(e: Tensor, rho: float = 4.0) -> Tensor:
    """Per-element multiplier c_t = rho where e_t < 0 (yhat < y, under-prediction), else 1 (no gradient).

    Multiply an element-wise loss by it: loss_t <- c_t * loss_t. Apply to the upper head only.
    """
    if rho <= 0:
        raise ValueError("rho must be > 0")
    with torch.no_grad():
        return torch.where(e < 0, torch.full((), float(rho), dtype=e.dtype, device=e.device),
                           torch.ones((), dtype=e.dtype, device=e.device))


def asymmetric_loss(e: Tensor, rho: float = 4.0, kind: str = "sq") -> Tensor:
    """Element-wise c_t * e_t^2 (``kind='sq'``) or c_t * |e_t| (``kind='abs'``), c from
    ``asymmetric_under_penalty``."""
    c = asymmetric_under_penalty(e, rho)
    if kind == "sq":
        return c * e * e
    if kind == "abs":
        return c * e.abs()
    raise ValueError(f"unknown asymmetric loss kind {kind!r} (use 'sq' or 'abs')")


def _phi(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _Phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def asymmetric_bias(rho: float, sigma: float = 1.0, kind: str = "sq") -> float:
    """Exact upward offset of a constant estimate under the asymmetric loss for Y ~ N(0, sigma^2).

    'sq': solves d = (rho - 1) psi(d), psi(d) = phi(d) - d (1 - Phi(d)) (bisection, sigma = 1, scaled).
    'abs': the rho / (1 + rho) quantile, sigma * Phi^-1(rho / (1 + rho)) (bisection).
    """
    if rho <= 0:
        raise ValueError("rho must be > 0")
    if kind == "sq":
        f = lambda d: d - (rho - 1.0) * (_phi(d) - d * (1.0 - _Phi(d)))  # noqa: E731
    elif kind == "abs":
        q = rho / (1.0 + rho)
        f = lambda d: _Phi(d) - q  # noqa: E731
    else:
        raise ValueError(f"unknown kind {kind!r}")
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return sigma * 0.5 * (lo + hi)


def asymmetric_bias_approx(rho: float, sigma: float = 1.0) -> float:
    """The plan's rule of thumb (rho - 1) / (rho + 1) * sigma for the mean-head bias."""
    return (rho - 1.0) / (rho + 1.0) * sigma
