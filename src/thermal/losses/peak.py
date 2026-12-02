"""Peak-error terms: soft maxima SM(|e|) per profile (V1 and V4).

Error convention: ``e = yhat - y`` [B, T] or [B, T, O], ``mask`` [B, T] (``thermal.losses.common``).
For every profile p (and output o) with valid steps V_p, n_p = |V_p|:

* **Top-k mean** (``topk_mean_abs``)::

      k_p = max(1, ceil(frac * n_p)),      TopK_p = (1 / k_p) * sum of the k_p largest |e_t|, t in V_p

  frac = 0.02 ... 0.05 (plan). TopK_p <= max_t |e_t| and -> the exact max when frac -> 0 (k_p = 1).
  The gradient reaches only the k_p selected steps (weight 1 / k_p each), so a single label glitch
  holds at most 1 / k_p of the term (k_p = 864 on a 6-h profile at frac = 0.02).

* **Log-mean-exp** (``lse_max``), temperature beta (in 1 / units of e; plan: 0.5 -> 4 K^-1)::

      LME_p = (1 / beta) * log( (1 / n_p) * sum_{t in V_p} exp(beta |e_t|) )

  Bias bound: max_t |e_t| - log(n_p) / beta  <=  LME_p  <=  max_t |e_t|   (mean of exp >= max / n_p),
  i.e. LME lies *below* the max by at most log(n_p) / beta (= 2.6 K for n = 43,200 at beta = 4 K^-1,
  21 K at beta = 0.5 K^-1 -- the early, small beta is a smooth, mean-like surrogate; ``BetaSchedule``
  anneals it). Computed with ``torch.logsumexp`` (max-shifted, no overflow); masked steps enter as
  -inf (exp = 0, zero gradient), empty profiles return 0.

* ``smooth_max(e, mask, mode='topk' | 'lse', ...)`` dispatches; ``max_abs`` is the exact per-profile
  L-inf (for logs and the DRO statistic, not a training term).

Why never a max over a mini-batch of chunks: the peak terms are computed over the *whole
profile* of every lane. A max over short chunks (e.g. 4-min windows sampled into a mini-batch) is a
high-variance extreme-value estimate -- which chunk happens to contain the worst step changes from
batch to batch -- and, because the rotor error drifts slowly (time constants of 7-37 min), the max of a
4-min chunk is close to the chunk mean, so the term degenerates into a noisy MAE instead of targeting
the profile's L-inf. Full-profile lanes (``thermal.data.packing``) make the per-profile top-k / LSE
exact; under TBPTT chunking it would silently become a per-chunk statistic, so call it on full lanes.

Label spikes (2-8 K telemetry glitches, 34 spike steps on profile 58): an exact max
or a high-beta LSE chases them. ``label_spike_mask`` is the torch twin of
``thermal.eval.metrics.compute_spike_mask`` (|y_t - y_{t-1}| > 2 K, widened by +-10 samples); the
composite loss removes those steps from the peak terms only (the selection metric is spike-robust too).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from thermal.losses.common import bool_mask, expand_mask, mask_time_last, reduce_profiles, time_last

SM_MODES: tuple[str, ...] = ("topk", "lse")


def _check_frac(frac: float) -> None:
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"top-k fraction must be in (0, 1], got {frac}")


def topk_counts(n: Tensor, frac: float) -> Tensor:
    """k_p = max(1, ceil(frac * n_p)) for n_p > 0, 0 for empty profiles (long tensor, n's shape).

    Computed in float64 with a 1e-9 guard so exact multiples (frac * n integer) are not rounded up.
    """
    _check_frac(frac)
    k = torch.ceil(n.to(torch.float64) * frac - 1e-9).clamp_min(1).to(torch.long)
    return torch.where(n > 0, torch.minimum(k, n.to(torch.long)), torch.zeros_like(k))


def topk_mean_abs(e: Tensor, mask: Tensor, frac: float = 0.02, reduction: str = "mean") -> Tensor:
    """Mean of the k_p = max(1, ceil(frac n_p)) largest |e| per profile (module docstring).

    Parameters
    ----------
    e : [B, T] or [B, T, O] error (any units; the result has the same units).
    mask : [B, T] validity mask.
    frac : top fraction in (0, 1].
    reduction : 'none' -> per profile [B] / [B, O]; 'mean' -> average over valid profiles.
    """
    a = time_last(e.abs())                                         # [B, *rest, T]
    m = mask_time_last(mask, e)
    n = m.sum(dim=-1)                                              # [B, *rest]
    k = topk_counts(n, frac)
    k_max = int(k.max()) if k.numel() else 0
    if k_max == 0:
        out = a.new_zeros(a.shape[:-1])
        return reduce_profiles(out, mask, reduction)
    neg_inf = torch.full((), float("-inf"), dtype=a.dtype, device=a.device)
    vals = torch.topk(torch.where(m, a, neg_inf), k_max, dim=-1, sorted=True).values
    sel = torch.arange(k_max, device=a.device) < k.unsqueeze(-1)   # first k_p of the sorted top-k_max
    total = torch.where(sel, vals, torch.zeros((), dtype=a.dtype, device=a.device)).sum(dim=-1)
    out = total / k.clamp_min(1).to(a.dtype)
    return reduce_profiles(out, mask, reduction)


def _beta_time_last(beta: float | Tensor, e: Tensor) -> tuple[Tensor, Tensor]:
    """beta as (per-profile shape [B?, *rest], time-last shape [..., 1]) tensors."""
    b = torch.as_tensor(beta, dtype=e.dtype, device=e.device)
    if b.ndim == 0:
        return b, b
    b = b.reshape(-1)
    if e.ndim != 3 or b.numel() not in (1, e.shape[2]):
        raise ValueError(f"beta of shape {tuple(b.shape)} does not match e {tuple(e.shape)}")
    return b, b.unsqueeze(-1)


def lse_max(e: Tensor, mask: Tensor, beta: float | Tensor = 1.0, reduction: str = "mean") -> Tensor:
    """Per-profile log-mean-exp of |e| with temperature ``beta`` (> 0; scalar or per-output [O]).

    max|e| - log(n_p)/beta <= result <= max|e| (``lse_bias_bound``). ``beta`` is in 1 / (units of e):
    for standardised errors pass beta_K * target_scale (K^-1 * K per unit).
    """
    b_prof, b_t = _beta_time_last(beta, e)
    if bool((b_prof <= 0).any()):
        raise ValueError("beta must be > 0")
    a = time_last(e.abs())
    m = mask_time_last(mask, e)
    n = m.sum(dim=-1)
    empty = (n == 0).unsqueeze(-1)
    x = torch.where(m, b_t * a, torch.full((), float("-inf"), dtype=a.dtype, device=a.device))
    x = torch.where(empty, torch.zeros((), dtype=a.dtype, device=a.device), x)   # no all--inf rows
    lme = (torch.logsumexp(x, dim=-1) - torch.log(n.clamp_min(1).to(a.dtype))) / b_prof
    out = torch.where(n > 0, lme, torch.zeros((), dtype=a.dtype, device=a.device))
    return reduce_profiles(out, mask, reduction)


def lse_bias_bound(n: int | float | Tensor, beta: float | Tensor) -> Tensor | float:
    """Largest gap between the max and the log-mean-exp of n values: log(n) / beta."""
    if isinstance(n, Tensor) or isinstance(beta, Tensor):
        return torch.log(torch.as_tensor(n, dtype=torch.float64)) / torch.as_tensor(beta, dtype=torch.float64)
    return math.log(n) / beta


def smooth_max(e: Tensor, mask: Tensor, mode: str = "topk", reduction: str = "mean", **kw: Any) -> Tensor:
    """SM(|e|) per profile: ``mode='topk'`` (kw ``frac``, default 0.02) or ``mode='lse'`` (kw ``beta``).

    Both keywords may be passed (e.g. straight from a config); the one the mode does not use is ignored.
    """
    unknown = set(kw) - {"frac", "beta"}
    if unknown:
        raise TypeError(f"smooth_max got unexpected keyword(s) {sorted(unknown)}")
    if mode == "topk":
        return topk_mean_abs(e, mask, frac=kw.get("frac", 0.02), reduction=reduction)
    if mode == "lse":
        return lse_max(e, mask, beta=kw.get("beta", 1.0), reduction=reduction)
    raise ValueError(f"unknown smooth-max mode {mode!r} (use one of {SM_MODES})")


def max_abs(e: Tensor, mask: Tensor, reduction: str = "none") -> Tensor:
    """Exact per-profile max_t |e_t| over valid steps (0 for empty profiles)."""
    a = time_last(e.abs())
    m = mask_time_last(mask, e)
    out = torch.where(m, a, torch.zeros((), dtype=a.dtype, device=a.device)).amax(dim=-1)
    return reduce_profiles(out, mask, reduction)


def label_spike_mask(
    y: Tensor,
    mask: Tensor,
    threshold: float = 2.0,
    half_width: int = 10,
    scale: float | Tensor = 1.0,
) -> Tensor:
    """Torch twin of ``thermal.eval.metrics.compute_spike_mask`` for padded batches.

    Marks every valid step within +-``half_width`` samples of a step t >= 1 with
    |y_t - y_{t-1}| * scale > ``threshold`` (both t and t-1 valid). ``y`` is [B, T] or [B, T, O] (per
    output); ``scale`` converts y's units to those of ``threshold`` (K per standardised unit; scalar or
    [O]). Returns a bool tensor shaped like ``y`` (False on padded steps). No gradient.
    """
    with torch.no_grad():
        mb = expand_mask(bool_mask(mask), y)
        s = torch.as_tensor(scale, dtype=y.dtype, device=y.device)
        if s.ndim > 0 and y.ndim == 3:
            s = s.reshape(-1)[: y.shape[2]]
        d = (y[:, 1:] - y[:, :-1]).abs() * s > threshold
        d = d & mb[:, 1:] & mb[:, :-1]
        flags = torch.cat([torch.zeros_like(d[:, :1]), d], dim=1)            # flag at t (t >= 1)
        f = time_last(flags).to(y.dtype)                                      # [B, *rest, T]
        shp = f.shape
        if half_width > 0:
            f = F.max_pool1d(f.reshape(-1, 1, shp[-1]), 2 * half_width + 1, stride=1, padding=half_width)
            f = f.reshape(shp)
        return f.movedim(-1, 1).bool() & mb


@dataclass
class BetaSchedule:
    """LSE temperature schedule beta(epoch), annealed from ``start`` to ``end`` (plan: 0.5 -> 4 K^-1).

    p = clip((epoch - start_epoch) / epochs, 0, 1);  linear: start + p (end - start);
    exp (geometric): start * (end / start)^p.  ``epoch=None`` returns ``end`` (fully annealed).
    """

    start: float = 0.5
    end: float = 4.0
    epochs: int = 50
    start_epoch: int = 0
    mode: str = "exp"

    def __post_init__(self) -> None:
        if self.start <= 0 or self.end <= 0:
            raise ValueError("beta must be > 0")
        if self.mode not in ("exp", "linear"):
            raise ValueError(f"unknown beta schedule mode {self.mode!r}")

    def progress(self, epoch: int | None) -> float:
        """Annealing progress p in [0, 1]."""
        if epoch is None:
            return 1.0
        if self.epochs <= 0:
            return 1.0 if epoch >= self.start_epoch else 0.0
        return min(max((epoch - self.start_epoch) / self.epochs, 0.0), 1.0)

    def __call__(self, epoch: int | None) -> float:
        p = self.progress(epoch)
        if self.mode == "linear":
            return self.start + p * (self.end - self.start)
        return self.start * (self.end / self.start) ** p
