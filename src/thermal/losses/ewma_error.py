"""One-pole filtered error term e_bar = OnePole_5min(e) (the specification V4).

Filter (same equation as ``thermal.data.features.onepole`` and as the metric
``thermal.eval.metrics.onepole_error_filter`` behind ``linf_filtered_5min``)::

    a = exp(-Ts / tau),  k = 1 - a = -expm1(-Ts / tau)          (tau = 300 s, Ts = 0.5 s: k = 1.665e-3)
    e_bar_t = e_bar_{t-1} + k (e_t - e_bar_{t-1}),   e_bar_{-1} = 0

It keeps sustained bias and removes short excursions: a one-sample glitch of size g contributes k g
(0.013 K for an 8 K label spike), so the term is insensitive to telemetry spikes by construction.
Padded (masked) steps are holds (a = 1, k = 0): they never change e_bar, so padding changes nothing.

Implementation: it "runs through the same scan" as the model --
``thermal.models.scan.chunked_scan`` with a constant log-pole -Ts/tau, i.e. within-chunk cumulative
sums in log space plus a sequential carry between chunks. Memory and time are O(B T O) (no T x T
matrix); the within-chunk exponent is L Ts / tau (0.85 for L = 512 at tau = 300 s, far below the
scan's overflow limit of 60), asserted once per call with ``assert_exponent_bound``.

V4 term per profile (and output)::

    V4_p = mean_{t valid}(e_bar_t^2) + SM(|e_bar|)^2          SM = top-k mean or LSE (thermal.losses.peak)
"""

from __future__ import annotations

import torch
from torch import Tensor

from thermal.losses.common import bool_mask, masked_mean, reduce_profiles
from thermal.losses.peak import smooth_max
from thermal.models.scan import assert_exponent_bound, chunked_scan

DEFAULT_TAU_S: float = 300.0
DEFAULT_TS_S: float = 0.5
DEFAULT_CHUNK: int = 512


def onepole_filter(
    e: Tensor,
    mask: Tensor,
    tau_s: float = DEFAULT_TAU_S,
    ts: float = DEFAULT_TS_S,
    chunk: int = DEFAULT_CHUNK,
) -> Tensor:
    """Differentiable masked one-pole low-pass of ``e`` along time (module docstring), shaped like ``e``.

    ``e`` is [B, T] or [B, T, O]; ``mask`` [B, T]. e_bar_{-1} = 0 for every lane.
    """
    if tau_s <= 0 or ts <= 0:
        raise ValueError("tau_s and ts must be > 0")
    assert_exponent_bound(chunk, ts, tau_s)
    x = e.unsqueeze(-1) if e.ndim == 2 else e
    if x.ndim != 3:
        raise ValueError(f"expected e of shape [B, T] or [B, T, O], got {tuple(e.shape)}")
    B, T, _ = x.shape
    log_a = torch.full((B, T, 1), -ts / tau_s, dtype=x.dtype, device=x.device)
    s0 = x.new_zeros((B, x.shape[2]))
    ebar = chunked_scan(log_a, x, s0, mask=bool_mask(mask), chunk=chunk, check=False)
    return ebar.squeeze(-1) if e.ndim == 2 else ebar


def onepole_filter_loop(e: Tensor, mask: Tensor, tau_s: float = DEFAULT_TAU_S, ts: float = DEFAULT_TS_S) -> Tensor:
    """Reference step loop of ``onepole_filter`` (O(T) Python steps; tests only)."""
    k = -torch.expm1(torch.tensor(-ts / tau_s, dtype=torch.float64)).to(e.dtype)
    mb = bool_mask(mask)
    s = torch.zeros_like(e[:, 0])
    out = []
    for t in range(e.shape[1]):
        mt = mb[:, t].reshape((-1,) + (1,) * (e.ndim - 2))
        s = torch.where(mt, s + k * (e[:, t] - s), s)
        out.append(s)
    return torch.stack(out, dim=1)


def ewma_error_terms(
    e: Tensor,
    mask: Tensor,
    tau_s: float = DEFAULT_TAU_S,
    ts: float = DEFAULT_TS_S,
    sm_mode: str = "topk",
    frac: float = 0.02,
    beta: float | Tensor = 1.0,
    chunk: int = DEFAULT_CHUNK,
) -> tuple[Tensor, Tensor, Tensor]:
    """(e_bar, mean(e_bar^2) per profile, SM(|e_bar|) per profile); per-profile shapes [B] / [B, O]."""
    ebar = onepole_filter(e, mask, tau_s, ts, chunk)
    ms = masked_mean(ebar * ebar, mask)
    sm = smooth_max(ebar, mask, mode=sm_mode, reduction="none", frac=frac, beta=beta)
    return ebar, ms, sm


def ewma_error_loss(
    e: Tensor,
    mask: Tensor,
    tau_s: float = DEFAULT_TAU_S,
    ts: float = DEFAULT_TS_S,
    sm_mode: str = "topk",
    frac: float = 0.02,
    beta: float | Tensor = 1.0,
    chunk: int = DEFAULT_CHUNK,
    reduction: str = "mean",
) -> Tensor:
    """V4 term mean(e_bar^2) + SM(|e_bar|)^2 per profile, reduced over profiles (``reduction``)."""
    _, ms, sm = ewma_error_terms(e, mask, tau_s, ts, sm_mode, frac, beta, chunk)
    return reduce_profiles(ms + sm * sm, mask, reduction)
