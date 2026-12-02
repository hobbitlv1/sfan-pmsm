"""Shared tensor conventions and masked reductions of the loss library.

Conventions (every module of ``thermal.losses``)::

    pred, target   [B, T, O]   B padded profiles (one per lane), T time steps, O outputs (pm = index 0)
    e              pred - target  (positive = over-prediction, as in thermal.eval.metrics)
    mask           [B, T]      bool or float, True / 1 = valid step (right padding = False)
    weights        [B, T] or [B, T, O], optional per-step weights (>= 0)

Per-profile semantics: every term is first reduced over the valid steps of each profile (and output),
giving a per-profile tensor ``[B]`` (for ``[B, T]`` inputs) or ``[B, O]`` (for ``[B, T, O]`` inputs);
profiles are then averaged with equal weight regardless of their length (``mean_over_profiles``).
This differs on purpose from the *pooled* numbers of ``thermal.eval.metrics.aggregate``
(``pooled_mse = sum_p n_p mse_p / sum_p n_p``): a 6-h profile does not outweigh a 1-h one in the loss.

Empty profiles (no valid step) contribute 0 to every per-profile reduction and are excluded from the
average over profiles; no reduction ever takes a max / log over an empty set.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

#: Floor of every denominator (sum of weights) -- only reached by empty profiles.
EPS: float = 1e-12


def float_mask(mask: Tensor, like: Tensor) -> Tensor:
    """[B, T] bool/float mask -> float mask with ``like``'s dtype and device (values 0/1)."""
    if mask.dtype == torch.bool:
        return mask.to(dtype=like.dtype, device=like.device)
    return (mask != 0).to(dtype=like.dtype, device=like.device)


def bool_mask(mask: Tensor) -> Tensor:
    """[B, T] bool/float mask -> bool mask."""
    return mask if mask.dtype == torch.bool else mask != 0


def expand_mask(mask: Tensor, x: Tensor) -> Tensor:
    """Broadcast a [B, T] mask to ``x``'s shape [B, T, *rest] (keeps the mask dtype).

    A mask that already has ``x``'s full shape (e.g. a per-output peak mask [B, T, O]) is returned as is.
    """
    if mask.shape == x.shape:
        return mask
    if mask.shape != x.shape[:2]:
        raise ValueError(f"mask {tuple(mask.shape)} does not match the leading dims of {tuple(x.shape)}")
    return mask.reshape(mask.shape + (1,) * (x.ndim - 2)).expand(x.shape)


def valid_counts(mask: Tensor) -> Tensor:
    """Number of valid steps per profile, [B] (float)."""
    return bool_mask(mask).sum(dim=1).to(torch.float32)


def valid_profiles(mask: Tensor) -> Tensor:
    """[B] (or [B, O] for a [B, T, O] mask) bool, True for profiles with at least one valid step."""
    return bool_mask(mask).any(dim=1)


def per_output(p: float | Sequence[float] | Tensor | None, x: Tensor, default: float = 1.0) -> Tensor:
    """A scalar or per-output ``[O]`` parameter as a tensor broadcastable to ``x`` [B, T(, O)] and to its
    per-profile shape [B(, O)] (a 0-dim tensor or an [O] vector). For a 2-D ``x`` only a scalar (or a
    1-element sequence) is allowed; a longer [O'] vector is truncated to the first O entries.
    """
    if p is None:
        p = default
    t = torch.as_tensor(p, dtype=x.dtype, device=x.device)
    if t.ndim == 0:
        return t
    t = t.reshape(-1)
    if x.ndim == 2:
        if t.numel() != 1:
            raise ValueError(f"per-output parameter of length {t.numel()} for a [B, T] tensor")
        return t[0]
    if x.ndim != 3:
        raise ValueError(f"expected a [B, T] or [B, T, O] tensor, got {tuple(x.shape)}")
    if t.numel() == 1:
        return t[0]
    if t.numel() < x.shape[2]:
        raise ValueError(f"per-output parameter of length {t.numel()} for O = {x.shape[2]} outputs")
    return t[: x.shape[2]]


def masked_mean(x: Tensor, mask: Tensor, weights: Tensor | None = None) -> Tensor:
    """Per-profile (weighted) mean over valid steps: sum_t w m x / sum_t w m -> [B, *rest].

    ``weights`` is [B, T] or the shape of ``x``; empty profiles (or all-zero weights) give 0.
    Padded entries of ``x`` must be finite; they are removed with ``where`` so that NaN/inf can never
    reach the gradient through a multiplication by zero.
    """
    m = expand_mask(bool_mask(mask), x)
    w = m.to(x.dtype)
    if weights is not None:
        wt = weights if weights.shape == x.shape else expand_mask(weights, x)
        w = w * wt.to(x.dtype)
    num = torch.where(m, x * w, torch.zeros((), dtype=x.dtype, device=x.device)).sum(dim=1)
    den = w.sum(dim=1)
    return num / den.clamp_min(EPS)


def mean_over_profiles(per_profile: Tensor, mask: Tensor, q: Tensor | None = None) -> Tensor:
    """Average a per-profile tensor [B, *rest] over the valid profiles (optional profile weights ``q`` [B]).

    Result: (1 / |V|) sum_{p in V} q_p x_p, V = profiles with >= 1 valid step, shape [*rest] (with a
    [B, T, O] mask, V is counted per output). With ``q`` normalised to sum |V| over V
    (``thermal.losses.dro``) this is a weighted mean; empty lanes never contribute.
    """
    v = valid_profiles(mask)
    v = v.reshape(v.shape + (1,) * (per_profile.ndim - v.ndim)).expand(per_profile.shape)
    zero = torch.zeros((), dtype=per_profile.dtype, device=per_profile.device)
    x = torch.where(v, per_profile, zero)
    if q is not None:
        x = x * q.to(per_profile.dtype).reshape((-1,) + (1,) * (per_profile.ndim - 1))
    n = v.sum(dim=0).clamp_min(1).to(per_profile.dtype)
    return x.sum(dim=0) / n


def reduce_profiles(per_profile: Tensor, mask: Tensor, reduction: str) -> Tensor:
    """'none' -> per-profile tensor; 'mean' -> ``mean_over_profiles`` (keeps trailing output dims)."""
    if reduction == "none":
        return per_profile
    if reduction == "mean":
        return mean_over_profiles(per_profile, mask)
    raise ValueError(f"unknown reduction {reduction!r} (use 'mean' or 'none')")


def time_last(x: Tensor) -> Tensor:
    """[B, T, *rest] -> [B, *rest, T] (time on the last axis, for top-k / log-sum-exp)."""
    return x.movedim(1, -1)


def mask_time_last(mask: Tensor, x: Tensor) -> Tensor:
    """[B, T] mask -> bool mask broadcast to ``time_last(x)``'s shape [B, *rest, T]."""
    return time_last(expand_mask(bool_mask(mask), x))
