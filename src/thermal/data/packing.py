"""Profile packing into padded batches with validity masks, and SFAN/SPEN input preparation.

Layout (one profile per lane, right-padded)::

    phi      [B, T, 14]  float   scaled features in the order of ``features.PHI_NAMES`` (pad: 0)
    coolant  [B, T]      float   T_c in degC, raw column (optionally de-glitched; pad: last valid value)
    ambient  [B, T]      float   T_a in degC (pad: last valid value)
    y        [B, T, 4]   float   targets (pm, stator_winding, stator_tooth, stator_yoke) in degC (pad: last)
    mask     [B, T]      bool    True on valid steps
    lengths  [B]         long    valid length of every lane (descending inside a batch)
    w        [B, T]      float   optional per-step label weights (1 valid / 0 masked label; pad: 0), only when a
                                 profile carries ``ProfileInputs.w`` (step 13, ``fault_rows: mask``); else None

T is the longest profile of the batch (optionally rounded up to ``pad_multiple``). Padded values are
finite so that nothing upstream of the scan's masking can produce NaN gradients; the scans in
``thermal.models`` turn masked steps into holds. Lanes never contain more than one profile (no
in-lane resets; the initial state is injected per lane -- see ``thermal.models.scan``).

Memory: ``prepare_inputs`` computes the scaled phi / temperatures / targets of every requested profile
once (fold-C training set: 1.15 M rows x 20 float32 = 92 MB); ``pack`` copies only the profiles of
one batch into a fresh [B, T, .] buffer.

Batches: ``make_lanes`` sorts profiles by length (descending, ties by id) and cuts consecutive groups
of ``batch_size``, so every batch holds profiles of similar length (little padding); with
``shuffle=True`` only the order of the batches is permuted (seeded).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from thermal.data.features import PHI_NAMES, ScalingStats, deglitch_profile, feature_matrix, load_stats
from thermal.data.load import COLUMNS, TARGET_COLUMNS, load_config, load_profiles, resolve
from thermal.data.splits import load_splits

TEMP_COLUMNS: tuple[str, ...] = ("coolant", "ambient")


@dataclass(frozen=True)
class ProfileInputs:
    """Model inputs of one profile (numpy, float32)."""

    pid: int
    phi: np.ndarray        # [T, 14] scaled features (PHI_NAMES order)
    temps: np.ndarray      # [T, 2]  coolant, ambient in degC
    y: np.ndarray          # [T, 4]  targets in degC (TARGET_COLUMNS order)
    w: np.ndarray | None = None   # [T] per-step label weights (step 13 mask mode); None = every label valid

    @property
    def length(self) -> int:
        """Number of samples T."""
        return int(self.phi.shape[0])


@dataclass
class ProfileBatch:
    """Padded batch of profiles (torch); shapes in the module docstring."""

    ids: tuple[int, ...]
    lengths: Tensor
    phi: Tensor
    coolant: Tensor
    ambient: Tensor
    y: Tensor
    mask: Tensor
    w: Tensor | None = None

    @property
    def y0(self) -> Tensor:
        """Measured targets at t = 0, [B, 4] (for the oracle initial state)."""
        return self.y[:, 0]

    def to(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> "ProfileBatch":
        """Move float tensors to ``device`` / ``dtype`` (mask and lengths keep their dtype)."""
        f = lambda x: x.to(device=device, dtype=dtype)  # noqa: E731
        return ProfileBatch(self.ids, self.lengths.to(device), f(self.phi), f(self.coolant), f(self.ambient),
                            f(self.y), self.mask.to(device), None if self.w is None else f(self.w))


def prepare_profile(
    raw: np.ndarray,
    pid: int,
    stats: ScalingStats,
    names: Sequence[str] = PHI_NAMES,
    deglitch_mode: str = "none",
    columns: Sequence[str] = COLUMNS,
) -> ProfileInputs:
    """Scaled phi (computed in float64, stored float32), T_c/T_a in degC and targets of one profile.

    ``deglitch_mode`` (features.DEGLITCH_MODES) is applied to coolant/ambient before anything else, so
    phi's T_c/T_a channels and the boundary temperatures see the same signal.
    """
    x = deglitch_profile(raw, deglitch_mode, columns=columns) if deglitch_mode != "none" else raw
    phi = feature_matrix(x, names, columns, stats.omega0_rpm, np.float64) / stats.scale_for(names)
    col = {c: i for i, c in enumerate(columns)}
    temps = x[:, [col[c] for c in TEMP_COLUMNS]]
    y = x[:, [col[c] for c in TARGET_COLUMNS]]
    return ProfileInputs(int(pid), phi.astype(np.float32), np.ascontiguousarray(temps, dtype=np.float32),
                         np.ascontiguousarray(y, dtype=np.float32))


def prepare_inputs(
    profiles: Mapping[int, np.ndarray],
    ids: Sequence[int],
    stats: ScalingStats,
    names: Sequence[str] = PHI_NAMES,
    deglitch_mode: str = "none",
) -> dict[int, ProfileInputs]:
    """``prepare_profile`` for every id (computed once; batches only gather from this dict)."""
    return {int(p): prepare_profile(profiles[int(p)], int(p), stats, names, deglitch_mode) for p in ids}


def make_lanes(
    lengths: Mapping[int, int],
    batch_size: int = 8,
    shuffle: bool = False,
    seed: int = 0,
) -> list[tuple[int, ...]]:
    """Group profile ids into batches of similar length (sorted descending; ties by id)."""
    order = sorted(lengths, key=lambda p: (-int(lengths[p]), int(p)))
    batches = [tuple(order[i:i + batch_size]) for i in range(0, len(order), batch_size)]
    if shuffle:
        perm = np.random.default_rng(seed).permutation(len(batches))
        batches = [batches[i] for i in perm]
    return batches


def pack(
    inputs: Mapping[int, ProfileInputs],
    ids: Sequence[int],
    pad_multiple: int = 1,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> ProfileBatch:
    """Pad the given profiles into one batch (lanes in the given order); see the module docstring."""
    items = [inputs[int(p)] for p in ids]
    lens = np.array([it.length for it in items], dtype=np.int64)
    T = int(math.ceil(lens.max() / pad_multiple) * pad_multiple)
    B, F = len(items), items[0].phi.shape[1]
    phi = np.zeros((B, T, F), dtype=np.float32)
    temps = np.empty((B, T, 2), dtype=np.float32)
    y = np.empty((B, T, items[0].y.shape[1]), dtype=np.float32)
    for b, it in enumerate(items):
        n = it.length
        phi[b, :n] = it.phi
        temps[b, :n], temps[b, n:] = it.temps, it.temps[-1]
        y[b, :n], y[b, n:] = it.y, it.y[-1]
    mask = np.arange(T)[None, :] < lens[:, None]
    f = lambda a: torch.from_numpy(a).to(device=device, dtype=dtype)  # noqa: E731
    w = None
    if any(it.w is not None for it in items):        # label weights: 0 on padding (a lane without w: all 1)
        w = np.zeros((B, T), dtype=np.float32)
        for b, it in enumerate(items):
            w[b, :it.length] = 1.0 if it.w is None else it.w
    return ProfileBatch(tuple(int(p) for p in ids), torch.from_numpy(lens).to(device), f(phi),
                        f(temps[..., 0]), f(temps[..., 1]), f(y), torch.from_numpy(mask).to(device),
                        None if w is None else f(w))


def iterate_batches(
    inputs: Mapping[int, ProfileInputs],
    batch_size: int = 8,
    shuffle: bool = False,
    seed: int = 0,
    pad_multiple: int = 1,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> Iterator[ProfileBatch]:
    """Yield packed batches over all profiles of ``inputs`` (``make_lanes`` order)."""
    lanes = make_lanes({p: it.length for p, it in inputs.items()}, batch_size, shuffle, seed)
    for ids in lanes:
        yield pack(inputs, ids, pad_multiple, dtype, device)


def unpack(x: Tensor, lengths: Tensor | Sequence[int]) -> list[np.ndarray]:
    """Split a padded [B, T, ...] tensor back into per-lane numpy arrays of their valid length."""
    lens = lengths.tolist() if isinstance(lengths, Tensor) else list(lengths)
    xn = x.detach().cpu().numpy()
    return [xn[b, :n] for b, n in enumerate(lens)]


def fold_ids(fold: str, role: str, splits_path: Path | str | None = None) -> tuple[int, ...]:
    """Profile ids of ``role`` ('train', 'val', 'hpo', 'test') in ``fold`` from ``splits.json``."""
    path = splits_path if splits_path is not None else resolve(load_config()["paths"]["processed_dir"]) / "splits.json"
    folds, _ = load_splits(path)
    return tuple(getattr(folds[fold], role))


def load_fold_inputs(
    fold: str = "C",
    role: str = "train",
    processed_dir: Path | str | None = None,
    deglitch_mode: str = "none",
    names: Sequence[str] = PHI_NAMES,
) -> dict[int, ProfileInputs]:
    """Load the step-0 cache, the fold's scaling stats and splits, and prepare the inputs of ``role``."""
    d = resolve(processed_dir if processed_dir is not None else load_config()["paths"]["processed_dir"])
    profiles = load_profiles(processed_dir=d)
    stats = load_stats(d / f"stats_{fold}.json")
    return prepare_inputs(profiles, fold_ids(fold, role, d / "splits.json"), stats, names, deglitch_mode)
