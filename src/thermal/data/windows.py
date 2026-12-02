"""Lazy sliding windows over cached profiles (window-mode training), driven by a small index table.

Nothing is materialised per window: the per-profile feature/target arrays are concatenated once into a
``ProfileStore`` (one copy of the data) and each batch is gathered with fancy indexing from an index
table of (profile slot, end index) pairs.

Window semantics (``WindowSpec``): a window ending at sample ``t`` of profile ``p`` holds the samples

    t - d (L - 1), t - d (L - 2), ..., t - d, t          (L = ``length``, d = ``decimation``)

-- ``decimation > 1`` gives the "slow" windows (e.g. 64 samples every 8 s). Indices before the start
of the profile are **clamped to its first sample** (replicate padding), so a window never reads
another profile's data and every sample can be a target ("no leakage across profile boundaries").
The target of a window is the target row at its end ``t`` (many-to-one).

Epochs: window ends are ``t = phase_p + k * stride`` (k = 0, 1, ...) with a fresh random phase
``phase_p ~ U{0, ..., stride - 1}`` per profile and epoch (``WindowLoader``), so every sample is a
target equally often across epochs; ``min_end`` excludes early ends (e.g. ``(L-1) d`` for full windows).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class WindowSpec:
    """Window shape: ``length`` samples spaced by ``decimation`` (>= 1)."""

    length: int
    decimation: int = 1

    def __post_init__(self) -> None:
        if self.length < 1 or self.decimation < 1:
            raise ValueError("length and decimation must be >= 1")

    @property
    def span(self) -> int:
        """Samples covered from the first to the last element: d (L - 1) + 1."""
        return self.decimation * (self.length - 1) + 1


class ProfileStore:
    """Concatenated per-profile arrays: ``X`` [N, F] (inputs/features), ``Y`` [N, O] (targets).

    ``ids`` keeps the profile order; ``offsets[i]`` is the first row of profile ``ids[i]`` in ``X``.
    """

    def __init__(self, x: Mapping[int, np.ndarray], y: Mapping[int, np.ndarray] | None = None,
                 ids: Sequence[int] | None = None, dtype: np.dtype | type = np.float32) -> None:
        self.ids: tuple[int, ...] = tuple(int(i) for i in (ids if ids is not None else sorted(x)))
        self.lengths = np.array([x[p].shape[0] for p in self.ids], dtype=np.int64)
        self.offsets = np.r_[0, np.cumsum(self.lengths)[:-1]].astype(np.int64)
        self.X = np.ascontiguousarray(np.concatenate([np.asarray(x[p], dtype=dtype) for p in self.ids]))
        self.Y = None if y is None else np.ascontiguousarray(
            np.concatenate([np.asarray(y[p], dtype=dtype).reshape(x[p].shape[0], -1) for p in self.ids]))
        if self.Y is not None and self.Y.shape[0] != self.X.shape[0]:
            raise ValueError("x and y lengths differ")

    def __len__(self) -> int:
        return int(self.lengths.sum())

    def slot(self, pid: int) -> int:
        """Position of profile ``pid`` in ``ids``."""
        return self.ids.index(int(pid))

    def gather(self, slots: np.ndarray, ends: np.ndarray, spec: WindowSpec) -> np.ndarray:
        """Windows [B, L, F] ending at ``ends`` (local indices) of profiles ``slots`` (clamped at start)."""
        slots = np.asarray(slots, dtype=np.int64)
        ends = np.asarray(ends, dtype=np.int64)
        if np.any(ends < 0) or np.any(ends >= self.lengths[slots]):
            raise IndexError("window end outside its profile")
        rel = ends[:, None] - spec.decimation * np.arange(spec.length - 1, -1, -1)[None, :]
        idx = self.offsets[slots][:, None] + np.maximum(rel, 0)
        return self.X[idx]

    def targets(self, slots: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Target rows [B, O] at the window ends."""
        if self.Y is None:
            raise RuntimeError("store has no targets")
        return self.Y[self.offsets[np.asarray(slots)] + np.asarray(ends)]


def window_index(lengths: np.ndarray, stride: int = 1, phases: np.ndarray | int = 0,
                 min_end: int = 0) -> np.ndarray:
    """Index table [M, 2] of (slot, end) with ends = phase + k * stride, min_end <= end < length."""
    lengths = np.asarray(lengths, dtype=np.int64)
    ph = np.broadcast_to(np.asarray(phases, dtype=np.int64), lengths.shape)
    parts = []
    for s, (n, p) in enumerate(zip(lengths, ph)):
        first = p + max(0, -(-(min_end - p) // stride)) * stride  # smallest phase + k*stride >= min_end
        ends = np.arange(first, n, stride, dtype=np.int64)
        parts.append(np.stack([np.full(ends.shape, s, dtype=np.int64), ends], axis=1))
    return np.concatenate(parts) if parts else np.zeros((0, 2), dtype=np.int64)


class WindowLoader:
    """Epoch iterator of window batches over a ``ProfileStore``.

    Each batch is a tuple ``(windows_spec_0, ..., windows_spec_k, targets)`` of numpy arrays
    ([B, L_i, F] and [B, O]); with ``return_index`` the (slot, end) table rows are appended.
    Epoch ``e`` uses ``np.random.default_rng([seed, e])`` for the phases and the shuffle, so an epoch
    is reproducible on its own.
    """

    def __init__(self, store: ProfileStore, specs: Sequence[WindowSpec] | WindowSpec, batch_size: int = 1024,
                 stride: int = 1, min_end: int = 0, shuffle: bool = True, random_phase: bool = True,
                 seed: int = 0, drop_last: bool = False, return_index: bool = False) -> None:
        self.store = store
        self.specs = (specs,) if isinstance(specs, WindowSpec) else tuple(specs)
        self.batch_size, self.stride, self.min_end = int(batch_size), int(stride), int(min_end)
        self.shuffle, self.random_phase, self.seed = shuffle, random_phase, int(seed)
        self.drop_last, self.return_index = drop_last, return_index

    def index(self, epoch: int) -> np.ndarray:
        """The (slot, end) table of one epoch (phases drawn per profile), shuffled if requested."""
        rng = np.random.default_rng([self.seed, int(epoch)])
        n = len(self.store.lengths)
        phases = rng.integers(0, self.stride, size=n) if (self.random_phase and self.stride > 1) else np.zeros(n, int)
        idx = window_index(self.store.lengths, self.stride, phases, self.min_end)
        if self.shuffle:
            idx = idx[rng.permutation(len(idx))]
        return idx

    def n_batches(self, epoch: int = 0) -> int:
        """Number of batches of an epoch."""
        m = len(self.index(epoch))
        return m // self.batch_size if self.drop_last else -(-m // self.batch_size)

    def epoch(self, epoch: int) -> Iterator[tuple[np.ndarray, ...]]:
        """Yield the batches of epoch ``epoch``."""
        idx = self.index(epoch)
        stop = (len(idx) // self.batch_size) * self.batch_size if self.drop_last else len(idx)
        for b in range(0, stop, self.batch_size):
            sl = idx[b:b + self.batch_size]
            wins = tuple(self.store.gather(sl[:, 0], sl[:, 1], s) for s in self.specs)
            out = wins + (self.store.targets(sl[:, 0], sl[:, 1]),)
            yield out + (sl,) if self.return_index else out


def profile_windows(x: np.ndarray, spec: WindowSpec, start: int = 0, stop: int | None = None) -> np.ndarray:
    """All windows of one profile array [T, F] with ends start..stop-1 (clamped padding), [M, L, F].

    For full-profile prediction in chunks (``stop - start`` bounds the memory).
    """
    T = x.shape[0]
    stop = T if stop is None else min(stop, T)
    ends = np.arange(start, stop, dtype=np.int64)
    rel = ends[:, None] - spec.decimation * np.arange(spec.length - 1, -1, -1)[None, :]
    return np.asarray(x)[np.maximum(rel, 0)]
