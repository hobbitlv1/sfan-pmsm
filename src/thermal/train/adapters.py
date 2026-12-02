"""Data adapters of the generic trainer (``thermal.train.loop``): window mode and profile-sequence mode.

The trainer only sees ``batches(epoch) -> Iterable[batch]`` and a model-specific
``step_fn(model, batch, carry) -> (loss, carry)``; ``carry`` is ``None`` at the start of every epoch
and is whatever the previous ``step_fn`` call returned (TBPTT state), so there is no hidden state.

(a) **Window mode** -- ``window_batches``: wraps ``thermal.data.windows.WindowLoader``; batches are
    ``(x [B, L, F], y [B, O])`` (one x per ``WindowSpec``). ``window_mse_step`` is the default step.

(b) **Profile-sequence mode** -- the model consumes whole profiles. ``ProfileBatcher`` yields
    ``SeqBatch`` objects: x [B, T_max, F], y [B, T_max, O], mask [B, T_max] (True = real sample),
    lengths, profile ids and an optional per-profile ``init`` vector; profiles are right-padded with
    zeros. ``tbptt_chunks`` splits a batch along time into chunks (``first`` marks the chunk where the
    state must be (re)initialised). ``seq_masked_mse_step`` is a default step for models called as
    ``model(x, mask) -> yhat [B, T, O]``. The state-space models (step 2a) plug in here.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from thermal.data.windows import WindowLoader


# ----------------------------------------------------------------------------------------------
# shared: validation profile container + device transfer
# ----------------------------------------------------------------------------------------------
@dataclass
class ProfileArrays:
    """One full profile for validation / prediction: model inputs ``x`` [T, F] (model units), targets
    ``y`` [T, O] in deg C (what the metrics see) and free-form ``extra`` (e.g. initial states)."""

    pid: int
    x: np.ndarray
    y: np.ndarray
    extra: dict[str, Any] = field(default_factory=dict)


def to_device(obj: Any, device: Any) -> Any:
    """numpy arrays -> torch tensors on ``device`` (float -> float32, bool/int kept); recurses into
    tuples, lists, dicts and dataclasses (``SeqBatch``)."""
    import torch

    if isinstance(obj, np.ndarray):
        t = torch.from_numpy(obj)
        if t.is_floating_point():
            t = t.float()
        return t.to(device)
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, SeqBatch):
        return replace(obj, x=to_device(obj.x, device), y=to_device(obj.y, device),
                       mask=to_device(obj.mask, device),
                       init=None if obj.init is None else to_device(obj.init, device))
    if isinstance(obj, tuple):
        return tuple(to_device(o, device) for o in obj)
    if isinstance(obj, list):
        return [to_device(o, device) for o in obj]
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    return obj


# ----------------------------------------------------------------------------------------------
# (a) window mode
# ----------------------------------------------------------------------------------------------
def window_batches(loader: WindowLoader) -> Callable[[int], Iterator[tuple[np.ndarray, ...]]]:
    """``batches(epoch)`` callable for the trainer (lazy, never materialises an epoch)."""
    return loader.epoch


def window_mse_step(model: Any, batch: tuple[Any, ...], carry: Any = None) -> tuple[Any, Any]:
    """MSE of ``model(*windows)`` [B, O] against the target rows; stateless (carry passed through).

    ``batch = (x_1, ..., x_k, y)`` as produced by ``WindowLoader`` without ``return_index``.
    """
    *xs, y = batch
    yhat = model(*xs)
    return ((yhat - y) ** 2).mean(), carry


# ----------------------------------------------------------------------------------------------
# (b) profile-sequence mode
# ----------------------------------------------------------------------------------------------
@dataclass
class SeqBatch:
    """A batch of whole (or chunks of) profiles, batch-first, right-padded."""

    x: Any                         # [B, T, F]
    y: Any                         # [B, T, O]
    mask: Any                      # [B, T] bool
    ids: tuple[int, ...]
    lengths: np.ndarray
    init: Any = None               # [B, S] optional initial state per profile
    first: bool = True             # chunk starts at t = 0 (state must be initialised)
    t0: int = 0                    # time offset of the chunk inside the profiles


def pad_profiles(xs: Sequence[np.ndarray], ys: Sequence[np.ndarray], dtype=np.float32
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Right-pad to T_max: x [B, T, F], y [B, T, O], mask [B, T], lengths [B]."""
    lengths = np.array([a.shape[0] for a in xs], dtype=np.int64)
    T = int(lengths.max())
    B = len(xs)
    x = np.zeros((B, T, xs[0].shape[1]), dtype=dtype)
    y = np.zeros((B, T, ys[0].reshape(ys[0].shape[0], -1).shape[1]), dtype=dtype)
    mask = np.zeros((B, T), dtype=bool)
    for i, (a, b) in enumerate(zip(xs, ys)):
        n = a.shape[0]
        x[i, :n] = a
        y[i, :n] = b.reshape(n, -1)
        mask[i, :n] = True
    return x, y, mask, lengths


class ProfileBatcher:
    """Epoch iterator of ``SeqBatch`` over whole profiles.

    ``batch_size=None`` puts every profile into one batch (TNN protocol). Epoch ``e`` shuffles the
    profile order with ``np.random.default_rng([seed, e])`` when ``shuffle``. ``inits`` (optional) is a
    per-profile initial-state vector. With ``chunk`` set, each batch is split into TBPTT chunks.
    """

    def __init__(self, xs: Sequence[np.ndarray], ys: Sequence[np.ndarray], ids: Sequence[int],
                 batch_size: int | None = None, shuffle: bool = True, seed: int = 0,
                 inits: Sequence[np.ndarray] | None = None, chunk: int | None = None) -> None:
        self.xs, self.ys, self.ids = list(xs), list(ys), tuple(int(i) for i in ids)
        self.inits = None if inits is None else [np.asarray(v, dtype=np.float32) for v in inits]
        self.batch_size = batch_size or len(self.xs)
        self.shuffle, self.seed, self.chunk = shuffle, int(seed), chunk
        self._cache: dict[tuple[int, ...], SeqBatch] = {}

    def _batch(self, sel: tuple[int, ...]) -> SeqBatch:
        if sel not in self._cache or len(self._cache) > 64:
            if len(self._cache) > 64:
                self._cache.clear()
            x, y, m, n = pad_profiles([self.xs[i] for i in sel], [self.ys[i] for i in sel])
            init = None if self.inits is None else np.stack([self.inits[i] for i in sel])
            self._cache[sel] = SeqBatch(x, y, m, tuple(self.ids[i] for i in sel), n, init)
        return self._cache[sel]

    def epoch(self, epoch: int) -> Iterator[SeqBatch]:
        """Yield the (chunked) batches of epoch ``epoch``."""
        order = np.arange(len(self.xs))
        if self.shuffle:
            order = np.random.default_rng([self.seed, int(epoch)]).permutation(order)
        for b in range(0, len(order), self.batch_size):
            sel = tuple(sorted(int(i) for i in order[b:b + self.batch_size])) if self.batch_size >= len(order) \
                else tuple(int(i) for i in order[b:b + self.batch_size])
            batch = self._batch(sel)
            if self.chunk:
                yield from tbptt_chunks(batch, self.chunk)
            else:
                yield batch


def tbptt_chunks(batch: SeqBatch, chunk: int) -> Iterator[SeqBatch]:
    """Split a batch along time into consecutive chunks of ``chunk`` steps (views, no copy)."""
    T = batch.x.shape[1]
    for t0 in range(0, T, chunk):
        sl = slice(t0, min(T, t0 + chunk))
        yield replace(batch, x=batch.x[:, sl], y=batch.y[:, sl], mask=batch.mask[:, sl], first=(t0 == 0), t0=t0)


def seq_masked_mse_step(model: Any, batch: SeqBatch, carry: Any = None) -> tuple[Any, Any]:
    """Masked MSE for ``model(x, mask) -> [B, T, O]`` over real samples only (stateless)."""
    yhat = model(batch.x, batch.mask)
    m = batch.mask.unsqueeze(-1).to(yhat.dtype)
    return (((yhat - batch.y) ** 2) * m).sum() / (m.sum() * yhat.shape[-1]).clamp_min(1.0), carry
