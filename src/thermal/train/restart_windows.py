"""Step 15, remedy R-A: restart windows for restart-aware training, and the cold-restart probe of its
pre-registered selection score. Used by ``sfan_runner`` (``RunSpec.restart_windows``, ``RunSpec.select_score``).

**Window stream (training).** Besides the unchanged full-session batches, every epoch interleaves one window batch
after each session batch (1:1, so the number of window batches equals the number of session batches)::

    session    p ~ U{eligible training sessions}         (eligible: T >= t0_min + tail, i.e. >= 35 min; uniform over
                                                           sessions, not over hours)
    start      t0 ~ U{t0_min, ..., T - tail} steps       (5 min ... T - 30 min; discrete uniform on the sample grid)
    length     min(window, T - t0) steps                 (60 min, truncated at the session end: 30 ... 60 min)
    init       cold with probability cold_frac (1/2):    all states at T_b(t0)  (``SFAN.init_state('cold')`` at the
                                                           window's first row)
               perturbed-own otherwise:                  the model's own state after step t0 - 1 of a no-grad scan of
                                                           the same augmented session [0, t0) under the training init
                                                           (lsq), detached; s <- s * U(0.7, 1.3) elementwise (clamped to
                                                           [0, 1] for Hammerstein models, whose loss states are low-passed
                                                           loss channels in [0, 1]; Wiener states are filtered phi and are
                                                           not clamped), b <- b + N(0, (5 K)^2) per pole; the correction
                                                           low-pass (and drift e / q) kept as the scan left them; pending
                                                           inputs dropped, so the first window step injects u_0

The windows read the epoch's augmented profiles (the same ``aug`` dict as the session batches); no window crosses a
session. The loss is the configured loss on the window lanes (its own smooth-max peak term per lane, masks as usual).

**Randomness.** Every window draw -- session, t0, init kind, the s multipliers and the b offsets, in this order per
window batch, drawn for every window whatever its kind -- comes from ``np.random.default_rng([seed, epoch,
WINDOW_STREAM])`` (``WindowSampler.rng``). The base's streams (``default_rng([seed, epoch])`` for the augmentation,
``seed * 100_003 + epoch`` for the lane order) are consumed exactly as without windows, so the session batches of a run
with windows are identical to the base's (``tests/test_restart_windows.py``).

**Selection probe.** ``cold_restart_rows``: inside a validation profile, cold restarts (all states at T_b(t0)) at
t0 = 0, 15, ..., 120 min (``SELECT_GRID_MIN``; those that leave >= 1 min), each rolled out for 30 min (truncated at the
profile end) and scored as ``sfan_runner.oracle_restarts`` does: pm robust L-inf over the window (reference med5 of
the measured pm and its spike mask, both on the whole profile, then sliced; ``pm_linf_robust``), plus the startup
breakdown [0, 1], [1, 5], [5, 20] min of ``eval.saved_state.window_metrics`` (MAE over every sample, max |e| and max
under-prediction in the robust convention). With label validity (step 13 mask mode) the invalid samples are treated
like spikes (excluded from the robust maxima; the MAE keeps every sample, as ``saved_state.window_metrics``).
``selection_score`` = SELECT_WEIGHT (1/2) * base composite + (1 - SELECT_WEIGHT) * mean over every window of every
validation profile of ``pm_linf_robust`` (+inf when either part is +inf, e.g. a non-finite window prediction).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch

from thermal.data.packing import ProfileBatch, ProfileInputs, pack
from thermal.models.sfan import SFAN, SFANState

#: Third key of the window stream's seed: default_rng([seed, epoch, WINDOW_STREAM]).
WINDOW_STREAM: int = 1315
WINDOW_S: float = 3600.0
T0_MIN_S: float = 300.0
TAIL_S: float = 1800.0
WINDOWS_PER_BATCH: int = 8
COLD_FRAC: float = 0.5
S_RANGE: tuple[float, float] = (0.7, 1.3)
B_SD_K: float = 5.0
#: Selection probe of the arm: cold restarts at these t0 (min), 30-min windows, >= 1 min left.
SELECT_GRID_MIN: tuple[float, ...] = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 105.0, 120.0)
SELECT_WINDOW_S: float = 1800.0
SELECT_MIN_S: float = 60.0
SELECT_WEIGHT: float = 0.5
#: Startup breakdown of the probe windows (minutes, [a, b)), the keys of ``eval.saved_state.window_metrics``.
BREAKDOWN_MIN: dict[str, tuple[float, float]] = {"0-1": (0.0, 1.0), "1-5": (1.0, 5.0), "5-20": (5.0, 20.0)}
BREAKDOWN_METRICS: tuple[str, ...] = ("mae", "max_abs", "max_under")


def breakdown_columns() -> list[str]:
    """Trailing log.csv columns of a run with the restart selection score (order fixed)."""
    cols = ["val_score_base", "val_restart_linf_robust"]
    for w in BREAKDOWN_MIN:
        cols += [f"val_restart_{w.replace('-', '_')}_{m}" for m in BREAKDOWN_METRICS]
    return cols


# ----------------------------------------------------------------------------------------------
# training windows
# ----------------------------------------------------------------------------------------------
@dataclass
class WindowDraw:
    """The random part of one window batch (numpy): session ids [W], start steps [W], perturbed-own flags [W],
    s multipliers [W, K, S] and b offsets [W, K] (K)."""

    pids: np.ndarray
    t0: np.ndarray
    perturbed: np.ndarray
    s_mult: np.ndarray
    b_noise: np.ndarray


@dataclass
class RestartWindowBatch:
    """One window batch: the window lanes (``ProfileBatch``, ids = session ids, lane i starts at ``draw.t0[i]``), the
    draw, and the session prefixes [0, t0) of the perturbed-own lanes (in lane order; None when every lane is cold)."""

    batch: ProfileBatch
    draw: WindowDraw
    prefix: ProfileBatch | None

    def to(self, device: Any) -> "RestartWindowBatch":
        """Both batches on ``device``."""
        return replace(self, batch=self.batch.to(device), prefix=None if self.prefix is None else self.prefix.to(device))


def slice_inputs(inp: ProfileInputs, start: int, stop: int) -> ProfileInputs:
    """Samples [start, stop) of a profile (label weights sliced too)."""
    sl = slice(int(start), int(stop))
    return ProfileInputs(inp.pid, inp.phi[sl], inp.temps[sl], inp.y[sl], None if inp.w is None else inp.w[sl])


def pack_slices(inputs: Mapping[int, ProfileInputs], pids: Sequence[int], starts: Sequence[int],
                stops: Sequence[int]) -> ProfileBatch:
    """``pack`` of the slices [start, stop) as lanes in the given order (a session may appear twice); ids = pids."""
    items = {i: slice_inputs(inputs[int(p)], a, b) for i, (p, a, b) in enumerate(zip(pids, starts, stops))}
    b = pack(items, list(range(len(items))))
    return replace(b, ids=tuple(int(p) for p in pids))


@dataclass(frozen=True)
class WindowSampler:
    """Window settings of R-A (module docstring) on a sample grid of ``ts_s`` seconds."""

    ts_s: float = 0.5
    window_s: float = WINDOW_S
    t0_min_s: float = T0_MIN_S
    tail_s: float = TAIL_S
    per_batch: int = WINDOWS_PER_BATCH
    cold_frac: float = COLD_FRAC
    s_range: tuple[float, float] = S_RANGE
    b_sd_k: float = B_SD_K

    def steps(self, seconds: float) -> int:
        return int(round(float(seconds) / self.ts_s))

    @property
    def window_steps(self) -> int:
        return self.steps(self.window_s)

    def bounds(self, n: int) -> tuple[int, int]:
        """(lo, hi) of the start step of a session with n samples (eligible when lo <= hi)."""
        return self.steps(self.t0_min_s), int(n) - self.steps(self.tail_s)

    def eligible(self, lengths: Mapping[int, int]) -> list[int]:
        """Sorted ids of the sessions long enough for a window (T >= t0_min + tail)."""
        return sorted(int(p) for p, n in lengths.items() if self.bounds(n)[0] <= self.bounds(n)[1])

    @staticmethod
    def rng(seed: int, epoch: int) -> np.random.Generator:
        """The window stream of one epoch (never the base's augmentation / lane streams)."""
        return np.random.default_rng([int(seed), int(epoch), WINDOW_STREAM])

    def draw(self, rng: np.random.Generator, lengths: Mapping[int, int], eligible: Sequence[int], K: int,
             S: int) -> WindowDraw:
        """One window batch: per batch, in this order, session indices, start steps, init kinds, s multipliers,
        b offsets (every array drawn in full, whatever the kinds)."""
        W = int(self.per_batch)
        el = np.asarray(eligible, dtype=np.int64)
        pids = el[rng.integers(0, el.size, size=W)]
        lo = self.steps(self.t0_min_s)
        hi = np.array([self.bounds(lengths[int(p)])[1] for p in pids], dtype=np.int64)
        t0 = rng.integers(lo, hi + 1)
        perturbed = rng.random(W) >= self.cold_frac
        s_mult = rng.uniform(self.s_range[0], self.s_range[1], size=(W, K, S))
        b_noise = rng.normal(0.0, self.b_sd_k, size=(W, K))
        return WindowDraw(pids, t0.astype(np.int64), perturbed, s_mult, b_noise)

    def build(self, inputs: Mapping[int, ProfileInputs], draw: WindowDraw) -> RestartWindowBatch:
        """Window lanes (truncated at the session end) and the prefixes of the perturbed-own lanes."""
        H = self.window_steps
        stops = [min(int(t) + H, inputs[int(p)].length) for p, t in zip(draw.pids, draw.t0)]
        batch = pack_slices(inputs, draw.pids, draw.t0, stops)
        idx = np.flatnonzero(draw.perturbed)
        prefix = None
        if idx.size:
            prefix = pack_slices(inputs, draw.pids[idx], [0] * idx.size, draw.t0[idx])
        return RestartWindowBatch(batch, draw, prefix)

    def stream(self, inputs: Mapping[int, ProfileInputs], seed: int, epoch: int, K: int, S: int
               ) -> Iterator[RestartWindowBatch]:
        """Endless window batches of one epoch over ``inputs`` (the epoch's augmented profiles); empty when no
        session is long enough."""
        lengths = {int(p): it.length for p, it in inputs.items()}
        eligible = self.eligible(lengths)
        if not eligible:
            return
        rng = self.rng(seed, epoch)
        while True:
            yield self.build(inputs, self.draw(rng, lengths, eligible, K, S))


@torch.no_grad()
def restart_initial_state(model: SFAN, item: RestartWindowBatch, init_train: str = "oracle") -> SFANState:
    """Initial state of every window lane (module docstring): cold lanes = ``init_state('cold')`` at the window's first
    row; perturbed-own lanes = the final state of a no-grad scan of the session prefix [0, t0) under ``init_train``
    (y0 = the session's measured temperatures at t = 0), perturbed; no pending inputs. Detached."""
    b, d = item.batch, item.draw
    st = model.init_state(b.phi[:, 0], b.coolant[:, 0], b.ambient[:, 0], "cold")
    idx = np.flatnonzero(d.perturbed)
    if idx.size == 0:
        return st
    pb = item.prefix
    own = model.forward_profiles(pb.phi, pb.coolant, pb.ambient, pb.mask, init=init_train, y0=pb.y0).final_state
    ii = torch.as_tensor(idx, device=st.b.device)
    s = own.s * torch.as_tensor(d.s_mult[idx], dtype=own.s.dtype, device=own.s.device)
    if model.cfg.hammerstein:
        s = s.clamp(0.0, 1.0)
    bb = own.b + torch.as_tensor(d.b_noise[idx], dtype=own.b.dtype, device=own.b.device)
    new = {"s": st.s.clone(), "b": st.b.clone()}
    new["s"][ii], new["b"][ii] = s, bb
    for name in ("c", "e", "q"):
        cur, src = getattr(st, name), getattr(own, name)
        if cur is not None and src is not None:
            cur = cur.clone()
            cur[ii] = src
        new[name] = cur
    return SFANState(new["s"], new["b"], new["c"], e=new["e"], q=new["q"])


# ----------------------------------------------------------------------------------------------
# selection probe (cold restarts inside a validation profile)
# ----------------------------------------------------------------------------------------------
def grid_t0s(n: int, ts_s: float, grid_min: Sequence[float] = SELECT_GRID_MIN,
             min_s: float = SELECT_MIN_S) -> list[int]:
    """Start steps of the grid that leave at least ``min_s`` seconds of the profile (n samples)."""
    need = int(round(min_s / ts_s))
    t0s = [int(round(m * 60.0 / ts_s)) for m in grid_min]
    return [t for t in t0s if n - t >= need]


@torch.no_grad()
def cold_restart_rows(model: SFAN, pid: int, phi: np.ndarray, coolant: np.ndarray, ambient: np.ndarray,
                      y: np.ndarray, ts_s: float, valid: np.ndarray | None = None,
                      grid_min: Sequence[float] = SELECT_GRID_MIN, window_s: float = SELECT_WINDOW_S,
                      min_s: float = SELECT_MIN_S) -> list[dict[str, Any]]:
    """One row per grid restart of one profile (module docstring): t0 (steps), n_steps, finite (window prediction),
    pm_linf_robust and the breakdown {window: {mae, max_abs, max_under, ...}}."""
    from thermal.eval.metrics import compute_spike_mask, median5
    from thermal.eval.saved_state import window_metrics as startup_metrics

    n = int(np.asarray(y).shape[0])
    t0s = grid_t0s(n, ts_s, grid_min, min_s)
    if not t0s:
        return []
    temps = np.stack([np.asarray(coolant), np.asarray(ambient)], axis=1).astype(np.float32)
    inp = {int(pid): ProfileInputs(int(pid), np.asarray(phi, dtype=np.float32), temps, np.asarray(y, dtype=np.float32))}
    H = int(round(window_s / ts_s))
    stops = [min(t + H, n) for t in t0s]
    wb = pack_slices(inp, [int(pid)] * len(t0s), t0s, stops)
    dev = next(model.parameters()).device
    out = model.forward_profiles(wb.phi.to(dev), wb.coolant.to(dev), wb.ambient.to(dev), wb.mask.to(dev), init="cold")
    yh = out.y[..., 0].double().cpu().numpy()
    ypm = np.asarray(y[:, 0], dtype=np.float64)
    med, spike = median5(ypm), compute_spike_mask(ypm)
    if valid is not None:
        spike = spike | ~np.asarray(valid, dtype=bool)
    rows = []
    for w, (t0, t1) in enumerate(zip(t0s, stops)):
        sl, m = slice(t0, t1), t1 - t0
        yhat = yh[w, :m]
        er = yhat - med[sl]
        er[spike[sl]] = 0.0
        rows.append({"pid": int(pid), "t0": int(t0), "t0_s": t0 * ts_s, "n_steps": int(m),
                     "finite": bool(np.isfinite(yhat).all()), "pm_linf_robust": float(np.abs(er).max()),
                     **{k: v for k, v in startup_metrics(yhat, ypm[sl], med[sl], spike[sl], ts_s,
                                                         BREAKDOWN_MIN).items() if k in BREAKDOWN_MIN}})
    return rows


def restart_score(rows: Sequence[Mapping[str, Any]]) -> float:
    """Mean pm robust L-inf over the windows; +inf when a window prediction is non-finite or no window exists."""
    if not rows or not all(r["finite"] for r in rows):
        return math.inf
    v = np.array([r["pm_linf_robust"] for r in rows], dtype=np.float64)
    return float(v.mean()) if np.isfinite(v).all() else math.inf


def breakdown_means(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Mean over the windows (those that reach the segment) of MAE, max |e|, max under-prediction per startup
    segment; keys = ``breakdown_columns()[2:]``."""
    out: dict[str, float] = {}
    for w in BREAKDOWN_MIN:
        for m in BREAKDOWN_METRICS:
            v = np.array([r[w][m] for r in rows if w in r and r[w]["n"] > 0], dtype=np.float64)
            v = v[~np.isnan(v)]
            out[f"val_restart_{w.replace('-', '_')}_{m}"] = float(v.mean()) if v.size else math.nan
    return out


def selection_score(base: float, restart: float, weight: float = SELECT_WEIGHT) -> float:
    """weight * base + (1 - weight) * restart; +inf when either part is not finite."""
    if not (math.isfinite(base) and math.isfinite(restart)):
        return math.inf
    return float(weight * base + (1.0 - weight) * restart)
