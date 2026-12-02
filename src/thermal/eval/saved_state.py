"""Saved-state recovery at key-off / key-on (step 15, track T3): evaluation code, no training.

The product keeps the estimator's recurrent state in non-volatile memory at key-off and resumes at key-on after an
off-time, advancing the state over the gap in closed form (``SFAN.hold_state``) with idle inputs (currents, voltages
and speed 0; coolant and ambient kept -- ``sfan_runner.idle_phi``). The public data have no key-off events, so the
standstills inside the sessions stand in for them:

* **standstill** (``find_standstills``): a maximal stretch of samples with |motor_speed| < 20 rpm and
  i_s = sqrt(i_d^2 + i_q^2) < 3 A whose sample count times Ts is at least 10 min. **Key-off** ``k_off`` = its first
  sample, **key-on** ``k_on`` = its last sample, off-time N = k_on - k_off steps. A standstill that starts at
  sample 0 has no running state before it (``at_start``); one that ends at the last sample has nothing after
  key-on to score except the key-on sample itself (``at_end``).

Index convention (every policy): the key-on state stands for the state AFTER step ``k_on``; the output at ``k_on`` is
read from it (``SFAN.output_of_state`` = spine + low-passed corrections), and the run resumes with the real inputs
from step ``k_on + 1`` (``resume``). The state at any index t of a continuous run (``state_at``) is the state after
step t including the pending inputs of the delayed-injection form, i.e. ``forward_profiles(phi[:t+1]).final_state``
-- so resuming the continuous run's own state at k_on reproduces the continuous run exactly.

Hold (``hold_idle``): the saved state is advanced over n steps by chained ``hold_state`` calls of at most
``refresh_steps`` steps each (default 60 = 30 s: the step-5b re-freezing of the 'frozen' corrections, the
adopted default of chained holds), every sub-hold with the idle phi of its boundary temperatures:

* ``'keyoff'`` -- coolant and ambient held at their key-off values;
* ``'keyon'``  -- held at their key-on values;
* ``'interp'`` -- linearly interpolated from the key-off to the key-on values over the (believed) hold duration,
  the value of each sub-hold taken at its midpoint.

All three use the same sub-hold grid, so the corrections are re-frozen at the same instants and only the boundary
input differs (for the spine, chained holds with a constant input equal one hold: ``hold_state`` docstring).

Corruptions at key-on (``corrupt_state``): ``'zero_s'`` (loss states 0, b kept), ``'reset_b'`` (boundary states at
T_b(key-on), s kept), ``'noise_s'`` (s times i.i.d. U(0.8, 1.2) per element); pending inputs and corrections are kept.

Window metrics (``window_metrics``, rotor): e = yhat - y over the samples of the window (k_on = minute 0); MAE and
bias over every sample of the window; max |e| and max under-prediction in the ``linf_robust`` convention of
``thermal.eval.metrics`` -- reference med5(y), spike-mask samples (``compute_spike_mask`` of the label) excluded,
both computed on the WHOLE profile label and then sliced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from thermal.data.features import ScalingStats
from thermal.data.load import COLUMNS
from thermal.data.packing import ProfileInputs, prepare_profile
from thermal.models.sfan import SFAN, SFANOutput, SFANState

TS_S: float = 0.5
STANDSTILL_SPEED_RPM: float = 20.0
STANDSTILL_CURRENT_A: float = 3.0
STANDSTILL_MIN_S: float = 600.0
REFRESH_STEPS: int = 60                      # 30 s re-freezing of the frozen corrections
STALE_S: float = 600.0                       # 'stale': state saved 10 min before key-off
NOISE_RANGE: tuple[float, float] = (0.8, 1.2)
ZERO_COLUMNS: tuple[str, ...] = ("u_d", "u_q", "i_d", "i_q", "motor_speed")   # = sfan_runner.idle_phi default
BOUNDARY_MODES: tuple[str, ...] = ("keyoff", "keyon", "interp")
CORRUPTIONS: tuple[str, ...] = ("zero_s", "reset_b", "noise_s")
#: Scored windows after key-on, in minutes [a, b) (b = inf: to the session end).
WINDOWS_MIN: dict[str, tuple[float, float]] = {
    "0-1": (0.0, 1.0), "1-5": (1.0, 5.0), "5-20": (5.0, 20.0), "0-20": (0.0, 20.0),
    "20-end": (20.0, math.inf), "0-end": (0.0, math.inf),
}
METRICS: tuple[str, ...] = ("mae", "max_abs", "max_under", "bias")


# ----------------------------------------------------------------------------------------------
# standstill segments
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Standstill:
    """One standstill of profile ``pid``: samples k_off .. k_on (inclusive) of a profile of ``length`` samples."""

    pid: int
    k_off: int
    k_on: int
    length: int

    @property
    def off_steps(self) -> int:
        """Off-time in steps (key-off sample to key-on sample)."""
        return self.k_on - self.k_off

    @property
    def off_min(self) -> float:
        return self.off_steps * TS_S / 60.0

    @property
    def post_steps(self) -> int:
        """Samples after the key-on sample (0 when the standstill ends the profile)."""
        return self.length - 1 - self.k_on

    @property
    def at_start(self) -> bool:
        return self.k_off == 0

    @property
    def at_end(self) -> bool:
        return self.k_on == self.length - 1

    @property
    def name(self) -> str:
        return f"{self.pid}@{self.k_off}"

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "pid": self.pid, "k_off": self.k_off, "k_on": self.k_on, "length": self.length,
                "off_min": self.off_min, "post_min": self.post_steps * TS_S / 60.0, "at_start": self.at_start,
                "at_end": self.at_end}


def standstill_mask(speed_rpm: np.ndarray, i_d: np.ndarray, i_q: np.ndarray,
                    speed_thr_rpm: float = STANDSTILL_SPEED_RPM, current_thr_a: float = STANDSTILL_CURRENT_A
                    ) -> np.ndarray:
    """Bool [T]: |n| < speed_thr and sqrt(i_d^2 + i_q^2) < current_thr."""
    n = np.abs(np.asarray(speed_rpm, dtype=np.float64))
    i_s = np.hypot(np.asarray(i_d, dtype=np.float64), np.asarray(i_q, dtype=np.float64))
    return (n < speed_thr_rpm) & (i_s < current_thr_a)


def find_standstills(speed_rpm: np.ndarray, i_d: np.ndarray, i_q: np.ndarray, pid: int = 0, ts: float = TS_S,
                     speed_thr_rpm: float = STANDSTILL_SPEED_RPM, current_thr_a: float = STANDSTILL_CURRENT_A,
                     min_s: float = STANDSTILL_MIN_S) -> list[Standstill]:
    """Maximal standstill runs of one profile lasting at least ``min_s`` (sample count x Ts), in time order."""
    m = standstill_mask(speed_rpm, i_d, i_q, speed_thr_rpm, current_thr_a)
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)          # ends exclusive
    T = int(m.shape[0])
    return [Standstill(int(pid), int(s), int(e - 1), T) for s, e in zip(starts, ends) if (e - s) * ts >= min_s - 1e-9]


def profile_standstills(profiles: Mapping[int, np.ndarray], columns: Sequence[str] = COLUMNS,
                        **kw: Any) -> list[Standstill]:
    """``find_standstills`` over every cached profile (ids ascending)."""
    c = {n: i for i, n in enumerate(columns)}
    out: list[Standstill] = []
    for pid in sorted(profiles):
        a = profiles[pid]
        out += find_standstills(a[:, c["motor_speed"]], a[:, c["i_d"]], a[:, c["i_q"]], pid, **kw)
    return out


# ----------------------------------------------------------------------------------------------
# states of a continuous run, batching, resume
# ----------------------------------------------------------------------------------------------
def _check_model(model: SFAN) -> None:
    cfg = model.cfg
    if not cfg.hammerstein or cfg.drift or cfg.observer or cfg.feedback_on:
        raise ValueError("saved-state evaluation is implemented for Hammerstein SFAN models without drift state, "
                         "observer or step-10 feedback (the headline v3d family)")


def inputs_tensors(inp: ProfileInputs, sl: slice = slice(None), dtype: torch.dtype = torch.float32
                   ) -> tuple[Tensor, Tensor, Tensor]:
    """(phi [1, T, F], coolant [1, T], ambient [1, T]) of a slice of a profile."""
    f = lambda a: torch.as_tensor(np.ascontiguousarray(a[sl]), dtype=dtype)[None]  # noqa: E731
    return f(inp.phi), f(inp.temps[:, 0]), f(inp.temps[:, 1])


@torch.no_grad()
def continuous_run(model: SFAN, inp: ProfileInputs, init: str, dtype: torch.dtype = torch.float32) -> SFANOutput:
    """Whole-profile run from the session start (``init`` = 'oracle-lsq' | 'cold' | ...) with the aux tensors
    ``state_at`` needs."""
    _check_model(model)
    phi, tc, ta = inputs_tensors(inp, dtype=dtype)
    y0 = torch.as_tensor(np.asarray(inp.y[0]), dtype=dtype)[None]
    return model.forward_profiles(phi, tc, ta, None, init=init, y0=y0, return_aux=True)


@torch.no_grad()
def state_at(model: SFAN, out: SFANOutput, coolant: Tensor, ambient: Tensor, t: int) -> SFANState:
    """State after step ``t`` of a continuous run ``out`` (``continuous_run``; coolant / ambient [1, T] of that run),
    with the pending inputs of the delayed form -- equal to ``forward_profiles(phi[:t+1]).final_state``."""
    _check_model(model)
    cfg, aux = model.cfg, out.aux
    s = aux["P_states"][:, t].clone()                       # Hammerstein: loss_states(s) = s
    b = aux["b"][:, t].clone()
    c = out.corrections[:, t].clone() if cfg.corrections else None
    u_prev = c_prev = None
    if cfg.delayed_injection:
        tb = model.dyn.boundary(coolant[:, t], ambient[:, t])
        u_prev = torch.cat([aux["drive"][:, t], tb[:, None]], dim=-1)
        if cfg.corrections:
            c_prev = model.dyn.correction_inputs(aux["rho"][:, t], aux["mu"][:, t] if "mu" in aux else None)
    return SFANState(s, b, c, u_prev, c_prev)


def cat_states(states: Sequence[SFANState]) -> SFANState:
    """Concatenate B=1 (or B=n) states along the batch; every field must be present in all states or in none."""
    kw = {}
    for f in fields(SFANState):
        vals = [getattr(st, f.name) for st in states]
        n_none = sum(v is None for v in vals)
        if 0 < n_none < len(vals):
            raise ValueError(f"field {f.name!r} present in some states only (fill the pending inputs first)")
        kw[f.name] = None if n_none else torch.cat(vals, 0)
    return SFANState(**kw)


def states_equal(a: SFANState, b: SFANState, atol: float = 0.0) -> bool:
    """Field-wise equality (same None pattern, |a - b| <= atol)."""
    for f in fields(SFANState):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if (x is None) != (y is None):
            return False
        if x is not None and (x.shape != y.shape or float((x - y).detach().abs().max()) > atol):
            return False
    return True


@torch.no_grad()
def resume(model: SFAN, inp: ProfileInputs, k_on: int, states: Sequence[SFANState],
           horizon_steps: int | None = None) -> np.ndarray:
    """Outputs [B, n, O] (float64, degC) from the key-on states (each standing for the state after step ``k_on``):
    row 0 = ``output_of_state`` at k_on, rows 1.. = the run resumed with the real inputs of k_on + 1 ...;
    n = 1 + min(samples after k_on, ``horizon_steps``). States without pending inputs (cold, oracle) get the
    first-step convention of the first resumed step (``SFAN.fill_pending``)."""
    _check_model(model)
    dtype = states[0].b.dtype
    n_after = inp.length - 1 - int(k_on)
    if horizon_steps is not None:
        n_after = min(n_after, int(horizon_steps))
    if n_after <= 0:                                     # key-on sample only (pending inputs are not needed)
        return torch.cat([model.output_of_state(st) for st in states], 0)[:, None].double().numpy()
    phi, tc, ta = inputs_tensors(inp, slice(k_on + 1, k_on + 1 + n_after), dtype)
    batch = cat_states([model.fill_pending(st, phi[:, 0], tc[:, 0], ta[:, 0]) for st in states])
    y0 = model.output_of_state(batch)[:, None]
    B = batch.b.shape[0]
    out = model.forward_profiles(phi.expand(B, -1, -1), tc.expand(B, -1), ta.expand(B, -1), None, init=batch)
    return torch.cat([y0, out.y], dim=1).double().numpy()


# ----------------------------------------------------------------------------------------------
# closed-form hold over the off-time
# ----------------------------------------------------------------------------------------------
def idle_phi_rows(tc: np.ndarray, ta: np.ndarray, stats: ScalingStats, template_row: np.ndarray | None = None,
                  zero: Sequence[str] = ZERO_COLUMNS, columns: Sequence[str] = COLUMNS) -> np.ndarray:
    """phi [n, F] (float32) of idle operating points: ``template_row`` (default zeros) with the ``zero`` columns 0 and
    coolant / ambient = ``tc`` / ``ta`` -- row-wise ``sfan_runner.idle_phi`` with the boundary temperatures set."""
    c = {n: i for i, n in enumerate(columns)}
    tc, ta = np.atleast_1d(np.asarray(tc, dtype=np.float64)), np.atleast_1d(np.asarray(ta, dtype=np.float64))
    base = np.zeros(len(columns)) if template_row is None else np.asarray(template_row, dtype=np.float64)
    r = np.repeat(base[None], tc.shape[0], axis=0)
    for name in zero:
        r[:, c[name]] = 0.0
    r[:, c["coolant"]], r[:, c["ambient"]] = tc, ta
    return prepare_profile(r, 0, stats).phi


def boundary_schedule(n_steps: int, tc_off: float, ta_off: float, tc_on: float, ta_on: float, mode: str = "interp",
                      refresh_steps: int | None = REFRESH_STEPS) -> list[tuple[int, float, float]]:
    """Sub-holds [(n_i, T_c,i, T_a,i)] covering ``n_steps``: chunks of ``refresh_steps`` (None: one chunk), boundary
    temperatures per ``mode`` ('keyoff' | 'keyon' | 'interp': linear in time from the key-off to the key-on values,
    evaluated at the chunk midpoint)."""
    n_steps = int(n_steps)
    if n_steps <= 0:
        return []
    if mode not in BOUNDARY_MODES:
        raise ValueError(f"unknown boundary mode {mode!r}")
    m = n_steps if refresh_steps is None else max(1, int(refresh_steps))
    out, i0 = [], 0
    while i0 < n_steps:
        k = min(m, n_steps - i0)
        if mode == "keyoff":
            tc, ta = tc_off, ta_off
        elif mode == "keyon":
            tc, ta = tc_on, ta_on
        else:
            f = (i0 + 0.5 * k) / n_steps
            tc, ta = tc_off + f * (tc_on - tc_off), ta_off + f * (ta_on - ta_off)
        out.append((k, float(tc), float(ta)))
        i0 += k
    return out


@torch.no_grad()
def hold_idle(model: SFAN, state: SFANState, stats: ScalingStats, n_steps: int, tc_off: float, ta_off: float,
              tc_on: float, ta_on: float, mode: str = "interp", refresh_steps: int | None = REFRESH_STEPS,
              correction: str = "frozen", template_row: np.ndarray | None = None) -> SFANState:
    """State after ``n_steps`` held steps with idle inputs and the boundary schedule of ``mode`` (module docstring);
    chained ``SFAN.hold_state`` calls, one per sub-hold. ``n_steps`` <= 0 returns ``state``."""
    _check_model(model)
    sched = boundary_schedule(n_steps, tc_off, ta_off, tc_on, ta_on, mode, refresh_steps)
    if not sched:
        return state
    dtype = state.b.dtype
    phis = torch.as_tensor(idle_phi_rows([s[1] for s in sched], [s[2] for s in sched], stats, template_row),
                           dtype=dtype)
    temps = torch.as_tensor([[s[1], s[2]] for s in sched], dtype=dtype)
    st = state
    for i, (k, _, _) in enumerate(sched):
        st = model.hold_state(st, phis[i:i + 1], temps[i:i + 1, 0], temps[i:i + 1, 1], k, correction)
    return st


# ----------------------------------------------------------------------------------------------
# corruptions
# ----------------------------------------------------------------------------------------------
def corrupt_state(state: SFANState, kind: str, tb_on: Tensor | None = None, rng: np.random.Generator | None = None,
                  noise_range: tuple[float, float] = NOISE_RANGE) -> SFANState:
    """Key-on corruption of the restored state (module docstring); every other field (corrections, pending inputs) is
    kept, so the flat layout is unchanged."""
    if kind == "zero_s":
        return replace(state, s=torch.zeros_like(state.s))
    if kind == "reset_b":
        if tb_on is None:
            raise ValueError("reset_b needs T_b(key-on) [B]")
        return replace(state, b=tb_on.detach().to(state.b.dtype).reshape(-1, 1).expand_as(state.b).clone())
    if kind == "noise_s":
        if rng is None:
            raise ValueError("noise_s needs a seeded generator")
        lo, hi = noise_range
        mult = torch.as_tensor(rng.uniform(lo, hi, size=tuple(state.s.shape)), dtype=state.s.dtype)
        return replace(state, s=state.s * mult)
    raise ValueError(f"unknown corruption {kind!r}")


# ----------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------
def window_bounds(n: int, a_min: float, b_min: float, ts: float = TS_S) -> tuple[int, int]:
    """[i0, i1) sample indices (k_on = 0) of the window [a, b) minutes, truncated at n samples."""
    i0 = int(round(a_min * 60.0 / ts))
    i1 = n if math.isinf(b_min) else min(n, int(round(b_min * 60.0 / ts)))
    return min(i0, n), max(min(i0, n), i1)


def window_metrics(yhat: np.ndarray, y: np.ndarray, med: np.ndarray, spike: np.ndarray, ts: float = TS_S,
                   windows: Mapping[str, tuple[float, float]] = WINDOWS_MIN) -> dict[str, Any]:
    """Rotor metrics per window of one key-on event: yhat, y, med (med5 of the whole label, sliced), spike (spike mask
    of the whole label, sliced), all [n] starting at the key-on sample. Returns {'e0': e at key-on,
    window: {mae, max_abs, max_under, bias, n, n_max}} (NaN and n = 0 for a window without samples; max_* NaN when
    every sample of the window is spike-masked)."""
    yhat, y = np.asarray(yhat, dtype=np.float64).reshape(-1), np.asarray(y, dtype=np.float64).reshape(-1)
    med, spike = np.asarray(med, dtype=np.float64).reshape(-1), np.asarray(spike, dtype=bool).reshape(-1)
    n = yhat.shape[0]
    if not (y.shape[0] == med.shape[0] == spike.shape[0] == n):
        raise ValueError("yhat, y, med, spike must have the same length")
    e, er = yhat - y, yhat - med
    out: dict[str, Any] = {"e0": float(e[0]) if n else float("nan")}
    for w, (a, b) in windows.items():
        i0, i1 = window_bounds(n, a, b, ts)
        if i1 <= i0:
            out[w] = {"mae": float("nan"), "max_abs": float("nan"), "max_under": float("nan"), "bias": float("nan"),
                      "n": 0, "n_max": 0}
            continue
        sl = slice(i0, i1)
        keep = ~spike[sl]
        erk = er[sl][keep]
        out[w] = {"mae": float(np.mean(np.abs(e[sl]))), "bias": float(np.mean(e[sl])),
                  "max_abs": float(np.max(np.abs(erk))) if erk.size else float("nan"),
                  "max_under": float(np.max(-erk)) if erk.size else float("nan"),
                  "n": int(i1 - i0), "n_max": int(keep.sum())}
    return out


def delta_max_cumulative(off_min: Sequence[float], win: Sequence[bool], share: float = 0.9) -> dict[str, Any]:
    """Largest off-time d such that the events with off-time <= d are won in at least ``share`` of the cases (events
    sorted by off-time; ties grouped). Returns {'delta_max_min' (None if never), 'curve': [(d, n, share)],
    'share_all'}."""
    off = np.asarray(off_min, dtype=np.float64)
    w = np.asarray(win, dtype=bool)
    if off.size == 0:
        return {"delta_max_min": None, "curve": [], "share_all": float("nan")}
    order = np.argsort(off, kind="stable")
    off, w = off[order], w[order]
    curve, best = [], None
    for d in np.unique(off):
        sel = off <= d + 1e-12
        sh = float(w[sel].mean())
        curve.append((float(d), int(sel.sum()), sh))
        if sh >= share:
            best = float(d)
    return {"delta_max_min": best, "curve": curve, "share_all": float(w.mean())}


def delta_max_monotone(grid_min: Sequence[float], shares: Sequence[float], share: float = 0.9) -> float | None:
    """Largest grid off-time up to which the win share stays >= ``share`` at every grid point (None if the first
    point already fails); NaN shares (no events) are skipped."""
    best = None
    for d, s in sorted(zip(grid_min, shares)):
        if not math.isfinite(s):
            continue
        if s < share:
            break
        best = float(d)
    return best
