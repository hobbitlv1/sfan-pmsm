"""Step 9c: the finished fold-B' models under the **pfNDM evaluation protocol** (evaluation only: no training, no weight
change).

Why. Our fold-B' comparison puts a *free run over the whole session* (one oracle initialisation at t = 0,
then hours of open-loop prediction) beside pfNDM's 0.903 K². The primary source (Liao, Chen, Long, Zhao, IEEE TVT
74(8):11993-12003, 2025, DOI 10.1109/TVT.2025.3551375) and the authors' code (github.com/ms140429/pfNDM, read,
never imported or executed) evaluate differently. This script re-evaluates our three V1 headline runs
``sfan__v3d-v1__B_prime__oracle__dg-slew1__s{0,1,2}`` under that protocol, so both numbers can be stated side by side.

The pfNDM protocol, as read from ``LoadData.py`` (``MeanDown``, ``arr2seq``, ``loader``) and ``Train.py``:

* **Grid.** Every column of each profile is block-averaged over non-overlapping 8-sample blocks (2 Hz -> 0.25 Hz).
  ``MeanDown`` keeps a partial last block when 2-8 samples remain (drops it when exactly 1 remains); ``arr2seq`` then
  builds windows ``i = 0 .. L - 145`` (``range(L - seqlen)``, seqlen = 16 + 128: the last admissible window is never
  generated), so the partial block is never scored. Here: block i = 2-Hz samples 8i ... 8i+7 (incomplete last block
  dropped, ``thermal.eval.metrics.decimate_mean``); the window count follows pfNDM exactly (``pfndm_window_starts``);
  every scored block is a full block of this grid (65: 4868 windows, 72: 1769).
* **Windows (stride 1 block = 8 samples).** Window i: context blocks i ... i+15 (f0 sees the 16 block-mean measured
  temperatures of the 4 targets, no inputs), scored blocks j = i+16 ... j+127 (128 blocks = 512 s) rolled out with the
  window's actual inputs. Our model is re-initialised at every window start j from the four measured temperatures
  of the last context block j-1 (the block mean, what f0 sees last); the state is placed before 2-Hz step t0 = 8j, the
  model runs 1024 steps at 2 Hz on its own full-rate inputs, and its predictions are block-averaged on the same grid.
  Operating point / boundary temperature of every rule = the first step of the window (phi, T_c, T_a at t0), as the
  t = 0 running-start rules use the first step of the session.
* **Metric.** ``nn.MSELoss(100 * pred, 100 * true)`` over the concatenated test tensor = MSE pooled over ALL windows
  of both sessions x 128 horizons x 4 targets, in K² (a horizon average over 4 s ... 512 s after a measurement-anchored
  re-initialisation that is repeated every block). The paper's "infinite norm (i.e., the maximum error)" is not in the
  released code; read as the maximum |error| over windows, horizons and targets. pfNDM: mean over 5 seeds.

Re-initialisation rules (``RULES``):

* ``steady`` (the physically consistent rule for a running motor; the specification 'oracle-run-steady'): loss states at
  the steady state of the window-start operating point, boundary states least-squares (min-norm) fitted to the four
  measured temperatures, correction low-pass at its steady value (``sfan_runner.running_start_state(...,
  steady_corrections=True)``).
* ``lsq`` (the declared t = 0 rule, sensitivity): zero loss states and correction, boundary states fitted. It assumes
  a motor at rest with no heat history, so in a running window the loss states charge up over the following
  30 s ... 40 min and the outputs drift away from the measurement (the 1-5 min transient, now
  started in every window).
* ``history`` (input-history variant, sensitivity): the model runs continuously from t = 0 (lsq init, the headline
  free run); at each window start it keeps its own loss states, correction low-pass and pending inputs and refits only
  the boundary states to the four measured temperatures with the min-norm formula of ``running_start_state`` (current
  loss states and correction in place of P(0) and c_pts; boundary reference T_b(t0)).
* ``minchange`` (sensitivity, an observer-like reset): as ``history``, but b moves only by the minimum-norm correction
  that brings the state-level outputs to the measurement (b + Pi^T (Pi Pi^T + lambda I)^-1 (y0 - y(s, b, cbar))), so
  the model's own distribution of heat over the boundary poles is kept.
* ``steady_exact`` (diagnostic): the steady rule with the ridge of the min-norm fit at 1e-9 (an exact fit of the four
  temperatures), to separate the fit residual from the steady-state assumption.

Reference rows (no re-initialisation): ``free`` = the headline free run (lsq at t = 0) scored on the same windows x
horizons; the sanity check reproduces the full-session 0.25-Hz numbers of ``reports/step9a_tables.md`` (0.773 ± 0.013
K² / 4.69 ± 0.25 K, 4-target) on this grid, a pass-through check proves the window state extraction (windows
started from the continuous run's own unmodified state reproduce the continuous predictions), and the steady rule
applied at t = 0 through this path reproduces the stored step-9a ``oracle-run-steady`` predictions.

Result (``reports/step9c_pfndm_protocol.md``): every fixed re-initialisation rule is worse than the free run scored on
the same windows -- four temperatures cannot pin the model's 48 loss and 8 boundary states, and the steady-state assumption is
false inside a drive cycle; the measurement-anchored protocol helps a model with a learned initial-state network
(pfNDM's f0), not ours.

What this does NOT do: no torque input (pfNDM uses the bench torque, excluded by our convention); our inputs
stay at 2 Hz (pfNDM averages its inputs to 0.25 Hz); no retraining on windows (pfNDM trains on 30,000 random 144-block
windows); our re-initialisation is a fixed rule, not a learned f0.

Outputs: ``reports/step9c_pfndm_protocol.{json,md}``, ``reports/figures/step9c/horizon_mse.png``.

    python -I scripts/09_pfndm_protocol.py                  # stride 1 block, all rules, 3 seeds
    python -I scripts/09_pfndm_protocol.py --stride 8       # every 8th window only (faster)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from thermal.data.features import physical_scaling_stats
from thermal.data.load import REPO_ROOT, TARGET_COLUMNS
from thermal.data.packing import ProfileInputs
from thermal.eval.metrics import decimate_mean
from thermal.models.sfan import SFAN, SFANState
from thermal.train.logging import _jsonable, run_complete

# a non-UTF-8 console (cp1252 on Windows; -I ignores PYTHONUTF8) must not kill a run: characters the console cannot
# encode are printed as '?' (reports and logs written to files keep theirs)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

RUNS = REPO_ROOT / "reports" / "runs"
OUT = REPO_ROOT / "reports" / "step9c_pfndm_protocol"
FIG = REPO_ROOT / "reports" / "figures" / "step9c"
DEFAULT_RUNS = tuple(f"sfan__v3d-v1__B_prime__oracle__dg-slew1__s{s}" for s in range(3))
TEST_IDS = (65, 72)

FACTOR = 8          # 2 Hz -> 0.25 Hz (pfNDM down_rate)
CTX = 16            # pfNDM "prediction length": measured-temperature blocks seen by f0 (64 s)
HORIZON = 128       # pfNDM "estimation length": blocks rolled out and scored (512 s)
BLOCK_S = 4.0       # s per block
RULES = ("steady", "lsq", "history", "minchange", "steady_exact")
ROWS = ("steady", "lsq", "history", "minchange", "steady_exact", "free")
ROW_LABEL = {"steady": "steady re-init (running start, all states steady) — protocol-matched rule",
             "lsq": "lsq re-init (zero loss states / correction) — sensitivity",
             "history": "input history, boundary states refitted around T_b (brief's formula) — sensitivity",
             "minchange": "input history, min-change boundary correction (observer-like reset) — sensitivity",
             "steady_exact": "steady re-init, exact fit (ridge 1e-9) — diagnostic",
             "free": "free run from t = 0 (lsq), no re-initialisation, scored on the same windows"}
EXACT_RIDGE = 1e-9
HORIZONS_REPORTED = (1, 2, 4, 8, 16, 32, 64, 128)
PFNDM = {"mse_k2": 0.903, "mse_variance_printed": 0.016, "linf_k": 6.59, "params": "15.2 k", "n_seeds": 5,
         "source": "Liao, Chen, Long, Zhao, IEEE TVT 74(8):11993-12003, 2025, DOI 10.1109/TVT.2025.3551375 "
                   "(Table IV, Sec. III-D.3 / IV-B); code github.com/ms140429/pfNDM"}
SANITY_REF = {"mse_4t": (0.773, 0.013), "linf_4t": (4.69, 0.25), "source": "reports/step9a_tables.md (B' 0.25 Hz, lsq)"}


# ----------------------------------------------------------------------------------------------
# pfNDM window semantics
# ----------------------------------------------------------------------------------------------
def pfndm_block_count(n_samples: int, factor: int = FACTOR) -> int:
    """Number of blocks pfNDM's ``MeanDown`` makes from ``n_samples`` rows: full blocks while more than ``factor`` rows
    remain, then the remaining 1 ... ``factor`` rows as one last block unless exactly one row remains."""
    if n_samples <= 0:
        return 0
    k = max(0, -(-n_samples // factor) - 1)        # loop iterations: smallest k with n - k f <= f
    rest = n_samples - k * factor                  # 1 ... factor
    return k + (1 if rest != 1 else 0)


def pfndm_window_starts(n_samples: int, ctx: int = CTX, horizon: int = HORIZON, factor: int = FACTOR,
                        stride: int = 1) -> np.ndarray:
    """First scored block j of every pfNDM test window of one profile (``arr2seq`` + ``loader``).

    Windows i = 0 ... L - (ctx + horizon) - 1 (``range(L - seqlen)``); context blocks i ... i + ctx - 1, scored blocks
    j = i + ctx ... j + horizon - 1. ``stride`` > 1 keeps every stride-th window. Every scored block is a full block of
    the profile-aligned grid (block b = samples factor b ... factor b + factor - 1)."""
    n_blocks = pfndm_block_count(n_samples, factor)
    n_win = max(0, n_blocks - (ctx + horizon))
    starts = np.arange(0, n_win, max(1, int(stride)), dtype=np.int64) + ctx
    if starts.size and starts[-1] + horizon > n_samples // factor:
        raise ValueError("a scored block falls outside the full-block grid")   # cannot happen (last scored = L - 2)
    return starts


def pooled_mse(pred: np.ndarray, true: np.ndarray) -> float:
    """``nn.MSELoss()`` (reduction 'mean') over every element of the stacked arrays."""
    e = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return float(np.mean(e * e))


# ----------------------------------------------------------------------------------------------
# errors per window
# ----------------------------------------------------------------------------------------------
@dataclass
class WindowErrors:
    """Block-mean errors of the windows of one session: per window [W, 4] sum of e² and max |e| (with the horizon of
    the maximum), per horizon [H, 4] sum of e² over windows."""

    starts: np.ndarray
    sse: np.ndarray
    amax: np.ndarray
    hmax: np.ndarray
    sse_h: np.ndarray | None

    @property
    def n_windows(self) -> int:
        return int(self.starts.size)

    def subset(self, keep: np.ndarray) -> "WindowErrors":
        """The windows ``keep`` (bool [W]); the per-horizon sums are not recomputed (None)."""
        return WindowErrors(self.starts[keep], self.sse[keep], self.amax[keep], self.hmax[keep], None)


def errors_from_blocks(starts: np.ndarray, pred_b: np.ndarray, true_b: np.ndarray) -> WindowErrors:
    """``WindowErrors`` from block-mean predictions and labels [W, H, 4]."""
    e = np.asarray(pred_b, dtype=np.float64) - np.asarray(true_b, dtype=np.float64)
    ae = np.abs(e)
    return WindowErrors(np.asarray(starts, dtype=np.int64), (e * e).sum(1), ae.max(1), ae.argmax(1), (e * e).sum(0))


def concat_errors(parts: Sequence[WindowErrors]) -> WindowErrors:
    return WindowErrors(np.concatenate([p.starts for p in parts]), np.concatenate([p.sse for p in parts]),
                        np.concatenate([p.amax for p in parts]), np.concatenate([p.hmax for p in parts]),
                        np.sum([p.sse_h for p in parts], axis=0))


def pooled_metrics(errs: Mapping[int, WindowErrors], horizon: int = HORIZON) -> dict[str, Any]:
    """Pooled over the sessions (length-weighted = ``nn.MSELoss`` on the concatenated windows): MSE 4-target and pm
    (K²), L-inf 4-target and pm (K) with the location of the 4-target maximum."""
    W = sum(e.n_windows for e in errs.values())
    if W == 0:
        return {"n_windows": 0}
    sse4 = sum(float(e.sse.sum()) for e in errs.values())
    ssepm = sum(float(e.sse[:, 0].sum()) for e in errs.values())
    best = (-1.0, None)
    for pid, e in errs.items():
        if e.n_windows == 0:
            continue
        w, t = np.unravel_index(int(np.argmax(e.amax)), e.amax.shape)
        if float(e.amax[w, t]) > best[0]:
            best = (float(e.amax[w, t]), {"session": int(pid), "first_scored_block": int(e.starts[w]),
                                          "horizon_blocks": int(e.hmax[w, t]) + 1, "target": TARGET_COLUMNS[t]})
    return {"n_windows": W, "n_values_4t": W * horizon * 4,
            "mse_4t": sse4 / (W * horizon * 4), "mse_pm": ssepm / (W * horizon),
            "linf_4t": max(float(e.amax.max()) for e in errs.values() if e.n_windows),
            "linf_pm": max(float(e.amax[:, 0].max()) for e in errs.values() if e.n_windows),
            "worst_4t": best[1]}


def horizon_curve(errs: Mapping[int, WindowErrors]) -> dict[str, list[float]]:
    """MSE per horizon h = 1 ... H (pooled over windows of all sessions): 4-target and pm."""
    W = sum(e.n_windows for e in errs.values())
    sh = np.sum([e.sse_h for e in errs.values()], axis=0)          # [H, 4]
    return {"mse_4t": (sh.sum(1) / (W * 4)).tolist(), "mse_pm": (sh[:, 0] / W).tolist()}


# ----------------------------------------------------------------------------------------------
# model side
# ----------------------------------------------------------------------------------------------
@dataclass
class ContinuousRun:
    """Free run from t = 0 (lsq init with the measured 2-Hz temperatures of t = 0, the headline): predictions and the
    full state after every step (s, b, cbar, pending inputs u and c of the delayed-injection form)."""

    yhat: np.ndarray            # [T, 4] float64
    s: Tensor                   # [T, K, J]
    b: Tensor                   # [T, K]
    c: Tensor | None            # [T, Ncorr]
    u: Tensor                   # [T, J + 1]  present one-pole inputs (drive ; T_b)
    cin: Tensor | None          # [T, Ncorr]  present correction inputs

    def state_before(self, t0: np.ndarray) -> SFANState:
        """Running state before step t0 (= after step t0 - 1), with pending inputs [B]."""
        i = torch.as_tensor(np.asarray(t0) - 1, dtype=torch.long)
        if int(i.min()) < 0:
            raise ValueError("windows start after t = 0")
        pick = lambda x: None if x is None else x[i]  # noqa: E731
        return SFANState(self.s[i], self.b[i], pick(self.c), self.u[i], pick(self.cin))


def _check_model(model: SFAN) -> None:
    cfg = model.cfg
    if not cfg.hammerstein or cfg.drift or cfg.observer or not cfg.delayed_injection:
        raise ValueError("step 9c needs a Hammerstein SFAN with delayed injection, no drift state / observer")


def _t(a: np.ndarray, dtype: torch.dtype = torch.float32) -> Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).to(dtype)


@torch.no_grad()
def continuous_run(model: SFAN, inp: ProfileInputs) -> ContinuousRun:
    """The headline free run of one session (lsq init at t = 0) with every intermediate state."""
    _check_model(model)
    phi, tc, ta = _t(inp.phi)[None], _t(inp.temps[:, 0])[None], _t(inp.temps[:, 1])[None]
    out = model.forward_profiles(phi, tc, ta, None, init="oracle-lsq", y0=_t(inp.y[0])[None], return_aux=True)
    aux = out.aux
    tb = model.dyn.boundary(tc, ta)[0]
    u = torch.cat([aux["drive"][0], tb[:, None]], dim=-1)
    cin = None
    if model.cfg.corrections:
        mu = aux.get("mu")
        cin = model.dyn.correction_inputs(aux["rho"][0], None if mu is None else mu[0])
    c = out.corrections[0] if out.corrections is not None else None
    return ContinuousRun(out.y[0].double().numpy(), aux["P_states"][0], aux["b"][0], c, u, cin)


def refit_boundary(model: SFAN, st: SFANState, coolant0: Tensor, ambient0: Tensor, y0: Tensor) -> SFANState:
    """Rule ``history``: keep s, cbar and the pending inputs of a running state; refit only b to the four measured
    temperatures y0 [B, 4] (min-norm formula of ``sfan_runner.running_start_state``: b = T_b 1 + Pi^T (Pi Pi^T +
    lambda I)^-1 (y0 - R s - cbar_pts - T_b), with the current loss states and correction)."""
    tb0 = model.dyn.boundary(coolant0, ambient0)
    Pi = model.dyn.pi()
    gram = Pi @ Pi.T + model.cfg.oracle_ridge * torch.eye(Pi.shape[0], dtype=Pi.dtype)
    base = y0 - torch.einsum("bkj,okj->bo", model.loss_states(st.s), model.dyn.R)
    if st.c is not None:
        base = base - st.c[:, model.dyn.point_rows]
    w = torch.linalg.solve(gram, (base - tb0[:, None]).T)
    return replace(st, b=tb0[:, None] + (Pi.T @ w).T)


def correct_boundary(model: SFAN, st: SFANState, y0: Tensor) -> SFANState:
    """Rule ``minchange``: keep the running state and move only b by the minimum-norm correction that brings the
    state-level outputs (spine + low-passed corrections) to y0: b + Pi^T (Pi Pi^T + lambda I)^-1 (y0 - y(s, b, cbar)).
    Unlike ``refit_boundary`` it keeps the model's own distribution of heat over the boundary poles."""
    Pi = model.dyn.pi()
    gram = Pi @ Pi.T + model.cfg.oracle_ridge * torch.eye(Pi.shape[0], dtype=Pi.dtype)
    out = model.dyn.spine(model.loss_states(st.s), st.b)
    if st.c is not None:
        out = out + st.c[:, model.dyn.point_rows]
    w = torch.linalg.solve(gram, (y0 - out).T)
    return replace(st, b=st.b + (Pi.T @ w).T)


def initial_state(model: SFAN, rule: str, phi0: Tensor, coolant0: Tensor, ambient0: Tensor, y0: Tensor,
                  running: SFANState | None = None) -> SFANState:
    """State before the first step of a window under ``rule`` (``RULES`` or 'continuous' = the running state as is,
    the pass-through check)."""
    from thermal.train.sfan_runner import running_start_state

    if rule == "steady":
        return running_start_state(model, phi0, coolant0, ambient0, y0, steady_corrections=True)
    if rule == "steady_exact":                       # diagnostic: the same rule without the ridge of the lsq fit
        cfg = model.cfg
        model.cfg = replace(cfg, oracle_ridge=EXACT_RIDGE)
        try:
            return running_start_state(model, phi0, coolant0, ambient0, y0, steady_corrections=True)
        finally:
            model.cfg = cfg
    if rule == "lsq":
        return model.init_state(phi0, coolant0, ambient0, "oracle-lsq", y0)
    if running is None:
        raise ValueError(f"rule {rule!r} needs the running state")
    if rule == "history":
        return refit_boundary(model, running, coolant0, ambient0, y0)
    if rule == "minchange":
        return correct_boundary(model, running, y0)
    if rule == "continuous":
        return running
    raise ValueError(f"unknown rule {rule!r}")


@torch.no_grad()
def rollout(model: SFAN, inp: ProfileInputs, starts: np.ndarray, rule: str, y_blocks: np.ndarray,
            run: ContinuousRun | None = None, horizon: int = HORIZON, factor: int = FACTOR) -> np.ndarray:
    """2-Hz predictions [W, horizon * factor, 4] (float64) of the windows ``starts`` (first scored block j), every
    window an independent lane re-initialised before step 8j from the block-mean temperatures of block j - 1."""
    t0 = np.asarray(starts, dtype=np.int64) * factor
    idx = t0[:, None] + np.arange(horizon * factor)[None, :]
    phi, tc, ta = _t(inp.phi[idx]), _t(inp.temps[idx, 0]), _t(inp.temps[idx, 1])
    y0 = _t(y_blocks[np.asarray(starts) - 1])
    st = initial_state(model, rule, phi[:, 0], tc[:, 0], ta[:, 0], y0,
                       None if run is None else run.state_before(t0))
    return model.forward_profiles(phi, tc, ta, None, init=st).y.double().numpy()


def block_means(x: np.ndarray, factor: int = FACTOR) -> np.ndarray:
    """[W, S, 4] -> [W, S / factor, 4] non-overlapping block means (S a multiple of ``factor``)."""
    W, S, C = x.shape
    return x.reshape(W, S // factor, factor, C).mean(axis=2)


@torch.no_grad()
def evaluate_session(model: SFAN, inp: ProfileInputs, starts: np.ndarray, rules: Sequence[str] = RULES,
                     batch: int = 512, check_every: int = 16, horizon: int = HORIZON,
                     factor: int = FACTOR) -> dict[str, Any]:
    """Every rule on one session: {'errors': {row: WindowErrors}, 'free_full': full-session block-mean errors of the
    free run, 'passthrough_max_abs_k', 'runtime_s'}."""
    t_start = time.perf_counter()
    yb = decimate_mean(inp.y, factor)                                     # [L_full, 4]
    run = continuous_run(model, inp)
    yhb = decimate_mean(run.yhat, factor)
    idx_b = np.asarray(starts)[:, None] + np.arange(horizon)[None, :]
    errors = {"free": errors_from_blocks(starts, yhb[idx_b], yb[idx_b])}
    runtime = {"continuous_run": time.perf_counter() - t_start}
    for rule in rules:
        t1 = time.perf_counter()
        parts = []
        for k in range(0, len(starts), batch):
            j = starts[k:k + batch]
            pred = block_means(rollout(model, inp, j, rule, yb, run, horizon, factor), factor)
            parts.append(errors_from_blocks(j, pred, yb[idx_b[k:k + batch]]))
        errors[rule] = concat_errors(parts) if parts else errors_from_blocks(starts, yb[idx_b], yb[idx_b])
        runtime[rule] = time.perf_counter() - t1
    # pass-through: windows started from the continuous run's own unmodified state reproduce its predictions
    chk = np.asarray(starts)[::max(1, check_every)]
    pt = float("nan")
    if chk.size:
        pred = rollout(model, inp, chk, "continuous", yb, run, horizon, factor)
        idx = chk[:, None] * factor + np.arange(horizon * factor)[None, :]
        pt = float(np.abs(pred - run.yhat[idx]).max())
    e_full = decimate_mean(run.yhat, factor) - yb
    return {"errors": errors, "free_full": {"sse_4t": float((e_full ** 2).sum()), "n_4t": int(e_full.size),
                                            "linf_4t": float(np.abs(e_full).max()),
                                            "sse_pm": float((e_full[:, 0] ** 2).sum()), "n_pm": int(e_full.shape[0]),
                                            "linf_pm": float(np.abs(e_full[:, 0]).max())},
            "yhat": run.yhat, "passthrough_max_abs_k": pt, "n_checked_windows": int(chk.size),
            "runtime_s": runtime | {"total": time.perf_counter() - t_start}}


# ----------------------------------------------------------------------------------------------
# one finished run (seed)
# ----------------------------------------------------------------------------------------------
def load_run(primary: str) -> tuple[SFAN, Any, dict[int, ProfileInputs]]:
    """(model, fold data, {test pid: ProfileInputs}) of a finished B' run (the loading conventions of
    ``scripts/09_running_start.py``)."""
    from thermal.train.fold_data import load_fold_data
    from thermal.train.sfan_runner import _load_base, base_spec_of, prepare_with_sensors

    run_dir = RUNS / primary
    if not run_complete(run_dir, warn=True):
        raise FileNotFoundError(f"{primary}: not finished (no done.json, or a failed run)")
    model, _, _ = _load_base(run_dir)
    spec = base_spec_of(run_dir)
    data = load_fold_data(spec.fold, spec.dg)
    stats = physical_scaling_stats()
    test = [p.pid for p in data.evals if p.split == "test"]
    if tuple(sorted(test)) != TEST_IDS:
        raise ValueError(f"{primary}: test profiles {test}, expected {TEST_IDS}")
    return model, spec, {p: prepare_with_sensors(data.raw[p], p, stats) for p in TEST_IDS}


@torch.no_grad()
def steady_t0_check(model: SFAN, primary: str, inputs: Mapping[int, ProfileInputs]) -> dict[str, Any] | None:
    """The steady rule applied at t = 0 through this script's path must reproduce the stored step-9a
    ``oracle-run-steady`` predictions (same rule, only the place where it is applied differs)."""
    stored = RUNS / primary.replace("__oracle__", "__oracle-run-steady__") / "preds.npz"
    if not stored.exists():
        return None
    diff, sse, n, linf = 0.0, 0.0, 0, 0.0
    with np.load(stored) as z:
        for pid, inp in inputs.items():
            phi, tc, ta = _t(inp.phi)[None], _t(inp.temps[:, 0])[None], _t(inp.temps[:, 1])[None]
            st = initial_state(model, "steady", phi[:, 0], tc[:, 0], ta[:, 0], _t(inp.y[0])[None])
            yh = model.forward_profiles(phi, tc, ta, None, init=st).y[0].double().numpy()
            diff = max(diff, float(np.abs(yh - z[f"test/p{pid:03d}/yhat"]).max()))
            e = decimate_mean(yh, FACTOR) - decimate_mean(inp.y, FACTOR)
            sse, n, linf = sse + float((e ** 2).sum()), n + e.size, max(linf, float(np.abs(e).max()))
    return {"max_abs_diff_vs_stored_k": diff, "mse_4t_025hz": sse / n, "linf_4t_025hz": linf}


def evaluate_run(primary: str, stride: int = 1, rules: Sequence[str] = RULES, batch: int = 512,
                 log=print) -> dict[str, Any]:
    """Every row (rules + free) of one seed: pooled / per-session metrics, horizon curves, stride-128 subset, sanity."""
    model, spec, inputs = load_run(primary)
    t0 = time.perf_counter()
    sess = {}
    for pid, inp in inputs.items():
        starts = pfndm_window_starts(inp.length, stride=stride)
        sess[pid] = evaluate_session(model, inp, starts, rules, batch)
        log(f"  [{primary}] p{pid:03d}: {starts.size} windows, {sess[pid]['runtime_s']['total']:.1f} s, "
            f"pass-through max |diff| {sess[pid]['passthrough_max_abs_k']:.2e} K")
    rows: dict[str, Any] = {}
    for row in ("free",) + tuple(rules):
        errs = {pid: s["errors"][row] for pid, s in sess.items()}
        sub = {pid: e.subset((e.starts - CTX) % HORIZON == 0) for pid, e in errs.items()}
        rows[row] = {"pooled": pooled_metrics(errs), "sessions": {str(pid): pooled_metrics({pid: e})
                                                                  for pid, e in errs.items()},
                     "horizon": horizon_curve(errs),
                     "stride128": pooled_metrics(sub) if stride == 1 else None}
    ff = [s["free_full"] for s in sess.values()]
    sanity = {"mse_4t": sum(f["sse_4t"] for f in ff) / sum(f["n_4t"] for f in ff),
              "linf_4t": max(f["linf_4t"] for f in ff),
              "mse_pm": sum(f["sse_pm"] for f in ff) / sum(f["n_pm"] for f in ff),
              "linf_pm": max(f["linf_pm"] for f in ff)}
    stored = RUNS / primary / "preds.npz"
    if stored.exists():
        with np.load(stored) as z:
            sanity["stored_preds_max_abs_diff_k"] = max(
                float(np.abs(z[f"test/p{pid:03d}/yhat"] - s["yhat"]).max()) for pid, s in sess.items())
    Pi = model.dyn.pi().detach()
    diag = {"pi_singular_values": torch.linalg.svdvals(Pi).tolist(), "oracle_ridge": float(model.cfg.oracle_ridge),
            "steady_t0": steady_t0_check(model, primary, inputs)}
    return {"run": primary, "seed": int(spec.seed), "rows": rows, "sanity_free_run_full_session": sanity,
            "diagnostics": diag,
            "passthrough_max_abs_k": max(s["passthrough_max_abs_k"] for s in sess.values()),
            "n_windows": {str(pid): int(s["errors"]["free"].n_windows) for pid, s in sess.items()},
            "runtime_s": {"total": time.perf_counter() - t0,
                          "sessions": {str(pid): s["runtime_s"] for pid, s in sess.items()}}}


# ----------------------------------------------------------------------------------------------
# aggregation, report, figure
# ----------------------------------------------------------------------------------------------
METRICS = ("mse_4t", "mse_pm", "linf_4t", "linf_pm")


def mean_std(values: Sequence[float]) -> list[float]:
    v = np.asarray(values, dtype=np.float64)
    return [float(v.mean()), float(v.std())]                 # ddof 0 (the step-9a convention)


def aggregate(per_seed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Seed mean ± std (ddof 0) of every metric, pooled and per session, the stride-128 subset and the horizon curves."""
    out: dict[str, Any] = {}
    rows = per_seed[0]["rows"].keys()
    for row in rows:
        r = {"pooled": {m: mean_std([s["rows"][row]["pooled"][m] for s in per_seed]) for m in METRICS},
             "sessions": {pid: {m: mean_std([s["rows"][row]["sessions"][pid][m] for s in per_seed]) for m in METRICS}
                          for pid in per_seed[0]["rows"][row]["sessions"]}}
        if per_seed[0]["rows"][row].get("stride128"):
            r["stride128"] = {m: mean_std([s["rows"][row]["stride128"][m] for s in per_seed]) for m in METRICS}
        for key in ("mse_4t", "mse_pm"):
            curves = np.array([s["rows"][row]["horizon"][key] for s in per_seed])
            r[f"horizon_{key}"] = {"mean": curves.mean(0).tolist(), "std": curves.std(0).tolist()}
        out[row] = r
    out["sanity_free_run_full_session"] = {m: mean_std([s["sanity_free_run_full_session"][m] for s in per_seed])
                                           for m in METRICS}
    return out


def _f(v: Sequence[float], nd: int = 2) -> str:
    return f"{v[0]:.{nd}f} ± {v[1]:.{nd}f}"


def render_md(res: Mapping[str, Any]) -> str:
    agg, seeds = res["summary"], res["per_seed"]
    rows = [r for r in ROWS if r in agg]
    win = res["protocol"]["n_windows"]
    L = []
    L += ["# Step 9c — fold B' under the pfNDM evaluation protocol (evaluation only)", "",
          f"Generated by `scripts/09_pfndm_protocol.py` ({res['date']}). Models: the three V1 headline runs "
          "`sfan__v3d-v1__B_prime__oracle__dg-slew1__s{0,1,2}` (no training, no weight change). Primary source: "
          f"{PFNDM['source']}; the code was read, never executed. Plan §28; audit addendum.", "",
          "## 1. Protocol (as read from the pfNDM code)", "",
          "* **Grid**: profile-aligned 0.25-Hz blocks, block i = 2-Hz samples 8i … 8i+7 (incomplete last block "
          "dropped); labels and our 2-Hz predictions are block-averaged on the same grid.",
          f"* **Windows**: pfNDM `arr2seq` + `loader`, stride {res['protocol']['stride_blocks']} block "
          f"({res['protocol']['stride_blocks'] * 8} samples): context = 16 blocks (64 s) of measured temperatures, "
          "then 128 scored blocks (512 s) rolled out with the actual inputs. Window count = L − 144 per profile "
          f"(`range(L − seqlen)`; pfNDM's partial last block is never scored): 65 → {win['65']}, 72 → {win['72']} "
          f"windows ({win['65'] + win['72']} in total, {res['protocol']['n_values_4t']:,} scored values).",
          "* **Our re-initialisation**: before 2-Hz step 8j of every window (j = first scored block) from the four "
          "block-mean measured temperatures of block j − 1 (what pfNDM's f0 sees last); operating point and boundary "
          "temperature of every rule = the first step of the window. The model then runs 1024 steps at 2 Hz.",
          "* **Metric**: `nn.MSELoss` semantics — MSE pooled over all windows of both sessions × 128 horizons × 4 "
          "targets (K²), i.e. the mean over horizons 4 s … 512 s; L∞ = max |error| over windows, horizons and targets "
          "(the paper's \"maximum error\"; not in the released code). Seeds: mean ± std (ddof 0) over 3 seeds; pfNDM: "
          "mean of 5 seeds.", "",
          "Rules (declared in the brief before any number was seen, except `minchange` and `steady_exact`, added after "
          "the first three were evaluated): **steady** = running start with every state steady (loss states at the "
          "steady state of the window-start operating point, boundary states min-norm fitted to the four measured "
          "temperatures, correction low-pass at its steady value; plan §26/§27 'oracle-run-steady'), declared as the "
          "protocol-matched rule; **lsq** = the declared t = 0 rule (zero loss states and correction) re-applied in "
          "every window; **history** = the model runs continuously from t = 0 and at every window start keeps its own "
          "loss states / correction / pending inputs and refits the boundary states around T_b to the four measured "
          "temperatures; **minchange** = as history, but the boundary states move only by the minimum-norm correction "
          "of the output mismatch (keeps the model's own heat distribution; an observer-like reset); **steady_exact** "
          "= the steady rule with an exact fit (ridge 1e-9; diagnostic); **free** = the headline free run (lsq at "
          "t = 0, no re-initialisation) scored on the same windows × horizons.", "",
          "## 2. Sanity check: the headline free run on this grid", "",
          "Full-session free run (lsq at t = 0), 0.25-Hz block means, 4-target pooled over both sessions — must equal "
          f"{SANITY_REF['source']}: {SANITY_REF['mse_4t'][0]} ± {SANITY_REF['mse_4t'][1]} K² / "
          f"{SANITY_REF['linf_4t'][0]} ± {SANITY_REF['linf_4t'][1]} K.", "",
          "| seed | 4-target MSE [K²] | 4-target L∞ [K] | pm MSE [K²] | pm L∞ [K] | max \\|ŷ − stored ŷ\\| [K] | "
          "pass-through max \\|Δ\\| [K] |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for s in seeds:
        sa = s["sanity_free_run_full_session"]
        L.append(f"| s{s['seed']} | {sa['mse_4t']:.3f} | {sa['linf_4t']:.2f} | {sa['mse_pm']:.3f} | {sa['linf_pm']:.2f} "
                 f"| {sa.get('stored_preds_max_abs_diff_k', float('nan')):.1e} | {s['passthrough_max_abs_k']:.1e} |")
    sa = agg["sanity_free_run_full_session"]
    L += [f"| mean ± std | {_f(sa['mse_4t'], 3)} | {_f(sa['linf_4t'])} | {_f(sa['mse_pm'], 3)} | {_f(sa['linf_pm'])} "
          "| | |", "",
          f"Reproduced: **{'yes' if res['sanity']['reproduced'] else 'NO'}** (to the printed precision). "
          "Pass-through = windows started "
          "from the continuous run's own unmodified state (every 16th window) reproduce the continuous predictions "
          "(float32 scan-chunk rounding only): the window indexing and the state extraction are exact.", "",
          "Steady rule applied at t = 0 through this script's path vs the stored step-9a `oracle-run-steady` predictions "
          "(same rule, only the place where it is applied differs): max |Δŷ| "
          + ", ".join(f"s{s['seed']} {s['diagnostics']['steady_t0']['max_abs_diff_vs_stored_k']:.1e} K"
                      for s in seeds if s["diagnostics"].get("steady_t0"))
          + "; 0.25-Hz 4-target MSE / L∞ "
          + ", ".join(f"{s['diagnostics']['steady_t0']['mse_4t_025hz']:.3f} / "
                      f"{s['diagnostics']['steady_t0']['linf_4t_025hz']:.2f}" for s in seeds
                      if s["diagnostics"].get("steady_t0")) + " (plan §27: 0.80 / 4.69).", "",
          "Boundary readout Π (4 outputs × 8 boundary poles) singular values per seed: "
          + "; ".join(f"s{s['seed']} " + ", ".join(f"{v:.3f}" for v in s["diagnostics"]["pi_singular_values"])
                      for s in seeds)
          + f" (ridge of the min-norm fit {seeds[0]['diagnostics']['oracle_ridge']:g}).", "",
          "## 3. Results (pooled over both test sessions; mean ± std over 3 seeds)", "",
          "| row | 4-target MSE [K²] | pm MSE [K²] | 4-target L∞ [K] | pm L∞ [K] |",
          "| --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        p = agg[r]["pooled"]
        lab = f"**{ROW_LABEL[r]}**" if r == "steady" else ROW_LABEL[r]
        L.append(f"| {lab} | {_f(p['mse_4t'], 3)} | {_f(p['mse_pm'], 3)} | {_f(p['linf_4t'])} | {_f(p['linf_pm'])} |")
    L += [f"| pfNDM (published, {PFNDM['n_seeds']} seeds, {PFNDM['params']} params, torque input) | {PFNDM['mse_k2']} "
          f"(printed variance {PFNDM['mse_variance_printed']}) | – | {PFNDM['linf_k']} | – |",
          f"| headline: full-session free run (lsq), not windowed (§2) | {_f(sa['mse_4t'], 3)} | {_f(sa['mse_pm'], 3)} | "
          f"{_f(sa['linf_4t'])} | {_f(sa['linf_pm'])} |", ""]
    L += ["### Per session", "", "| row | session | windows | 4-target MSE [K²] | pm MSE [K²] | 4-target L∞ [K] | pm L∞ [K] |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        for pid, v in agg[r]["sessions"].items():
            L.append(f"| {r} | {pid} | {win[pid]} | {_f(v['mse_4t'], 3)} | {_f(v['mse_pm'], 3)} | {_f(v['linf_4t'])} | "
                     f"{_f(v['linf_pm'])} |")
    L += ["", "### Per seed", "", "| row | seed | 4-target MSE [K²] | pm MSE [K²] | 4-target L∞ [K] | pm L∞ [K] | "
          "4-target worst (session, first scored block, horizon, target) |", "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in rows:
        for s in seeds:
            p = s["rows"][r]["pooled"]
            w = p["worst_4t"]
            L.append(f"| {r} | s{s['seed']} | {p['mse_4t']:.3f} | {p['mse_pm']:.3f} | {p['linf_4t']:.2f} | "
                     f"{p['linf_pm']:.2f} | {w['session']}, j = {w['first_scored_block']}, h = {w['horizon_blocks']}, "
                     f"{w['target']} |")
    L += ["", "## 4. MSE per horizon (4-target, pooled over windows and targets; mean ± std over 3 seeds)", "",
          "| horizon h [blocks] | time after re-init | " + " | ".join(rows) + " |",
          "| ---: | ---: | " + " | ".join(["---:"] * len(rows)) + " |"]
    for h in HORIZONS_REPORTED:
        t = h * BLOCK_S
        ts = f"{t:.0f} s" if t < 120 else f"{t / 60:.1f} min"
        L.append(f"| {h} | {ts} | " + " | ".join(
            f"{agg[r]['horizon_mse_4t']['mean'][h - 1]:.3f} ± {agg[r]['horizon_mse_4t']['std'][h - 1]:.3f}" for r in rows)
            + " |")
    L.append("| mean over h | | " + " | ".join(f"{agg[r]['pooled']['mse_4t'][0]:.3f}" for r in rows) + " |")
    L += ["", "![MSE per horizon](figures/step9c/horizon_mse.png)", ""]
    if all("stride128" in agg[r] for r in rows):
        L += ["### Sensitivity: non-overlapping windows (re-initialised every 128 blocks, the paper's edge-end text "
              "\"repeated after the estimation length is reached\"; the code uses stride 1)", "",
              "| row | 4-target MSE [K²] | pm MSE [K²] | 4-target L∞ [K] | pm L∞ [K] |", "| --- | ---: | ---: | ---: | ---: |"]
        for r in rows:
            p = agg[r]["stride128"]
            L.append(f"| {r} | {_f(p['mse_4t'], 3)} | {_f(p['mse_pm'], 3)} | {_f(p['linf_4t'])} | {_f(p['linf_pm'])} |")
        L.append("")
    L += ["## 5. What it means", ""] + res["interpretation"] + ["", "## 6. What was NOT done", ""] + res["not_done"]
    L += ["", f"Runtime: {res['runtime_s']['total']:.0f} s for {len(seeds)} seeds (stride "
          f"{res['protocol']['stride_blocks']} block, {res['threads']} torch threads, batches of {res['batch']} windows "
          "as independent lanes)."]
    return "\n".join(L) + "\n"


def figure(res: Mapping[str, Any], path: Path) -> None:
    """MSE vs horizon (log scale): steady rule, one line per seed; the free run and the min-change reset (seed means)
    for reference; pfNDM's 0.903 (a mean over horizons) as a horizontal reference line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = res["per_seed"]
    t = np.arange(1, HORIZON + 1) * BLOCK_S / 60
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for s, c in zip(seeds, ("#2a78d6", "#eb6834", "#1baf7a")):
        ax.plot(t, s["rows"]["steady"]["horizon"]["mse_4t"], color=c, lw=2,
                label=f"steady re-init, seed {s['seed']} (mean over h {s['rows']['steady']['pooled']['mse_4t']:.2f})")
    for row, c, ls in (("minchange", "#6250d6", "-."), ("free", "#7a7974", "-")):
        if row in seeds[0]["rows"]:
            cur = np.array([s["rows"][row]["horizon"]["mse_4t"] for s in seeds]).mean(0)
            m = float(np.mean([s["rows"][row]["pooled"]["mse_4t"] for s in seeds]))
            name = {"minchange": "min-change reset", "free": "free run, no re-init"}[row]
            ax.plot(t, cur, color=c, lw=1.5, ls=ls, label=f"{name}, mean of seeds (mean over h {m:.2f})")
    ax.axhline(PFNDM["mse_k2"], color="#0b0b0b", lw=1.2, ls="--")
    ax.text(t[-1], PFNDM["mse_k2"] * 1.06, "pfNDM, mean over horizons (0.903 K²)", ha="right", va="bottom",
            fontsize=8, color="#0b0b0b")
    ax.set_yscale("log")
    ax.set_xlabel("time after re-initialisation [min] (horizon h × 4 s, h = 1 … 128)")
    ax.set_ylabel("4-target MSE at horizon h [K²] (log scale)")
    ax.set_xlim(0, t[-1])
    ax.grid(alpha=0.25, lw=0.6, which="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7.2, frameon=False, loc="lower right")
    ax.set_title("Fold B' (test 65, 72) under the pfNDM window protocol (stride 1 block, 0.25-Hz block means)",
                 fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def interpretation(agg: Mapping[str, Any], per_seed: Sequence[Mapping[str, Any]]) -> list[str]:
    """Plain statements built from the numbers (directions both ways)."""
    p = {r: agg[r]["pooled"] for r in ROWS if r in agg}
    cur = {r: agg[r]["horizon_mse_4t"]["mean"] for r in ROWS if r in agg}
    cpm = {r: agg[r]["horizon_mse_pm"]["mean"] for r in ROWS if r in agg}
    sa = agg["sanity_free_run_full_session"]
    fr = p["free"]
    fixed = [r for r in ("steady", "lsq", "history", "minchange") if r in p]
    best = min(fixed, key=lambda r: p[r]["mse_4t"][0])
    beats = [r for r in fixed if p[r]["mse_4t"][0] < fr["mse_4t"][0]]
    sv = np.array([s["diagnostics"]["pi_singular_values"] for s in per_seed])
    ridge = per_seed[0]["diagnostics"]["oracle_ridge"]
    t0 = [s["diagnostics"]["steady_t0"] for s in per_seed]
    pm = lambda r, k: f"{p[r][k][0]:.2f} ± {p[r][k][1]:.2f}"  # noqa: E731
    out = [
        f"* **Re-initialising our model from the measured temperatures in every window makes it worse, not better.** "
        f"Steady rule (the rule declared for the protocol-matched evaluation): {pm('steady', 'mse_4t')} K² / "
        f"{pm('steady', 'linf_4t')} K (4-target; pm {pm('steady', 'mse_pm')} K² / {pm('steady', 'linf_pm')} K). The "
        f"free run scored on exactly the same windows × horizons × targets (no re-initialisation; measured "
        f"temperatures used only at t = 0): {fr['mse_4t'][0]:.3f} ± {fr['mse_4t'][1]:.3f} K² / {pm('free', 'linf_4t')} K. "
        f"pfNDM: {PFNDM['mse_k2']} K² / {PFNDM['linf_k']} K. "
        + (f"No fixed reset beats the free run on the 4-target MSE (best: {best}, {pm(best, 'mse_4t')} K² / "
           f"{pm(best, 'linf_4t')} K)." if not beats else
           f"Fixed resets below the free run on the 4-target MSE: {', '.join(beats)}."),
        f"* **Mechanism.** The model carries 48 loss states, 8 boundary states and the correction low-pass; four "
        f"block-mean temperatures pin at most four directions. The boundary readout Π (4 × 8, rows on the simplex) has "
        f"singular values {', '.join(f'{v:.3f}' for v in sv.mean(0))} (seed means) against the fit's ridge "
        f"{ridge:g}: two output directions are weak, so the min-norm fit leaves a residual in them (largest on the "
        f"stator winding), and fitting them exactly needs large, opposite boundary-state deviations that unwind with "
        f"the fast poles (exact fit, ridge {EXACT_RIDGE:g}: {pm('steady_exact', 'mse_4t')} K² / "
        f"{pm('steady_exact', 'linf_4t')} K). The steady rule also assumes that every loss state equals the "
        f"instantaneous loss of the window-start operating point; inside a drive cycle the slow loss states (up to "
        f"40 min) hold a filtered history that differs from it, so its error grows with the horizon (pm MSE "
        f"{cpm['steady'][0]:.2f} K² at 4 s, {cpm['steady'][31]:.2f} at 128 s, {cpm['steady'][-1]:.2f} at 512 s). "
        f"Applied at t = 0 through this script the same rule reproduces the stored step-9a 'oracle-run-steady' "
        f"predictions (max |Δ| {max(x['max_abs_diff_vs_stored_k'] for x in t0):.1e} K; 0.25-Hz 4-target "
        f"{np.mean([x['mse_4t_025hz'] for x in t0]):.2f} K² / {np.mean([x['linf_4t_025hz'] for x in t0]):.2f} K, as "
        "plan §27): the rule is unchanged, only where it is applied differs.",
    ]
    if "lsq" in p:
        out.append(
            f"* **lsq re-initialisation is the wrong rule for a running motor: {pm('lsq', 'mse_4t')} K² / "
            f"{pm('lsq', 'linf_4t')} K.** It sets the loss states and the correction low-pass to zero (a motor at rest "
            "with no heat history) and fits only the boundary states; in a running window the loss states then charge "
            f"up with 30 s … 40 min time constants and the outputs drift away (MSE {cur['lsq'][0]:.2f} K² at 4 s, "
            f"{cur['lsq'][15]:.1f} at 64 s, {cur['lsq'][-1]:.1f} at 512 s). The audit's 12.1 K² / 16.3 K (re-seeding "
            "every 512 s at 2 Hz) is the same mechanism under a different windowing.")
    if "history" in p:
        out.append(
            f"* **Input history, boundary states refitted around T_b (the brief's formula): {pm('history', 'mse_4t')} "
            f"K² / {pm('history', 'linf_4t')} K.** Keeping the model's own loss states and correction removes the "
            f"steady-state error (4 s: {cur['history'][0]:.2f} K²), but re-centring every boundary state on T_b discards "
            f"the model's own distribution of heat over the boundary poles; the fast poles unwind it within a minute "
            f"(peak {max(cur['history']):.2f} K² at {(int(np.argmax(cur['history'])) + 1) * BLOCK_S:.0f} s).")
    if "minchange" in p:
        out.append(
            f"* **Input history, min-change boundary correction (observer-like reset; the best fixed reset): "
            f"{pm('minchange', 'mse_4t')} K² / {pm('minchange', 'linf_4t')} K** (pm {pm('minchange', 'mse_pm')} K² vs "
            f"free {pm('free', 'mse_pm')} K²). It keeps the running state and moves b only by the min-norm correction: "
            f"{cur['minchange'][0]:.2f} K² at 4 s, a transient of {max(cur['minchange']):.2f} K² around "
            f"{(int(np.argmax(cur['minchange'])) + 1) * BLOCK_S:.0f} s (the weak directions of Π), "
            f"{cur['minchange'][-1]:.2f} K² at 512 s. The measured temperatures do carry information (its pm MSE is "
            "below the free run's) that a filtered or learned reset could exploit; none is evaluated here (it would be "
            "new design on the test sessions).")
    out += [
        f"* **Direction of the protocol difference.** pfNDM's protocol hands the model the measured temperatures of "
        f"the 64 s before every 512-s window and its f0 is trained for exactly this reset: on information it favours "
        f"them, and 0.903 K² is a measurement-anchored 4 s … 512 s forecast error, not a sensorless run (a deployed "
        f"virtual sensor has no rotor measurement). For our model that information is not exploitable by a fixed "
        f"reset, so the number of ours that belongs beside 0.903 on their scoring set is the free run on their "
        f"windows, {fr['mse_4t'][0]:.3f} ± {fr['mse_4t'][1]:.3f} K² / {pm('free', 'linf_4t')} K: it uses the measured "
        f"temperatures only at t = 0 but the input history since t = 0 (pfNDM: the window's inputs only) — a "
        f"different, not a strictly smaller, information set. The full-session headline is "
        f"{sa['mse_4t'][0]:.3f} ± {sa['mse_4t'][1]:.3f} K² / {sa['linf_4t'][0]:.2f} ± {sa['linf_4t'][1]:.2f} K (the "
        "window set weights the session ends less).",
        "* **Other differences.** pfNDM uses the bench torque as an input (excluded by our convention; favours them) "
        "and a learned initial-state network (favours them); it averages its inputs to 0.25 Hz while our model sees "
        "the 2-Hz inputs (favours us).",
        "* **Decision (plan §28).** The headline stays the full-session free run (0.773 K² / 4.69 K, lsq at t = 0); the "
        "protocol-matched numbers are reported beside it as the direction of the protocol difference, not as a new "
        "claim.",
    ]
    return out


NOT_DONE = [
    "* No torque input: pfNDM's 10 inputs include the bench torque (Table I); our model keeps the 7 ECU signals of "
    "plan §3 (favours them).",
    "* Our inputs stay at 2 Hz; only predictions and labels are block-averaged (pfNDM averages inputs too; favours us).",
    "* No retraining on windows: pfNDM trains on 30,000 random 144-block windows with Smooth-L1 + 0.1 × state-"
    "smoothness loss (Adan, early stopping on 58); our models are the unchanged V1 headline runs (trained on full "
    "sessions).",
    "* No learned f0 and no filtered (Kalman-type) reset: our re-initialisations are fixed rules using only the last "
    "context block's four block-mean temperatures (pfNDM's f0 sees all 16 blocks and is trained for this reset). "
    "Designing such a reset on these test sessions would be new design on test data; not done.",
    "* Only 3 seeds and 2 test sessions (pfNDM: 5 seeds); no session bootstrap here (2 sessions: see step9a_tables "
    "§8).",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=list(DEFAULT_RUNS), help="primary B' run folders (one per seed)")
    ap.add_argument("--stride", type=int, default=1, help="window stride in blocks (pfNDM: 1)")
    ap.add_argument("--rules", nargs="*", default=list(RULES), choices=list(RULES))
    ap.add_argument("--batch", type=int, default=512, help="windows per forward pass (independent lanes)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    per_seed = []
    for r in args.runs:
        print(f"[{r}]", flush=True)
        per_seed.append(evaluate_run(r, args.stride, args.rules, args.batch, log=lambda m: print(m, flush=True)))
    agg = aggregate(per_seed)
    sa = agg["sanity_free_run_full_session"]
    ok = (round(sa["mse_4t"][0], 3) == SANITY_REF["mse_4t"][0] and round(sa["mse_4t"][1], 3) == SANITY_REF["mse_4t"][1]
          and round(sa["linf_4t"][0], 2) == SANITY_REF["linf_4t"][0]
          and round(sa["linf_4t"][1], 2) == SANITY_REF["linf_4t"][1])
    print(f"sanity (full-session free run, 0.25 Hz, 4-target): MSE {_f(sa['mse_4t'], 3)} K² (ref "
          f"{SANITY_REF['mse_4t'][0]} ± {SANITY_REF['mse_4t'][1]}), L-inf {_f(sa['linf_4t'])} K (ref "
          f"{SANITY_REF['linf_4t'][0]} ± {SANITY_REF['linf_4t'][1]}) -> {'reproduced' if ok else 'MISMATCH'}")
    for row in agg:
        if row in ROWS:
            p = agg[row]["pooled"]
            print(f"{row:8s} MSE 4t {_f(p['mse_4t'], 3)}  pm {_f(p['mse_pm'], 3)}  L-inf 4t {_f(p['linf_4t'])}  "
                  f"pm {_f(p['linf_pm'])}")
    n_win = per_seed[0]["n_windows"]
    res = {"date": time.strftime("%Y-%m-%d"),
           "protocol": {"factor": FACTOR, "context_blocks": CTX, "horizon_blocks": HORIZON, "block_s": BLOCK_S,
                        "stride_blocks": args.stride, "n_windows": n_win,
                        "n_values_4t": sum(n_win.values()) * HORIZON * 4,
                        "init_anchor": "block mean of the four measured temperatures of block j - 1, state before "
                                       "2-Hz step 8j; operating point / T_b at step 8j",
                        "metric": "nn.MSELoss over windows x 128 horizons x 4 targets (K^2), L-inf max over all",
                        "std": "ddof 0 over seeds", "rules": {r: ROW_LABEL[r] for r in ROWS}},
           "pfndm": PFNDM, "sanity": {"reference": SANITY_REF, "reproduced": ok}, "summary": agg, "per_seed": per_seed,
           "horizons_reported": list(HORIZONS_REPORTED), "threads": args.threads, "batch": args.batch,
           "runtime_s": {"total": time.perf_counter() - t0}}
    res["interpretation"] = interpretation(agg, per_seed)
    res["not_done"] = NOT_DONE
    out = Path(args.out)
    out.with_suffix(".json").write_text(json.dumps(_jsonable(res), indent=1) + "\n", encoding="utf-8")
    figure(res, FIG / "horizon_mse.png")
    out.with_suffix(".md").write_text(render_md(res), encoding="utf-8")
    print(f"wrote {out.with_suffix('.json')}, {out.with_suffix('.md')}, {FIG / 'horizon_mse.png'} "
          f"({res['runtime_s']['total']:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
