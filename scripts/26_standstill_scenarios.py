#!/usr/bin/env python
"""Step 26: a scenario study of the standstill conditions that the data do not hold, on fold C.

    python -I -B scripts/26_standstill_scenarios.py [--device {cpu,cuda}]
    python -I -B scripts/26_standstill_scenarios.py --dry-run [--device {cpu,cuda}]

A sensitivity analysis on models: its "true" machine is a model under a stated assumption, never a measurement. It
trains nothing, tunes nothing and selects nothing, and it claims no accuracy for any condition outside the data.
Records: ``reports/step26_standstill_scenarios.json`` and ``.md`` (an existing record is never overwritten: the run is
refused before anything is loaded).

SESSIONS. The training and validation sessions of fold C only (``splits.json``, through ``24_lptn_ekf.pb_roles``,
which checks fold C's test sessions against the specification). ``refuse_test_sessions`` raises before any profile is read when a
test identifier of fold C is among the sessions to load, and every profile is read one key at a time through the
guarded loader of step 24 (``24_lptn_ekf.GuardedCache``, which refuses the test sessions of fold C as a second guard
and de-glitches the boundary temperatures as the headline runs, slew limiter 1 K per 0.5-s step, window 5). No label
of a test session is read.

KEY-OFF INSTANTS (``keyoff_instants``), two per session, samples of the first 10 minutes left out: (H) the sample of
the highest measured rotor temperature, (D) the sample of the largest measured winding minus rotor temperature. The
stored state at an instant is the state of the continuous run of the model from the lsq start
(``saved_state.continuous_run`` with ``oracle-lsq``, then ``saved_state.state_at``).

PART A (the three headline models ``reports/runs/sfan__v3d-rpos__C__oracle__dg-slew1__s{0,1,2}``). Scenario truth:
the estimator's own standstill computation on a clock slowed by the factor c (the stored state advanced over T / c
steps), which slows every pole and the correction filter by c and, with them, the refresh of the frozen corrections
and the one-step entry of the pending inputs. Product rule: the stored state advanced over T. Conservative rule: the
stored state advanced over T / 8. Every advance is ``saved_state.hold_idle`` with boundary mode ``keyoff`` (idle
inputs, coolant and ambient held at their key-off values; 30-s sub-holds). Error = estimate minus scenario truth, for
the rotor and for the worst of the four targets, on the grid c in {1, 2, 3, 4, 8}, T in {5, 15, 30, 60, 120, 240,
480, 720} min; T in steps is divisible by every c and by 8 on this grid (checked by ``hold_steps``).

PART B (the three ``pb4`` networks of fold C, ``reports/runs/step24/pb/lptn__pb4__C__s{0,1,2}``; estimator seed s is
compared with network seed s only). Scenario machine: the network at standstill (speed zero, zero currents and
voltages, so zero losses), started at the four measured temperatures of the key-off instant, coolant and ambient held
at their key-off values, every conductance from a node to the coolant multiplied by kappa (``kappa_system``; the
conductances between nodes and to the ambient unchanged), kappa in {1, 0.3, 0.1, 0}, over 120 min. Reported: the net
rotor rise (peak of the network's rotor temperature above its key-off value and its time) over all instants and over
the instants whose measured rotor temperature at key-off is above both the coolant and the ambient; and at T in {5,
10, 15, 20, 30, 60, 120} min the product rule's rotor estimate minus the network's rotor temperature: e(0), e(T) and
e(T) - e(0).

CHECK OF THE SCENARIO MACHINE (``check_events``). On the standstills of at least 10 min (``saved_state.
find_standstills``) of the same sessions, the network at kappa = 1 started at the measured temperatures of the first
standstill sample and driven with the measured inputs and boundary temperatures, against the measured rotor
temperature: per event its mean absolute error; per seed the mean over the events (every event counts once); the
gate is the mean over the three seeds, at most 2.0 K. The sample-pooled value is recorded beside it (not the gate).
The estimator's own hold over the same standstills (``keyoff`` mode) is printed beside it on the 30-s grid of the
sub-holds. When the gate fails, part B is written under the key ``part_b_not_to_be_used``.

``--dry-run`` lists the model and network folders (found or missing), the session identifiers by role and the
numbers of key-off instants and standstills (reading the profiles of the training and validation sessions), and
computes no scenario number. ``--device`` (default cpu) is the device of the networks.

Reused: ``thermal.eval.saved_state`` (``continuous_run``, ``state_at``, ``hold_idle``, ``inputs_tensors``,
``find_standstills``), ``SFAN.output_of_state``, ``thermal.models.lptn`` (``LPTN.system``, ``measured_start``,
``step_matrices``, ``rollout``, ``make_batch``, ``pb_session``) and from ``scripts/24_lptn_ekf.py`` (loaded with
importlib) ``Paths``, ``default_paths``, ``GuardedCache``, ``pb_roles``, ``PB_TEST``, ``load_model``, ``run_problem``,
``setup_torch``, ``cycle_stats``, ``pooled``, ``git_head``. The loading of the headline checkpoints repeats the few
lines of ``15_saved_state.load_model`` (the loader that ``25_headline_restart.py`` drives) with the checks of
``25_headline_restart.check_one``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from thermal.data.features import physical_scaling_stats  # noqa: E402
from thermal.data.load import COLUMNS  # noqa: E402
from thermal.eval import saved_state as ss  # noqa: E402
from thermal.models import lptn  # noqa: E402
from thermal.train.fold_data import DeglitchSpec  # noqa: E402


def _load_script(name: str, filename: str):
    """A numbered script of this repository as a module (its ``main`` is not run)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S24 = _load_script("step26_standstill_s24", "24_lptn_ekf.py")

# ----------------------------------------------------------------------------------------------
# names and grids (fixed before any number)
# ----------------------------------------------------------------------------------------------
PLAN = "73.1"
STEM = "step26_standstill_scenarios"
FOLD = "C"
SEEDS: tuple[int, ...] = (0, 1, 2)
VARIANT = "v3d-rpos"
HEADLINE: tuple[str, ...] = tuple(f"sfan__v3d-rpos__C__oracle__dg-slew1__s{s}" for s in SEEDS)
NETWORK = "pb4"
DG = DeglitchSpec("slew", 5, 1.0)
INIT = "oracle-lsq"                          # the lsq start of the continuous run
TS: float = ss.TS_S
DTYPE = torch.float32                        # the headline checkpoints are evaluated in float32 (15_saved_state)
# CHOICE: the thread count of 15_saved_state (4); the brief names no thread option.
THREADS = 4
SKIP_MIN = 10.0
KINDS: tuple[str, ...] = ("H", "D")
C_GRID: tuple[int, ...] = (1, 2, 3, 4, 8)
T_GRID_A_MIN: tuple[int, ...] = (5, 15, 30, 60, 120, 240, 480, 720)
K_CONS = 8
RULES_A: tuple[str, ...] = ("product", "conservative")
QUANTITIES_A: tuple[str, ...] = ("rotor", "worst4")
KAPPA_GRID: tuple[float, ...] = (1.0, 0.3, 0.1, 0.0)
T_GRID_B_MIN: tuple[int, ...] = (5, 10, 15, 20, 30, 60, 120)
HORIZON_B_MIN = 120
GATE_MAE_K = 2.0
ROTOR = 0                                    # rotor row of the estimator outputs (pm, sw, st, sy)
MEASURED_COLUMNS: tuple[str, ...] = ("pm", "stator_winding", "stator_tooth", "stator_yoke")
IDLE_ZERO: tuple[str, ...] = ("u_d", "u_q", "i_d", "i_q", "motor_speed", "torque")
SEED_PAIRING = "estimator seed s is compared with network seed s only (0 with 0, 1 with 1, 2 with 2), never crossed"
TRUTH_A = ("the estimator's own standstill computation on a clock slowed by the factor c (the stored state advanced "
           "over T / c steps), which slows every pole and the correction filter by c and, with them, the refresh of "
           "the frozen corrections and the one-step entry of the pending inputs")
ASSUMPTIONS: tuple[str, ...] = (
    "Part A: the scenario machine is the estimator's own model on a slower clock, so part A measures the cost of a "
    "wrong time scale and nothing else.",
    "Parts A and B: the coolant and ambient temperatures stay at their key-off values, which is not what a stopped "
    "loop does over hours.",
    "Part B: the network's couplings between the nodes were identified with the pump running and the machine mostly "
    "turning, its fit to driving is far coarser than the estimator's, and scaling the coolant conductances is a "
    "stand-in for a stopped loop, not a model of one.",
)
C_COL = {n: i for i, n in enumerate(COLUMNS)}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def out_json() -> Path:
    return REPO / "reports" / f"{STEM}.json"


def out_md() -> Path:
    return REPO / "reports" / f"{STEM}.md"


def estimator_dir(seed: int) -> Path:
    return REPO / "reports" / "runs" / HEADLINE[int(seed)]


def rel(p: Path | str) -> str:
    """``p`` relative to the repository root when it lies inside it (forward slashes)."""
    try:
        return Path(p).resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return Path(p).name


# ----------------------------------------------------------------------------------------------
# grids in steps
# ----------------------------------------------------------------------------------------------
def steps_of(minutes: float, ts: float = TS) -> int:
    """Number of steps of ``minutes`` (must be a whole number of steps)."""
    x = float(minutes) * 60.0 / ts
    n = int(round(x))
    if abs(x - n) > 1e-9:
        raise ValueError(f"{minutes} min is not a whole number of {ts}-s steps")
    return n


def hold_steps(t_min: float, factor: int, ts: float = TS) -> int:
    """round(T / (factor Ts)), required to be exact: T in steps divisible by ``factor`` (every grid pair)."""
    n = steps_of(t_min, ts)
    if n % int(factor) != 0:
        raise ValueError(f"T = {t_min} min = {n} steps is not divisible by {factor}")
    return n // int(factor)


def hold_lengths(t_grid_a: Sequence[float] = T_GRID_A_MIN, c_grid: Sequence[int] = C_GRID,
                 t_grid_b: Sequence[float] = T_GRID_B_MIN, k_cons: int = K_CONS) -> list[int]:
    """Every hold length (steps) that parts A and B read from one instant, ascending, 0 (the key-off state) first."""
    ns = {0}
    for t in t_grid_a:
        for f in tuple(c_grid) + (int(k_cons),):
            ns.add(hold_steps(t, f))
    for t in t_grid_b:
        ns.add(steps_of(t))
    return sorted(ns)


# Every pair of the fixed grids: T in steps divisible by c and by the conservative factor (raises at import otherwise).
hold_lengths()


# ----------------------------------------------------------------------------------------------
# sessions and key-off instants
# ----------------------------------------------------------------------------------------------
class TestSessionRefused(RuntimeError):
    """A test session of the fold is among the sessions to be loaded."""


def refuse_test_sessions(pids: Sequence[int], test_ids: Sequence[int]) -> None:
    """Raise before anything is loaded when a test identifier is among ``pids``."""
    bad = sorted({int(p) for p in pids} & {int(t) for t in test_ids})
    if bad:
        raise TestSessionRefused(f"test session(s) {bad} of fold {FOLD} among the sessions to load: refused")


def fold_sessions(roles: Mapping[str, Sequence[int]], test_ids: Sequence[int]) -> dict[str, tuple[int, ...]]:
    """The training and validation sessions of the fold ({'train': ..., 'val': ...}), after the test guard; the roles'
    own test list must be the expected one."""
    if {int(p) for p in roles.get("test", ())} != {int(t) for t in test_ids}:
        raise TestSessionRefused(f"fold {FOLD}: test sessions {sorted(roles.get('test', ()))} differ from "
                                 f"{sorted(test_ids)}")
    # CHOICE: the specification names the training and validation roles; the fold's hpo session (if any) is not used.
    out = {"train": tuple(sorted(int(p) for p in roles["train"])), "val": tuple(sorted(int(p) for p in roles["val"]))}
    refuse_test_sessions(out["train"] + out["val"], test_ids)
    return out


def keyoff_instants(rotor: np.ndarray, winding: np.ndarray, ts: float = TS, skip_min: float = SKIP_MIN
                    ) -> dict[str, int]:
    """{'H': sample of the highest rotor temperature, 'D': sample of the largest winding minus rotor temperature},
    samples with k * ts < skip_min left out (first occurrence on ties); {} when no sample is left."""
    r = np.asarray(rotor, dtype=np.float64).reshape(-1)
    w = np.asarray(winding, dtype=np.float64).reshape(-1)
    if r.shape != w.shape:
        raise ValueError("rotor and winding must have the same length")
    # CHOICE: "the first 10 minutes" = samples k with k * Ts < 600 s, i.e. k < 1200 at Ts = 0.5 s.
    k0 = steps_of(skip_min, ts)
    if r.size <= k0:
        return {}
    return {"H": k0 + int(np.argmax(r[k0:])), "D": k0 + int(np.argmax(w[k0:] - r[k0:]))}


# ----------------------------------------------------------------------------------------------
# the estimator: holds and part A
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def hold_ladder(model, state, stats, ns: Sequence[int], tc: float, ta: float,
                refresh: int = ss.REFRESH_STEPS) -> dict[int, Any]:
    """{n: ``hold_idle(model, state, stats, n, tc, ta, tc, ta, 'keyoff')``} for every n of ``ns``, computed by
    advancing one state over multiples of ``refresh`` and finishing each n with one hold of its remainder: the same
    sequence of ``hold_state`` calls as each direct call (constant boundary, sub-holds of ``refresh`` steps from the
    start), so the states are identical."""
    out: dict[int, Any] = {}
    base, pos = state, 0
    for n in sorted({int(x) for x in ns}):
        if n < 0:
            raise ValueError("negative hold length")
        q = (n // int(refresh)) * int(refresh)
        if q > pos:
            base = ss.hold_idle(model, base, stats, q - pos, tc, ta, tc, ta, "keyoff", refresh_steps=refresh)
            pos = q
        out[n] = ss.hold_idle(model, base, stats, n - q, tc, ta, tc, ta, "keyoff", refresh_steps=refresh)
    return out


@torch.no_grad()
def estimator_outputs(model, state, stats, ns: Sequence[int], tc: float, ta: float) -> dict[int, np.ndarray]:
    """{n: outputs [4] (float64, degC; ``SFAN.output_of_state``) of the state held n steps} (``hold_ladder``)."""
    held = hold_ladder(model, state, stats, ns, tc, ta)
    return {n: model.output_of_state(st)[0].double().cpu().numpy() for n, st in held.items()}


def part_a_errors(outputs: Mapping[int, np.ndarray], t_min: float, c: int, k_cons: int = K_CONS
                  ) -> dict[str, np.ndarray]:
    """Errors [4] (estimate minus scenario truth) of one instant at (c, T): the scenario truth is the state advanced
    over T / c steps (the estimator's own standstill computation on a clock slowed by c), the product rule advanced
    over T, the conservative rule over T / ``k_cons``."""
    truth = np.asarray(outputs[hold_steps(t_min, c)], dtype=np.float64)
    return {"product": np.asarray(outputs[hold_steps(t_min, 1)], dtype=np.float64) - truth,
            "conservative": np.asarray(outputs[hold_steps(t_min, k_cons)], dtype=np.float64) - truth}


def worst_of_four(e: np.ndarray) -> float:
    """The signed error of the target with the largest absolute error (first target on ties)."""
    # CHOICE: "the worst of the four targets" per instant = the target error of largest magnitude, sign kept; the
    # record keeps the four outputs of every hold, so any other reading can be recomputed from it.
    e = np.asarray(e, dtype=np.float64).reshape(-1)
    return float(e[int(np.argmax(np.abs(e)))])


def signed_stats(values: Sequence[float]) -> dict[str, Any]:
    """Mean, most negative and most positive of signed values (NaN when a value is not finite)."""
    v = np.asarray(list(values), dtype=np.float64)
    if v.size == 0:
        return {"n": 0, "mean": math.nan, "min": math.nan, "max": math.nan}
    if not np.isfinite(v).all():
        return {"n": int(v.size), "mean": math.nan, "min": math.nan, "max": math.nan,
                "n_nonfinite": int((~np.isfinite(v)).sum())}
    return {"n": int(v.size), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def mean_over_seeds(per_seed: Sequence[Mapping[str, Any]], keys: Sequence[str] = ("mean", "min", "max")
                    ) -> dict[str, float]:
    """Each statistic averaged over the seeds (NaN when one seed lacks it)."""
    out = {}
    for k in keys:
        vals = [float(s[k]) if s.get(k) is not None else math.nan for s in per_seed]
        out[k] = float(np.mean(vals)) if vals and all(math.isfinite(x) for x in vals) else math.nan
    return out


def part_a_summary(per_seed: Sequence[Sequence[Mapping[str, Any]]], ns: Sequence[int],
                   c_grid: Sequence[int] = C_GRID, t_grid: Sequence[float] = T_GRID_A_MIN) -> dict[str, Any]:
    """{rule: {kind: {quantity: {'c<c>': {'T<T>': {'per_seed': [stats], 'mean_over_seeds': {...}}}}}}} from the
    instants of every seed (each with 'kind' and 'outputs' [len(ns), 4])."""
    pos = {int(n): i for i, n in enumerate(ns)}
    errs: dict[tuple, list[list[float]]] = {}
    for s_rows in per_seed:
        acc: dict[tuple, list[float]] = {}
        for row in s_rows:
            o = np.asarray(row["outputs"], dtype=np.float64)
            outputs = {n: o[i] for n, i in pos.items()}
            for c in c_grid:
                for t in t_grid:
                    e = part_a_errors(outputs, t, c)
                    for rule in RULES_A:
                        acc.setdefault((rule, row["kind"], "rotor", c, t), []).append(float(e[rule][ROTOR]))
                        acc.setdefault((rule, row["kind"], "worst4", c, t), []).append(worst_of_four(e[rule]))
        for key in {(r, k, q, c, t) for r in RULES_A for k in KINDS for q in QUANTITIES_A for c in c_grid
                    for t in t_grid}:
            errs.setdefault(key, []).append(acc.get(key, []))
    out: dict[str, Any] = {}
    for (rule, kind, q, c, t), seeds in errs.items():
        stats = [signed_stats(v) for v in seeds]
        out.setdefault(rule, {}).setdefault(kind, {}).setdefault(q, {}).setdefault(f"c{c}", {})[f"T{t:g}"] = {
            "per_seed": stats, "mean_over_seeds": mean_over_seeds(stats)}
    return out


# ----------------------------------------------------------------------------------------------
# the network: kappa, standstill, the check
# ----------------------------------------------------------------------------------------------
def kappa_system(net: lptn.LPTN, nabs: torch.Tensor, tbnd: torch.Tensor, basis: torch.Tensor, kappa: float
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """A_t, b_t of ``LPTN.system`` with every node-to-coolant conductance g_ic multiplied by ``kappa`` (the pair and
    the node-to-ambient conductances unchanged): A - (kappa - 1) diag(g_c / C), b + (kappa - 1) (g_c / C) T_c."""
    if net.spec.boundaries[0] != "coolant":
        raise ValueError("the first boundary of the network must be the coolant")
    A, b, ccol = net.system(nabs, tbnd, basis, coolant_column=True)
    d = float(kappa) - 1.0
    return A - d * torch.diag_embed(ccol), b + d * ccol * tbnd[..., 0:1]


@torch.no_grad()
def network_rollout(net: lptn.LPTN, batch: lptn.Batch, kappa: float = 1.0) -> torch.Tensor:
    """Open-loop temperatures X [B, T, n] from the measured start, driven by the batch's inputs and boundary
    temperatures, coolant conductances times ``kappa`` (kappa = 1: ``LPTN.simulate(batch, 'measured')``)."""
    A, b = kappa_system(net, batch.nabs, batch.tbnd, batch.basis, kappa)
    Phi, Gamma = lptn.step_matrices(A, b, net.spec.ts_s)
    return lptn.rollout(Phi, Gamma, net.measured_start(batch.y[:, 0], batch.tbnd[:, 0]))


def idle_batch(temps: np.ndarray, tc: np.ndarray, ta: np.ndarray, device: str | torch.device = "cpu") -> lptn.Batch:
    """One-sample batch [B, 1] of standstill operating points through ``lptn.pb_session``: speed, currents, voltages
    and torque zero (so every loss basis function is zero), coolant / ambient ``tc`` / ``ta`` [B], the four measured
    temperatures ``temps`` [B, 4] (pm, winding, tooth, yoke) as the start."""
    temps = np.atleast_2d(np.asarray(temps, dtype=np.float64))
    tc, ta = np.atleast_1d(np.asarray(tc, dtype=np.float64)), np.atleast_1d(np.asarray(ta, dtype=np.float64))
    rows = np.zeros((temps.shape[0], len(COLUMNS)))
    for name in IDLE_ZERO:
        rows[:, C_COL[name]] = 0.0
    rows[:, C_COL["coolant"]], rows[:, C_COL["ambient"]] = tc, ta
    for j, name in enumerate(MEASURED_COLUMNS):
        rows[:, C_COL[name]] = temps[:, j]
    return lptn.make_batch([lptn.pb_session(rows[i:i + 1], i) for i in range(rows.shape[0])], device=device)


@torch.no_grad()
def standstill_network(net: lptn.LPTN, batch: lptn.Batch, kappa: float, n_steps: int) -> torch.Tensor:
    """X [B, n_steps + 1, n]: the network at the constant operating point of the one-sample ``batch``
    (``idle_batch``), coolant conductances times ``kappa``, from the measured start, over ``n_steps`` steps."""
    A, b = kappa_system(net, batch.nabs[:, 0], batch.tbnd[:, 0], batch.basis[:, 0], kappa)
    Phi, Gamma = lptn.step_matrices(A, b, net.spec.ts_s)
    B, n = Gamma.shape
    T = int(n_steps) + 1
    x0 = net.measured_start(batch.y[:, 0], batch.tbnd[:, 0])
    return lptn.rollout(Phi[:, None].expand(B, T, n, n), Gamma[:, None].expand(B, T, n), x0)


def net_rotor_rise(xm: np.ndarray, ts: float = TS) -> tuple[np.ndarray, np.ndarray]:
    """(peak of x(t) - x(0) [B] in K, time of the peak [B] in min; first occurrence) of rotor trajectories [B, T]."""
    xm = np.asarray(xm, dtype=np.float64)
    rise = xm - xm[:, :1]
    k = np.argmax(rise, axis=1)
    return rise[np.arange(xm.shape[0]), k], k * ts / 60.0


def event_stats(yhat: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """``24_lptn_ekf.cycle_stats`` of one event (rotor residual yhat - y)."""
    return S24.cycle_stats(np.asarray(y, dtype=np.float64), np.asarray(yhat, dtype=np.float64))


def gate_summary(per_seed_events: Sequence[Sequence[Mapping[str, float]]], gate_k: float = GATE_MAE_K
                 ) -> dict[str, Any]:
    """Per seed: the mean over the events of each event's own rotor MAE (every event once), the largest |e| over the
    events and the sample-pooled MAE (not the gate); the gate: mean over the seeds of the event-mean MAE <= gate_k."""
    per_seed = []
    for evs in per_seed_events:
        if not evs:
            per_seed.append({"n_events": 0, "event_mean_mae": math.nan, "max_abs": math.nan,
                             "pooled_mae_not_the_gate": math.nan})
            continue
        maes = [float(e["mae"]) for e in evs]
        pooled = S24.pooled(evs)
        per_seed.append({"n_events": len(evs), "event_mean_mae": float(np.mean(maes)) if all(
            math.isfinite(m) for m in maes) else math.nan, "max_abs": pooled["worst"],
            "pooled_mae_not_the_gate": pooled["mae"]})
    vals = [p["event_mean_mae"] for p in per_seed]
    value = float(np.mean(vals)) if vals and all(math.isfinite(v) for v in vals) else math.nan
    # CHOICE: a gate value that cannot be formed (no standstill, a non-finite error) counts as a failed gate.
    passed = bool(math.isfinite(value) and value <= gate_k)
    pooled_vals = [p["pooled_mae_not_the_gate"] for p in per_seed]
    return {"per_seed": per_seed, "gate_value_k": value, "gate_threshold_k": float(gate_k), "passed": passed,
            "rule": "per seed the mean over the standstill events of each event's own rotor mean absolute error "
                    "(every event counts once); the gate is the mean of that number over the three seeds, at most "
                    f"{gate_k:g} K",
            "pooled_mae_mean_over_seeds_not_the_gate": float(np.mean(pooled_vals)) if pooled_vals and all(
                math.isfinite(v) for v in pooled_vals) else math.nan,
            "max_abs_mean_over_seeds": float(np.mean([p["max_abs"] for p in per_seed])) if per_seed else math.nan}


# ----------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------
def load_estimator(seed: int):
    """A headline checkpoint of fold C (the lines of ``15_saved_state.load_model`` with the checks of
    ``25_headline_restart.check_one``), float32, eval mode."""
    from thermal.train.sfan_runner import _load_base, base_spec_of

    run_dir = estimator_dir(seed)
    if not (run_dir / "done.json").exists():
        raise FileNotFoundError(f"{HEADLINE[seed]}: not finished")
    model, _, _ = _load_base(run_dir)
    spec = base_spec_of(run_dir)
    if spec.dg != DG or spec.dataset != "measures_v2":
        raise ValueError(f"{HEADLINE[seed]}: de-glitch {spec.dg} / dataset {spec.dataset} differ from {DG}")
    if tuple(model.cfg.extra_phi_names):
        raise ValueError(f"{HEADLINE[seed]}: S1 models are out of scope")
    got = (getattr(spec, "variant", None), getattr(spec, "fold", None), getattr(spec, "seed", None))
    if got != (VARIANT, FOLD, int(seed)):
        raise ValueError(f"{HEADLINE[seed]}: spec variant / fold / seed {got}, expected {(VARIANT, FOLD, seed)}")
    if getattr(model.cfg, "copper_residue_nonneg", None) is not True:
        raise ValueError(f"{HEADLINE[seed]}: copper_residue_nonneg is not True")
    return model.float().eval()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def open_cache(paths) -> Any:
    """The guarded loader of step 24 with the test sessions of fold C forbidden."""
    return S24.GuardedCache("pb", S24.PB_TEST[FOLD], paths.processed_pb, "step26")


def session_plan(paths) -> dict[str, tuple[int, ...]]:
    """Training and validation sessions of fold C (``pb_roles``, then ``fold_sessions``)."""
    roles = S24.pb_roles(paths)[0][FOLD]
    return fold_sessions(roles, S24.PB_TEST[FOLD])


def session_events(raw: np.ndarray, pid: int) -> tuple[dict[str, int], list[ss.Standstill]]:
    """Key-off instants and standstills of one de-glitched profile."""
    inst = keyoff_instants(raw[:, C_COL["pm"]], raw[:, C_COL["stator_winding"]])
    segs = ss.find_standstills(raw[:, C_COL["motor_speed"]], raw[:, C_COL["i_d"]], raw[:, C_COL["i_q"]], pid)
    return inst, segs


# ----------------------------------------------------------------------------------------------
# dry run
# ----------------------------------------------------------------------------------------------
def cmd_dry_run(args: argparse.Namespace) -> int:
    paths = S24.default_paths()
    ok = True
    log(f"[dry-run] plan {PLAN}: nothing is computed and nothing is written")
    for s in SEEDS:
        d = estimator_dir(s)
        st = "found" if (d / "done.json").is_file() and (d / "model.pt").is_file() else "MISSING"
        ok &= st == "found"
        log(f"[dry-run] estimator seed {s}: {rel(d)} {st}")
    for s in SEEDS:
        d = paths.run_dir(NETWORK, FOLD, s)
        pr = S24.run_problem(d)
        ok &= pr is None
        log(f"[dry-run] network seed {s}: {rel(d)} {'found' if pr is None else 'MISSING (' + pr + ')'}")
    log(f"[dry-run] {SEED_PAIRING}")
    log(f"[dry-run] hold lengths of one instant (steps): {hold_lengths()}")
    if not (paths.processed_pb / "splits.json").is_file():
        log(f"[dry-run] {rel(paths.processed_pb / 'splits.json')} MISSING: no session list")
        return 1
    plan = session_plan(paths)
    log(f"[dry-run] fold {FOLD} test sessions (never loaded): {list(S24.PB_TEST[FOLD])}")
    for role, pids in plan.items():
        log(f"[dry-run] {role} sessions ({len(pids)}): {list(pids)}")
    try:
        cache = open_cache(paths)
    except (OSError, RuntimeError, KeyError) as e:
        log(f"[dry-run] the profile cache cannot be opened: {e!r}")
        return 1
    n_inst, n_seg = {k: 0 for k in KINDS}, 0
    for role, pids in plan.items():
        for pid in pids:
            inst, segs = session_events(cache.raw(pid), pid)
            for k in inst:
                n_inst[k] += 1
            n_seg += len(segs)
    log(f"[dry-run] key-off instants: H {n_inst['H']}, D {n_inst['D']}; standstills of at least "
        f"{ss.STANDSTILL_MIN_S / 60:g} min: {n_seg}")
    log(f"[dry-run] records that a run would write: {rel(out_json())}, {rel(out_md())} "
        f"({'EXISTS: a run is refused' if out_json().exists() or out_md().exists() else 'absent'})")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------
def clean(x: Any) -> Any:
    """JSON-ready copy: non-finite floats -> None, numpy scalars and arrays -> Python values."""
    if isinstance(x, Mapping):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    return x


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


@torch.no_grad()
def estimator_session(model, raw: np.ndarray, pid: int, stats, inst: Mapping[str, int],
                      segs: Sequence[ss.Standstill], ns: Sequence[int], dtype: torch.dtype = DTYPE
                      ) -> tuple[dict[int, np.ndarray], list[dict[str, Any]]]:
    """One session for one estimator: ({k: outputs [len(ns), 4]} at each key-off sample k, the estimator's keyoff
    hold over every standstill on the 30-s grid of the sub-holds)."""
    from thermal.train.sfan_runner import prepare_with_sensors

    inp = prepare_with_sensors(raw, pid, stats)
    out = ss.continuous_run(model, inp, INIT, dtype)
    _, tc, ta = ss.inputs_tensors(inp, dtype=dtype)
    by_k: dict[int, np.ndarray] = {}
    for k in sorted(set(inst.values())):
        st = ss.state_at(model, out, tc, ta, k)
        o = estimator_outputs(model, st, stats, ns, float(inp.temps[k, 0]), float(inp.temps[k, 1]))
        by_k[k] = np.stack([o[n] for n in ns])
    holds = []
    for seg in segs:
        # CHOICE: the estimator's hold over a standstill uses the boundary mode of parts A and B ('keyoff') and is
        # scored on the 30-s grid of its sub-holds (key-off sample and every 60th sample after it).
        grid = list(range(0, seg.off_steps + 1, ss.REFRESH_STEPS))
        st = ss.state_at(model, out, tc, ta, seg.k_off)
        o = estimator_outputs(model, st, stats, grid, float(inp.temps[seg.k_off, 0]), float(inp.temps[seg.k_off, 1]))
        yhat = np.array([o[n][ROTOR] for n in grid])
        y = np.asarray(raw[seg.k_off + np.asarray(grid), C_COL["pm"]], dtype=np.float64)
        holds.append({"grid": grid, "yhat": yhat, "y": y})
    return by_k, holds


def check_events(net: lptn.LPTN, raw: np.ndarray, pid: int, segs: Sequence[ss.Standstill],
                 device: str | torch.device = "cpu") -> list[dict[str, Any]]:
    """The network at kappa = 1 over every standstill of one session (measured start at the first standstill sample,
    measured inputs and boundary temperatures): rotor trajectory and measured rotor temperature [n]."""
    s = lptn.pb_session(raw, pid)
    out = []
    for seg in segs:
        a, b = seg.k_off, seg.k_on + 1
        sub = lptn.Session(s.pid, s.nabs[a:b], s.tbnd[a:b], s.basis[a:b], s.y[a:b], None, s.start + a)
        X = network_rollout(net, lptn.make_batch([sub], device=device), 1.0)
        out.append({"seg": seg, "xm": X[0, :, 0].cpu().numpy(), "y": sub.y[:, 0].copy()})
    return out


def part_b_seed(net: lptn.LPTN, instants: Sequence[Mapping[str, Any]], est_by_inst: Sequence[np.ndarray],
                ns: Sequence[int], device: str | torch.device = "cpu",
                kappas: Sequence[float] = KAPPA_GRID, t_grid: Sequence[float] = T_GRID_B_MIN,
                horizon_min: float = HORIZON_B_MIN) -> dict[str, Any]:
    """Part B for one seed: per kappa the per-instant net rotor rise and the product rule's rotor errors, and the
    summary per kind (H, D)."""
    pos = {int(n): i for i, n in enumerate(ns)}
    temps = np.array([[i["temps"][c] for c in MEASURED_COLUMNS] for i in instants], dtype=np.float64)
    tc = np.array([i["coolant"] for i in instants], dtype=np.float64)
    ta = np.array([i["ambient"] for i in instants], dtype=np.float64)
    hot = (temps[:, 0] > tc) & (temps[:, 0] > ta)
    batch = idle_batch(temps, tc, ta, device)
    n_h = steps_of(horizon_min)
    t_steps = [steps_of(t) for t in t_grid]
    yhat0 = np.array([e[pos[0], ROTOR] for e in est_by_inst])
    yhat_t = np.array([[e[pos[n], ROTOR] for n in t_steps] for e in est_by_inst])
    res: dict[str, Any] = {}
    for kappa in kappas:
        X = standstill_network(net, batch, kappa, n_h)
        xm = X[..., 0].cpu().numpy()
        peak, t_peak = net_rotor_rise(xm)
        e0 = yhat0 - xm[:, 0]
        eT = yhat_t - xm[:, t_steps]
        rows = [{"pid": inst["pid"], "kind": inst["kind"], "k": inst["k"], "peak_k": float(peak[i]),
                 "t_peak_min": float(t_peak[i]), "hot_rotor": bool(hot[i]), "e0": float(e0[i]),
                 "rotor_net_at_T": [float(x) for x in xm[i, t_steps]], "eT": [float(x) for x in eT[i]]}
                for i, inst in enumerate(instants)]
        summ: dict[str, Any] = {}
        for kind in KINDS:
            sel = np.array([inst["kind"] == kind for inst in instants], dtype=bool)
            sub = sel & hot
            summ[kind] = {
                "net_rotor_rise_all": {"n": int(sel.sum()), "peak_k": signed_stats(peak[sel]),
                                       "t_peak_min": signed_stats(t_peak[sel])},
                "net_rotor_rise_hot_rotor": {"n": int(sub.sum()), "peak_k": signed_stats(peak[sub]),
                                             "t_peak_min": signed_stats(t_peak[sub])},
                "product_rule": {f"T{t:g}": {"e0": signed_stats(e0[sel]), "eT": signed_stats(eT[sel, j]),
                                             "change": signed_stats(eT[sel, j] - e0[sel])}
                                 for j, t in enumerate(t_grid)}}
        res[f"kappa{kappa:g}"] = {"kappa": float(kappa), "instants": rows, "summary": summ}
    return res


def part_b_summary(per_seed: Sequence[Mapping[str, Any]], kappas: Sequence[float] = KAPPA_GRID,
                   t_grid: Sequence[float] = T_GRID_B_MIN) -> dict[str, Any]:
    """Per kappa and kind: the per-seed summaries and their means over the seeds."""
    out: dict[str, Any] = {}
    for kappa in kappas:
        kk = f"kappa{kappa:g}"
        out[kk] = {}
        for kind in KINDS:
            ss_ = [p[kk]["summary"][kind] for p in per_seed]
            entry: dict[str, Any] = {}
            for part in ("net_rotor_rise_all", "net_rotor_rise_hot_rotor"):
                entry[part] = {"n_per_seed": [x[part]["n"] for x in ss_],
                               "peak_k": mean_over_seeds([x[part]["peak_k"] for x in ss_]),
                               "t_peak_min": mean_over_seeds([x[part]["t_peak_min"] for x in ss_])}
            entry["product_rule"] = {
                f"T{t:g}": {q: mean_over_seeds([x["product_rule"][f"T{t:g}"][q] for x in ss_])
                            for q in ("e0", "eT", "change")} for t in t_grid}
            out[kk][kind] = entry
    return out


def instant_rows(pid: int, role: str, raw: np.ndarray, inst: Mapping[str, int]) -> list[dict[str, Any]]:
    """The key-off instants of one session as records: kind, sample, minute, the four measured temperatures, coolant
    and ambient at the sample."""
    out = []
    for kind in KINDS:
        if kind in inst:
            k = int(inst[kind])
            out.append({"pid": int(pid), "role": role, "kind": kind, "k": k, "minute": k * TS / 60.0,
                        "temps": {c: float(raw[k, C_COL[c]]) for c in MEASURED_COLUMNS},
                        "coolant": float(raw[k, C_COL["coolant"]]), "ambient": float(raw[k, C_COL["ambient"]])})
    return out


def check_rows_of(events: Sequence[Mapping[str, Any]], holds: Sequence[Mapping[str, Any]]
                  ) -> tuple[list[dict[str, Any]], list[dict[str, float]], list[dict[str, float]],
                             list[dict[str, float]]]:
    """(rows, network stats, network stats on the 30-s grid, estimator hold stats on the 30-s grid) of the standstill
    events of one session (``check_events`` and the holds of ``estimator_session``, same order)."""
    if len(events) != len(holds):
        raise ValueError("network events and estimator holds differ in number")
    rows, net, net_grid, est = [], [], [], []
    for ev, hold in zip(events, holds):
        grid = np.asarray(hold["grid"], dtype=np.int64)
        st_net = event_stats(ev["xm"], ev["y"])
        st_grid = event_stats(np.asarray(ev["xm"])[grid], np.asarray(ev["y"])[grid])
        st_est = event_stats(hold["yhat"], hold["y"])
        net.append(st_net)
        net_grid.append(st_grid)
        est.append(st_est)
        rows.append({**ev["seg"].as_dict(), "network": st_net, "network_30s_grid": st_grid,
                     "estimator_hold_30s_grid": st_est})
    return rows, net, net_grid, est


def default_grids(ns: Sequence[int]) -> dict[str, Any]:
    return {"ts_s": TS, "skip_min": SKIP_MIN, "c": list(C_GRID), "T_part_a_min": list(T_GRID_A_MIN),
            "conservative_factor": K_CONS, "kappa": list(KAPPA_GRID), "T_part_b_min": list(T_GRID_B_MIN),
            "horizon_part_b_min": HORIZON_B_MIN, "hold_steps": [int(n) for n in ns],
            "refresh_steps": ss.REFRESH_STEPS, "boundary_mode": "keyoff", "start": INIT, "gate_k": GATE_MAE_K}


def assemble_record(head: Mapping[str, Any], grids: Mapping[str, Any], plan: Mapping[str, Sequence[int]],
                    instants: Sequence[Mapping[str, Any]], part_a_rows: Sequence[Sequence[Mapping[str, Any]]],
                    part_b_rows: Sequence[Mapping[str, Any]], check_rows: Sequence[Sequence[Mapping[str, Any]]],
                    ev_net: Sequence[Sequence[Mapping[str, float]]], ev_grid: Sequence[Sequence[Mapping[str, float]]],
                    ev_est: Sequence[Sequence[Mapping[str, float]]]) -> dict[str, Any]:
    """The record (before ``clean``): ``head`` (time, command, commit, machine, files), the grids, the sessions, the
    instants, parts A and B with their summaries, the check and its gate; part B under ``part_b_not_to_be_used``
    when the gate fails."""
    gate = gate_summary(ev_net, float(grids["gate_k"]))

    def event_mean(evs: Sequence[Mapping[str, float]]) -> float:
        maes = [float(e["mae"]) for e in evs]
        return float(np.mean(maes)) if maes and all(math.isfinite(m) for m in maes) else math.nan

    beside = {"estimator_hold_30s_grid_event_mean_mae": [event_mean(e) for e in ev_est],
              "network_30s_grid_event_mean_mae": [event_mean(e) for e in ev_grid],
              "note": "the estimator's keyoff hold from the key-off state and the network (kappa = 1) scored on the "
                      "same 30-s grid of the sub-holds; printed beside the gate, not part of it"}
    record: dict[str, Any] = {
        "plan": PLAN, "step": 26, **head,
        "what": "scenario study under stated assumptions (a sensitivity analysis on models); no accuracy is claimed "
                "for any condition outside the data",
        "assumptions": list(ASSUMPTIONS), "seed_pairing": SEED_PAIRING,
        "sessions": {"fold": FOLD, "train": list(plan["train"]), "val": list(plan["val"]),
                     "test_refused_never_loaded": list(S24.PB_TEST[FOLD])},
        "grids": dict(grids), "instants": list(instants),
        "part_a": {"scenario_truth": TRUTH_A, "product_rule": "the stored state advanced over T",
                   "conservative_rule": f"the stored state advanced over T / {grids['conservative_factor']}",
                   "error": "estimate minus scenario truth (K); worst4 = the signed error of the target with the "
                            "largest absolute error; mean, min (most negative) and max (most positive) over the "
                            "key-off instants",
                   "outputs_order": ["pm", "sw", "st", "sy"],
                   "outputs_rows": "per seed and instant, the outputs after each hold length of grids.hold_steps",
                   "per_seed_instant_outputs": [list(r) for r in part_a_rows],
                   "summary": part_a_summary(part_a_rows, grids["hold_steps"], grids["c"], grids["T_part_a_min"])},
        "check": {"what": "the network at kappa = 1 against the measured rotor temperature over the standstills of "
                          "the sessions above, started at the measured temperatures of the first standstill sample "
                          "and driven with the measured inputs and boundary temperatures",
                  "per_seed_events": [list(r) for r in check_rows], "gate": gate, "beside": beside},
    }
    part_b = {"scenario_machine": "the pb4 network at standstill (zero losses), measured start at the key-off "
                                  "instant, coolant and ambient held at their key-off values, every node-to-coolant "
                                  "conductance times kappa",
              "seed_pairing": SEED_PAIRING,
              "net_rotor_rise": "peak of the network's rotor temperature above its key-off value over the first "
                                f"{grids['horizon_part_b_min']:g} min (K) and its time (min); 'hot_rotor' = the "
                                "instants whose measured rotor temperature at key-off is above both the coolant and "
                                "the ambient",
              "product_rule_errors": "e = the estimator's rotor estimate held over T (product rule, same seed) minus "
                                     "the network's rotor temperature; e0 at key-off, eT at T, change = eT - e0",
              "per_seed": list(part_b_rows),
              "summary": part_b_summary(part_b_rows, grids["kappa"], grids["T_part_b_min"])}
    if gate["passed"]:
        record["part_b"] = part_b
        record["part_b_status"] = "the check of the scenario machine passed its gate"
    else:
        record["part_b_not_to_be_used"] = part_b
        record["part_b_status"] = ("the check of the scenario machine FAILED its gate: part B's numbers are not to be "
                                   "used, no soak-back number goes into the paper")
    return record


def cmd_run(args: argparse.Namespace, argv: Sequence[str] | None) -> int:
    if out_json().exists() or out_md().exists():
        log(f"[run] REFUSED: {rel(out_json())} or {rel(out_md())} exists; an earlier record is kept, never "
            "overwritten (move it aside to repeat the run in full)")
        return 2
    t_all = time.perf_counter()
    device = S24.setup_torch(args.device, THREADS)
    paths = S24.default_paths()
    plan = session_plan(paths)
    pids = plan["train"] + plan["val"]
    refuse_test_sessions(pids, S24.PB_TEST[FOLD])
    for s in SEEDS:
        if not (estimator_dir(s) / "done.json").is_file():
            log(f"[run] REFUSED: {rel(estimator_dir(s))} is not a finished run")
            return 2
        pr = S24.run_problem(paths.run_dir(NETWORK, FOLD, s))
        if pr is not None:
            log(f"[run] REFUSED: {rel(paths.run_dir(NETWORK, FOLD, s))}: {pr}")
            return 2
    stats = physical_scaling_stats()
    ns = hold_lengths()
    cache = open_cache(paths)
    raws: dict[int, np.ndarray] = {}
    instants: list[dict[str, Any]] = []
    segs_by: dict[int, list[ss.Standstill]] = {}
    for pid in pids:
        raw = cache.raw(pid)
        raws[pid] = raw
        inst, segs_by[pid] = session_events(raw, pid)
        instants += instant_rows(pid, "train" if pid in plan["train"] else "val", raw, inst)
    log(f"[run] {len(pids)} sessions, {len(instants)} key-off instants, "
        f"{sum(len(v) for v in segs_by.values())} standstills; {len(ns)} hold lengths per instant")
    part_a_rows, part_b_rows, check_rows = [], [], []
    ev_net_seed, ev_grid_seed, ev_est_seed = [], [], []
    files: dict[str, Any] = {"estimators": [], "networks": []}
    for s in SEEDS:
        t0 = time.perf_counter()
        model = load_estimator(s)
        net = S24.load_model(paths, NETWORK, FOLD, s, device)     # network seed s with estimator seed s
        files["estimators"].append({"seed": s, "run": rel(estimator_dir(s)),
                                    "model_pt_sha256": sha256_file(estimator_dir(s) / "model.pt")})
        nd = paths.run_dir(NETWORK, FOLD, s)
        files["networks"].append({"seed": s, "run": rel(nd), "params_sha256": sha256_file(nd / S24.PARAMS)})
        est: dict[tuple[int, int], np.ndarray] = {}
        rows_c, e_net, e_grid, e_est = [], [], [], []
        for pid in pids:
            ks = {i["kind"]: i["k"] for i in instants if i["pid"] == pid}
            by_k, holds = estimator_session(model, raws[pid], pid, stats, ks, segs_by[pid], ns)
            est.update({(pid, k): o for k, o in by_k.items()})
            r, a, b, c = check_rows_of(check_events(net, raws[pid], pid, segs_by[pid], device), holds)
            rows_c += r
            e_net += a
            e_grid += b
            e_est += c
        est_rows = [est[(i["pid"], i["k"])] for i in instants]
        part_a_rows.append([{"pid": i["pid"], "kind": i["kind"], "k": i["k"], "outputs": o}
                            for i, o in zip(instants, est_rows)])
        part_b_rows.append(part_b_seed(net, instants, est_rows, ns, device))
        check_rows.append(rows_c)
        ev_net_seed.append(e_net)
        ev_grid_seed.append(e_grid)
        ev_est_seed.append(e_est)
        log(f"[run] seed {s}: {time.perf_counter() - t0:.0f} s")
    head = {"time": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "command": "python -I -B scripts/26_standstill_scenarios.py " + " ".join(
                argv if argv is not None else sys.argv[1:]),
            "git_commit": S24.git_head(), "machine": platform.machine(), "python": platform.python_version(),
            "torch": torch.__version__, "device_networks": str(device), "device_estimators": "cpu",
            "threads": THREADS, "files": files}
    record = clean(assemble_record(head, default_grids(ns), plan, instants, part_a_rows, part_b_rows, check_rows,
                                   ev_net_seed, ev_grid_seed, ev_est_seed))
    record["wall_s"] = round(time.perf_counter() - t_all, 1)
    text = json.dumps(record, indent=1, allow_nan=False) + "\n"
    md = render_md(record)                            # both texts exist before either file is written
    atomic_write_text(out_json(), text)
    atomic_write_text(out_md(), md)
    gate = record["check"]["gate"]
    log(f"[run] wrote {rel(out_json())} and {rel(out_md())} in {record['wall_s']} s; gate "
        f"{'passed' if gate['passed'] else 'FAILED'} ({gate['gate_value_k']})")
    return 0


# ----------------------------------------------------------------------------------------------
# Markdown
# ----------------------------------------------------------------------------------------------
def f2(x: Any, nd: int = 2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{float(x):.{nd}f}"


def triple(st: Mapping[str, Any], nd: int = 2) -> str:
    return f"{f2(st.get('mean'), nd)} / {f2(st.get('min'), nd)} / {f2(st.get('max'), nd)}"


def render_md(rec: Mapping[str, Any]) -> str:
    g = rec["grids"]
    L = [f"# Step 26 (plan {rec['plan']}): scenario study of the standstill conditions outside the data, fold C", "",
         f"Written {rec['time']} by `{rec['command']}` at commit {rec['git_commit']}. {rec['what']}.", "",
         "Assumptions, to be named with every number:", ""]
    L += [f"- {a}" for a in rec["assumptions"]]
    L += ["", f"Sessions of fold C: train {rec['sessions']['train']} ({len(rec['sessions']['train'])}), val "
          f"{rec['sessions']['val']} ({len(rec['sessions']['val'])}); test sessions "
          f"{rec['sessions']['test_refused_never_loaded']} never loaded. {rec['seed_pairing']}.", "",
          "## Part A: the estimator on a slower clock", "",
          f"Scenario truth: {rec['part_a']['scenario_truth']}. Product rule: {rec['part_a']['product_rule']}. "
          f"Conservative rule: {rec['part_a']['conservative_rule']}. Error = estimate minus scenario truth (K). "
          "Cells: mean / most negative / most positive over the key-off instants, each the mean over the three "
          "seeds (per seed in the JSON).", ""]
    A = rec["part_a"]["summary"]
    for rule in RULES_A:
        for kind in KINDS:
            for q in QUANTITIES_A:
                L += [f"### {rule} rule, instants {kind}, {'rotor' if q == 'rotor' else 'worst of the four targets'}",
                      "", "| c | " + " | ".join(f"T = {t:g} min" for t in g["T_part_a_min"]) + " |",
                      "|---|" + "---|" * len(g["T_part_a_min"])]
                for c in g["c"]:
                    cells = [triple(A[rule][kind][q][f"c{c}"][f"T{t:g}"]["mean_over_seeds"])
                             for t in g["T_part_a_min"]]
                    L.append(f"| {c} | " + " | ".join(cells) + " |")
                L.append("")
    ch = rec["check"]["gate"]
    L += ["## Check of the scenario machine (the network at kappa = 1 on the bench standstills)", "",
          f"Gate rule: {ch['rule']}.", ""]
    for s, p in zip(SEEDS, ch["per_seed"]):
        L.append(f"- seed {s}: {p['n_events']} standstills, event-mean rotor MAE {f2(p['event_mean_mae'])} K, "
                 f"largest |e| {f2(p['max_abs'])} K, sample-pooled MAE {f2(p['pooled_mae_not_the_gate'])} K (not "
                 "the gate)")
    bs = rec["check"]["beside"]
    L += ["", f"Gate value (mean over seeds): {f2(ch['gate_value_k'])} K, threshold {f2(ch['gate_threshold_k'])} K: "
          f"**{'passed' if ch['passed'] else 'FAILED'}**. {rec['part_b_status']}.", "",
          f"Beside it ({bs['note']}): estimator hold, event-mean MAE per seed "
          f"{[f2(x) for x in bs['estimator_hold_30s_grid_event_mean_mae']]} K; network on the same grid "
          f"{[f2(x) for x in bs['network_30s_grid_event_mean_mae']]} K.", ""]
    key = "part_b" if "part_b" in rec else "part_b_not_to_be_used"
    B = rec[key]["summary"]
    L += [f"## Part B: soak-back with the network as the scenario machine (`{key}`)", "",
          f"{rec[key]['net_rotor_rise']}. {rec[key]['product_rule_errors']}. Cells: mean / most negative / most "
          "positive over the instants (net rotor rise: mean / smallest / largest), each the mean over the three "
          "seeds.", ""]
    for kappa in g["kappa"]:
        kk = f"kappa{kappa:g}"
        for kind in KINDS:
            e = B[kk][kind]
            ra, rh = e["net_rotor_rise_all"], e["net_rotor_rise_hot_rotor"]
            L += [f"### kappa = {kappa:g}, instants {kind}", "",
                  f"- net rotor rise, all instants (n per seed {ra['n_per_seed']}): peak {triple(ra['peak_k'])} K at "
                  f"{triple(ra['t_peak_min'], 1)} min",
                  f"- net rotor rise, rotor above coolant and ambient at key-off (n per seed {rh['n_per_seed']}): peak "
                  f"{triple(rh['peak_k'])} K at {triple(rh['t_peak_min'], 1)} min", "",
                  "| T (min) | e(0) | e(T) | e(T) - e(0) |", "|---|---|---|---|"]
            for t in g["T_part_b_min"]:
                c = e["product_rule"][f"T{t:g}"]
                L.append(f"| {t:g} | {triple(c['e0'])} | {triple(c['eT'])} | {triple(c['change'])} |")
            L.append("")
    return "\n".join(L).rstrip("\n") + "\n"


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="list what would be loaded; compute and write nothing")
    # CHOICE: --device moves the networks only; saved_state builds the estimator's tensors on the processor, so the
    # estimators always run on the processor.
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="device of the networks (default cpu)")
    args = ap.parse_args(argv)
    if args.dry_run:
        return cmd_dry_run(args)
    return cmd_run(args, argv)


if __name__ == "__main__":
    sys.exit(main())
