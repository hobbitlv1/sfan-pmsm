"""Step 11: the start of a session under the comparable (oracle) protocol, without touching the trained weights.

Two deliverables (the specification follow-up; ``reports/step11_start_rule.md``), evaluation-time only for the headline
models (fold C ``sfan__v3-dense__C__oracle__dg-slew1__s{0,1,2}``, A'/B' ``sfan__v3d-v1__{A_prime,B_prime}__oracle__
dg-slew1__s{0,1,2}``):

A. **Declared start rule 'oracle-start'**: if the motor runs at t = 0 (|n(0)| > n_thr or i_s(0) > i_thr, inputs only)
   the running-start rule (loss states at the steady state of the t = 0 operating point, boundary lsq fit, correction
   low-pass at its steady value or 0), else lsq. Thresholds (and the correction choice) are chosen on NON-TEST data:
   the restart probe on 58 / 71 (fold-C headline models; neither profile is in fold C's training set) and the five
   CV fold models of step 5b on their held-out pool profiles (out of fold), with the session start t = 0 and random
   start times inside each session. Every test profile of C, A' and B' (16, 20, 48, 53, 60, 62, 65, 72, 74) is
   removed from the selection restarts.
B. **Learned initial-state estimator f0 'oracle-f0'** (``thermal.models.sfan_init``): <= 500 parameters, t = 0
   information only; loss states and corrections predicted, boundary states lsq-fitted to the measured temperatures.
   Trained per fold and seed on the model's own states along its training profiles; variant (architecture, loss
   balance) chosen on the same non-test restarts (f0s of the selection are trained without any test profile of
   C, A', B'). Product ablations: stator-winding temperature only ('sw-f0', baseline 'sw-lsq'), no temperature
   ('cold-f0', baseline 'cold').

Sub-commands (in this order; the pre-registration block is written before any test profile is evaluated):

    python -I scripts/11_start_rule.py select-a              # Part A evidence + thresholds -> report §0.A
    python -I scripts/11_start_rule.py train-f0 --set select # f0 variants on fold-C seeds + CV models (non-test)
    python -I scripts/11_start_rule.py select-b              # Part B evidence + variant -> report §0.B
    python -I scripts/11_start_rule.py train-f0 --set final  # selected variant + ablations, every fold and seed
    python -I scripts/11_start_rule.py evaluate              # run folders, window protocol (B'), restart probe
    python -I scripts/11_start_rule.py collect               # reports/step11_tables.{md,json}

Run folders (step-1 layout, beside the existing lsq / run / run-steady / pm folders; no weight change; model.pt,
learned_constants.json and log.csv copied from the primary folder; f0.pt + f0_log.csv in the f0 folders):
``<arch>__<variant>__<fold>__{oracle-start, oracle-f0, sw-f0, sw-lsq, cold-f0}__dg-slew1__s<seed>`` (B' test also
at 0.25 Hz).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from thermal.data.features import physical_scaling_stats
from thermal.data.load import REPO_ROOT, TARGET_COLUMNS
from thermal.eval.evaluate import write_run
from thermal.models.sfan_init import F0Init, f0_config_of, load_f0_yaml, lsq_rows_state, predict_f0, \
    predict_with_state_fn
from thermal.train.fold_data import load_fold_data
from thermal.train.logging import RunDir, _jsonable, run_complete
from thermal.train.sfan_runner import (FOLD_DECIMATE, _load_base, base_spec_of, cv_groups_of, operating_point,
                                       oracle_restarts, predict_inputs, predict_start_rule, prepare_with_sensors,
                                       running_start_state, run_f0_training, start_rule_state)

RUNS = REPO_ROOT / "reports" / "runs"
F0_DIR = RUNS / "_step11_f0"
CFG = REPO_ROOT / "configs" / "init" / "f0.yaml"
REPORT = REPO_ROOT / "reports" / "step11_start_rule.md"
SELECT_JSON = REPO_ROOT / "reports" / "step11_select.json"
EVAL_JSON = REPO_ROOT / "reports" / "step11_eval.json"
TABLES = REPO_ROOT / "reports" / "step11_tables"
PY = [sys.executable, "-I"]

FOLDS = ("C", "A_prime", "B_prime")
LABEL = {"C": "C", "A_prime": "A'", "B_prime": "B'"}
SEEDS = (0, 1, 2)
HEADLINE = {"C": [f"sfan__v3-dense__C__oracle__dg-slew1__s{s}" for s in SEEDS],
            **{f: [f"sfan__v3d-v1__{f}__oracle__dg-slew1__s{s}" for s in SEEDS] for f in ("A_prime", "B_prime")}}
CV_RUNS = [f"sfan__v3d-cv{g}__C__oracle__dg-slew1__s0" for g in range(5)]
TESTS = {"C": (16, 20, 48, 53, 60), "A_prime": (60, 62, 74), "B_prime": (65, 72)}
TEST_ALL = tuple(sorted({p for v in TESTS.values() for p in v}))          # 16 20 48 53 60 62 65 72 74
PROBE_PIDS = (58, 71)

# --- restart set (declared before any evidence was computed) -----------------------------------------------------
HORIZON_S = 1800.0          # restart window: 30 min (truncated at the profile end)
TS = 0.5
T0_LO = 600                 # random start times in [5 min, T - 30 min] (steps)
PROBE_N, PROBE_RNG = 40, 11000     # 58 / 71: t0 = 0 + 40 random start times per profile and fold-C seed
CV_N, CV_RNG = 10, 12000           # CV pool: t0 = 0 + 10 random start times per held-out profile

# --- Part A grid (declared) ----------------------------------------------------------------------------------------
N_GRID = (-1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 4000.0, math.inf)   # rpm; -1 = always
I_GRID = (3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, math.inf)                                   # A (> 2.3 A offset)
TIE_K = 0.005               # candidates within 5 mK of the best criterion are ties
SELECT_METRIC = "pm_linf_robust"

# --- Part B (declared) ------------------------------------------------------------------------------------------------
#: candidates (fixed before any f0 selection evidence: prediction-only variants dropped)
F0_VARIANTS = ("dense5-s", "dense5-sp", "mix10-s", "mix10-sp")
F0_TIE_K = 0.01


def log(msg: str) -> None:
    print(msg, flush=True)


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M %Z")


def fmt_thr(x: float) -> str:
    return "inf" if math.isinf(x) else ("always" if x < 0 else f"{x:g}")


# ----------------------------------------------------------------------------------------------
# loading helpers
# ----------------------------------------------------------------------------------------------
def load_run(primary: str):
    run_dir = RUNS / primary
    if not run_complete(run_dir, warn=True):
        raise FileNotFoundError(f"{primary}: not finished (no done.json, or a failed run)")
    model, _, _ = _load_base(run_dir)
    spec = base_spec_of(run_dir)
    data = load_fold_data(spec.fold, spec.dg)
    return model, spec, data


def inputs_of(data, ids: Sequence[int]) -> dict[int, Any]:
    stats = physical_scaling_stats()
    return {int(p): prepare_with_sensors(data.raw[int(p)], int(p), stats) for p in ids}


def restart_t0s(pid: int, T: int, n_random: int, rng_base: int) -> list[int]:
    """t0 = 0 plus ``n_random`` random start steps in [5 min, T - 30 min] (seeded per profile)."""
    rng = np.random.default_rng(rng_base + int(pid))
    hi = T - int(round(HORIZON_S / TS))
    t = [0]
    if hi > T0_LO:
        t += sorted(int(x) for x in rng.integers(T0_LO, hi, size=n_random))
    return t


def restart_sets() -> list[tuple[str, list[int], str, int, str]]:
    """(model run, profiles, signal, rng base, f0 selection tag prefix) of the non-test restart sets."""
    out = [(r, list(PROBE_PIDS), "probe", PROBE_RNG, f"probe-s{s}") for s, r in enumerate(HEADLINE["C"])]
    groups = cv_groups_of("C")
    for g, r in enumerate(CV_RUNS):
        pids = [int(p) for p in sorted(groups[g]) if int(p) not in TEST_ALL]
        out.append((r, pids, "cv", CV_RNG, f"cv{g}"))
    return out


def rule_fns(model, f0s: Mapping[str, F0Init] | None = None, declared: Mapping[str, Any] | None = None
             ) -> dict[str, Callable]:
    """State functions (phi0, coolant0, ambient0, y0) -> SFANState of the rules scored on restarts."""
    fns: dict[str, Callable] = {
        "lsq": lambda p, tc, ta, y0: model.init_state(p, tc, ta, "oracle-lsq", y0),
        "run": lambda p, tc, ta, y0: running_start_state(model, p, tc, ta, y0, False),
        "run-steady": lambda p, tc, ta, y0: running_start_state(model, p, tc, ta, y0, True),
    }
    if declared is not None:
        fns["start"] = lambda p, tc, ta, y0: start_rule_state(model, p, tc, ta, y0, declared["n_thr_rpm"],
                                                              declared["i_thr_a"], declared["steady_corrections"])
    for name, f0 in (f0s or {}).items():
        fns[name] = (lambda f: (lambda p, tc, ta, y0: f(model, p, tc, ta, y0)))(f0)
    return fns


def restart_rows(run: str, pids: Sequence[int], rng_base: int, fns_of: Callable, signal: str) -> list[dict]:
    """Every rule of ``fns_of(model)`` + the free run on the restarts of ``pids`` with the model of ``run``."""
    model, spec, data = load_run(run)
    inp = inputs_of(data, pids)
    fns = fns_of(model, run)
    rows = []
    for pid in pids:
        free = predict_inputs(model, inp[pid], "oracle-lsq")
        t0s = restart_t0s(pid, inp[pid].length, PROBE_N if signal == "probe" else CV_N, rng_base)
        for r in oracle_restarts(model, inp[pid], t0s, fns, HORIZON_S, free):
            rows.append({**r, "run": run, "signal": signal, "seed": int(spec.seed),
                         "cv_group": spec.cv_group})
    return rows


# ----------------------------------------------------------------------------------------------
# criteria
# ----------------------------------------------------------------------------------------------
def criterion(rows: Sequence[Mapping[str, Any]], pick: Callable[[Mapping[str, Any]], str],
              metric: str = SELECT_METRIC, keep: Callable[[Mapping[str, Any]], bool] | None = None
              ) -> dict[str, float]:
    """J = (mean over probe restarts + mean over CV restarts) / 2 of ``metric`` with the rule ``pick(restart)``; also
    the per-signal means and the session-start / mid-session sub-populations."""
    idx: dict[tuple, dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        idx.setdefault((r["run"], r["pid"], r["t0"]), {})[r["rule"]] = r
    vals: dict[str, list[float]] = {"probe": [], "cv": [], "start": [], "mid": []}
    n_run = 0
    for key, by_rule in idx.items():
        any_r = next(iter(by_rule.values()))
        if keep is not None and not keep(any_r):
            continue
        rule = pick(any_r)
        n_run += rule != "lsq"
        v = float(by_rule[rule][metric])
        vals[any_r["signal"]].append(v)
        vals["start" if any_r["t0"] == 0 else "mid"].append(v)
    m = {k: (float(np.mean(v)) if v else math.nan) for k, v in vals.items()}
    m["J"] = 0.5 * (m["probe"] + m["cv"])
    m["n_nonlsq"] = int(n_run)
    m["n"] = int(sum(len(vals[k]) for k in ("probe", "cv")))
    return m


def running_of(r: Mapping[str, Any], n_thr: float, i_thr: float) -> bool:
    return (r["n0_rpm"] > n_thr) or (r["is0_a"] > i_thr)


def grid_a(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for steady in (False, True):
        rr = "run-steady" if steady else "run"
        for n_thr in N_GRID:
            for i_thr in I_GRID:
                if n_thr < 0 and i_thr != I_GRID[0]:
                    continue                                  # 'always running': i_thr irrelevant
                c = criterion(rows, lambda r: rr if running_of(r, n_thr, i_thr) else "lsq")
                out.append({"steady_corrections": steady, "n_thr_rpm": n_thr, "i_thr_a": i_thr, **c})
    return out


def choose_a(grid: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """argmin J; ties (within TIE_K) -> fewest non-lsq restarts, then c-bar = 0 before steady, then larger n_thr,
    then larger i_thr (declared before the evidence was computed)."""
    best = min(g["J"] for g in grid)
    cands = [g for g in grid if g["J"] <= best + TIE_K]
    cands.sort(key=lambda g: (g["n_nonlsq"], g["steady_corrections"], -g["n_thr_rpm"], -g["i_thr_a"]))
    return dict(cands[0])


# ----------------------------------------------------------------------------------------------
# report §0 (pre-registration)
# ----------------------------------------------------------------------------------------------
HEADER = """# Step 11 — the start of a session under the comparable protocol (declared start rule, learned f0)

Plan: `docs/PLAN_rotor_temperature_stm32n6.md` §3, §12 item 3, §14 (oracle init = lsq), §20, §21, §25, §26 (d), §27
(fold-C lsq 7.11 K = profile 53's start transient; running start 8.01 K; all-steady 3.31 K post hoc), §28 (pfNDM's
learned f0 and the window protocol), §29. Code: `src/thermal/models/sfan_init.py`, `src/thermal/train/sfan_runner.py`
(step-11 hooks, additive), `scripts/11_start_rule.py`, `configs/init/f0.yaml`, `tests/test_step11_init.py`. Tables:
`reports/step11_tables.{md,json}` (every number below is quoted from them); selection evidence
`reports/step11_select.json`; evaluation details `reports/step11_eval.json`.

Evaluation only for the headline models: no SFAN weight changes (f0 is a separate ≤ 500-parameter network).

## 0. Pre-registration (written by `scripts/11_start_rule.py select-a` / `select-b` before any test profile of C, A'
or B' was evaluated under a step-11 rule)
"""


def write_block(tag: str, text: str) -> None:
    """Insert / replace the block between ``<!-- step11:{tag} -->`` markers in the report (created with the header)."""
    t = REPORT.read_text(encoding="utf-8") if REPORT.exists() else HEADER + "\n<!-- step11:end-of-preregistration -->\n"
    a, b = f"<!-- step11:{tag} -->", f"<!-- /step11:{tag} -->"
    block = f"{a}\n{text.rstrip()}\n{b}\n"
    if a in t:
        i, j = t.index(a), t.index(b) + len(b) + 1
        t = t[:i] + block + t[j:]
    else:
        k = t.index("<!-- step11:end-of-preregistration -->")
        t = t[:k] + block + "\n" + t[k:]
    REPORT.write_text(t, encoding="utf-8")


def _inf_thresholds(d: Any) -> Any:
    """JSON stores inf thresholds as null: restore them (n_thr_rpm / i_thr_a) recursively."""
    if isinstance(d, dict):
        return {k: (math.inf if (k in ("n_thr_rpm", "i_thr_a") and v is None) else _inf_thresholds(v))
                for k, v in d.items()}
    if isinstance(d, list):
        return [_inf_thresholds(x) for x in d]
    return d


def load_select() -> dict[str, Any]:
    if not SELECT_JSON.exists():
        return {}
    d = json.loads(SELECT_JSON.read_text(encoding="utf-8"))
    for part in ("A",):
        if part in d:
            d[part] = {k: (v if k in ("restarts",) else _inf_thresholds(v)) for k, v in d[part].items()}
    return d


def save_select(d: Mapping[str, Any]) -> None:
    SELECT_JSON.write_text(json.dumps(_jsonable(d), indent=1) + "\n", encoding="utf-8")


def test_classification(declared: Mapping[str, Any]) -> list[str]:
    """Running / standstill classification of every test start under the declared thresholds (inputs at t = 0 only)."""
    from thermal.data.load import load_profiles
    from thermal.data.load import COLUMNS

    P = load_profiles()
    c = {n: i for i, n in enumerate(COLUMNS)}
    out = []
    for fold in FOLDS:
        for pid in TESTS[fold]:
            a = np.asarray(P[pid])
            n0, is0 = abs(float(a[0, c["motor_speed"]])), float(np.hypot(a[0, c["i_d"]], a[0, c["i_q"]]))
            run = (n0 > declared["n_thr_rpm"]) or (is0 > declared["i_thr_a"])
            out.append(f"{LABEL[fold]} {pid}: n(0) {n0:.0f} rpm, i_s(0) {is0:.1f} A -> "
                       f"{'running (running-start rule)' if run else 'standstill (lsq, unchanged)'}")
    return out


# ----------------------------------------------------------------------------------------------
# select-a
# ----------------------------------------------------------------------------------------------
def cmd_select_a(args) -> int:
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    rows = []
    for run, pids, signal, rng_base, _ in restart_sets():
        log(f"[select-a] {run}: {signal}, profiles {pids}")
        rows += restart_rows(run, pids, rng_base, lambda m, r: rule_fns(m), signal)
    grid = grid_a(rows)
    chosen = choose_a(grid)
    fixed = {name: criterion(rows, lambda r, rr=rr: rr) for name, rr in
             (("always lsq", "lsq"), ("always run (c-bar 0)", "run"), ("always run-steady", "run-steady"),
              ("free run (full history; reference)", "free"))}
    declared = {"n_thr_rpm": chosen["n_thr_rpm"], "i_thr_a": chosen["i_thr_a"],
                "steady_corrections": bool(chosen["steady_corrections"])}
    # sub-populations of the chosen rule vs lsq
    pick = lambda r: (("run-steady" if declared["steady_corrections"] else "run")  # noqa: E731
                      if running_of(r, declared["n_thr_rpm"], declared["i_thr_a"]) else "lsq")
    subpop = {}
    for name, keep in (("session starts (t0 = 0)", lambda r: r["t0"] == 0),
                       ("mid-session restarts", lambda r: r["t0"] > 0),
                       ("classified running", lambda r: running_of(r, declared["n_thr_rpm"], declared["i_thr_a"])),
                       ("classified standstill",
                        lambda r: not running_of(r, declared["n_thr_rpm"], declared["i_thr_a"]))):
        subpop[name] = {"declared": criterion(rows, pick, keep=keep), "lsq": criterion(rows, lambda r: "lsq", keep=keep),
                        "free": criterion(rows, lambda r: "free", keep=keep)}
    sel = load_select()
    sel["A"] = {"time": stamp(), "restarts": rows, "grid": grid, "chosen": chosen, "declared": declared,
                "fixed_rules": fixed, "subpopulations": subpop, "runtime_s": time.perf_counter() - t0,
                "settings": {"horizon_s": HORIZON_S, "probe_n": PROBE_N, "cv_n": CV_N, "t0_lo_steps": T0_LO,
                             "n_grid": list(N_GRID), "i_grid": list(I_GRID), "tie_k": TIE_K,
                             "metric": SELECT_METRIC, "excluded_test_ids": list(TEST_ALL)}}
    save_select(sel)
    write_block("A", render_a(sel["A"]))
    log(f"[select-a] chosen {declared} J {chosen['J']:.3f} ({time.perf_counter() - t0:.0f} s)")
    return 0


def start_class(dk: float, thr: float = 5.0) -> str:
    """Start class from pm(0) - T_c(0): warm > +thr, hot-coolant < -thr, else near-coolant."""
    return "warm" if dk > thr else ("hot-coolant" if dk < -thr else "near-coolant")


def cluster_bootstrap_jdiff(rows: Sequence[Mapping[str, Any]], pick_a: Callable, pick_b: Callable,
                            metric: str = SELECT_METRIC, n_boot: int = 10000, seed: int = 0) -> dict[str, float]:
    """J(pick_a) - J(pick_b) (paired per restart) with a profile-clustered bootstrap (profiles resampled within each
    signal; J = (probe mean + CV mean) / 2)."""
    idx: dict[tuple, dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        idx.setdefault((r["run"], r["pid"], r["t0"]), {})[r["rule"]] = r
    by: dict[str, dict[int, list[float]]] = {"probe": {}, "cv": {}}
    for by_rule in idx.values():
        r0 = next(iter(by_rule.values()))
        d = float(by_rule[pick_a(r0)][metric]) - float(by_rule[pick_b(r0)][metric])
        by[r0["signal"]].setdefault(int(r0["pid"]), []).append(d)
    rng = np.random.default_rng(seed)

    def jd(sample: Mapping[str, Sequence[int]]) -> float:
        m = []
        for sig in ("probe", "cv"):
            vals = [x for p in sample[sig] for x in by[sig][p]]
            m.append(float(np.mean(vals)))
        return 0.5 * (m[0] + m[1])

    keys = {s: sorted(v) for s, v in by.items()}
    point = jd(keys)
    boots = np.array([jd({s: list(rng.choice(k, size=len(k), replace=True)) for s, k in keys.items()})
                      for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": point, "ci95": [float(lo), float(hi)], "p_gt0": float(np.mean(boots > 0)), "n_boot": n_boot,
            "n_profiles": {s: len(k) for s, k in keys.items()}}


@torch.no_grad()
def full_session_starts(log_=log) -> list[dict[str, Any]]:
    """Full-session pm / 4-target errors of the NON-TEST session starts (58 / 71 with the fold-C seeds; the CV
    held-out profiles with their CV models) under lsq and the all-steady running start."""
    out = []
    for run, pids, signal, _, _ in restart_sets():
        model, spec, data = load_run(run)
        inp = inputs_of(data, pids)
        for pid in pids:
            x = inp[pid]
            preds = {"lsq": predict_inputs(model, x, "oracle-lsq"),
                     "run-steady": predict_with_state_fn(
                         model, [x], lambda p, tc, ta, y0: running_start_state(model, p, tc, ta, y0, True))[pid]}
            y = x.y.astype(np.float64)
            phi0 = torch.from_numpy(x.phi[:1])
            n0, i0 = (float(v[0]) for v in operating_point(phi0))
            for rule, yh in preds.items():
                e = yh - y
                out.append({"run": run, "signal": signal, "seed": int(spec.seed), "pid": int(pid), "rule": rule,
                            "n0_rpm": n0, "is0_a": i0, "pm_minus_coolant_k": float(y[0, 0] - x.temps[0, 0]),
                            "pm_mse": float(np.mean(e[:, 0] ** 2)), "pm_linf": float(np.abs(e[:, 0]).max()),
                            "t4_mse": float(np.mean(e ** 2)), "hours": x.length * TS / 3600.0})
        log_(f"[select-a sensitivity] {run} done")
    return out


def cmd_select_a_sensitivity(args) -> int:
    """Non-test sensitivity of the Part-A choice (added after select-a, before any test evaluation; NOT used for the
    choice): profile-clustered bootstrap of the margin over the best threshold rule, the choice under wider tie
    tolerances, and the session-start sub-populations by start class on 30-min windows and on full sessions."""
    torch.set_num_threads(args.threads)
    sel = load_select()
    A = sel["A"]
    rows, grid, d = A["restarts"], A["grid"], A["declared"]
    rr = "run-steady" if d["steady_corrections"] else "run"
    pick_dec = lambda r: rr if running_of(r, d["n_thr_rpm"], d["i_thr_a"]) else "lsq"  # noqa: E731
    nondeg = [g for g in grid if g["n_thr_rpm"] >= 0 and not (math.isinf(g["n_thr_rpm"]) and math.isinf(g["i_thr_a"]))]
    best_thr = min(nondeg, key=lambda g: g["J"])
    rb = "run-steady" if best_thr["steady_corrections"] else "run"
    pick_thr = lambda r: rb if running_of(r, best_thr["n_thr_rpm"], best_thr["i_thr_a"]) else "lsq"  # noqa: E731
    sens: dict[str, Any] = {"best_threshold_rule": best_thr,
                            "bootstrap_declared_minus_best_threshold": cluster_bootstrap_jdiff(rows, pick_dec, pick_thr)}
    tol = {}
    best = min(g["J"] for g in grid)
    for tk in (0.005, 0.01, 0.02, 0.05):
        c = sorted([g for g in grid if g["J"] <= best + tk],
                   key=lambda g: (g["n_nonlsq"], g["steady_corrections"], -g["n_thr_rpm"], -g["i_thr_a"]))[0]
        tol[f"{tk * 1000:.0f} mK"] = {k: c[k] for k in ("n_thr_rpm", "i_thr_a", "steady_corrections", "J", "n_nonlsq")}
    sens["tie_tolerance"] = tol
    # 30-min windows of the session starts by start class and standstill / running (declared rule vs lsq)
    cls = {}
    for r in rows:
        if r["t0"] != 0 or r["rule"] not in ("lsq", rr):
            continue
        run_ = running_of(r, 10.0, 5.0)
        key = f"{'running' if run_ else 'standstill'} / {start_class(r['pm_minus_coolant_k'])}"
        cls.setdefault(key, {}).setdefault(r["rule"], []).append(r)
    sens["window_session_starts"] = {k: {rule: {"n": len(v), **{m: float(np.mean([x[m] for x in v]))
                                                               for m in ("pm_linf_robust", "pm_mse", "t4_mse")}}
                                         for rule, v in by.items()} for k, by in sorted(cls.items())}
    fs = full_session_starts()
    full = {}
    for r in fs:
        key = f"{'running' if running_of(r, 10.0, 5.0) else 'standstill'} / {start_class(r['pm_minus_coolant_k'])}"
        full.setdefault(key, {}).setdefault(r["rule"], []).append(r)
        full.setdefault("all", {}).setdefault(r["rule"], []).append(r)
    sens["full_session_starts"] = {k: {rule: {"n": len(v), "hours": float(np.sum([x["hours"] for x in v])),
                                              "pm_mse_pooled": float(np.sum([x["pm_mse"] * x["hours"] for x in v])
                                                                     / np.sum([x["hours"] for x in v])),
                                              "pm_linf_mean": float(np.mean([x["pm_linf"] for x in v])),
                                              "t4_mse_pooled": float(np.sum([x["t4_mse"] * x["hours"] for x in v])
                                                                     / np.sum([x["hours"] for x in v])),
                                              "n_steady_better_pm_mse": int(sum(
                                                  1 for a, b in zip(sorted(by["run-steady"], key=lambda z: (z["run"], z["pid"])),
                                                                    sorted(by["lsq"], key=lambda z: (z["run"], z["pid"])))
                                                  if a["pm_mse"] < b["pm_mse"]))}
                                       for rule, v in by.items()} for k, by in sorted(full.items())}
    sens["full_session_rows"] = fs
    A["sensitivity"] = sens
    A["amended"] = stamp()
    save_select(sel)
    write_block("A", render_a(A))
    log(f"[select-a sensitivity] written ({A['amended']})")
    return 0


def render_a(A: Mapping[str, Any]) -> str:
    d, ch = A["declared"], A["chosen"]
    rows = A["restarts"]
    n_rest = len({(r["run"], r["pid"], r["t0"]) for r in rows})
    n_probe = len({(r["run"], r["pid"], r["t0"]) for r in rows if r["signal"] == "probe"})
    cv_p = sorted({r["pid"] for r in rows if r["signal"] == "cv"})
    L = [f"### 0.A Declared start rule — written {A['time']}", "",
         "State at writing: no step-11 rule had been evaluated on any test profile of C, A' or B'. Known before (plan "
         "§27): the fold-C / A' / B' test numbers of lsq, the running start (c̄ = 0), the all-steady running start and "
         "the pm rule — the rule *family* below was proposed after the fold-C test transient of profile 53 had been "
         "seen (brief of step 11); its thresholds and the correction choice are chosen here on non-test data only.", "",
         "**Rule family**: at t = 0, if |n(0)| > n_thr or i_s(0) > i_thr (inputs only) → running start "
         "(`running_start_state`: loss states at the steady state of the t = 0 operating point, boundary states "
         "min-norm fitted to the four measured temperatures, correction low-pass at its steady value or 0); else lsq.",
         "",
         f"**Non-test evidence** ({n_rest} restarts; window {A['settings']['horizon_s'] / 60:.0f} min after the "
         "restart, truncated at the profile end; the rule's state is built from φ, T_c, T_a and the four measured "
         "temperatures AT the restart only): (i) restart probe on 58 and 71 with the three fold-C headline seeds "
         f"(t0 = 0 + {A['settings']['probe_n']} random t0 per profile and seed; {n_probe} restarts; neither profile "
         "is in fold C's training set); (ii) the five CV fold models (step 5b, seed 0) on their held-out pool profiles "
         f"(t0 = 0 + {A['settings']['cv_n']} random t0 each; profiles {', '.join(map(str, cv_p))}). Removed from the "
         f"restarts: every test profile of C, A', B' ({', '.join(map(str, A['settings']['excluded_test_ids']))}); "
         "the CV models' weights were trained with 62, 65, 72, 74 in their pools (disclosed; they are A'/B' test "
         "profiles). Random t0 ∈ [5 min, T − 30 min], seeded per profile.", "",
         f"**Criterion (declared before the evidence was computed)**: J = ½ (mean over the probe restarts + mean over "
         f"the CV restarts) of the pm robust L∞ over the window (median-5 / spike mask computed on the whole profile). "
         f"Grid n_thr ∈ {{{', '.join(fmt_thr(x) for x in N_GRID)}}} rpm × i_thr ∈ "
         f"{{{', '.join(fmt_thr(x) for x in I_GRID)}}} A × correction {{0, steady}}; ties within "
         f"{A['settings']['tie_k'] * 1000:.0f} mK → fewest restarts moved off lsq, then c̄ = 0 before steady, then the "
         "larger thresholds.", "",
         "| rule on every restart | J [K] | probe mean [K] | CV mean [K] | session starts [K] | mid-session [K] |",
         "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, m in A["fixed_rules"].items():
        L.append(f"| {name} | {m['J']:.3f} | {m['probe']:.3f} | {m['cv']:.3f} | {m['start']:.3f} | {m['mid']:.3f} |")
    L.append(f"| **declared: n_thr {fmt_thr(d['n_thr_rpm'])} rpm, i_thr {fmt_thr(d['i_thr_a'])} A, correction "
             f"{'steady' if d['steady_corrections'] else '0'}** | **{ch['J']:.3f}** | {ch['probe']:.3f} | {ch['cv']:.3f} "
             f"| {ch['start']:.3f} | {ch['mid']:.3f} |")
    L += ["", "Best grid points (J ascending; restarts moved off lsq out of "
          f"{ch['n']}):", "", "| correction | n_thr [rpm] | i_thr [A] | J [K] | probe [K] | CV [K] | moved off lsq |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in sorted(A["grid"], key=lambda g: g["J"])[:12]:
        L.append(f"| {'steady' if g['steady_corrections'] else '0'} | {fmt_thr(g['n_thr_rpm'])} | "
                 f"{fmt_thr(g['i_thr_a'])} | {g['J']:.3f} | {g['probe']:.3f} | {g['cv']:.3f} | {g['n_nonlsq']} |")
    L += ["", "Sub-populations (declared rule vs lsq vs the free run with full input history; mean pm robust L∞ "
          "over the window, J as above; 'none' = no restart in the class):", "",
          "| restarts | declared [K] | lsq [K] | free run [K] |", "| --- | ---: | ---: | ---: |"]
    for name, v in A["subpopulations"].items():
        if v["declared"]["J"] is None or not math.isfinite(v["declared"]["J"]):
            L.append(f"| {name} | none | none | none |")
            continue
        L.append(f"| {name} | {v['declared']['J']:.3f} | {v['lsq']['J']:.3f} | {v['free']['J']:.3f} |")
    degenerate = d["n_thr_rpm"] < 0
    L += ["", f"**Declared rule 'oracle-start'**: running ⇔ |n(0)| > {fmt_thr(d['n_thr_rpm'])} rpm or i_s(0) > "
          f"{fmt_thr(d['i_thr_a'])} A; running → `running_start_state(steady_corrections="
          f"{d['steady_corrections']})`; standstill → lsq."
          + (" **The family collapsed to its degenerate member: every session start is treated as running, i.e. "
             "'oracle-start' is the all-steady running start at every t = 0 (loss states at the steady state of the "
             "t = 0 operating point, correction low-pass at its steady value, boundary states lsq-fitted) — the rule "
             "§27 called 'oracle-run-steady' (post hoc there), now selected on non-test data under the criterion "
             "declared above.**" if degenerate else ""),
          "", "Classification of the test starts (inputs at t = 0 only, no label):", ""]
    L += [f"* {s}" for s in test_classification(d)]
    S = A.get("sensitivity")
    if S:
        bs = S["bootstrap_declared_minus_best_threshold"]
        bt = S["best_threshold_rule"]
        L += ["", f"**Sensitivity of the choice (non-test only; computed {A['amended']}, after select-a and before any "
              "test evaluation; NOT used for the choice)**:", "",
              f"* Best non-degenerate threshold rule: correction {'steady' if bt['steady_corrections'] else '0'}, "
              f"n_thr {fmt_thr(bt['n_thr_rpm'])} rpm, i_thr {fmt_thr(bt['i_thr_a'])} A, J {bt['J']:.3f} K "
              f"({bt['n_nonlsq']} of {bt['n']} restarts moved off lsq). Declared − this rule: ΔJ = {bs['diff']:+.3f} K, "
              f"profile-clustered bootstrap 95 % CI [{bs['ci95'][0]:+.3f}, {bs['ci95'][1]:+.3f}] K "
              f"(P(ΔJ > 0) = {bs['p_gt0']:.2f}; {bs['n_profiles']['probe']} probe / {bs['n_profiles']['cv']} CV "
              "profiles resampled) — the margin is small against the restart-to-restart spread.",
              "* Choice under wider tie tolerances (same tie-break): " + "; ".join(
                  f"{k}: n_thr {fmt_thr(v['n_thr_rpm'])}, i_thr {fmt_thr(v['i_thr_a'])}, correction "
                  f"{'steady' if v['steady_corrections'] else '0'} (J {v['J']:.3f})" for k, v in S["tie_tolerance"].items()) + ".",
              "", "Session starts (t0 = 0) of the non-test restarts by class (standstill = |n| ≤ 10 rpm and i_s ≤ 5 A; "
              "start class from pm(0) − T_c(0), ±5 K) — 30-min windows (mean per start) and full sessions (pm and "
              "4-target MSE pooled over the hours, pm L∞ mean per start):", "",
              "| class | starts | 30 min: pm robust L∞ lsq → steady [K] | 30 min: pm MSE lsq → steady [K²] | full session: "
              "pm MSE lsq → steady [K²] | full session: 4-target MSE lsq → steady [K²] | full session: pm L∞ lsq → steady "
              "[K] | starts where steady has the lower full-session pm MSE |",
              "| --- | ---: | --- | --- | --- | --- | --- | ---: |"]
        W, Fs = S["window_session_starts"], S["full_session_starts"]
        for k in sorted(set(W) | set(Fs)):
            w, f = W.get(k), Fs.get(k)
            ws = (f"{w['lsq']['pm_linf_robust']:.2f} → {w['run-steady']['pm_linf_robust']:.2f}",
                  f"{w['lsq']['pm_mse']:.2f} → {w['run-steady']['pm_mse']:.2f}") if w and "run-steady" in w else ("", "")
            fs = (f"{f['lsq']['pm_mse_pooled']:.2f} → {f['run-steady']['pm_mse_pooled']:.2f}",
                  f"{f['lsq']['t4_mse_pooled']:.2f} → {f['run-steady']['t4_mse_pooled']:.2f}",
                  f"{f['lsq']['pm_linf_mean']:.2f} → {f['run-steady']['pm_linf_mean']:.2f}",
                  f"{f['run-steady']['n_steady_better_pm_mse']} / {f['run-steady']['n']}") if f else ("", "", "", "")
            n = f["lsq"]["n"] if f else (w["lsq"]["n"] if w else 0)
            L.append(f"| {k} | {n} | {ws[0]} | {ws[1]} | {fs[0]} | {fs[1]} | {fs[2]} | {fs[3]} |")
    if degenerate:
        L += ["", f"**Expectations (corrected {A.get('amended', A['time'])}, still before any test evaluation under a "
              "step-11 rule; the first version of this paragraph was template text for a non-degenerate threshold)**: "
              "'oracle-start' is the rule whose test numbers are already published in plan §27 ('oracle-run-steady'), "
              "so its evaluation is a reproduction check (predictions must equal the stored `oracle-run-steady` "
              "folders to ≤ 1e-4 K), not a new number: C pm 0.54 ± 0.06 K² / 3.31 ± 0.08 K (lsq 0.80 ± 0.05 / 7.11 "
              "± 0.99); A' pm 1.29 ± 0.05 K² / 5.71 ± 0.19 K (lsq 0.99 ± 0.07 / 5.65 ± 0.19) — **the A' check is "
              "expected to FAIL on pm pooled MSE** (+0.30 K² against a seed noise of 0.07); B' 2 Hz pm 0.84 ± 0.13 / "
              "3.84 ± 0.04 (lsq 0.77 ± 0.06 / 4.96 ± 0.22), B' 0.25 Hz 4-target 0.80 ± 0.02 / 4.69 ± 0.25 (lsq 0.773 "
              "± 0.013 / 4.69 ± 0.25) — expected to fail narrowly on the B' MSEs. Mechanism (non-test table above): "
              "the standstill gain is carried by the hot-coolant starts (a class no test set contains), near-coolant "
              "standstill starts are mixed. **Check**: A' and B' not worse than lsq by more than the seed noise "
              "(ddof-0 std of the lsq metric over the 3 seeds) on pm pooled MSE, pm raw L∞, 4-target MSE / L∞ and "
              "(B') the 0.25-Hz 4-target MSE / L∞; reported either way."]
    else:
        L += ["", "**Expectations (stated now)**: fold C — only the test starts classified running change; A' / B' as "
              "classified above. **Check**: A' and B' not worse than lsq by more than the seed noise (ddof-0 std of the "
              "lsq metric over the 3 seeds) on pm pooled MSE, pm raw L∞ and (B') the 0.25-Hz 4-target MSE / L∞."]
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------
# train-f0
# ----------------------------------------------------------------------------------------------
def f0_jobs(which: str, variant: str | None) -> list[dict[str, Any]]:
    """Job list: 'select' = every candidate variant on the three fold-C seeds and the five CV models (excluding every
    test profile of C, A', B' from the f0 training profiles); 'final' = the selected variant + its two ablations on
    every fold and seed (the fold's full training set)."""
    jobs = []
    if which == "select":
        for v in F0_VARIANTS:
            for run, _, _, _, tag in restart_sets():
                jobs.append({"run": run, "variant": v, "ablation": None, "exclude": list(TEST_ALL),
                             "name": f"{run}__sel-{v}"})
    elif which == "final":
        if variant is None:
            raise SystemExit("final f0 training needs the selected variant (select-b first)")
        for fold in FOLDS:
            for run in HEADLINE[fold]:
                for abl in (None, "sw", "notemp"):
                    tag = variant if abl is None else f"{variant}-{abl}"
                    jobs.append({"run": run, "variant": variant, "ablation": abl, "exclude": [],
                                 "name": f"{run}__{tag}"})
    else:
        raise SystemExit(f"unknown job set {which!r}")
    return jobs


def cmd_train_one(args) -> int:
    doc = load_f0_yaml(CFG)
    cfg = f0_config_of(doc, args.variant, args.ablation)
    out = F0_DIR / args.name
    info = run_f0_training(RUNS / args.run, cfg, out, args.exclude or (), log=log)
    log(f"[train-one] {args.name}: {info['n_params']} params, {info['train_time_s']:.0f} s")
    return 0


def cmd_train_f0(args) -> int:
    variant = args.variant or load_select().get("B", {}).get("declared", {}).get("variant")
    jobs = [j for j in f0_jobs(args.set, variant) if not (F0_DIR / j["name"] / "f0.pt").exists()]
    log(f"[train-f0] {len(jobs)} jobs to run, {args.jobs} in parallel")
    F0_DIR.mkdir(parents=True, exist_ok=True)
    running: list[tuple[subprocess.Popen, dict, float, Any]] = []
    t_all = time.perf_counter()
    while jobs or running:
        while jobs and len(running) < args.jobs:
            j = jobs.pop(0)
            d = F0_DIR / j["name"]
            d.mkdir(parents=True, exist_ok=True)
            cmd = PY + [str(Path(__file__).resolve()), "train-one", "--run", j["run"], "--variant", j["variant"],
                        "--name", j["name"]]
            if j["ablation"]:
                cmd += ["--ablation", j["ablation"]]
            if j["exclude"]:
                cmd += ["--exclude"] + [str(x) for x in j["exclude"]]
            fh = open(d / "stdout.txt", "w")
            env = {**os.environ, "OMP_NUM_THREADS": str(load_f0_yaml(CFG)["base"].get("threads", 4))}
            running.append((subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO_ROOT, env=env), j,
                            time.perf_counter(), fh))
            log(f"  start {j['name']}")
        time.sleep(2.0)
        still = []
        for p, j, t, fh in running:
            if p.poll() is None:
                still.append((p, j, t, fh))
                continue
            fh.close()
            log(f"  done  {j['name']} rc={p.returncode} ({time.perf_counter() - t:.0f} s)")
        running = still
    log(f"[train-f0] finished ({time.perf_counter() - t_all:.0f} s)")
    return 0


# ----------------------------------------------------------------------------------------------
# select-b
# ----------------------------------------------------------------------------------------------
def cmd_select_b(args) -> int:
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    sel = load_select()
    if "A" not in sel:
        raise SystemExit("run select-a first")
    declared = sel["A"]["declared"]

    def fns_of(model, run):
        f0s = {f"f0:{v}": F0Init.load(F0_DIR / f"{run}__sel-{v}" / "f0.pt", model) for v in F0_VARIANTS}
        return rule_fns(model, f0s, declared)

    rows = []
    for run, pids, signal, rng_base, _ in restart_sets():
        log(f"[select-b] {run}: {signal}")
        rows += restart_rows(run, pids, rng_base, fns_of, signal)
    res = {}
    for name in ["lsq", "start", "run-steady", "free"] + [f"f0:{v}" for v in F0_VARIANTS]:
        res[name] = {m: criterion(rows, lambda r, n=name: n, metric=m)
                     for m in (SELECT_METRIC, "pm_linf", "pm_mse", "t4_mse", "t4_linf")}
    best = min(res[f"f0:{v}"][SELECT_METRIC]["J"] for v in F0_VARIANTS)
    params = {}
    for v in F0_VARIANTS:
        info = json.loads((F0_DIR / f"{HEADLINE['C'][0]}__sel-{v}" / "f0_info.json").read_text())
        params[v] = int(info["n_params"])
    cands = [v for v in F0_VARIANTS if res[f"f0:{v}"][SELECT_METRIC]["J"] <= best + F0_TIE_K]
    cands.sort(key=lambda v: (params[v], F0_VARIANTS.index(v)))
    chosen = cands[0]
    sel["B"] = {"time": stamp(), "restarts": rows, "criteria": res, "params": params, "declared": {"variant": chosen},
                "runtime_s": time.perf_counter() - t0, "tie_k": F0_TIE_K}
    save_select(sel)
    write_block("B", render_b(sel["B"], declared))
    log(f"[select-b] chosen {chosen} ({time.perf_counter() - t0:.0f} s)")
    return 0


def render_b(B: Mapping[str, Any], declared_a: Mapping[str, Any]) -> str:
    doc = load_f0_yaml(CFG)
    v = B["declared"]["variant"]
    cfg = f0_config_of(doc, v)
    res = B["criteria"]
    L = [f"### 0.B Learned initial-state estimator f0 (version \"SFAN-init\") — written {B['time']}", "",
         "State at writing: no f0 had been trained on any fold's full training set or evaluated on any test profile; "
         "the selection f0s below were trained on the training profiles of the fold-C headline seeds and of the five "
         "CV models, each WITHOUT any test profile of C, A', B' "
         f"({', '.join(map(str, TEST_ALL))}).", "",
         "**f0** (`thermal.models.sfan_init`): t = 0 information only — x = [(y0 − T_b(0)) / 20 K (4), φ(0) (14), "
         "P(0) (6, the frozen model's loss channels at φ(0))] → tanh hidden layer → 48 loss states in [0, 1] "
         "(`dense`: sigmoid per state; `mix`: s_k,j = λ_k P_j(0) + (1 − λ_k) h_j with λ, h sigmoid) and the low-passed "
         "corrections (r_max tanh on the four point rows, M_max sigmoid on the margin row); the boundary states are "
         "NOT outputs but the min-norm lsq fit to y0 given the predicted s and c̄ (the lsq rule's formula and ridge). "
         "Same information as the lsq rule; less than pfNDM's f0 (16 blocks of measured temperatures).", "",
         "**Training** (identical recipe for selection and final f0s): the finished model runs continuously from each "
         "training profile's start (lsq); one random t0 ≥ 5 min per minute of data; target = the model's own state "
         "before t0 (s, c̄). Loss = w_state L_state + w_pred L_pred, L_state = ½ [MSE(s)/Var(s) + mean_r "
         "MSE(c̄_r)/Var(c̄_r)], L_pred = 4-target MSE over the 30 min after a restart from the assembled state (measured "
         "targets) / the free run's MSE on the same windows. Both terms are 1 for the trivial reference (target mean; a "
         "model with the full input history), so unit weights mean equal relative importance — the state term keeps "
         "the slow loss states physical beyond the 30-min window, the prediction term aims at the scored error "
         f"including the boundary-fit consequences. Adam, lr {cfg.lr:g} (warm-up {cfg.warmup}, cosine to {cfg.min_lr:g}), "
         f"{cfg.iterations:,} iterations × {cfg.batch} samples, gradient clip {cfg.grad_clip:g}; model weights frozen.", "",
         "**Selection (declared before the evidence)**: the same restart set and criterion J as §0.A (pm robust L∞ "
         f"over the 30-min window; probe and CV means weighted ½ each); ties within {B['tie_k'] * 1000:.0f} mK → fewer "
         f"parameters, then the order {', '.join(F0_VARIANTS)}. Candidates: state distillation only (-s) and 1:1 "
         "(-sp) for both architectures; the prediction-only variants (-p) were dropped before any f0 selection evidence "
         "existed (compute budget).", "",
         "| rule | params | J pm robust L∞ [K] | probe [K] | CV [K] | session starts [K] | mid-session [K] | J pm raw L∞ [K] "
         "| J 4-target MSE [K²] |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    names = ["lsq", "start", "run-steady", "free"] + [f"f0:{x}" for x in F0_VARIANTS]
    lab = {"lsq": "lsq", "start": "declared start rule (§0.A)", "run-steady": "all-steady running start",
           "free": "free run, full input history (reference)"}
    for n in names:
        m = res[n][SELECT_METRIC]
        p = B["params"].get(n.split(":", 1)[1], "") if n.startswith("f0:") else ""
        nm = lab.get(n, n)
        if n == f"f0:{v}":
            nm = f"**{nm} (selected)**"
        L.append(f"| {nm} | {p} | {m['J']:.3f} | {m['probe']:.3f} | {m['cv']:.3f} | {m['start']:.3f} | {m['mid']:.3f} "
                 f"| {res[n]['pm_linf']['J']:.3f} | {res[n]['t4_mse']['J']:.3f} |")
    L += ["", f"**Declared f0 variant: `{v}`** ({cfg.kind}, hidden {cfg.hidden}, w_state {cfg.w_state:g}, w_pred "
          f"{cfg.w_pred:g}, {B['params'][v]} parameters). Final f0s: one per fold and seed, trained on the fold's full "
          "training set with this recipe (fold C: its 62 training profiles); ablations on the same recipe: `sw` (the "
          "stator-winding temperature is the only temperature input and the boundary fit uses the winding row only; "
          "baseline 'sw-lsq' = zero states + winding-only fit) and `notemp` (no temperature input; b = T_b(0); "
          "baseline 'cold').", "",
          "**Evaluation (pre-registered)**: (1) full-session protocol on C, A', B' with f0 at t = 0 → run folders "
          "`oracle-f0` (pooled MSE, raw L∞, robust L∞ after the 20-min burn-in, 4-target, B' also 0.25 Hz), ablations "
          "`sw-f0` / `sw-lsq` / `cold-f0`, and the declared start rule `oracle-start`; (2) the pfNDM window protocol on "
          "B' with f0 as the per-window re-initialisation (y0 = block mean of block j − 1, φ / T_c / T_a at step 8j; "
          "`scripts/09_pfndm_protocol.py` machinery): pooled 4-target MSE / L∞ against the free run 0.756 ± 0.018 K² / "
          "4.69 ± 0.25 K and pfNDM 0.903 K² / 6.59 K; (3) the restart probe on 58 / 71 with the final fold-C f0s.", "",
          "**Gate for calling f0 the declared comparable init in the plan** (all must hold; 'seed noise' = ddof-0 std of "
          "the lsq metric over the 3 seeds; differences = seed mean of f0 − seed mean of lsq):",
          "* G1 fold C pm raw L∞ ≤ 3.47 K (the all-steady 3.31 ± 0.08 K class: + 2 std);",
          "* G2 fold C after the burn-in not worse: pm robust L∞ after burn-in (max and mean over G) and pm pooled MSE "
          "within seed noise of lsq;",
          "* G3 A' and B' not worse than lsq beyond seed noise: pm pooled MSE, pm raw L∞, 4-target MSE / L∞ (B' at "
          "0.25 Hz);",
          "* G4 window protocol on B': f0's 4-target MSE ≤ the free run's 0.756 + its seed std 0.018 = 0.774 K².",
          "", "f0 uses only t = 0 information (the same as the lsq rule; pfNDM's f0 sees 16 blocks = 64 s of measured "
          "temperatures), so it stays comparable."]
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------
# evaluate
# ----------------------------------------------------------------------------------------------
def write_eval_run(primary: str, spec, data, tag: str, preds: Mapping[int, np.ndarray], init_arg: str,
                   oracle_rule: str, extra_files: Mapping[str, Path] | None = None, t_pred: float = 0.0) -> str:
    run_dir = RUNS / primary
    meta0 = json.loads((run_dir / "metrics.json").read_text())
    import yaml

    cfg0 = yaml.safe_load((run_dir / "config.yaml").read_text())
    name = spec.run_name(tag)
    run = RunDir(name, RUNS)
    meta = {k: v for k, v in meta0.items() if k not in ("splits", "targets")}
    meta.update({"run_name": name, "group": name.rsplit("__s", 1)[0], "init": tag, "init_arg": init_arg,
                 "oracle_rule": oracle_rule, "predict_time_s": t_pred, "evaluation_only": True,
                 "primary_run": primary})
    write_run(run, meta, {**(cfg0 or {}), "eval_init": tag, "command": " ".join(sys.argv)}, preds, data.evals,
              TARGET_COLUMNS, FOLD_DECIMATE.get(spec.fold))
    for f in ("log.csv", "learned_constants.json", "model.pt"):
        if (run_dir / f).exists():
            shutil.copyfile(run_dir / f, run.file(f))
    for dst, src in (extra_files or {}).items():
        shutil.copyfile(src, run.file(dst))
    return name


def declared_rules() -> tuple[dict[str, Any], str]:
    sel = load_select()
    if "A" not in sel or "B" not in sel:
        raise SystemExit("select-a and select-b must run first (pre-registration)")
    return sel["A"]["declared"], sel["B"]["declared"]["variant"]


EVAL_TAGS = ("oracle-start", "oracle-f0", "sw-f0", "sw-lsq", "cold-f0")


def evaluate_folders(log_=log, tags: Sequence[str] = EVAL_TAGS) -> dict[str, Any]:
    dA, v = declared_rules()
    out: dict[str, Any] = {}
    for fold in FOLDS:
        for primary in HEADLINE[fold]:
            model, spec, data = load_run(primary)
            stats = physical_scaling_stats()
            inputs = [prepare_with_sensors(data.raw[p.pid], p.pid, stats) for p in data.evals]
            f0d = {a: F0_DIR / f"{primary}__{v if a is None else f'{v}-{a}'}" for a in (None, "sw", "notemp")}
            need = {None: "oracle-f0", "sw": "sw-f0", "notemp": "cold-f0"}
            f0s = {a: F0Init.load(d / "f0.pt", model) for a, d in f0d.items() if need[a] in tags}
            jobs = [("oracle-start", lambda: predict_start_rule(model, inputs, dA["n_thr_rpm"], dA["i_thr_a"],
                                                                dA["steady_corrections"]),
                     f"start_rule_state(n_thr_rpm={dA['n_thr_rpm']}, i_thr_a={dA['i_thr_a']}, "
                     f"steady_corrections={dA['steady_corrections']})", "start-rule", None),
                    ("oracle-f0", lambda: predict_f0(model, f0s[None], inputs), f"f0 {v} (all four temperatures)",
                     "f0", f0d[None]),
                    ("sw-f0", lambda: predict_f0(model, f0s["sw"], inputs), f"f0 {v}-sw (stator winding only)",
                     "f0-sw", f0d["sw"]),
                    ("sw-lsq", lambda: predict_with_state_fn(
                        model, inputs, lambda p, tc, ta, y0: lsq_rows_state(model, p, tc, ta, y0, (1,))),
                     "zero states, boundary fit to the stator winding only", "lsq-sw", None),
                    ("cold-f0", lambda: predict_f0(model, f0s["notemp"], inputs), f"f0 {v}-notemp (no temperature)",
                     "f0-notemp", f0d["notemp"])]
            for tag, fn, arg, rule, d in jobs:
                if tag not in tags:
                    continue
                t = time.perf_counter()
                with torch.no_grad():
                    preds = fn()
                if tag == "oracle-start":
                    diff = start_vs_stored(primary, dA, preds)
                    out.setdefault(fold, {}).setdefault("start_vs_stored_max_abs_k", []).append(diff)
                    log_(f"[evaluate] {primary}: oracle-start vs stored {diff['stored']}: max |diff| "
                         f"{diff['max_abs_k']:.2e} K")
                    if diff["max_abs_k"] > 1e-4:
                        raise AssertionError(f"oracle-start does not reproduce {diff['stored']}: {diff}")
                extra = {"f0.pt": d / "f0.pt", "f0_log.csv": d / "log.csv", "f0_info.json": d / "f0_info.json"} \
                    if d is not None else None
                name = write_eval_run(primary, spec, data, tag, preds, arg, rule, extra, time.perf_counter() - t)
                out.setdefault(fold, {}).setdefault(tag, []).append(name)
                log_(f"[evaluate] {name} ({time.perf_counter() - t:.1f} s)")
    return out


def start_vs_stored(primary: str, declared: Mapping[str, Any], preds: Mapping[int, np.ndarray]) -> dict[str, Any]:
    """The declared start rule is the all-steady running start at every start (§0.A) -> its predictions must equal the
    stored step-9a ``oracle-run-steady`` folder of the same run (every evaluated profile, all four targets)."""
    if not (declared["n_thr_rpm"] < 0 and declared["steady_corrections"]):
        return {"stored": None, "max_abs_k": 0.0, "note": "non-degenerate rule: no stored counterpart"}
    stored = primary.replace("__oracle__", "__oracle-run-steady__")
    mx, n = 0.0, 0
    with np.load(RUNS / stored / "preds.npz") as z:
        for k in z.files:
            if not k.endswith("/yhat"):
                continue
            pid = int(k.split("/")[1][1:])
            mx = max(mx, float(np.abs(z[k] - preds[pid]).max()))
            n += 1
    return {"stored": stored, "max_abs_k": mx, "n_profiles": n}


def load_pfndm_module():
    name = "pfndm_protocol_09c_step11"
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "09_pfndm_protocol.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def window_session(mod, model, inp, fns: Mapping[str, Callable], stride: int = 1, batch: int = 512) -> dict[str, Any]:
    """pfNDM windows of one session (``mod`` = the step-9c module): {rule: WindowErrors} for the free run and every
    re-initialisation ``fns[rule](phi0, coolant0, ambient0, y0)`` (y0 = block mean of block j - 1, phi / T_c / T_a at
    2-Hz step 8j; the window then runs 1024 steps at 2 Hz and is block-averaged)."""
    starts = mod.pfndm_window_starts(inp.length, stride=stride)
    yb = mod.decimate_mean(inp.y, mod.FACTOR)
    run = mod.continuous_run(model, inp)
    yhb = mod.decimate_mean(run.yhat, mod.FACTOR)
    idx_b = starts[:, None] + np.arange(mod.HORIZON)[None, :]
    errs = {"free": mod.errors_from_blocks(starts, yhb[idx_b], yb[idx_b])}
    for rule, fn in fns.items():
        parts = []
        for k in range(0, len(starts), batch):
            j = starts[k:k + batch]
            t0 = j * mod.FACTOR
            idx = t0[:, None] + np.arange(mod.HORIZON * mod.FACTOR)[None, :]
            phi, tc, ta = (mod._t(inp.phi[idx]), mod._t(inp.temps[idx, 0]), mod._t(inp.temps[idx, 1]))
            st = fn(phi[:, 0], tc[:, 0], ta[:, 0], mod._t(yb[j - 1]))
            pred = model.forward_profiles(phi, tc, ta, None, init=st).y.double().numpy()
            parts.append(mod.errors_from_blocks(j, mod.block_means(pred), yb[idx_b[k:k + batch]]))
        errs[rule] = mod.concat_errors(parts)
    return {"errors": errs, "n_windows": int(starts.size)}


@torch.no_grad()
def window_protocol(log_=log, stride: int = 1, batch: int = 512) -> dict[str, Any]:
    """pfNDM window protocol on B' with f0 (and the declared start rule) as the per-window re-initialisation."""
    mod = load_pfndm_module()
    dA, v = declared_rules()
    per_seed = []
    for primary in HEADLINE["B_prime"]:
        model, spec, inputs = mod.load_run(primary)
        f0 = F0Init.load(F0_DIR / f"{primary}__{v}" / "f0.pt", model)
        fns = {"f0": lambda p, tc, ta, y0: f0(model, p, tc, ta, y0),
               "start": lambda p, tc, ta, y0: start_rule_state(model, p, tc, ta, y0, dA["n_thr_rpm"], dA["i_thr_a"],
                                                               dA["steady_corrections"])}
        errs: dict[str, dict[int, Any]] = {r: {} for r in ("free", *fns)}
        n_win = {}
        for pid, inp in inputs.items():
            res = window_session(mod, model, inp, fns, stride, batch)
            n_win[str(pid)] = res["n_windows"]
            for r, e in res["errors"].items():
                errs[r][pid] = e
        rows = {r: {"pooled": mod.pooled_metrics(e), "sessions": {str(p): mod.pooled_metrics({p: x}) for p, x in e.items()},
                    "horizon": mod.horizon_curve(e)} for r, e in errs.items()}
        per_seed.append({"run": primary, "seed": int(spec.seed), "rows": rows, "n_windows": n_win})
        log_(f"[window] {primary}: " + ", ".join(f"{r} {rows[r]['pooled']['mse_4t']:.3f} K² / "
                                                   f"{rows[r]['pooled']['linf_4t']:.2f} K" for r in rows))
    agg = {}
    for r in per_seed[0]["rows"]:
        agg[r] = {m: mod.mean_std([s["rows"][r]["pooled"][m] for s in per_seed]) for m in mod.METRICS}
        agg[r]["sessions"] = {p: {m: mod.mean_std([s["rows"][r]["sessions"][p][m] for s in per_seed])
                                  for m in mod.METRICS} for p in per_seed[0]["rows"][r]["sessions"]}
        curves = np.array([s["rows"][r]["horizon"]["mse_4t"] for s in per_seed])
        agg[r]["horizon_mse_4t"] = {"mean": curves.mean(0).tolist(), "std": curves.std(0).tolist()}
    ref = json.loads((REPO_ROOT / "reports" / "step9c_pfndm_protocol.json").read_text())["summary"]["free"]["pooled"]
    return {"per_seed": per_seed, "summary": agg, "stride_blocks": stride, "free_reference_9c": ref,
            "free_reproduced": bool(abs(agg["free"]["mse_4t"][0] - ref["mse_4t"][0]) < 1e-6
                                    and abs(agg["free"]["linf_4t"][0] - ref["linf_4t"][0]) < 1e-6),
            "pfndm": mod.PFNDM}


def probe_final(log_=log) -> dict[str, Any]:
    """Restart probe on 58 / 71 with the final fold-C f0s (and every reference rule)."""
    dA, v = declared_rules()
    rows = []
    for s, run in enumerate(HEADLINE["C"]):
        def fns_of(model, r):
            f0s = {f"f0:{a or 'all'}": F0Init.load(F0_DIR / f"{r}__{v if a is None else f'{v}-{a}'}" / "f0.pt", model)
                   for a in (None, "sw", "notemp")}
            fns = rule_fns(model, f0s, dA)
            fns["sw-lsq"] = lambda p, tc, ta, y0: lsq_rows_state(model, p, tc, ta, y0, (1,))
            fns["cold"] = lambda p, tc, ta, y0: model.init_state(p, tc, ta, "cold", y0)
            return fns
        rows += restart_rows(run, list(PROBE_PIDS), PROBE_RNG, fns_of, "probe")
        log_(f"[probe] {run} done")
    rules = sorted({r["rule"] for r in rows})
    summ = {}
    for rule in rules:
        rr = [r for r in rows if r["rule"] == rule]
        summ[rule] = {m: {"mean": float(np.mean([r[m] for r in rr])), "max": float(np.max([r[m] for r in rr])),
                          "start_mean": float(np.mean([r[m] for r in rr if r["t0"] == 0])),
                          "mid_mean": float(np.mean([r[m] for r in rr if r["t0"] > 0])),
                          "per_seed_mean": [float(np.mean([r[m] for r in rr if r["seed"] == s])) for s in SEEDS]}
                      for m in ("pm_linf_robust", "pm_linf", "pm_mse", "t4_mse", "t4_linf")}
    return {"rows": rows, "summary": summ}


@torch.no_grad()
def f0_cost(n_iter: int = 2000) -> dict[str, Any]:
    """Parameters, MACs and host timing of one f0 call + boundary fit (batch 1, fp32, 1 thread)."""
    _, v = declared_rules()
    primary = HEADLINE["C"][0]
    model, spec, data = load_run(primary)
    out = {}
    torch.set_num_threads(1)
    for a in (None, "sw", "notemp"):
        f0 = F0Init.load(F0_DIR / f"{primary}__{v if a is None else f'{v}-{a}'}" / "f0.pt", model)
        inp = inputs_of(data, [58])[58]
        p = torch.from_numpy(inp.phi[:1])
        tc, ta = torch.from_numpy(inp.temps[:1, 0]), torch.from_numpy(inp.temps[:1, 1])
        y0 = torch.from_numpy(inp.y[:1])
        for _ in range(50):
            f0(model, p, tc, ta, y0)
        t = time.perf_counter()
        for _ in range(n_iter):
            f0(model, p, tc, ta, y0)
        dt = (time.perf_counter() - t) / n_iter
        K, J = model.cfg.K, model.cfg.J
        n_rows = len(f0.cfg.rows)
        out[a or "all"] = {"n_params": f0.n_params, "macs_net": f0.macs,
                           "macs_p0": int(model.cfg.n_phi * model.cfg.loss_hidden + model.cfg.loss_hidden * (J - 1)),
                           "macs_fit": int(n_rows * K * J + n_rows * n_rows * K + n_rows * K) if n_rows else 0,
                           "host_time_per_call_s": dt, "floats": f0.n_params}
    return out


def cmd_evaluate(args) -> int:
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    res: dict[str, Any] = {"time": stamp()}
    if "start" in args.parts:
        res["folders_start"] = evaluate_folders(tags=("oracle-start", "sw-lsq"))
    if "folders" in args.parts:
        res["folders"] = evaluate_folders(tags=args.tags)
    if "window" in args.parts:
        res["window"] = window_protocol(stride=args.stride)
    if "probe" in args.parts:
        res["probe"] = probe_final()
    if "cost" in args.parts:
        res["cost"] = f0_cost()
        torch.set_num_threads(args.threads)
    old = json.loads(EVAL_JSON.read_text()) if EVAL_JSON.exists() else {}
    old.update(res)
    old["runtime_s"] = {**old.get("runtime_s", {}), "+".join(args.parts): time.perf_counter() - t0}
    EVAL_JSON.write_text(json.dumps(_jsonable(old), indent=1) + "\n", encoding="utf-8")
    log(f"[evaluate] wrote {EVAL_JSON} ({time.perf_counter() - t0:.0f} s)")
    return 0


# ----------------------------------------------------------------------------------------------
# collect
# ----------------------------------------------------------------------------------------------
TAGS = ("oracle", "oracle-start", "oracle-f0", "oracle-run-steady", "oracle-run", "oracle-pm", "sw-lsq", "sw-f0",
        "cold", "cold-f0")
TAG_LABEL = {"oracle": "lsq (declared comparable, §14)", "oracle-start": "**oracle-start** (declared rule, §0.A)",
             "oracle-f0": "**oracle-f0** (learned f0, §0.B)", "oracle-run-steady": "all-steady running start (post hoc, §27)",
             "oracle-run": "running start, c̄ = 0 (declared §26)", "oracle-pm": "pm rule (rotor-only fit)",
             "sw-lsq": "winding only: zero states + winding fit", "sw-f0": "winding only: f0-sw",
             "cold": "no temperature: cold", "cold-f0": "no temperature: f0-notemp"}
FIELDS = ("pooled_mse", "linf_max", "rbi_max", "rbi_mean", "t4_pooled_mse", "t4_linf_max")


def run_row(fold: str, tag: str, seed: int, split: str = "test") -> dict[str, float] | None:
    from thermal.eval.ensemble import headline_row

    d = RUNS / HEADLINE[fold][seed].replace("__oracle__", f"__{tag}__")
    if not (d / "metrics.json").exists():
        return None
    m = json.loads((d / "metrics.json").read_text())
    if split not in m["splits"]:
        return None
    return headline_row(m["splits"], split)


def per_profile_linf(fold: str, tag: str, seed: int) -> dict[int, float]:
    d = RUNS / HEADLINE[fold][seed].replace("__oracle__", f"__{tag}__")
    out = {}
    with np.load(d / "preds.npz") as z:
        for pid in TESTS[fold]:
            y, yh = z[f"test/p{pid:03d}/y"][:, 0], z[f"test/p{pid:03d}/yhat"][:, 0]
            out[pid] = float(np.abs(yh - y).max())
    return out


def per_profile_errors(fold: str, tag: str, seed: int, first_s: float = 1800.0) -> dict[int, dict[str, float]]:
    """Per test profile: pm MSE over the session, the first ``first_s`` and the rest; 4-target MSE; worst pm error and
    its time (raw)."""
    d = RUNS / HEADLINE[fold][seed].replace("__oracle__", f"__{tag}__")
    n = int(round(first_s / TS))
    out = {}
    with np.load(d / "preds.npz") as z:
        for pid in TESTS[fold]:
            y, yh = z[f"test/p{pid:03d}/y"].astype(np.float64), z[f"test/p{pid:03d}/yhat"].astype(np.float64)
            e = yh - y
            i = int(np.argmax(np.abs(e[:, 0])))
            out[pid] = {"pm_mse": float(np.mean(e[:, 0] ** 2)), "pm_mse_first30": float(np.mean(e[:n, 0] ** 2)),
                        "pm_mse_rest": float(np.mean(e[n:, 0] ** 2)), "t4_mse": float(np.mean(e ** 2)),
                        "pm_worst_k": float(e[i, 0]), "pm_worst_t_s": i * TS}
    return out


def ms(vals: Sequence[float]) -> list[float]:
    v = np.asarray([x for x in vals if x is not None], dtype=np.float64)
    return [float(v.mean()), float(v.std())] if v.size else [math.nan, math.nan]


def cmd_collect(args) -> int:
    sel, ev = load_select(), (json.loads(EVAL_JSON.read_text()) if EVAL_JSON.exists() else {})
    dA, v = declared_rules()
    T: dict[str, Any] = {"declared": {"start_rule": dA, "f0_variant": v}, "folds": {}}
    for fold in FOLDS:
        F: dict[str, Any] = {}
        for tag in TAGS:
            for split in ("test", "test@0.25Hz"):
                rows = [run_row(fold, tag, s, split) for s in SEEDS]
                if any(r is None for r in rows):
                    continue
                F.setdefault(tag, {})[split] = {k: ms([r[k] for r in rows]) for k in FIELDS} | {
                    "per_seed": {k: [r[k] for r in rows] for k in FIELDS}}
            if tag in F:
                F[tag]["per_profile_linf"] = {str(p): ms([per_profile_linf(fold, tag, s)[p] for s in SEEDS])
                                              for p in TESTS[fold]}
                pe = [per_profile_errors(fold, tag, s) for s in SEEDS]
                F[tag]["per_profile_errors"] = {str(p): {k: ms([x[p][k] for x in pe]) for k in pe[0][p]}
                                                for p in TESTS[fold]}
        T["folds"][fold] = F
    # gates / checks
    def worse(fold, tag, key, split="test"):
        a, b = T["folds"][fold].get(tag, {}).get(split), T["folds"][fold]["oracle"].get(split)
        if a is None or b is None:
            return None
        d = a[key][0] - b[key][0]
        return {"delta": d, "noise": b[key][1], "not_worse": bool(d <= b[key][1] + 1e-12)}

    checks: dict[str, Any] = {}
    for tag in ("oracle-start", "oracle-f0"):
        c = {}
        for fold in ("A_prime", "B_prime"):
            for key in ("pooled_mse", "linf_max", "t4_pooled_mse", "t4_linf_max"):
                c[f"{fold}/{key}"] = worse(fold, tag, key)
            if fold == "B_prime":
                for key in ("t4_pooled_mse", "t4_linf_max"):
                    c[f"{fold}/{key}@0.25Hz"] = worse(fold, tag, key, "test@0.25Hz")
        for key in ("rbi_max", "rbi_mean", "pooled_mse"):
            c[f"C/{key}"] = worse("C", tag, key)
        checks[tag] = c
    g = {}
    f0c = T["folds"]["C"].get("oracle-f0", {}).get("test")
    if f0c:
        g["G1"] = {"value": f0c["linf_max"][0], "bound": 3.47, "pass": bool(f0c["linf_max"][0] <= 3.47)}
        g["G2"] = {"checks": {k: checks["oracle-f0"][f"C/{k}"] for k in ("rbi_max", "rbi_mean", "pooled_mse")}}
        g["G2"]["pass"] = all(x["not_worse"] for x in g["G2"]["checks"].values())
        g3 = {k: x for k, x in checks["oracle-f0"].items() if k.startswith(("A_prime", "B_prime")) and x is not None}
        g["G3"] = {"checks": g3, "pass": all(x["not_worse"] for x in g3.values())}
    if "window" in ev:
        w = ev["window"]["summary"]
        g["G4"] = {"value": w["f0"]["mse_4t"][0], "bound": 0.774, "pass": bool(w["f0"]["mse_4t"][0] <= 0.774)}
    if g:
        g["all_pass"] = all(x.get("pass") for x in g.values() if isinstance(x, dict) and "pass" in x)
    T["checks"] = checks
    T["gate"] = g
    if "window" in ev:
        T["window"] = {r: {k: ev["window"]["summary"][r][k] for k in ("mse_4t", "linf_4t", "mse_pm", "linf_pm",
                                                                      "sessions")}
                       for r in ev["window"]["summary"]}
        T["window_free_reproduced"] = ev["window"]["free_reproduced"]
        T["window_horizon"] = {r: ev["window"]["summary"][r]["horizon_mse_4t"] for r in ev["window"]["summary"]}
    if "probe" in ev:
        T["probe"] = ev["probe"]["summary"]
    if "cost" in ev:
        T["cost"] = ev["cost"]
    T["selection"] = {"A": {k: sel["A"][k] for k in ("chosen", "declared", "fixed_rules", "subpopulations", "time")},
                      "B": {k: sel["B"][k] for k in ("criteria", "params", "declared", "time")}}
    T["selection"]["A"]["grid_top"] = sorted(sel["A"]["grid"], key=lambda x: x["J"])[:12]
    T["f0_training"] = {}
    for fold in FOLDS:
        for run in HEADLINE[fold]:
            for a in (None, "sw", "notemp"):
                name = f"{run}__{v if a is None else f'{v}-{a}'}"
                p = F0_DIR / name / "f0_info.json"
                if p.exists():
                    info = json.loads(p.read_text())
                    hist = list(csv_rows(F0_DIR / name / "log.csv"))
                    T["f0_training"][name] = {k: info.get(k) for k in ("n_samples", "n_profiles", "n_params", "macs",
                                                                       "train_time_s", "free_window_mse_k2")}
                    if hist:
                        T["f0_training"][name]["final"] = {k: float(hist[-1][k]) for k in ("l_state", "l_pred",
                                                                                           "loss")}
    TABLES.with_suffix(".json").write_text(json.dumps(_jsonable(T), indent=1) + "\n", encoding="utf-8")
    TABLES.with_suffix(".md").write_text(render_tables(T), encoding="utf-8")
    log(f"[collect] wrote {TABLES.with_suffix('.json')} / .md")
    return 0


def csv_rows(path: Path):
    import csv

    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def f2(v: Sequence[float] | None, nd: int = 2) -> str:
    if v is None or (isinstance(v, (list, tuple)) and (len(v) < 2 or v[0] is None or not np.isfinite(v[0]))):
        return "–"
    return f"{v[0]:.{nd}f} ± {v[1]:.{nd}f}"


def render_tables(T: Mapping[str, Any]) -> str:
    dA, v = T["declared"]["start_rule"], T["declared"]["f0_variant"]
    L = ["# Step 11 tables (generated by `scripts/11_start_rule.py collect`)", "",
         f"Declared start rule: running ⇔ |n(0)| > {fmt_thr(dA['n_thr_rpm'])} rpm or i_s(0) > {fmt_thr(dA['i_thr_a'])} "
         f"A → running start (correction {'steady' if dA['steady_corrections'] else '0'}), else lsq. Declared f0 "
         f"variant: `{v}`. Test profiles, rotor pm unless '4-target'; mean ± std (ddof 0) over 3 seeds; pooled MSE in "
         "K², L∞ in K; 'robust >20 min' = spike-robust L∞ after the 20-min burn-in (max / mean over the test "
         "profiles); 4-target L∞ = max over targets.", "",
         "## 1. Declared-rule table per fold (full sessions)", ""]
    for fold in FOLDS:
        F = T["folds"][fold]
        L += [f"### {LABEL[fold]} (test {', '.join(map(str, TESTS[fold]))})", "",
              "| init rule | pm MSE | pm L∞ | pm robust >20 min max | mean | 4-target MSE | 4-target L∞ |"
              + (" 4-target MSE 0.25 Hz | 4-target L∞ 0.25 Hz |" if fold == "B_prime" else ""),
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |" + (" ---: | ---: |" if fold == "B_prime" else "")]
        for tag in TAGS:
            if tag not in F or "test" not in F[tag]:
                continue
            r = F[tag]["test"]
            row = (f"| {TAG_LABEL[tag]} | {f2(r['pooled_mse'])} | {f2(r['linf_max'])} | {f2(r['rbi_max'])} | "
                   f"{f2(r['rbi_mean'])} | {f2(r['t4_pooled_mse'])} | {f2(r['t4_linf_max'])} |")
            if fold == "B_prime":
                q = F[tag].get("test@0.25Hz")
                row += f" {f2(q['t4_pooled_mse'], 3) if q else '–'} | {f2(q['t4_linf_max']) if q else '–'} |"
            L.append(row)
        L += ["", "pm raw L∞ per test profile:", "",
              "| init rule | " + " | ".join(str(p) for p in TESTS[fold]) + " |",
              "| --- | " + " | ".join("---:" for _ in TESTS[fold]) + " |"]
        for tag in TAGS:
            if tag in F and "per_profile_linf" in F[tag]:
                L.append(f"| {TAG_LABEL[tag]} | " + " | ".join(f2(F[tag]["per_profile_linf"][str(p)])
                                                               for p in TESTS[fold]) + " |")
        L += ["", "pm MSE per test profile: whole session / first 30 min / rest [K²]:", "",
              "| init rule | " + " | ".join(str(p) for p in TESTS[fold]) + " |",
              "| --- | " + " | ".join("---:" for _ in TESTS[fold]) + " |"]
        for tag in ("oracle", "oracle-start", "oracle-f0", "sw-lsq", "sw-f0", "cold", "cold-f0"):
            if tag in F and "per_profile_errors" in F[tag]:
                pe = F[tag]["per_profile_errors"]
                L.append(f"| {TAG_LABEL[tag]} | " + " | ".join(
                    f"{pe[str(p)]['pm_mse'][0]:.2f} / {pe[str(p)]['pm_mse_first30'][0]:.2f} / "
                    f"{pe[str(p)]['pm_mse_rest'][0]:.2f}" for p in TESTS[fold]) + " |")
        L.append("")
    L += ["## 2. Checks and gate (seed mean of rule − seed mean of lsq vs the lsq seed std)", ""]
    for tag, c in T["checks"].items():
        L += [f"**{tag}**:", "", "| metric | Δ vs lsq | seed noise | not worse |", "| --- | ---: | ---: | --- |"]
        for k, x in c.items():
            if x is not None:
                L.append(f"| {k} | {x['delta']:+.3f} | {x['noise']:.3f} | {'yes' if x['not_worse'] else 'NO'} |")
        L.append("")
    if T.get("gate"):
        gg = T["gate"]
        L += ["Gate for f0 (pre-registered, report §0.B):", ""]
        for k in ("G1", "G2", "G3", "G4"):
            if k in gg:
                x = gg[k]
                val = f"{x['value']:.3f} (bound {x['bound']})" if "value" in x else ""
                L.append(f"* {k}: {'PASS' if x['pass'] else 'FAIL'} {val}")
        L += [f"* all: {'PASS' if gg.get('all_pass') else 'FAIL'}", ""]
    if "window" in T:
        W = T["window"]
        L += ["## 3. pfNDM window protocol on B' (stride 1 block, 6,637 windows, 4-target pooled over windows × 128 "
              "horizons × 4 targets)", "", "| re-initialisation | 4-target MSE [K²] | 4-target L∞ [K] | pm MSE [K²] | "
              "pm L∞ [K] |", "| --- | ---: | ---: | ---: | ---: |"]
        lab = {"free": "free run (lsq at t = 0), no re-init", "f0": "**f0 re-init every window**",
               "start": "declared start rule re-init every window"}
        for r in ("f0", "start", "free"):
            if r in W:
                L.append(f"| {lab[r]} | {f2(W[r]['mse_4t'], 3)} | {f2(W[r]['linf_4t'])} | {f2(W[r]['mse_pm'], 3)} | "
                         f"{f2(W[r]['linf_pm'])} |")
        L += ["| pfNDM (published, 5 seeds, torque input) | 0.903 | 6.59 | – | – |",
              "| step 9c: steady re-init / min-change reset | 3.619 / 0.782 | 17.95 / 7.91 | | |", "",
              f"Free run reproduces step 9c: {'yes' if T.get('window_free_reproduced') else 'NO'}.", "",
              "Per session (4-target MSE / L∞):", "", "| re-init | 65 | 72 |", "| --- | --- | --- |"]
        for r in ("f0", "start", "free"):
            if r in W:
                s = W[r]["sessions"]
                L.append(f"| {r} | {f2(s['65']['mse_4t'], 3)} / {f2(s['65']['linf_4t'])} | "
                         f"{f2(s['72']['mse_4t'], 3)} / {f2(s['72']['linf_4t'])} |")
        H = T["window_horizon"]
        L += ["", "MSE per horizon (4-target):", "", "| h [blocks] | " + " | ".join(r for r in ("f0", "start", "free")
                                                                               if r in H) + " |",
              "| ---: | " + " | ".join("---:" for r in ("f0", "start", "free") if r in H) + " |"]
        for h in (1, 2, 4, 8, 16, 32, 64, 128):
            L.append(f"| {h} | " + " | ".join(f"{H[r]['mean'][h - 1]:.3f}" for r in ("f0", "start", "free") if r in H)
                     + " |")
        L.append("")
    if "probe" in T:
        P = T["probe"]
        L += ["## 4. Restart probe on 58 / 71 (fold-C seeds, final f0s; t0 = 0 + 40 random t0 per profile; 30-min "
              "window; mean over 246 restarts)", "", "| rule | pm robust L∞ mean | max | session starts | mid-session | "
              "pm raw L∞ mean | 4-target MSE mean |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in ("lsq", "start", "run-steady", "run", "f0:all", "sw-lsq", "f0:sw", "cold", "f0:notemp", "free"):
            if r in P:
                x = P[r]
                L.append(f"| {r} | {x['pm_linf_robust']['mean']:.3f} | {x['pm_linf_robust']['max']:.2f} | "
                         f"{x['pm_linf_robust']['start_mean']:.3f} | {x['pm_linf_robust']['mid_mean']:.3f} | "
                         f"{x['pm_linf']['mean']:.3f} | {x['t4_mse']['mean']:.3f} |")
        L.append("")
    if "cost" in T:
        L += ["## 5. f0 size and inference cost (fold C seed 0; host fp32, batch 1, 1 thread)", "",
              "| f0 | params | MACs net | MACs P(0) (loss net) | MACs boundary fit | host time per call |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for a, x in T["cost"].items():
            L.append(f"| {a} | {x['n_params']} | {x['macs_net']} | {x['macs_p0']} | {x['macs_fit']} | "
                     f"{x['host_time_per_call_s'] * 1e6:.0f} µs |")
        L.append("")
    S = T["selection"]
    L += ["## 6. Selection evidence (non-test; full detail in `reports/step11_select.json`)", "",
          f"Part A ({S['A']['time']}): declared {S['A']['declared']}; J {S['A']['chosen']['J']:.3f} K.", "",
          "| rule on every restart | J [K] | probe [K] | CV [K] |", "| --- | ---: | ---: | ---: |"]
    for name, m in S["A"]["fixed_rules"].items():
        L.append(f"| {name} | {m['J']:.3f} | {m['probe']:.3f} | {m['cv']:.3f} |")
    L += ["", f"Part B ({S['B']['time']}): declared {S['B']['declared']}.", "",
          "| rule | params | J pm robust L∞ [K] | probe [K] | CV [K] | J 4-target MSE [K²] |",
          "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, m in S["B"]["criteria"].items():
        p = S["B"]["params"].get(name.split(":", 1)[1], "") if name.startswith("f0:") else ""
        L.append(f"| {name} | {p} | {m['pm_linf_robust']['J']:.3f} | {m['pm_linf_robust']['probe']:.3f} | "
                 f"{m['pm_linf_robust']['cv']:.3f} | {m['t4_mse']['J']:.3f} |")
    L += ["", "## 7. f0 trainings (final)", "", "| f0 | samples | params | final L_state | final L_pred | time [s] |",
          "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, x in T["f0_training"].items():
        fin = x.get("final", {})
        L.append(f"| {name.replace('__dg-slew1', '')} | {x['n_samples']} | {x['n_params']} | "
                 f"{fin.get('l_state', math.nan):.3f} | {fin.get('l_pred', math.nan):.3f} | {x['train_time_s']:.0f} |")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("select-a")
    a.add_argument("--threads", type=int, default=4)
    s2 = sub.add_parser("select-a-sensitivity")
    s2.add_argument("--threads", type=int, default=2)
    b = sub.add_parser("select-b")
    b.add_argument("--threads", type=int, default=4)
    t = sub.add_parser("train-f0")
    t.add_argument("--set", choices=("select", "final"), required=True)
    t.add_argument("--variant", default=None)
    t.add_argument("--jobs", type=int, default=4)
    o = sub.add_parser("train-one")
    o.add_argument("--run", required=True)
    o.add_argument("--variant", required=True)
    o.add_argument("--ablation", default=None)
    o.add_argument("--name", required=True)
    o.add_argument("--exclude", nargs="*", type=int, default=[])
    e = sub.add_parser("evaluate")
    e.add_argument("--parts", nargs="*", default=["folders", "window", "probe", "cost"],
                   choices=("start", "folders", "window", "probe", "cost"))
    e.add_argument("--tags", nargs="*", default=list(EVAL_TAGS), choices=EVAL_TAGS)
    e.add_argument("--stride", type=int, default=1)
    e.add_argument("--threads", type=int, default=4)
    sub.add_parser("collect")
    args = ap.parse_args(argv)
    return {"select-a": cmd_select_a, "select-a-sensitivity": cmd_select_a_sensitivity, "select-b": cmd_select_b, "train-f0": cmd_train_f0, "train-one": cmd_train_one,
            "evaluate": cmd_evaluate, "collect": cmd_collect}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
