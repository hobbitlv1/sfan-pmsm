"""Step 15 (R-B2): the fold-D confirmation of the rest-trained start rule ``f0-rest`` (f0 variant
``dense5-sp-rest`` with temps all, the 36.11 recipe unchanged) against lsq, on both variants ``v3d-v1`` (the lineage of
the 36.13 checkpoints and of the deployed model) and ``v3d-rpos`` (the adopted default), each against its own lsq
seeds. The pure part of ``scripts/15_f0_rest.py`` ``train --set foldD`` / ``test-read-d``: job table, f0 checks,
per-folder rows and the pre-registered decision rule. No model is run here.

**Runs and folders.** Run ``confirm.d_run_name(variant, 'oracle', seed)`` = ``sfan__<variant>__D__oracle__dg-slew1__s
<seed>``, seeds 0-2; its f0 ``<run>__dense5-sp-rest`` (``reports/runs/_step11_f0/``) is distilled on D's 59 training
profiles (the eight ``D_TEST`` sessions excluded twice: absent from the fold's training split and listed in
``exclude``; val 71 and HPO 58 are not in the training split). Evaluation folders read: ``oracle`` (lsq, the runner's
``oracle-lsq``), ``cold`` (both written by the training run) and ``oracle-f0rest`` (written by ``test-read-d``).

**Rows (``folder_rows``).** ``confirm.score_folder`` (spec fold D, ``guard_split`` / ``check_fold_d_rows``: test rows
only, D sessions only, no C / A' / B' test session; the cached rotor label must equal the stored ``y``; the recomputed
per-session metrics must equal ``per_profile.csv``) gives the rotor ``session_metrics`` per D session; on top:

* the six headline fields of ``ensemble.headline_row(metrics.json['splits'], 'test')`` (``HEADLINE_KEYS``), checked
  against the same fields recomputed from ``preds.npz`` (``evaluate.evaluate_predictions``; ``STORED_TOL``);
* ``first20_mae``, ``first20_max_abs``, ``first20_n`` per session and the pooled ``first20_mae`` (weighted by
  ``first20_n``) and ``first20_max_abs`` (nan-aware max over the sessions);
* the 0.25 Hz values ``pooled_mse_025``, ``t4_pooled_mse_025``, ``t4_linf_max_025`` (+ ``linf_max_025``, reported).

The stator labels (columns 2-4) are the stored ``y`` of ``preds.npz`` (written by ``evaluate.write_run`` from the
cached profiles); only the rotor column is compared with the cache, the 4-target values are cross-checked against
``metrics.json``.

**Decision rule (``decide_d``; the specification, the §34 larger-sd form, ``confirm.larger_sd``: difference of the 3-seed
means against the larger of the two seed sds, ddof 0; lower is better on every key).**

* D1 -- pooled pm raw L-inf (``linf_max``): ``better`` passes; ``indistinguishable`` passes only if nothing is to
  fix (lsq's own first-20-min max |e| does not exceed its after-burn-in robust maximum ``rbi`` on any D session,
  seed means); ``worse`` fails.
* D2 -- pooled first-20-min pm MAE (``first20_mae``): ``better`` or ``indistinguishable`` passes.
* D3 -- not worse on each of ``pooled_mse``, ``t4_pooled_mse`` (2 Hz), ``pooled_mse_025``, ``t4_pooled_mse_025``.
* D4 -- ``t4_linf_max`` (2 Hz) not worse.

**Readings fixed in code before the read** (the plan text leaves them open; ``READINGS`` is printed in the report):

1. first-20-min max |e| = the robust convention of ``saved_state.window_metrics`` (med5 reference of the whole label,
   spike-masked samples excluded; the project's convention for maxima inside windows): the nan-aware max of the
   ``w0-1``, ``w1-5``, ``w5-20`` robust maxima of ``confirm.session_metrics`` (equal to the [0, 20) min window, asserted).
2. first-20-min MAE = the plain MAE over every sample of [0, 20) min (the first 2,400 samples at 2 Hz, the whole
   session when shorter), pooled sample-weighted by the window sample counts.
3. 0.25 Hz = the fold-B' convention (``train.sfan_runner.FOLD_DECIMATE``): ``evaluate.evaluate_predictions`` with
   ``decimate_splits={'test': 8}`` on the stored y / yhat (non-overlapping 8-sample block means of label and
   prediction, incomplete last block dropped, burn-in kept in seconds) -> ``headline_row(summary, 'test@0.25Hz')``.
4. Nothing to fix (D1): per D session, lsq's seed-mean ``first20_max_abs`` <= lsq's seed-mean ``rbi``; a session whose
   ``rbi`` is NaN (shorter than the 20-min burn-in) is skipped and listed; a NaN ``first20_max_abs`` (every first-20-min
   sample spike-masked) fails the condition; with no evaluable session the condition fails.
5. A non-finite comparison (class ``n/a``) fails every gate (never better, never "not worse").
6. ``stator_only_d3_failure`` = D1, D2 and D4 pass, both pm keys of D3 are not worse and D3 fails on at least one
   4-target key (the plan names D1-D2 and "D3 fails on the stator targets alone"; D4 passing is required here, a D4
   failure being outside "stator targets alone" of D3). It records the outcome "rotor better, stator cost confirmed"
   that the plan leaves to the owner's recorded judgment; it never counts as a pass.
7. Both variants (``decide_both``): ``adopt`` = every required variant read and passing D1-D4; the combined
   ``stator_only_d3_failure`` = not adopted, every required variant read, and each one either passing all four gates or
   failing with a stator-only D3 failure.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from thermal.eval import confirm as C
from thermal.eval import pilot as P
from thermal.eval.ensemble import headline_row
from thermal.eval.evaluate import EvalProfile, evaluate_predictions
from thermal.eval.metrics import FAILED_STATUSES, TARGETS, compute_spike_mask, median5
from thermal.eval.saved_state import WINDOWS_MIN, window_metrics
from thermal.train.logging import run_complete

#: Variants (both must pass) and the seeds.
VARIANTS: tuple[str, ...] = ("v3d-v1", "v3d-rpos")
SEEDS: tuple[int, ...] = (0, 1, 2)
#: f0 variant (configs/init/f0.yaml) and the evaluation-folder tag of the rule.
REST: str = "dense5-sp-rest"
TAG: str = "oracle-f0rest"
#: Evaluation folders per run (folder tag -> label): lsq, cold, f0-rest.
INITS: dict[str, str] = {"oracle": "lsq", "cold": "cold", TAG: "f0-rest"}
#: Fold D: training profiles (the 69 sessions minus 8 test, val 71, HPO 58) and the non-test profiles never trained on.
N_TRAIN: int = 59
NOT_TRAINED: tuple[int, ...] = (58, 71)
#: The 36.11 recipe of ``dense5-sp-rest`` as stored in ``f0_info.json`` ['f0_config'].
F0_EXPECT: dict[str, Any] = {"kind": "dense", "hidden": 5, "temps": "all", "t0_zero_frac": 0.33, "iterations": 1500,
                             "w_state": 1.0, "w_pred": 1.0, "threads": 2}
#: 0.25 Hz: 8-sample block means at 2 Hz (``sfan_runner.FOLD_DECIMATE`` of fold B').
DEC_FACTOR: int = 8
SPLIT_025: str = "test@0.25Hz"
FIRST20: str = "0-20"
#: Headline fields (= ``11_start_rule.FIELDS``), first-20-min and 0.25 Hz values of a folder row.
HEADLINE_KEYS: tuple[str, ...] = ("pooled_mse", "linf_max", "rbi_max", "rbi_mean", "t4_pooled_mse", "t4_linf_max")
FIRST20_KEYS: tuple[str, ...] = ("first20_mae", "first20_max_abs")
F025_KEYS: tuple[str, ...] = ("pooled_mse_025", "t4_pooled_mse_025", "t4_linf_max_025", "linf_max_025")
ROW_KEYS: tuple[str, ...] = HEADLINE_KEYS + FIRST20_KEYS + F025_KEYS
#: Per-session keys summarised over seeds.
SESSION_KEYS: tuple[str, ...] = C.SESSION_KEYS + ("first20_mae", "first20_max_abs", "first20_n")
#: Gates: key(s) per gate.
D1_KEY, D2_KEY, D4_KEY = "linf_max", "first20_mae", "t4_linf_max"
D3_PM: tuple[str, ...] = ("pooled_mse", "pooled_mse_025")
D3_T4: tuple[str, ...] = ("t4_pooled_mse", "t4_pooled_mse_025")
D3_KEYS: tuple[str, ...] = ("pooled_mse", "t4_pooled_mse", "pooled_mse_025", "t4_pooled_mse_025")
GATE_TEXT: dict[str, str] = {
    "D1": "pooled pm raw L∞ better than lsq; indistinguishable passes only with nothing to fix",
    "D2": "pooled first-20-min pm MAE better or indistinguishable",
    "D3": "pm and 4-target pooled MSE at 2 Hz and 0.25 Hz not worse",
    "D4": "4-target raw L∞ (2 Hz) not worse",
}
#: Readings fixed in code before the read (module docstring), printed in the report.
READINGS: tuple[str, ...] = (
    "first-20-min max |e| = robust convention of `saved_state.window_metrics` (med5 reference, spike-masked): the "
    "nan-aware max of the w0-1, w1-5, w5-20 robust maxima (= the [0, 20) min window)",
    "first-20-min MAE = plain MAE over every sample of [0, 20) min (2,400 samples; the whole session when shorter), "
    "pooled sample-weighted",
    "0.25 Hz = the B' convention: `evaluate.evaluate_predictions(..., decimate_splits={'test': 8})` on the stored y / "
    "yhat (non-overlapping 8-sample block means of label and prediction), `headline_row(summary, 'test@0.25Hz')`",
    "nothing to fix (D1) = on every D session lsq's seed-mean first-20-min max |e| <= its seed-mean robust max after "
    "the burn-in; sessions shorter than the burn-in (rbi NaN) skipped and listed; a NaN first-20-min max fails it",
    "a non-finite comparison (n/a) fails every gate",
    "stator-only D3 failure = D1, D2, D4 pass, both pm D3 keys not worse, D3 fails on a 4-target key (owner's "
    "judgment, never a pre-registered pass)",
    "adopt = both variants read and passing D1-D4; combined stator-only flag = not adopted and each variant either "
    "passing or failing with a stator-only D3 failure",
)


# ----------------------------------------------------------------------------------------------
# jobs, run checks, f0 checks
# ----------------------------------------------------------------------------------------------
def f0_name(run: str) -> str:
    """f0 folder of a fold-D run (the step-11 layout ``<run>__<variant>``)."""
    return f"{run}__{REST}"


def eval_name(variant: str, seed: int, init: str) -> str:
    """Evaluation folder of ``init`` (``INITS``) of a fold-D run."""
    if init not in INITS:
        raise ValueError(f"unknown init {init!r}")
    return C.d_run_name(variant, init, seed)


def _check_variants(variants: Iterable[str]) -> list[str]:
    vs = list(dict.fromkeys(variants))
    bad = [v for v in vs if v not in VARIANTS]
    if bad or not vs:
        raise ValueError(f"fold-D variants {bad or vs} not in {VARIANTS}")
    return vs


def foldd_jobs(variants: Sequence[str] = VARIANTS, seeds: Sequence[int] = SEEDS) -> list[dict[str, Any]]:
    """The fold-D f0 trainings (``scripts/15_f0_rest.py`` job rows): per variant and seed, run
    ``d_run_name(variant, 'oracle', seed)``, f0 variant ``dense5-sp-rest``, no ablation, exclude = sorted(D_TEST)."""
    jobs = []
    for v in _check_variants(variants):
        for s in seeds:
            run = C.d_run_name(v, "oracle", int(s))
            jobs.append({"run": run, "variant": REST, "ablation": None, "name": f0_name(run),
                         "exclude": sorted(C.D_TEST)})
    return jobs


def parse_d_run(run: str) -> tuple[str, int]:
    """(variant, seed) of a fold-D primary run name (``d_run_name(variant, 'oracle', seed)``); ValueError otherwise."""
    parts = run.split("__")
    if len(parts) != 6 or parts[0] != "sfan" or parts[2] != "D" or parts[3] != "oracle" or not parts[5].startswith("s"):
        raise ValueError(f"{run!r} is not a fold-D primary run name")
    v, s = parts[1], int(parts[5][1:])
    if C.d_run_name(v, "oracle", s) != run:
        raise ValueError(f"{run!r} is not a fold-D primary run name")
    return v, s


def missing_runs(root: Path | str, runs: Iterable[str]) -> list[str]:
    """The runs of ``runs`` without a finished ``done.json`` under ``root`` (``train.logging.run_complete``)."""
    root = Path(root)
    return [r for r in runs if not run_complete(root / r)]


def f0_info_ok(info: Mapping[str, Any], variant: str, seed: int) -> None:
    """``AssertionError`` unless ``info`` (an ``f0_info.json``) is the fold-D f0 of run
    ``d_run_name(variant, 'oracle', seed)`` with the 36.11 recipe: fold D, excluded ids = sorted(D_TEST), 59 training
    profiles, none of D_TEST / 58 / 71 among them, and the stored ``f0_config`` of ``F0_EXPECT``."""
    run = C.d_run_name(variant, "oracle", seed)
    where = f" (f0 of {run})"
    if info.get("fold") != "D":
        raise AssertionError(f"f0 fold {info.get('fold')!r}, expected 'D'{where}")
    if info.get("base_run") != run:
        raise AssertionError(f"f0 base_run {info.get('base_run')!r}, expected {run!r}{where}")
    if sorted(int(x) for x in info.get("excluded_ids", [])) != sorted(C.D_TEST):
        raise AssertionError(f"f0 excluded_ids {info.get('excluded_ids')}, expected {sorted(C.D_TEST)}{where}")
    train = [int(x) for x in info.get("train_ids", [])]
    leak = sorted(set(train) & set(C.D_TEST))
    if leak:
        raise AssertionError(f"fold-D test session(s) {leak} in the f0 training profiles{where}")
    nt = sorted(set(train) & set(NOT_TRAINED))
    if nt:
        raise AssertionError(f"val / HPO profile(s) {nt} in the f0 training profiles{where}")
    if len(train) != N_TRAIN or len(set(train)) != len(train):
        raise AssertionError(f"{len(train)} f0 training profiles ({len(set(train))} distinct), expected {N_TRAIN}"
                             f"{where}")
    cfg = info.get("f0_config") or {}
    bad = {k: cfg.get(k) for k, v in F0_EXPECT.items() if cfg.get(k) != v}
    if bad:
        raise AssertionError(f"f0_config {bad} differs from the 36.11 recipe {F0_EXPECT}{where}")


# ----------------------------------------------------------------------------------------------
# one evaluation folder -> row
# ----------------------------------------------------------------------------------------------
def read_test_preds(path: Path | str, fold: Any, pids: Sequence[int]
                    ) -> tuple[list[str], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """(targets, {pid: (y [T, O], yhat [T, O])}, float64, every column) of the ``test`` split of a ``preds.npz``:
    ``confirm.guard_split`` first (fold D only), the split's keys must cover exactly ``pids`` and pass
    ``check_fold_d_rows``; only those keys are loaded."""
    C.guard_split("test", fold, f" ({path})")
    want = sorted(int(p) for p in pids)
    with np.load(path, allow_pickle=False) as z:
        have = sorted({int(k.split("/")[1][1:]) for k in z.files if k.startswith("test/") and k.endswith("/yhat")})
        C.check_fold_d_rows(have, f" in {path}")
        if have != want:
            raise ValueError(f"{path}: test predictions for {have}, expected {want}")
        targets = [str(t) for t in z["targets"]]
        out = {p: (np.asarray(z[f"test/p{p:03d}/y"], dtype=np.float64),
                   np.asarray(z[f"test/p{p:03d}/yhat"], dtype=np.float64)) for p in want}
    return targets, out


def first20(y: np.ndarray, yhat: np.ndarray, ts: float = C.TS_S) -> dict[str, Any]:
    """Rotor first-20-min values of one session (``saved_state.window_metrics`` on [0, 20) min, reference and spike
    mask of the whole label): plain MAE over every sample, robust max |e|, sample count."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    yh = np.asarray(yhat, dtype=np.float64).reshape(-1)
    w = window_metrics(yh, y, median5(y), compute_spike_mask(y), ts, {FIRST20: WINDOWS_MIN[FIRST20]})[FIRST20]
    return {"first20_mae": float(w["mae"]), "first20_max_abs": float(w["max_abs"]), "first20_n": int(w["n"])}


def _nanmax(x: Iterable[float]) -> float:
    v = np.asarray(list(x), dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.max()) if v.size else math.nan


def _close(a: float, b: float, tol: float) -> bool:
    if math.isfinite(a) and math.isfinite(b):
        return abs(a - b) <= tol
    return math.isfinite(a) == math.isfinite(b)


def folder_rows(run_dir: Path | str, labels: Mapping[int, np.ndarray], classes: Mapping[int, str] | None = None
                ) -> dict[str, Any]:
    """Row of one fold-D evaluation folder (module docstring): run, spec, init, the ``ROW_KEYS`` (flat), the
    per-session rotor metrics (``sessions``: a list in ``D_TEST`` order, each with ``pid``) and the checks.
    ``labels``: {pid: cached rotor label} of the D sessions; ``classes``: the start classes (default ``D_CLASSES``)."""
    rd = Path(run_dir)
    classes = dict(C.D_CLASSES if classes is None else classes)
    r = C.score_folder(rd, "test", C.D_TEST, labels, classes, "D")      # spec fold D, guards, label + stored checks
    spec = r["spec"]
    metrics = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))   # read after the fold-D guard
    head = headline_row(metrics["splits"], "test")
    targets, pr = read_test_preds(rd / "preds.npz", spec["fold"], C.D_TEST)
    if sorted(targets) != sorted(TARGETS) or targets[0] != C.TARGET:
        raise ValueError(f"{rd.name}: stored targets {targets}, expected {list(TARGETS)} (pm first)")
    sessions = []
    for s in r["sessions"]:                                  # the rotor label was checked against the cache above
        p = int(s["pid"])
        y, yh = pr[p]
        f20 = first20(y[:, 0], yh[:, 0])
        if s.get("status") in FAILED_STATUSES:               # a numerically failed session: nothing may look finite
            f20.update({"first20_mae": math.nan, "first20_max_abs": math.nan})
        else:                                                # [0, 20) min = the union of three startup windows
            wins = ("0-1", "1-5", "5-20")
            nw = [int(s[f"w{w}_n"]) for w in wins]
            alt_max = _nanmax(s[f"w{w}_max_abs"] for w in wins)
            alt_mae = sum(n * float(s[f"w{w}_mae"]) for n, w in zip(nw, wins) if n) / sum(nw) if sum(nw) else math.nan
            if sum(nw) != f20["first20_n"] or not _close(alt_max, f20["first20_max_abs"], 1e-9) \
                    or not _close(alt_mae, f20["first20_mae"], 1e-9):
                raise AssertionError(f"{rd.name}: profile {p}: the first-20-min window disagrees with the startup "
                                     "windows of session_metrics")
        sessions.append({**s, **f20})
    n20 = np.array([s["first20_n"] for s in sessions], dtype=np.float64)
    m20 = np.array([s["first20_mae"] for s in sessions], dtype=np.float64)
    failed = any(s.get("status") in FAILED_STATUSES for s in sessions)
    pooled20 = float(np.sum(n20 * m20) / n20.sum()) if (n20.sum() > 0 and not failed) else math.nan
    # 2 Hz and 0.25 Hz through the evaluation code of the runner (the fold-B' path of write_run)
    profs = [EvalProfile(p, "test", pr[p][0], classes[p], None) for p in C.D_TEST]
    _, summary = evaluate_predictions({p: pr[p][1] for p in C.D_TEST}, profs, targets,
                                      decimate_splits={"test": DEC_FACTOR})
    h2, h025 = headline_row(summary, "test"), headline_row(summary, SPLIT_025)
    dmax = 0.0
    for k in HEADLINE_KEYS:
        a, b = float(head[k]), float(h2[k])
        if not _close(a, b, C.STORED_TOL):
            raise ValueError(f"{rd.name}: {k} of metrics.json ({a}) vs recomputed from preds.npz ({b})")
        if math.isfinite(a) and math.isfinite(b):
            dmax = max(dmax, abs(a - b))
    pool = C.pool_sessions(sessions)
    if not _close(pool["linf_max"], float(head["linf_max"]), C.STORED_TOL):
        raise ValueError(f"{rd.name}: pooled session L-inf {pool['linf_max']} vs metrics.json {head['linf_max']}")
    init = rd.name.split("__")[3]
    if metrics.get("init", init) != init:
        raise ValueError(f"{rd.name}: metrics.json init {metrics.get('init')!r} vs the folder name {init!r}")
    row: dict[str, Any] = {"run": rd.name, "variant": spec["variant"], "seed": spec["seed"], "init": init,
                           "fold": spec["fold"]}
    row.update({k: float(head[k]) for k in HEADLINE_KEYS})
    row.update({"first20_mae": pooled20,
                "first20_max_abs": math.nan if failed else _nanmax(s["first20_max_abs"] for s in sessions),
                "first20_n": int(n20.sum()),
                "pooled_mse_025": float(h025["pooled_mse"]), "t4_pooled_mse_025": float(h025["t4_pooled_mse"]),
                "t4_linf_max_025": float(h025["t4_linf_max"]), "linf_max_025": float(h025["linf_max"])})
    row["sessions"] = sessions
    row["pooled_sessions"] = {k: pool[k] for k in ("pooled_mse", "pooled_mae", "linf_max", "rbi_max", "rbi_median",
                                                   "n_rbi", "n_samples", "hours", "failed_ids")}
    row["checks"] = {"stored_max_abs_diff": r["stored_max_abs_diff"], "label_max_abs_diff": r["label_max_abs_diff"],
                     "headline_recomputed_max_abs_diff": dmax}
    return row


# ----------------------------------------------------------------------------------------------
# seeds
# ----------------------------------------------------------------------------------------------
def seed_summary(rows: Sequence[Mapping[str, Any]], keys: Sequence[str] = ROW_KEYS) -> dict[str, dict[str, Any]]:
    """{key: {'values', 'mean', 'sd'}} over the per-seed rows (``confirm.summarize_seeds``, ddof 0)."""
    return C.summarize_seeds(rows, keys)


def session_summary(rows: Sequence[Mapping[str, Any]], keys: Sequence[str] = SESSION_KEYS) -> dict[str, Any]:
    """{str(pid): {'start_class', 'hours', 'n', key: {'values', 'mean', 'sd'}}} over the per-seed rows
    (``confirm.session_table``: a value NaN in any seed has a NaN mean)."""
    t = C.session_table([r["sessions"] for r in rows], keys)
    return {str(p): d for p, d in t.items()}


def _check_rows(rows: Sequence[Mapping[str, Any]], init: str, side: str) -> tuple[str, list[int]]:
    if not rows:
        raise ValueError(f"no {side} rows")
    vs = {r["variant"] for r in rows}
    if len(vs) != 1:
        raise ValueError(f"{side} rows of several variants {sorted(vs)}")
    bad = sorted({r["init"] for r in rows} - {init})
    if bad:
        raise ValueError(f"{side} rows of init {bad}, expected {init!r}")
    seeds = sorted(int(r["seed"]) for r in rows)
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{side} rows repeat a seed: {seeds}")
    return vs.pop(), seeds


# ----------------------------------------------------------------------------------------------
# the decision rule
# ----------------------------------------------------------------------------------------------
def _gate(rows_f0: Sequence[Mapping[str, Any]], rows_lsq: Sequence[Mapping[str, Any]], key: str,
          passing: Sequence[str]) -> dict[str, Any]:
    a = [float(r[key]) for r in rows_f0]
    b = [float(r[key]) for r in rows_lsq]
    c = C.larger_sd(a, b)
    return {"key": key, "f0": {"values": a, "mean": c["arm_mean"], "sd": c["arm_sd"]},
            "lsq": {"values": b, "mean": c["base_mean"], "sd": c["base_sd"]}, "delta": c["diff"],
            "threshold": c["threshold"], "verdict": c["class"], "degenerate": c["degenerate"],
            "pass": c["class"] in passing}


def nothing_to_fix(rows_lsq: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """D1's condition on lsq (module docstring, reading 4): per D session the seed means of ``first20_max_abs`` and
    ``rbi``; ``ok`` = every evaluable session has first20 <= rbi and at least one session is evaluable."""
    t = session_summary(rows_lsq, ("first20_max_abs", "rbi"))
    per, skipped, violations = {}, [], []
    for p, d in t.items():
        f, rb = float(d["first20_max_abs"]["mean"]), float(d["rbi"]["mean"])
        if not math.isfinite(rb):
            skipped.append(int(p))
            per[p] = {"first20_max_abs": f, "rbi": rb, "status": "skipped (shorter than the burn-in)"}
            continue
        ok = math.isfinite(f) and f <= rb
        per[p] = {"first20_max_abs": f, "rbi": rb, "status": "ok" if ok else "violated"}
        if not ok:
            violations.append(int(p))
    n_eval = len(t) - len(skipped)
    return {"ok": bool(n_eval > 0 and not violations), "sessions": per, "skipped": skipped, "violations": violations,
            "n_evaluated": n_eval}


def decide_d(rows_f0: Sequence[Mapping[str, Any]], rows_lsq: Sequence[Mapping[str, Any]], *, arm_init: str = TAG,
             base_init: str = "oracle", same_variant: bool = True) -> dict[str, Any]:
    """the specification for ONE variant: the per-seed ``folder_rows`` of f0-rest (init ``oracle-f0rest``) and of lsq
    (init ``oracle``) -> the gates D1-D4 (values, delta, threshold, verdict, pass), ``all_pass`` and
    ``stator_only_d3_failure`` (module docstring).

    Step 16 (the specification gate (v-a) and its context; keywords only, the defaults are the §36.14 A call): ``arm_init`` /
    ``base_init`` = the folder tags the two sides must carry (e.g. 'f0' of the candidate against the base's 'oracle')
    and ``same_variant`` False lets the arm be judged against another variant's lsq seeds (the base's); the gates and
    the 'nothing to fix' condition (on the ``rows_lsq`` side) are unchanged; the result then also names
    ``base_variant``, ``arm_init`` and ``base_init``."""
    v_f, s_f = _check_rows(rows_f0, arm_init, "f0-rest" if arm_init == TAG else f"arm ({arm_init})")
    v_l, s_l = _check_rows(rows_lsq, base_init, "lsq" if base_init == "oracle" else f"base ({base_init})")
    if same_variant and v_f != v_l:
        raise ValueError(f"f0-rest rows of {v_f}, lsq rows of {v_l}: each variant is judged against its own lsq")
    if s_f != s_l:
        raise ValueError(f"f0-rest seeds {s_f} vs lsq seeds {s_l}")
    ntf = nothing_to_fix(rows_lsq)
    d1 = _gate(rows_f0, rows_lsq, D1_KEY, (P.BETTER,))
    d1["nothing_to_fix"] = ntf
    if d1["verdict"] == P.SAME and ntf["ok"]:
        d1["pass"], d1["basis"] = True, "no harm: indistinguishable and nothing to fix"
    elif d1["verdict"] == P.BETTER:
        d1["basis"] = "better than lsq"
    elif d1["verdict"] == P.SAME:
        d1["basis"] = "indistinguishable with something to fix"
    else:
        d1["basis"] = d1["verdict"]
    d2 = _gate(rows_f0, rows_lsq, D2_KEY, (P.BETTER, P.SAME))
    checks = {k: _gate(rows_f0, rows_lsq, k, (P.BETTER, P.SAME)) for k in D3_KEYS}
    failed = [k for k in D3_KEYS if not checks[k]["pass"]]
    d3 = {"checks": checks, "failed": failed, "pass": not failed}
    d4 = _gate(rows_f0, rows_lsq, D4_KEY, (P.BETTER, P.SAME))
    gates = {"D1": d1, "D2": d2, "D3": d3, "D4": d4}
    all_pass = all(g["pass"] for g in gates.values())
    stator_only = bool(d1["pass"] and d2["pass"] and d4["pass"] and not d3["pass"]
                       and all(checks[k]["pass"] for k in D3_PM) and set(failed) <= set(D3_T4))
    out = {"variant": v_f, "seeds": s_f, "gates": gates, "all_pass": bool(all_pass),
           "stator_only_d3_failure": stator_only,
           "outcome": ("pass" if all_pass else
                       "rotor better, stator cost confirmed (owner's judgment; not a pre-registered pass)"
                       if stator_only else "fail")}
    if not same_variant or arm_init != TAG or base_init != "oracle":
        out.update({"base_variant": v_l, "arm_init": arm_init, "base_init": base_init})
    return out


def decide_both(decisions_by_variant: Mapping[str, Mapping[str, Any]], required: Sequence[str] = VARIANTS
                ) -> dict[str, Any]:
    """The combined reading (module docstring, reading 7): ``adopt``, the per-variant verdicts, the combined
    ``stator_only_d3_failure`` and the required variants that were not read."""
    missing = [v for v in required if v not in decisions_by_variant]
    per = {v: {"all_pass": bool(d["all_pass"]), "stator_only_d3_failure": bool(d["stator_only_d3_failure"]),
               "outcome": d["outcome"], **{g: bool(d["gates"][g]["pass"]) for g in ("D1", "D2", "D3", "D4")}}
           for v, d in decisions_by_variant.items()}
    complete = not missing
    adopt = bool(complete and per and all(x["all_pass"] for x in per.values()))
    stator = bool(complete and not adopt and per
                  and all(x["all_pass"] or x["stator_only_d3_failure"] for x in per.values()))
    if adopt:
        outcome = "adopted: D1-D4 hold on both variants (pre-registered pass)"
    elif stator:
        outcome = "rotor better, stator cost confirmed: the owner's recorded judgment (not a pre-registered pass)"
    elif not complete:
        outcome = f"not decidable: variant(s) {', '.join(missing)} not read; not adopted"
    else:
        outcome = "not adopted"
    return {"adopt": adopt, "stator_only_d3_failure": stator, "complete": complete, "missing": missing,
            "variants": per, "outcome": outcome}
