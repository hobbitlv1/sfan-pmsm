"""Step 15 confirmation scorer: fold-D confirmation and the out-of-fold (OOF)
estimate, both read from finished run folders. Used by ``scripts/15_confirm_collect.py``; no model is run.

**Inputs.** A run SET is one (variant, fold, seed[, CV group]) training run: the primary ``oracle`` folder holds
``done.json`` (``thermal.train.logging.run_complete``; a failed or unfinished run is skipped with a note) and lists
its evaluation folders; the scorer needs the ``oracle`` (lsq oracle start, track T2) and ``cold`` (track T1) folders,
each with ``per_profile.csv`` and ``preds.npz`` (``oracle-pm`` is not used). Predictions: the rotor column (looked up
in the stored ``targets`` array) of ``preds.npz`` key ``<split>/p<NNN>/yhat``, read key by key (a key of another split
is never loaded); labels: the cached profiles (``thermal.data.load.load_profiles``, raw rotor column), which must equal
the stored ``.../y`` exactly. Every per-session metric is recomputed from them and checked against the stored
``per_profile.csv`` pm row (``stored_max_abs_diff``; ``STORED_TOL`` raises).

* **Fold D (§36.9)** -- run ``sfan__<variant>__D__{oracle,cold}__dg-slew1__s<seed>``, split ``test``, sessions
  ``D_TEST``. Guard (``guard_split``, ``check_fold_d_rows``): ``test`` rows are read only from runs whose
  ``config.yaml`` spec says ``fold: D`` (checked before ``per_profile.csv`` is opened); every kept test row must be a
  fold-D session and none may be a test session of C, A' or B' (``HISTORICAL_TEST``), else ``AssertionError``.
  Every other split's rows are dropped on the split column before any field is parsed.
* **OOF (§36.10)** -- run ``sfan__<arm>-cv<g>__C__{oracle,cold}__dg-slew1__s<seed>`` (baseline ``v3d`` = ``v3d-cv{g}``:
  the step-5b models at seed 0, §31-recipe seeds 1-3 since the specification, which reads the base with ``base_seeds`` 1-3 and
  the arms with 0-2), split ``cal`` = the held-out CV group g (spec ``fold: C``, ``cv_group: g``; its cal sessions
  must equal the group of ``splits.json``); the five groups must be disjoint and cover the 64-session fold-C pool. The
  fold-C ``test`` rows these runs also hold are never parsed. A seed counts only when all five groups are complete.

**Per-session metrics (``session_metrics``; rotor, e = yhat - y, K).** From ``metrics.profile_metrics``: ``mse``,
``mae``, ``rmse``, ``bias``, ``linf`` (raw max |e|), ``max_under`` (max(y - yhat), raw), ``rbi`` =
``linf_robust_after_burn_in`` (med5 reference, spike mask, t >= 20 min; NaN for a session shorter than the burn-in).
Startup windows of §36.1 (``saved_state.window_metrics`` from sample 0: [0, 1), [1, 5), [5, 20) min and 20 min to
the end): ``w<win>_mae``, ``w<win>_bias`` (every sample), ``w<win>_max_abs`` and ``w<win>_max_under`` (robust
convention of ``linf_robust``: med5 reference, spike-masked samples excluded, both computed on the whole label),
``w<win>_max_abs_raw`` (plain max |e|), ``w<win>_n`` (samples; 0 and NaN metrics when the session ends before the
window). ``w20-end_max_abs`` equals ``rbi`` by construction (same burn-in index, same reference and mask).

**Pooling (``pool_sessions``).** ``pooled_mse`` / ``pooled_mae`` / ``pooled_bias`` = sample-weighted means
(sum_p n_p m_p / sum_p n_p, the ``metrics.aggregate`` pooled values), ``pooled_rmse`` = sqrt(pooled_mse);
``linf_max``, ``max_under_max`` = max over sessions; ``rbi_max`` / ``rbi_median`` = nan-aware max / median over the
sessions that reach the burn-in (``n_rbi`` of them); window MAE / bias weighted by the window sample counts, window
maxima nan-aware over the sessions that reach the window (``w<win>_n_sessions``). A set holding a numerically failed
session (``metrics.FAILED_STATUSES``) has every pooled value NaN (the ``metrics.aggregate`` rule; a failure is never
pooled away) and lists it in ``failed_ids``. Start classes (``metrics.start_class`` at t = 0, the config threshold)
pool the same way per class.

**Seeds and spread.** Per arm and init: seed mean ± sd (ddof 0, ``pilot.mean_sd``) of every pooled value; the
session spread beside it = min-max over the sessions of the per-session seed means (``session_spread``) plus the
per-session table (seed mean ± sd per session).

**Decisions (lower is better on every ``DECISION_KEYS`` value; bias is reported, not decided).**

* larger-sd rule (§36 header, §34): ``pilot.compare`` -- difference of the seed means against the larger of the two
  seed sds: better / worse / indistinguishable. At one seed per side both sds are 0 and the threshold is 0
  (``degenerate``: the reading is reported but carries no seed-noise allowance).
* 4-of-5 rule (§36.10 item 4, one seed): ``better`` only when the arm is lower than the base on at least 4 of the 5
  CV groups (per-group pooled value of the same metric; seed means per group when there are several seeds) AND on the
  pooled value. The plan defines only "better"; ``worse`` here is the mirror (higher on >= 4 groups and on the pooled
  value), everything else "indistinguishable".
* governing reading of the OOF decision: the larger-sd rule when both arm and base have >= 2 seeds (a seed sd exists
  on both sides), otherwise the 4-of-5 rule; both readings are always reported. Fold D uses the larger-sd rule.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

from thermal.eval import pilot as P
from thermal.eval.metrics import FAILED_STATUSES, compute_spike_mask, median5, profile_metrics
from thermal.eval.saved_state import WINDOWS_MIN, window_bounds, window_metrics
from thermal.train.logging import run_complete, run_failed

TS_S: float = 0.5
BURN_IN_S: float = 1200.0
DG_TAG: str = "dg-slew1"
TARGET: str = "pm"
#: Initial-state tracks scored (folder suffix -> label): lsq oracle (T2) and cold (T1).
INITS: dict[str, str] = {"oracle": "lsq oracle (T2)", "cold": "cold (T1)"}
#: Fold D and its start classes as drawn.
D_TEST: tuple[int, ...] = (11, 18, 32, 41, 46, 47, 64, 73)
D_CLASSES: dict[int, str] = {11: "near_coolant", 18: "near_coolant", 32: "near_coolant", 41: "hot_coolant",
                             46: "hot_coolant", 47: "warm", 64: "near_coolant", 73: "near_coolant"}
#: The historical test sessions of folds C, A', B' (never read by the fold-D scoring).
HISTORICAL_TEST: dict[str, tuple[int, ...]] = {"C": (16, 20, 48, 53, 60), "A_prime": (60, 62, 74),
                                               "B_prime": (65, 72)}
HISTORICAL_TEST_ALL: frozenset[int] = frozenset(p for v in HISTORICAL_TEST.values() for p in v)
D_BASE: str = "v3d-v1"
OOF_BASE: str = "v3d"
CANDIDATES: tuple[str, ...] = ("v3d-rpos", "s15-beta-ln3", "s15-beta-slow-ln3")
N_GROUPS: int = 5
NEED_GROUPS: int = 4
STORED_TOL: float = 1e-3
CLASSES: tuple[str, ...] = ("warm", "hot_coolant", "near_coolant")

WINDOWS: tuple[str, ...] = ("0-1", "1-5", "5-20", "20-end")
WINDOW_METRICS: tuple[str, ...] = ("mae", "bias", "max_abs", "max_under", "max_abs_raw")
#: Per-session values (``session_metrics``) beside n.
SESSION_KEYS: tuple[str, ...] = ("mse", "mae", "rmse", "bias", "linf", "max_under", "rbi") + tuple(
    f"w{w}_{m}" for w in WINDOWS for m in WINDOW_METRICS)
#: Stored per_profile.csv columns checked against the recomputation (ours -> stored column).
STORED_CHECK: dict[str, str] = {"mse": "mse", "mae": "mae", "rmse": "rmse", "bias": "bias", "linf": "linf",
                                "max_under": "max_under", "rbi": "linf_robust_after_burn_in"}
ROW_FLOATS: tuple[str, ...] = ("n",) + tuple(STORED_CHECK.values())
#: Pooled values (``pool_sessions``).
POOLED_KEYS: tuple[str, ...] = ("pooled_mse", "pooled_mae", "pooled_rmse", "pooled_bias", "linf_max",
                                "max_under_max", "rbi_max", "rbi_median") + tuple(
    f"w{w}_{m}" for w in WINDOWS for m in ("mae", "bias", "max_abs", "max_under", "max_abs_raw"))
#: Pooled values that enter the decision (lower is better); bias values are reported only.
DECISION_KEYS: tuple[str, ...] = tuple(k for k in POOLED_KEYS if not k.endswith("bias"))


# ----------------------------------------------------------------------------------------------
# run names, completeness
# ----------------------------------------------------------------------------------------------
def d_run_name(variant: str, init: str, seed: int) -> str:
    """Fold-D run folder."""
    return f"sfan__{variant}__D__{init}__{DG_TAG}__s{int(seed)}"


def cv_run_name(arm: str, group: int, init: str, seed: int) -> str:
    """CV fold-model run folder of ``arm`` (the trainer's ``-cv{G}`` suffix; baseline ``v3d`` -> ``v3d-cv{g}``)."""
    return f"sfan__{arm}-cv{int(group)}__C__{init}__{DG_TAG}__s{int(seed)}"


def run_set_complete(root: Path | str, primary: str, inits: Iterable[str] = tuple(INITS),
                     warn: bool = True) -> tuple[bool, str]:
    """(complete, reason) of one run set: the primary folder (the ``oracle`` one) exists, is not a failed run and
    holds the ``done.json`` of a finished run (``run_complete``); every folder of ``inits`` (the primary's name with the
    init swapped) is listed in done.json's ``folders`` when present and holds ``per_profile.csv`` and ``preds.npz``."""
    root = Path(root)
    od = root / primary
    if not od.is_dir():
        return False, "no run folder"
    if run_failed(od, warn=warn):
        return False, "failed run (done.json status failed)"
    if not run_complete(od):
        return False, "not finished (no done.json)"
    try:
        listed = json.loads((od / "done.json").read_text(encoding="utf-8")).get("folders")
    except (OSError, ValueError, AttributeError):
        listed = None
    parts = primary.split("__")
    for init in inits:
        name = "__".join(parts[:3] + [init] + parts[4:])
        if listed is not None and name not in listed:
            return False, f"evaluation folder {name} not listed in done.json"
        for f in ("per_profile.csv", "preds.npz"):
            if not (root / name / f).exists():
                return False, f"{name}/{f} missing"
    return True, ""


def as_roots(root: Path | str | Sequence[Path | str]) -> list[Path]:
    """One runs root or several (searched in order; e.g. ``reports/runs`` and a GPU pull folder)."""
    return [Path(root)] if isinstance(root, (str, Path)) else [Path(r) for r in root]


def find_root(roots: Sequence[Path], primary: str, notes: list[str] | None = None) -> Path:
    """The first root holding the run folder ``primary`` (the first root when none does); a run present under
    several roots is noted (the first one is used)."""
    hits = [r for r in roots if (r / primary).is_dir()]
    if len(hits) > 1 and notes is not None:
        notes.append(f"{primary}: present under {len(hits)} runs roots ({', '.join(map(str, hits))}); the first is used")
    return hits[0] if hits else roots[0]


# ----------------------------------------------------------------------------------------------
# reading (split-guarded)
# ----------------------------------------------------------------------------------------------
def read_spec(run_dir: Path | str) -> dict[str, Any]:
    """variant / fold / seed / cv_group / cv_val of a run (``config.yaml`` ['spec']; nothing else is read)."""
    with open(Path(run_dir) / "config.yaml", encoding="utf-8") as fh:
        spec = (yaml.safe_load(fh) or {}).get("spec", {})
    return {k: spec.get(k) for k in ("variant", "fold", "seed", "cv_group", "cv_val")}


def guard_split(split: str, fold: Any, where: str = "") -> None:
    """``test`` rows may be read from fold-D runs only (the C / A' / B' test sets are never opened here);
    ``cal`` rows from fold-C CV runs only; no other split is scored."""
    if split == "test":
        if fold != "D":
            raise AssertionError(f"test rows may only be read from fold-D runs{where} (run fold {fold!r})")
    elif split == "cal":
        if fold != "C":
            raise AssertionError(f"cal (OOF) rows are read from fold-C CV runs only{where} (run fold {fold!r})")
    else:
        raise AssertionError(f"split {split!r} is not scored by the confirmation collector{where}")


def check_fold_d_rows(pids: Iterable[int], where: str = "") -> None:
    """Every fold-D test row is a fold-D session and none is a C / A' / B' test session."""
    pids = [int(p) for p in pids]
    hist = sorted(set(pids) & HISTORICAL_TEST_ALL)
    if hist:
        raise AssertionError(f"test row(s) of historical test session(s) {hist} (C / A' / B'){where}")
    foreign = sorted(set(pids) - set(D_TEST))
    if foreign:
        raise AssertionError(f"test row(s) of non-D session(s) {foreign}{where}")


def read_split_rows(path: Path | str, split: str, fold: Any, target: str = TARGET) -> list[dict[str, Any]]:
    """Rows of ``split`` and ``target`` of a ``per_profile.csv``: ``guard_split`` first (before the file is opened);
    every row of another split is discarded on the split column before any other field is parsed; fold-D test rows
    pass ``check_fold_d_rows`` as they are read. Kept rows: split, profile_id (int), target, start_class, status and
    the ``ROW_FLOATS``."""
    guard_split(split, fold, f" ({path})")
    out = []
    with open(path, newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            if raw.get("split") != split:
                continue
            pid = int(float(raw["profile_id"]))
            if split == "test":
                check_fold_d_rows([pid], f" in {path}")
            if raw.get("target") != target:
                continue
            row: dict[str, Any] = {"split": split, "profile_id": pid, "target": target,
                                   "start_class": raw.get("start_class"), "status": raw.get("status", "ok")}
            for k in ROW_FLOATS:
                v = raw.get(k, "")
                row[k] = float(v) if v not in ("", None) else math.nan
            out.append(row)
    if split == "test":
        check_fold_d_rows([r["profile_id"] for r in out], f" in {path}")
    return out


def read_split_preds(path: Path | str, split: str, fold: Any, pids: Sequence[int], target: str = TARGET
                     ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{pid: (y, yhat)} (float64, the ``target`` column) of ``split`` from a ``preds.npz``: ``guard_split`` first; the
    split's key names must cover exactly ``pids``; only those keys are loaded (np.load is lazy per key)."""
    guard_split(split, fold, f" ({path})")
    want = sorted(int(p) for p in pids)
    with np.load(path, allow_pickle=False) as z:
        names = list(z.files)
        have = sorted({int(k.split("/")[1][1:]) for k in names if k.startswith(f"{split}/") and k.endswith("/yhat")})
        if split == "test":
            check_fold_d_rows(have, f" in {path}")
        if have != want:
            raise ValueError(f"{path}: {split} predictions for {have}, expected {want}")
        targets = [str(t) for t in z["targets"]]
        j = targets.index(target)
        out = {}
        for p in want:
            key = f"{split}/p{p:03d}"
            out[p] = (np.asarray(z[f"{key}/y"][:, j], dtype=np.float64),
                      np.asarray(z[f"{key}/yhat"][:, j], dtype=np.float64))
    return out


# ----------------------------------------------------------------------------------------------
# per-session metrics and pooling
# ----------------------------------------------------------------------------------------------
def session_metrics(y: np.ndarray, yhat: np.ndarray, ts: float = TS_S, burn_in_s: float = BURN_IN_S
                    ) -> dict[str, Any]:
    """Every ``SESSION_KEYS`` value of one session (module docstring) + n, hours, status."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    yh = np.asarray(yhat, dtype=np.float64).reshape(-1)
    m = profile_metrics(y, yh, ts=ts, burn_in_s=burn_in_s)
    out: dict[str, Any] = {"n": int(y.shape[0]), "hours": float(y.shape[0] * ts / 3600.0),
                           "status": m["status"]}
    for k, src in STORED_CHECK.items():
        out[k] = float(m[src])
    wins = {w: WINDOWS_MIN[w] for w in WINDOWS}
    wm = window_metrics(yh, y, median5(y), compute_spike_mask(y), ts, wins)
    e = yh - y
    for w in WINDOWS:
        d = wm[w]
        for k in ("mae", "bias", "max_abs", "max_under"):
            out[f"w{w}_{k}"] = float(d[k])
        i0, i1 = window_bounds(y.shape[0], *wins[w], ts)
        out[f"w{w}_max_abs_raw"] = float(np.max(np.abs(e[i0:i1]))) if i1 > i0 else math.nan
        out[f"w{w}_n"] = int(d["n"])
    if out["status"] in FAILED_STATUSES:            # numerically failed session: no metric may look finite
        for k in SESSION_KEYS:
            out[k] = math.nan
    return out


def _wmean(x: Sequence[float], w: Sequence[float]) -> float:
    x, w = np.asarray(x, dtype=np.float64), np.asarray(w, dtype=np.float64)
    f = np.isfinite(x) & (w > 0)
    return float(np.sum(w[f] * x[f]) / w[f].sum()) if f.any() else math.nan


def _nanmax(x: Sequence[float]) -> float:
    v = np.asarray(x, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.max()) if v.size else math.nan


def _nanmedian(x: Sequence[float]) -> float:
    v = np.asarray(x, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else math.nan


def pool_sessions(sessions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pooled values (``POOLED_KEYS``, module docstring) of a set of per-session dicts, plus n_sessions, n_samples,
    hours, n_rbi (sessions with a finite rbi), w<win>_n_sessions, failed_ids, pids."""
    ss = list(sessions)
    out: dict[str, Any] = {"pids": [int(s["pid"]) for s in ss if "pid" in s], "n_sessions": len(ss),
                           "n_samples": int(sum(int(s["n"]) for s in ss)),
                           "hours": float(sum(float(s["n"]) for s in ss) * TS_S / 3600.0),
                           "failed_ids": [int(s.get("pid", i)) for i, s in enumerate(ss)
                                          if s.get("status") in FAILED_STATUSES]}
    if not ss or out["failed_ids"]:
        out.update({k: math.nan for k in POOLED_KEYS})
        out["n_rbi"] = 0
        for w in WINDOWS:
            out[f"w{w}_n_sessions"] = 0
        return out
    n = [float(s["n"]) for s in ss]
    out["pooled_mse"] = _wmean([s["mse"] for s in ss], n)
    out["pooled_mae"] = _wmean([s["mae"] for s in ss], n)
    out["pooled_bias"] = _wmean([s["bias"] for s in ss], n)
    out["pooled_rmse"] = math.sqrt(out["pooled_mse"]) if math.isfinite(out["pooled_mse"]) else math.nan
    out["linf_max"] = _nanmax([s["linf"] for s in ss])
    out["max_under_max"] = _nanmax([s["max_under"] for s in ss])
    out["rbi_max"] = _nanmax([s["rbi"] for s in ss])
    out["rbi_median"] = _nanmedian([s["rbi"] for s in ss])
    out["n_rbi"] = int(sum(math.isfinite(float(s["rbi"])) for s in ss))
    for w in WINDOWS:
        nw = [float(s[f"w{w}_n"]) for s in ss]
        out[f"w{w}_mae"] = _wmean([s[f"w{w}_mae"] for s in ss], nw)
        out[f"w{w}_bias"] = _wmean([s[f"w{w}_bias"] for s in ss], nw)
        for k in ("max_abs", "max_under", "max_abs_raw"):
            out[f"w{w}_{k}"] = _nanmax([s[f"w{w}_{k}"] for s in ss])
        out[f"w{w}_n_sessions"] = int(sum(x > 0 for x in nw))
    return out


def pool_by_class(sessions: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """``pool_sessions`` per start class present (keys in ``CLASSES`` order)."""
    return {c: pool_sessions([s for s in sessions if s["start_class"] == c]) for c in CLASSES
            if any(s["start_class"] == c for s in sessions)}


# ----------------------------------------------------------------------------------------------
# one run folder -> per-session rows
# ----------------------------------------------------------------------------------------------
def score_folder(run_dir: Path | str, split: str, expect_pids: Sequence[int], labels: Mapping[int, np.ndarray],
                 classes: Mapping[int, str], expect_fold: str, expect_cv_group: int | None = None,
                 group: int | None = None) -> dict[str, Any]:
    """Per-session metrics of one evaluation folder: spec checks (fold, CV group), split-guarded rows and
    predictions, label equality (cache vs preds y), recomputation vs the stored rows, start class vs the stored one.
    Returns {'run', 'spec', 'sessions': [...], 'stored_max_abs_diff', 'label_max_abs_diff'}."""
    rd = Path(run_dir)
    spec = read_spec(rd)
    if spec["fold"] != expect_fold:
        raise AssertionError(f"{rd.name}: spec fold {spec['fold']!r}, expected {expect_fold!r}")
    guard_split(split, spec["fold"], f" ({rd.name})")
    if expect_cv_group is not None and spec.get("cv_group") != expect_cv_group:
        raise AssertionError(f"{rd.name}: spec cv_group {spec.get('cv_group')!r}, expected {expect_cv_group}")
    rows = read_split_rows(rd / "per_profile.csv", split, spec["fold"])
    by = {}
    for r in rows:
        if r["profile_id"] in by:
            raise ValueError(f"{rd.name}: profile {r['profile_id']} appears twice in split {split}")
        by[r["profile_id"]] = r
    want = sorted(int(p) for p in expect_pids)
    if sorted(by) != want:
        raise ValueError(f"{rd.name}: {split} rows for {sorted(by)}, expected {want}")
    preds = read_split_preds(rd / "preds.npz", split, spec["fold"], want)
    sessions, d_stored, d_label = [], 0.0, 0.0
    for p in want:
        y_npz, yhat = preds[p]
        y = np.asarray(labels[p], dtype=np.float64).reshape(-1)
        if y.shape != y_npz.shape:
            raise ValueError(f"{rd.name}: profile {p}: cached label {y.shape} vs stored y {y_npz.shape}")
        dl = float(np.max(np.abs(y - y_npz))) if y.size else 0.0
        if not dl <= 1e-6:
            raise ValueError(f"{rd.name}: profile {p}: cached label differs from the stored y by {dl} K")
        d_label = max(d_label, dl)
        s = session_metrics(y, yhat)
        cls = classes[p]
        if by[p]["start_class"] not in (None, "", cls):
            raise ValueError(f"{rd.name}: profile {p}: stored start class {by[p]['start_class']!r} vs {cls!r}")
        if int(by[p]["n"]) != s["n"]:
            raise ValueError(f"{rd.name}: profile {p}: stored n {by[p]['n']} vs {s['n']}")
        for k, col in STORED_CHECK.items():
            a, b = s[k], by[p][col]
            if math.isfinite(a) and math.isfinite(b):
                d_stored = max(d_stored, abs(a - b))
            elif math.isfinite(a) != math.isfinite(b):
                raise ValueError(f"{rd.name}: profile {p}: {k} recomputed {a} vs stored {b}")
        sessions.append({"pid": int(p), "start_class": cls, "group": group, **s})
    if d_stored > STORED_TOL:
        raise ValueError(f"{rd.name}: recomputed metrics differ from per_profile.csv by {d_stored}")
    return {"run": rd.name, "spec": spec, "sessions": sessions, "stored_max_abs_diff": d_stored,
            "label_max_abs_diff": d_label}


# ----------------------------------------------------------------------------------------------
# seeds, spread, decisions
# ----------------------------------------------------------------------------------------------
def summarize_seeds(per_seed: Sequence[Mapping[str, Any]], keys: Sequence[str] = POOLED_KEYS
                    ) -> dict[str, dict[str, Any]]:
    """{key: {'values', 'mean', 'sd'}} over the seeds (``pilot.mean_sd``, ddof 0)."""
    out = {}
    for k in keys:
        v = [float(d[k]) for d in per_seed]
        m, s = P.mean_sd(v)
        out[k] = {"values": v, "mean": m, "sd": s}
    return out


def session_table(per_seed_sessions: Sequence[Sequence[Mapping[str, Any]]], keys: Sequence[str] = SESSION_KEYS
                  ) -> dict[int, dict[str, Any]]:
    """{pid: {'start_class', 'group', 'hours', key: {'values', 'mean', 'sd'}}} over the seeds (same sessions in
    every seed)."""
    pids = [s["pid"] for s in per_seed_sessions[0]]
    for ss in per_seed_sessions[1:]:
        if [s["pid"] for s in ss] != pids:
            raise ValueError("seeds disagree on the session list")
    out: dict[int, dict[str, Any]] = {}
    for i, p in enumerate(pids):
        first = per_seed_sessions[0][i]
        d: dict[str, Any] = {"start_class": first["start_class"], "group": first.get("group"),
                             "hours": first["hours"], "n": first["n"]}
        for k in keys:
            v = [float(ss[i][k]) for ss in per_seed_sessions]
            f = np.asarray(v, dtype=np.float64)
            fin = f[np.isfinite(f)]
            d[k] = {"values": v, "mean": float(fin.mean()) if fin.size == f.size and f.size else math.nan,
                    "sd": float(fin.std(ddof=0)) if fin.size == f.size and f.size else math.nan}
        out[int(p)] = d
    return out


def session_spread(table: Mapping[int, Mapping[str, Any]], keys: Sequence[str] = SESSION_KEYS
                   ) -> dict[str, dict[str, Any]]:
    """{key: {'min', 'max', 'pid_min', 'pid_max', 'n'}} over the sessions of the per-session seed means (sessions
    with a NaN value, e.g. rbi of a session shorter than the burn-in, are skipped and counted out of n)."""
    out = {}
    for k in keys:
        vals = [(float(d[k]["mean"]), p) for p, d in table.items() if math.isfinite(float(d[k]["mean"]))]
        if not vals:
            out[k] = {"min": math.nan, "max": math.nan, "pid_min": None, "pid_max": None, "n": 0}
            continue
        lo, hi = min(vals), max(vals)
        out[k] = {"min": lo[0], "max": hi[0], "pid_min": lo[1], "pid_max": hi[1], "n": len(vals)}
    return out


def larger_sd(arm: Sequence[float], base: Sequence[float]) -> dict[str, Any]:
    """``pilot.compare`` + ``degenerate`` (both sds 0 because each side has one seed: threshold 0)."""
    c = P.compare(arm, base)
    c["degenerate"] = bool(len(arm) < 2 and len(base) < 2)
    return c


def four_of_five(arm_groups: Sequence[float], base_groups: Sequence[float], arm_pooled: float, base_pooled: float,
                 need: int = NEED_GROUPS) -> dict[str, Any]:
    """§36.10 item 4: 'better' when the arm is lower on at least ``need`` of the groups AND on the pooled value;
    'worse' by the mirror rule; else 'indistinguishable'; 'n/a' when any value is not finite."""
    a = np.asarray(arm_groups, dtype=np.float64)
    b = np.asarray(base_groups, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"group counts differ: {a.shape} vs {b.shape}")
    out: dict[str, Any] = {"arm_groups": a.tolist(), "base_groups": b.tolist(), "arm_pooled": float(arm_pooled),
                           "base_pooled": float(base_pooled), "need": int(need)}
    if not (np.isfinite(a).all() and np.isfinite(b).all() and math.isfinite(arm_pooled)
            and math.isfinite(base_pooled)):
        out.update({"n_better": None, "n_worse": None, "class": P.NA})
        return out
    nb, nw = int((a < b).sum()), int((a > b).sum())
    out.update({"n_better": nb, "n_worse": nw, "pooled_diff": float(arm_pooled - base_pooled)})
    if nb >= need and arm_pooled < base_pooled:
        out["class"] = P.BETTER
    elif nw >= need and arm_pooled > base_pooled:
        out["class"] = P.WORSE
    else:
        out["class"] = P.SAME
    return out


def skip_note(variant: str, items: Sequence[tuple[str, str]], what: str) -> str:
    """One note per variant from (label, reason) pairs, grouped by reason: '<variant>: <what> a, b: <reason>; ...'."""
    by: dict[str, list[str]] = {}
    for lab, why in items:
        by.setdefault(why, []).append(lab)
    return f"{variant}: " + "; ".join(f"{what} {', '.join(v)}: {why}" for why, v in by.items()) + "; skipped"


def governing_reading(n_arm: int, n_base: int) -> str:
    """'larger-sd' when both sides have >= 2 seeds, else '4-of-5' (module docstring)."""
    return "larger-sd" if min(int(n_arm), int(n_base)) >= 2 else "4-of-5"


# ----------------------------------------------------------------------------------------------
# collectors
# ----------------------------------------------------------------------------------------------
def _model_summary(per_seed: Mapping[int, Mapping[str, Any]], with_groups: bool) -> dict[str, Any]:
    seeds = sorted(per_seed)
    sess = [per_seed[s]["sessions"] for s in seeds]
    table = session_table(sess)
    out: dict[str, Any] = {
        "seeds": seeds,
        "pooled": summarize_seeds([per_seed[s]["pooled"] for s in seeds]),
        "by_class": {}, "sessions": table, "spread": session_spread(table)}
    classes = [c for c in CLASSES if c in per_seed[seeds[0]]["by_class"]]
    for c in classes:
        out["by_class"][c] = {"pids": per_seed[seeds[0]]["by_class"][c]["pids"],
                              "hours": per_seed[seeds[0]]["by_class"][c]["hours"],
                              **summarize_seeds([per_seed[s]["by_class"][c] for s in seeds])}
    if with_groups:
        ng = len(per_seed[seeds[0]]["groups"])
        out["groups"] = [{"pids": per_seed[seeds[0]]["groups"][g]["pids"],
                          "hours": per_seed[seeds[0]]["groups"][g]["hours"],
                          **summarize_seeds([per_seed[s]["groups"][g] for s in seeds])} for g in range(ng)]
    return out


def collect_d(root: Path | str | Sequence[Path | str], arms: Sequence[str], seeds: Sequence[int], labels: Mapping[int, np.ndarray],
              classes: Mapping[int, str], notes: list[str], base: str = D_BASE) -> dict[str, Any]:
    """Fold-D scoring (§36.9) of ``base`` and ``arms`` over ``seeds``: per arm, init and seed the per-session rows,
    pooled values and start-class pools; summaries; decisions vs the base (larger-sd rule). ``root``: one runs root
    or several (``find_root``)."""
    roots = as_roots(root)
    for p in D_TEST:
        if classes[p] != D_CLASSES[p]:
            raise AssertionError(f"fold-D session {p}: start class {classes[p]!r}, drawn as {D_CLASSES[p]!r}")
    variants = [base] + [a for a in arms if a != base]
    out: dict[str, Any] = {"base": base, "arms": {}, "decisions": {}, "skipped": []}
    for v in variants:
        per: dict[str, dict[int, Any]] = {i: {} for i in INITS}
        runs = {}
        bad: list[tuple[str, str]] = []
        for s in seeds:
            root = find_root(roots, d_run_name(v, "oracle", s), notes)
            ok, why = run_set_complete(root, d_run_name(v, "oracle", s))
            if not ok:
                bad.append((f"s{s}", why))
                out["skipped"].append({"run": d_run_name(v, "oracle", s), "reason": why})
                continue
            for init in INITS:
                r = score_folder(root / d_run_name(v, init, s), "test", D_TEST, labels, classes, "D")
                if r["spec"]["variant"] != v or int(r["spec"]["seed"]) != int(s):
                    raise AssertionError(f"{r['run']}: spec variant {r['spec']['variant']} seed {r['spec']['seed']}")
                per[init][int(s)] = {"sessions": r["sessions"], "pooled": pool_sessions(r["sessions"]),
                                     "by_class": pool_by_class(r["sessions"])}
                runs[r["run"]] = {"stored_max_abs_diff": r["stored_max_abs_diff"],
                                  "label_max_abs_diff": r["label_max_abs_diff"], "root": str(root)}
        if bad:
            notes.append("fold D " + skip_note(v, bad, "seed"))
        if not per["oracle"]:
            continue
        out["arms"][v] = {"runs": runs, "inits": {i: {"per_seed": per[i], **_model_summary(per[i], False)}
                                                  for i in INITS}}
    if base in out["arms"]:
        b = out["arms"][base]["inits"]
        for v, a in out["arms"].items():
            if v == base:
                continue
            out["decisions"][v] = {i: {k: larger_sd(a["inits"][i]["pooled"][k]["values"], b[i]["pooled"][k]["values"])
                                       for k in DECISION_KEYS} for i in INITS}
    elif out["arms"]:
        notes.append(f"fold D: base {base} has no complete seed; no decision")
    return out


def collect_oof(root: Path | str | Sequence[Path | str], arms: Sequence[str], seeds: Sequence[int], labels: Mapping[int, np.ndarray],
                classes: Mapping[int, str], groups: Sequence[Sequence[int]], pool: Sequence[int], notes: list[str],
                base: str = OOF_BASE, base_seeds: Sequence[int] | None = None) -> dict[str, Any]:
    """OOF scoring (§36.10) of ``base`` and ``arms``: per arm, init and seed the 64 held-out sessions of the five CV
    models (split ``cal``), pooled, per start class and per group; summaries; both decision readings. ``root``: one
    runs root or several (``find_root`` per run set, so the base and the candidates may sit under different roots).
    ``base_seeds``: the base's seeds when they differ from the arms' ``seeds`` (base 1-3, arms 0-2);
    None = ``seeds``. The seed sets used are returned under ``seeds``."""
    roots = as_roots(root)
    groups = [sorted(int(p) for p in g) for g in groups]
    flat = [p for g in groups for p in g]
    if len(flat) != len(set(flat)):
        raise AssertionError("CV groups overlap")
    if sorted(flat) != sorted(int(p) for p in pool):
        raise AssertionError(f"CV groups cover {len(flat)} sessions, not the pool of {len(pool)}")
    if set(flat) & set(HISTORICAL_TEST["C"]):
        raise AssertionError("the fold-C pool contains a fold-C test session")
    variants = [base] + [a for a in arms if a != base]
    bseeds = [int(s) for s in (seeds if base_seeds is None else base_seeds)]
    out: dict[str, Any] = {"base": base, "groups": groups, "seeds": {"arms": [int(s) for s in seeds], "base": bseeds},
                           "arms": {}, "decisions": {}, "skipped": []}
    for v in variants:
        per: dict[str, dict[int, Any]] = {i: {} for i in INITS}
        runs = {}
        bad: list[tuple[str, str]] = []
        for s in (bseeds if v == base else seeds):
            missing = []
            where = {g: find_root(roots, cv_run_name(v, g, "oracle", s), notes) for g in range(len(groups))}
            for g in range(len(groups)):
                ok, why = run_set_complete(where[g], cv_run_name(v, g, "oracle", s))
                if not ok:
                    missing.append((g, why))
                    out["skipped"].append({"run": cv_run_name(v, g, "oracle", s), "reason": why})
            if missing:
                bad += [(f"s{s}/cv{g}", why) for g, why in missing]
                continue
            for init in INITS:
                sessions = []
                for g, members in enumerate(groups):
                    r = score_folder(where[g] / cv_run_name(v, g, init, s), "cal", members, labels, classes, "C",
                                     expect_cv_group=g, group=g)
                    if int(r["spec"]["seed"]) != int(s):
                        raise AssertionError(f"{r['run']}: spec seed {r['spec']['seed']}")
                    sessions += r["sessions"]
                    runs[r["run"]] = {"stored_max_abs_diff": r["stored_max_abs_diff"],
                                      "label_max_abs_diff": r["label_max_abs_diff"], "cv_val": r["spec"]["cv_val"],
                                      "root": str(where[g])}
                sessions.sort(key=lambda d: d["pid"])
                per[init][int(s)] = {"sessions": sessions, "pooled": pool_sessions(sessions),
                                     "by_class": pool_by_class(sessions),
                                     "groups": [pool_sessions([d for d in sessions if d["group"] == g])
                                                for g in range(len(groups))]}
        if bad:
            notes.append("OOF " + skip_note(v, bad, "seed/group") + " (a seed counts only with all five groups)")
        if not per["oracle"]:
            continue
        out["arms"][v] = {"runs": runs, "inits": {i: {"per_seed": per[i], **_model_summary(per[i], True)}
                                                  for i in INITS}}
    if base in out["arms"]:
        b = out["arms"][base]["inits"]
        for v, a in out["arms"].items():
            if v == base:
                continue
            dec: dict[str, Any] = {}
            for i in INITS:
                ai, bi = a["inits"][i], b[i]
                gov = governing_reading(len(ai["seeds"]), len(bi["seeds"]))
                d_i = {}
                for k in DECISION_KEYS:
                    ls = larger_sd(ai["pooled"][k]["values"], bi["pooled"][k]["values"])
                    f5 = four_of_five([gr[k]["mean"] for gr in ai["groups"]], [gr[k]["mean"] for gr in bi["groups"]],
                                      ai["pooled"][k]["mean"], bi["pooled"][k]["mean"])
                    d_i[k] = {"larger_sd": ls, "four_of_five": f5, "governing": gov,
                              "class": ls["class"] if gov == "larger-sd" else f5["class"]}
                dec[i] = d_i
            out["decisions"][v] = dec
    elif out["arms"]:
        notes.append(f"OOF: base {base} has no complete seed; no decision")
    return out
