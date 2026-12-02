"""Step 20: the retrained GRU out of fold on the 33 RWTH cv cycles, against the stored SFAN runs.

    python -I scripts/20_rwth_oof.py train --recipe {ref,hpobest} --fold {cv0..cv4} --seed {0,1,2}
                                           [--device {cpu,cuda}] [--threads N] [--runs-root DIR] [--epochs N] [--dry-run]
    python -I scripts/20_rwth_oof.py matrix --list [--runs-root DIR]
    python -I scripts/20_rwth_oof.py matrix --run --jobs N [--device {cpu,cuda}] [--threads N] [--runs-root DIR]
                                            [--epochs N (smoke matrices only, refused under the batch root)]
    python -I scripts/20_rwth_oof.py collect [--runs-root DIR] [--sfan-root DIR] [--out reports/step20_rwth_oof] [--partial]

**train** trains one GRU: the recipe file of §37.2 / §37.5 unchanged (``ref`` = configs/model/gru_ref.yaml,
``hpobest`` = configs/model/gru_hpo_best.yaml), RWTH version A (sensor-free), measured start (init ``oracle``), the
step-12 contracts (1 s, slew limiter 2 K per step), on one cv fold of ``data/processed/rwth/splits.json`` with its own
training cycles, validation cycle (early stopping) and target standardisation. Only the fold differs from the stored
paper-fold runs ``reports/runs/gru__{ref,hpobest}__rwthA__oracle__dg-slew2__s{0,1,2}``. Device ``cpu`` (default, 2
threads) or ``cuda`` (default 1 thread), passed to the runner as ``scripts/16_gru_baseline.py`` passes its own. The run
folder is ``<runs-root>/gru__<recipe>__rwthA-<fold>__oracle__dg-slew2__s<seed>`` (default runs root
``reports/runs/step20/rwth``). A folder whose ``done.json`` exists is skipped (resume-safe; a failed one exits 1).
``--dry-run`` prints the resolved config (the dict ``gru_runner.run_gru`` writes to config.yaml) and exits.
``--epochs N`` is for smoke tests only: it is refused under the default runs root, and the run folder gets a
``smoke.json`` before training starts; ``collect`` and ``matrix`` refuse a folder that carries one.

How the cv fold reaches ``thermal.train.gru_runner`` without editing it: the runner resolves its transfer set by
(dataset, version) on every access (``GRUSpec.transfer`` -> ``transfer_set``, the first match in ``TRANSFER_SETS``).
``cv_transfer_set(fold)`` puts ``TransferSet('rwthA-<fold>', 'rwth', 'A', '<fold>', outputs)`` IN FRONT of the module
dict for the duration of a ``with`` block of this process and restores the dict on exit, so the run-name slot (tag),
``transfer_overrides`` / ``check_transfer_spec`` (fold), ``train_config`` (Ts) and ``transfer_meta`` all see the cv
set; ``TRANSFER_SETS['rwthA']`` (paper) stays in the dict for every reader by tag.

Cycles 32 and 34 (the paper's test cycles; role ``hpo`` in every cv fold) are kept out as follows. ``train`` loads the
fold with the runner's own loader (``gru_runner.load_transfer_data``) and, before anything else, drops the ``hpo``
evaluation profiles and the arrays of 32 and 34 from the fold data (``oof_fold_data``); ``run_gru`` is always called
with that data (``data=``), so it predicts and stores only the fold's ``test`` and ``val`` cycles (the spec keeps
``eval_ids`` None, as the stored runs). Before training the evaluated cycles are asserted to be exactly test + val;
after the run ``check_run_outputs`` reads the key NAMES of preds.npz, the split names of metrics.json and the
split / profile columns of per_profile.csv and turns done.json into ``status: failed`` (exit 1) if any hpo key, any
cycle 32 / 34 or any test / val cycle other than the fold's is found. ``collect`` reads every stored array through
``GuardedNpz``, which raises ``ForbiddenKeyError`` for a key of the role ``hpo`` or of cycle 32 / 34 before the array
is touched; it never opens the SFAN runs' metrics.json or per_profile.csv (they hold hpo numbers).

**matrix** ``--list`` prints the 30 run names (seed-major: all of seed 0 first; inside a seed ref cv0..cv4, then
hpobest cv0..cv4). ``--run --jobs N`` runs the missing ones N at a time, one ``train`` subprocess per run
(``sys.executable -I -X utf8``; OMP / MKL threads = ``--threads``; stdout / stderr to ``<run folder>/stdout.txt``),
appends one line per start / finish to ``<runs-root>/_batch.log`` and exits non-zero if any run failed.

**collect** writes ``<out>.md`` and ``<out>.json`` with the four signals for three rows: SFAN
``v3d-rwth-A`` (stored step-12 runs, lsq start = the ``oracle`` folders under ``--sfan-root``, default
``reports/runs/step12/rwth``), GRU ``ref`` and GRU ``hpobest``. It refuses (exit 2, nothing written) unless all 30 GRU
runs and all 15 SFAN runs are complete, no GRU run is a smoke run, every GRU run's config.yaml equals the resolved
recipe config of its (recipe, fold, seed, device, threads) except ``command``, and all 30 GRU runs report the same
device (metrics.json ``device`` and the device record of step20.json). ``--partial`` prints diagnostics of the
complete runs, clearly marked, without comparisons or verdicts, and writes nothing.

Definitions (fixed; implemented exactly):

* Rotor = output column 0 (``targets[0] == 'rotor'`` is asserted). Residual e = prediction - measurement, in K.
* Signal 1, per row and seed: the residuals of the 33 held-out cycles concatenated (each cycle from the fold model
  that held it out): MAE, MSE, RMSE; worst case = the maximum over cycles of max |e|. Then mean ± sd over the three
  seeds (ddof 0).
* Verdict of a GRU row against SFAN on a metric (the §34 rule): with d = mean(GRU) - mean(SFAN) and threshold = the
  larger of the two seed sds (ddof 0), "better" if d < -threshold, "worse" if d > threshold, otherwise
  "indistinguishable" (|d| == threshold is indistinguishable); lower error = better.
* Signal 2, per GRU row: per cycle, the seed-mean MAE of the GRU minus the seed-mean MAE of SFAN; the mean of these 33
  differences (each cycle one unit); a percentile bootstrap over cycles: 10,000 resamples of 33 cycles with
  replacement, a fresh ``numpy.random.default_rng(20261109)`` per row (the interval does not depend on the order in
  which the rows are computed), the 2.5 / 97.5 percentiles of the resampled means (``numpy.percentile``, linear); the
  number of cycles on which each model is lower (and ties).
* "Holds out of fold" for a recipe (the specification with its note 44.1, written before any run): verdict "better" on the
  pooled MAE AND the bootstrap interval lies wholly below zero (upper bound < 0: the GRU lower on both readings). A
  "better" pooled verdict with an interval that includes zero, or that lies above zero (possible only when the
  sample-weighted and the cycle-weighted means disagree in sign), does not hold; both cases are flagged in the record.
* Signal 3, per row: the per-cycle mean residual (mean over the cycle's samples, then mean over the three seeds); its
  standard deviation over the 33 cycles (ddof 0); the ratio GRU / SFAN; the Pearson correlation between each GRU row's
  and SFAN's per-cycle mean residuals. Per-cycle table: cycle id, fold, coolant setpoint (meta.json
  ``profiles[id].setpoint_c``), duration in minutes, per-row seed-mean MAE and mean residual.
* Signal 4, per row: the leave-one-cycle-out R² = 1 - SSE / SST of the per-cycle mean residual over the 33 held-out
  predictions, SST about the mean of the 33 targets, from (a) the start offsets rotor(0) - coolant(0) and
  stator(0) - coolant(0) (row 0 of the raw cache ``profiles.npz``); (b) cycle-level input statistics of the raw cache:
  mean |i|, mean i², mean |speed|, mean speed², mean |i|·|speed|, mean coolant, sd coolant (ddof 0), duration in
  hours, share of samples with |speed| < 10. Ridge regression with penalty 1.0 on the features standardised inside
  each training split (mean / sd ddof 0 of the 32 training cycles; a zero sd is replaced by 1), unpenalised intercept
  (the training mean of the target).
* Outcome (derived mechanically): both recipes hold -> "holds"; exactly one -> "mixed"; none -> "does not
  hold". The level-spread test of the "holds" branch is the signal-3 ratio GRU / SFAN < 0.8, reported per recipe.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path, PurePath
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

# a non-UTF-8 console (cp1252 on Windows; -I ignores PYTHONUTF8) must not kill a run: characters the console cannot
# encode are printed as '?' (reports and logs written to files keep theirs)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

REPO = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

DEFAULT_RUNS_ROOT = REPO / "reports" / "runs" / "step20" / "rwth"
DEFAULT_SFAN_ROOT = REPO / "reports" / "runs" / "step12" / "rwth"
DEFAULT_OUT = REPO / "reports" / "step20_rwth_oof"
RECIPES: dict[str, str] = {"ref": "configs/model/gru_ref.yaml", "hpobest": "configs/model/gru_hpo_best.yaml"}
CV_FOLDS: tuple[str, ...] = tuple(f"cv{k}" for k in range(5))
SEEDS: tuple[int, ...] = (0, 1, 2)
INIT = "oracle"                                  # measured start (the trained map from the outputs at t = 0)
DATASET, VERSION, BASE_TAG = "rwth", "A", "rwthA"
DG_TAG = "dg-slew2"
RECIPE_EPOCHS = 800                              # the cap of both recipe files
DEFAULT_THREADS: dict[str, int] = {"cpu": 2, "cuda": 1}
SFAN_VARIANT = "v3d-rwth-A"
SFAN_ROW = "sfan"
ROWS: tuple[str, ...] = (SFAN_ROW,) + tuple(f"gru-{r}" for r in RECIPES)
ROW_LABEL: dict[str, str] = {SFAN_ROW: f"SFAN {SFAN_VARIANT} (stored, lsq)", "gru-ref": "GRU ref",
                             "gru-hpobest": "GRU hpobest"}
FORBIDDEN_PIDS: frozenset[int] = frozenset({32, 34})
FORBIDDEN_ROLE = "hpo"
KEEP_SPLITS: tuple[str, ...] = ("test", "val")
N_CYCLES = 33
ROTOR = 0
BOOT_N = 10_000
BOOT_SEED = 20261109
BOOT_LEVEL = 0.95
RIDGE_ALPHA = 1.0
SPREAD_RATIO = 0.8
SLOW_SPEED = 10.0
SMOKE_MARKER = "smoke.json"
STEP20_RECORD = "step20.json"
BATCH_LOG = "_batch.log"
METRICS = ("mae", "mse", "rmse", "worst")
START_FEATURES = ("rotor0_minus_coolant0", "stator0_minus_coolant0")
INPUT_FEATURES = ("mean_abs_i", "mean_i2", "mean_abs_speed", "mean_speed2", "mean_abs_i_abs_speed", "mean_coolant",
                  "sd_coolant", "duration_h", "share_abs_speed_lt_10")
RWTH_COLUMNS = ("i", "motor_speed", "torque", "coolant", "ambient", "rotor", "stator")


class ForbiddenKeyError(KeyError):
    """A stored key of the role ``hpo`` or of cycle 32 / 34 was requested (no test read)."""


class CollectRefused(RuntimeError):
    """``collect`` cannot write a record (incomplete matrix, smoke run, config / device mismatch)."""


# ----------------------------------------------------------------------------------------------
# names
# ----------------------------------------------------------------------------------------------
def cv_tag(fold: str) -> str:
    return f"{BASE_TAG}-{fold}"


def gru_run_name(recipe: str, fold: str, seed: int) -> str:
    """``gru__<recipe>__rwthA-<fold>__oracle__dg-slew2__s<seed>``."""
    if recipe not in RECIPES or fold not in CV_FOLDS or int(seed) not in SEEDS:
        raise ValueError(f"not a step-20 run: {recipe!r} {fold!r} {seed!r}")
    return f"gru__{recipe}__{cv_tag(fold)}__{INIT}__{DG_TAG}__s{int(seed)}"


def sfan_run_name(fold: str, seed: int) -> str:
    """The stored step-12 comparator (lsq start = the ``oracle`` folder; not ``oracle-pm`` / ``oracle-run-steady``)."""
    return f"sfan__{SFAN_VARIANT}__{fold}__{INIT}__{DG_TAG}__s{int(seed)}"


def matrix_runs() -> list[tuple[str, str, int]]:
    """The 30 runs (recipe, fold, seed), seed-major."""
    return [(r, f, s) for s in SEEDS for r in RECIPES for f in CV_FOLDS]


def row_of(recipe: str) -> str:
    return f"gru-{recipe}"


# ----------------------------------------------------------------------------------------------
# guarded access to stored arrays (never a key of the role hpo, never cycle 32 / 34)
# ----------------------------------------------------------------------------------------------
_PID_RE = re.compile(r"(?:^|/)p(\d+)(?:/|$)")
_PRED_KEY_RE = re.compile(r"^([A-Za-z_@.0-9]+)/p(\d+)/(y|yhat)$")


def check_key(key: str) -> str:
    """``key`` unchanged, or ``ForbiddenKeyError`` for the role hpo or a cycle 32 / 34 key."""
    k = str(key)
    if k.split("/", 1)[0] == FORBIDDEN_ROLE:
        raise ForbiddenKeyError(f"refused: stored key {k!r} has the role {FORBIDDEN_ROLE!r} (plan §44, no test read)")
    m = _PID_RE.search(k)
    if m and int(m.group(1)) in FORBIDDEN_PIDS:
        raise ForbiddenKeyError(f"refused: stored key {k!r} belongs to cycle {int(m.group(1))} (plan §44)")
    return k


class GuardedNpz:
    """A lazily loaded .npz whose arrays are reachable only through ``check_key`` (key names are free to list)."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._z = np.load(self.path, allow_pickle=False)

    def __enter__(self) -> "GuardedNpz":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        self._z.close()

    @property
    def names(self) -> tuple[str, ...]:
        """Key names only (no array is read)."""
        return tuple(self._z.files)

    def __getitem__(self, key: str) -> np.ndarray:
        return np.asarray(self._z[check_key(key)])


def split_pids(names: Sequence[str], split: str) -> list[int]:
    """Cycle ids that have both ``<split>/pNNN/y`` and ``.../yhat`` among the key names (names only)."""
    seen: dict[int, set[str]] = {}
    for n in names:
        m = _PRED_KEY_RE.match(n)
        if m and m.group(1) == split:
            seen.setdefault(int(m.group(2)), set()).add(m.group(3))
    return sorted(p for p, kinds in seen.items() if kinds == {"y", "yhat"})


def read_rotor(path: Path | str, split: str, pids: Sequence[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{pid: (y, yhat)} of the rotor column (float64) for ``pids`` of ``split``; the split's cycles among the key
    names must be exactly ``pids``. The role hpo and cycles 32 / 34 raise ``ForbiddenKeyError``."""
    if split == FORBIDDEN_ROLE:
        raise ForbiddenKeyError(f"refused: split {split!r} (plan §44, no test read)")
    for p in pids:
        if int(p) in FORBIDDEN_PIDS:
            raise ForbiddenKeyError(f"refused: cycle {int(p)} (plan §44, no test read)")
    with GuardedNpz(path) as z:
        targets = [str(t) for t in z["targets"]]
        if not targets or targets[0] != "rotor":
            raise ValueError(f"{path}: targets {targets}, column 0 must be 'rotor'")
        present = split_pids(z.names, split)
        if sorted(int(p) for p in pids) != present:
            raise ValueError(f"{path}: {split} cycles {present}, expected {sorted(int(p) for p in pids)}")
        out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for p in pids:
            y, yh = z[f"{split}/p{int(p):03d}/y"], z[f"{split}/p{int(p):03d}/yhat"]
            if y.ndim != 2 or y.shape != yh.shape or y.shape[1] != len(targets) or y.shape[0] == 0:
                raise ValueError(f"{path}: {split} cycle {p}: y {y.shape} / yhat {yh.shape}")
            out[int(p)] = (y[:, ROTOR].astype(np.float64), yh[:, ROTOR].astype(np.float64))
    return out


# ----------------------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------------------
def cycle_stats(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    """Sufficient statistics of one cycle's residual e = yhat - y (K)."""
    e = np.asarray(yhat, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if e.ndim != 1 or e.size == 0:
        raise ValueError(f"residual of shape {e.shape}")
    a = np.abs(e)
    n = int(e.size)
    sae, sse, se = float(a.sum()), float((e * e).sum()), float(e.sum())
    return {"n": n, "sae": sae, "sse": sse, "sum_e": se, "max_abs": float(a.max()), "mae": sae / n, "mse": sse / n,
            "bias": se / n}


def pooled(cycles: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Signal 1 of one run set: MAE, MSE, RMSE over the concatenated residuals; worst = max over cycles of max |e|."""
    n = sum(int(c["n"]) for c in cycles)
    if not cycles or n == 0:
        raise ValueError("no cycle")
    mae = sum(c["sae"] for c in cycles) / n
    mse = sum(c["sse"] for c in cycles) / n
    worst = max(c["max_abs"] for c in cycles)
    if not all(math.isfinite(c["max_abs"]) for c in cycles):
        worst = math.nan
    return {"mae": float(mae), "mse": float(mse), "rmse": float(math.sqrt(mse)) if math.isfinite(mse) else math.nan,
            "worst": float(worst), "n": int(n)}


def mean_sd(vals: Sequence[float]) -> dict[str, Any]:
    """Seed mean ± sd (ddof 0); a non-finite value makes the row failed (mean / sd NaN)."""
    v = [float(x) for x in vals]
    if not v or not all(math.isfinite(x) for x in v):
        return {"mean": math.nan, "sd": math.nan, "n": len(v), "n_failed": sum(not math.isfinite(x) for x in v),
                "values": v}
    a = np.asarray(v, dtype=np.float64)
    return {"mean": float(a.mean()), "sd": float(a.std()), "n": int(a.size), "n_failed": 0, "values": v}


def verdict(gru: Mapping[str, Any], sfan: Mapping[str, Any]) -> dict[str, Any]:
    """§34 rule: better / worse only when |mean(GRU) - mean(SFAN)| > the larger seed sd; lower error = better."""
    if not all(math.isfinite(float(x)) for x in (gru["mean"], gru["sd"], sfan["mean"], sfan["sd"])):
        return {"class": "n/a", "diff": math.nan, "threshold": math.nan}
    thr = max(float(gru["sd"]), float(sfan["sd"]))
    d = float(gru["mean"]) - float(sfan["mean"])
    cls = "indistinguishable" if abs(d) <= thr else ("better" if d < 0 else "worse")
    return {"class": cls, "diff": d, "threshold": thr}


def paired_bootstrap(d: Sequence[float], n_boot: int = BOOT_N, seed: int = BOOT_SEED,
                     level: float = BOOT_LEVEL) -> dict[str, Any]:
    """Signal 2: mean of the per-cycle differences, percentile bootstrap over cycles (fresh Generator per call)."""
    x = np.asarray(d, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("no differences")
    out: dict[str, Any] = {"n_cycles": int(x.size), "n_resamples": int(n_boot), "seed": int(seed), "level": level,
                           "n_gru_lower": int((x < 0).sum()), "n_sfan_lower": int((x > 0).sum()),
                           "n_equal": int((x == 0).sum())}
    if not np.isfinite(x).all():
        return {**out, "mean": math.nan, "lo": math.nan, "hi": math.nan, "excludes_zero": False, "side": "n/a"}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(int(n_boot), x.size))
    means = x[idx].mean(axis=1)
    q = (1.0 - level) / 2.0
    lo, hi = (float(v) for v in np.percentile(means, [100.0 * q, 100.0 * (1.0 - q)]))
    side = "below zero" if hi < 0 else ("above zero" if lo > 0 else "includes zero")
    return {**out, "mean": float(x.mean()), "lo": lo, "hi": hi, "excludes_zero": bool(hi < 0 or lo > 0),
            "side": side}


def level_stats(b_gru: Sequence[float], b_sfan: Sequence[float]) -> dict[str, float]:
    """Signal 3 of one GRU row: the sd (ddof 0) over cycles of both rows, the ratio GRU / SFAN, Pearson r."""
    g, s = np.asarray(b_gru, dtype=np.float64), np.asarray(b_sfan, dtype=np.float64)
    if g.shape != s.shape or g.ndim != 1 or g.size < 2:
        raise ValueError(f"per-cycle levels of shapes {g.shape} / {s.shape}")
    sd_g, sd_s = float(g.std()), float(s.std())
    r = float(np.corrcoef(g, s)[0, 1]) if sd_g > 0 and sd_s > 0 else math.nan
    return {"sd_gru": sd_g, "sd_sfan": sd_s, "ratio": sd_g / sd_s if sd_s > 0 else math.nan, "pearson_r": r}


def loo_r2(X: np.ndarray, y: np.ndarray, alpha: float = RIDGE_ALPHA) -> dict[str, Any]:
    """Signal 4: leave-one-out R² (1 - SSE / SST, SST about the mean of all targets) of ridge regression (penalty
    ``alpha``, features standardised inside each training split, zero sd -> 1, unpenalised intercept)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    n, k = X.shape
    if y.shape != (n,) or n < 3:
        raise ValueError(f"X {X.shape}, y {y.shape}")
    pred = np.empty(n)
    for i in range(n):
        tr = np.arange(n) != i
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        Z = (X[tr] - mu) / sd
        ym = float(y[tr].mean())
        w = np.linalg.solve(Z.T @ Z + alpha * np.eye(k), Z.T @ (y[tr] - ym))
        pred[i] = ym + float(((X[i] - mu) / sd) @ w)
    sse = float(((y - pred) ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    return {"r2": 1.0 - sse / sst if sst > 0 else math.nan, "sse": sse, "sst": sst, "n": int(n), "k": int(k),
            "alpha": float(alpha), "pred": pred.tolist()}


def cycle_features(prof: np.ndarray, ts_s: float, columns: Sequence[str] = RWTH_COLUMNS) -> dict[str, float]:
    """Start offsets (row 0) and cycle-level input statistics of one raw cycle [n, 7] (signal 4)."""
    c = {name: j for j, name in enumerate(columns)}
    a = np.asarray(prof, dtype=np.float64)
    i, n, cool = a[:, c["i"]], a[:, c["motor_speed"]], a[:, c["coolant"]]
    return {"rotor0_minus_coolant0": float(a[0, c["rotor"]] - a[0, c["coolant"]]),
            "stator0_minus_coolant0": float(a[0, c["stator"]] - a[0, c["coolant"]]),
            "mean_abs_i": float(np.abs(i).mean()), "mean_i2": float((i * i).mean()),
            "mean_abs_speed": float(np.abs(n).mean()), "mean_speed2": float((n * n).mean()),
            "mean_abs_i_abs_speed": float((np.abs(i) * np.abs(n)).mean()), "mean_coolant": float(cool.mean()),
            "sd_coolant": float(cool.std()), "duration_h": float(a.shape[0] * ts_s / 3600.0),
            "share_abs_speed_lt_10": float((np.abs(n) < SLOW_SPEED).mean())}


def outcome(per_recipe: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The outcome line from per-recipe {verdict_mae, boot (signal 2), ratio (signal 3)}."""
    if any(v["verdict_mae"] == "n/a" or not math.isfinite(float(v["boot"]["hi"])) for v in per_recipe.values()):
        return {"label": "n/a", "holds": {}, "text": "n/a: a row has non-finite values (failed runs)"}
    holds = {r: bool(v["verdict_mae"] == "better" and v["boot"]["hi"] < 0) for r, v in per_recipe.items()}
    below = {r: bool(math.isfinite(v["ratio"]) and v["ratio"] < SPREAD_RATIO) for r, v in per_recipe.items()}
    n = sum(holds.values())
    label = "holds" if n == len(per_recipe) else ("mixed" if n else "does not hold")
    flags = []
    for r, v in per_recipe.items():
        if v["verdict_mae"] == "better" and not holds[r]:
            if v["boot"]["lo"] > 0:
                flags.append(f"{r}: pooled MAE 'better' but the cycle-paired interval lies ABOVE zero (SFAN lower per "
                             f"cycle): the two readings conflict in sign; counted as not holding (plan §44.1)")
            else:
                flags.append(f"{r}: pooled MAE 'better' but the cycle-paired interval {v['boot']['side']}: the pooled "
                             f"lead is not confirmed cycle by cycle; counted as not holding (plan §44.1)")
    if label == "holds":
        yes = [r for r in per_recipe if below[r]]
        if len(yes) == len(per_recipe):
            spread = (f"the GRU's level spread is below {SPREAD_RATIO} x SFAN's for both recipes: the inputs carry part "
                      "of the level, and a sensor-free arm for SFAN is justified (designed on the cv pool under a "
                      "section of its own)")
        elif yes:
            spread = (f"the GRU's level spread is below {SPREAD_RATIO} x SFAN's for {', '.join(yes)} only; plan §44 does "
                      "not say which recipe decides: the authors' decision")
        else:
            spread = (f"the GRU's level spread is not below {SPREAD_RATIO} x SFAN's for either recipe: no SFAN arm "
                      "follows from this rule")
        text = "the lead holds out of fold: the paper's sentence stands and gains the out-of-fold number; " + spread
    elif label == "mixed":
        text = (f"mixed (holds for {', '.join(r for r in per_recipe if holds[r])}, not for "
                f"{', '.join(r for r in per_recipe if not holds[r])}): reported as mixed; no arm is designed from it")
    else:
        text = ("the lead does not hold out of fold: the lead on cycles 32 and 34 is a property of those two cycles; "
                "the wording of the paper is the authors' decision")
    return {"label": label, "holds": holds, "spread_below": below, "flags": flags, "text": text}


# ----------------------------------------------------------------------------------------------
# the cv transfer set inside gru_runner (this process only; restored on exit)
# ----------------------------------------------------------------------------------------------
@contextmanager
def cv_transfer_set(fold: str) -> Iterator[Any]:
    """Within the block, ``gru_runner`` resolves (rwth, A) to ``TransferSet('rwthA-<fold>', 'rwth', 'A', <fold>)``
    (the cv set is put in front of ``TRANSFER_SETS``; the dict is restored in ``finally``)."""
    from thermal.train import gru_runner as gr

    if fold not in CV_FOLDS:
        raise ValueError(f"fold {fold!r} is not one of {CV_FOLDS}")
    saved = dict(gr.TRANSFER_SETS)
    if any(k.startswith(BASE_TAG + "-") for k in saved):
        raise RuntimeError(f"a cv transfer set is already registered: {sorted(saved)}")
    base = saved[BASE_TAG]
    if (base.dataset, base.version, base.fold, base.sensors) != (DATASET, VERSION, "paper", ()):
        raise RuntimeError(f"gru_runner.TRANSFER_SETS['{BASE_TAG}'] is not the §37.5 set: {base}")
    cv = replace(base, tag=cv_tag(fold), fold=fold)
    gr.TRANSFER_SETS.clear()
    gr.TRANSFER_SETS[cv.tag] = cv
    gr.TRANSFER_SETS.update(saved)
    try:
        if gr.transfer_set(DATASET, VERSION) is not cv:
            raise RuntimeError("the cv transfer set does not shadow the paper set")
        yield cv
    finally:
        gr.TRANSFER_SETS.clear()
        gr.TRANSFER_SETS.update(saved)


def recipe_config(recipe: str) -> tuple[Path, dict[str, Any]]:
    import yaml

    p = REPO / RECIPES[recipe]
    return p, (yaml.safe_load(p.read_text(encoding="utf-8")) or {})


def build_spec(recipe: str, fold: str, seed: int, device: str, threads: int, epochs: int | None = None):
    """(GRUSpec, recipe dict) of one run; call inside ``cv_transfer_set(fold)``. ``config_path`` is written with
    forward slashes on every OS (the stored runs' form)."""
    from thermal.train.gru_runner import load_spec

    cfg_path, cfg = recipe_config(recipe)
    ov: dict[str, Any] = {"fold": fold, "seed": int(seed), "init": INIT, "threads": int(threads), "device": device,
                          "dataset": DATASET, "version": VERSION}
    if epochs is not None:
        ov["epochs"] = int(epochs)
    spec = load_spec(cfg_path, **ov)
    spec = replace(spec, config_path=PurePath(spec.config_path).as_posix())
    t = spec.transfer
    want = gru_run_name(recipe, fold, seed)
    if (spec.primary_name, spec.fold, t.tag, t.fold, spec.variant, spec.init, spec.arch) != (
            want, fold, cv_tag(fold), fold, recipe, INIT, "gru"):
        raise RuntimeError(f"resolved spec {spec.primary_name} / fold {spec.fold} / set {t.tag} ({t.fold}) / variant "
                           f"{spec.variant} / init {spec.init} / arch {spec.arch} is not the step-20 run {want}")
    return spec, cfg


def resolved_config(spec: Any, cfg: Mapping[str, Any], command: str) -> dict[str, Any]:
    """The dict ``gru_runner.run_gru`` writes to config.yaml, as read back from YAML (call inside the cv block)."""
    import yaml

    from thermal.train.gru_runner import train_config
    from thermal.train.logging import _jsonable
    from thermal.train.loop import config_dict

    c = {"spec": spec.as_dict(), "model_config": dict(cfg), "train": config_dict(train_config(spec)),
         "fold": spec.fold, "seed": spec.seed, "deglitch": spec.dg.as_dict(), "eval_init": spec.init,
         "command": command}
    return yaml.safe_load(yaml.safe_dump(_jsonable(c), sort_keys=False))


def dict_diff(a: Any, b: Any, path: str = "") -> list[str]:
    """Dotted paths where two parsed YAML / JSON trees differ."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        out: list[str] = []
        for k in list(a) + [k for k in b if k not in a]:
            p = f"{path}.{k}" if path else str(k)
            if k not in a or k not in b:
                out.append(p)
            else:
                out += dict_diff(a[k], b[k], p)
        return out
    return [] if a == b else [path]


def oof_fold_data(tset: Any) -> Any:
    """The runner's fold data of the cv set with the hpo role removed: evaluation profiles of test + val only, and
    no array of cycles 32 / 34 left in ``raw`` (any later access fails with KeyError)."""
    from thermal.train.gru_runner import load_transfer_data

    data = load_transfer_data(tset)
    fold = data.fold
    if fold.name != tset.fold or set(int(p) for p in fold.hpo) != set(FORBIDDEN_PIDS):
        raise RuntimeError(f"fold {fold.name}: hpo {fold.hpo}, expected {sorted(FORBIDDEN_PIDS)} (plan §44)")
    keep = set(int(p) for p in fold.test) | set(int(p) for p in fold.val)
    if keep & FORBIDDEN_PIDS or set(int(p) for p in fold.train) & FORBIDDEN_PIDS:
        raise RuntimeError(f"fold {fold.name}: cycle 32 / 34 in train / val / test")
    evals = [e for e in data.evals if e.split in KEEP_SPLITS]
    raw = {int(p): a for p, a in data.raw.items() if int(p) not in FORBIDDEN_PIDS}
    out = replace(data, raw=raw, evals=evals)
    got = sorted(int(e.pid) for e in out.evals)
    if got != sorted(keep) or any(e.split == FORBIDDEN_ROLE for e in out.evals):
        raise RuntimeError(f"evaluated cycles {got}, expected test + val {sorted(keep)}")
    return out


def check_run_outputs(run_dir: Path, fold: Any) -> list[str]:
    """Problems of a finished GRU run folder (key NAMES of preds.npz, split names of metrics.json, split / profile
    columns of per_profile.csv): any hpo key, any cycle 32 / 34, test / val cycles other than the fold's."""
    problems: list[str] = []
    with np.load(run_dir / "preds.npz", allow_pickle=False) as z:
        names = list(z.files)
    for n in names:
        if n == "targets":
            continue
        m = _PRED_KEY_RE.match(n)
        if not m:
            problems.append(f"preds.npz: unexpected key {n!r}")
        elif m.group(1) not in KEEP_SPLITS:
            problems.append(f"preds.npz: key {n!r} of the split {m.group(1)!r}")
        elif int(m.group(2)) in FORBIDDEN_PIDS:
            problems.append(f"preds.npz: key {n!r} of cycle {int(m.group(2))}")
    for split, want in (("test", fold.test), ("val", fold.val)):
        got = split_pids(names, split)
        if got != sorted(int(p) for p in want):
            problems.append(f"preds.npz: {split} cycles {got}, the fold's {sorted(int(p) for p in want)}")
    met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    bad = sorted(set(met.get("splits", {})) - set(KEEP_SPLITS))
    if bad:
        problems.append(f"metrics.json: splits {bad}")
    with open(run_dir / "per_profile.csv", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                pid = int(float(row.get("profile_id") or "x"))
            except ValueError:
                pid = None
            if row.get("split") not in KEEP_SPLITS or pid is None or pid in FORBIDDEN_PIDS:
                problems.append(f"per_profile.csv: a row of split {row.get('split')!r} / cycle {row.get('profile_id')}")
                break
    return problems


def device_record(device: str, threads: int) -> dict[str, Any]:
    """Where the run trains (all 30 runs on one device, which is recorded)."""
    import torch

    rec: dict[str, Any] = {"device": device, "threads": int(threads), "platform": platform.platform(),
                           "machine": platform.machine(), "processor": platform.processor() or platform.machine(),
                           "cpu_count": os.cpu_count(), "python": platform.python_version(),
                           "torch": torch.__version__}
    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda but torch.cuda.is_available() is False")
        rec["cuda_name"] = torch.cuda.get_device_name(0)
        rec["cuda_version"] = torch.version.cuda
        rec["device_id"] = f"cuda: {rec['cuda_name']}"
    else:
        rec["device_id"] = f"cpu: {rec['processor']} ({rec['machine']}, {rec['cpu_count']} logical CPUs)"
    return rec


def _write_json(path: Path, doc: Mapping[str, Any]) -> None:
    from thermal.train.logging import _jsonable

    path.write_text(json.dumps(_jsonable(doc), indent=1) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------
# train
# ----------------------------------------------------------------------------------------------
def cmd_train(a: argparse.Namespace) -> int:
    from thermal.train.logging import run_complete, run_failed

    root = Path(a.runs_root).resolve()
    name = gru_run_name(a.recipe, a.fold, a.seed)
    run_dir = root / name
    smoke = a.epochs is not None
    if smoke and root == DEFAULT_RUNS_ROOT.resolve():
        raise SystemExit(f"--epochs is for smoke tests and is refused under the batch root {DEFAULT_RUNS_ROOT}")
    if (run_dir / SMOKE_MARKER).exists() and not smoke:
        print(f"REFUSED (a smoke run folder; delete it to run the real one) {name}", flush=True)
        return 2
    if smoke and run_dir.exists() and not (run_dir / SMOKE_MARKER).exists() and any(
            f.name != "stdout.txt" for f in run_dir.iterdir()):          # matrix --run creates stdout.txt first
        print(f"REFUSED (a non-smoke run folder exists) {name}", flush=True)
        return 2
    if not a.dry_run and run_complete(run_dir):
        print(f"skip (done) {name}", flush=True)
        return 0
    if not a.dry_run and run_failed(run_dir):
        print(f"skip (FAILED earlier; delete the folder to rerun) {name}", flush=True)
        return 1
    threads = int(a.threads if a.threads is not None else DEFAULT_THREADS[a.device])
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # before the first torch import
        os.environ.setdefault(var, str(threads))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS (as scripts/16_gru_baseline.py)

    from thermal.data import external
    from thermal.train.gru_runner import build_model, run_gru, transfer_param_counts

    command = " ".join(sys.argv)
    with cv_transfer_set(a.fold) as tset:
        spec, cfg = build_spec(a.recipe, a.fold, a.seed, a.device, threads, a.epochs)
        fold = external.load_folds(DATASET)[a.fold]
        if a.dry_run:
            print(json.dumps({"run": name, "transfer": tset.tag, "config": resolved_config(spec, cfg, command),
                              "param_counts": build_model(spec).param_count(),
                              "expected_counts": transfer_param_counts(spec), "n_train_cycles": len(fold.train),
                              "val_ids": list(fold.val), "test_ids": list(fold.test),
                              "evaluated_ids": sorted(list(fold.test) + list(fold.val)),
                              "excluded_hpo_ids": list(fold.hpo), "smoke": smoke, "runs_root": str(root)}, indent=1))
            return 0
        run_dir.mkdir(parents=True, exist_ok=True)
        if smoke:
            _write_json(run_dir / SMOKE_MARKER, {"smoke": True, "epochs": int(a.epochs), "run": name,
                                                 "note": "smoke run (--epochs): refused by collect and matrix"})
        record = {"plan": "§44 (step 20)", "run": name, "recipe": a.recipe, "fold": a.fold, "seed": int(a.seed),
                  "transfer_set": {"tag": tset.tag, "dataset": tset.dataset, "version": tset.version,
                                   "fold": tset.fold, "outputs": list(tset.outputs)},
                  "smoke": smoke, "epochs_cap": spec.epochs, "evaluated_ids": sorted(list(fold.test) + list(fold.val)),
                  "excluded_hpo_ids": list(fold.hpo), "device_record": device_record(a.device, threads),
                  "started": datetime.now().isoformat(timespec="seconds"), "post_check": "pending"}
        _write_json(run_dir / STEP20_RECORD, record)
        data = oof_fold_data(tset)
        print(f"spec: {json.dumps(spec.as_dict())}", flush=True)
        print(f"[{name}] evaluated cycles {sorted(int(e.pid) for e in data.evals)} (test + val; hpo removed)",
              flush=True)
        t0 = time.perf_counter()
        res = run_gru(spec, runs_root=root, data=data, log=lambda m: print(m, flush=True), model_cfg=cfg)
    met = res[spec.init]
    problems = check_run_outputs(run_dir, fold)
    if problems:
        _write_json(run_dir / "done.json", {"primary": name, "status": "failed", "phase": "step20 post-run check",
                                            "error": "; ".join(problems)})
        record.update(post_check="FAILED", problems=problems)
        _write_json(run_dir / STEP20_RECORD, record)
        print(f"[{name}] FAILED the post-run check: {problems}", flush=True)
        return 1
    record.update(post_check="passed", finished=datetime.now().isoformat(timespec="seconds"))
    _write_json(run_dir / STEP20_RECORD, record)
    print(json.dumps({"run": name, "wall_s": round(time.perf_counter() - t0, 1), "best_epoch": met["best_epoch"],
                      "best_val_score": met["best_val_score"], "epochs_run": met["epochs_run"],
                      "stopped_early": met["stopped_early"],
                      "epoch_time_s_median": met.get("epoch_time_s_median")}), flush=True)
    return 0


# ----------------------------------------------------------------------------------------------
# matrix
# ----------------------------------------------------------------------------------------------
def cmd_matrix(a: argparse.Namespace) -> int:
    runs = matrix_runs()
    if a.list:
        print("\n".join(gru_run_name(*r) for r in runs))
        return 0
    from thermal.train.logging import run_complete, run_failed

    root = Path(a.runs_root).resolve()
    smoke = a.epochs is not None
    if smoke and root == DEFAULT_RUNS_ROOT.resolve():
        raise SystemExit(f"--epochs is for smoke tests and is refused under the batch root {DEFAULT_RUNS_ROOT}")
    root.mkdir(parents=True, exist_ok=True)
    threads = int(a.threads if a.threads is not None else DEFAULT_THREADS[a.device])
    log_path = root / BATCH_LOG

    def log(msg: str) -> None:
        line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    failures = 0
    pending: list[tuple[str, str, int]] = []
    for r in runs:
        d = root / gru_run_name(*r)
        if (d / SMOKE_MARKER).exists() and not smoke:
            log(f"REFUSED (smoke run folder in the batch root; delete it) {d.name}")
            failures += 1
        elif run_complete(d):
            log(f"skip (done) {d.name}")
        elif run_failed(d):
            log(f"skip (FAILED earlier; delete the folder to rerun) {d.name}")
            failures += 1
        else:
            pending.append(r)
    log(f"{len(pending)} run(s) to train, {a.jobs} at a time, device {a.device}, {threads} thread(s) each, "
        f"python {sys.executable}")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    popen_kw: dict[str, Any] = {"cwd": str(REPO), "env": env}
    if os.name == "nt":
        popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kw["start_new_session"] = True
    running: dict[str, tuple[subprocess.Popen, float, Any]] = {}
    while pending or running:
        while pending and len(running) < a.jobs:
            recipe, fold, seed = pending.pop(0)
            name = gru_run_name(recipe, fold, seed)
            d = root / name
            d.mkdir(parents=True, exist_ok=True)
            fh = open(d / "stdout.txt", "a", encoding="utf-8")
            cmd = [sys.executable, "-I", "-X", "utf8", str(SCRIPT), "train", "--recipe", recipe, "--fold", fold,
                   "--seed", str(seed), "--runs-root", str(root), "--device", a.device, "--threads", str(threads)]
            if smoke:
                cmd += ["--epochs", str(int(a.epochs))]
            p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, **popen_kw)
            running[name] = (p, time.time(), fh)
            log(f"start pid {p.pid} {name}")
        for name in list(running):
            p, t0, fh = running[name]
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            del running[name]
            ok = rc == 0 and run_complete(root / name)
            failures += 0 if ok else 1
            log(f"{'done' if ok else 'FAILED'} rc {rc} {name} after {(time.time() - t0) / 60:.1f} min")
        if running:
            time.sleep(a.poll_s)
    log(f"finished: {failures} failure(s)")
    return 1 if failures else 0


# ----------------------------------------------------------------------------------------------
# collect
# ----------------------------------------------------------------------------------------------
def gru_run_problem(d: Path) -> str | None:
    """Why a GRU run folder cannot enter the record (None = complete)."""
    from thermal.train.logging import run_status

    if not d.is_dir():
        return "missing"
    if (d / SMOKE_MARKER).exists():
        return "smoke run (smoke.json): refused"
    st = run_status(d)
    if st != "done":
        return "failed (done.json status failed)" if st == "failed" else "no done.json (not finished)"
    for f in ("config.yaml", "metrics.json", "preds.npz", STEP20_RECORD):
        if not (d / f).is_file():
            return f"no {f}"
    return None


def sfan_run_problem(d: Path) -> str | None:
    from thermal.train.logging import run_status

    if not d.is_dir():
        return "missing"
    if run_status(d) != "done":
        return "not complete (done.json)"
    done = json.loads((d / "done.json").read_text(encoding="utf-8"))
    if done.get("primary") != d.name:
        return f"done.json primary {done.get('primary')!r}"
    for f in ("config.yaml", "preds.npz"):
        if not (d / f).is_file():
            return f"no {f}"
    return None


def inventory(runs_root: Path, sfan_root: Path) -> dict[str, Any]:
    """Run folders of the three rows and the problems that block the record."""
    gru: dict[tuple[str, str, int], Path] = {}
    sfan: dict[tuple[str, int], Path] = {}
    problems: list[str] = []
    for recipe, fold, seed in matrix_runs():
        d = runs_root / gru_run_name(recipe, fold, seed)
        pr = gru_run_problem(d)
        if pr:
            problems.append(f"{d.name}: {pr}")
        else:
            gru[(recipe, fold, seed)] = d
    for fold in CV_FOLDS:
        for seed in SEEDS:
            d = sfan_root / sfan_run_name(fold, seed)
            pr = sfan_run_problem(d)
            if pr:
                problems.append(f"{d.name}: {pr}")
            else:
                sfan[(fold, seed)] = d
    return {"gru": gru, "sfan": sfan, "problems": problems}


def validate_gru_run(d: Path, recipe: str, fold: str, seed: int) -> tuple[list[str], dict[str, Any]]:
    """Content checks of one complete GRU run: config.yaml = the resolved recipe config (except ``command``),
    metrics.json (set, fold, device, no hpo split), step20.json (post-check passed, not smoke). Returns (problems,
    run info for the record)."""
    import yaml

    problems: list[str] = []
    cfg_run = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) or {}
    sp = cfg_run.get("spec", {})
    device, threads = str(sp.get("device")), int(sp.get("threads", -1))
    with cv_transfer_set(fold):
        spec, cfg = build_spec(recipe, fold, seed, device, threads)
        want = resolved_config(spec, cfg, command="")
    diff = [k for k in dict_diff(cfg_run, want) if k != "command"]
    if diff:
        problems.append(f"config.yaml differs from the recipe config at {diff}")
    met = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    if met.get("transfer") != cv_tag(fold) or met.get("fold") != fold or met.get("device") != device:
        problems.append(f"metrics.json transfer {met.get('transfer')!r} fold {met.get('fold')!r} device "
                        f"{met.get('device')!r}")
    if set(met.get("splits", {})) - set(KEEP_SPLITS):
        problems.append(f"metrics.json splits {sorted(met.get('splits', {}))}")
    rec = json.loads((d / STEP20_RECORD).read_text(encoding="utf-8"))
    if rec.get("smoke") or rec.get("post_check") != "passed":
        problems.append(f"step20.json smoke {rec.get('smoke')} post_check {rec.get('post_check')!r}")
    dev = rec.get("device_record", {})
    info = {"run": d.name, "recipe": recipe, "fold": fold, "seed": seed, "device": met.get("device"),
            "device_id": dev.get("device_id"), "threads": threads, "epochs_run": met.get("epochs_run"),
            "best_epoch": met.get("best_epoch"), "stopped_early": met.get("stopped_early"),
            "train_time_s": met.get("train_time_s"), "epoch_time_s_median": met.get("epoch_time_s_median"),
            "device_record": dev}
    return problems, info


def validate_sfan_run(d: Path, fold: str, seed: int) -> list[str]:
    import yaml

    c = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) or {}
    got = (c.get("fold"), c.get("seed"), c.get("eval_init"), (c.get("spec") or {}).get("variant"))
    return [] if got == (fold, seed, INIT, SFAN_VARIANT) else [f"{d.name}: config.yaml fold/seed/init/variant {got}"]


def rwth_reference(test_ids: Sequence[int]) -> dict[str, Any]:
    """Splits, meta and the raw cycles (33 test-eligible cycles only, through ``GuardedNpz``)."""
    from thermal.data import external

    ds = external.dataset_spec(DATASET)
    cols = json.loads((ds.processed_path / "columns.json").read_text(encoding="utf-8"))["columns"]
    if tuple(cols) != RWTH_COLUMNS:
        raise ValueError(f"columns.json {cols}, expected {RWTH_COLUMNS}")
    meta = external.load_meta(DATASET)
    ts = float(meta.get("ts_s", 1.0))
    with GuardedNpz(ds.processed_path / "profiles.npz") as z:
        prof = {int(p): z[f"p{int(p):03d}"] for p in test_ids}
    return {"columns": cols, "ts_s": ts, "profiles": prof,
            "setpoint": {int(p): meta["profiles"][str(int(p))]["setpoint_c"] for p in test_ids}}


def read_rows(inv: Mapping[str, Any], folds: Mapping[str, Any], y_ref: Mapping[int, np.ndarray]
              ) -> dict[str, dict[int, dict[int, dict[str, float]]]]:
    """stats[row][seed][pid] = ``cycle_stats`` of the run that held the cycle out; the measured rotor of every run
    must equal the raw cache's."""
    stats: dict[str, dict[int, dict[int, dict[str, float]]]] = {}

    def add(row: str, seed: int, path: Path, fold: str) -> None:
        cyc = read_rotor(path / "preds.npz", "test", folds[fold].test)
        for p, (y, yh) in cyc.items():
            ref = y_ref[p]
            if y.shape != ref.shape or not np.array_equal(y, ref):
                raise ValueError(f"{path.name}: the measured rotor of cycle {p} differs from the raw cache")
            stats.setdefault(row, {}).setdefault(seed, {})[p] = cycle_stats(y, yh)

    for (fold, seed), d in sorted(inv["sfan"].items()):
        add(SFAN_ROW, seed, d, fold)
    for (recipe, fold, seed), d in sorted(inv["gru"].items()):
        add(row_of(recipe), seed, d, fold)
    return stats


def complete_seeds(stats_row: Mapping[int, Mapping[int, Any]], test_ids: Sequence[int]) -> list[int]:
    return [s for s in SEEDS if set(stats_row.get(s, {})) == set(test_ids)]


def signal1(stats_row: Mapping[int, Mapping[int, Mapping[str, float]]], seeds: Sequence[int],
            test_ids: Sequence[int]) -> dict[str, Any]:
    per_seed = {s: pooled([stats_row[s][p] for p in test_ids]) for s in seeds}
    return {"per_seed": per_seed, **{m: mean_sd([per_seed[s][m] for s in seeds]) for m in METRICS}}


def per_cycle(stats_row: Mapping[int, Mapping[int, Mapping[str, float]]], key: str,
              test_ids: Sequence[int]) -> np.ndarray:
    """Seed mean of a per-cycle statistic ([33], ordered as ``test_ids``)."""
    return np.array([np.mean([stats_row[s][p][key] for s in SEEDS]) for p in test_ids], dtype=np.float64)


def step18_form(stats_row: Mapping[int, Mapping[int, Mapping[str, float]]], folds: Mapping[str, Any]) -> dict[str, Any]:
    """Reader check only (not a signal of §44): pooled MSE / MAE per fold-seed run, mean ± sd over the 15 runs."""
    runs = [pooled([stats_row[s][p] for p in folds[f].test]) for f in CV_FOLDS for s in SEEDS]
    return {"mse": mean_sd([r["mse"] for r in runs]), "mae": mean_sd([r["mae"] for r in runs]), "n_runs": len(runs)}


def feature_matrices(ref: Mapping[str, Any], test_ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """(start offsets [33, 2], cycle-level input statistics [33, 9]) of signal 4, rows ordered as ``test_ids``."""
    feats = {p: cycle_features(ref["profiles"][p], ref["ts_s"]) for p in test_ids}
    return (np.array([[feats[p][k] for k in START_FEATURES] for p in test_ids]),
            np.array([[feats[p][k] for k in INPUT_FEATURES] for p in test_ids]))


def analyse(stats: Mapping[str, Any], ref: Mapping[str, Any], cycle_fold: Mapping[int, str],
            test_ids: Sequence[int]) -> dict[str, Any]:
    """Signals 1-4, verdicts and the outcome (every row complete)."""
    X_start, X_inp = feature_matrices(ref, test_ids)
    s1 = {row: signal1(stats[row], SEEDS, test_ids) for row in ROWS}
    mae_c = {row: per_cycle(stats[row], "mae", test_ids) for row in ROWS}
    bias_c = {row: per_cycle(stats[row], "bias", test_ids) for row in ROWS}
    sd_c = {row: float(bias_c[row].std()) for row in ROWS}
    s4 = {row: {"start_offsets": loo_r2(X_start, bias_c[row]), "input_statistics": loo_r2(X_inp, bias_c[row])}
          for row in ROWS}
    gru_rows = [r for r in ROWS if r != SFAN_ROW]
    verdicts = {row: {m: verdict(s1[row][m], s1[SFAN_ROW][m]) for m in METRICS} for row in gru_rows}
    s2 = {row: paired_bootstrap(mae_c[row] - mae_c[SFAN_ROW]) for row in gru_rows}
    s3 = {row: level_stats(bias_c[row], bias_c[SFAN_ROW]) for row in gru_rows}
    per_recipe = {row.split("-", 1)[1]: {"verdict_mae": verdicts[row]["mae"]["class"], "boot": s2[row],
                                         "ratio": s3[row]["ratio"]} for row in gru_rows}
    table = [{"cycle": int(p), "fold": cycle_fold[p], "setpoint_c": ref["setpoint"][p],
              "duration_min": float(ref["profiles"][p].shape[0] * ref["ts_s"] / 60.0),
              **{f"mae_{row}": float(mae_c[row][j]) for row in ROWS},
              **{f"bias_{row}": float(bias_c[row][j]) for row in ROWS}} for j, p in enumerate(test_ids)]
    for row in ROWS:
        for k in ("start_offsets", "input_statistics"):
            s4[row][k] = {kk: v for kk, v in s4[row][k].items() if kk != "pred"}
    return {"signal1": s1, "verdicts": verdicts, "signal2": s2,
            "signal3": {"sd": sd_c, "vs_sfan": s3}, "signal4": s4, "per_cycle": table,
            "features": {"start": list(START_FEATURES), "inputs": list(INPUT_FEATURES)},
            "outcome": outcome(per_recipe)}


def _f(x: Any, nd: int = 3) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "n/a" if not math.isfinite(v) else f"{v:.{nd}f}"


def _ms(d: Mapping[str, Any], nd: int = 3) -> str:
    return f"{_f(d['mean'], nd)} ± {_f(d['sd'], nd)}"


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return Path(p).as_posix()


def _git_head() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True, timeout=10)
        return (out.stdout.strip() or None) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def render_md(rec: Mapping[str, Any]) -> str:
    a = rec["analysis"]
    L: list[str] = []
    L.append("# Step 20 (plan §44): the retrained GRU out of fold on the 33 RWTH cv cycles")
    L.append("")
    L.append(f"Written by `scripts/20_rwth_oof.py collect` on {rec['generated']} (git {rec['git_head']}). GRU runs: "
             f"`{rec['runs_root']}` (30); SFAN runs: `{rec['sfan_root']}` (15, `{SFAN_VARIANT}`, lsq start = the "
             "`oracle` folders, used as stored). Cycles 32 and 34 (role hpo) are not read: every stored array goes "
             "through a reader that refuses the role hpo and cycles 32 / 34.")
    L.append("")
    L.append(f"GRU device (all 30 runs): **{rec['device']['device']}**, {rec['device']['device_id']}; "
             f"{rec['device']['threads']} thread(s) per run.")
    L.append("")
    L.append("## Outcome (plan §44, derived mechanically)")
    L.append("")
    oc = a["outcome"]
    L.append(f"**{oc['label']}**: {oc['text']}.")
    for r, h in oc.get("holds", {}).items():
        L.append(f"- GRU {r}: pooled-MAE verdict {a['verdicts'][row_of(r)]['mae']['class']}, cycle-paired interval "
                 f"{a['signal2'][row_of(r)]['side']} -> holds: {'yes' if h else 'no'}; level-spread ratio "
                 f"{_f(a['signal3']['vs_sfan'][row_of(r)]['ratio'])} (< {SPREAD_RATIO}: "
                 f"{'yes' if oc['spread_below'][r] else 'no'})")
    for fl in oc.get("flags", []):
        L.append(f"- Note: {fl}")
    L.append("")
    L.append("## Signal 1: pooled over the 33 held-out cycles (rotor, K / K²; seed mean ± sd, ddof 0)")
    L.append("")
    L.append("| row | MAE | MSE | RMSE | worst case |")
    L.append("|---|---|---|---|---|")
    for row in ROWS:
        s = a["signal1"][row]
        L.append(f"| {ROW_LABEL[row]} | {_ms(s['mae'])} | {_ms(s['mse'])} | {_ms(s['rmse'])} | {_ms(s['worst'])} |")
    L.append("")
    L.append("Per seed (MAE / MSE / RMSE / worst case):")
    L.append("")
    for row in ROWS:
        ps = a["signal1"][row]["per_seed"]
        L.append(f"- {ROW_LABEL[row]}: " + "; ".join(
            f"s{s} {_f(ps[s]['mae'])} / {_f(ps[s]['mse'])} / {_f(ps[s]['rmse'])} / {_f(ps[s]['worst'])}"
            for s in SEEDS))
    L.append("")
    L.append("Verdicts against SFAN (§34 rule: d = GRU - SFAN, threshold = the larger seed sd):")
    L.append("")
    L.append("| row | MAE | MSE | RMSE | worst case |")
    L.append("|---|---|---|---|---|")
    for row in ROWS[1:]:
        L.append(f"| {ROW_LABEL[row]} | " + " | ".join(
            f"{v['class']} (d {_f(v['diff'])}, thr {_f(v['threshold'])})"
            for v in (a["verdicts"][row][m] for m in METRICS)) + " |")
    L.append("")
    L.append(f"## Signal 2: cycle-paired MAE difference GRU - SFAN (each cycle one unit; percentile bootstrap, "
             f"{BOOT_N:,} resamples, seed {BOOT_SEED}, {int(BOOT_LEVEL * 100)} %)")
    L.append("")
    L.append("| row | mean difference (K) | 95 % interval | side | cycles GRU lower | cycles SFAN lower | ties |")
    L.append("|---|---|---|---|---|---|---|")
    for row in ROWS[1:]:
        b = a["signal2"][row]
        L.append(f"| {ROW_LABEL[row]} | {_f(b['mean'])} | [{_f(b['lo'])}, {_f(b['hi'])}] | {b['side']} | "
                 f"{b['n_gru_lower']} | {b['n_sfan_lower']} | {b['n_equal']} |")
    L.append("")
    L.append("## Signal 3: per-cycle level (mean residual per cycle, seed mean; sd over the 33 cycles, ddof 0)")
    L.append("")
    L.append("| row | sd of the per-cycle mean residual (K) | ratio to SFAN | Pearson r with SFAN |")
    L.append("|---|---|---|---|")
    L.append(f"| {ROW_LABEL[SFAN_ROW]} | {_f(a['signal3']['sd'][SFAN_ROW])} | 1 | 1 |")
    for row in ROWS[1:]:
        v = a["signal3"]["vs_sfan"][row]
        L.append(f"| {ROW_LABEL[row]} | {_f(v['sd_gru'])} | {_f(v['ratio'])} | {_f(v['pearson_r'])} |")
    L.append("")
    L.append("Per cycle (seed-mean rotor MAE and mean residual, K):")
    L.append("")
    L.append("| cycle | fold | setpoint (°C) | duration (min) | " + " | ".join(f"MAE {ROW_LABEL[r]}" for r in ROWS)
             + " | " + " | ".join(f"mean res. {ROW_LABEL[r]}" for r in ROWS) + " |")
    L.append("|" + "---|" * (4 + 2 * len(ROWS)))
    for t in a["per_cycle"]:
        L.append(f"| {t['cycle']} | {t['fold']} | {t['setpoint_c']} | {_f(t['duration_min'], 1)} | "
                 + " | ".join(_f(t[f'mae_{r}']) for r in ROWS) + " | "
                 + " | ".join(_f(t[f'bias_{r}']) for r in ROWS) + " |")
    L.append("")
    L.append(f"## Signal 4 (diagnostic): leave-one-cycle-out R² of the per-cycle mean residual (ridge {RIDGE_ALPHA}, "
             "standardised features, unpenalised intercept; SST about the mean of the 33 cycles)")
    L.append("")
    L.append("| row | (a) start offsets | (b) cycle-level input statistics |")
    L.append("|---|---|---|")
    for row in ROWS:
        v = a["signal4"][row]
        L.append(f"| {ROW_LABEL[row]} | {_f(v['start_offsets']['r2'])} | {_f(v['input_statistics']['r2'])} |")
    L.append("")
    L.append(f"(a) {', '.join(START_FEATURES)}; (b) {', '.join(INPUT_FEATURES)} (raw cache values).")
    L.append("")
    L.append("## GRU runs")
    L.append("")
    L.append("| run | epochs run | best epoch | train time (s) | median epoch time (s) |")
    L.append("|---|---|---|---|---|")
    for g in rec["gru_runs"]:
        L.append(f"| {g['run']} | {g['epochs_run']} | {g['best_epoch']} | {_f(g['train_time_s'], 0)} | "
                 f"{_f(g['epoch_time_s_median'], 2)} |")
    L.append("")
    L.append("Definitions: the module docstring of `scripts/20_rwth_oof.py` (plan §44). Nothing is adopted and no "
             "model changes in this step; nothing enters the paper without the authors' decision.")
    return "\n".join(L) + "\n"


def cmd_collect(a: argparse.Namespace) -> int:
    try:
        return collect(Path(a.runs_root), Path(a.sfan_root), Path(a.out), partial=a.partial)
    except CollectRefused as exc:
        print(f"collect REFUSED (nothing written): {exc}", file=sys.stderr, flush=True)
        return 2


def collect(runs_root: Path, sfan_root: Path, out: Path, partial: bool = False) -> int:
    from thermal.data import external

    inv = inventory(runs_root, sfan_root)
    if inv["problems"] and not partial:
        raise CollectRefused(f"{len(inv['problems'])} run(s) not usable:\n  " + "\n  ".join(inv["problems"]))
    folds = {f: external.load_folds(DATASET)[f] for f in CV_FOLDS}
    test_ids = sorted(int(p) for f in CV_FOLDS for p in folds[f].test)
    if len(test_ids) != N_CYCLES or len(set(test_ids)) != N_CYCLES or set(test_ids) & FORBIDDEN_PIDS:
        raise CollectRefused(f"the cv test cycles are not 33 distinct cycles outside 32 / 34: {test_ids}")
    cycle_fold = {int(p): f for f in CV_FOLDS for p in folds[f].test}
    problems: list[str] = []
    gru_info: list[dict[str, Any]] = []
    for key, d in sorted(inv["gru"].items(), key=lambda kv: matrix_runs().index(kv[0])):
        pr, info = validate_gru_run(d, *key)
        problems += [f"{d.name}: {p}" for p in pr]
        gru_info.append(info)
        if pr and partial:
            del inv["gru"][key]
    for (fold, seed), d in sorted(inv["sfan"].items()):
        pr = validate_sfan_run(d, fold, seed)
        problems += pr
        if pr and partial:
            del inv["sfan"][(fold, seed)]
    devices = sorted({(str(g["device"]), str(g["device_id"])) for g in gru_info})
    if len(devices) > 1:
        problems.append(f"the GRU runs report {len(devices)} devices: {devices}")
    if problems and not partial:
        raise CollectRefused("\n  ".join(problems))
    ref = rwth_reference(test_ids)
    y_ref = {p: ref["profiles"][p][:, RWTH_COLUMNS.index("rotor")].astype(np.float64) for p in test_ids}
    stats = read_rows(inv, folds, y_ref)

    if partial:
        print("=" * 100)
        print("PARTIAL DIAGNOSTICS (plan §44; collect --partial): no comparison, no verdict, nothing written")
        print("=" * 100)
        print(f"GRU runs complete: {len(inv['gru'])} / 30; SFAN runs complete: {len(inv['sfan'])} / 15")
        for p in inv["problems"] + problems:
            print(f"  not usable: {p}")
        if devices:
            print(f"GRU devices: {devices}")
        if set(complete_seeds(stats.get(SFAN_ROW, {}), test_ids)) == set(SEEDS):
            chk = step18_form(stats[SFAN_ROW], folds)
            print(f"reader check, step-18 form (NOT a §44 signal; mean ± sd over {chk['n_runs']} fold-seed runs): "
                  f"SFAN pooled MSE {_ms(chk['mse'], 2)} K², MAE {_ms(chk['mae'], 2)} K")
        for row in ROWS:
            seeds = complete_seeds(stats.get(row, {}), test_ids)
            if not seeds:
                print(f"[{ROW_LABEL[row]}] no seed covers all 33 cycles")
                continue
            s1 = signal1(stats[row], seeds, test_ids)
            print(f"[{ROW_LABEL[row]}] signal 1 over seeds {seeds}: MAE {_ms(s1['mae'])} K, MSE {_ms(s1['mse'])} K², "
                  f"RMSE {_ms(s1['rmse'])} K, worst {_ms(s1['worst'])} K")
            if seeds == list(SEEDS):
                b = per_cycle(stats[row], "bias", test_ids)
                X_start, X_inp = feature_matrices(ref, test_ids)
                print(f"[{ROW_LABEL[row]}] signal 3: sd of the per-cycle mean residual {_f(b.std())} K; signal 4: "
                      f"LOO R² start offsets {_f(loo_r2(X_start, b)['r2'])}, input statistics "
                      f"{_f(loo_r2(X_inp, b)['r2'])}")
        return 0

    analysis = analyse(stats, ref, cycle_fold, test_ids)
    dev = gru_info[0]
    rec = {"plan": "§44 (step 20)", "generated": datetime.now().isoformat(timespec="seconds"), "git_head": _git_head(),
           "runs_root": _rel(runs_root), "sfan_root": _rel(sfan_root),
           "device": {"device": dev["device"], "device_id": dev["device_id"], "threads": dev["threads"],
                      "record": dev["device_record"]},
           "test_cycles": test_ids, "cycle_fold": {str(p): f for p, f in cycle_fold.items()},
           "excluded_cycles": sorted(FORBIDDEN_PIDS),
           "sfan_runs": [sfan_run_name(f, s) for f in CV_FOLDS for s in SEEDS],
           "gru_runs": [{k: v for k, v in g.items() if k != "device_record"} for g in gru_info],
           "definitions": {"rotor_column": ROTOR, "residual": "prediction - measurement (K)", "ddof": 0,
                           "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED, "level": BOOT_LEVEL,
                                         "method": "percentile, numpy.percentile linear, fresh Generator per row"},
                           "ridge_alpha": RIDGE_ALPHA, "spread_ratio": SPREAD_RATIO,
                           "holds": "pooled-MAE verdict 'better' and the bootstrap interval wholly below zero "
                                    "(plan §44.1; 'better' with an interval that includes or lies above zero is "
                                    "flagged and does not hold)"},
           "analysis": analysis}
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out.with_suffix(".json"), rec)
    out.with_suffix(".md").write_text(render_md(rec), encoding="utf-8")
    print(f"wrote {_rel(out.with_suffix('.md'))} and {_rel(out.with_suffix('.json'))}: outcome "
          f"{analysis['outcome']['label']}")
    return 0


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train one GRU run of plan §44")
    t.add_argument("--recipe", required=True, choices=list(RECIPES))
    t.add_argument("--fold", required=True, choices=list(CV_FOLDS))
    t.add_argument("--seed", required=True, type=int, choices=list(SEEDS))
    t.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    t.add_argument("--threads", type=int, default=None, help="torch / OMP / MKL threads (default 2 on cpu, 1 on cuda)")
    t.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))
    t.add_argument("--epochs", type=int, default=None, help="smoke tests only (refused under the batch root)")
    t.add_argument("--dry-run", action="store_true", help="print the resolved config and exit")
    m = sub.add_parser("matrix", help="list or run the 30 runs")
    g = m.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--run", action="store_true")
    m.add_argument("--jobs", type=int, default=1)
    m.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    m.add_argument("--threads", type=int, default=None, help="per run (default 2 on cpu, 1 on cuda)")
    m.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))
    m.add_argument("--poll-s", type=float, default=10.0)
    m.add_argument("--epochs", type=int, default=None,
                   help="smoke matrices only (passed to every train; refused under the batch root)")
    c = sub.add_parser("collect", help="write reports/step20_rwth_oof.{md,json}")
    c.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))
    c.add_argument("--sfan-root", default=str(DEFAULT_SFAN_ROOT))
    c.add_argument("--out", default=str(DEFAULT_OUT))
    c.add_argument("--partial", action="store_true", help="diagnostics of the complete runs; no verdict, no file")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "train":
        return cmd_train(a)
    if a.cmd == "matrix":
        if a.run and a.jobs < 1:
            raise SystemExit("--jobs must be >= 1")
        return cmd_matrix(a)
    return cmd_collect(a)


if __name__ == "__main__":
    sys.exit(main())
