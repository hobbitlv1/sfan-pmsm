"""Step 24: a classical observer baseline -- the lumped-parameter thermal network (LPTN) of
``thermal.models.lptn`` identified open loop, and its Kalman filter in the stator-sensor-aided setting.

    python -I scripts/24_lptn_ekf.py identify --model {rw2,rw3,pb4} --fold FOLD --seed {0,1,2}
                                     [--device {cpu,cuda}] [--threads N] [--chunk N] [--settings JSON]
                                     [--epochs N (smoke runs only)] [--dry-run]
    python -I scripts/24_lptn_ekf.py matrix --set {rwth,pb-dev,pb-folds} (--list | --run --jobs N) [--device ...]
    python -I scripts/24_lptn_ekf.py tune [--config rw2-K1 ...] [--time-one | --no-result] [--device ...] [--dry-run]
    python -I scripts/24_lptn_ekf.py tune --config {rw2-K3,rw3-K3} --start-index {0,1,2} [--stage-id TEXT]
                                     [--device ...] [--threads N] [--dry-run]
    python -I scripts/24_lptn_ekf.py tune --config rw2-K3 [--config rw3-K3] --merge-starts [--dry-run]
    python -I scripts/24_lptn_ekf.py dev-read [--comparators JSON] [--device ...] [--dry-run]
    python -I scripts/24_lptn_ekf.py test-read --dataset {rwth,pb} [--comparators JSON] [--device ...] [--dry-run]

Every stage takes ``--runs-root`` (default ``reports/runs/step24``), ``--reports-dir`` (default ``reports``),
``--processed-rwth`` / ``--processed-pb`` (the processed caches), ``--sfan-root`` (the stored RWTH runs of the transfer
retraining in the headline form, default ``reports/runs/step25_transfer_rpos/rwth``) and
``--dry-run`` (prints what it would read, build and write; no profile array is read and nothing is written).

**identify** one identification: RWTH folds cv0..cv4 and ``paper`` for ``rw2`` / ``rw3`` (every training
cycle whole), Paderborn ``pb-dev`` (fold C's training sessions without 62, 65, 72, 74; validation 71) and the folds
C, A_prime, B_prime for ``pb4`` (windows of 14,400 steps). Run folder
``<runs-root>/<rwth|pb>/lptn__<model>__<fold>__s<seed>/``: ``run.json`` (spec, settings, roles, continuation, selected
epoch, validation rotor MSE, the eigenvalue check, device), ``params.pt`` (the selected weights),
``params_final.pt``, ``train_log.csv``, ``done.json`` last. ``--epochs N`` is a smoke run: refused under the default
runs root, marked by ``smoke.json``, refused by every later stage.

**matrix** the run sets: ``rwth`` (rw2, rw3 x cv0..cv4, paper x seeds 0-2 = 36), ``pb-dev`` (3),
``pb-folds`` (C, A_prime, B_prime x seeds 0-2 = 9); ``--list`` or ``--run --jobs N`` (one subprocess per run).

**tune** Q per configuration rw2-K1, rw2-K2, rw3-K1, rw3-K2 on the 33 test cycles of cv0..cv4, each
filtered by the model of its own fold and seed (15 models), measured start; ``<runs-root>/rwth/tune__<config>.json``.
the specification: the same search for the extended filter of the configurations rw2-K3 and rw3-K3 (the temperature q's and
q_theta; starts 1e-6, 1e-4, 1e-2 K^2/s with q_theta 1e-10, 1e-8, 1e-6 1/s). An existing search record is never
overwritten (every configuration): the stage refuses before it loads anything. ``--time-one`` (K3, one configuration)
times one evaluation of the objective with its gradient on the pool at the first starting point and prints only the
seconds and the number of samples (no value of the objective; nothing written). ``--no-result`` (K3) writes the record
of a search that did not finish inside the budget: it has no result and its configuration is not
eligible (loads nothing). the specification (K3): ``--start-index I`` (one configuration) claims the starting point by the
exclusive creation of ``tunepart__<config>__start<I>.claim``, runs the search from that one starting point and writes
the part record ``tunepart__<config>__start<I>.json``. ``--merge-starts`` (loads nothing) checks the three part records
of a configuration, applies the winner rule of the search to them in the order of the starting points and writes its
search record (the fields of a sequential record and ``parallel_starts``). It prints no objective and no noise term.

**dev-read** the gates, the cv-pool rows of every configuration (estimates F and P, measured and zero
start) and of the open loop, the selection traversal, the cv-pool comparison with the stored SFAN cv predictions
(guarded: never a key of the role hpo or of cycle 32 / 34), the Paderborn development gate on session 58;
``reports/step24_lptn_ekf_dev.{json,md}``. the specification: the eligibility of rw2-K3 and rw3-K3 (decided on the cv pool
alone), the traversal over the six candidates rw2-K1, rw2-K2, rw3-K1, rw3-K2, rw2-K3, rw3-K3 (a configuration that is
not eligible is skipped) and the extended-filter row (the selected configuration when it is a K3, otherwise the
K3-only traversal over the eligible ones, or none with the failure recorded). Without every search record the read is
written with no selected configuration and says what is missing. It may be repeated (no marker, no test cycle).
The cv-pool comparison is computed only when the comparator file (``--comparators``) exists and
every file it lists under ``twin_read_markers`` exists; it is against the sensor arm the file names and
``v3d-rpos-rwth-A``. Otherwise it is reported as pending and no stored SFAN prediction file is opened.

**test-read** the single read of one test set: refuses unless ``reports/step24_lptn_ekf.go`` exists
(written outside this tool), refuses when its own read marker ``reports/step24_lptn_ekf.<dataset>.read.json``
exists, checks every input it needs (selection, Q, runs, comparator rows; for RWTH the sensor arm the comparator file
names and 5, and the decision on the extended-filter row) and then writes the read
marker before it loads any profile; ``reports/step24_lptn_ekf.{json,md}`` (one section per dataset). The RWTH read
holds the rows (a) the selected configuration, (b) the open loop of its order and (c) the extended-filter row
(estimates F and P, both starts), in one read; a non-finite estimate is recorded against its row with the samples
concerned and that row's metrics are reported as not available.

**Loader guard.** Every profile array is read through ``GuardedCache.raw``, one key of the processed
cache at a time. Before ``test-read`` it refuses the RWTH test cycles 32 and 34 in every stage and fold, and the
Paderborn test sessions of the fold in work (``pb-dev``: the test sessions of C, A' and B'). The ``test-read`` loader
exists only when the go file and the read marker exist.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

REPO = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

PLAN = "plan 70 (step 24)"
STAGES: tuple[str, ...] = ("identify", "matrix", "tune", "dev-read", "test-read")
SEEDS: tuple[int, ...] = (0, 1, 2)
CV_FOLDS: tuple[str, ...] = tuple(f"cv{k}" for k in range(5))
RWTH_FOLDS: tuple[str, ...] = CV_FOLDS + ("paper",)
RWTH_TEST: frozenset[int] = frozenset({32, 34})
RWTH_PAPER_VAL: tuple[int, ...] = (25,)
N_CV_CYCLES = 33
PB_FOLDS: tuple[str, ...] = ("C", "A_prime", "B_prime")
PB_TEST: dict[str, tuple[int, ...]] = {"C": (16, 20, 48, 53, 60), "A_prime": (60, 62, 74), "B_prime": (65, 72)}
PB_ALL_TEST: frozenset[int] = frozenset(p for v in PB_TEST.values() for p in v)
PB_DEV = "pb-dev"
PB_DEV_EXCLUDE: tuple[int, ...] = (62, 65, 72, 74)
PB_DEV_VAL: tuple[int, ...] = (71,)
PB_GATE_SESSION = 58
ORDERS: tuple[str, ...] = ("rw2", "rw3")
VARIANTS: tuple[str, ...] = ("K1", "K2", "K3")
#: The four registered configurations, in the selection order (their searches and records unchanged).
REGISTERED_CONFIGS: tuple[str, ...] = ("rw2-K1", "rw2-K2", "rw3-K1", "rw3-K2")
#: The extended filter, appended to the candidate order.
K3_CONFIGS: tuple[str, ...] = ("rw2-K3", "rw3-K3")
#: The indices of the three starting points of a K3 search (``lptn.k3_starts``), one process each.
K3_START_INDICES: tuple[int, ...] = (0, 1, 2)
#: The candidate order as amended (six candidates).
CONFIGS: tuple[str, ...] = REGISTERED_CONFIGS + K3_CONFIGS
#: The text of a search record that has no result (the search did not finish inside its budget).
NO_RESULT = "the search did not finish inside the budget of plan 70.34: no result, the configuration is not eligible"
STARTS: tuple[str, ...] = ("measured", "zero")
ESTIMATES: tuple[str, ...] = ("F", "P")
GATE_RWTH_MAE_K = 3.0
GATE_PB_MSE_K2 = 30.0
RWTH_SLEW_K = 2.0                   # K per 1-s step (the step-12 contract of the SFAN RWTH runs, dg-slew2)
PB_SLEW_K = 1.0                     # K per 0.5-s step (the SFAN Paderborn runs, dg-slew1)
DEGLITCH_WINDOW = 5
PB_DECIMATE = 8                     # fold B' at 0.25 Hz: non-overlapping 8-sample block means
BOOT_N = 10_000
# CHOICE: the specification "as in step 20" does not name a seed; the bootstrap reuses step 20's seed and method.
BOOT_SEED = 20261109
BOOT_LEVEL = 0.95
DEFAULT_THREADS: dict[str, int] = {"cpu": 2, "cuda": 1}
SMOKE_MARKER = "smoke.json"
PARAMS = "params.pt"
STATUS = "test set visible during design"
Q_NOTE = ("the cross-validation numbers of the filter are out of fold for the network parameters and in sample for "
          "Q, for the model order and for the variant")
SFAN_INIT = {"measured": "oracle", "zero": "cold"}            # folder tags of the SFAN runs (oracle = the lsq start)
#: The SFAN rows of the RWTH verdicts: the sensor-free row is the retrained arm A; the
#: sensor row is no constant, it is named by the comparator file (key ``sensor_arm``) and must be one of these three
#: retrained arms (the twin that the rule of 38.3 selects, or the class base S1 at a null outcome).
SFAN_SENSOR_ARMS: tuple[str, ...] = ("v3d-rpos-rwth-S1S3", "v3d-rpos-rwth-S3", "v3d-rpos-rwth-S1")
SFAN_FREE = "v3d-rpos-rwth-A"
SFAN_DG = "dg-slew2"
#: The label of the signed-residue rows a comparator file may carry under ``signed_rows``.
SIGNED_LABEL = "signed-residue form, labelled, no verdict"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------
# paths and files
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Paths:
    """Every location a stage reads or writes."""

    processed_rwth: Path
    processed_pb: Path
    runs_root: Path
    reports: Path
    sfan_root: Path

    @property
    def go_file(self) -> Path:
        return self.reports / "step24_lptn_ekf.go"

    def read_marker(self, dataset: str) -> Path:
        # CHOICE: the specification "a marker file is written at each read": one read marker per test set (rwth, pb); the
        # go file is one for both.
        return self.reports / f"step24_lptn_ekf.{dataset}.read.json"

    @property
    def dev_out(self) -> Path:
        return self.reports / "step24_lptn_ekf_dev"

    @property
    def test_out(self) -> Path:
        return self.reports / "step24_lptn_ekf"

    @property
    def comparators(self) -> Path:
        return self.reports / "step24_comparators.json"

    def run_dir(self, model: str, fold: str, seed: int) -> Path:
        return self.runs_root / dataset_of(model) / run_name(model, fold, seed)

    def tune_file(self, config: str) -> Path:
        return self.runs_root / "rwth" / f"tune__{config}.json"

    def tune_part_file(self, config: str, index: int) -> Path:
        # the part record of one starting point of a K3 search (opened by the merge alone)
        return self.runs_root / "rwth" / f"tunepart__{config}__start{int(index)}.json"

    def tune_claim_file(self, config: str, index: int) -> Path:
        # the claim of one starting point, created exclusively before anything is loaded
        return self.tune_part_file(config, index).with_suffix(".claim")


def default_paths() -> Paths:
    from thermal.data.load import load_config, resolve

    cfg = load_config()
    return Paths(REPO / "data" / "processed" / "rwth", resolve(cfg["paths"]["processed_dir"]),
                 REPO / "reports" / "runs" / "step24", REPO / "reports",
                 REPO / "reports" / "runs" / "step25_transfer_rpos" / "rwth")


def paths_of(a: argparse.Namespace) -> Paths:
    d = default_paths()
    pick = lambda v, dflt: Path(v).resolve() if v else dflt   # noqa: E731
    return Paths(pick(a.processed_rwth, d.processed_rwth), pick(a.processed_pb, d.processed_pb),
                 pick(a.runs_root, d.runs_root), pick(a.reports_dir, d.reports), pick(a.sfan_root, d.sfan_root))


def is_default_runs_root(p: Paths) -> bool:
    return p.runs_root.resolve() == (REPO / "reports" / "runs" / "step24").resolve()


def dataset_of(model: str) -> str:
    return "pb" if model == "pb4" else "rwth"


def run_name(model: str, fold: str, seed: int) -> str:
    return f"lptn__{model}__{fold}__s{int(seed)}"


def jsonable(x: Any) -> Any:
    from thermal.train.logging import _jsonable

    if isinstance(x, Path):
        return str(x)
    if isinstance(x, Mapping):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in (sorted(x) if isinstance(x, (set, frozenset)) else x)]
    return _jsonable(x)


def jdump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def jdump_new(obj: Any, path: Path) -> None:
    """``jdump`` for a record that is never overwritten (a search record): the same text, written to a
    temporary file and then linked to its name, which fails when the name exists (nothing is replaced)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(jsonable(obj), indent=1) + "\n"
    refused = (f"refused: {path.name} exists (an existing search record is never overwritten, plan 70.34); the result "
               "of this call is not written")
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.link(tmp, path)
    except FileExistsError:
        raise SystemExit(refused)
    except OSError:
        # a file system without hard links: exclusive creation, which never replaces a file either
        try:
            with open(path, "x", encoding="utf-8") as fh:
                fh.write(text)
        except FileExistsError:
            raise SystemExit(refused)
    finally:
        tmp.unlink()


def jload(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def git_head() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# ----------------------------------------------------------------------------------------------
# the loader guard
# ----------------------------------------------------------------------------------------------
class TestDataRefused(RuntimeError):
    """A test cycle or test session was requested outside the test read, or the test read lacks its go file or
    its read marker."""


def forbidden_ids(dataset: str, fold: str | None) -> frozenset[int]:
    """Profiles no stage before ``test-read`` may load: RWTH 32 and 34 (every fold); Paderborn the test sessions of
    the fold in work (``pb-dev`` or no fold: those of C, A' and B')."""
    if dataset == "rwth":
        return RWTH_TEST
    if dataset != "pb":
        raise ValueError(f"unknown dataset {dataset!r}")
    if fold is None or fold == PB_DEV:
        return PB_ALL_TEST
    return frozenset(PB_TEST[fold])


class GuardedCache:
    """Profiles of one processed cache, read one key at a time behind the guard, de-glitched as the SFAN runs of
    that dataset (slew limiter on coolant and ambient: RWTH 2 K per 1-s step, Paderborn 1 K per 0.5-s step)."""

    def __init__(self, dataset: str, forbidden: Iterable[int], processed: Path, stage: str) -> None:
        from thermal.data.external import RWTH_COLUMNS
        from thermal.data.load import CACHE_NPZ, CACHE_VERSION, COLUMNS, read_cache_meta

        self.dataset, self.stage, self.processed = dataset, stage, Path(processed)
        self.forbidden = frozenset(int(p) for p in forbidden)
        self.columns = RWTH_COLUMNS if dataset == "rwth" else COLUMNS
        meta = read_cache_meta(self.processed)
        if meta.get("cache_version") != CACHE_VERSION or tuple(meta["columns"]) != tuple(self.columns):
            raise RuntimeError(f"{self.processed}: cache version / columns differ from the code")
        self.n_rows = {int(k): int(v) for k, v in meta["n_rows"].items()}
        self.npz = self.processed / CACHE_NPZ
        self.accessed: list[int] = []

    def raw(self, pid: int) -> np.ndarray:
        from thermal.data.features import deglitch_profile
        from thermal.data.load import profile_key

        pid = int(pid)
        if pid in self.forbidden:
            raise TestDataRefused(f"profile {pid} is a test {'cycle' if self.dataset == 'rwth' else 'session'} "
                                  f"{sorted(self.forbidden)}: refused in stage {self.stage!r} (plan 70.11)")
        if pid not in self.n_rows:
            raise KeyError(f"profile {pid} is not in {self.processed}")
        with np.load(self.npz, allow_pickle=False) as z:
            a = z[profile_key(pid)]
        if a.shape != (self.n_rows[pid], len(self.columns)):
            raise RuntimeError(f"profile {pid}: shape {a.shape} differs from the cache metadata")
        self.accessed.append(pid)
        if self.dataset == "rwth":
            # CHOICE: the specification names the slew limiter for the Paderborn boundaries only; the RWTH coolant gets the
            # step-12 contract of every SFAN RWTH run as well (2 K per 1-s step; ambient := coolant is not used).
            return deglitch_profile(a, "slew", RWTH_SLEW_K, DEGLITCH_WINDOW, columns=self.columns)
        return deglitch_profile(a, "slew", PB_SLEW_K, DEGLITCH_WINDOW)


def loader_for(stage: str, dataset: str, fold: str | None, paths: Paths) -> GuardedCache:
    """The only constructor of a profile loader. Before ``test-read``: the guard of ``forbidden_ids``. ``test-read``:
    nothing forbidden, but only when the go file and the dataset's read marker both exist."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    processed = paths.processed_rwth if dataset == "rwth" else paths.processed_pb
    if stage == "test-read":
        if not paths.go_file.is_file():
            raise TestDataRefused(f"no go file {paths.go_file}: the test read is refused (plan 70.11)")
        if not paths.read_marker(dataset).is_file():
            raise TestDataRefused(f"no read marker {paths.read_marker(dataset)}: it is written before any load")
        return GuardedCache(dataset, (), processed, stage)
    return GuardedCache(dataset, forbidden_ids(dataset, fold), processed, stage)


def load_session(cache: GuardedCache, pid: int):
    from thermal.models import lptn

    raw = cache.raw(pid)
    return lptn.rwth_session(raw, pid) if cache.dataset == "rwth" else lptn.pb_session(raw, pid)


# ----------------------------------------------------------------------------------------------
# folds
# ----------------------------------------------------------------------------------------------
def rwth_roles(paths: Paths) -> dict[str, dict[str, tuple[int, ...]]]:
    """Roles of the RWTH folds cv0..cv4 and paper (splits.json), checked against the specification."""
    from thermal.data import external

    folds = external.load_folds("rwth", paths.processed_rwth)
    out: dict[str, dict[str, tuple[int, ...]]] = {}
    for name in RWTH_FOLDS:
        f = folds[name]
        out[name] = {"train": tuple(f.train), "val": tuple(f.val), "test": tuple(f.test), "hpo": tuple(f.hpo)}
        used = set(f.train) | set(f.val) | (set(f.test) if name != "paper" else set())
        if used & RWTH_TEST:
            raise RuntimeError(f"RWTH fold {name}: cycles {sorted(used & RWTH_TEST)} outside the held-out role")
    p = out["paper"]
    if set(p["test"]) != RWTH_TEST or tuple(p["val"]) != RWTH_PAPER_VAL:
        raise RuntimeError(f"RWTH fold paper: test {p['test']}, val {p['val']} (plan 70.4: test 32, 34, val 25)")
    for name in CV_FOLDS:
        if set(out[name]["hpo"]) != RWTH_TEST:
            raise RuntimeError(f"RWTH fold {name}: hpo {out[name]['hpo']}, expected 32 and 34")
    cv = [p_ for name in CV_FOLDS for p_ in out[name]["test"]]
    if len(cv) != N_CV_CYCLES or len(set(cv)) != N_CV_CYCLES:
        raise RuntimeError(f"the cv test cycles are {len(cv)} ({len(set(cv))} distinct), expected {N_CV_CYCLES}")
    return out


def pb_roles(paths: Paths) -> tuple[dict[str, dict[str, tuple[int, ...]]], dict[str, Any]]:
    """Roles of the Paderborn folds C, A_prime, B_prime (splits.json, checked against the specification) and of ``pb-dev``;
    also the ``Fold`` objects of the three folds."""
    from thermal.data.splits import load_splits

    folds, _ = load_splits(paths.processed_pb / "splits.json")
    out: dict[str, dict[str, tuple[int, ...]]] = {}
    for name in PB_FOLDS:
        f = folds[name]
        if tuple(f.test) != PB_TEST[name]:
            raise RuntimeError(f"Paderborn fold {name}: test {f.test}, plan 70: {PB_TEST[name]}")
        out[name] = {"train": tuple(f.train), "val": tuple(f.val), "test": tuple(f.test), "hpo": tuple(f.hpo)}
    c = out["C"]
    dev_train = tuple(p for p in c["train"] if p not in PB_DEV_EXCLUDE)
    out[PB_DEV] = {"train": dev_train, "val": PB_DEV_VAL, "test": (), "hpo": (PB_GATE_SESSION,)}
    if (set(dev_train) | set(PB_DEV_VAL) | {PB_GATE_SESSION}) & PB_ALL_TEST:
        raise RuntimeError("pb-dev touches a test session of C, A' or B'")
    if tuple(c["val"]) != PB_DEV_VAL or PB_GATE_SESSION in dev_train:
        raise RuntimeError(f"fold C: val {c['val']} (plan 70.4: 71), 58 must not be a training session")
    return out, {name: folds[name] for name in PB_FOLDS}


def roles_of(paths: Paths, model: str, fold: str) -> dict[str, tuple[int, ...]]:
    if dataset_of(model) == "rwth":
        if fold not in RWTH_FOLDS:
            raise ValueError(f"{model}: fold {fold!r} is not one of {RWTH_FOLDS}")
        return rwth_roles(paths)[fold]
    if fold not in PB_FOLDS + (PB_DEV,):
        raise ValueError(f"{model}: fold {fold!r} is not one of {PB_FOLDS + (PB_DEV,)}")
    return pb_roles(paths)[0][fold]


# ----------------------------------------------------------------------------------------------
# statistics, verdicts, selection
# ----------------------------------------------------------------------------------------------
def cycle_stats(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    """Sufficient statistics of one cycle's rotor residual e = yhat - y (K)."""
    e = np.asarray(yhat, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if e.ndim != 1 or e.size == 0:
        raise ValueError(f"residual of shape {e.shape}")
    a = np.abs(e)
    n = int(e.size)
    return {"n": n, "sae": float(a.sum()), "sse": float((e * e).sum()), "sum_e": float(e.sum()),
            "max_abs": float(a.max()), "mae": float(a.sum()) / n, "mse": float((e * e).sum()) / n,
            "bias": float(e.sum()) / n}


def pooled(cycles: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """MAE, MSE, RMSE over the concatenated residuals; worst case = the maximum over cycles of max |e|."""
    n = sum(int(c["n"]) for c in cycles)
    if not cycles or n == 0:
        raise ValueError("no cycle")
    mse = sum(c["sse"] for c in cycles) / n
    worst = max(c["max_abs"] for c in cycles) if all(math.isfinite(c["max_abs"]) for c in cycles) else math.nan
    return {"mae": sum(c["sae"] for c in cycles) / n, "mse": mse, "rmse": math.sqrt(mse) if math.isfinite(mse)
            else math.nan, "worst": worst, "n": n}


def mean_sd(vals: Sequence[float]) -> dict[str, Any]:
    """Seed mean +- population sd (ddof 0); a non-finite value makes the row failed (mean / sd NaN)."""
    v = [float(x) for x in vals]
    if not v or not all(math.isfinite(x) for x in v):
        return {"mean": math.nan, "sd": math.nan, "n": len(v), "n_failed": sum(not math.isfinite(x) for x in v),
                "values": v}
    a = np.asarray(v, dtype=np.float64)
    return {"mean": float(a.mean()), "sd": float(a.std()), "n": int(a.size), "n_failed": 0, "values": v}


def verdict(row: Mapping[str, Any], ref: Mapping[str, Any]) -> dict[str, Any]:
    """The larger-sd rule: 'better' / 'worse' when the two seed means differ by more than the larger of
    the two seed sds (lower error = better), otherwise 'indistinguishable'; 'n/a' with a non-finite value."""
    vals = (row["mean"], row["sd"], ref["mean"], ref["sd"])
    if not all(math.isfinite(float(x)) for x in vals):
        return {"class": "n/a", "diff": math.nan, "threshold": math.nan}
    thr = max(float(row["sd"]), float(ref["sd"]))
    d = float(row["mean"]) - float(ref["mean"])
    cls = "indistinguishable" if abs(d) <= thr else ("better" if d < 0 else "worse")
    return {"class": cls, "diff": d, "threshold": thr}


def select_configuration(rows: Mapping[str, Mapping[str, Any]], order: Sequence[str] = REGISTERED_CONFIGS
                         ) -> dict[str, Any]:
    """The selection traversal: the first candidate is the incumbent; each later candidate, in order,
    replaces the incumbent only if its mean (pooled cv rotor MSE of estimate F, measured start) is lower than the
    incumbent's by more than the larger of the two seed sds."""
    inc = order[0]
    steps = []
    for cand in order[1:]:
        a, b = rows[cand], rows[inc]
        vals = (a["mean"], a["sd"], b["mean"], b["sd"])
        # CHOICE: the specification does not treat a non-finite value; a comparison with one is false, so the incumbent stays.
        if all(math.isfinite(float(x)) for x in vals):
            thr = max(float(a["sd"]), float(b["sd"]))
            diff = float(a["mean"]) - float(b["mean"])
            replaces = diff < -thr
        else:
            thr, diff, replaces = math.nan, math.nan, False
        steps.append({"candidate": cand, "incumbent": inc, "diff": diff, "threshold": thr, "replaces": replaces})
        if replaces:
            inc = cand
    return {"selected": inc, "steps": steps, "order": list(order)}


def select_with_k3(rows: Mapping[str, Mapping[str, Any]], eligible: Mapping[str, Any]
                   ) -> tuple[dict[str, Any], dict[str, Any]]:
    """the specification (amends 70.4 and 70.5): the selection traversal over the six candidates of ``CONFIGS`` in their
    order, by the unchanged rule of ``select_configuration``, a K3 configuration that is not eligible skipped
    (``eligible``: True or False for each of ``K3_CONFIGS``); and the extended-filter row: the selected configuration
    when it is a K3 (rows (a) and (c) of the test read are one row); otherwise, of the eligible K3 configurations, the
    one that the same rule leaves with rw2-K3 the incumbent and rw3-K3 the challenger, or the only eligible one; none
    when no K3 configuration is eligible (then no extended-filter row is read and the failure is recorded).

    ``rows``: the pooled cv rotor MSE of estimate F under the measured start (seed mean and sd) of every candidate in
    the traversal. Returns (selection, extended-filter row)."""
    if any(not isinstance(eligible.get(c), bool) for c in K3_CONFIGS):
        raise ValueError(f"the eligibility is not decided for every K3 configuration: {dict(eligible)}")
    order = [c for c in CONFIGS if c not in K3_CONFIGS or eligible[c]]
    sel = select_configuration({c: rows[c] for c in order}, order)
    ok = [c for c in K3_CONFIGS if eligible[c]]
    ext: dict[str, Any] = {"decided": True, "eligible_k3": ok, "k3_traversal": None, "failure": None}
    if sel["selected"] in K3_CONFIGS:
        ext.update(config=sel["selected"], same_as_selected=True,
                   rule="the selected configuration is a K3 configuration: rows (a) and (c) are one row")
    elif len(ok) == 2:
        k3 = select_configuration({c: rows[c] for c in ok}, ok)
        ext.update(config=k3["selected"], same_as_selected=False, k3_traversal=k3,
                   rule="the selected configuration is not a K3 configuration: the traversal with rw2-K3 the incumbent "
                        "and rw3-K3 the challenger, by the rule of plan 70.4")
    elif len(ok) == 1:
        ext.update(config=ok[0], same_as_selected=False,
                   rule="the selected configuration is not a K3 configuration: the only eligible K3 configuration")
    else:
        ext.update(config=None, same_as_selected=False, rule="no K3 configuration is eligible",
                   failure="the extended filter failed on the development pool: no K3 configuration is eligible, no "
                           "extended-filter row is read")
    return sel, ext


def paired_bootstrap(d: Sequence[float], n_boot: int = BOOT_N, seed: int = BOOT_SEED,
                     level: float = BOOT_LEVEL) -> dict[str, Any]:
    """Mean of the cycle-paired differences and its percentile bootstrap interval over cycles (step 20's method:
    a fresh ``numpy.random.default_rng(seed)`` per row, ``numpy.percentile`` linear)."""
    x = np.asarray(d, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("no differences")
    out: dict[str, Any] = {"n_cycles": int(x.size), "n_resamples": int(n_boot), "seed": int(seed), "level": level,
                           "n_lptn_lower": int((x < 0).sum()), "n_sfan_lower": int((x > 0).sum())}
    if not np.isfinite(x).all():
        return {**out, "mean": math.nan, "lo": math.nan, "hi": math.nan}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(int(n_boot), x.size))
    means = x[idx].mean(axis=1)
    q = (1.0 - level) / 2.0
    lo, hi = (float(v) for v in np.percentile(means, [100.0 * q, 100.0 * (1.0 - q)]))
    return {**out, "mean": float(x.mean()), "lo": lo, "hi": hi}


# ----------------------------------------------------------------------------------------------
# torch, devices, runs
# ----------------------------------------------------------------------------------------------
def setup_torch(device: str, threads: int):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, str(threads))
    import torch

    torch.set_num_threads(int(threads))
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda but torch.cuda.is_available() is False")
    return torch.device(device)


def device_record(device: str, threads: int) -> dict[str, Any]:
    import torch

    rec: dict[str, Any] = {"device": device, "threads": int(threads), "platform": platform.platform(),
                           "machine": platform.machine(), "python": platform.python_version(),
                           "torch": torch.__version__}
    if device == "cuda":
        rec["cuda_name"] = torch.cuda.get_device_name(0)
    return rec


def threads_of(a: argparse.Namespace) -> int:
    return int(a.threads if a.threads is not None else DEFAULT_THREADS[a.device])


def run_problem(d: Path) -> str | None:
    """Why a run folder cannot be used by a later stage (None = complete and not a smoke run)."""
    if not d.is_dir():
        return "missing"
    if (d / SMOKE_MARKER).exists():
        return "smoke run"
    if not (d / "done.json").is_file():
        return "not finished"
    st = jload(d / "done.json").get("status")
    if st != "done":
        return f"status {st!r}"
    if not (d / PARAMS).is_file():
        return f"no {PARAMS}"
    return None


def load_model(paths: Paths, model: str, fold: str, seed: int, device):
    import torch

    from thermal.models import lptn

    d = paths.run_dir(model, fold, seed)
    pr = run_problem(d)
    if pr:
        raise RuntimeError(f"{d.name}: {pr}")
    m = lptn.LPTN(model)
    m.load_state_dict(torch.load(d / PARAMS, map_location="cpu", weights_only=True))
    return m.to(device).eval()


def matrix_runs(which: str) -> list[tuple[str, str, int]]:
    """(model, fold, seed) of a run set, seed-major."""
    if which == "rwth":
        return [(m, f, s) for s in SEEDS for m in ORDERS for f in RWTH_FOLDS]
    if which == "pb-dev":
        return [("pb4", PB_DEV, s) for s in SEEDS]
    if which == "pb-folds":
        return [("pb4", f, s) for s in SEEDS for f in PB_FOLDS]
    raise ValueError(f"unknown set {which!r}")


def load_settings(path: str | None):
    from thermal.models.lptn import FitSettings

    return FitSettings() if not path else FitSettings.from_dict(jload(Path(path)))


# ----------------------------------------------------------------------------------------------
# identify
# ----------------------------------------------------------------------------------------------
def cmd_identify(a: argparse.Namespace) -> int:
    paths = paths_of(a)
    model_name, fold, seed = a.model, a.fold, int(a.seed)
    ds = dataset_of(model_name)
    roles = roles_of(paths, model_name, fold)
    settings = load_settings(a.settings)
    smoke = a.epochs is not None
    if smoke:
        if is_default_runs_root(paths):
            raise SystemExit("--epochs is for smoke runs and is refused under the default runs root")
        settings = settings.smoke(a.epochs)
    d = paths.run_dir(model_name, fold, seed)
    plan = {"stage": "identify", "run": d.name, "run_dir": str(d), "model": model_name, "dataset": ds, "fold": fold,
            "seed": seed, "train_ids": list(roles["train"]), "val_ids": list(roles["val"]),
            "refused_ids": sorted(forbidden_ids(ds, fold)), "settings": settings.to_dict(), "smoke": smoke,
            "device": a.device, "threads": threads_of(a), "chunk": a.chunk,
            "windows": "every training cycle whole" if ds == "rwth" else "windows of 14,400 steps",
            "writes": [str(d / f) for f in ("run.json", PARAMS, "params_final.pt", "train_log.csv", "done.json")]}
    if a.dry_run:
        print(json.dumps(plan, indent=1))
        return 0
    if (d / SMOKE_MARKER).exists() and not smoke:
        print(f"REFUSED (a smoke run folder; delete it to run the real one) {d.name}", flush=True)
        return 2
    if (d / "done.json").is_file():
        print(f"skip (finished earlier, status {jload(d / 'done.json').get('status')!r}) {d.name}", flush=True)
        return 0 if jload(d / "done.json").get("status") == "done" else 1
    threads = threads_of(a)
    dev = setup_torch(a.device, threads)
    import torch

    from thermal.models import lptn

    d.mkdir(parents=True, exist_ok=True)
    if smoke:
        jdump({"smoke": True, "epochs": int(a.epochs), "run": d.name}, d / SMOKE_MARKER)
    record: dict[str, Any] = {**plan, "plan": PLAN, "status": "running", "started": now(),
                              "device_record": device_record(a.device, threads), "command": " ".join(sys.argv),
                              "n_params": lptn.SPECS[model_name].n_params}
    jdump(record, d / "run.json")
    cache = loader_for("identify", ds, fold, paths)
    train_s, val_s = [], []
    for p in roles["train"]:
        s = load_session(cache, p)
        train_s.extend([s] if ds == "rwth" else lptn.cut_windows(s))
    for p in roles["val"]:
        val_s.append(load_session(cache, p))
    model = lptn.LPTN(model_name).to(dev)
    lptn.init_parameters(model, seed, settings)
    tb = lptn.make_batches(train_s, a.chunk, device=dev)
    vb = lptn.make_batches(val_s, a.chunk, device=dev)
    log(f"{d.name}: {len(train_s)} training windows ({sum(s.T for s in train_s)} samples), "
        f"{len(val_s)} validation sessions, {model.n_parameters()} parameters")
    t0 = time.perf_counter()
    res = lptn.fit(model, tb, vb, settings, log=lambda m: log(f"{d.name} {m}"))
    wall = time.perf_counter() - t0
    best = res["best_state"]
    stab = None
    if best is not None:
        model.load_state_dict(best)
        # CHOICE: the specification asks to report an eigenvalue of A_t with a non-negative real part "at any training
        # sample"; it is checked with the selected weights (the run's weights) over every training sample.
        stab = lptn.stability(model, tb)
        torch.save({k: v.cpu() for k, v in best.items()}, d / PARAMS)
    torch.save({k: v.cpu() for k, v in res["final_state"].items()}, d / "params_final.pt")
    with open(d / "train_log.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "lr", "train_loss_before_update", "val_rotor_mse"])
        w.writeheader()
        for row in res["history"]:
            w.writerow(row)
    status = res["status"]
    if best is None and status == "done":
        status = "failed: no validated epoch"
    record.update(status=status, finished=now(), wall_s=wall, epochs_run=res["epochs_run"],
                  continued=res["continued"], loss_compare_epoch=res["loss_compare"],
                  loss_end_main=res["loss_end_main"], loss_end=res["loss_end"], best_epoch=res["best_epoch"],
                  best_val_rotor_mse=res["best_val_rotor_mse"], stability=stab,
                  n_train_windows=len(train_s), n_train_samples=int(sum(s.T for s in train_s)),
                  n_val_samples=int(sum(s.T for s in val_s)), loaded_ids=sorted(set(cache.accessed)))
    jdump(record, d / "run.json")
    jdump({"status": "done" if status == "done" else "failed", "run": d.name, "detail": status}, d / "done.json")
    log(f"{d.name}: {status}, best epoch {res['best_epoch']}, val rotor MSE {res['best_val_rotor_mse']}, "
        f"continued {res['continued']}, {wall:.0f} s")
    return 0 if status == "done" else 1


# ----------------------------------------------------------------------------------------------
# matrix
# ----------------------------------------------------------------------------------------------
def cmd_matrix(a: argparse.Namespace) -> int:
    paths = paths_of(a)
    runs = matrix_runs(a.set)
    if a.list or a.dry_run:
        for m, f, s in runs:
            print(paths.run_dir(m, f, s))
        return 0
    smoke = a.epochs is not None
    if smoke and is_default_runs_root(paths):
        raise SystemExit("--epochs is for smoke runs and is refused under the default runs root")
    paths.runs_root.mkdir(parents=True, exist_ok=True)
    log_path = paths.runs_root / f"_batch_{a.set}.log"

    def blog(msg: str) -> None:
        line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    threads = threads_of(a)
    pending, failures = [], 0
    for r in runs:
        d = paths.run_dir(*r)
        pr = run_problem(d)
        if pr is None:
            blog(f"skip (done) {d.name}")
        elif pr == "smoke run" and not smoke:
            blog(f"REFUSED (smoke run folder; delete it) {d.name}")
            failures += 1
        elif pr.startswith("status"):
            blog(f"skip (FAILED earlier; delete the folder to rerun) {d.name}")
            failures += 1
        else:
            pending.append(r)
    blog(f"{len(pending)} run(s), {a.jobs} at a time, device {a.device}, {threads} thread(s) each")
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    kw: dict[str, Any] = {"cwd": str(REPO), "env": env}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kw["start_new_session"] = True
    running: dict[str, tuple[Any, float, Any]] = {}
    while pending or running:
        while pending and len(running) < a.jobs:
            m, f, s = pending.pop(0)
            d = paths.run_dir(m, f, s)
            d.mkdir(parents=True, exist_ok=True)
            fh = open(d / "stdout.txt", "a", encoding="utf-8")
            cmd = [sys.executable, "-I", "-X", "utf8", str(SCRIPT), "identify", "--model", m, "--fold", f, "--seed",
                   str(s), "--device", a.device, "--threads", str(threads), "--chunk", str(a.chunk)]
            cmd += common_args(a)
            if a.settings:
                cmd += ["--settings", str(Path(a.settings).resolve())]
            if smoke:
                cmd += ["--epochs", str(int(a.epochs))]
            p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, **kw)
            running[d.name] = (p, time.time(), fh)
            blog(f"start pid {p.pid} {d.name}")
        for name in list(running):
            p, t0, fh = running[name]
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            del running[name]
            failures += 0 if rc == 0 else 1
            blog(f"{'done' if rc == 0 else 'FAILED'} rc {rc} {name} after {(time.time() - t0) / 60:.1f} min")
        if running:
            time.sleep(a.poll_s)
    blog(f"finished: {failures} failure(s)")
    return 1 if failures else 0


def common_args(a: argparse.Namespace) -> list[str]:
    out = []
    for opt in ("runs_root", "reports_dir", "processed_rwth", "processed_pb", "sfan_root"):
        v = getattr(a, opt, None)
        if v:
            out += ["--" + opt.replace("_", "-"), str(Path(v).resolve())]
    return out


# ----------------------------------------------------------------------------------------------
# shared computations of tune / dev-read / test-read (RWTH)
# ----------------------------------------------------------------------------------------------
def sigma0_of(cache: GuardedCache, train_ids: Sequence[int]) -> float:
    """the specification zero start: the root mean square of T_i(0) - T_c(0) over the measured nodes (rotor, stator) and the
    training cycles of the fold."""
    # CHOICE: "the training cycles of the fold" = the fold's role train (its validation cycle not included).
    d = []
    for p in train_ids:
        s = load_session(cache, p)
        d.extend(float(v) - float(s.tbnd[0, 0]) for v in s.y[0])
    return float(np.sqrt(np.mean(np.square(d))))


def rwth_estimates(model, batch, q_by_variant: Mapping[str, Sequence[float]], sigma0: float,
                   ) -> dict[str, np.ndarray]:
    """Rotor estimates [B, T] of one fold model on one batch: the open loop (measured, zero start) and, for every
    variant with a tuned Q, estimates F and P under both starts. Keys: open/<start>, <variant>/<F|P>/<start>."""
    import torch

    from thermal.models import lptn

    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for start in STARTS:
            out[f"open/{start}"] = model.simulate(batch, start)[..., 0].cpu().numpy()
        for variant, q in q_by_variant.items():
            F, g, h = lptn.filter_system(model, batch, variant)
            qs = model.spec.ts_s * torch.as_tensor(q, dtype=F.dtype, device=F.device)
            for start in STARTS:
                x0, P0, assim = lptn.filter_start(model, batch, variant, start, sigma0=sigma0)
                xf, xp = lptn.kalman_filter(F, g, h, batch.z, x0, P0, lptn.R_SENSOR, qs, assim)
                out[f"{variant}/F/{start}"] = xf[..., 0].cpu().numpy()
                out[f"{variant}/P/{start}"] = xp[..., 0].cpu().numpy()
    return out


def rwth_estimates_k3(model, batch, q: Sequence[float], sigma0: float) -> dict[str, np.ndarray]:
    """Rotor estimates [B, T] of the extended filter K3 of one fold model on one batch with the noise
    terms ``q`` (the temperature q's in K^2/s, then q_theta in 1/s): estimates F and P under both starts. Keys
    K3/<F|P>/<start>."""
    import torch

    from thermal.models import lptn

    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        ks = lptn.k3_system(model, batch)
        qs = model.spec.ts_s * torch.as_tensor(q, dtype=ks.tsb.dtype, device=ks.tsb.device)
        if qs.shape != (model.spec.n + 1,):
            raise ValueError(f"K3 of {model.spec.name}: {tuple(qs.shape)} noise terms, expected {model.spec.n + 1}")
        for start in STARTS:
            x0, P0, assim = lptn.filter_start_k3(model, batch, start, sigma0=sigma0)
            xf, xp = lptn.ekf_k3(ks, batch.z, x0, P0, lptn.R_SENSOR, qs, assim)
            out[f"K3/F/{start}"] = xf[..., 0].cpu().numpy()
            out[f"K3/P/{start}"] = xp[..., 0].cpu().numpy()
    return out


def k3_search_state(rec: Mapping[str, Any] | None) -> tuple[bool | None, str]:
    """What a K3 search record says ("Eligibility" and "Code, place and cost"): (None, ...) no record (the
    search is not done yet); (False, ...) no result (not finished inside its budget, or no starting point with a finite
    final objective: not eligible); (True, ...) a result (eligibility then depends on the cv values)."""
    if rec is None:
        return None, "pending: no search record (the K3 search of plan 70.34 is not done yet)"
    if rec.get("no_result"):
        return False, f"failed: {NO_RESULT}"
    obj = rec.get("objective")
    if obj is None or not math.isfinite(float(obj)):
        finals = [s_.get("objective_final") for s_ in rec.get("starts", [])]
        return False, (f"failed: no starting point of the search has a finite final objective (final objectives "
                       f"{finals}): no result, the configuration is not eligible")
    return True, "the search has a result (a starting point with a finite final objective)"


def nonfinite_count(arr: np.ndarray) -> int:
    return int((~np.isfinite(np.asarray(arr, dtype=np.float64))).sum())


class ForbiddenKeyError(KeyError):
    """A stored SFAN key of the role hpo or of cycle 32 / 34 was requested."""


def check_key(key: str) -> str:
    import re

    k = str(key)
    if k.split("/", 1)[0] == "hpo":
        raise ForbiddenKeyError(f"refused: stored key {k!r} has the role hpo (plan 70.11)")
    m = re.search(r"(?:^|/)p(\d+)(?:/|$)", k)
    if m and int(m.group(1)) in RWTH_TEST:
        raise ForbiddenKeyError(f"refused: stored key {k!r} belongs to test cycle {int(m.group(1))}")
    return k


def sfan_cv_rotor(path: Path, pids: Sequence[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """{pid: (y, yhat)} rotor of the ``test`` split of a stored SFAN cv run (``preds.npz``), every key through
    ``check_key``; the split's cycles must be exactly ``pids``."""
    import re

    for p in pids:
        if int(p) in RWTH_TEST:
            raise ForbiddenKeyError(f"refused: cycle {int(p)}")
    with np.load(path, allow_pickle=False) as z:
        names = tuple(z.files)
        targets = [str(t) for t in z[check_key("targets")]]
        if not targets or targets[0] != "rotor":
            raise ValueError(f"{path}: targets {targets}")
        present = sorted({int(m.group(1)) for n in names for m in [re.match(r"^test/p(\d+)/y$", n)] if m})
        if present != sorted(int(p) for p in pids):
            raise ValueError(f"{path}: test cycles {present}, expected {sorted(pids)}")
        out = {}
        for p in pids:
            y = z[check_key(f"test/p{int(p):03d}/y")]
            yh = z[check_key(f"test/p{int(p):03d}/yhat")]
            out[int(p)] = (y[:, 0].astype(np.float64), yh[:, 0].astype(np.float64))
    return out


def sfan_run_dir(paths: Paths, variant: str, fold: str, start: str, seed: int) -> Path:
    return paths.sfan_root / f"sfan__{variant}__{fold}__{SFAN_INIT[start]}__{SFAN_DG}__s{int(seed)}"


# ----------------------------------------------------------------------------------------------
# tune
# ----------------------------------------------------------------------------------------------
def cmd_tune(a: argparse.Namespace) -> int:
    paths = paths_of(a)
    configs = list(dict.fromkeys(a.config or CONFIGS))
    if (a.time_one or a.no_result) and [c for c in configs if c not in K3_CONFIGS]:
        raise SystemExit(f"--time-one and --no-result are for the K3 configurations {list(K3_CONFIGS)} (plan 70.34): "
                         "name them with --config")
    if a.time_one and len(configs) != 1:
        raise SystemExit("--time-one times one configuration: name it with --config")
    # the starting points of a K3 search as processes of their own, and the merge of their part records
    one_start = a.start_index is not None
    if (one_start or a.merge_starts) and [c for c in configs if c not in K3_CONFIGS]:
        raise SystemExit(f"--start-index and --merge-starts are for the K3 configurations {list(K3_CONFIGS)} (plan "
                         "70.46): name them with --config")
    if one_start and len(configs) != 1:
        raise SystemExit("--start-index computes one starting point of one configuration: name it with --config")
    if a.stage_id is not None and not one_start:
        raise SystemExit("--stage-id names the launch of one starting point: it is for --start-index (plan 70.46)")
    # an existing search record is never overwritten, for every configuration (the timing writes nothing).
    refusals = [] if a.time_one else [f"a search record exists for {c}: {paths.tune_file(c).name}" for c in configs
                                      if paths.tune_file(c).exists()]
    if a.no_result:
        plan = {"stage": "tune", "configs": configs, "no_result": NO_RESULT,
                "writes": [str(paths.tune_file(c)) for c in configs], "refusals": refusals}
        if a.dry_run:
            print(json.dumps(plan, indent=1))
            return 0 if not refusals else 2
        if refusals:
            raise SystemExit("tune refused (nothing written; an existing search record is never overwritten, plan "
                             "70.34): " + "; ".join(refusals))
        for c in configs:
            jdump_new({"config": c, "plan": "plan 70.34", "no_result": True, "reason": NO_RESULT, "written": now()},
                      paths.tune_file(c))
            log(f"tune {c}: the record of a search without result written ({NO_RESULT})")
        return 0
    if a.merge_starts:
        return merge_starts_k3(paths, configs, refusals, a.dry_run)
    if one_start:
        # refused before anything is loaded when the search record, the part record of this starting
        # point or its claim exists; then the claim, so that a second launch of the same starting point is refused
        cfg1, idx = configs[0], int(a.start_index)
        part_f, claim_f = paths.tune_part_file(cfg1, idx), paths.tune_claim_file(cfg1, idx)
        if part_f.exists():
            refusals.append(f"a part record exists for {cfg1}, starting point {idx}: {part_f.name}")
        if claim_f.exists():
            refusals.append(f"a claim exists for {cfg1}, starting point {idx}: {claim_f.name}")
        if a.dry_run:
            from thermal.models import lptn

            print(json.dumps({"stage": "tune", "config": cfg1, "start_index": idx, "stage_id": a.stage_id,
                              "start": list(lptn.k3_starts(lptn.SPECS[cfg1.split("-")[0]].n)[idx]),
                              "writes": [str(part_f), str(claim_f)], "refusals": refusals}, indent=1))
            return 0 if not refusals else 2
        if refusals:
            raise SystemExit("tune refused (nothing loaded, nothing written; plan 70.34, 70.46): " +
                             "; ".join(refusals))
        claim_start(paths, cfg1, idx, a.stage_id)
    roles = rwth_roles(paths)
    need = sorted({c.split("-")[0] for c in configs})
    runs = [(m, f, s) for m in need for f in CV_FOLDS for s in SEEDS]
    cycles = {f: roles[f]["test"] for f in CV_FOLDS}
    if a.dry_run:
        print(json.dumps({"stage": "tune", "configs": configs, "models": [str(paths.run_dir(*r)) for r in runs],
                          "cycles": cycles, "refused_ids": sorted(RWTH_TEST),
                          "search": "Adam on log q, lr 0.05, 300 iterations, starts 1e-6, 1e-4, 1e-2 K^2/s",
                          "search_k3": "plan 70.34: the same, the temperature q's at 1e-6, 1e-4, 1e-2 K^2/s with "
                                       "q_theta at 1e-10, 1e-8, 1e-6 1/s in the same order",
                          "time_one": bool(a.time_one),
                          "writes": [] if a.time_one else [str(paths.tune_file(c)) for c in configs],
                          "refusals": refusals}, indent=1))
        return 0 if not refusals else 2
    if refusals:
        raise SystemExit("tune refused (nothing loaded, nothing written; an existing search record is never "
                         "overwritten, plan 70.34): " + "; ".join(refusals))
    bad = [f"{paths.run_dir(*r).name}: {run_problem(paths.run_dir(*r))}" for r in runs
           if run_problem(paths.run_dir(*r))]
    if bad:
        raise SystemExit("tune refused, runs not complete: " + "; ".join(bad))
    dev = setup_torch(a.device, threads_of(a))
    from thermal.models import lptn

    cache = loader_for("tune", "rwth", None, paths)
    sessions = {p: load_session(cache, p) for f in CV_FOLDS for p in cycles[f]}
    for cfg in configs:
        order, variant = cfg.split("-")
        problems = []
        for f in CV_FOLDS:
            for s in SEEDS:
                m = load_model(paths, order, f, s, dev)
                b = lptn.make_batch([sessions[p] for p in cycles[f]], device=dev)
                if variant == "K3":
                    x0, P0, assim = lptn.filter_start_k3(m, b, "measured")
                    problems.append(lptn.K3Problem(lptn.k3_system(m, b), b.z, x0, P0, assim, b.y[..., 0], b.mask,
                                                   {"fold": f, "seed": s, "cycles": list(b.pids)}))
                    continue
                F, g, h = lptn.filter_system(m, b, variant)
                x0, P0, assim = lptn.filter_start(m, b, variant, "measured")
                problems.append(lptn.FilterProblem(F, g, h, b.z, x0, P0, assim, b.y[..., 0], b.mask,
                                                   {"fold": f, "seed": s, "cycles": list(b.pids)}))
        log(f"tune {cfg}: {len(problems)} models, {sum(p.mask.sum().item() for p in problems):.0f} samples")
        if variant == "K3":
            spec = lptn.SPECS[order]
            merged = lptn.merge_k3_problems(problems)
            if a.time_one:
                return time_one_k3(cfg, merged, spec.ts_s, lptn.k3_starts(spec.n)[0], dev)
            if one_start:
                # the search from its starting point ``idx`` alone, published as a part
                # record by the never-overwriting write (opened by the merge alone; the claim stays)
                t0 = time.perf_counter()
                res = lptn.tune_q([merged], spec.ts_s, starts=[lptn.k3_starts(spec.n)[idx]],
                                  log=lambda m_: log(f"tune {cfg} {m_}"))
                res.update(config=cfg, plan="plan 70.34, 70.46", part=True, start_index=idx, stage_id=a.stage_id,
                           wall_s=time.perf_counter() - t0, finished=now(), models=[p.info for p in problems],
                           q_names=list(spec.nodes) + ["theta"], q_units="K^2/s for the temperatures, 1/s for theta",
                           p0_theta=lptn.P0_THETA, loaded_ids=sorted(set(cache.accessed)),
                           device_record=device_record(a.device, threads_of(a)))
                jdump_new(res, paths.tune_part_file(cfg, idx))
                log(f"tune {cfg} starting point {idx}: q {res['q']}, objective {res['objective']:.6g} K^2; part "
                    f"record {paths.tune_part_file(cfg, idx).name} written")
                return 0
            t0 = time.perf_counter()
            res = lptn.tune_q([merged], spec.ts_s, starts=lptn.k3_starts(spec.n),
                              log=lambda m_: log(f"tune {cfg} {m_}"))
            res.update(config=cfg, plan="plan 70.34", wall_s=time.perf_counter() - t0, finished=now(),
                       models=[p.info for p in problems], q_names=list(spec.nodes) + ["theta"],
                       q_units="K^2/s for the temperatures, 1/s for theta", p0_theta=lptn.P0_THETA,
                       loaded_ids=sorted(set(cache.accessed)), device_record=device_record(a.device, threads_of(a)))
        else:
            t0 = time.perf_counter()
            res = lptn.tune_q([lptn.merge_problems(problems)], 1.0, log=lambda m_: log(f"tune {cfg} {m_}"))
            res.update(config=cfg, plan="plan 70.3", wall_s=time.perf_counter() - t0, finished=now(),
                       models=[p.info for p in problems], q_names=list(lptn.SPECS[order].nodes) +
                       (["d"] if variant == "K2" else []), loaded_ids=sorted(set(cache.accessed)),
                       device_record=device_record(a.device, threads_of(a)))
        jdump_new(res, paths.tune_file(cfg))
        log(f"tune {cfg}: q {res['q']}, objective {res['objective']:.6g} K^2")
    return 0


def time_one_k3(cfg: str, problem, ts: float, start: Sequence[float], device) -> int:
    """the specification: the time of one evaluation of the K3 objective with its gradient on the pool, at the first starting
    point of the search, as one iteration of the search computes it. Prints only the seconds and the number of samples:
    the value of the objective is never converted, printed or kept. Writes nothing."""
    import torch

    from thermal.models import lptn

    n_total = float(problem.mask.sum())
    logq = torch.tensor([math.log(v) for v in start], dtype=problem.z.dtype, device=problem.z.device,
                        requires_grad=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    sse = lptn.filter_sse_k3(problem, logq, ts, lptn.R_SENSOR)
    (sse / n_total).backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    del sse, logq
    print(f"time-one {cfg}: {sec:.3f} s for one evaluation of the objective with its gradient, {int(n_total)} samples",
          flush=True)
    return 0


#: the fields in which the three part records of a K3 search must agree (the settings of the search, the
#: pool, the networks, the noise terms, the start variance of theta, the loaded cycles, the device and its threads).
PART_EQUAL_FIELDS: tuple[str, ...] = ("lr", "iters", "n_samples", "r", "ts_s", "models", "q_names", "q_units",
                                      "p0_theta", "loaded_ids", "device_record")
#: the fields of a part record that the merge uses.
PART_FIELDS: tuple[str, ...] = ("part", "config", "start_index", "stage_id", "starts", "wall_s",
                                "finished") + PART_EQUAL_FIELDS
#: The fields of one starting point in a result of ``lptn.tune_q``.
START_FIELDS: tuple[str, ...] = ("q_start", "q_final", "objective_final", "objective_history")


def claim_start(paths: Paths, cfg: str, idx: int, stage_id: str | None) -> Path:
    """the specification: the claim of starting point ``idx`` of the K3 search of ``cfg``, made by exclusive creation before
    anything is loaded, so that a second launch of the same starting point is refused at once. It holds the
    configuration, the index, the stage id, the process number and the time (no host name, no path). The tool never
    removes it."""
    path = paths.tune_claim_file(cfg, idx)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"config": cfg, "start_index": int(idx), "stage_id": stage_id, "pid": os.getpid(),
                       "created": now(), "plan": "plan 70.46"}, indent=1) + "\n"
    try:
        with open(path, "x", encoding="utf-8") as fh:
            fh.write(text)
    except FileExistsError:
        raise SystemExit(f"tune refused (nothing loaded, nothing written; plan 70.46): a claim exists for {cfg}, "
                         f"starting point {idx}: {path.name}")
    return path


def merge_start_results(parts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """the specification: the result of a search of ``lptn.tune_q`` from its starting points computed one per call. ``parts``:
    the result of each call (or its part record), exactly one entry in ``starts`` each, in the order of the starting
    points. Returns the entries in that order, the winner by the rule of ``tune_q`` (``lptn.winner_of``) and the
    settings of the first part (the parts agree in them, ``check_parts_k3``): the keys of a result of ``tune_q`` from
    all the starting points in one call."""
    from thermal.models import lptn

    if any(len(p["starts"]) != 1 for p in parts):
        raise ValueError("a part with other than one starting point")
    results = [p["starts"][0] for p in parts]
    # CHOICE: a record holds a non-finite final objective as null (``jsonable``): for the winner rule it is the
    # non-finite value that ``tune_q`` saw before the part record was written.
    w = lptn.winner_of([{"objective_final": math.nan if r_["objective_final"] is None else r_["objective_final"]}
                        for r_ in results])
    return {"starts": results, "winner": w, "q": results[w]["q_final"], "objective": results[w]["objective_final"],
            **{k: parts[0][k] for k in ("lr", "iters", "n_samples", "r", "ts_s")}}


def check_parts_k3(cfg: str, parts: Sequence[Any]) -> None:
    """the specification: the checks of the three part records of ``cfg`` (in the order of the starting points) before the
    merge. Part I is a part record of ``cfg`` with the index I and exactly one starting point, whose values are those of
    ``lptn.k3_starts(n)[I]`` as a list of numbers; the three agree in every field of ``PART_EQUAL_FIELDS``. A failure
    stops with the configuration and the field named (no value) and nothing written."""
    from thermal.models import lptn

    def fail(what: str) -> None:
        raise SystemExit(f"tune --merge-starts refused (nothing written for any configuration; plan 70.46): {cfg}: "
                         f"{what}")

    n = lptn.SPECS[cfg.split("-")[0]].n
    for idx, p in zip(K3_START_INDICES, parts):
        where = f"the part record of starting point {idx}"
        if not isinstance(p, Mapping):
            fail(f"{where} is not a JSON object")
        for k in PART_FIELDS:
            if k not in p:
                fail(f"{where} has no field {k!r}")
        if p["part"] is not True:
            fail(f"{where} fails the check of the field 'part'")
        if p["config"] != cfg:
            fail(f"{where} fails the check of the field 'config'")
        if type(p["start_index"]) is not int or p["start_index"] != idx:
            fail(f"{where} fails the check of the field 'start_index'")
        st = p["starts"]
        if (not isinstance(st, list) or len(st) != 1 or not isinstance(st[0], Mapping)
                or any(k not in st[0] for k in START_FIELDS)):
            fail(f"{where} fails the check of the field 'starts' (exactly one starting point with the fields "
                 f"{', '.join(START_FIELDS)})")
        if st[0]["q_start"] != [float(v) for v in lptn.k3_starts(n)[idx]]:
            fail(f"{where} fails the check of the field 'q_start' (not the starting point {idx} of plan 70.34)")
        if type(p["wall_s"]) not in (int, float):
            fail(f"{where} fails the check of the field 'wall_s'")
    for k in PART_EQUAL_FIELDS:
        if any(p[k] != parts[0][k] for p in parts[1:]):
            fail(f"the three part records differ in the field {k!r}")


def merge_starts_k3(paths: Paths, configs: Sequence[str], refusals: Sequence[str], dry_run: bool) -> int:
    """the specification, ``tune --merge-starts``: the search record of every K3 configuration of ``configs`` from its three
    part records. Loads no data and no network. Refused for every configuration of the call, before anything is
    written, when a search record exists (``refusals``) or a part record is missing or cannot be read as JSON; then
    the checks of ``check_parts_k3`` for every configuration; then for each the merge (``merge_start_results``) and
    the search record by the never-overwriting write, with the fields of a sequential record (the wall
    time the sum of the three) and ``parallel_starts`` (each part record by name, SHA-256 of its bytes, index, stage
    id, wall time and end time). Prints no value of an objective and no noise term."""
    import hashlib

    files = {c: [paths.tune_part_file(c, i) for i in K3_START_INDICES] for c in configs}
    refusals = list(refusals)
    raw: dict[str, list[bytes]] = {c: [] for c in configs}
    parts: dict[str, list[Any]] = {c: [] for c in configs}
    for c in configs:
        for f in files[c]:
            if not f.is_file():
                refusals.append(f"a part record of {c} is missing: {f.name}")
                continue
            b = f.read_bytes()
            try:
                rec = json.loads(b.decode("utf-8"))
            except ValueError:                             # UnicodeDecodeError and JSONDecodeError are ValueErrors
                refusals.append(f"a part record of {c} cannot be read as JSON: {f.name}")
                continue
            raw[c].append(b)
            parts[c].append(rec)
    if dry_run:
        print(json.dumps({"stage": "tune", "merge_starts": "plan 70.46", "configs": list(configs),
                          "parts": {c: [str(f) for f in files[c]] for c in configs},
                          "writes": [str(paths.tune_file(c)) for c in configs], "refusals": refusals}, indent=1))
        return 0 if not refusals else 2
    if refusals:
        raise SystemExit("tune refused (nothing written; plan 70.34, 70.46): " + "; ".join(refusals))
    for c in configs:
        check_parts_k3(c, parts[c])
    for c in configs:
        res = merge_start_results(parts[c])
        p0 = parts[c][0]
        res.update(config=c, plan="plan 70.34", wall_s=sum(p["wall_s"] for p in parts[c]), finished=now(),
                   **{k: p0[k] for k in ("models", "q_names", "q_units", "p0_theta", "loaded_ids", "device_record")},
                   parallel_starts={"plan": "plan 70.46", "parts": [
                       {"file": f.name, "sha256": hashlib.sha256(b).hexdigest(), "start_index": p["start_index"],
                        "stage_id": p["stage_id"], "wall_s": p["wall_s"], "finished": p["finished"]}
                       for f, b, p in zip(files[c], raw[c], parts[c])]})
        jdump_new(res, paths.tune_file(c))
        log(f"tune {c}: the search record {paths.tune_file(c).name} written from the three part records "
            f"{', '.join(f.name for f in files[c])} (plan 70.46)")
    return 0


# ----------------------------------------------------------------------------------------------
# dev-read
# ----------------------------------------------------------------------------------------------
def run_info(paths: Paths, model: str, fold: str, seed: int) -> dict[str, Any]:
    d = paths.run_dir(model, fold, seed)
    pr = run_problem(d)
    info: dict[str, Any] = {"run": d.name, "problem": pr}
    if (d / "run.json").is_file():
        r = jload(d / "run.json")
        info.update({k: r.get(k) for k in ("status", "continued", "best_epoch", "best_val_rotor_mse", "epochs_run",
                                           "loss_compare_epoch", "loss_end_main", "settings")})
        info["unstable_at_some_sample"] = (r.get("stability") or {}).get("unstable_at_some_sample")
        info["max_eigenvalue_per_s"] = (r.get("stability") or {}).get("max_eigenvalue_per_s")
    return info


def sensor_arm_of(c: Mapping[str, Any]) -> str:
    """the specification: the SFAN sensor row named by the comparator file (key ``sensor_arm``). Any name outside
    ``SFAN_SENSOR_ARMS`` (a signed-residue arm among them) is refused."""
    arm = c.get("sensor_arm")
    if arm not in SFAN_SENSOR_ARMS:
        raise ValueError(f"comparator sensor_arm {arm!r} is refused: it must be one of {list(SFAN_SENSOR_ARMS)} "
                         "(plan 70.15 item 1; a signed-residue arm is never a verdict row)")
    return arm


def signed_rows_record(c: Mapping[str, Any]) -> dict[str, Any] | None:
    """the specification (70.12 item 2): the signed-residue rows a comparator file may carry under ``signed_rows``
    (any JSON value), copied unchanged under a label that says so; they enter no verdict and no computation."""
    # CHOICE: without the key nothing is copied (the record has no signed-residue entry).
    if "signed_rows" not in c:
        return None
    return {"label": SIGNED_LABEL, "rows": c["signed_rows"]}


def dev_comparison_state(comparators: Path) -> dict[str, Any]:
    """the specification: whether the development read may compute the cv-pool comparison, from the comparator file
    alone (no prediction file is opened here). ``pending`` is None when the comparison may be computed, else the
    status text. Without the file the sensor arm is not named. With it: its ``sensor_arm`` (refused unless one of
    ``SFAN_SENSOR_ARMS``) and its ``twin_read_markers`` (the markers of the twins' own reads of the cv pool; relative
    paths against the repository root), every one of which must exist."""
    st: dict[str, Any] = {"comparators": str(comparators), "sensor_arm": None, "twin_read_markers": [],
                          "missing_markers": [], "pending": None}
    if not comparators.is_file():
        st["pending"] = (f"pending: no comparator file {comparators}: the sensor arm is named after the twins' own "
                         "selection (plan 70.15 item 4)")
        return st
    c = jload(comparators)
    if not isinstance(c, Mapping):
        raise TypeError("the comparator file is not a JSON object")
    st["sensor_arm"] = sensor_arm_of(c)
    sr = signed_rows_record(c)
    if sr is not None:
        st["signed_residue_rows"] = sr
    # CHOICE: a missing key or a null value counts as an empty list (pending); any other value that is not a list of
    # strings is refused (the development read stops before it loads or writes anything).
    marks = c.get("twin_read_markers")
    marks = [] if marks is None else marks
    if not isinstance(marks, list) or not all(isinstance(m, str) for m in marks):
        raise ValueError(f"twin_read_markers must be a list of file paths, got {marks!r}")
    files = [Path(m) if Path(m).is_absolute() else REPO / m for m in marks]
    st["twin_read_markers"] = [str(p) for p in files]
    # CHOICE: a marker "exists" when it is a file (Path.is_file); a directory of that name does not count.
    st["missing_markers"] = [str(p) for p in files if not p.is_file()]
    if not files:
        st["pending"] = (f"pending: the comparator file {comparators} lists no twin_read_markers (the markers of the "
                         "twins' own reads of the cv pool, plan 70.15 item 4)")
    elif st["missing_markers"]:
        st["pending"] = ("pending: the twins' read marker(s) missing (plan 70.15 item 4): " +
                         ", ".join(st["missing_markers"]))
    return st


def rwth_dev(paths: Paths, device, cstate: Mapping[str, Any]) -> dict[str, Any]:
    from thermal.models import lptn

    roles = rwth_roles(paths)
    inv = [run_info(paths, m, f, s) for m, f, s in matrix_runs("rwth")]
    out: dict[str, Any] = {"inventory": inv, "settings_distinct": distinct([i.get("settings") for i in inv]),
                           "comparator_file": {k: v for k, v in cstate.items() if k != "signed_residue_rows"}}
    if "signed_residue_rows" in cstate:
        out["signed_residue_rows"] = cstate["signed_residue_rows"]
    missing = [i["run"] for i in inv if i["problem"] and i["run"].split("__")[2] in CV_FOLDS]
    if missing:
        out["status"] = "incomplete: cv runs missing or failed: " + ", ".join(missing)
        return out
    tuned = {c: jload(paths.tune_file(c)) for c in CONFIGS if paths.tune_file(c).is_file()}
    out["q"] = {c: {"q": t.get("q"), "objective": t.get("objective"), "q_names": t.get("q_names")}
                for c, t in tuned.items()}
    k3_state = {c: k3_search_state(tuned.get(c)) for c in K3_CONFIGS}
    cache = loader_for("dev-read", "rwth", None, paths)
    cycles = {f: roles[f]["test"] for f in CV_FOLDS}
    sessions = {p: load_session(cache, p) for f in CV_FOLDS for p in cycles[f]}
    sig = {f: sigma0_of(cache, roles[f]["train"]) for f in CV_FOLDS}
    out["sigma0_k"] = sig
    per: dict[str, dict[int, dict[int, dict[str, float]]]] = {}    # row -> seed -> pid -> cycle stats
    nonfinite: dict[str, dict[int, dict[int, int]]] = {}           # row -> seed -> pid -> non-finite samples
    for order in ORDERS:
        qv = {c.split("-")[1]: tuned[c]["q"] for c in tuned if c in REGISTERED_CONFIGS and c.startswith(order + "-")}
        # the extended filter of this order, with the noise terms of its search when it has a result
        qk3 = tuned[f"{order}-K3"]["q"] if k3_state[f"{order}-K3"][0] else None
        for f in CV_FOLDS:
            batch = lptn.make_batch([sessions[p] for p in cycles[f]], device=device)
            for s in SEEDS:
                m = load_model(paths, order, f, s, device)
                est = rwth_estimates(m, batch, qv, sig[f])
                if qk3 is not None:
                    est.update(rwth_estimates_k3(m, batch, qk3, sig[f]))
                for key, arr in est.items():
                    row = f"open/{order}/{key.split('/')[1]}" if key.startswith("open/") else f"{order}-{key}"
                    for k, p in enumerate(batch.pids):
                        T = batch.lengths[k]
                        per.setdefault(row, {}).setdefault(s, {})[p] = cycle_stats(sessions[p].y[:, 0], arr[k, :T])
                        nf = nonfinite_count(arr[k, :T])
                        if nf:
                            nonfinite.setdefault(row, {}).setdefault(s, {})[p] = nf
    rows = {}
    for row, by_seed in per.items():
        ps = {s: pooled(list(by_seed[s].values())) for s in SEEDS}
        rows[row] = {k: mean_sd([ps[s][k] for s in SEEDS]) for k in ("mse", "mae", "rmse", "worst")}
    out["rows"] = rows
    out["nonfinite_samples"] = nonfinite
    # CHOICE: the gates are reported; no stage is blocked by a failed gate (a retry is decided and
    # recorded by the authors).
    out["gates"] = {o: {"mae_mean": rows[f"open/{o}/measured"]["mae"]["mean"], "threshold_k": GATE_RWTH_MAE_K,
                        "passes": bool(rows[f"open/{o}/measured"]["mae"]["mean"] <= GATE_RWTH_MAE_K)}
                    for o in ORDERS}
    out["k3_eligibility"] = k3_eligibility(k3_state, rows, nonfinite)
    reg_missing = [c for c in REGISTERED_CONFIGS if c not in tuned]
    k3_pending = [c for c in K3_CONFIGS if out["k3_eligibility"][c]["eligible"] is None]
    if not reg_missing and not k3_pending:
        elig = {c: out["k3_eligibility"][c]["eligible"] for c in K3_CONFIGS}
        sel, ext = select_with_k3({c: rows[f"{c}/F/measured"]["mse"] for c in CONFIGS
                                   if c not in K3_CONFIGS or elig[c]}, elig)
        if ext["config"] is None:
            ext["failure_detail"] = {c: out["k3_eligibility"][c]["status"] for c in K3_CONFIGS}
        out["selection"] = sel
        out["extended_filter_row"] = ext
        out["test_read_rows"] = {"a (selected configuration)": sel["selected"],
                                 "b (open loop of the selected order)": f"open/{sel['selected'].split('-')[0]}",
                                 "c (extended-filter row)": ext["config"]}
        if cstate["pending"]:
            out["comparisons_cv"] = None
            out["status_comparisons_cv"] = cstate["pending"]
            out["comparisons_cv_extended"] = None
            out["status_comparisons_cv_extended"] = cstate["pending"]
        else:
            out["comparisons_cv"] = cv_comparisons(paths, sel["selected"], cstate["sensor_arm"], per, cycles,
                                                   sessions)
            out["status_comparisons_cv"] = f"computed against {cstate['sensor_arm']} and {SFAN_FREE}"
            # the extended-filter row on the cv pool, estimate F, against the sensor arm, as for the
            # selected configuration (the open loop is a row of the selected order only)
            if ext["config"] is None:
                out["comparisons_cv_extended"] = None
                out["status_comparisons_cv_extended"] = "no extended-filter row: " + ext["failure"]
            elif ext["same_as_selected"]:
                out["comparisons_cv_extended"] = None
                out["status_comparisons_cv_extended"] = ("the extended-filter row is the selected configuration: its "
                                                         "comparison is that of the selected configuration")
            else:
                out["comparisons_cv_extended"] = cv_comparisons(paths, ext["config"], cstate["sensor_arm"], per,
                                                                cycles, sessions, sensor_only=True)
                out["status_comparisons_cv_extended"] = f"computed against {cstate['sensor_arm']}"
    else:
        out["selection"] = None
        out["extended_filter_row"] = None
        parts = []
        if reg_missing:
            parts.append(f"Q tuned for {sorted(tuned)} only")
        if k3_pending:
            parts.append(f"the K3 searches of plan 70.34 not done yet ({', '.join(k3_pending)}): no selected "
                         "configuration and no extended-filter row")
        out["status_selection"] = "pending: " + "; ".join(parts)
    out["loaded_ids"] = sorted(set(cache.accessed))
    out["status"] = "complete"
    return out


def k3_eligibility(k3_state: Mapping[str, tuple[bool | None, str]], rows: Mapping[str, Any],
                   nonfinite: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """the specification "Eligibility", decided on the cv pool alone: a K3 configuration is eligible when its search has a
    starting point with a finite final objective and, with the noise terms found, its pooled cv values under the
    measured start are finite for all three seeds. ``eligible`` is None while the search record is missing (not done
    yet), False with what happened, or True."""
    # CHOICE: "its pooled cross-validation values under the measured start" = the per-seed pooled MSE, MAE, RMSE and
    # worst case of both estimates (F) and (P) under the measured start.
    out: dict[str, dict[str, Any]] = {}
    for c in K3_CONFIGS:
        has, why = k3_state[c]
        rec: dict[str, Any] = {"eligible": has if has is not True else None, "status": why}
        if has:
            bad = [{"row": f"{c}/{est}/measured", "seed": s, "metric": k}
                   for est in ESTIMATES for k in ("mse", "mae", "rmse", "worst")
                   for s, v in zip(SEEDS, rows[f"{c}/{est}/measured"][k]["values"]) if not math.isfinite(float(v))]
            rec["eligible"] = not bad
            rec["status"] = ("eligible: the search has a result and the pooled cv values under the measured start are "
                             "finite for all three seeds" if not bad else
                             "failed: pooled cv values under the measured start not finite (nonfinite_values, "
                             "nonfinite_samples): not eligible")
            rec["nonfinite_values"] = bad
            rec["nonfinite_samples"] = {row: v for row, v in nonfinite.items() if row.startswith(c + "/")}
        out[c] = rec
    return out


def distinct(items: Sequence[Any]) -> list[Any]:
    seen: list[Any] = []
    for x in items:
        if x not in seen:
            seen.append(x)
    return seen


def cv_comparisons(paths: Paths, selected: str, sensor_arm: str, per: Mapping[str, Any],
                   cycles: Mapping[str, Sequence[int]], sessions: Mapping[int, Any],
                   sensor_only: bool = False) -> dict[str, Any]:
    """the specification on the cv pool: per-seed pooled MSE, MAE, worst case of the LPTN row against the same values of the
    stored SFAN cv runs of ``sensor_arm`` (named by the comparator file) and ``SFAN_FREE`` (no verdict when they
    cannot be computed), and the cycle-paired MAE bootstrap. ``sensor_only`` (the extended-filter row when
    it is not the selected configuration): the two rows against the sensor arm only."""
    # CHOICE: the specification does not say which stage computes the cv-pool comparison; it loads no test cycle, so it is
    # part of dev-read (after the selection, which it cannot influence: the selection reads only the LPTN rows).
    order = selected.split("-")[0]
    pairs = [("sensor/measured", f"{selected}/F/measured", sensor_arm, "measured"),
             ("sensor/zero", f"{selected}/F/zero", sensor_arm, "zero"),
             ("sensor-free/measured", f"open/{order}/measured", SFAN_FREE, "measured"),
             ("sensor-free/zero", f"open/{order}/zero", SFAN_FREE, "zero")]
    if sensor_only:
        pairs = pairs[:2]
    out: dict[str, Any] = {}
    for label, row, variant, start in pairs:
        rec: dict[str, Any] = {"lptn_row": row, "sfan": f"{variant} ({'lsq' if start == 'measured' else 'cold'})"}
        sf: dict[int, dict[int, dict[str, float]]] = {}
        problems = []
        for s in SEEDS:
            for f in CV_FOLDS:
                d = sfan_run_dir(paths, variant, f, start, s)
                if not (d / "preds.npz").is_file():
                    problems.append(f"{d.name}: no preds.npz")
                    continue
                for p, (y, yh) in sfan_cv_rotor(d / "preds.npz", cycles[f]).items():
                    dy = float(np.max(np.abs(y - sessions[p].y[:, 0]))) if y.shape == sessions[p].y[:, 0].shape \
                        else math.inf
                    if dy > 1e-3:
                        raise ValueError(f"{d.name} cycle {p}: stored rotor label differs from the cache ({dy})")
                    sf.setdefault(s, {})[p] = cycle_stats(y, yh)
        lp = {s: pooled(list(per[row][s].values())) for s in SEEDS}
        rec["lptn"] = {k: mean_sd([lp[s][k] for s in SEEDS]) for k in ("mse", "mae", "worst")}
        if problems:
            rec["sfan_per_seed"] = None
            rec["verdicts"] = None
            rec["note"] = ("per-seed values of the SFAN row cannot be computed from what is stored: no verdict "
                           f"({'; '.join(problems)})")
            out[label] = rec
            continue
        sp = {s: pooled(list(sf[s].values())) for s in SEEDS}
        rec["sfan_per_seed"] = {k: mean_sd([sp[s][k] for s in SEEDS]) for k in ("mse", "mae", "worst")}
        rec["verdicts"] = {k: verdict(rec["lptn"][k], rec["sfan_per_seed"][k]) for k in ("mse", "mae", "worst")}
        pids = sorted(per[row][SEEDS[0]])
        diff = [np.mean([per[row][s][p]["mae"] for s in SEEDS]) - np.mean([sf[s][p]["mae"] for s in SEEDS])
                for p in pids]
        rec["bootstrap_mae_diff"] = paired_bootstrap(diff)
        out[label] = rec
    return out


def pb_dev(paths: Paths, device) -> dict[str, Any]:
    from thermal.models import lptn

    inv = [run_info(paths, m, f, s) for m, f, s in matrix_runs("pb-dev")]
    out: dict[str, Any] = {"inventory": inv, "settings_distinct": distinct([i.get("settings") for i in inv])}
    if any(i["problem"] for i in inv):
        out["status"] = "incomplete"
        return out
    pb_roles(paths)
    cache = loader_for("dev-read", "pb", PB_DEV, paths)
    s58 = load_session(cache, PB_GATE_SESSION)
    batch = lptn.make_batch([s58], device=device)
    import torch

    vals = []
    for s in SEEDS:
        m = load_model(paths, "pb4", PB_DEV, s, device)
        with torch.no_grad():
            sse, n = lptn.rotor_sse(m, batch, "measured")
        vals.append(float(sse) / n)
    ms = mean_sd(vals)
    out.update(status="complete", session=PB_GATE_SESSION, rotor_mse=ms, threshold_k2=GATE_PB_MSE_K2,
               passes=bool(ms["mean"] <= GATE_PB_MSE_K2), loaded_ids=sorted(set(cache.accessed)))
    return out


def cmd_dev_read(a: argparse.Namespace) -> int:
    paths = paths_of(a)
    comparators = Path(a.comparators).resolve() if a.comparators else paths.comparators
    # CHOICE: the comparator file is read once, at the start (an invalid one refuses the read before anything is
    # loaded or written); the markers are checked at that moment.
    try:
        cstate = dev_comparison_state(comparators)
    except (OSError, KeyError, TypeError, ValueError) as e:
        raise SystemExit(f"dev-read refused (nothing written, nothing loaded): comparators {comparators}: "
                         f"{type(e).__name__}: {e}")
    if a.dry_run:
        arm = cstate["sensor_arm"]
        print(json.dumps({"stage": "dev-read", "runs": [str(paths.run_dir(*r)) for r in matrix_runs("rwth") +
                                                         matrix_runs("pb-dev")],
                          "tune_files": [str(paths.tune_file(c)) for c in CONFIGS],
                          "comparison_cv": {k: v for k, v in cstate.items() if k != "signed_residue_rows"},
                          "sfan_runs_sensor": ([str(sfan_run_dir(paths, arm, f, st, s)) for st in STARTS
                                                for f in CV_FOLDS for s in SEEDS] if arm else
                                               f"the sensor arm is not named yet (no comparator file {comparators})"),
                          "sfan_runs_sensor_free": [str(sfan_run_dir(paths, SFAN_FREE, f, st, s)) for st in STARTS
                                                    for f in CV_FOLDS for s in SEEDS],
                          "refused_ids": {"rwth": sorted(RWTH_TEST), "pb": sorted(PB_ALL_TEST)},
                          "writes": [str(paths.dev_out.with_suffix(x)) for x in (".json", ".md")]}, indent=1))
        return 0
    dev = setup_torch(a.device, threads_of(a))
    r = {"plan": "plan 70.4 development read", "read_at": now(), "git_head": git_head(), "status_sentence": STATUS,
         "q_note": Q_NOTE, "rwth": rwth_dev(paths, dev, cstate), "pb": pb_dev(paths, dev)}
    jdump(r, paths.dev_out.with_suffix(".json"))
    md = dev_markdown(r)
    paths.dev_out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


# ----------------------------------------------------------------------------------------------
# test-read
# ----------------------------------------------------------------------------------------------
def check_ms(x: Any, where: str) -> dict[str, float]:
    if not isinstance(x, Mapping) or not all(math.isfinite(float(x.get(k, math.nan))) for k in ("mean", "sd")):
        raise ValueError(f"comparator {where}: needs finite 'mean' and 'sd'")
    return {"mean": float(x["mean"]), "sd": float(x["sd"])}


def load_comparators(path: Path, dataset: str) -> dict[str, Any]:
    """The SFAN rows (amended by 70.12 and 70.15) as taken from the record (a file written outside
    this tool before the read)::

        {"sensor_arm": "v3d-rpos-rwth-S1S3" | "v3d-rpos-rwth-S3" | "v3d-rpos-rwth-S1",
         "rwth_test": {<sensor_arm>: {"lsq": {"mae": {"mean", "sd"}, "rmse": ..., "linf": ...}, "cold": ...},
                       "v3d-rpos-rwth-A": {"lsq": ..., "cold": ...}},
         "signed_rows": <optional, any JSON value: the rows of the signed-residue arms, copied labelled, no verdict>,
         "twin_read_markers": [<the markers of the twins' own reads of the cv pool, read by dev-read only>],
         "pb_test": {"C" | "A_prime" | "B_prime": {"f0-rest" | "lsq" | "cold": {"pooled_mse": ..., "linf_max": ...}}},
         "source": "where each number was read"}

    For the RWTH read the file must name the sensor arm (one of ``SFAN_SENSOR_ARMS``) and hold the rows of exactly
    that arm and of ``SFAN_FREE`` (2 and 5)."""
    # CHOICE: the specification takes the SFAN rows "from the record as read"; the record files are not named for every row,
    # so the rows come from this comparator file, checked here before the read marker is written.
    c = jload(path)
    out: dict[str, Any] = {"source": c.get("source")}
    if dataset == "rwth":
        arm = sensor_arm_of(c)
        rt = c["rwth_test"]
        # CHOICE: "the rows of both arms": rwth_test must hold exactly the sensor arm and SFAN_FREE; a row of any other
        # arm there is refused (the signed-residue rows go under signed_rows).
        if not isinstance(rt, Mapping) or set(rt) != {arm, SFAN_FREE}:
            raise ValueError(f"comparator rwth_test holds the arms {sorted(rt) if isinstance(rt, Mapping) else rt!r},"
                             f" expected exactly {sorted({arm, SFAN_FREE})} (plan 70.15 item 5)")
        out["sensor_arm"] = arm
        out["rwth_test"] = {v: {st: {k: check_ms(rt[v][st][k], f"{v}/{st}/{k}") for k in ("mae", "rmse", "linf")}
                                for st in ("lsq", "cold")} for v in (arm, SFAN_FREE)}
        # CHOICE: the signed-residue rows are RWTH rows: copied into the RWTH record only (the Paderborn part is
        # unchanged).
        sr = signed_rows_record(c)
        if sr is not None:
            out["signed_residue_rows"] = sr
    else:
        pt = c["pb_test"]
        out["pb_test"] = {f: {st: {k: check_ms(pt[f][st][k], f"{f}/{st}/{k}") for k in ("pooled_mse", "linf_max")}
                              for st in ("f0-rest", "lsq", "cold")} for f in PB_FOLDS}
    return out


def preflight(paths: Paths, dataset: str, comparators: Path) -> tuple[dict[str, Any], list[str]]:
    """Everything test-read needs, checked before the marker; returns (plan, refusals)."""
    refusals: list[str] = []
    plan: dict[str, Any] = {"stage": "test-read", "dataset": dataset, "go_file": str(paths.go_file),
                            "read_marker": str(paths.read_marker(dataset)), "comparators": str(comparators),
                            "writes": [str(paths.test_out.with_suffix(x)) for x in (".json", ".md")]}
    if not paths.go_file.is_file():
        refusals.append(f"no go file {paths.go_file} (written outside this tool)")
    if paths.read_marker(dataset).exists():
        refusals.append(f"the {dataset} test set was read already ({paths.read_marker(dataset)})")
    dev_json = paths.dev_out.with_suffix(".json")
    dev = jload(dev_json) if dev_json.is_file() else None
    if dev is None:
        refusals.append(f"no development record {dev_json}")
    try:
        plan["comparator_rows"] = load_comparators(comparators, dataset)
    except (OSError, KeyError, TypeError, ValueError) as e:
        refusals.append(f"comparators {comparators}: {type(e).__name__}: {e}")
    if dataset == "rwth":
        sel = ((dev or {}).get("rwth") or {}).get("selection")
        if not sel:
            refusals.append("no selection in the development record")
        else:
            cfg = sel["selected"]
            order = cfg.split("-")[0]
            plan.update(selected=cfg, models=[str(paths.run_dir(order, "paper", s)) for s in SEEDS],
                        tune_file=str(paths.tune_file(cfg)), test_ids=sorted(RWTH_TEST))
            if not paths.tune_file(cfg).is_file():
                refusals.append(f"no tune file {paths.tune_file(cfg)}")
            elif jload(paths.tune_file(cfg))["q"] != dev["rwth"]["q"][cfg]["q"]:
                refusals.append("the tune file's q differs from the development record")
            for s in SEEDS:
                pr = run_problem(paths.run_dir(order, "paper", s))
                if pr:
                    refusals.append(f"{run_name(order, 'paper', s)}: {pr}")
            refusals += extended_row_preflight(paths, dev["rwth"], sel, plan)
    else:
        # CHOICE: the specification orders the pb4-dev gate before the fold runs; the read requires the gate's entry in the
        # development record (passed or failed) and the settings of the pb4-dev runs in all nine fold runs.
        if not ((dev or {}).get("pb") or {}).get("status") == "complete":
            refusals.append("the Paderborn development gate is not in the development record")
        runs = matrix_runs("pb-folds")
        plan.update(models=[str(paths.run_dir(*r)) for r in runs], test_ids={f: list(PB_TEST[f]) for f in PB_FOLDS})
        for r in runs:
            pr = run_problem(paths.run_dir(*r))
            if pr:
                refusals.append(f"{run_name(*r)}: {pr}")
        dev_settings = [jload(paths.run_dir("pb4", PB_DEV, s) / "run.json").get("settings") for s in SEEDS
                        if (paths.run_dir("pb4", PB_DEV, s) / "run.json").is_file()]
        fold_settings = [jload(paths.run_dir(*r) / "run.json").get("settings") for r in runs
                         if (paths.run_dir(*r) / "run.json").is_file()]
        if len(distinct(dev_settings + fold_settings)) != 1:
            refusals.append("the nine fold runs do not all use the settings of the pb-dev runs (plan 70.4)")
    return plan, refusals


def extended_row_preflight(paths: Paths, rw: Mapping[str, Any], sel: Mapping[str, Any],
                           plan: dict[str, Any]) -> list[str]:
    """the specification: the RWTH read is refused while the development record holds no decision on the extended-filter row
    (a K3 configuration, or the recorded failure of both), or when its selection is not the traversal over the eligible
    candidates of the six. Sets ``plan["extended"]`` (the K3 configuration of row (c), or None) and checks its inputs.
    """
    refusals: list[str] = []
    ext = rw.get("extended_filter_row")
    elig = rw.get("k3_eligibility") or {}
    if not isinstance(ext, Mapping) or ext.get("decided") is not True:
        return ["the development record holds no decision on the extended-filter row (plan 70.34): the read is "
                "refused until dev-read has written it (a K3 configuration, or the failure of both)"]
    expected = [c for c in CONFIGS if c not in K3_CONFIGS or (elig.get(c) or {}).get("eligible") is True]
    if list(sel.get("order") or []) != expected:
        refusals.append(f"the selection of the development record is over {sel.get('order')}, not over the eligible "
                        f"candidates of plan 70.34 {expected}")
    ecfg = ext.get("config")
    plan["extended"] = ecfg
    if ecfg is None:
        plan["extended_failure"] = {"failure": ext.get("failure"), "detail": ext.get("failure_detail")}
        if not ext.get("failure"):
            refusals.append("the extended-filter row is none and the development record holds no failure")
        if any((elig.get(c) or {}).get("eligible") is not False for c in K3_CONFIGS):
            refusals.append("the extended-filter row is none but a K3 configuration is not recorded as not eligible")
        return refusals
    if ecfg not in K3_CONFIGS or (elig.get(ecfg) or {}).get("eligible") is not True:
        refusals.append(f"the extended-filter row {ecfg!r} is not an eligible K3 configuration")
        return refusals
    if bool(ext.get("same_as_selected")) != (ecfg == sel["selected"]):
        refusals.append("the extended-filter row and the selected configuration disagree on being one row")
    if ecfg == sel["selected"]:
        return refusals                     # one row: its tune file and runs are checked as the selected ones
    eorder = ecfg.split("-")[0]
    plan.update(extended_tune_file=str(paths.tune_file(ecfg)),
                extended_models=[str(paths.run_dir(eorder, "paper", s)) for s in SEEDS])
    if not paths.tune_file(ecfg).is_file():
        refusals.append(f"no tune file {paths.tune_file(ecfg)}")
    elif jload(paths.tune_file(ecfg)).get("q") != (rw.get("q") or {}).get(ecfg, {}).get("q"):
        refusals.append(f"the tune file's q of {ecfg} differs from the development record")
    for s in SEEDS:
        pr = run_problem(paths.run_dir(eorder, "paper", s))
        if pr:
            refusals.append(f"{run_name(eorder, 'paper', s)}: {pr}")
    return refusals


def rwth_test(paths: Paths, plan: Mapping[str, Any], device) -> dict[str, Any]:
    from thermal.models import lptn
    from thermal.train.transfer import published_rows

    cfg = plan["selected"]
    order, variant = cfg.split("-")
    q = jload(paths.tune_file(cfg))["q"]
    # row (c), the extended-filter row, read in the same call (None: no K3 configuration was eligible)
    ext = plan.get("extended")
    q_ext = jload(paths.tune_file(ext))["q"] if ext is not None and ext != cfg else None
    roles = rwth_roles(paths)["paper"]
    cache = loader_for("test-read", "rwth", "paper", paths)
    sig = sigma0_of(cache, roles["train"])
    test = sorted(roles["test"])
    sessions = [load_session(cache, p) for p in test]
    batch = lptn.make_batch(sessions, device=device)
    per_seed: dict[str, list[dict[str, float]]] = {}
    nonfinite: dict[str, dict[int, dict[int, int]]] = {}       # row -> seed -> cycle -> non-finite samples
    for s in SEEDS:
        m = load_model(paths, order, "paper", s, device)
        if variant == "K3":
            est = rwth_estimates(m, batch, {}, sig)
            est.update(rwth_estimates_k3(m, batch, q, sig))
        else:
            est = rwth_estimates(m, batch, {variant: q}, sig)
        named = {(f"open/{order}/{key.split('/')[1]}" if key.startswith("open/") else f"{order}-{key}"): arr
                 for key, arr in est.items()}
        if q_ext is not None:
            eorder = ext.split("-")[0]
            me = load_model(paths, eorder, "paper", s, device)
            named.update({f"{eorder}-{key}": arr for key, arr in rwth_estimates_k3(me, batch, q_ext, sig).items()})
        for row, arr in named.items():
            run = {"targets": ["rotor"], "preds": {"test": {p: (sessions[k].y[:, :1], arr[k, :sessions[k].T, None])
                                                            for k, p in enumerate(test)}}}
            pr = published_rows(run, "test", ts=1.0)["targets"]["rotor"]
            rec = {k: pr["concat"][k] for k in ("mae", "rmse", "linf", "mse", "bias")}
            rec.update({f"bias_{p}": pr["per_profile"][str(p)]["bias"] for p in test})
            per_seed.setdefault(row, []).append(rec)
            for k, p in enumerate(test):
                nf = nonfinite_count(arr[k, :sessions[k].T])
                if nf:
                    nonfinite.setdefault(row, {}).setdefault(s, {})[p] = nf
    rows = {row: {k: mean_sd([r[k] for r in recs]) for k in recs[0]} for row, recs in per_seed.items()}
    # a non-finite estimate on a test cycle changes no choice; it is recorded against its row with the
    # samples concerned, and the metrics of that row are reported as not available.
    for row in nonfinite:
        rows[row] = {k: {**v, "mean": math.nan, "sd": math.nan, "not_available": "non-finite estimate"}
                     for k, v in rows[row].items()}
    comp = plan["comparator_rows"]["rwth_test"]
    arm = plan["comparator_rows"]["sensor_arm"]
    verdicts = {}
    for start, sfan_start in (("measured", "lsq"), ("zero", "cold")):
        verdicts[f"sensor/{start}"] = {
            "lptn_row": f"{cfg}/F/{start}", "sfan": f"{arm} ({sfan_start})",
            "verdicts": {k: verdict(rows[f"{cfg}/F/{start}"][k], comp[arm][sfan_start][k])
                         for k in ("mae", "rmse", "linf")}}
        verdicts[f"sensor-free/{start}"] = {
            "lptn_row": f"open/{order}/{start}", "sfan": f"{SFAN_FREE} ({sfan_start})",
            "verdicts": {k: verdict(rows[f"open/{order}/{start}"][k], comp[SFAN_FREE][sfan_start][k])
                         for k in ("mae", "rmse", "linf")}}
    out = {"selected": cfg, "sensor_arm": arm, "q": q, "sigma0_k": sig, "test_ids": test, "rows": rows,
           "per_seed": per_seed, "verdicts": verdicts, "comparators": comp, "loaded_ids": sorted(set(cache.accessed))}
    out["extended_filter"] = extended_verdicts(ext, cfg, q if ext == cfg else q_ext, rows, comp, arm, plan)
    out["nonfinite_samples"] = nonfinite
    if "signed_residue_rows" in plan["comparator_rows"]:
        out["signed_residue_rows"] = plan["comparator_rows"]["signed_residue_rows"]
    return out


def extended_verdicts(ext: str | None, cfg: str, q: Any, rows: Mapping[str, Any], comp: Mapping[str, Any], arm: str,
                      plan: Mapping[str, Any]) -> dict[str, Any]:
    """the specification (rows and verdicts added to 70.6): the extended-filter row, estimate F, measured start against the
    sensor arm under the lsq start and zero start against it under the cold start, verdicts on MAE, RMSE and worst case
    by the larger-sd rule (one per start and metric). When it is the selected configuration, rows (a) and (c) are one
    row and these verdicts are those of ``verdicts`` sensor/<start>."""
    if ext is None:
        return {"config": None, "read": False,
                "failure": plan.get("extended_failure") or "no K3 configuration is eligible (development record)"}
    rec: dict[str, Any] = {"config": ext, "read": True, "same_row_as_selected": ext == cfg, "q": q,
                           "rows": [f"{ext}/{e}/{st}" for e in ESTIMATES for st in STARTS], "verdicts": {}}
    for start, sfan_start in (("measured", "lsq"), ("zero", "cold")):
        rec["verdicts"][f"sensor/{start}"] = {
            "lptn_row": f"{ext}/F/{start}", "sfan": f"{arm} ({sfan_start})",
            "verdicts": {k: verdict(rows[f"{ext}/F/{start}"][k], comp[arm][sfan_start][k])
                         for k in ("mae", "rmse", "linf")}}
    return rec


def pb_test(paths: Paths, plan: Mapping[str, Any], device) -> dict[str, Any]:
    import torch

    from thermal.eval.ensemble import evaluate, headline_row
    from thermal.eval.evaluate import eval_profiles
    from thermal.models import lptn

    roles, folds = pb_roles(paths)
    comp = plan["comparator_rows"]["pb_test"]
    out: dict[str, Any] = {"folds": {}}
    loaded: list[int] = []
    for f in PB_FOLDS:
        cache = loader_for("test-read", "pb", f, paths)
        ids = list(roles[f]["test"])
        raws = {p: cache.raw(p) for p in ids}
        sessions = [lptn.pb_session(raws[p], p) for p in ids]
        evals = eval_profiles(folds[f], raws, None, ("test",))
        batch = lptn.make_batch(sessions, device=device)
        dec = {"test": PB_DECIMATE} if f == "B_prime" else None
        per_seed: dict[str, list[dict[str, float]]] = {}
        for s in SEEDS:
            m = load_model(paths, "pb4", f, s, device)
            for start in STARTS:
                with torch.no_grad():
                    X = m.simulate(batch, start).cpu().numpy()
                preds = {p: X[k, :sessions[k].T, :] for k, p in enumerate(ids)}
                _, summary = evaluate(preds, evals, dec)
                h = headline_row(summary, "test")
                rec = {k: h[k] for k in ("pooled_mse", "linf_max", "t4_pooled_mse", "t4_linf_max")}
                if dec:
                    # CHOICE: the specification asks for the four-target values of B' at 0.25 Hz beside the verdict metrics;
                    # the rotor values at 0.25 Hz are reported beside them too, never with a verdict.
                    h4 = headline_row(summary, "test@0.25Hz")
                    rec.update({f"{k}@0.25Hz": h4[k] for k in ("pooled_mse", "linf_max", "t4_pooled_mse",
                                                                "t4_linf_max")})
                per_seed.setdefault(start, []).append(rec)
        rows = {st: {k: mean_sd([r[k] for r in recs]) for k in recs[0]} for st, recs in per_seed.items()}
        verdicts = {"measured": {"sfan": "SFAN v3d f0-rest (lsq beside, no verdict)",
                                 "verdicts": {k: verdict(rows["measured"][k], comp[f]["f0-rest"][k])
                                              for k in ("pooled_mse", "linf_max")},
                                 "lsq_beside": comp[f]["lsq"]},
                    "zero": {"sfan": "SFAN v3d cold",
                             "verdicts": {k: verdict(rows["zero"][k], comp[f]["cold"][k])
                                          for k in ("pooled_mse", "linf_max")}}}
        out["folds"][f] = {"test_ids": ids, "rows": rows, "per_seed": per_seed, "verdicts": verdicts,
                           "comparators": comp[f]}
        loaded.extend(cache.accessed)
    out["loaded_ids"] = sorted(set(loaded))
    return out


def cmd_test_read(a: argparse.Namespace) -> int:
    paths = paths_of(a)
    comparators = Path(a.comparators).resolve() if a.comparators else paths.comparators
    plan, refusals = preflight(paths, a.dataset, comparators)
    if a.dry_run:
        print(json.dumps({**plan, "refusals": refusals, "would_run": not refusals}, indent=1, default=str))
        return 0 if not refusals else 2
    if refusals:
        raise SystemExit("test-read refused (nothing written, nothing loaded): " + "; ".join(refusals))
    dev = setup_torch(a.device, threads_of(a))
    marker = paths.read_marker(a.dataset)
    with open(marker, "x", encoding="utf-8") as fh:          # written before any profile is loaded
        fh.write(json.dumps(jsonable({"read_at": now(), "dataset": a.dataset, "git_head": git_head(),
                                      "selected": plan.get("selected"), "extended_filter_row": plan.get("extended"),
                                      "command": " ".join(sys.argv)}), indent=1))
    result = rwth_test(paths, plan, dev) if a.dataset == "rwth" else pb_test(paths, plan, dev)
    out_json = paths.test_out.with_suffix(".json")
    # CHOICE: the record reports/step24_lptn_ekf.{json,md} holds both reads, one section per dataset;
    # the second read adds its section to the file the first one wrote.
    rec = jload(out_json) if out_json.is_file() else {"plan": "plan 70.5 / 70.6 test reads (each test set once)",
                                                      "status_sentence": STATUS, "q_note": Q_NOTE}
    rec[a.dataset] = {"read_at": jload(marker)["read_at"], **result}
    jdump(rec, out_json)
    md = test_markdown(rec)
    paths.test_out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


# ----------------------------------------------------------------------------------------------
# markdown
# ----------------------------------------------------------------------------------------------
def fmt(ms: Mapping[str, Any] | None, nd: int = 2) -> str:
    if not ms:
        return "-"
    if ms.get("not_available"):
        return f"not available ({ms['not_available']})"
    if not math.isfinite(float(ms.get("mean", math.nan))):
        return f"failed ({ms.get('n_failed', '?')} of {ms.get('n', '?')})"
    return f"{ms['mean']:.{nd}f} +- {ms['sd']:.{nd}f}"


def dev_markdown(r: Mapping[str, Any]) -> str:
    L = [f"# Step 24 development read (plan 70.4), {r['read_at']}", "",
         f"Status of every number: {STATUS}. No test cycle and no test session was loaded. Note on Q: {Q_NOTE}.", ""]
    rw = r["rwth"]
    L += ["## RWTH", "", f"Status: {rw.get('status')}.", ""]
    if rw.get("rows"):
        L += ["Cv pool: the 33 test cycles of cv0..cv4, each from the model of its fold and seed; seed mean +- sd "
              "(ddof 0) of values pooled within a seed.", "",
              "| row | pooled MSE [K^2] | MAE [K] | RMSE [K] | worst [K] |", "| --- | --- | --- | --- | --- |"]
        for row, m in sorted(rw["rows"].items()):
            L.append(f"| {row} | {fmt(m['mse'], 3)} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {fmt(m['worst'])} |")
        L += ["", "Gates (open loop, measured start, pooled cv rotor MAE, mean over seeds, at most 3.0 K):"]
        for o, g in rw["gates"].items():
            L.append(f"- {o}: {g['mae_mean']:.3f} K, {'passes' if g['passes'] else 'FAILS'}")
        if rw.get("nonfinite_samples"):
            L.append("- rows with a non-finite estimate on the cv pool (row: seed -> cycle -> samples): " +
                     "; ".join(f"{row}: {v}" for row, v in sorted(rw["nonfinite_samples"].items())))
        if rw.get("k3_eligibility"):
            L += ["", "Eligibility of the extended filter (plan 70.34, decided on the cv pool alone):"]
            for c, e in rw["k3_eligibility"].items():
                L.append(f"- {c}: {e['status']}")
        if rw.get("selection"):
            L += ["", "Selection (plan 70.4 with the six candidates of plan 70.34; a K3 configuration that is not "
                      "eligible is skipped):"]
            for st in rw["selection"]["steps"]:
                L.append(f"- {st['candidate']} against {st['incumbent']}: diff {st['diff']:+.4f} K^2, threshold "
                         f"{st['threshold']:.4f} K^2, {'replaces' if st['replaces'] else 'does not replace'}")
            L.append(f"- **selected: {rw['selection']['selected']}** (row a of the test read)")
            ext = rw.get("extended_filter_row") or {}
            L.append(f"- **extended-filter row (plan 70.34): {ext.get('config') or 'none'}** (row c of the test read; "
                     f"{ext.get('rule')})")
            for st in (ext.get("k3_traversal") or {}).get("steps", []):
                L.append(f"  - K3 traversal: {st['candidate']} against {st['incumbent']}: diff {st['diff']:+.4f} K^2, "
                         f"threshold {st['threshold']:.4f} K^2, "
                         f"{'replaces' if st['replaces'] else 'does not replace'}")
            if ext.get("failure"):
                L.append(f"  - {ext['failure']}: " + "; ".join(f"{c}: {d}" for c, d in
                                                                (ext.get("failure_detail") or {}).items()))
            L.append(f"- cv pool comparison: {rw.get('status_comparisons_cv')}")
            for label, c in (rw.get("comparisons_cv") or {}).items():
                vd = c.get("verdicts")
                L.append(f"- cv pool {label}: {c['lptn_row']} against {c['sfan']}: " +
                         (", ".join(f"{k} {v['class']} ({v['diff']:+.3f}; thr {v['threshold']:.3f})"
                                    for k, v in vd.items()) if vd else c.get("note", "")))
            L.append(f"- cv pool comparison of the extended-filter row: {rw.get('status_comparisons_cv_extended')}")
            for label, c in (rw.get("comparisons_cv_extended") or {}).items():
                vd = c.get("verdicts")
                L.append(f"- cv pool extended-filter row {label}: {c['lptn_row']} against {c['sfan']}: " +
                         (", ".join(f"{k} {v['class']} ({v['diff']:+.3f}; thr {v['threshold']:.3f})"
                                    for k, v in vd.items()) if vd else c.get("note", "")))
        else:
            L.append(f"- selection: {rw.get('status_selection')}")
    if rw.get("signed_residue_rows") is not None:
        L.append(f"- rows of the signed-residue arms: in the JSON record under 'signed_residue_rows' ({SIGNED_LABEL})")
    pb = r["pb"]
    L += ["", "## Paderborn development gate (pb4-dev on session 58)", "", f"Status: {pb.get('status')}."]
    if pb.get("rotor_mse"):
        L.append(f"Pooled rotor MSE {fmt(pb['rotor_mse'], 3)} K^2 (gate at most {GATE_PB_MSE_K2} K^2): "
                 f"{'passes' if pb['passes'] else 'FAILS'}.")
    return "\n".join(L) + "\n"


def test_markdown(rec: Mapping[str, Any]) -> str:
    L = ["# Step 24 test reads (plan 70.5, 70.6; each test set once)", "",
         f"Status of every number: {STATUS}. Note on Q: {Q_NOTE}.", ""]
    if "rwth" in rec:
        r = rec["rwth"]
        L += [f"## RWTH, cycles 32 and 34, fold paper, seeds 0-2 (read {r['read_at']}; {STATUS})", "",
              f"Selected configuration {r['selected']}; Q {r['q']}. SFAN sensor row (named by the comparator file): "
              f"{r.get('sensor_arm')}; sensor-free row: {SFAN_FREE}.", "",
              "| row | MAE [K] | RMSE [K] | worst [K] | bias 32 / 34 [K] |", "| --- | --- | --- | --- | --- |"]
        for row, m in sorted(r["rows"].items()):
            L.append(f"| {row} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {fmt(m['linf'])} | "
                     f"{m['bias_32']['mean']:+.2f} / {m['bias_34']['mean']:+.2f} |")
        L.append("")
        for label, v in r["verdicts"].items():
            L.append(f"- {label}, {v['lptn_row']} against {v['sfan']} ({STATUS}): " +
                     ", ".join(f"{k} {x['class']}" for k, x in v["verdicts"].items()))
        ef = r.get("extended_filter") or {}
        if ef.get("config"):
            L.append(f"- extended-filter row (plan 70.34): {ef['config']}" +
                     (" (the selected configuration: rows a and c are one row)" if ef.get("same_row_as_selected")
                      else "") + f"; Q {ef.get('q')}")
            for label, v in ef["verdicts"].items():
                L.append(f"- extended-filter row {label}, {v['lptn_row']} against {v['sfan']} ({STATUS}): " +
                         ", ".join(f"{k} {x['class']}" for k, x in v["verdicts"].items()))
        elif ef:
            L.append(f"- extended-filter row (plan 70.34): none, not read: {ef.get('failure')}")
        if r.get("nonfinite_samples"):
            L.append("- rows with a non-finite estimate (metrics not available; row: seed -> cycle -> samples): " +
                     "; ".join(f"{row}: {v}" for row, v in sorted(r["nonfinite_samples"].items())))
        if r.get("signed_residue_rows") is not None:
            L.append(f"- rows of the signed-residue arms: in the JSON record under 'signed_residue_rows' "
                     f"({SIGNED_LABEL})")
        L.append("")
    if "pb" in rec:
        r = rec["pb"]
        L += [f"## Paderborn, test sessions of C, A' and B', seeds 0-2 (read {r['read_at']}; {STATUS})", ""]
        for f, d in r["folds"].items():
            L += [f"### {f} {d['test_ids']}", "", "| start | rotor MSE [K^2] | rotor worst [K] | 4-target MSE | "
                  "4-target worst |", "| --- | --- | --- | --- | --- |"]
            for st, m in d["rows"].items():
                L.append(f"| {st} | {fmt(m['pooled_mse'], 3)} | {fmt(m['linf_max'])} | {fmt(m['t4_pooled_mse'], 3)} "
                         f"| {fmt(m['t4_linf_max'])} |")
                if "pooled_mse@0.25Hz" in m:
                    L.append(f"| {st} at 0.25 Hz | {fmt(m['pooled_mse@0.25Hz'], 3)} | {fmt(m['linf_max@0.25Hz'])} | "
                             f"{fmt(m['t4_pooled_mse@0.25Hz'], 3)} | {fmt(m['t4_linf_max@0.25Hz'])} |")
            for st, v in d["verdicts"].items():
                L.append(f"- {st} start against {v['sfan']} ({STATUS}): " +
                         ", ".join(f"{k} {x['class']}" for k, x in v["verdicts"].items()))
            L.append("")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------
def parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--runs-root", default=None, help="default reports/runs/step24")
    common.add_argument("--reports-dir", default=None, help="default reports")
    common.add_argument("--processed-rwth", default=None, help="default data/processed/rwth")
    common.add_argument("--processed-pb", default=None, help="default the processed_dir of configs/data.yaml")
    common.add_argument("--sfan-root", default=None, help="default reports/runs/step25_transfer_rpos/rwth")
    common.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    common.add_argument("--threads", type=int, default=None, help="default 2 on cpu, 1 on cuda")
    common.add_argument("--dry-run", action="store_true", help="print what would be read, built, written; no run")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("identify", parents=[common])
    p.add_argument("--model", required=True, choices=["rw2", "rw3", "pb4"])
    p.add_argument("--fold", required=True, choices=list(RWTH_FOLDS + PB_FOLDS + (PB_DEV,)))
    p.add_argument("--seed", required=True, type=int, choices=list(SEEDS))
    p.add_argument("--settings", default=None, help="JSON of FitSettings fields (a retry of plan 70.4)")
    p.add_argument("--epochs", type=int, default=None, help="smoke runs only (refused under the default runs root)")
    p.add_argument("--chunk", type=int, default=0, help="sessions per forward pass (0 = all; memory only)")
    p = sub.add_parser("matrix", parents=[common])
    p.add_argument("--set", required=True, choices=["rwth", "pb-dev", "pb-folds"])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true")
    g.add_argument("--run", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--settings", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--poll-s", type=float, default=10.0)
    p = sub.add_parser("tune", parents=[common])
    p.add_argument("--config", action="append", choices=list(CONFIGS))
    g = p.add_mutually_exclusive_group()
    g.add_argument("--time-one", action="store_true",
                   help="plan 70.34, one K3 configuration: time one evaluation of the objective with its gradient on "
                        "the pool; prints only the seconds and the number of samples, writes nothing")
    g.add_argument("--no-result", action="store_true",
                   help="plan 70.34, K3 configurations: write the record of a search that did not finish inside its "
                        "budget (no result, not eligible); loads nothing")
    g.add_argument("--start-index", type=int, choices=list(K3_START_INDICES), default=None,
                   help="plan 70.46, one K3 configuration: claim this starting point, run the search from it alone and "
                        "write its part record")
    g.add_argument("--merge-starts", action="store_true",
                   help="plan 70.46, K3 configurations: write the search record from the three part records (loads "
                        "nothing; prints no objective and no noise term)")
    p.add_argument("--stage-id", default=None, help="plan 70.46, with --start-index: the stage id of the launch")
    p = sub.add_parser("dev-read", parents=[common])
    p.add_argument("--comparators", default=None, help="default reports/step24_comparators.json")
    p = sub.add_parser("test-read", parents=[common])
    p.add_argument("--dataset", required=True, choices=["rwth", "pb"])
    p.add_argument("--comparators", default=None, help="default reports/step24_comparators.json")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if a.cmd == "matrix" and not (a.list or a.run or a.dry_run):
        raise SystemExit("matrix needs --list or --run")
    return {"identify": cmd_identify, "matrix": cmd_matrix, "tune": cmd_tune, "dev-read": cmd_dev_read,
            "test-read": cmd_test_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
