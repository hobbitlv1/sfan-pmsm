"""Step 15: frozen-baseline fingerprint of the recommended SFAN v3d configuration (+ optional reproduction checks).

Default (read-only on the repository except the output file; no training, no data written):

    .venv/bin/python -I scripts/15_baseline_fingerprint.py

records git HEAD and the dirty files, Python / torch / numpy / onnx / onnxruntime versions and the platform, the
sha256 of the configs (``configs/model/sfan_v3d.yaml``, ``configs/loss/v1.yaml``, ``configs/data.yaml``; also
``configs/model/sfan_v3.yaml``, which the fold-C headline runs were trained from), of the processed measures_v2 cache
(``data/processed/profiles.npz``, ``splits.json``, ``stats_*.json``), of the nine headline checkpoints (``model.pt``
and ``best.pt``, with a tensor-level comparison of the two) and of every file under ``reports/export/`` (recursive,
``qat/`` included; ``.DS_Store`` skipped), and writes ``reports/step15_baseline.json``.

Headline run folders (the step-9a / step-11 ``HEADLINE`` lists; the A'/B' folders are named ``sfan__v3d-v1__...``,
not ``sfan__v3-dense__...``):

    fold C   reports/runs/sfan__v3-dense__C__oracle__dg-slew1__s{0,1,2}
    fold A'  reports/runs/sfan__v3d-v1__A_prime__oracle__dg-slew1__s{0,1,2}
    fold B'  reports/runs/sfan__v3d-v1__B_prime__oracle__dg-slew1__s{0,1,2}

Reproduction checks (opt-in, appended to the same JSON under ``checks``; existing check results of earlier calls are
kept when a check is not re-run):

    .venv/bin/python -I scripts/15_baseline_fingerprint.py --checks rescore      # (i)   nine checkpoints re-scored
    .venv/bin/python -I scripts/15_baseline_fingerprint.py --checks steploop     # (ii)  scan vs sequential step loop
    .venv/bin/python -I scripts/15_baseline_fingerprint.py --checks onnx         # (iii) exported ONNX vs PyTorch cell
    .venv/bin/python -I scripts/15_baseline_fingerprint.py --checks all

* ``rescore``: every headline checkpoint (``model.pt``) re-evaluated through the evaluation path of the runner
  (``sfan_runner._load_base`` -> ``fold_data.load_fold_data`` with the run's de-glitch -> ``prepare_with_sensors`` with
  the physical scaling -> ``predict_inputs`` with 'oracle-lsq' and 'cold' -> ``evaluate.evaluate_predictions`` with
  ``FOLD_DECIMATE``), compared with the stored ``preds.npz`` (float32, exact), ``metrics.json`` (every numeric leaf of
  ``splits``), ``per_profile.csv`` (every numeric column) and with ``reports/step9a_tables.json`` (headline fields,
  mean and population std over the three seeds, as ``eval.ensemble.mean_std``). Nothing is written to
  ``reports/runs``.
* ``steploop``: fold-C seed-0 checkpoint, the longest test profile (20, 43,971 steps): chunked parallel scan
  (``SFAN.forward_profiles``, via ``predict_inputs``) vs the sequential step loop (``sfan_runner.predict_step_loop`` =
  ``SFAN.forward_step_loop``, the deployment path), float32 and float64, oracle-lsq and cold init (the pattern of
  ``tests/test_sfan.py::test_forward_profiles_equals_step_long_float64`` on a trained model and real inputs).
* ``onnx``: ``reports/export/sfan_v3d_s0_fp32.onnx`` (md5 against its meta.json) run by onnxruntime (single-threaded,
  ``ORT_DISABLE_ALL`` and ``ORT_ENABLE_ALL``, ``export.onnx_utils.make_session``) on the 256 real rows of
  ``sfan_v3d_s0_fp32_valio.npz``, against the stored outputs of that file and against the PyTorch export cell of the
  fold-C seed-0 checkpoint (``export.sfan_export.torch_cell_fn``, float64 and float32); plus every other ``*_valio.npz``
  of the package re-run through its own ONNX file.

Threads: torch ``--threads`` (default 2 = the training and evaluation threads of the headline runs; capped at 4), BLAS /
OpenMP pools capped at 4, onnxruntime 1. A check run with another thread count is stored as ``<check>@threads<n>``
(``--checks rescore --threads 1`` -> ``rescore@threads1``): the float32 forward pass depends on the torch thread count at
the level of single float32 ulps, so bit-identity with the stored predictions is defined at 2 threads.
Data are read only through the project loaders.
"""

from __future__ import annotations

import os

# thread pools: at most 4 per process (set before numpy / torch are imported)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    try:
        if not (0 < int(os.environ.get(_v, "")) <= 4):
            raise ValueError
    except ValueError:
        os.environ[_v] = "4"

import argparse  # noqa: E402
import copy  # noqa: E402
import csv  # noqa: E402
import datetime as _dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Iterable, Mapping  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = REPO_ROOT / "reports" / "runs"
EXPORT = REPO_ROOT / "reports" / "export"
OUT_JSON = REPO_ROOT / "reports" / "step15_baseline.json"
STEP9A_JSON = REPO_ROOT / "reports" / "step9a_tables.json"

FOLDS = ("C", "A_prime", "B_prime")
SEEDS = (0, 1, 2)
#: fold -> run-name template ({init}, {seed}); identical to scripts/09_collect_results.py ARMS[(fold, 'v1')] and
#: scripts/11_start_rule.py HEADLINE.
HEADLINE_TEMPLATE = {"C": "sfan__v3-dense__C__{init}__dg-slew1__s{seed}",
                     "A_prime": "sfan__v3d-v1__A_prime__{init}__dg-slew1__s{seed}",
                     "B_prime": "sfan__v3d-v1__B_prime__{init}__dg-slew1__s{seed}"}
BRIEF_PATTERN = "reports/runs/sfan__v3-dense__{C,A_prime,B_prime}__oracle__dg-slew1__s{0,1,2}"
#: seeds 3-4 of the five-seed ensembles and the min_epochs = 800 rerun of B' seed 3 (not in the ensemble)
EXTRA_RUNS = ([f"reports/runs/{HEADLINE_TEMPLATE[f].format(init='oracle', seed=s)}" for f in FOLDS for s in (3, 4)]
              + ["reports/runs_minep800/sfan__v3d-v1__B_prime__oracle__dg-slew1__s3"])
CONFIG_FILES = ("configs/model/sfan_v3d.yaml", "configs/loss/v1.yaml", "configs/data.yaml",
                "configs/model/sfan_v3.yaml")
DATA_FILES = ("data/processed/profiles.npz", "data/processed/splits.json", "data/processed/columns.json",
              "data/processed/peaks.json")
EXTRA_DATA_FILES = ("data/raw/measures_v2.csv",
                    "data/processed/rwth/profiles.npz", "data/processed/rwth/splits.json",
                    "data/processed/hust/profiles.npz", "data/processed/hust/splits.json")
EVAL_INITS = (("oracle", "oracle-lsq"), ("cold", "cold"))
STEPLOOP_PID = 20
ONNX_FP32 = EXPORT / "sfan_v3d_s0_fp32.onnx"
ONNX_META = EXPORT / "sfan_v3d_s0_fp32.meta.json"
VALIO_FP32 = EXPORT / "sfan_v3d_s0_fp32_valio.npz"
ONNX_RUN = "sfan__v3-dense__C__oracle__dg-slew1__s0"   # scripts/07_export_sfan.py DENSE_RUN, seed 0


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def file_entry(path: Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"path": rel(p), "exists": False}
    st = p.stat()
    return {"path": rel(p), "exists": True, "bytes": int(st.st_size), "sha256": sha256(p),
            "mtime_utc": _dt.datetime.fromtimestamp(st.st_mtime, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def command_line() -> str:
    """The invocation as typed from the repository root (interpreter path as given, not resolved)."""
    exe = Path(sys.executable)
    try:
        exe_s = str(exe.relative_to(REPO_ROOT))
    except ValueError:
        exe_s = str(exe)
    return " ".join([exe_s, "-I", rel(Path(sys.argv[0]))] + sys.argv[1:])


def git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    return r.stdout.rstrip("\n") if r.returncode == 0 else f"<git {' '.join(args)} failed: {r.stderr.strip()}>"


def jsonable(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        f = float(x)
        return f if math.isfinite(f) else (None if math.isnan(f) else ("inf" if f > 0 else "-inf"))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, Path):
        return rel(x)
    return x


def num(v: Any) -> float | None:
    """Float of a JSON / CSV value (None for non-numeric; NaN kept)."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    if isinstance(v, str):
        if v.strip() == "":
            return None
        try:
            return float(v)
        except ValueError:
            return None
    return None


def dev(a: float | None, b: float | None) -> float | None:
    """|a - b| with NaN == NaN (0) and NaN vs finite = inf; None when either side is non-numeric."""
    if a is None or b is None:
        return None
    if math.isnan(a) and math.isnan(b):
        return 0.0
    if math.isnan(a) or math.isnan(b):
        return math.inf
    if math.isinf(a) or math.isinf(b):
        return 0.0 if a == b else math.inf
    return abs(a - b)


def leaves(d: Any, path: tuple[str, ...] = ()) -> Iterable[tuple[tuple[str, ...], Any]]:
    if isinstance(d, Mapping):
        for k, v in d.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(d, (list, tuple)):
        for i, v in enumerate(d):
            yield from leaves(v, path + (f"[{i}]",))
    else:
        yield path, d


def metric_name(path: tuple[str, ...]) -> str:
    """Name of a metrics.json ``splits`` leaf without split / target: 'metrics.linf.max', 'pooled.mse',
    'by_start_class.metrics.linf.max', 'n_samples' ..."""
    p = list(path[2:])                                # drop split, target
    if p and p[0] == "by_start_class" and len(p) > 1:
        p = ["by_start_class"] + p[2:]                # drop the class name
    return ".".join(x for x in p if not x.startswith("["))


def summarise_devs(devs: Mapping[str, list[float]]) -> dict[str, dict[str, Any]]:
    out = {}
    for k, v in sorted(devs.items()):
        a = np.asarray(v, dtype=np.float64)
        out[k] = {"n": int(a.size), "max_abs_dev": float(a.max()) if a.size else None,
                  "n_nonzero": int(np.count_nonzero(a))}
    return out


def torch_threads(n: int) -> int:
    import torch

    n = max(1, min(4, int(n)))
    torch.set_num_threads(n)
    return n


def headline_runs(init: str = "oracle") -> dict[str, list[str]]:
    return {f: [HEADLINE_TEMPLATE[f].format(init=init, seed=s) for s in SEEDS] for f in FOLDS}


# ----------------------------------------------------------------------------------------------
# fingerprint
# ----------------------------------------------------------------------------------------------
def environment() -> dict[str, Any]:
    import onnx
    import onnxruntime
    import torch

    env = {"python": sys.version.split()[0], "python_full": sys.version, "executable": sys.executable,
           "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
           "system": platform.system(), "release": platform.release(),
           "cpu_count": os.cpu_count(), "torch": torch.__version__, "numpy": np.__version__, "onnx": onnx.__version__,
           "onnxruntime": onnxruntime.__version__, "torch_num_threads": torch.get_num_threads(),
           "torch_mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
           "torch_cuda_available": bool(torch.cuda.is_available()),
           "thread_env": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                         "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}}
    for mod in ("scipy", "pandas", "yaml", "onnxsim", "sklearn"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "?")
        except Exception as exc:  # pragma: no cover - optional packages
            env[mod] = f"<not importable: {type(exc).__name__}>"
    return env


def git_state() -> dict[str, Any]:
    porcelain = git("status", "--porcelain=v1", "--untracked-files=normal")
    lines = [ln for ln in porcelain.splitlines() if ln.strip()]
    return {"head": git("rev-parse", "HEAD"), "head_subject": git("log", "-1", "--format=%s")[:200],
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "tracked_modified": [ln[3:] for ln in lines if not ln.startswith("??")],
            "untracked": [ln[3:] for ln in lines if ln.startswith("??")],
            "dirty_tracked": any(not ln.startswith("??") for ln in lines)}


def _state_dict(path: Path) -> dict[str, Any]:
    import torch

    ck = torch.load(path, weights_only=False, map_location="cpu")
    sd = ck["state_dict"] if isinstance(ck, Mapping) and "state_dict" in ck else ck
    return {(k[5:] if k.startswith("core.") else k): v for k, v in sd.items()}


def weights_compare(a: Path, b: Path) -> dict[str, Any]:
    """Tensor-level comparison of two checkpoints (best.pt keys carry the trainer's 'core.' prefix)."""
    sa, sb = _state_dict(a), _state_dict(b)
    common = sorted(set(sa) & set(sb))
    md = max((float((sa[k].double() - sb[k].double()).abs().max()) for k in common), default=float("nan"))
    return {"n_tensors": len(common), "only_in_first": sorted(set(sa) - set(sb)),
            "only_in_second": sorted(set(sb) - set(sa)), "max_abs_diff": md,
            "identical": bool(not (set(sa) ^ set(sb)) and md == 0.0)}


def run_entry(run_dir: Path, with_cold: bool = True) -> dict[str, Any]:
    import yaml

    e: dict[str, Any] = {"folder": rel(run_dir), "exists": run_dir.exists()}
    if not run_dir.exists():
        return e
    e["files"] = {f: file_entry(run_dir / f) for f in ("model.pt", "best.pt", "config.yaml", "metrics.json",
                                                         "per_profile.csv", "preds.npz", "log.csv", "done.json")}
    if (run_dir / "best.pt").exists():
        e["best_vs_model_weights"] = weights_compare(run_dir / "model.pt", run_dir / "best.pt")
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    sp, tr = cfg.get("spec", {}), cfg.get("train", {})
    met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    e["training"] = {k: sp.get(k) for k in ("variant", "model_yaml", "model", "loss", "fold", "seed", "init_train",
                                             "epochs", "min_epochs", "patience", "eval_every", "batch_size", "lr_net",
                                             "lr_dyn", "weight_decay", "min_lr", "warmup_epochs", "grad_clip",
                                             "ema_decay", "noise_frac", "shift_k", "deglitch", "deglitch_max_step_k",
                                             "threads", "device", "restore_best", "train_on_val")}
    e["training"].update({f"train.{k}": tr.get(k) for k in ("optimizer", "schedule", "score_metric", "score_target",
                                                            "score_max_weight", "restore_best", "min_delta")})
    e["training"]["command"] = cfg.get("command")
    e["outcome"] = {k: met.get(k) for k in ("best_epoch", "epochs_run", "stopped_early", "best_val_score",
                                            "n_params", "n_state", "train_time_s", "weights", "loss_version")}
    if with_cold:
        cold = Path(str(run_dir).replace("__oracle__", "__cold__"))
        pm = Path(str(run_dir).replace("__oracle__", "__oracle-pm__"))
        e["copies"] = {}
        for tag, d in (("cold", cold), ("oracle-pm", pm)):
            if (d / "model.pt").exists():
                e["copies"][tag] = {"folder": rel(d), "model_pt_sha256": sha256(d / "model.pt"),
                                    "same_file_as_primary": sha256(d / "model.pt") == e["files"]["model.pt"]["sha256"],
                                    "preds_npz_sha256": sha256(d / "preds.npz") if (d / "preds.npz").exists() else None}
    return e


def model_config_equivalence() -> dict[str, Any]:
    """Effective SFAN configs: step-3 'v3-dense' (sfan_v3.yaml + attention false) vs 'v3d-v1' (sfan_v3d.yaml) vs the
    configs stored in every headline checkpoint (normalised through SFANConfig.from_dict / to_dict)."""
    import torch

    from thermal.models.sfan import SFANConfig
    from thermal.train.sfan_runner import RunSpec, model_config_dict

    ref = {"v3-dense": SFANConfig.from_dict(model_config_dict(RunSpec.from_variant("v3-dense"))).to_dict(),
           "v3d-v1": SFANConfig.from_dict(model_config_dict(RunSpec.from_variant("v3d-v1"))).to_dict()}

    def diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
        keys = sorted(set(a) | set(b))
        return {k: [a.get(k), b.get(k)] for k in keys if jsonable(a.get(k)) != jsonable(b.get(k))}

    out: dict[str, Any] = {"v3-dense_vs_v3d-v1": diff(ref["v3-dense"], ref["v3d-v1"]), "checkpoints": {}}
    for f, names in headline_runs().items():
        for n in names:
            ck = torch.load(RUNS / n / "model.pt", weights_only=False, map_location="cpu")
            cfg = SFANConfig.from_dict(ck["config"]).to_dict()
            out["checkpoints"][n] = diff(cfg, ref["v3d-v1"])
    out["all_identical"] = (not out["v3-dense_vs_v3d-v1"]) and not any(out["checkpoints"].values())
    out["effective_config"] = jsonable(ref["v3d-v1"])
    return out


def export_inventory() -> list[dict[str, Any]]:
    return [file_entry(p) for p in sorted(EXPORT.rglob("*")) if p.is_file() and p.name != ".DS_Store"]


def fingerprint() -> dict[str, Any]:
    t0 = time.perf_counter()
    fp: dict[str, Any] = {"generated_utc": now_utc(), "git": git_state(), "environment": environment()}
    fp["configs"] = {f: file_entry(REPO_ROOT / f) for f in CONFIG_FILES}
    fp["configs"]["note"] = ("configs/model/sfan_v3.yaml is hashed because the fold-C headline runs were trained from it "
                             "(variant 'v3-dense' = sfan_v3.yaml + attention: false); see model_config_equivalence")
    stats = sorted((REPO_ROOT / "data" / "processed").glob("stats_*.json"))
    fp["data"] = {rel(p): file_entry(p) for p in [REPO_ROOT / f for f in DATA_FILES] + stats}
    fp["data_extra"] = {f: file_entry(REPO_ROOT / f) for f in EXTRA_DATA_FILES}
    fp["headline_checkpoints"] = {
        "note": (f"the brief's pattern {BRIEF_PATTERN} exists only for fold C; the A'/B' headline runs are the "
                 "step-9a 'v3d-v1' folders (scripts/09_collect_results.py ARMS[(fold, 'v1')], "
                 "scripts/11_start_rule.py HEADLINE)"),
        "runs": {n: run_entry(RUNS / n) for names in headline_runs().values() for n in names}}
    fp["extra_checkpoints"] = {
        "note": "seeds 3-4 of the five-seed ensembles (plan §31; GPU PC, CUDA) and the min_epochs = 800 rerun of B' s3 "
                "(not part of the reported ensemble)",
        "runs": {r: run_entry(REPO_ROOT / r, with_cold=False) for r in EXTRA_RUNS}}
    fp["model_config_equivalence"] = model_config_equivalence()
    fp["export_package"] = {"root": rel(EXPORT), "recursive": True, "skipped": [".DS_Store"],
                            "files": export_inventory()}
    fp["seconds"] = time.perf_counter() - t0
    return fp


# ----------------------------------------------------------------------------------------------
# check (i): re-score the nine headline checkpoints
# ----------------------------------------------------------------------------------------------
def read_per_profile(path: Path) -> dict[tuple[str, int, str], dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return {(r["split"], int(r["profile_id"]), r["target"]): r for r in csv.DictReader(fh)}


def check_rescore(threads: int) -> dict[str, Any]:
    from thermal.data.features import physical_scaling_stats
    from thermal.data.load import TARGET_COLUMNS
    from thermal.eval.ensemble import headline_row, mean_std
    from thermal.eval.evaluate import evaluate_predictions
    from thermal.train.fold_data import load_fold_data
    from thermal.train.sfan_runner import (FOLD_DECIMATE, _load_base, base_spec_of, predict_inputs,
                                           prepare_with_sensors)

    nthr = torch_threads(threads)
    t0 = time.perf_counter()
    stats = physical_scaling_stats()
    step9a = json.loads(STEP9A_JSON.read_text(encoding="utf-8"))["headline"]
    per_run: dict[str, Any] = {}
    agg_metrics: dict[str, list[float]] = {}
    agg_csv: dict[str, list[float]] = {}
    pred_max = {"oracle": 0.0, "cold": 0.0}
    step9a_cmp: dict[str, Any] = {}
    agg_9a: dict[str, list[float]] = {}
    for fold in FOLDS:
        names = headline_runs()[fold]
        spec0 = base_spec_of(RUNS / names[0])
        data = load_fold_data(fold, spec0.dg)
        inputs = {p.pid: prepare_with_sensors(data.raw[p.pid], p.pid, stats) for p in data.evals}
        dec = FOLD_DECIMATE.get(fold)
        hrows: dict[str, dict[str, list[dict[str, float]]]] = {}
        for name in names:
            model, _, _ = _load_base(RUNS / name)
            spec = base_spec_of(RUNS / name)
            if spec.dg != spec0.dg or spec.fold != fold:
                raise RuntimeError(f"{name}: unexpected fold / de-glitch {spec.fold} {spec.dg}")
            for tag, init_arg in EVAL_INITS:
                folder = RUNS / spec.run_name(tag)
                t1 = time.perf_counter()
                preds = {pid: predict_inputs(model, inp, init=init_arg) for pid, inp in inputs.items()}
                t_pred = time.perf_counter() - t1
                # stored predictions (float32) and targets
                pdev, ydev, n_exact, n_vals = 0.0, 0.0, 0, 0
                with np.load(folder / "preds.npz") as z:
                    for p in data.evals:
                        key = f"{p.split}/p{p.pid:03d}"
                        st, sy = z[f"{key}/yhat"], z[f"{key}/y"]
                        new = preds[p.pid].astype(np.float32)
                        d = np.abs(new.astype(np.float64) - st.astype(np.float64))
                        pdev = max(pdev, float(d.max()))
                        n_exact += int(np.count_nonzero(d == 0.0))
                        n_vals += int(d.size)
                        ydev = max(ydev, float(np.abs(p.y.astype(np.float32).astype(np.float64)
                                                      - sy.astype(np.float64)).max()))
                pred_max[tag] = max(pred_max[tag], pdev)
                rows, summary = evaluate_predictions(preds, data.evals, TARGET_COLUMNS, ts=0.5, decimate_splits=dec)
                stored = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
                # metrics.json: every numeric leaf of 'splits'
                m_devs: dict[str, list[float]] = {}
                new_leaves = dict(leaves(jsonable(summary)))
                old_leaves = dict(leaves(stored["splits"]))
                missing = sorted(".".join(k) for k in set(old_leaves) ^ set(new_leaves))
                for k, ov in old_leaves.items():
                    dv = dev(num(ov), num(new_leaves.get(k)))
                    if dv is None:
                        continue
                    m_devs.setdefault(metric_name(k), []).append(dv)
                    agg_metrics.setdefault(metric_name(k), []).append(dv)
                # per_profile.csv: every numeric column
                old_rows = read_per_profile(folder / "per_profile.csv")
                new_rows = {(r["split"], int(r["profile_id"]), r["target"]): r for r in rows}
                c_devs: dict[str, list[float]] = {}
                for key, orow in old_rows.items():
                    nrow = new_rows.get(key, {})
                    for col, ov in orow.items():
                        if col in ("split", "profile_id", "target", "start_class"):
                            continue
                        dv = dev(num(ov), num(nrow.get(col)))
                        if dv is None:
                            continue
                        c_devs.setdefault(col, []).append(dv)
                        agg_csv.setdefault(col, []).append(dv)
                per_run[spec.run_name(tag)] = {
                    "preds_max_abs_dev_k": pdev, "preds_exact_values": n_exact, "preds_values": n_vals,
                    "targets_max_abs_dev_k": ydev, "predict_s": t_pred,
                    "metrics_json_leaves": int(sum(len(v) for v in m_devs.values())),
                    "metrics_json_max_abs_dev": max((max(v) for v in m_devs.values()), default=None),
                    "metrics_json_leaf_set_differences": missing,
                    "per_profile_rows": len(old_rows), "per_profile_rows_missing": sorted(
                        "/".join(map(str, k)) for k in set(old_rows) ^ set(new_rows)),
                    "per_profile_max_abs_dev": max((max(v) for v in c_devs.values()), default=None)}
                for split in step9a[fold][tag]["seeds"]:
                    hrows.setdefault(tag, {}).setdefault(split, []).append(headline_row(summary, split))
        # step-9a headline (mean, population std over seeds 0-2)
        for tag, by_split in hrows.items():
            for split, rows_s in by_split.items():
                ms = mean_std(rows_s)
                ref = step9a[fold][tag]["seeds"][split]
                cmp_ = {}
                for k, (m, s) in ms.items():
                    if k not in ref:
                        continue
                    rm, rs = (ref[k] + [None, None])[:2] if isinstance(ref[k], list) else (ref[k], None)
                    dm, ds = dev(m, num(rm)), dev(s, num(rs))
                    cmp_[k] = {"rescored_mean": m, "step9a_mean": num(rm), "abs_dev_mean": dm,
                               "rescored_std": s, "step9a_std": num(rs), "abs_dev_std": ds}
                    for nm, dv in (("mean", dm), ("std", ds)):
                        if dv is not None:
                            agg_9a.setdefault(f"{k}.{nm}", []).append(dv)
                step9a_cmp[f"{fold}/{tag}/{split}"] = cmp_
    return {"command": command_line(),
            "generated_utc": now_utc(), "git_head": git("rev-parse", "HEAD"), "torch_threads": nthr,
            "runs": per_run, "preds_max_abs_dev_k": pred_max,
            "metrics_json_by_metric": summarise_devs(agg_metrics),
            "per_profile_csv_by_column": summarise_devs(agg_csv),
            "step9a_by_field": summarise_devs(agg_9a), "step9a_detail": step9a_cmp,
            "all_zero": {"preds": max(pred_max.values()) == 0.0,
                         "metrics_json": all(max(v) == 0.0 for v in agg_metrics.values()),
                         "per_profile_csv": all(max(v) == 0.0 for v in agg_csv.values()),
                         "step9a": all(max(v) == 0.0 for v in agg_9a.values())},
            "seconds": time.perf_counter() - t0}


# ----------------------------------------------------------------------------------------------
# check (ii): chunked parallel scan vs sequential step loop
# ----------------------------------------------------------------------------------------------
def check_steploop(threads: int, pid: int = STEPLOOP_PID) -> dict[str, Any]:
    import torch

    from thermal.data.features import physical_scaling_stats
    from thermal.train.fold_data import load_fold_data
    from thermal.train.sfan_runner import (_load_base, base_spec_of, predict_inputs, predict_step_loop,
                                           prepare_with_sensors)

    nthr = torch_threads(threads)
    t0 = time.perf_counter()
    run = RUNS / ONNX_RUN
    model, _, _ = _load_base(run)
    spec = base_spec_of(run)
    data = load_fold_data(spec.fold, spec.dg)
    inp = prepare_with_sensors(data.raw[pid], pid, physical_scaling_stats())
    m64 = copy.deepcopy(model).double().eval()
    f64 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64))[None]  # noqa: E731
    res: dict[str, Any] = {}
    with np.load(run / "preds.npz") as z:
        stored = z[f"test/p{pid:03d}/yhat"].astype(np.float64)
    for tag, init in EVAL_INITS:
        t1 = time.perf_counter()
        scan32 = predict_inputs(model, inp, init=init)                       # SFAN.forward_profiles (chunked scan)
        t_scan32 = time.perf_counter() - t1
        t1 = time.perf_counter()
        loop32 = predict_step_loop(model, [inp], init=init)[pid]              # SFAN.forward_step_loop
        t_loop32 = time.perf_counter() - t1
        with torch.no_grad():
            args = (f64(inp.phi), f64(inp.temps[:, 0]), f64(inp.temps[:, 1]), None)
            y0 = f64(inp.y[0])
            t1 = time.perf_counter()
            scan64 = m64.forward_profiles(*args, init=init, y0=y0).y[0].numpy()
            t_scan64 = time.perf_counter() - t1
            t1 = time.perf_counter()
            loop64 = m64.forward_step_loop(*args, init=init, y0=y0).y[0].numpy()
            t_loop64 = time.perf_counter() - t1

        def mx(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
            d = np.abs(a - b)
            return {"max_abs_k": float(d.max()), "per_output_k": d.max(0).tolist(),
                    "argmax_step": int(np.unravel_index(int(np.argmax(d)), d.shape)[0])}

        r = {"scan32_vs_loop32": mx(scan32, loop32), "scan64_vs_loop64": mx(scan64, loop64),
             "scan32_vs_loop64": mx(scan32, loop64), "loop32_vs_loop64": mx(loop32, loop64),
             "seconds": {"scan32": t_scan32, "loop32": t_loop32, "scan64": t_scan64, "loop64": t_loop64}}
        if tag == "oracle":
            r["scan32_vs_stored_preds"] = mx(scan32.astype(np.float32).astype(np.float64), stored)
        res[tag] = r
    return {"command": command_line(),
            "generated_utc": now_utc(), "git_head": git("rev-parse", "HEAD"), "torch_threads": nthr,
            "run": rel(run), "profile": pid, "steps": int(inp.phi.shape[0]), "chunk": int(model.cfg.chunk),
            "tolerance_plan_k": {"float32_full_profile": 1e-3, "source": "plan §14 / §10"},
            "results": res, "seconds": time.perf_counter() - t0}


# ----------------------------------------------------------------------------------------------
# check (iii): exported ONNX vs PyTorch cell
# ----------------------------------------------------------------------------------------------
def check_onnx(threads: int) -> dict[str, Any]:
    import torch

    from thermal.export import sfan_export as se
    from thermal.export.onnx_utils import io_spec, load, make_session, run_samples
    from thermal.export.verify_stateful_ort import read_valio_npz

    nthr = torch_threads(threads)
    t0 = time.perf_counter()
    meta = json.loads(ONNX_META.read_text(encoding="utf-8"))
    ins, outs = io_spec(load(ONNX_FP32))
    in_names, out_names = [i["name"] for i in ins], [o["name"] for o in outs]
    vx, vy = read_valio_npz(VALIO_FP32)
    feeds = dict(zip(in_names, vx))
    stored = dict(zip(out_names, vy))
    model = se.load_sfan(RUNS / ONNX_RUN)

    def cmp(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> dict[str, Any]:
        per = {k: float(np.abs(np.asarray(a[k], np.float64) - np.asarray(b[k], np.float64)).max()) for k in out_names}
        return {"per_output_max_abs": per, "max_abs": max(per.values()),
                "exact": all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in out_names)}

    ort_out = {m: run_samples(make_session(ONNX_FP32, m), feeds) for m in ("ORT_DISABLE_ALL", "ORT_ENABLE_ALL")}
    torch_out = {}
    for label, dt in (("float64", torch.float64), ("float32", torch.float32)):
        fn = se.torch_cell_fn(model, dt)
        acc: dict[str, list[np.ndarray]] = {k: [] for k in out_names}
        for i in range(vx[0].shape[0]):
            o = fn({k: v[i:i + 1] for k, v in feeds.items()})
            for k in out_names:
                acc[k].append(np.asarray(o[k], dtype=np.float64))
        torch_out[label] = {k: np.concatenate(v, 0) for k, v in acc.items()}
    res = {"ort_disable_all_vs_stored": cmp(ort_out["ORT_DISABLE_ALL"], stored),
           "ort_enable_all_vs_stored": cmp(ort_out["ORT_ENABLE_ALL"], stored),
           "torch64_vs_ort_disable_all": cmp(torch_out["float64"], ort_out["ORT_DISABLE_ALL"]),
           "torch32_vs_ort_disable_all": cmp(torch_out["float32"], ort_out["ORT_DISABLE_ALL"]),
           "torch64_vs_stored": cmp(torch_out["float64"], stored)}
    # every other valio file of the package re-run through its own ONNX file (ORT_DISABLE_ALL)
    others = {}
    for v in sorted(EXPORT.glob("sfan_v3d_s0_*_valio.npz")):
        onnx_path = EXPORT / v.name.replace("_valio.npz", ".onnx")
        if not onnx_path.exists():
            others[v.name] = {"onnx": rel(onnx_path), "exists": False}
            continue
        i2, o2 = io_spec(load(onnx_path))
        x2, y2 = read_valio_npz(v)
        names2 = [o["name"] for o in o2]
        out2 = run_samples(make_session(onnx_path, "ORT_DISABLE_ALL"), dict(zip([i["name"] for i in i2], x2)))
        per = {k: float(np.abs(out2[k].astype(np.float64) - y.astype(np.float64)).max()) for k, y in zip(names2, y2)}
        others[v.name] = {"onnx": rel(onnx_path), "per_output_max_abs": per, "max_abs": max(per.values()),
                          "exact": all(np.array_equal(out2[k], y) for k, y in zip(names2, y2))}
    return {"command": command_line(),
            "generated_utc": now_utc(), "git_head": git("rev-parse", "HEAD"), "torch_threads": nthr,
            "onnx": rel(ONNX_FP32), "md5": md5(ONNX_FP32), "md5_meta_json": meta.get("md5"),
            "md5_matches_meta": md5(ONNX_FP32) == meta.get("md5"), "valio": rel(VALIO_FP32),
            "valio_shapes": {"inputs": [list(a.shape) for a in vx], "outputs": [list(a.shape) for a in vy]},
            "io": {"inputs": in_names, "outputs": out_names}, "torch_model_run": rel(RUNS / ONNX_RUN),
            "export_float_check_meta_json": meta.get("float_check"), "results": res, "package_valio_rerun": others,
            "seconds": time.perf_counter() - t0}


# ----------------------------------------------------------------------------------------------
CHECKS = {"rescore": check_rescore, "steploop": check_steploop, "onnx": check_onnx}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checks", default="", help="comma list of reproduction checks: rescore, steploop, onnx, all")
    ap.add_argument("--threads", type=int, default=2, help="torch threads (capped at 4; default 2)")
    ap.add_argument("--out", default=str(OUT_JSON), help="output JSON (default reports/step15_baseline.json)")
    args = ap.parse_args(argv)
    names = [c.strip() for c in args.checks.split(",") if c.strip()]
    if "all" in names:
        names = list(CHECKS)
    unknown = [c for c in names if c not in CHECKS]
    if unknown:
        ap.error(f"unknown check(s) {unknown}; choose from {list(CHECKS)} or all")
    torch_threads(args.threads)
    out = Path(args.out)
    prev = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    doc: dict[str, Any] = {"schema": "step15_baseline/1",
                           "command": command_line(),
                           "fingerprint": fingerprint()}
    checks = dict(prev.get("checks", {}))
    nthr = max(1, min(4, int(args.threads)))
    keys = {c: (c if nthr == 2 else f"{c}@threads{nthr}") for c in names}   # 2 = the threads of the stored runs
    for c in names:
        print(f"[step15] check {keys[c]} ...", flush=True)
        checks[keys[c]] = CHECKS[c](args.threads)
        gs = git_state()
        checks[keys[c]]["git_tracked_modified_at_run"] = gs["tracked_modified"]
        checks[keys[c]]["git_untracked_at_run"] = gs["untracked"]
    head = doc["fingerprint"]["git"]["head"]
    doc["checks"] = checks
    doc["checks_stale"] = sorted(c for c, v in checks.items() if v.get("git_head") != head)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(jsonable(doc), indent=1) + "\n", encoding="utf-8")
    fp = doc["fingerprint"]
    print(f"[step15] wrote {rel(out)}: HEAD {head[:7]}, dirty tracked {fp['git']['dirty_tracked']}, "
          f"{len(fp['headline_checkpoints']['runs'])} headline runs, {len(fp['export_package']['files'])} export files, "
          f"checks {sorted(checks)} ({fp['seconds']:.1f} s fingerprint)")
    for c in names:
        r = checks[keys[c]]
        if c == "rescore":
            print(f"  rescore: preds max |dev| {r['preds_max_abs_dev_k']}, all zero {r['all_zero']}")
        elif c == "steploop":
            for tag, v in r["results"].items():
                print(f"  steploop {tag}: scan32-loop32 {v['scan32_vs_loop32']['max_abs_k']:.3e} K, scan64-loop64 "
                      f"{v['scan64_vs_loop64']['max_abs_k']:.3e} K, scan32-loop64 {v['scan32_vs_loop64']['max_abs_k']:.3e} K")
        elif c == "onnx":
            print(f"  onnx: md5 ok {r['md5_matches_meta']}; " + ", ".join(
                f"{k} {v['max_abs']:.3e}" for k, v in r["results"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
