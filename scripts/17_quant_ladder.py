"""Step 17: the quantization ladder completed -- a16w8 across seeds, a16w16, an independent engine.

    python -I scripts/17_quant_ladder.py build [--quark-python <venv>/bin/python --quark-workdir <scratch dir>]
    python -I scripts/17_quant_ladder.py gate
    python -I scripts/17_quant_ladder.py render
    python -I scripts/17_quant_ladder.py <stage> --dry-run          # what would be read / built / written; no output

Checkpoints: the three step-7b fp32 cells of fold C, lineage v3d, seeds 0-2 (run
``reports/runs/sfan__v3-dense__C__oracle__dg-slew1__s{seed}``). Seed 0 is ``reports/export/sfan_v3d_s0_fp32.onnx``;
``reports/export/`` carries seed 0 only, so seeds 1-2 are re-exported here with the step-7b export recipe
(``sfan_export.export_sfan_cell``, the 512 real check rows of 7b) and must be byte-identical (md5) to the step-7b
export-stage files ``models/export/sfan_v3d_s{1,2}/sfan_v3d_s{1,2}_fp32.onnx``; all three re-exports are checked.

Stages:

* ``build`` -- per seed: ``preprocess_fp32`` (md5 == the step-7b ``*_int8_full_int8_minmax_fp32_pre.onnx``, the
  graph 7b quantised), the step-7b calibration set unchanged (``models/export/sfan_v3d_s{seed}/calib.npz``: 4,096
  real rows of the fold-C training pool, MinMax, the input overrides of 7b's ``quant.json``), and
  ``thermal.export.quantize.quantize_qdq_a16``: ``a16w8`` on seeds 1-2 (the 7b recipe; md5 == the 7b
  ``*_a16_full_minmax.onnx``, built in 7b but never gated; seed 0's 7b gate row is reused, not rebuilt) and
  ``a16w16`` (int16 weights per tensor) on seeds 0-2. Q/DQ tables, weight-range use, per-output error on the 7b
  held-out rows (``eval_samples.npz``). With ``--quark-python``: the independent engine (AMD Quark) in its own
  virtual environment, run as a subprocess on explicit paths (a driver written into ``--quark-workdir``; the
  project interpreter never imports it), configurations ``QUARK_CONFIGS``, the same fp32 ONNX and calibration rows.
  Writes ``reports/export/step17/`` (ONNX, Q/DQ tables, ``build.json``); refuses if ``build.json`` exists.
* ``gate`` -- the step-7b gate unchanged (7b §7): per build and seed, 14 stateful replays (fold-C test G
  {16, 20, 48, 53, 60} + 58 + 71 under lsq and cold), the quantised cell in ORT ``ORT_DISABLE_ALL`` with the numpy
  fp64 M55 update, against the step-7b fp32 replay (``replay_fp32.npz``, same update; re-checked here by replaying
  the fp32 cell); per profile on pm: ΔL∞ ≤ 0.2 K, ‖Δŷ‖∞ ≤ 0.3 K, |OLS trend × duration| ≤ 0.1 K, growth beside;
  pass = all three on every profile of every seed. Writes ``reports/export/step17/gate.json``; refuses to
  overwrite (running it once is the read). No per-step prediction is printed or stored.
* ``render`` -- ``reports/step17_quant_ladder.{md,json}``: one table with the step-7b / 7c rows (read from
  ``reports/export/step7b_results.json`` and ``reports/export/qat/step7c_results.json``, not recomputed) and the new
  rows; refuses to overwrite the JSON.

the specification, appended after the gated rows (``--append-build qat-a16w8``; after ``scripts/07_qat.py --act-bits 16
--tags full_int8_frozen --stages train export``):

* ``build --append-build qat-a16w8`` -- copies the a16w8 QAT build into ``reports/export/step17/qat_a16w8/`` with its
  checks (``build.json`` there; refuses if it exists).
* ``gate --append-build qat-a16w8`` -- the gate above, once, with the QAT model's M55 constants (as 7c), against
  the original fp32 replay (the row) and the own float replay, plus 7c's accuracy parity; writes
  ``qat_a16w8/gate.json`` (refuses to overwrite).
* ``render --append-build qat-a16w8`` -- appends one row to ``reports/step17_quant_ladder.json`` (and a new key
  ``appended``) and to the §1 table of the markdown plus a §7, leaving every existing row, key and line as it was
  (checked; a second append is refused).

Neither touches the ladder's ``build.json`` / ``gate.json`` (md5 checked before and after).

Threads: torch 2, onnxruntime 1 (``onnx_utils.make_session``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from thermal.data.load import REPO_ROOT

RUNS = REPO_ROOT / "reports" / "runs"
EXPORT_7B = REPO_ROOT / "models" / "export"                    # step-7b stage outputs (git-ignored)
PKG = REPO_ROOT / "reports" / "export"
OUT = PKG / "step17"
BUILD_JSON = OUT / "build.json"
GATE_JSON = OUT / "gate.json"
REPORT_MD = REPO_ROOT / "reports" / "step17_quant_ladder.md"
REPORT_JSON = REPO_ROOT / "reports" / "step17_quant_ladder.json"
STEP7B_JSON = PKG / "step7b_results.json"
STEP7C_JSON = PKG / "qat" / "step7c_results.json"

# the step-7b constants (scripts/07_export_sfan.py; equality pinned by tests/test_step17_quant.py)
DENSE_RUN = "sfan__v3-dense__C__oracle__dg-slew1__s{seed}"
GATE_IDS = (16, 20, 48, 53, 60, 58, 71)          # fold-C test G + HPO 58 + val 71
INITS = ("oracle", "cold")
SEEDS = (0, 1, 2)
TS = 0.5
LIMITS = {"d_linf": 0.2, "max_abs_diff": 0.3, "trend_k": 0.1}

#: builds (a)-(c): name -> (engine, seeds, description)
BUILDS: dict[str, dict[str, Any]] = {
    "a16w8": {"engine": "onnxruntime", "seeds": (1, 2), "weights": "int8 per channel", "activations": "int16",
              "desc": "the step-7b a16w8 build unchanged (seed 0 = 7b `a16_full_minmax`)"},
    "a16w16": {"engine": "onnxruntime", "seeds": (0, 1, 2), "weights": "int16 per tensor", "activations": "int16",
               "desc": "quantize_a16 extended to int16 weights (QInt16, per tensor)"},
    "quark-a8w8": {"engine": "amd-quark", "seeds": (0, 1, 2), "weights": "int8 per tensor", "activations": "int8",
                   "desc": "independent engine, int8 configuration"},
    "quark-a16w16": {"engine": "amd-quark", "seeds": (0, 1, 2), "weights": "int16 per tensor",
                     "activations": "uint16", "desc": "independent engine, 16-bit weight-and-activation configuration"},
}
#: the Quark configurations (``quark.onnx.quantization.config.custom_config.get_default_config`` names, amd-quark
#: 0.13): the int8 and the plain 16-bit weight-and-activation post-training configurations, both MinMax.
QUARK_CONFIGS: dict[str, str] = {"quark-a8w8": "A8W8", "quark-a16w16": "INT16_CNN_DEFAULT"}

#: the step-7b / 7c rows of the ladder table: (label, source, seed, key)
STEP7B_ROWS: tuple[tuple[str, str, int, str], ...] = (
    *(("full int8 (`int8_full`, scope full_int8)", "7b", s, "int8_full_int8_minmax") for s in SEEDS),
    *(("readout-hybrid (`int8_hybrid_readout`, scope hybrid)", "7b", s, "int8_hybrid_minmax") for s in SEEDS),
    *(("head-float (`int8_hybrid`, scope head_float)", "7b", s, "int8_head_float_minmax") for s in SEEDS),
    ("a16w8 (`a16_full_minmax`)", "7b", 0, "a16_full_minmax"),
    ("QAT best (head_float, learnable scales, vs original fp32)", "7c", 0, "head_float_learn"),
)
STEP7B_BYTES_7C = "reports/export/qat/sfan_v3d_s0_qat_head_float_learn_int8.onnx"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rel(p: Path | str) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def md5(p: Path | str) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def _jdefault(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return rel(o)
    raise TypeError(type(o))


def jdump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_jdefault) + "\n", encoding="utf-8")


def jload(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def refuse_if_exists(path: Path, what: str) -> None:
    if Path(path).exists():
        sys.exit(f"{rel(path)} exists: {what} was already done (plan §37.1: run once); refusing to overwrite")


def fp32_7b(seed: int) -> Path:
    """The step-7b fp32 cell of ``seed`` (the plan's file for seed 0; the 7b export-stage file for seeds 1-2)."""
    return PKG / f"sfan_v3d_s{seed}_fp32.onnx" if seed == 0 else EXPORT_7B / f"sfan_v3d_s{seed}" / f"sfan_v3d_s{seed}_fp32.onnx"


def fp32_cell(seed: int) -> Path:
    """The fp32 cell used by every step-17 build of ``seed`` (seed 0: reports/export; seeds 1-2: step17 copy)."""
    return PKG / "sfan_v3d_s0_fp32.onnx" if seed == 0 else OUT / f"sfan_v3d_s{seed}_fp32.onnx"


def build_path(build: str, seed: int) -> Path:
    return OUT / f"sfan_v3d_s{seed}_{build.replace('-', '_')}.onnx"


# ------------------------------------------------------------------------------------------------
# data (the step-7b Data of scripts/07_export_sfan.py)
# ------------------------------------------------------------------------------------------------
class Data:
    """Fold C with the C-contract de-glitch (slew 1 K/step), physical scaling (as the training runs)."""

    def __init__(self) -> None:
        from thermal.data.features import physical_scaling_stats
        from thermal.train.fold_data import DeglitchSpec, load_fold_data

        self.fd = load_fold_data("C", DeglitchSpec("slew", 5, 1.0))
        self.stats = physical_scaling_stats()
        self._cache: dict[int, Any] = {}

    def inp(self, pid: int):
        from thermal.data.packing import prepare_profile

        if pid not in self._cache:
            self._cache[pid] = prepare_profile(self.fd.raw[pid], pid, self.stats)
        return self._cache[pid]


def eval_samples(model, data: Data, ids=GATE_IDS, n: int = 1024, seed: int = 0) -> dict[str, np.ndarray]:
    """The step-7b real check rows (oracle float trajectory of the gate profiles, stratified)."""
    from thermal.export import sfan_export as se
    from thermal.export.quantize import make_calibration_set

    pool = se.cell_input_pool(model, [data.inp(p) for p in ids], "oracle", stride=1)
    cs = make_calibration_set({k: pool[k] for k in se.INPUT_NAMES}, n, key=pool["pm"], top_frac=0.02,
                              top_share=0.25, extremes=True, seed=seed)
    return cs.arrays


def calib_7b(seed: int) -> dict[str, np.ndarray]:
    """The step-7b calibration set of ``seed`` (the arrays of ``calib.npz`` without the pool indices)."""
    z = np.load(EXPORT_7B / f"sfan_v3d_s{seed}" / "calib.npz")
    return {k: z[k] for k in ("phi", "state_tokens")}


# ------------------------------------------------------------------------------------------------
# the independent engine (AMD Quark), behind a subprocess boundary
# ------------------------------------------------------------------------------------------------
QUARK_DRIVER = r'''"""Step-17 Quark driver (written by scripts/17_quant_ladder.py; runs ONLY in the Quark virtual environment)."""
import argparse
import importlib.metadata as md
import json
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--info", required=True)
    a = ap.parse_args()
    import onnx
    import onnxruntime
    from onnxruntime.quantization import CalibrationDataReader
    from quark.onnx import ModelQuantizer
    from quark.onnx.quantization.config.config import Config
    from quark.onnx.quantization.config.custom_config import get_default_config

    names = [i.name for i in onnx.load(a.fp32).graph.input]
    z = np.load(a.calib)
    rows = [{k: z[k][i:i + 1].astype(np.float32) for k in names} for i in range(len(z[names[0]]))]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(rows)

        def get_next(self):
            return next(self.it, None)

        def rewind(self):
            self.it = iter(rows)

    cfg = get_default_config(a.config)
    ModelQuantizer(Config(global_quant_config=cfg)).quantize_model(a.fp32, a.out, Reader())
    info = {"amd_quark": md.version("amd-quark"), "config_name": a.config, "config": repr(cfg),
            "onnxruntime": onnxruntime.__version__, "onnx": onnx.__version__, "numpy": np.__version__,
            "torch": md.version("torch"), "python": sys.version.split()[0], "n_calib": len(rows), "inputs": names}
    with open(a.info, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)


if __name__ == "__main__":
    main()
'''


def quark_guard(quark_python: Path) -> None:
    """The import guard: Quark runs only in its own interpreter, never in the project's."""
    qp = Path(quark_python).absolute()
    if not qp.is_file():
        raise FileNotFoundError(f"--quark-python {qp} does not exist")
    venv = qp.parent.parent                                  # <venv>/bin/python (not resolved: venvs symlink the base)
    if not (venv / "pyvenv.cfg").is_file():
        raise ValueError(f"--quark-python {qp} is not the interpreter of a virtual environment")
    if venv.resolve() == Path(sys.prefix).resolve():
        raise ValueError("--quark-python must be the interpreter of a separate virtual environment, not the project's")
    if venv.resolve() == REPO_ROOT or REPO_ROOT in venv.resolve().parents:
        raise ValueError("the Quark virtual environment must live outside the repository")


def run_quark(build: str, seed: int, quark_python: Path, workdir: Path, dest: Path) -> dict:
    """One Quark build: calibration rows -> npz, driver subprocess, copy of the output into ``dest``."""
    quark_guard(quark_python)
    workdir.mkdir(parents=True, exist_ok=True)
    driver = workdir / "quark_driver.py"
    driver.write_text(QUARK_DRIVER, encoding="utf-8")
    calib = workdir / f"calib_s{seed}.npz"
    np.savez(calib, **calib_7b(seed))
    tmp_out, info = workdir / f"{dest.stem}.onnx", workdir / f"{dest.stem}_info.json"
    env = dict(os.environ)
    env["PATH"] = f"{Path(quark_python).parent}{os.pathsep}{env.get('PATH', '')}"     # ninja for the custom-op JIT
    env["TORCH_EXTENSIONS_DIR"] = str(workdir / "torch_ext")
    for k in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(k, None)
    cmd = [str(quark_python), "-I", str(driver), "--config", QUARK_CONFIGS[build], "--fp32", str(fp32_cell(seed)),
           "--calib", str(calib), "--out", str(tmp_out), "--info", str(info)]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(workdir), env=env, capture_output=True, text=True)
    (workdir / f"{dest.stem}_log.txt").write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
    if p.returncode != 0 or not tmp_out.exists():
        raise RuntimeError(f"Quark {build} s{seed} failed (rc {p.returncode}): {p.stderr[-2000:]}")
    shutil.copyfile(tmp_out, dest)
    return {**jload(info), "wall_s": time.perf_counter() - t0, "log": str(workdir / f"{dest.stem}_log.txt")}


# ------------------------------------------------------------------------------------------------
# stage: build
# ------------------------------------------------------------------------------------------------
def weight_lsb_error(fp32: Path, qpath: Path) -> dict[str, float | None]:
    """Per Gemm of the quantised file: max |DQ(W_q) - W_fp32| in units of the weight scale (0.5 = rounding only;
    more = the weights were transformed, e.g. by cross-layer equalisation). None if the node or its DQ is missing."""
    from thermal.export.onnx_utils import initializers, load

    mf, mq = load(fp32), load(qpath)
    fi, qi = initializers(mf), initializers(mq)
    fw = {n.name: fi.get(n.input[1]) for n in mf.graph.node if n.op_type == "Gemm"}
    prod = {o: n for n in mq.graph.node for o in n.output}
    out: dict[str, float | None] = {}
    for n in mq.graph.node:
        if n.op_type != "Gemm":
            continue
        dq, w = prod.get(n.input[1]), fw.get(n.name)
        if dq is None or dq.op_type != "DequantizeLinear" or w is None or dq.input[0] not in qi:
            out[n.name] = None
            continue
        q, sc = qi[dq.input[0]].astype(np.float64), qi[dq.input[1]].astype(np.float64)
        zp = qi[dq.input[2]].astype(np.float64) if len(dq.input) > 2 and dq.input[2] in qi else np.zeros_like(sc)
        if sc.size > 1:
            ax = next((int(a.i) for a in dq.attribute if a.name == "axis"), 1) % q.ndim
            shape = [1] * q.ndim
            shape[ax] = sc.size
            sc, zp = sc.reshape(shape), zp.reshape(shape)
        wdq = (q - zp) * sc
        out[n.name] = float((np.abs(wdq - w.astype(np.float64)) / sc).max()) if wdq.shape == w.shape else None
    return out


def describe_build(path: Path, fp32: Path, ev: Mapping[str, np.ndarray]) -> dict:
    """Op histogram, Q/DQ table summary, weight-range use and per-output error on the 7b held-out rows."""
    from thermal.export import sfan_export as se
    from thermal.export.quantize import A16_ZP_DTYPES, degenerate_scales, qdq_table, weight_range_use
    from thermal.export.verify_stateful_ort import compare_float_int8

    rows = qdq_table(path, zp_dtypes=A16_ZP_DTYPES)
    summ = se.qdq_summary(path)
    import collections

    kinds = collections.Counter(f"{r['role']}:{r['zero_point_dtype']}:{r['mode']}" for r in rows)
    zps = {r["role"]: [] for r in rows}
    from thermal.export.onnx_utils import initializers, load

    inits = initializers(load(path))
    nodes = {n.name: n for n in load(path).graph.node}
    for r in rows:
        n = nodes[r["node"]]
        if len(n.input) > 2 and n.input[2] in inits:
            zps[r["role"]].append(int(np.abs(inits[n.input[2]]).max()))
    cmp_ = compare_float_int8(fp32, path, ev, info_mode=None)
    return {
        "onnx": path, "bytes": path.stat().st_size, "md5": md5(path), "ops": summ["ops"], "n_q": summ["n_q"],
        "n_dq": summ["n_dq"], "float_nodes": summ["float_nodes"],
        "domains": sorted({n.domain or "ai.onnx" for n in load(path).graph.node}),
        "qdq_kinds": dict(sorted(kinds.items())), "qdq_problems": [f"{r['node']}: {r['status']}" for r in rows
                                                                   if r["status"] != "ok"],
        "max_abs_zero_point": {k: (max(v) if v else None) for k, v in zps.items()},
        "degenerate_scales": degenerate_scales(path),
        "weight_range_use": weight_range_use(path),
        "weight_lsb_error_vs_fp32": weight_lsb_error(fp32, path),
        "compare_eval_rows": {k: {kk: v[kk] for kk in ("max_abs", "mean_abs", "cos")} for k, v in cmp_["outputs"].items()},
        "sqnr_db": se.output_sqnr(fp32, path, ev),
    }


def stage_build(quark_python: Path | None, quark_workdir: Path | None, dry_run: bool = False) -> dict | None:
    from thermal.export.quantize import format_qdq_table, preprocess_fp32, qdq_table, A16_ZP_DTYPES, quantize_qdq_a16

    plan = []
    for seed in SEEDS:
        plan.append(f"s{seed}: fp32 {rel(fp32_7b(seed))} (re-export md5 check) -> {rel(fp32_cell(seed))}; calib "
                    f"{rel(EXPORT_7B / f'sfan_v3d_s{seed}' / 'calib.npz')}; overrides of quant.json")
        for b, spec in BUILDS.items():
            if seed in spec["seeds"]:
                plan.append(f"   {b:13s} -> {rel(build_path(b, seed))}"
                            + ("" if spec["engine"] == "onnxruntime" or quark_python else "  [skipped: no --quark-python]"))
    if dry_run:
        print("build (dry run): writes " + rel(OUT) + "/ and " + rel(BUILD_JSON))
        print("\n".join(plan))
        missing = [rel(p) for s in SEEDS for p in (fp32_7b(s), EXPORT_7B / f"sfan_v3d_s{s}" / "calib.npz",
                                                    EXPORT_7B / f"sfan_v3d_s{s}" / "quant.json",
                                                    EXPORT_7B / f"sfan_v3d_s{s}" / "replay_fp32.npz",
                                                    RUNS / DENSE_RUN.format(seed=s) / "model.pt") if not p.exists()]
        print("missing inputs: " + (", ".join(missing) if missing else "none"))
        if quark_python:
            quark_guard(quark_python)
            print(f"quark: {quark_python} (configs {QUARK_CONFIGS}), workdir {quark_workdir}")
        return None
    refuse_if_exists(BUILD_JSON, "the build")
    if quark_python and not quark_workdir:
        sys.exit("--quark-python needs --quark-workdir (a scratch directory outside the repository)")
    import onnx
    import onnxruntime
    import torch

    from thermal.export import sfan_export as se

    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    data = Data()
    t_all = time.perf_counter()
    quark_failures: list[str] = []
    quark_info: dict[str, str] = {}
    res: dict[str, Any] = {
        "plan": "§37.1", "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "versions": {"onnxruntime": onnxruntime.__version__, "onnx": onnx.__version__, "numpy": np.__version__,
                     "torch": torch.__version__, "python": sys.version.split()[0]},
        "seeds": {}, "builds": {b: {} for b in BUILDS}, "quark": {"status": "not run (no --quark-python)"},
    }
    for seed in SEEDS:
        d7 = EXPORT_7B / f"sfan_v3d_s{seed}"
        model = se.load_sfan(RUNS / DENSE_RUN.format(seed=seed))
        # fp32 cell: re-export with the 7b recipe and the 7b check rows; must equal the 7b file byte for byte
        with tempfile.TemporaryDirectory() as td:
            re_path = Path(td) / f"sfan_v3d_s{seed}_fp32.onnx"
            ex = se.export_sfan_cell(model, re_path, check_samples=eval_samples(model, data, n=512))
            same = md5(re_path) == md5(fp32_7b(seed))
            if not same:
                sys.exit(f"s{seed}: re-exported fp32 cell differs from {rel(fp32_7b(seed))}; stopping")
            if seed != 0:
                shutil.copyfile(re_path, fp32_cell(seed))
                shutil.copyfile(fp32_7b(seed).with_suffix(".meta.json"), OUT / f"sfan_v3d_s{seed}_fp32.meta.json")
        fp32 = fp32_cell(seed)
        pre = preprocess_fp32(fp32, OUT / f"sfan_v3d_s{seed}_fp32_pre.onnx")
        pre_7b = d7 / f"sfan_v3d_s{seed}_int8_full_int8_minmax_fp32_pre.onnx"
        quant7 = jload(d7 / "quant.json")
        calib = calib_7b(seed)
        ev = {k: v for k, v in np.load(d7 / "eval_samples.npz").items()}
        res["seeds"][str(seed)] = {
            "run": DENSE_RUN.format(seed=seed), "fp32": fp32, "fp32_bytes": fp32.stat().st_size, "fp32_md5": md5(fp32),
            "fp32_7b": fp32_7b(seed), "reexport_md5_equal_7b": same, "reexport_ort_vs_torch": ex.max_abs,
            "fp32_pre": pre.path, "fp32_pre_md5_equal_7b": md5(pre.path) == md5(pre_7b), "preprocess": pre.note,
            "params": model.param_counts(),
            "calibration": {"file": d7 / "calib.npz", "rows": int(len(calib["phi"])),
                            "strata": quant7["calibration"]["strata"], "method": "MinMax",
                            "overrides": quant7["overrides"]},
            "eval_rows": {"file": d7 / "eval_samples.npz", "rows": int(len(ev["phi"]))},
        }
        if not res["seeds"][str(seed)]["fp32_pre_md5_equal_7b"]:
            sys.exit(f"s{seed}: preprocessed graph differs from the 7b {rel(pre_7b)}; stopping")
        log(f"s{seed}: fp32 re-export == 7b ({same}), fp32_pre == 7b, calib {len(calib['phi'])} rows")
        for b in ("a16w8", "a16w16"):
            if seed not in BUILDS[b]["seeds"]:
                continue
            out = build_path(b, seed)
            t0 = time.perf_counter()
            q = quantize_qdq_a16(pre.path, calib, out, b, tensor_quant_overrides=quant7["overrides"])
            (OUT / f"{out.stem}_qdq_table.txt").write_text(format_qdq_table(q.qdq_rows) + "\n", encoding="utf-8")
            info = describe_build(out, fp32, ev)
            info.update({"settings": {k: v for k, v in q.settings.items() if k != "op_types_to_quantize"},
                         "build_s": time.perf_counter() - t0})
            if b == "a16w8":
                f7 = d7 / f"sfan_v3d_s{seed}_a16_full_minmax.onnx"
                info["md5_equal_7b_a16_full_minmax"] = md5(out) == md5(f7)
                info["file_7b"] = f7
                if not info["md5_equal_7b_a16_full_minmax"]:
                    sys.exit(f"s{seed}: a16w8 differs from the 7b build {rel(f7)}; stopping")
            res["builds"][b][str(seed)] = info
            log(f"s{seed} {b}: {info['bytes']} B, Q/DQ {info['qdq_kinds']}, problems {len(info['qdq_problems'])}, "
                + ", ".join(f"{k} {v['max_abs']:.2e}" for k, v in info["compare_eval_rows"].items()))
        if quark_python:
            for b in ("quark-a8w8", "quark-a16w16"):
                out = build_path(b, seed)
                try:
                    qi = run_quark(b, seed, Path(quark_python), Path(quark_workdir), out)
                except Exception as e:                                          # noqa: BLE001 - recorded
                    quark_failures.append(f"{b} s{seed}: {type(e).__name__}: {e}")
                    log(f"s{seed} {b}: FAILED {e}")
                    continue
                rows = qdq_table(out, zp_dtypes=A16_ZP_DTYPES)
                (OUT / f"{out.stem}_qdq_table.txt").write_text(format_qdq_table(rows) + "\n", encoding="utf-8")
                info = describe_build(out, fp32, ev)
                info["quark"] = qi
                res["builds"][b][str(seed)] = info
                quark_info[QUARK_CONFIGS[b]] = qi["config"]
                res["quark"] = {"status": "ok", "python": str(quark_python), "workdir": str(quark_workdir),
                                "configs": QUARK_CONFIGS, "amd_quark": qi["amd_quark"],
                                "onnxruntime": qi["onnxruntime"], "onnx": qi["onnx"], "torch": qi["torch"],
                                "python_version": qi["python"], "config_repr": {}}
                log(f"s{seed} {b} ({QUARK_CONFIGS[b]}): {info['bytes']} B, Q/DQ {info['qdq_kinds']}, "
                    + ", ".join(f"{k} {v['max_abs']:.2e}" for k, v in info["compare_eval_rows"].items()))
    if quark_python:
        if quark_failures:
            res["quark"] = {**res["quark"], "status": "failed" if not quark_info else "partial",
                            "failures": quark_failures}
        if quark_info:
            res["quark"]["config_repr"] = quark_info
    res["wall_s"] = time.perf_counter() - t_all
    jdump(res, BUILD_JSON)
    log(f"build done in {res['wall_s']:.0f} s -> {rel(BUILD_JSON)}")
    return res


# ------------------------------------------------------------------------------------------------
# stage: gate
# ------------------------------------------------------------------------------------------------
def summarize(sub: Sequence[Mapping[str, Any]]) -> dict:
    """The step-7b gate summary of one build and seed (14 rows)."""
    from thermal.export.sfan_export import growth_ok

    worst = max(sub, key=lambda r: r["max_abs_diff"])
    return {"pass": all(r["pass"] for r in sub),
            "pass_d_linf": all(r["pass_d_linf"] for r in sub),
            "pass_diff": all(r["pass_diff"] for r in sub),
            "pass_trend": all(r["pass_trend"] for r in sub),
            "pass_growth": all(growth_ok(r) for r in sub),
            "pass_with_growth": all(r["pass_d_linf"] and r["pass_diff"] and growth_ok(r) for r in sub),
            "n_rows": len(sub),
            "worst_d_linf": max(r["d_linf"] for r in sub),
            "worst_max_abs_diff": max(r["max_abs_diff"] for r in sub),
            "worst_trend_k": max(abs(r["trend_k"]) for r in sub),
            "worst_rows_max_abs_diff": np.max([r["max_abs_diff_rows"] for r in sub], axis=0).tolist(),
            "mean_abs_diff": float(np.mean([r["mean_abs_diff"] for r in sub])),
            "worst_profile": f"{worst['pid']}/{worst['init']}"}


def stage_gate(dry_run: bool = False) -> dict | None:
    if not BUILD_JSON.exists():
        sys.exit(f"{rel(BUILD_JSON)} missing: run the build stage first")
    built = jload(BUILD_JSON)
    todo = [(b, int(s)) for b in BUILDS for s in sorted(built["builds"].get(b, {}))]
    if dry_run:
        print(f"gate (dry run): {len(todo)} build x seed, {len(todo) * len(GATE_IDS) * len(INITS)} replays "
              f"(+ {len(SEEDS) * len(GATE_IDS) * len(INITS)} fp32 reference replays); writes {rel(GATE_JSON)}"
              + (" -- EXISTS, would refuse" if GATE_JSON.exists() else ""))
        for b, s in todo:
            print(f"   {b:13s} s{s}: {built['builds'][b][str(s)]['onnx']}")
        return None
    refuse_if_exists(GATE_JSON, "the gate read")
    import torch

    from thermal.export import sfan_export as se

    torch.set_num_threads(2)
    data = Data()
    t_all = time.perf_counter()
    rows: list[dict] = []
    ref_check: dict[str, dict] = {}
    for seed in SEEDS:
        d7 = EXPORT_7B / f"sfan_v3d_s{seed}"
        model = se.load_sfan(RUNS / DENSE_RUN.format(seed=seed))
        ref = se.M55Reference(se.m55_constants(model), np.float64)
        fp32_preds = dict(np.load(d7 / "replay_fp32.npz"))
        # the stored 7b fp32 replay is the reference; replaying the fp32 cell here must reproduce it
        dev = []
        for pid in GATE_IDS:
            inp = data.inp(pid)
            for init in INITS:
                y0 = inp.y[0] if init == "oracle" else None
                r = se.replay_profile(fp32_cell(seed), ref, inp.phi, inp.temps, init, y0)
                dev.append(float(np.abs(r.records["y"] - fp32_preds[f"{pid}_{init}_fp32"]).max()))
        ref_check[str(seed)] = {"max_abs_vs_stored_7b_replay": max(dev), "n_replays": len(dev)}
        log(f"s{seed}: fp32 replay vs the stored 7b reference: max |dy| {max(dev):.2e} K over {len(dev)} replays")
        for b, s in todo:
            if s != seed:
                continue
            onnx_path = REPO_ROOT / built["builds"][b][str(s)]["onnx"]
            t0 = time.perf_counter()
            for pid in GATE_IDS:
                inp = data.inp(pid)
                for init in INITS:
                    y0 = inp.y[0] if init == "oracle" else None
                    r = se.replay_profile(onnx_path, ref, inp.phi, inp.temps, init, y0)
                    yq = r.records["y"]
                    g = se.gate_metrics(inp.y[:, 0], fp32_preds[f"{pid}_{init}_fp32"], yq)
                    g["margin_max_abs_diff"] = float(np.abs(r.records["margin"]
                                                            - fp32_preds[f"{pid}_{init}_margin"]).max())
                    g["finite"] = bool(np.isfinite(yq).all())
                    rows.append({"build": b, "seed": seed, "pid": pid, "init": init, **g})
            sub = [r for r in rows if r["build"] == b and r["seed"] == seed]
            sm = summarize(sub)
            log(f"s{seed} gate {b}: pass {sm['pass']}; worst dLinf {sm['worst_d_linf']:.3f} K, worst |dy| "
                f"{sm['worst_max_abs_diff']:.3f} K, worst trend {sm['worst_trend_k']:.3f} K, growth "
                f"{'ok' if sm['pass_growth'] else 'x'} ({time.perf_counter() - t0:.0f} s)")
    summary = {b: {str(s): summarize([r for r in rows if r["build"] == b and r["seed"] == s])
                   for s in sorted({r["seed"] for r in rows if r["build"] == b})}
               for b in BUILDS if any(r["build"] == b for r in rows)}
    out = {"plan": "§37.1", "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "protocol": {
        "profiles": list(GATE_IDS), "inits": list(INITS), "ort_mode": se.REFERENCE_MODE, "m55": "float64",
        "reference": "models/export/sfan_v3d_s{seed}/replay_fp32.npz (step 7b, fp32 cell + fp64 M55 update)",
        "limits": LIMITS, "pass": "all three criteria on every profile and init of every seed"},
        "fp32_reference_check": ref_check, "rows": rows, "summary": summary,
        "wall_s": time.perf_counter() - t_all}
    jdump(out, GATE_JSON)
    log(f"gate done in {out['wall_s']:.0f} s -> {rel(GATE_JSON)}")
    return out


# ------------------------------------------------------------------------------------------------
# stage: render
# ------------------------------------------------------------------------------------------------
CRIT = (("pass_d_linf", "ΔL∞"), ("pass_diff", "‖Δŷ‖"), ("pass_trend", "trend"))


def verdict(sm: Mapping[str, Any]) -> str:
    """'PASS' or 'fail (<failing criteria>)' of one gate summary (the three pre-registered criteria)."""
    if sm["pass"]:
        return "PASS"
    return "fail (" + ", ".join(lbl for k, lbl in CRIT if not sm[k]) + ")"


def build_verdict(per_seed: Mapping[str, Mapping[str, Any]]) -> dict:
    """Pass of a build = all three criteria on every profile of every seed."""
    seeds = sorted(per_seed)
    return {"seeds": seeds, "pass": bool(seeds) and all(per_seed[s]["pass"] for s in seeds),
            "worst_d_linf": max(per_seed[s]["worst_d_linf"] for s in seeds),
            "worst_max_abs_diff": max(per_seed[s]["worst_max_abs_diff"] for s in seeds),
            "worst_trend_k": max(per_seed[s]["worst_trend_k"] for s in seeds),
            "growth_ok_all": all(per_seed[s]["pass_growth"] for s in seeds),
            "failing": [lbl for k, lbl in CRIT if any(not per_seed[s][k] for s in seeds)]}


ROW_KEYS = ("pass", "pass_d_linf", "pass_diff", "pass_trend", "pass_growth", "worst_d_linf", "worst_max_abs_diff",
            "worst_trend_k", "worst_rows_max_abs_diff", "mean_abs_diff")


def old_rows(step7b: Mapping[str, Any], step7c: Mapping[str, Any]) -> list[dict]:
    """The step-7b / 7c rows of the ladder, read from their result JSONs (not recomputed)."""
    out = []
    for label, src, seed, key in STEP7B_ROWS:
        if src == "7b":
            s7 = step7b[f"s{seed}"]
            sm = s7["gate"]["summary"][key]
            nbytes = s7["quant"]["variants"][key]["bytes"]
            cite = f"step 7b §7 (`reports/export/step7b_results.json` s{seed}.gate.summary.{key})"
            build = {"int8_full_int8_minmax": "int8 full", "int8_hybrid_minmax": "int8 readout-hybrid",
                     "int8_head_float_minmax": "int8 head-float", "a16_full_minmax": "a16w8"}[key]
            wa = {"a16_full_minmax": ("int8 per channel", "int16")}.get(key, ("int8 per channel", "int8"))
        else:
            sm = step7c["tags"][key]["gate"]["summary"]["vs_orig"]
            nbytes = step7c["files"].get(STEP7B_BYTES_7C)
            cite = f"step 7c §6 (`reports/export/qat/step7c_results.json` tags.{key}.gate.summary.vs_orig)"
            build, wa = "int8 head-float QAT", ("int8 per channel", "int8 (head float)")
        out.append({"label": label, "build": build, "engine": "onnxruntime", "source": src, "seed": seed,
                    "weights": wa[0], "activations": wa[1], "bytes": nbytes, "cite": cite,
                    **{k: sm[k] for k in ROW_KEYS}, "verdict": verdict(sm)})
    return out


def new_rows(built: Mapping[str, Any], gate: Mapping[str, Any]) -> list[dict]:
    out = []
    for b, spec in BUILDS.items():
        for s, sm in sorted(gate["summary"].get(b, {}).items()):
            bi = built["builds"][b][s]
            label = b if spec["engine"] == "onnxruntime" else f"{b} (Quark `{QUARK_CONFIGS[b]}`)"
            out.append({"label": label, "build": b, "engine": spec["engine"], "source": "17", "seed": int(s),
                        "weights": spec["weights"], "activations": spec["activations"], "bytes": bi["bytes"],
                        "cite": f"`{rel(GATE_JSON)}` summary.{b}.{s}", **{k: sm[k] for k in ROW_KEYS},
                        "worst_profile": sm.get("worst_profile"), "verdict": verdict(sm)})
    return out


def ladder(built: Mapping[str, Any], gate: Mapping[str, Any], step7b: Mapping[str, Any],
           step7c: Mapping[str, Any]) -> dict:
    """Everything the report states: the rows (old then new), the per-build verdicts across seeds, the decision."""
    old, new = old_rows(step7b, step7c), new_rows(built, gate)
    per_build: dict[str, dict] = {}
    # a16w8 across seeds 0-2: seed 0 from 7b, seeds 1-2 new
    a16 = {"0": step7b["s0"]["gate"]["summary"]["a16_full_minmax"], **gate["summary"].get("a16w8", {})}
    per_build["a16w8"] = build_verdict(a16)
    for b in ("a16w16", "quark-a8w8", "quark-a16w16"):
        if gate["summary"].get(b):
            per_build[b] = build_verdict(gate["summary"][b])
    for key, name in (("int8_full_int8_minmax", "int8 full"), ("int8_hybrid_minmax", "int8 readout-hybrid"),
                      ("int8_head_float_minmax", "int8 head-float")):
        per_build[name] = build_verdict({str(s): step7b[f"s{s}"]["gate"]["summary"][key] for s in SEEDS})
    w16 = per_build.get("a16w16")
    if w16 is None:
        decision = "a16w16 not gated"
    elif w16["pass"]:
        decision = ("a16w16 passes the gate on every profile of every seed: a documented alternative, with the "
                    "analyzer's figures (plan §37.1 d) beside it when they exist; the deployed build stays m55_fp32")
    else:
        decision = ("a16w16 fails the gate (" + ", ".join(w16["failing"]) + "): the ladder closes (int8 PTQ, int8 "
                    "QAT, a16w8, a16w16, the independent engine); the deployed build stays m55_fp32")
    params = {s: built["seeds"][s]["params"]["total"] for s in built["seeds"]}
    return {"rows": old + new, "per_build": per_build, "decision": decision, "params": params}


def per_profile(gate: Mapping[str, Any]) -> dict[str, dict[str, dict[str, dict]]]:
    """The gate rows of the new builds by build, seed and profile/init (pm criteria only; no prediction)."""
    out: dict[str, dict[str, dict[str, dict]]] = {}
    for r in gate.get("rows", []):
        out.setdefault(r["build"], {}).setdefault(str(r["seed"]), {})[f"{r['pid']}/{r['init']}"] = {
            k: r[k] for k in ("d_linf", "max_abs_diff", "trend_k", "mean_first_h", "mean_last_h", "pass")}
    return out


def _f(x: float | None, nd: int = 3) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def _ok(b: bool) -> str:
    return "ok" if b else "x"


def md_ladder_row(r: Mapping[str, Any]) -> str:
    """One line of the §1 ladder table."""
    sw = "/".join(f"{v:.2f}" for v in r["worst_rows_max_abs_diff"][1:4])
    return (f"| {r['label']} | {r['engine']} | {r['weights']} / {r['activations']} | {r['seed']} | {r['source']} | "
            f"{_f(r['worst_d_linf'])} | {_f(r['worst_max_abs_diff'])} | {_f(r['worst_trend_k'])} | "
            f"{_ok(r['pass_d_linf'])} | {_ok(r['pass_diff'])} | {_ok(r['pass_trend'])} | {_ok(r['pass_growth'])} | "
            f"**{r['verdict']}** | {sw} | {_f(r['mean_abs_diff'])} | "
            + (f"{r['bytes']:,}" if r["bytes"] else "–") + " |")


def render_md(built: Mapping[str, Any], gate: Mapping[str, Any], lad: Mapping[str, Any]) -> str:
    L: list[str] = []
    q = built.get("quark", {})
    p = sorted(set(lad["params"].values()))
    L += ["# Step 17.1 -- the quantization ladder completed: a16w8 across seeds, a16w16, an independent engine",
          "",
          f"Plan: `docs/PLAN_rotor_temperature_stm32n6.md` §37.1 (pre-registered). Built "
          f"{built['created']}, gated {gate['created']}, rendered {time.strftime('%Y-%m-%d %H:%M:%S %Z')} by "
          "`scripts/17_quant_ladder.py`. Model: SFAN v3d, fold C, seeds 0–2 (`reports/runs/"
          "sfan__v3-dense__C__oracle__dg-slew1__s{0,1,2}`), "
          + ", ".join(f"{x:,}" for x in p) + " parameters (loss net 325, schedule 32, head 765 in the cell; "
          "dynamics 233 on the M55). Machine-readable: `reports/step17_quant_ladder.json`; build and gate records "
          "`reports/export/step17/{build,gate}.json`.",
          "",
          "**Gate (plan §7, step 7b §7, unchanged).** Per build and seed, 14 stateful replays (fold-C test G {16, 20, "
          "48, 53, 60} + 58 + 71, lsq (oracle) and cold init): the quantised cell in ORT `ORT_DISABLE_ALL` with the "
          "numpy fp64 M55 update against the step-7b fp32 replay with the same update. Per profile on pm: ΔL∞ ≤ 0.2 K, "
          "‖ŷ_q − ŷ_fp32‖∞ ≤ 0.3 K, |OLS trend × duration| ≤ 0.1 K; growth (|mean last hour| ≤ |mean first hour| + "
          "0.1 K) beside, not part of the verdict. A build passes when all three hold on every profile of every seed.",
          "",
          f"**Decision (fixed in §37.1).** {lad['decision']}.",
          "",
          "## 1. The ladder (one table)",
          "",
          "Rows marked 7b / 7c are read from `reports/export/step7b_results.json` and "
          "`reports/export/qat/step7c_results.json` (cited, not recomputed); rows marked 17 are new. Worst values "
          "over the 14 replays of the seed, in K. Bytes = the quantised ONNX file (fp32 cell: 8,047 B).",
          "",
          "| build | engine | weights / activations | seed | src | worst ΔL∞ | worst ‖Δŷ_pm‖∞ | worst trend | ΔL∞ | ‖Δŷ‖ | "
          "trend | growth | **gate** | worst ‖Δŷ‖ sw/st/sy | mean \\|Δŷ_pm\\| | bytes |",
          "|---|---|---|---|---|---:|---:|---:|---|---|---|---|---|---|---:|---:|"]
    for r in lad["rows"]:
        L.append(md_ladder_row(r))
    L += ["| limits | | | | | ≤ 0.2 | ≤ 0.3 | ≤ 0.1 | | | | | | | | |", "",
          "Sources of the old rows: " + "; ".join(sorted({f"{r['source']}: {r['cite'].split(' (')[0]}"
                                                          for r in lad["rows"] if r["source"] != "17"})) + ".",
          "", "## 2. Verdict per build across seeds", "",
          "| build | seeds | worst ΔL∞ | worst ‖Δŷ_pm‖∞ | worst trend | growth on every seed | failing criteria | **verdict** |",
          "|---|---|---:|---:|---:|---|---|---|"]
    for name, v in lad["per_build"].items():
        L.append(f"| {name} | {', '.join(v['seeds'])} | {_f(v['worst_d_linf'])} | {_f(v['worst_max_abs_diff'])} | "
                 f"{_f(v['worst_trend_k'])} | {_ok(v['growth_ok_all'])} | {', '.join(v['failing']) or '–'} | "
                 f"**{'PASS' if v['pass'] else 'fail'}** |")
    L += ["", "a16w8 across seeds: seed 0 is the step-7b row (not rebuilt), seeds 1–2 are new.", ""]
    pp = per_profile(gate)
    if pp:
        L += ["**Per profile, new builds** (‖Δŷ_pm‖∞ in K, oracle (lsq) / cold; * = a criterion failed on that "
              "replay):", "",
              "| build | seed | " + " | ".join(str(p) for p in GATE_IDS) + " |",
              "|---|---|" + "---|" * len(GATE_IDS)]
        for b in BUILDS:
            for sd, rr in sorted(pp.get(b, {}).items()):
                cells = []
                for pid in GATE_IDS:
                    o, c = rr.get(f"{pid}/oracle"), rr.get(f"{pid}/cold")
                    cells.append(" / ".join("–" if x is None else f"{x['max_abs_diff']:.3f}" + ("" if x["pass"] else "*")
                                            for x in (o, c)))
                L.append(f"| {b} | {sd} | " + " | ".join(cells) + " |")
        L += ["", "For reference (not re-measured here): step 7b §5 found, on seed 0, the state tokens outside the "
              "calibrated range on 158 steps of profile 53 under oracle (lsq) init (the first 79 s after the +32 K warm "
              "start), none under cold init. The token range of every build here comes from the same calibration rows "
              "(the ORT builds through the 7b overrides, Quark from the rows, whose extremes stratum holds the pool "
              "minimum and maximum).", ""]
    L += ["## 3. The builds", ""]
    s0 = built["seeds"]["0"]
    cal = s0["calibration"]
    L += [f"* **fp32 cells.** Seed 0: `{s0['fp32']}`. `reports/export/` carries seed 0 only, so seeds 1–2 were "
          "re-exported with the step-7b recipe (`sfan_export.export_sfan_cell`, the 512 real check rows of 7b) into "
          "`reports/export/step17/`; every re-export (seeds 0–2) is byte-identical to the step-7b file: "
          + ", ".join(f"s{s} {'yes' if v['reexport_md5_equal_7b'] else 'NO'}" for s, v in built["seeds"].items())
          + ". The preprocessed graphs (`quant_pre_process`) equal the step-7b `*_fp32_pre.onnx`: "
          + ", ".join(f"s{s} {'yes' if v['fp32_pre_md5_equal_7b'] else 'NO'}" for s, v in built["seeds"].items())
          + ".",
          f"* **Calibration.** The step-7b set unchanged, per seed `models/export/sfan_v3d_s{{seed}}/calib.npz`: "
          f"{cal['rows']:,} real rows of the fold-C training pool (oracle stride 1 + cold stride 4; seed 0 strata "
          f"{cal['strata']}), MinMax, the input ranges of 7b `quant.json` as `TensorQuantOverrides` (φ [−1, 1], tokens "
          "= pool range). The 1,024 rows of the gate profiles (`eval_samples.npz`) are 7b's held-out check rows, used "
          "here only for the per-output comparison below.",
          "* **a16w8, seeds 1–2.** `thermal.export.quantize.quantize_qdq_a16(..., 'a16w8')` = the step-7b "
          "`quantize_a16` recipe (QDQ, activations QInt16 asymmetric, weights QInt8 symmetric per channel, int32 "
          "biases, ORT op list + Tanh, MinMax). Byte-identical to the 7b files (built in 7b's quant stage, never "
          "gated): " + ", ".join(f"s{s} {'yes' if v.get('md5_equal_7b_a16_full_minmax') else 'NO'}"
                                  for s, v in built["builds"]["a16w8"].items()) + ".",
          "* **a16w16, seeds 0–2.** The same call with `'a16w16'`: weights QInt16 symmetric **per tensor** (zero point "
          "0), everything else unchanged (activations QInt16 asymmetric as in a16w8, int32 biases). Weight scales "
          "widened by onnxruntime's int32-bias adjustment (a non-zero weight tensor not reaching ±qmax): "
          + (", ".join(f"{b} s{s} {w['tensor']} ({w['min_channel_use']:.4f})" for b in BUILDS
                       for s, v in built["builds"].get(b, {}).items() for w in v["weight_range_use"] if w["widened"])
             or "none in any build") + "; all-zero weight tensors (scale 1): "
          + (", ".join(sorted({w["tensor"] for b in BUILDS for v in built["builds"].get(b, {}).values()
                               for w in v["weight_range_use"] if w["all_zero"]})) or "none")
          + " (the untrained margin row, μ ≡ 0.5, as in every 7b file).",
          "", "| build | seed | bytes | Q/DQ (role:zero-point dtype:mode) | max \\|zp\\| weight / activation | "
          "max \\|ΔP\\| | max \\|Δg\\| | max \\|Δρ\\| | SQNR P / g / ρ [dB] |",
          "|---|---|---:|---|---|---:|---:|---:|---|"]
    for b in BUILDS:
        for s, v in sorted(built["builds"].get(b, {}).items()):
            c = v["compare_eval_rows"]
            zp = v["max_abs_zero_point"]
            L.append(f"| {b} | {s} | {v['bytes']:,} | {', '.join(f'{k} ×{n}' for k, n in v['qdq_kinds'].items())} | "
                     f"{zp.get('weight')} / {zp.get('activation')} | {c['P']['max_abs']:.2e} | {c['g']['max_abs']:.2e} | "
                     f"{c['rho']['max_abs']:.2e} | " + " / ".join(f"{v['sqnr_db'][k]:.1f}" for k in ("P", "g", "rho"))
                     + " |")
    probs = [f"{b} s{s}: {x}" for b in BUILDS for s, v in built["builds"].get(b, {}).items() for x in v["qdq_problems"]]
    wl = [x for b in BUILDS for v in built["builds"].get(b, {}).values()
          for x in v["weight_lsb_error_vs_fp32"].values() if x is not None]
    L += ["", "Per-output columns: the cell alone (no state) on the 1,024 held-out real rows of 7b §6, quantised vs "
          "fp32, `ORT_DISABLE_ALL`. The Q/DQ tables are `reports/export/step17/*_qdq_table.txt`; rows not `ok`: "
          + ("; ".join(probs) if probs else "none") + ". Dequantised weights vs the fp32 weights, worst over every "
          f"Gemm of every build: {max(wl):.3f} weight steps (0.5 = rounding only).", ""]
    rc = gate["fp32_reference_check"]
    L += ["* **Reference.** The stored step-7b fp32 replays are the reference (as in 7b). Replaying the fp32 cell "
          "here reproduces them to " + ", ".join(f"s{s} {v['max_abs_vs_stored_7b_replay']:.1e} K" for s, v in rc.items())
          + " (max over 14 replays; the stored replay is float32-rounded).",
          f"* **Wall times.** Build {built['wall_s']:.0f} s, gate {gate['wall_s']:.0f} s on the Mac CPU (torch 2 "
          "threads, ORT 1 thread).", "", "## 4. The independent engine (AMD Quark)", ""]
    if q.get("status") in ("ok", "partial"):
        L += [f"* **Installed** in a scratch virtual environment outside the repository (never in the project's): "
              f"`amd-quark` {q['amd_quark']} (Python {q['python_version']}, onnxruntime {q['onnxruntime']}, onnx "
              f"{q['onnx']}, torch {q['torch']} pulled in by Quark's ONNX custom-op JIT build), run as a subprocess "
              "on explicit file paths; the project interpreter never imports it.",
              "* **Configurations** (`quark.onnx.quantization.config.custom_config.get_default_config`, the "
              "predefined post-training configurations): "
              + "; ".join(f"`{b}` = `{c}`" for b, c in q["configs"].items())
              + ". `A8W8`: MinMax, int8 symmetric activations, int8 per-tensor weights, int32 biases. "
              "`INT16_CNN_DEFAULT`: MinMax, uint16 (asymmetric) activations, int16 per-tensor weights, int32 biases. "
              "Both with Quark's defaults (`include_cle=True`, `optimize_model=True`); no `TensorQuantOverrides` "
              "(Quark's own input ranges from the same calibration rows). Quark has no predefined `A16W16` name; "
              "`INT16_CNN_DEFAULT` is its plain 16-bit weight-and-activation PTQ configuration (the `*_ACCURATE` "
              "variants add fast fine-tuning / Percentile, the `*_TRANSFORMER_*` ones a moving average).",
              "* **Output format.** Q/DQ ops of the domains "
              + ", ".join(sorted({d for b in QUARK_CONFIGS for v in built["builds"].get(b, {}).values()
                                  for d in v["domains"]}))
              + ", run unchanged by the project's onnxruntime in the same replay code. Dequantised Quark weights vs the "
              "fp32 weights, worst Gemm: "
              + ", ".join(f"{b} s{s} {max(x for x in v['weight_lsb_error_vs_fp32'].values() if x is not None):.3f}"
                          for b in QUARK_CONFIGS for s, v in sorted(built["builds"].get(b, {}).items()))
              + " weight steps (≤ 0.5 = rounding only, i.e. the default cross-layer equalisation did not transform "
              "the weights)."]
        if q.get("failures"):
            L += ["* **Failures:** " + "; ".join(q["failures"])]
    else:
        L += [f"* **ORT only.** {q.get('status')}" + (f": {q.get('error')}" if q.get("error") else "") + "."]
    L += ["", "## 5. Notes and deviations from the wording of §37.1", "",
          "* **Calibration set.** §37.1 describes the step-7b calibration set as \"1,024 real rows of the gate "
          "profiles\". The 7b calibration set is the 4,096 training-pool rows above (1,024 of them the top-2 % pm "
          "stratum); the 1,024 gate-profile rows are 7b's held-out check set (`eval_samples.npz`, 7b §6). The binding "
          "clause \"the step-7b calibration set unchanged\" was followed: every build here, ORT and Quark, is "
          "calibrated on `calib.npz`; no gate-profile row was used for calibration.",
          "* **fp32 files of seeds 1–2.** §37.1 names `reports/export/sfan_v3d_s{seed}_fp32.onnx`; only seed 0 is "
          "there. Seeds 1–2 are the step-7b export-stage files (`models/export/`), re-exported here byte-identically "
          "and copied with their 7b `.meta.json` to `reports/export/step17/`.",
          "* **Zero points.** a16w16 weights (and int32 biases) have zero point 0 (symmetric); its int16 activations "
          "keep the asymmetric MinMax ranges of the a16w8 recipe (`ActivationSymmetric` False), so activation zero "
          "points are not 0, exactly as in the 7b a16w8 files.",
          "* **quark-a8w8 is not the 7b int8 recipe:** Quark's `A8W8` uses symmetric int8 activations and per-tensor "
          "weights (7b: asymmetric activations, per-channel weights, input overrides). It is the engine's own int8 "
          "configuration, read as the cross-check it was registered as.",
          f"* **Cost.** {gate['wall_s'] / max(1, sum(len(v) for v in gate['summary'].values())):.0f} s of replays per "
          "build and seed on the Mac CPU (14 replays, 363,244 steps), not the ≈ 15 min of §37.1.",
          "* Not done here (not this block): the Developer Cloud `analyze` of the a16w16 / a16w8 files (§37.1 d) and "
          "the conditional a16w8 QAT rung (§37.1 e).",
          "* Nothing adopted; no row enters the published-numbers comparison; the deployed build stays `m55_fp32`.",
          "", "## 6. Reproduce", "", "```bash",
          "python -I scripts/17_quant_ladder.py build --quark-python <venv>/bin/python --quark-workdir <scratch>",
          "python -I scripts/17_quant_ladder.py gate", "python -I scripts/17_quant_ladder.py render",
          "python -I -m pytest -q -p no:cacheprovider tests/test_step17_quant.py", "```", ""]
    return "\n".join(L)


def stage_render(dry_run: bool = False, *, build_json: Path = BUILD_JSON, gate_json: Path = GATE_JSON,
                 step7b_json: Path = STEP7B_JSON, step7c_json: Path = STEP7C_JSON, report_md: Path = REPORT_MD,
                 report_json: Path = REPORT_JSON) -> dict | None:
    for p in (build_json, gate_json, step7b_json, step7c_json):
        if not Path(p).exists():
            sys.exit(f"{rel(p)} missing")
    if dry_run:
        print(f"render (dry run): reads {rel(build_json)}, {rel(gate_json)}, {rel(step7b_json)}, {rel(step7c_json)}; "
              f"writes {rel(report_md)}, {rel(report_json)}" + (" -- EXISTS, would refuse" if Path(report_json).exists()
                                                                 else ""))
        return None
    refuse_if_exists(report_json, "the render")
    built, gate = jload(build_json), jload(gate_json)
    lad = ladder(built, gate, jload(step7b_json), jload(step7c_json))
    files = {rel(REPO_ROOT / v["onnx"]): v["bytes"] for b in BUILDS for v in built["builds"].get(b, {}).values()}
    out = {"plan": "§37.1", "rendered": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "build_json": rel(build_json),
           "gate_json": rel(gate_json), "sources_old_rows": [rel(step7b_json), rel(step7c_json)],
           "limits": LIMITS, "params": lad["params"], "rows": lad["rows"], "per_build": lad["per_build"],
           "decision": lad["decision"], "per_profile": per_profile(gate), "quark": built.get("quark"),
           "files_bytes": files,
           "fp32_reference_check": gate["fp32_reference_check"],
           "checks": {s: {k: v[k] for k in ("reexport_md5_equal_7b", "fp32_pre_md5_equal_7b")}
                      for s, v in built["seeds"].items()}
                     | {f"a16w8_s{s}_md5_equal_7b": v.get("md5_equal_7b_a16_full_minmax")
                        for s, v in built["builds"].get("a16w8", {}).items()},
           "wall_s": {"build": built.get("wall_s"), "gate": gate.get("wall_s")}}
    jdump(out, Path(report_json))
    Path(report_md).write_text(render_md(built, gate, lad), encoding="utf-8")
    log(f"render -> {rel(report_md)}, {rel(report_json)}; {lad['decision']}")
    return out


# ------------------------------------------------------------------------------------------------
# the a16w8 QAT rung, appended (build / gate / render --append-build qat-a16w8)
# ------------------------------------------------------------------------------------------------
QAT_BUILD = "qat-a16w8"
QAT_LABEL = "a16w8 QAT (7c recipe, int16 activations), seed 0"
QAT_SOURCE = "17 (e)"
QAT_RUN = EXPORT_7B / "qat" / "a16w8_frozen"          # scripts/07_qat.py --act-bits 16 --tags full_int8_frozen
QAT_RUN_STEM = "sfan_v3d_s0_qat_a16w8_frozen"
QAT_RUN_LOG = EXPORT_7B / "qat" / "run_a16w8.log"
QAT_DIR = OUT / "qat_a16w8"
QAT_ONNX = QAT_DIR / "sfan_v3d_s0_qat_a16w8.onnx"
QAT_FP32 = QAT_DIR / "sfan_v3d_s0_qat_a16w8_fp32.onnx"
QAT_BUILD_JSON = QAT_DIR / "build.json"
QAT_GATE_JSON = QAT_DIR / "gate.json"
A16W8_7B = EXPORT_7B / "sfan_v3d_s0" / "sfan_v3d_s0_a16_full_minmax.onnx"
APPEND_BUILDS = (QAT_BUILD,)
#: the files of the gated ladder that an append must leave byte-identical
LADDER_FILES = (BUILD_JSON, GATE_JSON)


def _md5s(paths: Sequence[Path]) -> dict[str, str | None]:
    return {rel(p): (md5(p) if Path(p).exists() else None) for p in paths}


def _check_untouched(before: Mapping[str, str | None], paths: Sequence[Path]) -> None:
    after = _md5s(paths)
    if after != before:
        raise RuntimeError(f"a gated ladder file changed during the append: {before} -> {after}")


def _qat_script():
    """``scripts/07_qat.py`` as a module (its ``Data``-free helpers: ``parity``, ``A16_FILE``)."""
    import importlib.util

    name = "step07_qat_for_ladder"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "07_qat.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _need_append(build: str | None) -> None:
    if build not in APPEND_BUILDS:
        sys.exit(f"--append-build must be one of {APPEND_BUILDS}, got {build!r}")


def stage_build_append(build: str, dry_run: bool = False, *, run_dir: Path = QAT_RUN, out_dir: Path = QAT_DIR,
                       ladder_files: Sequence[Path] = LADDER_FILES) -> dict | None:
    """the specification: copy the a16w8 QAT build of ``scripts/07_qat.py --act-bits 16`` into
    ``reports/export/step17/qat_a16w8/`` and record its checks in ``build.json`` there (the ladder's ``build.json`` is
    not touched). Checks: the export record (activation parameters = training, no extra Q, Q/DQ axes, int16
    activation zero points, no widened weight scale), the Q/DQ structure and op histogram of the step-7b a16w8 file,
    the pinned route on the base weights reproducing that file byte for byte, the dequantised weights / biases of
    the file against the fake-quant cell's (bit level), and where file and fake-quant cell can still differ
    (``qat.qdq_node_check`` on the 1,024 held-out rows)."""
    _need_append(build)
    files = {"model": run_dir / "model.pt", "train": run_dir / "train.json", "export": run_dir / "export.json",
             "log_csv": run_dir / "log.csv", "onnx": run_dir / f"{QAT_RUN_STEM}.onnx",
             "fp32": run_dir / f"{QAT_RUN_STEM}_fp32.onnx", "fp32_meta": run_dir / f"{QAT_RUN_STEM}_fp32.meta.json",
             "qdq_table": run_dir / f"{QAT_RUN_STEM}_qdq_table.txt"}
    bj = out_dir / "build.json"
    if dry_run:
        print(f"build --append-build {build} (dry run): reads {rel(run_dir)}/, writes {rel(out_dir)}/"
              + (" -- EXISTS, would refuse" if bj.exists() else ""))
        print("missing inputs: " + (", ".join(rel(p) for p in files.values() if not p.exists()) or "none"))
        return None
    refuse_if_exists(bj, f"the rung-(e) build record ({build})")
    missing = [rel(p) for p in files.values() if not p.exists()]
    if missing:
        sys.exit("missing (run scripts/07_qat.py --act-bits 16 --tags full_int8_frozen --stages train export): "
                 + ", ".join(missing))
    before = _md5s(ladder_files)
    import torch

    from thermal.export import qat
    from thermal.export import sfan_export as se
    from thermal.export.onnx_utils import structure_diff
    from thermal.export.quantize import A16_ZP_DTYPES, format_qdq_table, preprocess_fp32, qdq_table

    torch.set_num_threads(2)
    ex, tr = jload(files["export"]), jload(files["train"])
    ck = torch.load(files["model"], weights_only=False, map_location="cpu")
    qb = ck["qat"]
    if (int(qb.get("act_bits", 8)), qb["scope"], bool(qb["learnable"])) != (16, "full_int8", False):
        sys.exit(f"{rel(files['model'])}: not the 16-bit full-scope frozen QAT run ({qb.get('act_bits')}, "
                 f"{qb['scope']}, learnable {qb['learnable']})")
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = {"onnx": out_dir / "sfan_v3d_s0_qat_a16w8.onnx", "fp32": out_dir / "sfan_v3d_s0_qat_a16w8_fp32.onnx",
            "fp32_meta": out_dir / "sfan_v3d_s0_qat_a16w8_fp32.meta.json",
            "qdq_table": out_dir / "sfan_v3d_s0_qat_a16w8_qdq_table.txt", "log_csv": out_dir / "train_log.csv",
            "train": out_dir / "train.json", "export": out_dir / "export.json"}
    for k, p in dest.items():
        if p.exists():
            sys.exit(f"{rel(p)} exists; refusing to overwrite")
    for k, p in dest.items():
        shutil.copyfile(files[k], p)
    if QAT_RUN_LOG.exists() and run_dir == QAT_RUN:
        shutil.copyfile(QAT_RUN_LOG, out_dir / "train_stdout.log")
    rows = qdq_table(dest["onnx"], zp_dtypes=A16_ZP_DTYPES)
    table_equal = format_qdq_table(rows) + "\n" == dest["qdq_table"].read_text(encoding="utf-8")
    sdiff = structure_diff(A16W8_7B, dest["onnx"])
    kinds = lambda p: sorted(f"{r['role']}:{r['zero_point_dtype']}:{r['mode']}"  # noqa: E731
                             for r in qdq_table(p, zp_dtypes=A16_ZP_DTYPES))
    qp_file, qp_7b, qp_train = (qat.read_act_qparams(dest["onnx"]), qat.read_act_qparams(A16W8_7B),
                                {k: tuple(v) for k, v in qb["qparams"].items()})
    # the pinned route on the BASE weights (the step-7b fp32 cell) must give the step-7b a16w8 file byte for byte
    with tempfile.TemporaryDirectory() as td:
        pre = preprocess_fp32(fp32_cell(0), Path(td) / "base_fp32_pre.onnx")
        qat.quantize_a16_pinned(pre.path, calib_7b(0), Path(td) / "base_pinned.onnx",
                                qat.scope_qparams(A16W8_7B, "full_int8"))
        pinned_base_equal = md5(Path(td) / "base_pinned.onnx") == md5(A16W8_7B)
    plain = se.load_sfan(run_dir)
    m = qat.qat_model(plain, qp_train, "full_int8", act_bits=16).eval()
    tp, fp = qat.fake_quant_parameters(m), qat.dequantized_gemm_parameters(dest["onnx"])
    params = {k: {"weight_max_abs": float(np.abs(tp[k][0] - fp[k][0]).max()),
                  "bias_max_abs": float(np.abs(tp[k][1] - fp[k][1]).max())} for k in tp}
    ev = {k: v for k, v in np.load(EXPORT_7B / "sfan_v3d_s0" / "eval_samples.npz").items()}
    node = qat.qdq_node_check(dest["onnx"], ev)
    info = describe_build(dest["onnx"], dest["fp32"], ev)
    res = {
        "plan": "§37.1 e", "build": build, "label": QAT_LABEL, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "run_dir": run_dir, "files": {k: {"path": p, "bytes": p.stat().st_size, "md5": md5(p)} for k, p in dest.items()},
        "md5_equal_run_files": {k: md5(dest[k]) == md5(files[k]) for k in dest},
        "qat": {"act_bits": 16, "scope": qb["scope"], "learnable": qb["learnable"], "base_run": qb.get("base_run"),
                "epochs": qb.get("epochs"), "qparam_file": tr.get("qparam_file")},
        "train": {k: tr.get(k) for k in ("epochs_run", "best_epoch", "best_score", "train_time_s", "val_score_start_fq",
                                         "val_score_base_float", "lr_dyn", "loss", "init_train", "epoch_offset")}
                 | {"median_epoch_s": float(np.median([h["epoch_time_s"] for h in tr["history"]])),
                    "config": tr["train"]},
        "export_checks": {k: ex.get(k) for k in (
            "act_qparams_mismatch", "unexpected_act_q", "qdq_axis_rows_not_ok", "act_zero_point_bits",
            "same_structure_as_step7b_a16", "same_ops_as_step7b_a16", "weights_widened", "int8_vs_torch_fakequant",
            "quant_vs_torch_fakequant_calib", "fp32_export", "direct_export", "preprocess")},
        "qdq_table_equal_run": table_equal, "qdq_rows_not_ok": [f"{r['node']}: {r['status']}" for r in rows
                                                                 if r["status"] != "ok"],
        "structure_vs_7b_a16w8": sdiff, "qdq_kinds_equal_7b_a16w8": kinds(dest["onnx"]) == kinds(A16W8_7B),
        "act_qparams_equal_training": qp_file == {qat.ACT_TENSORS[k]: (float(np.float32(v[0])), int(v[1]))
                                                  for k, v in qp_train.items()},
        "act_qparams_equal_7b_a16w8": qp_file == qp_7b,
        "pinned_route_base_weights_md5_equal_7b_a16w8": pinned_base_equal,
        "params_file_vs_fake_quant": params,
        "node_check_eval_rows": node,
        "describe": info,
    }
    ok = (not ex["act_qparams_mismatch"] and not ex["unexpected_act_q"] and not ex["qdq_axis_rows_not_ok"]
          and ex["act_zero_point_bits"] == [16] and not ex["weights_widened"] and table_equal and not sdiff["removed"]
          and not sdiff["added"] and res["qdq_kinds_equal_7b_a16w8"] and pinned_base_equal
          and all(v["weight_max_abs"] == 0 and v["bias_max_abs"] == 0 for v in params.values())
          and all(v["division_mismatches"] == 0 for v in node["quantizers"].values()))
    res["checks_pass"] = bool(ok)
    jdump(res, bj)
    _check_untouched(before, ladder_files)
    log(f"build --append-build {build}: {rel(dest['onnx'])} {dest['onnx'].stat().st_size} B, checks pass {ok}; "
        f"pinned base == 7b a16w8 {pinned_base_equal}; params == fake-quant "
        f"{all(v['weight_max_abs'] == 0 and v['bias_max_abs'] == 0 for v in params.values())}; quantiser mismatches "
        f"{sum(v['division_mismatches'] for v in node['quantizers'].values())}; act qparams == 7b "
        f"{res['act_qparams_equal_7b_a16w8']}")
    if not ok:
        sys.exit(f"rung-(e) build checks failed; see {rel(bj)}")
    return res


def stage_gate_append(build: str, dry_run: bool = False, *, out_dir: Path = QAT_DIR, run_dir: Path = QAT_RUN,
                      ladder_files: Sequence[Path] = LADDER_FILES) -> dict | None:
    """the specification: the step-7b gate of the a16w8 QAT build, read once. The 14 replays of the quantised cell with
    the numpy fp64 M55 update built from the QAT model's constants (the fine-tune moves R, π, τ₀, η; as 7c),
    against the ORIGINAL step-7b fp32 replay (``replay_fp32.npz``: the deployed m55_fp32 function; the row of the
    ladder) and, beside it, against the QAT model's own float replay; the QAT fp32 cell replay is checked against
    ``forward_profiles`` float64; accuracy parity on test G as 7c (``scripts/07_qat.py: parity``). Writes
    ``qat_a16w8/gate.json`` (refuses to overwrite); the ladder's ``gate.json`` is not touched; no prediction is
    printed or stored."""
    _need_append(build)
    gj, bj = out_dir / "gate.json", out_dir / "build.json"
    if dry_run:
        print(f"gate --append-build {build} (dry run): {len(GATE_IDS) * len(INITS)} replays of {rel(out_dir)}/"
              f"sfan_v3d_s0_qat_a16w8.onnx and of its fp32 cell (+ {len(GATE_IDS) * len(INITS)} reference replays); "
              f"writes {rel(gj)}" + (" -- EXISTS, would refuse" if gj.exists() else ""))
        return None
    refuse_if_exists(gj, f"the rung-(e) gate read ({build})")
    if not bj.exists():
        sys.exit(f"{rel(bj)} missing: run build --append-build {build} first")
    b = jload(bj)
    if not b.get("checks_pass"):
        sys.exit(f"{rel(bj)}: the build checks did not pass")
    before = _md5s(ladder_files)
    import torch

    from thermal.export import sfan_export as se

    torch.set_num_threads(2)
    qonnx, qfp32 = out_dir / "sfan_v3d_s0_qat_a16w8.onnx", out_dir / "sfan_v3d_s0_qat_a16w8_fp32.onnx"
    for k, p in (("onnx", qonnx), ("fp32", qfp32)):
        if md5(p) != b["files"][k]["md5"]:
            sys.exit(f"{rel(p)} differs from the build record")
    data = Data()
    t_all = time.perf_counter()
    orig_model = se.load_sfan(RUNS / DENSE_RUN.format(seed=0))
    ref_orig = se.M55Reference(se.m55_constants(orig_model), np.float64)
    plain = se.load_sfan(run_dir)
    ref_q = se.M55Reference(se.m55_constants(plain), np.float64)
    stored = dict(np.load(EXPORT_7B / "sfan_v3d_s0" / "replay_fp32.npz"))
    rows, dev, equiv = [], [], []
    for pid in GATE_IDS:
        inp = data.inp(pid)
        for init in INITS:
            y0 = inp.y[0] if init == "oracle" else None
            yo = stored[f"{pid}_{init}_fp32"].astype(np.float64)
            dev.append(float(np.abs(se.replay_profile(fp32_cell(0), ref_orig, inp.phi, inp.temps, init, y0)
                                    .records["y"] - yo).max()))
            rq = se.replay_profile(qonnx, ref_q, inp.phi, inp.temps, init, y0)
            yq = rq.records["y"]
            yf = se.replay_profile(qfp32, ref_q, inp.phi, inp.temps, init, y0).records["y"]
            yt, _ = se.torch_profile(plain, inp.phi, inp.temps, init, y0, torch.float64)
            equiv.append({"pid": pid, "init": init, "max_abs": float(np.abs(yf - yt).max())})
            g = se.gate_metrics(inp.y[:, 0], yo, yq)
            g["margin_max_abs_diff"] = float(np.abs(rq.records["margin"] - stored[f"{pid}_{init}_margin"]).max())
            g["finite"] = bool(np.isfinite(yq).all())
            e = lambda y: y[:, 0] - inp.y[:, 0]  # noqa: E731
            rows.append({"build": build, "seed": 0, "pid": pid, "init": init, "T": int(len(inp.phi)), **g,
                         "own": se.gate_metrics(inp.y[:, 0], yf, yq),
                         "float_vs_orig": se.gate_metrics(inp.y[:, 0], yo, yf),
                         "sse_orig": float((e(yo) ** 2).sum()), "sse_float": float((e(yf) ** 2).sum()),
                         "sse_int8": float((e(yq) ** 2).sum())})
        r = [x for x in rows if x["pid"] == pid]
        log(f"{build} {pid}: |dy| vs original fp32 {max(x['max_abs_diff'] for x in r):.3f} K, vs own float "
            f"{max(x['own']['max_abs_diff'] for x in r):.3f} K")
    s07 = _qat_script()
    par_rows = [{**{k: r[k] for k in ("pid", "init", "T", "sse_orig", "sse_float", "sse_int8", "own",
                                      "float_vs_orig")}, "vs_orig": r} for r in rows]
    summary = {"vs_orig": summarize(rows), "own": summarize([{**r["own"], "pid": r["pid"], "init": r["init"]}
                                                             for r in rows]),
               "float_vs_orig": summarize([{**r["float_vs_orig"], "pid": r["pid"], "init": r["init"]} for r in rows])}
    out = {"plan": "§37.1 e", "build": build, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "protocol": {
        "profiles": list(GATE_IDS), "inits": list(INITS), "ort_mode": se.REFERENCE_MODE, "m55": "float64",
        "m55_constants": f"the QAT model ({rel(run_dir)}/model.pt), as step 7c",
        "reference": "models/export/sfan_v3d_s0/replay_fp32.npz (step 7b, the original fp32 cell + fp64 M55 update)",
        "beside": "the QAT model's own fp32 cell with the same M55 update (own float)", "limits": LIMITS,
        "pass": "all three criteria on every profile and init (seed 0 only: one seed is registered for (e))"},
        "fp32_reference_check": {"0": {"max_abs_vs_stored_7b_replay": max(dev), "n_replays": len(dev)}},
        "qat_fp32_replay_vs_torch_float64": {"max_abs": max(x["max_abs"] for x in equiv), "rows": equiv},
        "rows": rows, "summary": summary, "parity": s07.parity(par_rows),
        "build_json_md5": md5(bj), "wall_s": time.perf_counter() - t_all}
    jdump(out, gj)
    _check_untouched(before, ladder_files)
    sm = summary["vs_orig"]
    log(f"gate --append-build {build} done in {out['wall_s']:.0f} s -> {rel(gj)}: vs original fp32 {verdict(sm)}; "
        f"worst dLinf {sm['worst_d_linf']:.3f} K, worst |dy| {sm['worst_max_abs_diff']:.3f} K, worst trend "
        f"{sm['worst_trend_k']:.3f} K, growth {'ok' if sm['pass_growth'] else 'x'}")
    return out


def qat_row(b: Mapping[str, Any], g: Mapping[str, Any], gate_json: Path) -> dict:
    """The ladder row of the rung-(e) build (the gate against the original fp32 replay)."""
    sm = g["summary"]["vs_orig"]
    return {"label": QAT_LABEL, "build": QAT_BUILD, "engine": "onnxruntime", "source": QAT_SOURCE, "seed": 0,
            "weights": "int8 per channel", "activations": "int16", "bytes": b["files"]["onnx"]["bytes"],
            "cite": f"`{rel(gate_json)}` summary.vs_orig", **{k: sm[k] for k in ROW_KEYS},
            "worst_profile": sm.get("worst_profile"), "verdict": verdict(sm),
            "reference": "original fp32 (step-7b replay); M55 constants of the QAT model",
            "train_time_s": b["train"]["train_time_s"]}


#: the recipe check run before rung (e) (a scratch run, not kept): the 7c tag full_int8_frozen, one epoch, current code
RECIPE_CHECK = ("Before the run, the 8-bit 7c tag `full_int8_frozen` was re-run for one epoch in a scratch folder with "
                "the current code (the cosine schedule is per epoch, so epoch 0 runs at the full learning rate as in "
                "7c): epoch-0 training loss 4.206854909658432, start scores 3.447052 (fake quant) / 3.259409 (float), "
                "equal to the digit to the 7c record (`models/export/qat/full_int8_frozen/train.json`); the 7c recipe "
                "is reproduced by the current code.")


def render_qat_section(b: Mapping[str, Any], g: Mapping[str, Any], row: Mapping[str, Any], prev: Mapping[str, str],
                       when: str, old_rows: Sequence[Mapping[str, Any]] = ()) -> list[str]:
    """§7 of the ladder report: the rung-(e) facts (appended; nothing above it is rewritten)."""
    tr, ec, sm = b["train"], b["export_checks"], g["summary"]
    ptq0 = next((r for r in old_rows if r.get("build") == "a16w8" and r.get("seed") == 0), None)
    kinds = b["describe"]["qdq_kinds"]
    node = b["node_check_eval_rows"]
    qmis = sum(v["division_mismatches"] for v in node["quantizers"].values())
    rmis = sum(v["reciprocal_multiply_mismatches"] for v in node["quantizers"].values())
    nq = sum(v["n"] for v in node["quantizers"].values())
    fo = node["float_ops"]
    flips = sum(v["q_flips"] or 0 for v in fo.values())
    bit, bit_c = ec["int8_vs_torch_fakequant"], ec["quant_vs_torch_fakequant_calib"]
    L = ["", f"## 7. Plan 37.1 e — the a16w8 QAT rung (seed 0; appended {when} by `scripts/17_quant_ladder.py render "
         f"--append-build {QAT_BUILD}`; records in `{rel(QAT_DIR)}/`)", "",
         f"**Row** (appended as the last row of the §1 table): {md_ladder_row(row)}", "",
         "**Recipe.** The step-7c recipe of its default full-scope tag `full_int8_frozen` (`scripts/07_qat.py`), "
         "unchanged except the activation grid: the base run `sfan__v3-dense__C__oracle__dg-slew1__s0`; fake "
         "quantisation at the 16 activation points of the step-7b `a16_full_minmax` file (int16, asymmetric, its "
         "MinMax scale / zero point, frozen); weights int8 per channel (max|W|/127, recomputed every call), biases "
         "int32 (ORT's rule); 50 epochs, V1 loss fully ramped (`set_epoch(800 + e)`), AdamW, cosine 3e-4 → 1e-5 "
         f"(dynamics {tr['lr_dyn']:.0e} → {tr['lr_dyn'] / 30:.1e}), EMA 0.99, clip 1.0, 8 lanes of full profiles, the 7c augmentation, "
         "oracle-init training, best epoch on profile 71 (cold, fake quantisation on), seed 0, 2 threads. Export: "
         "fp32 cell → `quant_pre_process` → the `quantize_qdq_a16(..., 'a16w8')` call with every activation pinned "
         "to the training (scale, zero point) (`qat.quantize_a16_pinned`), calibration rows `calib.npz` (the 7b set). " + RECIPE_CHECK,
         "",
         f"**Training.** {tr['epochs_run']} epochs in {tr['train_time_s']:.0f} s ({tr['train_time_s'] / 60:.1f} min; "
         f"median {tr['median_epoch_s']:.1f} s per epoch) on the Mac CPU, 2 torch threads, shared with a concurrent "
         f"CPU job; validation score (1.5 × robust L∞ after burn-in, profile 71, cold) at the start "
         f"{tr['val_score_start_fq']:.3f} with fake quantisation (the 7b a16w8 cell), float base "
         f"{tr['val_score_base_float']:.3f}; best epoch {tr['best_epoch']}, score {tr['best_score']:.3f}. Log "
         f"`{rel(QAT_DIR)}/train_log.csv`, record `train.json`.",
         "",
         f"**File.** `{rel(QAT_DIR)}/sfan_v3d_s0_qat_a16w8.onnx`, {b['files']['onnx']['bytes']:,} B (7b a16w8 16,700 B; "
         "fp32 cell 8,047 B); Q/DQ table `sfan_v3d_s0_qat_a16w8_qdq_table.txt` (rows not ok: "
         f"{len(b['qdq_rows_not_ok'])}); the same Q/DQ structure, op histogram and zero-point dtypes as the 7b a16w8 "
         f"file ({'yes' if not (b['structure_vs_7b_a16w8']['removed'] or b['structure_vs_7b_a16w8']['added']) and b['qdq_kinds_equal_7b_a16w8'] else 'NO'}; "
         + ", ".join(f"{k} ×{n}" for k, n in kinds.items()) + "); activation "
         f"(scale, zero point) equal to the training ones ({'yes' if b['act_qparams_equal_training'] else 'NO'}) and, "
         f"the scales being frozen, to the 7b file's ({'yes' if b['act_qparams_equal_7b_a16w8'] else 'NO'}); weight "
         f"scales widened by ORT: {len(ec['weights_widened'] or [])}.",
         "",
         "**Training graph against the file** (7c's check). Every quantised constant of the file equals the fake-quant "
         "cell's bit for bit (dequantised weights and int32 biases of the 7 Gemms: max |Δ| "
         f"{max(max(v['weight_max_abs'], v['bias_max_abs']) for v in b['params_file_vs_fake_quant'].values()):.1g}); "
         f"every activation quantiser rounds as ORT's: on ORT's own tensors of the 1,024 held-out rows, "
         f"{qmis} of {nq:,} QuantizeLinear outputs differ from round(x / s) + z (torch's reciprocal multiplication would "
         f"differ on {rmis}: hence the division in `qat.DivFixedQParamsFakeQuantize` at 16 bits); the pinned route on "
         "the base weights reproduces the 7b a16w8 file byte for byte "
         f"({'yes' if b['pinned_route_base_weights_md5_equal_7b_a16w8'] else 'NO'}). **Not bit for bit at the "
         "outputs:** the float arithmetic between quantisers differs by float32 rounding (Gemm accumulation order, "
         "MLAS tanh / sigmoid against torch's; max |Δ| "
         f"{max(v['max_abs_diff'] for v in fo.values()):.1e} on ORT's inputs), which on the 256× finer int16 grid "
         f"flips {flips} of the following roundings on the 1,024 rows; the cell outputs then differ by "
         + ", ".join(f"{k} ≤ {bit[k]['max_lsb']:.0f} / {bit_c[k]['max_lsb']:.0f} LSB on {bit[k]['rows_differing']} / "
                     f"{bit_c[k]['rows_differing']} rows" for k in ("P", "g", "rho") if bit[k]["max_lsb"] is not None)
         + " (held-out 1,024 / calibration 4,096 rows; μ identical). At int8 (7c) the same float differences never "
         "crossed a rounding boundary. The direct classic export is not available at 16 bits (the exporter's "
         "fake-quant symbolic is 8-bit only); the override route is the 7c gate route.",
         "",
         "**Gate** (plan §7 / 7b §7 unchanged; 14 replays, ORT `ORT_DISABLE_ALL` + numpy fp64 M55 update with the QAT "
         "model's constants, as 7c). Worst over the 14 replays, K:", "",
         "| reference | worst ΔL∞ | worst ‖Δŷ_pm‖∞ | worst trend | ΔL∞ | ‖Δŷ‖ | trend | growth | **gate** | "
         "worst profile | mean \\|Δŷ_pm\\| |", "|---|---:|---:|---:|---|---|---|---|---|---|---:|"]
    for key, lbl in (("vs_orig", "**original fp32** (the row)"), ("own", "own float (the QAT weights, fake quant off)"),
                     ("float_vs_orig", "QAT float vs original fp32 (no quantisation)")):
        x = sm[key]
        L.append(f"| {lbl} | {_f(x['worst_d_linf'])} | {_f(x['worst_max_abs_diff'])} | {_f(x['worst_trend_k'])} | "
                 f"{_ok(x['pass_d_linf'])} | {_ok(x['pass_diff'])} | {_ok(x['pass_trend'])} | {_ok(x['pass_growth'])} | "
                 f"**{verdict(x)}** | {x['worst_profile']} | {_f(x['mean_abs_diff'])} |")
    L += ["| limits | ≤ 0.2 | ≤ 0.3 | ≤ 0.1 | | | | | | | |", "",
          "Per profile against the original fp32 (‖Δŷ_pm‖∞ / OLS trend × duration / ΔL∞, K, oracle (lsq) / cold; "
          "* = that criterion failed on that replay):", "",
          "| | " + " | ".join(str(p) for p in GATE_IDS) + " |", "|---|" + "---|" * len(GATE_IDS)]
    by = {(r["pid"], r["init"]): r for r in g["rows"]}
    for lbl, key, fmt, crit in (("‖Δŷ_pm‖∞", "max_abs_diff", "{:.3f}", "pass_diff"),
                                ("trend", "trend_k", "{:+.3f}", "pass_trend"), ("ΔL∞", "d_linf", "{:.3f}", "pass_d_linf")):
        cells = [" / ".join(fmt.format(by[(p, i)][key]) + ("" if by[(p, i)].get(crit, by[(p, i)]["pass"]) else "*")
                            for i in INITS) for p in GATE_IDS]
        L.append(f"| {lbl} | " + " | ".join(cells) + " |")
    rc, eq = g["fp32_reference_check"]["0"], g["qat_fp32_replay_vs_torch_float64"]
    L += ["", f"Reference re-checked: the original fp32 cell replayed here reproduces the stored 7b replay to "
          f"{rc['max_abs_vs_stored_7b_replay']:.1e} K ({rc['n_replays']} replays); the QAT fp32 cell replay equals the QAT model's "
          f"`forward_profiles` in float64 to {eq['max_abs']:.1e} K. Gate wall time {g['wall_s']:.0f} s.", "",
          "**Accuracy parity on test G** (7c §7; pooled pm MSE and per-profile L∞ against the original fp32 replay; "
          "limits ΔMSE ≤ +0.05 K², every ΔL∞ ≤ +0.2 K; 'int8' in the record = the quantised a16w8 cell):", "",
          "| build | oracle ΔMSE / worst ΔL∞ | cold ΔMSE / worst ΔL∞ | parity |", "|---|---|---|---|"]
    par = g["parity"]
    failing = [r for r in g["rows"] if not r["pass"]]
    others = [r for r in g["rows"] if r["pass"]]
    worst_own = max(g["rows"], key=lambda r: r["own"]["max_abs_diff"]) if "own" in g["rows"][0] else None
    worst_flt = max(g["rows"], key=lambda r: r["float_vs_orig"]["max_abs_diff"]) if "float_vs_orig" in g["rows"][0] \
        else None
    for k, lbl in (("float", "QAT float (fake quant off)"), ("int8", "QAT a16w8 (the file)")):
        o, c = par["oracle"][k], par["cold"][k]
        L.append(f"| {lbl} | {o['d_mse']:+.3f} / {o['worst_d_linf']:+.3f} | {c['d_mse']:+.3f} / "
                 f"{c['worst_d_linf']:+.3f} | {'pass' if o['pass'] and c['pass'] else 'fail'} |")
    L += [f"| original fp32 (pooled MSE, K²) | {par['oracle']['pooled_mse_orig']:.3f} | "
          f"{par['cold']['pooled_mse_orig']:.3f} | |", "",
          f"**Reading, as fixed.** One seed is registered for (e), so the verdict is a seed-0 verdict: **{row['verdict']}** "
          "against the original fp32"
          + (f" (the a16w8 PTQ row of the same seed, 7b: {_f(ptq0['worst_d_linf'])} / {_f(ptq0['worst_max_abs_diff'])} / "
             f"{_f(ptq0['worst_trend_k'])}, {ptq0['verdict']})" if ptq0 else "")
          + "; the gate's pass rule (every profile of every seed) cannot be read on one seed."
          + ((" Failing replay(s): " + ", ".join(
              f"{r['pid']}/{r['init']} (‖Δŷ‖ {r['max_abs_diff']:.3f}, ΔL∞ {r['d_linf']:.3f}, trend "
              f"{r['trend_k']:+.3f} K)" for r in failing)
              + (f"; every other replay ≤ {max(r['max_abs_diff'] for r in others):.3f} K" if others else "")
              + ".") if failing else "")
          + (f" Against its own float model the file is within {worst_own['own']['max_abs_diff']:.3f} K "
             f"({worst_own['pid']}/{worst_own['init']}; {verdict(sm['own'])}), and the fine-tune alone moved the float "
             f"function by up to {worst_flt['float_vs_orig']['max_abs_diff']:.3f} K from the original "
             f"({worst_flt['pid']}/{worst_flt['init']}); the 37.1 addendum found the int16 floor on 53 / lsq (seed 0) "
             "for every int16 PTQ build (0.245–0.253 K)." if worst_own and worst_flt else "")
          + " Nothing is adopted; the deployed build stays `m55_fp32` (§37.1).", "",
          "**How the row was appended (the one-read rule).** The gate of this build was run once (`gate "
          f"--append-build {QAT_BUILD}`, which refuses once `{rel(QAT_DIR)}/gate.json` exists) and wrote only that "
          "file; the ladder's `reports/export/step17/build.json` and `gate.json` were checked byte-identical before "
          "and after every append stage (md5 "
          + ", ".join(f"`{Path(k).name}` {v[:8]}…" for k, v in prev.items() if k.startswith("reports/export"))
          + "). `render --append-build` loaded `reports/step17_quant_ladder.json` (which round-trips byte for byte), "
          "refused if a row of this build or label existed, appended one row to `rows` and one record to a new key "
          "`appended`, and checked that every other key and the 22 earlier rows are equal to the loaded ones; in this "
          "markdown it inserted the one table line above `| limits |` in §1 and added this section, and checked that "
          "removing those lines gives the previous file byte for byte (previous md5 "
          f"json {prev.get('reports/step17_quant_ladder.json', '')[:8]}…, md {prev.get('reports/step17_quant_ladder.md', '')[:8]}…). "
          "A second append is refused.", ""]
    return L


def stage_render_append(build: str, dry_run: bool = False, *, out_dir: Path = QAT_DIR, report_md: Path = REPORT_MD,
                        report_json: Path = REPORT_JSON, ladder_files: Sequence[Path] = LADDER_FILES) -> dict | None:
    """Append the rung-(e) row to ``reports/step17_quant_ladder.{json,md}`` without touching any existing row (module
    docstring of :func:`render_qat_section`, last paragraph); refuses a second append."""
    _need_append(build)
    bj, gj = out_dir / "build.json", out_dir / "gate.json"
    for p in (report_json, report_md, bj, gj):
        if not Path(p).exists():
            sys.exit(f"{rel(p)} missing")
    old_text = Path(report_json).read_text(encoding="utf-8")
    old = json.loads(old_text)
    old_md = Path(report_md).read_text(encoding="utf-8")
    already = ([r for r in old.get("rows", []) if r.get("build") == build or r.get("label") == QAT_LABEL]
               or any(a.get("build") == build for a in old.get("appended", [])) or QAT_LABEL in old_md)
    if dry_run:
        print(f"render --append-build {build} (dry run): appends one row to {rel(report_json)} and {rel(report_md)}"
              + (" -- ALREADY APPENDED, would refuse" if already else ""))
        return None
    if already:
        sys.exit(f"{rel(report_json)}: the {build} row was already appended; refusing to append again")
    if json.dumps(old, indent=1, default=_jdefault) + "\n" != old_text:
        sys.exit(f"{rel(report_json)} does not round-trip byte for byte; refusing to rewrite it")
    md_lines = old_md.split("\n")
    lim = [i for i, x in enumerate(md_lines) if x.startswith("| limits | | | | | ≤ 0.2 | ≤ 0.3 | ≤ 0.1 |")]
    if len(lim) != 1:
        sys.exit(f"{rel(report_md)}: expected one §1 'limits' line, found {len(lim)}")
    missing_rows = [r["label"] for r in old["rows"] if md_ladder_row(r) not in md_lines]
    if missing_rows:
        sys.exit(f"{rel(report_md)}: the §1 table does not hold the JSON rows {missing_rows}; refusing")
    before = _md5s(ladder_files)
    prev = {**before, rel(report_json): md5(report_json), rel(report_md): md5(report_md)}
    b, g = jload(bj), jload(gj)
    if g.get("build_json_md5") != md5(bj):
        sys.exit(f"{rel(gj)} was gated on a different {rel(bj)}")
    row = qat_row(b, g, gj)
    when = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    new = json.loads(old_text)
    new["rows"].append(row)
    new["appended"] = [{"build": build, "plan": "§37.1 e", "appended": when, "row_index": len(new["rows"]) - 1,
                        "build_json": rel(bj), "gate_json": rel(gj), "previous_md5": prev,
                        "files_bytes": {rel(REPO_ROOT / v["path"]) if not Path(v["path"]).is_absolute() else rel(v["path"]):
                                        v["bytes"] for k, v in b["files"].items() if k in ("onnx", "fp32")},
                        "own_float": g["summary"]["own"], "float_vs_orig": g["summary"]["float_vs_orig"],
                        "parity": g["parity"],
                        "per_profile": {f"{r['pid']}/{r['init']}": {k: r[k] for k in (
                            "d_linf", "max_abs_diff", "trend_k", "mean_first_h", "mean_last_h", "pass")}
                            for r in g["rows"]},
                        "train": b["train"], "checks_pass": b["checks_pass"],
                        "fp32_reference_check": g["fp32_reference_check"], "wall_s_gate": g["wall_s"]}]
    rest_new = {k: v for k, v in new.items() if k != "appended"}
    rest_new = {**rest_new, "rows": rest_new["rows"][:-1]}
    if rest_new != old or json.loads(old_text)["rows"] != new["rows"][:-1]:
        raise RuntimeError("an existing key or row would change; nothing written")
    new_lines = md_lines[:lim[0]] + [md_ladder_row(row)] + md_lines[lim[0]:]
    tail = render_qat_section(b, g, row, prev, when, old["rows"])
    body = "\n".join(new_lines)
    new_md = body.rstrip("\n") + "\n" + "\n".join(tail)
    # removing the inserted line and the appended tail must give the old markdown back
    back = new_md.split("\n")
    del back[lim[0]]
    back_md = "\n".join(back)
    if back_md[: len(old_md.rstrip("\n"))] != old_md.rstrip("\n") or not old_md.endswith("\n"):
        raise RuntimeError("the markdown append would alter existing lines; nothing written")
    jdump(new, Path(report_json))
    Path(report_md).write_text(new_md, encoding="utf-8")
    chk = json.loads(Path(report_json).read_text(encoding="utf-8"))
    if {k: v for k, v in chk.items() if k != "appended"} | {"rows": chk["rows"][:-1]} != old:
        raise RuntimeError("written JSON differs from the old one outside the appended row")
    _check_untouched(before, ladder_files)
    log(f"render --append-build {build}: one row appended to {rel(report_json)} (row {len(new['rows']) - 1}) and "
        f"{rel(report_md)} (§1 line + §7); {row['verdict']}")
    return {"row": row, "appended": new["appended"][0]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("build", "gate", "render"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quark-python", type=Path, default=None,
                    help="interpreter of a separate virtual environment with amd-quark (build stage)")
    ap.add_argument("--quark-workdir", type=Path, default=None,
                    help="scratch directory for the Quark driver, calibration npz, logs (outside the repository)")
    ap.add_argument("--append-build", default=None, choices=APPEND_BUILDS,
                    help="plan §37.1 e: build / gate / render the appended rung (qat-a16w8) without touching the gated "
                         "ladder files or rows")
    a = ap.parse_args(argv)
    if a.append_build:
        {"build": stage_build_append, "gate": stage_gate_append, "render": stage_render_append}[a.stage](
            a.append_build, a.dry_run)
    elif a.stage == "build":
        stage_build(a.quark_python, a.quark_workdir, a.dry_run)
    elif a.stage == "gate":
        stage_gate(a.dry_run)
    else:
        stage_render(a.dry_run)


if __name__ == "__main__":
    main()
