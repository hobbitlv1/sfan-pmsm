"""Step 7b: export, quantise and gate the recommended SFAN (sfan_v3d), and build the board package.

    python -I scripts/07_export_sfan.py                                # seed 0, every stage
    python -I scripts/07_export_sfan.py --seeds 1 2 --stages export equiv quant gate
    python -I scripts/07_export_sfan.py --stages attention             # attention version (P1b), for the record
    python -I scripts/07_export_sfan.py --stages package               # deployment package of seed 0

Stages (each writes ``models/export/sfan_v3d_s<seed>/<stage>.json``; later stages read the earlier files):

* ``export``  -- fp32 ONNX of ``SFANExportCell`` (opset 21 / IR 10, ``to_onnx.export_step_model`` with real check
  samples) + proof that the export cell is the trained ``SFANStepNet`` (float64, real samples).
* ``equiv``   -- full-profile replays (fp32 ONNX cell + numpy M55 update, float64 and float32) on fold-C test G +
  58 + 71 under oracle (lsq) and cold init vs ``SFAN.forward_profiles`` (float64 and float32); front-end check
  (raw sensors -> phi) vs ``packing.prepare_profile``; fp32-vs-fp64 M55 state-update drift.
* ``quant``   -- calibration pool from a float replay over the 62 fold-C training profiles (oracle + cold), stratified
  set (extremes + top-2 % pm + uniform), input ranges = pool union physical full scale; ``quantize_qdq_int8`` for
  every scope (:data:`sfan_export.SCOPES`) x calibration (MinMax, Percentile 99.999 / 99.99); Q/DQ tables, float
  node audit, per-output fp32-vs-int8 on held-out real samples.
* ``gate``    -- the specification int8 gate: stateful replays (int8 cell + fp64 M55 update) vs the fp32 replay, per profile and
  init; per-output attribution (fp32 cell with one int8 output swapped in).
* ``attention`` -- the attention version (``attention: true``, P1b layout): export, quantise (full / hybrid), short
  gate (oracle init).
* ``package`` -- ``reports/export/``: the three ONNX files, constants header, golden ``-vi`` files, C test vectors,
  Neural-ART ladder profiles, ``README_deploy.md``, ``step7b_results.json``.

Threads: torch 2 (``--threads``), onnxruntime 1 (``onnx_utils.make_session``).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from thermal.data.features import physical_scaling_stats
from thermal.data.load import COLUMNS, REPO_ROOT, TARGET_COLUMNS, load_profiles
from thermal.data.packing import ProfileInputs, prepare_profile
from thermal.export import sfan_export as se
from thermal.export import stedgeai
from thermal.export.c_header import c_identifier, read_header_constants, write_constants_header
from thermal.export.onnx_utils import load, make_session, run_samples
from thermal.export.quantize import format_qdq_table, make_calibration_set, quantize_qdq_int8
from thermal.export.testvectors import write_test_vectors
from thermal.export.verify_stateful_ort import compare_float_int8, read_valio_npz, write_valio_npz
from thermal.train.fold_data import DeglitchSpec, load_fold_data

RUNS = REPO_ROOT / "reports" / "runs"
OUT_ROOT = REPO_ROOT / "models" / "export"
PKG = REPO_ROOT / "reports" / "export"
N6_YAML = REPO_ROOT / "configs" / "export" / "n6.yaml"
DENSE_RUN = "sfan__v3-dense__C__oracle__dg-slew1__s{seed}"
ATT_RUN = "sfan__v3__C__oracle__dg-slew1__s0"
GATE_IDS = (16, 20, 48, 53, 60, 58, 71)          # fold-C test G + HPO 58 + val 71
INITS = ("oracle", "cold")
METHODS = {"minmax": ("minmax", None), "p99999": ("percentile", 99.999), "p9999": ("percentile", 99.99)}
TS = 0.5


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jdump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_jdefault) + "\n", encoding="utf-8")


def _jdefault(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o.relative_to(REPO_ROOT)) if o.is_absolute() and REPO_ROOT in o.parents else str(o)
    raise TypeError(type(o))


def jload(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------
class Data:
    """Fold C with the C-contract de-glitch (slew 1 K/step), physical scaling (as the training runs)."""

    def __init__(self) -> None:
        self.fd = load_fold_data("C", DeglitchSpec("slew", 5, 1.0))
        self.stats = physical_scaling_stats()
        self._cache: dict[int, ProfileInputs] = {}
        self._raw: dict[int, np.ndarray] | None = None

    def inp(self, pid: int) -> ProfileInputs:
        if pid not in self._cache:
            self._cache[pid] = prepare_profile(self.fd.raw[pid], pid, self.stats)
        return self._cache[pid]

    @property
    def train_ids(self) -> tuple[int, ...]:
        return tuple(self.fd.fold.train)

    def raw_original(self, pid: int) -> np.ndarray:
        """Cached profile before the de-glitch (what the M55 receives)."""
        if self._raw is None:
            self._raw = load_profiles()
        return self._raw[pid]


def out_dir(seed: int, kind: str = "v3d") -> Path:
    return OUT_ROOT / (f"sfan_v3d_s{seed}" if kind == "v3d" else "sfan_v3_attention_s0")


def eval_samples(model, data: Data, ids=GATE_IDS, n: int = 1024, seed: int = 0) -> dict[str, np.ndarray]:
    """Real held-out cell inputs (oracle float trajectory of the gate profiles), stratified (extremes + top pm)."""
    pool = se.cell_input_pool(model, [data.inp(p) for p in ids], "oracle", stride=1)
    cs = make_calibration_set({k: pool[k] for k in se.INPUT_NAMES}, n, key=pool["pm"], top_frac=0.02,
                              top_share=0.25, extremes=True, seed=seed)
    return cs.arrays


# ------------------------------------------------------------------------------------------------
# stage: export
# ------------------------------------------------------------------------------------------------
def stage_export(seed: int, data: Data) -> dict:
    d = out_dir(seed)
    model = se.load_sfan(RUNS / DENSE_RUN.format(seed=seed))
    samples = eval_samples(model, data, n=512)
    t0 = time.perf_counter()
    res = se.export_sfan_cell(model, d / f"sfan_v3d_s{seed}_fp32.onnx", check_samples=samples)
    cell_err = se.compare_cell_to_stepnet(model, samples, torch.float64)
    cell_err32 = se.compare_cell_to_stepnet(model, samples, torch.float32)
    out = {
        "seed": seed, "run": DENSE_RUN.format(seed=seed), "onnx": res.path, "bytes": res.path.stat().st_size,
        "inputs": res.inputs, "outputs": res.outputs, "ops": res.ops, "n_nodes": len(load(res.path).graph.node),
        "nodes": [n.name for n in load(res.path).graph.node], "simplified": res.simplified, "notes": res.notes,
        "ort_vs_torch_max_abs": res.max_abs, "float_check": res.float_check,
        "cell_vs_stepnet_fp64": cell_err, "cell_vs_stepnet_fp32": cell_err32,
        "params": model.param_counts(), "n_state": se.StateLayout(model.cfg.K, model.cfg.J, model.cfg.n_corr).n_state,
        "state_layout": se.StateLayout(model.cfg.K, model.cfg.J, model.cfg.n_corr).parts,
        "time_s": time.perf_counter() - t0,
    }
    np.savez(d / "check_samples.npz", **samples)
    jdump(out, d / "export.json")
    log(f"s{seed} export: ops {res.ops}, ORT-vs-torch {res.max_abs:.2e}, cell-vs-stepnet fp64 {cell_err:.1e}")
    return out


# ------------------------------------------------------------------------------------------------
# stage: equiv
# ------------------------------------------------------------------------------------------------
def stage_equiv(seed: int, data: Data) -> dict:
    d = out_dir(seed)
    model = se.load_sfan(RUNS / DENSE_RUN.format(seed=seed))
    consts = se.m55_constants(model)
    ref64, ref32 = se.M55Reference(consts, np.float64), se.M55Reference(consts, np.float32)
    fp32 = d / f"sfan_v3d_s{seed}_fp32.onnx"
    rows, preds = [], {}
    fe_rows = []
    for pid in GATE_IDS:
        inp = data.inp(pid)
        raw = se.raw_sensors(data.raw_original(pid), COLUMNS)
        for dt in (np.float64, np.float32):
            fe = se.front_end(raw, consts, dt)
            fe_rows.append({"pid": pid, "dtype": np.dtype(dt).name,
                            "phi_max_abs": float(np.abs(fe["phi32"].astype(np.float64) - inp.phi).max()),
                            "temps_max_abs": float(np.abs(fe["temps"].astype(np.float64) - inp.temps).max())})
        for init in INITS:
            y0 = inp.y[0] if init == "oracle" else None
            t0 = time.perf_counter()
            r64 = se.replay_profile(fp32, ref64, inp.phi, inp.temps, init, y0)
            t_rep = time.perf_counter() - t0
            r32 = se.replay_profile(fp32, ref32, inp.phi, inp.temps, init, y0)
            yt64, _ = se.torch_profile(model, inp.phi, inp.temps, init, y0, torch.float64)
            yt32, _ = se.torch_profile(model, inp.phi, inp.temps, init, y0, torch.float32)
            y64, y32 = r64.records["y"], r32.records["y"].astype(np.float64)
            dd = y32[:, 0] - y64[:, 0]
            row = {
                "pid": pid, "init": init, "T": len(inp.phi), "hours": len(inp.phi) * TS / 3600,
                "replay_s": t_rep, "us_per_step": t_rep / len(inp.phi) * 1e6,
                "ort_m55f64_vs_torch_f64": float(np.abs(y64 - yt64).max()),
                "ort_m55f64_vs_torch_f64_pm": float(np.abs(y64[:, 0] - yt64[:, 0]).max()),
                "ort_m55f64_vs_torch_f32": float(np.abs(y64 - yt32).max()),
                "ort_m55f64_vs_torch_f32_pm": float(np.abs(y64[:, 0] - yt32[:, 0]).max()),
                "torch_f32_vs_f64": float(np.abs(yt32 - yt64).max()),
                "m55_f32_vs_f64_max_abs": float(np.abs(y32 - y64).max()),
                "m55_f32_vs_f64_pm": float(np.abs(dd).max()),
                "m55_f32_vs_f64_trend": se.trend(dd, TS),
                "linf_pm_replay": float(np.abs(y64[:, 0] - inp.y[:, 0]).max()),
                "linf_pm_torch_f32": float(np.abs(yt32[:, 0] - inp.y[:, 0]).max()),
            }
            rows.append(row)
            preds[f"{pid}_{init}_fp32"] = y64.astype(np.float32)
            preds[f"{pid}_{init}_fp32_m55f32"] = y32.astype(np.float32)
            preds[f"{pid}_{init}_margin"] = r64.records["margin"].astype(np.float32)
            log(f"s{seed} equiv {pid} {init}: ORT+M55f64 vs torch f64 {row['ort_m55f64_vs_torch_f64']:.2e} / "
                f"f32 {row['ort_m55f64_vs_torch_f32']:.2e}; M55 f32-f64 {row['m55_f32_vs_f64_pm']:.3e} K "
                f"({row['us_per_step']:.0f} us/step)")
    # deadband of the float32 boundary-state update: ulp(b) / (2 k_min)
    tau_hi = np.asarray(consts["tau_hi_s"], dtype=np.float64)
    k_min = -math.expm1(-TS / float(tau_hi.max()))
    deadband = {f"{T:g}C": float(np.spacing(np.float32(T)) / (2 * k_min)) for T in (25.0, 60.0, 100.0)}
    out = {"seed": seed, "rows": rows, "front_end": fe_rows, "tau_max_s": float(tau_hi.max()), "k_min": k_min,
           "deadband_f32_k": deadband, "deadband_demo": deadband_demo(fp32, consts)}
    np.savez_compressed(d / "replay_fp32.npz", **preds)
    jdump(out, d / "equiv.json")
    return out


def deadband_demo(fp32: Path, consts: dict, hours: float = 24.0) -> list[dict]:
    """Planted-precision demo (the specification step 7, §14): inputs held constant for ``hours`` (standstill, no current;
    T_c = T_a), states started away from equilibrium; float32 vs float64 M55 update with the same fp32 NPU cell.
    Cases: cool-down 100 -> 25 degC and warm-up 25 -> 100 degC (boundary states start at the other temperature)."""
    T = int(round(hours * 3600 / TS))
    scale = np.asarray(consts["phi_scale"], dtype=np.float64)
    rows = []
    for name, t_start, t_end in (("cool_down_100_to_25", 100.0, 25.0), ("warm_up_25_to_100", 25.0, 100.0)):
        feats = np.zeros((T, len(se.PHI_NAMES)))
        feats[:, se.PHI_NAMES.index("coolant")] = t_end
        feats[:, se.PHI_NAMES.index("ambient")] = min(t_end, 50.0)
        phi = (feats / scale).astype(np.float32)
        temps = np.stack([np.full(T, t_end), np.full(T, min(t_end, 50.0))], axis=1)
        res = {}
        for dt in (np.float64, np.float32):
            ref = se.M55Reference(consts, dt)
            st = ref.init_cold(t_end, min(t_end, 50.0))
            st.x[ref.sl["b"]] = t_start
            r = se.replay_profile(fp32, ref, phi, temps.astype(dt), st, full_record=True)
            res[np.dtype(dt).name] = r
        y64, y32 = res["float64"].records["y"], res["float32"].records["y"].astype(np.float64)
        b64 = res["float64"].records["state"][:, se.StateLayout(int(consts["K"]), int(consts["J"]),
                                                                 int(consts["n_corr"])).slice("b")]
        b32 = res["float32"].records["state"][:, se.StateLayout(int(consts["K"]), int(consts["J"]),
                                                                 int(consts["n_corr"])).slice("b")].astype(np.float64)
        k_end = res["float64"].records["k"][-1]
        rows.append({"case": name, "hours": hours, "T_start": t_start, "T_end": t_end,
                     "y_pm_f64_end": float(y64[-1, 0]), "y_pm_f32_end": float(y32[-1, 0]),
                     "max_abs_dy_pm": float(np.abs(y32[:, 0] - y64[:, 0]).max()),
                     "end_abs_dy_pm": float(abs(y32[-1, 0] - y64[-1, 0])),
                     "end_abs_db": np.abs(b32[-1] - b64[-1]).tolist(),
                     "tau_end_s": (TS / k_end).tolist(),
                     "predicted_deadband_k": (np.spacing(np.float32(t_end)) / (2 * k_end)).tolist()})
        log(f"deadband demo {name}: |dy_pm| end {rows[-1]['end_abs_dy_pm']:.4f} K, max "
            f"{rows[-1]['max_abs_dy_pm']:.4f} K; |db| end {np.round(rows[-1]['end_abs_db'], 4)}")
    return rows


# ------------------------------------------------------------------------------------------------
# stage: quant
# ------------------------------------------------------------------------------------------------
def calibration(model, data: Data, d: Path, n: int = 4096, cold_stride: int = 4) -> tuple[dict, dict, dict]:
    """Calibration set (+ input overrides + info) from the training-profile pool (oracle stride 1, cold stride 4)."""
    tr = [data.inp(p) for p in data.train_ids]
    t0 = time.perf_counter()
    pool_o = se.cell_input_pool(model, tr, "oracle", 1)
    pool_c = se.cell_input_pool(model, tr, "cold", cold_stride)
    pool = {k: np.concatenate([pool_o[k], pool_c[k]]) for k in pool_o}
    t_pool = time.perf_counter() - t0
    cs = make_calibration_set({k: pool[k] for k in se.INPUT_NAMES}, n, key=pool["pm"], top_frac=0.02,
                              top_share=0.25, extremes=True, seed=0)
    overrides, rng = se.input_range_overrides(pool)
    affine = se.input_affine_from_pool(pool, model.cfg.K, model.cfg.J)
    tok = pool["state_tokens"]
    J1 = model.cfg.J + 1
    loss_tok, bnd_tok = np.delete(tok, np.s_[J1 - 1::J1], axis=1), tok[:, J1 - 1::J1]
    info = {
        "n_pool": int(len(pool["pm"])), "n_pool_oracle": int(len(pool_o["pm"])), "n_pool_cold": int(len(pool_c["pm"])),
        "pool_time_s": t_pool, "n_calib": int(len(cs.indices)), "strata": cs.counts,
        "input_ranges": rng,
        "phi_channel_range": {"min": pool["phi"].min(0).tolist(), "max": pool["phi"].max(0).tolist()},
        "loss_token_range": [float(loss_tok.min()), float(loss_tok.max())],
        "boundary_token_range": [float(bnd_tok.min()), float(bnd_tok.max())],
        "calib_pm_mean": float(pool["pm"][cs.indices[cs.indices >= 0]].mean()),
        "pool_pm_mean": float(pool["pm"].mean()),
    }
    np.savez(d / "calib.npz", **cs.arrays, indices=cs.indices)
    # spot check: the pool tokens (forward_profiles aux) == the tokens of an ORT fp32 replay of one profile
    p = min(tr, key=lambda x: x.length)
    ref = se.M55Reference(se.m55_constants(model), np.float64)
    toks: list[np.ndarray] = []

    def feed(st, aux_t, t):
        f = ref.feed(st, aux_t, t)
        toks.append(f["state_tokens"][0])
        return f

    from thermal.export.verify_stateful_ort import stateful_replay
    st0 = ref.init_state("oracle", float(p.temps[0, 0]), float(p.temps[0, 1]), p.y[0])
    stateful_replay(d / f"{d.name}_fp32.onnx", {"phi": p.phi}, st0, lambda s, o, a, t: ref.update(s, o, a, t),
                    state_feed_fn=feed, aux_seq=se.make_aux(p.phi, p.temps.astype(np.float64),
                                                            int(ref.c["copper_phi_index"])))
    pool_p = se.cell_input_pool(model, [p], "oracle", 1)
    info["pool_vs_ort_replay_tokens"] = {"pid": p.pid, "T": p.length,
                                         "max_abs": float(np.abs(np.stack(toks) - pool_p["state_tokens"]).max())}
    eq = affine.apply({k: pool[k] for k in se.INPUT_NAMES})
    info["equalised_ranges"] = {k: [float(v.min()), float(v.max())] for k, v in eq.items()}
    return cs.arrays, overrides, info, affine


def quantize_a16(fp32_pre: Path, calib: dict, out: Path, patterns, overrides) -> Path:
    """Diagnostic only (not a deliverable): the same recipe with 16-bit activations (QInt16, weights int8 per
    channel) -- how much activation precision the int8 gate needs (the specification escape hatch w8a16)."""
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from thermal.export.quantize import BASE_EXTRA_OPTIONS, SampleReader, default_op_types_to_quantize, \
        resolve_node_patterns

    excl = resolve_node_patterns(fp32_pre, patterns) if patterns else []
    ov = {k: [{kk: np.float32(vv) for kk, vv in d.items()} for d in v] for k, v in overrides.items()}
    quantize_static(str(fp32_pre), str(out), SampleReader(calib), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt16, weight_type=QuantType.QInt8,
                    op_types_to_quantize=default_op_types_to_quantize(("Tanh",)), per_channel=True,
                    reduce_range=False, calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=excl,
                    extra_options={**BASE_EXTRA_OPTIONS, "TensorQuantOverrides": ov})
    return out


def stage_quant(seed: int, data: Data) -> dict:
    d = out_dir(seed)
    model = se.load_sfan(RUNS / DENSE_RUN.format(seed=seed))
    fp32 = d / f"sfan_v3d_s{seed}_fp32.onnx"
    calib, overrides, info, affine = calibration(model, data, d)
    np.savez(d / "affine.npz", **affine.constants())
    log(f"s{seed} calibration: pool {info['n_pool']}, set {info['n_calib']} {info['strata']}, ranges "
        f"{info['input_ranges']}, pool-vs-ORT tokens {info['pool_vs_ort_replay_tokens']['max_abs']:.1e}")
    ev = eval_samples(model, data, n=1024, seed=1)                  # held-out real rows (gate profiles)
    np.savez(d / "eval_samples.npz", **ev)
    variants = {}
    for scope, patterns in se.SCOPES.items():
        for mname, (method, pct) in METHODS.items():
            name = f"int8_{scope}_{mname}"
            out = d / f"sfan_v3d_s{seed}_{name}.onnx"
            q = quantize_qdq_int8(fp32, calib, out, calibrate=method, percentile=pct or 99.999,
                                  exclude_patterns=patterns, tensor_quant_overrides=overrides)
            (d / f"{out.stem}_qdq_table.txt").write_text(format_qdq_table(q.qdq_rows) + "\n", encoding="utf-8")
            summ = se.qdq_summary(out)
            cmp_ = compare_float_int8(fp32, out, ev)
            variants[name] = {
                "scope": scope, "method": mname, "onnx": out, "bytes": out.stat().st_size, "patterns": list(patterns),
                "excluded": q.nodes_to_exclude, "ops": q.ops, "float_nodes": summ["float_nodes"],
                "n_q": summ["n_q"], "n_dq": summ["n_dq"], "qdq_problems": q.qdq_problems, "warnings": q.warnings,
                "preprocess": {"optimized": q.preprocess.optimized, "note": q.preprocess.note} if q.preprocess else None,
                "settings": {k: v for k, v in q.settings.items() if k != "op_types_to_quantize"},
                "compare": {k: {kk: v[kk] for kk in ("max_abs", "mean_abs", "cos", "lsb", "max_abs_lsb")}
                            | {"fused_max_abs": v["info"]["max_abs"]} for k, v in cmp_["outputs"].items()},
                "sqnr_db": se.output_sqnr(fp32, out, ev),
                "qdq_rows": len(q.qdq_rows),
            }
            log(f"s{seed} {name}: excluded {q.nodes_to_exclude}, float nodes {summ['float_nodes']}, "
                + ", ".join(f"{k} {v['max_abs']:.2e}/{v['cos']:.6f}" for k, v in variants[name]["compare"].items()))
    # input-equalised family (exact reparametrisation of the two NPU inputs, sfan_export.equalized_net)
    fp32_eq = d / f"sfan_v3d_s{seed}_eq_fp32.onnx"
    ev_eq = affine.apply(ev)
    res_eq = se.export_sfan_cell(model, fp32_eq, check_samples=ev_eq, affine=affine)
    calib_eq = affine.apply(calib)
    ov_eq = {k: [{"rmin": np.float32(-1.0), "rmax": np.float32(1.0)}] for k in se.INPUT_NAMES}
    y_plain = run_samples(make_session(fp32), ev)
    y_eq = run_samples(make_session(fp32_eq), ev_eq)
    info["eq_fp32_vs_fp32_max_abs"] = max(float(np.abs(y_plain[k] - y_eq[k]).max()) for k in y_plain)
    info["eq_fp32_ops"] = res_eq.ops
    for scope, patterns in se.SCOPES.items():
        name = f"eq_int8_{scope}_minmax"
        out = d / f"sfan_v3d_s{seed}_{name}.onnx"
        q = quantize_qdq_int8(fp32_eq, calib_eq, out, calibrate="minmax", exclude_patterns=patterns,
                              tensor_quant_overrides=ov_eq)
        (d / f"{out.stem}_qdq_table.txt").write_text(format_qdq_table(q.qdq_rows) + "\n", encoding="utf-8")
        summ = se.qdq_summary(out)
        cmp_ = compare_float_int8(fp32_eq, out, ev_eq)
        variants[name] = {
            "scope": scope, "method": "minmax", "affine": True, "fp32": fp32_eq, "onnx": out,
            "bytes": out.stat().st_size, "patterns": list(patterns), "excluded": q.nodes_to_exclude, "ops": q.ops,
            "float_nodes": summ["float_nodes"], "n_q": summ["n_q"], "n_dq": summ["n_dq"],
            "qdq_problems": q.qdq_problems, "warnings": q.warnings,
            "preprocess": {"optimized": q.preprocess.optimized, "note": q.preprocess.note} if q.preprocess else None,
            "settings": {k: v for k, v in q.settings.items() if k != "op_types_to_quantize"},
            "compare": {k: {kk: v[kk] for kk in ("max_abs", "mean_abs", "cos", "lsb", "max_abs_lsb")}
                        | {"fused_max_abs": v["info"]["max_abs"]} for k, v in cmp_["outputs"].items()},
            "sqnr_db": se.output_sqnr(fp32_eq, out, ev_eq), "qdq_rows": len(q.qdq_rows),
        }
        log(f"s{seed} {name}: float nodes {summ['float_nodes']}, "
            + ", ".join(f"{k} {v['max_abs']:.2e}/{v['cos']:.6f}" for k, v in variants[name]["compare"].items()))
    # a16 diagnostics (16-bit activations): plain and equalised full scope
    for name, src, cal, ov, evs, aff in (("a16_full_minmax", fp32, calib, overrides, ev, False),
                                         ("eq_a16_full_minmax", fp32_eq, calib_eq, ov_eq, ev_eq, True)):
        pre = d / f"sfan_v3d_s{seed}_{'eq_' if aff else ''}int8_full_int8_minmax_fp32_pre.onnx"
        out = quantize_a16(pre, cal, d / f"sfan_v3d_s{seed}_{name}.onnx", (), ov)
        cmp_ = compare_float_int8(src, out, evs, info_mode=None)
        variants[name] = {"scope": "full_int8", "method": "minmax", "a16": True, "affine": aff, "fp32": src,
                          "onnx": out, "bytes": out.stat().st_size, "diagnostic": True,
                          "compare": {k: {kk: v[kk] for kk in ("max_abs", "mean_abs", "cos")}
                                      for k, v in cmp_["outputs"].items()},
                          "sqnr_db": se.output_sqnr(src, out, evs)}
        log(f"s{seed} {name}: " + ", ".join(f"{k} {v['max_abs']:.2e}" for k, v in variants[name]["compare"].items()))
    for name in ("int8_full_int8_minmax", "int8_hybrid_minmax", "int8_head_float_minmax", "a16_full_minmax"):
        v = variants[name]
        pre = d / f"sfan_v3d_s{seed}_int8_{v['scope']}_minmax_fp32_pre.onnx"
        v["per_tensor_sqnr_db"] = se.per_tensor_sqnr(pre, v["onnx"], ev, d / "_sqnr_tmp")
    shutil.rmtree(d / "_sqnr_tmp", ignore_errors=True)
    out = {"seed": seed, "calibration": info, "overrides": overrides, "variants": variants}
    jdump(out, d / "quant.json")
    return out


# ------------------------------------------------------------------------------------------------
# stage: gate
# ------------------------------------------------------------------------------------------------
def refs_for(model, d: Path) -> dict[bool, Any]:
    """float64 M55 references without / with the input equalisation of ``affine.npz``."""
    out = {False: se.M55Reference(se.m55_constants(model), np.float64)}
    if (d / "affine.npz").exists():
        z = dict(np.load(d / "affine.npz"))
        aff = se.InputAffine(z["npu_phi_offset"], z["npu_phi_scale"], z["npu_tok_offset"], z["npu_tok_scale"])
        out[True] = se.M55Reference(se.m55_constants(model, affine=aff), np.float64)
    return out


def stage_gate(seed: int, data: Data, variants: str | None = None, diag: bool = True) -> dict:
    import re

    d = out_dir(seed)
    model = se.load_sfan(RUNS / DENSE_RUN.format(seed=seed))
    refs = refs_for(model, d)
    fp32_preds = dict(np.load(d / "replay_fp32.npz"))
    quant = jload(d / "quant.json")
    names = [n for n in quant["variants"] if variants is None or re.search(variants, n)]
    old = jload(d / "gate.json") if (d / "gate.json").exists() else {"rows": [], "summary": {}}
    rows = [r for r in old["rows"] if r["variant"] not in names and r["variant"] in quant["variants"]]
    preds = dict(np.load(d / "replay_int8.npz")) if (d / "replay_int8.npz").exists() else {}
    for name in names:
        onnx_path = REPO_ROOT / quant["variants"][name]["onnx"]
        ref = refs[bool(quant["variants"][name].get("affine", False))]
        for pid in GATE_IDS:
            inp = data.inp(pid)
            for init in INITS:
                y0 = inp.y[0] if init == "oracle" else None
                r = se.replay_profile(onnx_path, ref, inp.phi, inp.temps, init, y0)
                yq = r.records["y"]
                g = se.gate_metrics(inp.y[:, 0], fp32_preds[f"{pid}_{init}_fp32"], yq)
                g["margin_max_abs_diff"] = float(np.abs(r.records["margin"] - fp32_preds[f"{pid}_{init}_margin"]).max())
                rows.append({"variant": name, "pid": pid, "init": init, **g})
                preds[f"{name}_{pid}_{init}"] = yq.astype(np.float32)
        sub = [r for r in rows if r["variant"] == name]
        log(f"s{seed} gate {name}: pass {all(r['pass'] for r in sub)}; worst dLinf "
            f"{max(r['d_linf'] for r in sub):.3f} K, worst |dy| {max(r['max_abs_diff'] for r in sub):.3f} K, "
            f"worst trend {max(abs(r['trend_k']) for r in sub):.3f} K")
    summary = {}
    for name in dict.fromkeys(r["variant"] for r in rows):
        sub = [r for r in rows if r["variant"] == name]
        summary[name] = {"pass": all(r["pass"] for r in sub),
                         "pass_d_linf": all(r["pass_d_linf"] for r in sub),
                         "pass_diff": all(r["pass_diff"] for r in sub),
                         "pass_trend": all(r["pass_trend"] for r in sub),
                         "pass_growth": all(se.growth_ok(r) for r in sub),
                         "pass_with_growth": all(r["pass_d_linf"] and r["pass_diff"] and se.growth_ok(r) for r in sub),
                         "n_rows": len(sub),
                         "worst_d_linf": max(r["d_linf"] for r in sub),
                         "worst_max_abs_diff": max(r["max_abs_diff"] for r in sub),
                         "worst_trend_k": max(abs(r["trend_k"]) for r in sub),
                         "worst_rows_max_abs_diff": np.max([r["max_abs_diff_rows"] for r in sub], axis=0).tolist(),
                         "mean_abs_diff": float(np.mean([r["mean_abs_diff"] for r in sub]))}
    out = {"seed": seed, "rows": rows, "summary": summary, "attribution": old.get("attribution", [])}
    if diag:
        done = {(r["variant"], tuple(r["int8_outputs"]), r["pid"]) for r in out["attribution"]}
        new_rows = attribution(seed, data, quant, refs, fp32_preds, [n for n in names if not n.startswith("a16")
                                                                       and "a16" not in n], done)
        out["attribution"] = out["attribution"] + new_rows
    np.savez_compressed(d / "replay_int8.npz", **preds)
    jdump(out, d / "gate.json")
    return out


def attribution(seed: int, data: Data, quant: dict, refs, fp32_preds, names: list[str],
                done: set | None = None) -> list[dict]:
    """fp32 cell with ONE output taken from the int8 cell: which output's quantisation error drives the stateful
    error (profiles 20 and 53, oracle; the full-int8 and hybrid MinMax cells of each family)."""
    d = out_dir(seed)
    rows = []
    done = done or set()
    for name in [n for n in ("int8_full_int8_minmax", "int8_hybrid_minmax", "eq_int8_full_int8_minmax",
                             "eq_int8_hybrid_minmax") if n in names]:
        v = quant["variants"][name]
        q = REPO_ROOT / v["onnx"]
        fp32 = REPO_ROOT / v["fp32"] if v.get("fp32") else d / f"sfan_v3d_s{seed}_fp32.onnx"
        ref = refs[bool(v.get("affine", False))]
        for outs in (("P",), ("g",), ("rho",), ("mu",), ("P", "g")):
            for pid in (20, 53):
                if (name, outs, pid) in done:
                    continue
                inp = data.inp(pid)
                r = se.replay_profile(se.mixed_step_fn(fp32, q, outs), ref, inp.phi, inp.temps, "oracle", inp.y[0])
                dy = r.records["y"][:, 0] - fp32_preds[f"{pid}_oracle_fp32"][:, 0]
                rows.append({"variant": name, "int8_outputs": list(outs), "pid": pid,
                             "max_abs_diff": float(np.abs(dy).max()), "mean_diff": float(dy.mean())})
        log(f"s{seed} attribution {name}: " + ", ".join(
            f"{'+'.join(r['int8_outputs'])}@{r['pid']} {r['max_abs_diff']:.3f}" for r in rows if r["variant"] == name))
    return rows


# ------------------------------------------------------------------------------------------------
# stage: attention (for the record)
# ------------------------------------------------------------------------------------------------
def stage_attention(data: Data) -> dict:
    d = out_dir(0, "att")
    model = se.load_sfan(RUNS / ATT_RUN)
    ev = eval_samples(model, data, n=512)
    fp32 = d / "sfan_v3_attention_s0_fp32.onnx"
    res = se.export_sfan_cell(model, fp32, check_samples=ev)
    out: dict[str, Any] = {"run": ATT_RUN, "onnx": fp32, "ops": res.ops, "bytes": fp32.stat().st_size,
                           "nodes": [n.name for n in load(fp32).graph.node], "simplified": res.simplified,
                           "ort_vs_torch_max_abs": res.max_abs,
                           "cell_vs_stepnet_fp64": se.compare_cell_to_stepnet(model, ev, torch.float64),
                           "params": model.param_counts()}
    tr = [data.inp(p) for p in data.train_ids]
    pool = se.cell_input_pool(model, tr, "oracle", 2)
    cs = make_calibration_set({k: pool[k] for k in se.INPUT_NAMES}, 4096, key=pool["pm"], top_frac=0.02,
                              top_share=0.25, extremes=True, seed=0)
    overrides, rng = se.input_range_overrides(pool)
    out["input_ranges"] = rng
    ref = se.M55Reference(se.m55_constants(model), np.float64)
    fp32_y = {}
    for pid in GATE_IDS:
        inp = data.inp(pid)
        r = se.replay_profile(fp32, ref, inp.phi, inp.temps, "oracle", inp.y[0])
        yt, _ = se.torch_profile(model, inp.phi, inp.temps, "oracle", inp.y[0], torch.float64)
        fp32_y[pid] = r.records["y"]
        out.setdefault("equiv_vs_torch_f64", {})[pid] = float(np.abs(r.records["y"] - yt).max())
    out["variants"] = {}
    for scope, patterns in se.SCOPES_ATTENTION.items():
        q_path = d / f"sfan_v3_attention_s0_int8_{scope}_minmax.onnx"
        q = quantize_qdq_int8(fp32, cs.arrays, q_path, calibrate="minmax", exclude_patterns=patterns,
                              tensor_quant_overrides=overrides)
        (d / f"{q_path.stem}_qdq_table.txt").write_text(format_qdq_table(q.qdq_rows) + "\n", encoding="utf-8")
        cmp_ = compare_float_int8(fp32, q_path, ev)
        gate = []
        for pid in GATE_IDS:
            inp = data.inp(pid)
            r = se.replay_profile(q_path, ref, inp.phi, inp.temps, "oracle", inp.y[0])
            gate.append({"pid": pid, **se.gate_metrics(inp.y[:, 0], fp32_y[pid], r.records["y"])})
        out["variants"][scope] = {
            "onnx": q_path, "ops": q.ops, "excluded": q.nodes_to_exclude, "float_nodes": se.float_compute_nodes(q_path),
            "warnings": q.warnings, "preprocess": q.preprocess.note if q.preprocess else None,
            "compare": {k: {kk: v[kk] for kk in ("max_abs", "cos", "max_abs_lsb")} for k, v in cmp_["outputs"].items()},
            "gate_oracle": gate, "pass": all(g["pass"] for g in gate),
            "worst_max_abs_diff": max(g["max_abs_diff"] for g in gate),
            "worst_d_linf": max(g["d_linf"] for g in gate)}
        log(f"attention {scope}: ops {q.ops}; gate pass {out['variants'][scope]['pass']}, worst |dy| "
            f"{out['variants'][scope]['worst_max_abs_diff']:.3f} K")
    jdump(out, d / "attention.json")
    return out


# ------------------------------------------------------------------------------------------------
# stage: package
# ------------------------------------------------------------------------------------------------
def choose(gate: dict, quant: dict, other_seeds: dict[int, dict] | None = None) -> dict:
    """Packaged variant per scope = MinMax (plan default; Percentile 99.999 / 99.99 clip < 1-2 values per tail at
    N = 4096 calibration rows, so the three methods are the same calibration up to noise -- see the report);
    equalised and a16 variants are diagnostics. Recommended build = the first int8 scope passing the pre-registered
    gate on every gated seed (full, readout-hybrid, head-float), else ``m55_fp32`` (the reference itself)."""
    best = {scope: f"int8_{scope}_minmax" for scope in se.SCOPES if f"int8_{scope}_minmax" in gate["summary"]}
    seeds = {0: gate, **(other_seeds or {})}
    per_seed = {scope: {s: g["summary"][v] for s, g in seeds.items() if v in g["summary"]} for scope, v in best.items()}
    passing = [sc for sc in ("full_int8", "hybrid", "head_float")
               if sc in per_seed and all(v["pass"] for v in per_seed[sc].values())]
    rec = passing[0] if passing else "m55_fp32"
    hf = per_seed.get("head_float", {})
    return {"best_per_scope": best, "recommended_scope": rec, "passing_scopes": passing,
            "npu_candidate": best.get("head_float"),
            "per_seed": {sc: {str(s): {k: v[k] for k in ("pass", "pass_d_linf", "pass_diff", "pass_trend",
                                                          "pass_growth", "worst_d_linf", "worst_max_abs_diff",
                                                          "worst_trend_k")} for s, v in d.items()}
                         for sc, d in per_seed.items()},
            "npu_candidate_conditional_pass_all_seeds": bool(hf) and all(v["pass_with_growth"] for v in hf.values())}


def c_test_vectors(seed: int, data: Data, model, consts: dict, fp32: Path, pid: int = 60, n_steps: int = 1200
                   ) -> dict[str, np.ndarray]:
    """Raw sensors of the first ``n_steps`` of profile ``pid`` (cold start) -> expected front-end, NPU cell I/O
    (fp32 ONNX), poles, states (fp64 M55) and outputs at every step; plus the float32-M55 alternates."""
    raw = se.raw_sensors(data.raw_original(pid), COLUMNS)[:n_steps]
    fe64 = se.front_end(raw, consts, np.float64)
    fe32 = se.front_end(raw, consts, np.float32)
    vec: dict[str, np.ndarray] = {"raw": raw.astype(np.float32), "temps_deglitched": fe64["temps"],
                                  "features": fe64["features"], "phi": fe64["phi32"],
                                  "temps_deglitched_f32": fe32["temps"], "phi_f32frontend": fe32["phi32"]}
    for dt, suffix in ((np.float64, ""), (np.float32, "_m55f32")):
        ref = se.M55Reference(consts, dt)
        st0 = ref.init_state("cold", float(fe64["temps"][0, 0]), float(fe64["temps"][0, 1]))
        toks: list[np.ndarray] = []

        def feed(st, aux_t, t, ref=ref):
            f = ref.feed(st, aux_t, t)
            toks.append(f["state_tokens"][0])
            return f

        from thermal.export.verify_stateful_ort import stateful_replay
        r = stateful_replay(fp32, {"phi": fe64["phi32"]}, st0,
                            lambda s, o, a, t, ref=ref: ref.update(s, o, a, t, full_record=True),
                            state_feed_fn=feed, aux_seq=se.make_aux(fe64["phi32"], fe64["temps"].astype(dt),
                                                                    int(consts["copper_phi_index"])))
        if suffix == "":
            state = r.records["state"]
            vec.update({"state_prev": np.concatenate([st0.x[None], state[:-1]]),
                        "pending_prev": (np.arange(n_steps) > 0).astype(np.float32),
                        "state_tokens": np.stack(toks), "P": r.outputs["P"], "g": r.outputs["g"],
                        "rho": r.outputs["rho"], "mu": r.outputs["mu"], "k_poles": r.records["k"],
                        "t_boundary": r.records["tb"], "state": state, "y": r.records["y"],
                        "margin": r.records["margin"], "y_upper": r.records["y_upper"]})
        else:
            vec.update({"state_m55f32": r.records["state"], "y_m55f32": r.records["y"]})
    return vec


def stage_package(data: Data, seed: int = 0) -> dict:
    d = out_dir(seed)
    PKG.mkdir(parents=True, exist_ok=True)
    model = se.load_sfan(RUNS / DENSE_RUN.format(seed=seed))
    exp, eq, quant, gate = (jload(d / f"{s}.json") for s in ("export", "equiv", "quant", "gate"))
    others = {s: jload(out_dir(s) / "gate.json") for s in (1, 2) if s != seed and (out_dir(s) / "gate.json").exists()}
    ch = choose(gate, quant, others)
    files: dict[str, Path] = {}
    stem = f"sfan_v3d_s{seed}"
    files["fp32"] = PKG / f"{stem}_fp32.onnx"
    shutil.copyfile(d / f"{stem}_fp32.onnx", files["fp32"])
    shutil.copyfile(d / f"{stem}_fp32.meta.json", PKG / f"{stem}_fp32.meta.json")
    # package names vs SCOPES: int8_hybrid = 'head_float' (plan A-int8-hybrid / probe P1h analogue: the whole
    # correction head float, loss net + schedule int8 on the NPU); int8_hybrid_readout = 'hybrid' (readout-only float,
    # the §18 alternative 'head int8 + readout float'); int8_full = 'full_int8'.
    for scope, key in (("full_int8", "int8_full"), ("head_float", "int8_hybrid"), ("hybrid", "int8_hybrid_readout")):
        v = ch["best_per_scope"][scope]
        files[key] = PKG / f"{stem}_{key}.onnx"
        shutil.copyfile(REPO_ROOT / quant["variants"][v]["onnx"], files[key])
        shutil.copyfile(d / f"{stem}_{v}_qdq_table.txt", PKG / f"{stem}_{key}_qdq_table.txt")
    # constants header
    consts = se.m55_constants(model)
    hdr = PKG / f"{stem}_constants.h"
    write_constants_header(consts, hdr, "SFAN", description=(
        f"SFAN v3d (seed {seed}) M55 constants: run {DENSE_RUN.format(seed=seed)}, generated by "
        "scripts/07_export_sfan.py (src/thermal/export/sfan_export.py). Compute the poles and the state update in "
        "double: log a = -Ts*exp(-(log_tau0 + beta*g)), k = -expm1(log a)."), comments=se.CONSTANT_COMMENTS)
    back = read_header_constants(hdr)
    hdr_ok = all(np.array_equal(np.asarray(back[f"SFAN_{c_identifier(k)}"], dtype=np.float64).ravel(),
                                np.asarray(v, dtype=np.float64).ravel()) for k, v in consts.items())
    # golden -vi files: 256 real (phi, tokens) rows from the oracle replays of the gate profiles
    golden = eval_samples(model, data, n=256, seed=7)
    valio = {}
    for key in ("fp32", "int8_full", "int8_hybrid", "int8_hybrid_readout"):
        outs = run_samples(make_session(files[key], "ORT_DISABLE_ALL"), golden)
        valio[key] = write_valio_npz(golden, outs, PKG / f"{stem}_{key}_valio.npz", onnx_path=files[key])
    vx, vy = read_valio_npz(valio["int8_hybrid"])
    # C test vectors (profile 60, first 10 min, cold start: coolant dip 14 K + ambient dip 8.6 K)
    vec = c_test_vectors(seed, data, model, consts, files["fp32"])
    names = {"raw": list(se.RAW_SENSOR_NAMES), "temps_deglitched": ["coolant", "ambient"],
             "features": list(se.PHI_NAMES), "phi": list(se.PHI_NAMES), "y": list(TARGET_COLUMNS),
             "y_m55f32": list(TARGET_COLUMNS)}
    write_test_vectors(OUT_ROOT / stem / f"{stem}_c_test_p60_10min", vec, "SFAN_TV", channel_names=names,
                       description="SFAN v3d M55 test vectors: profile 60, steps 0..1199, cold start")
    # package npz at full precision: M55-computed quantities float64, NPU I/O and raw sensors float32
    f64 = {"temps_deglitched", "features", "state_prev", "k_poles", "t_boundary", "state", "y", "margin", "y_upper"}
    np.savez_compressed(PKG / f"{stem}_c_test_p60_10min.npz",
                        **{k: np.asarray(v, dtype=np.float64 if k in f64 else np.float32) for k, v in vec.items()},
                        **{f"names__{k}": np.array(v) for k, v in names.items()})
    small = {k: v[:120] for k, v in vec.items() if k not in ("features", "state_m55f32", "y_m55f32",
                                                               "temps_deglitched_f32", "phi_f32frontend")}
    write_test_vectors(PKG / f"{stem}_c_test_p60_1min", small, "SFAN_TV", channel_names=names,
                       description="SFAN v3d M55 test vectors: profile 60, steps 0..119 (first minute), cold start")
    # Neural-ART ladder profiles
    prof = stedgeai.write_neural_art_profiles(PKG / "sfan_neuralart_ladder.json")
    sizes = {p.name: p.stat().st_size for p in sorted(PKG.iterdir()) if p.is_file()}
    out = {"seed": seed, "choice": ch, "files": {k: v for k, v in files.items()}, "header": hdr,
           "header_roundtrip_exact": hdr_ok, "valio": valio, "valio_shapes": [list(a.shape) for a in vx + vy],
           "c_test": {"pid": 60, "steps": 1200, "keys": sorted(vec)}, "ladder_json": prof, "sizes": sizes,
           "total_bytes": int(sum(sizes.values()))}
    jdump(out, d / "package.json")
    write_readme(seed, ch, exp, quant, gate, files, valio, prof)
    collect(seed)
    log(f"package: {ch}, {out['total_bytes'] / 1e6:.2f} MB in reports/export")
    return out


def write_readme(seed: int, ch: dict, exp: dict, quant: dict, gate: dict, files: dict, valio: dict, prof: Path) -> None:
    stem = f"sfan_v3d_s{seed}"
    rel = lambda p: f"reports/export/{Path(p).name}"  # noqa: E731
    io_kw = dict(profile="base", profile_json=rel(prof), desc="serial:<port>:921600")

    def cmds(build: str, key: str, tag: str) -> dict[str, str]:
        return {kind: stedgeai.render_command(kind, build, rel(files[key]), workspace=f"st_ai_ws/{tag}",
                                              output=f"st_ai_output/{tag}",
                                              valio=rel(valio[key]) if kind == "validate" else None, **io_kw)
                for kind in ("analyze", "generate", "validate")}

    builds = [("m55_fp32", "fp32", "m55_fp32",
               "fp32 cell on the Cortex-M55 only -- the float reference and, after the step-7b gate, the recommended "
               "deployment build (the only one that meets the gate)"),
              ("m55_int8", "int8_hybrid", "m55_int8",
               "the int8 hybrid file on the M55 only (no NPU): bit-exact with onnxruntime per community reports; "
               "separates quantisation error from NPU miscompilation"),
              ("npu_hybrid", "int8_hybrid", "npu_hybrid",
               "int8 loss net + schedule on the Neural-ART NPU, float correction head as M55 SW epochs")]
    extra = [("npu_hybrid", "int8_full", "npu_full", "optional: full int8 on the NPU (fails the int8 gate; for "
              "the NPU-vs-ORT comparison and the epoch table only)"),
             ("npu_hybrid", "int8_hybrid_readout", "npu_hybrid_readout", "optional: readout-only float on the NPU "
              "(fails the int8 gate; the §18 'head int8 + readout float' candidate)")]
    ladder = stedgeai.ladder_commands("generate", rel(files["int8_hybrid"]), profile_json=rel(prof),
                                      workspace="st_ai_ws/ladder", output="st_ai_output/ladder")
    g_rows = []
    for scope, key in (("full_int8", "int8_full"), ("hybrid", "int8_hybrid_readout"), ("head_float", "int8_hybrid")):
        for sd, v in sorted(ch["per_seed"][scope].items()):
            g_rows.append(f"| `{key}` ({scope}, MinMax) | {sd} | {v['worst_d_linf']:.3f} | {v['worst_max_abs_diff']:.3f} | "
                          f"{v['worst_trend_k']:.3f} | {'yes' if v['pass_growth'] else 'no'} | "
                          f"{'PASS' if v['pass'] else 'fail'} |")
    lines = [
        f"# SFAN v3d (seed {seed}) -- STM32N6 deployment package",
        "",
        "Generated by `python -I scripts/07_export_sfan.py --stages package` (step 7b); full results in",
        "`reports/step7b_export.md` and `reports/export/step7b_results.json`. ST Edge AI Core **4.1.0** (`stedgeai`),",
        "board **STM32N6570-DK**.",
        "",
        "## Verdict of the int8 gate (plan §7; fold-C test G + 58 + 71, oracle and cold init, 14 replays per file)",
        "",
        "| file (scope, calibration) | seed | worst ΔL∞ [K] (≤ 0.2) | worst ‖ŷ_int8 − ŷ_fp32‖∞ [K] (≤ 0.3) | worst OLS trend [K] (≤ 0.1) | no growth | gate |",
        "|---|---|---:|---:|---:|---|---|",
        *g_rows,
        "",
        f"**Recommended deployment build: `{ch['recommended_scope']}`** -- no post-training-quantised int8 cell passes the "
        "pre-registered gate (seed 0: 14 replays per file; seeds 1-2: the MinMax files). The closest int8 cell is the "
        "hybrid (`{0}_int8_hybrid.onnx`: loss net + schedule int8 on the NPU, whole correction head float): on seed 0 it "
        "meets ΔL∞ and |Δŷ| (0.299 K, at the limit) and its difference does not grow, but it fails the OLS-trend "
        "criterion, and on seeds 1 and 2 it exceeds |Δŷ| (0.37 / 0.53 K). The int8 files are board-validation "
        "deliverables (NPU vs ORT within 1 LSB, epoch tables, timing), not the deployed estimator; QAT is proposed in "
        "the report.".format(stem),
        "",
        "## Files",
        "",
        "| file | what |",
        "|---|---|",
        f"| `{stem}_fp32.onnx` (+ `.meta.json`) | fp32 per-step cell (opset 21, IR 10): inputs `phi` [1,14], `state_tokens` "
        "[1,56]; outputs `P` [1,5], `g` [1,8], `rho` [1,4], `mu` [1,1]; ops Gemm 7, Tanh 4, Sigmoid 2, Add 1 |",
        f"| `{stem}_int8_hybrid.onnx` | int8 QDQ, correction head (`/head/*`: 2 Gemm, Add, Tanh, readout Gemms, rho Tanh, "
        "mu Sigmoid) float = plan A-int8-hybrid / probe-P1h analogue (step-7b scope `head_float`) |",
        f"| `{stem}_int8_full.onnx` | int8 QDQ, every node quantised (scope `full_int8`, MinMax) |",
        f"| `{stem}_int8_hybrid_readout.onnx` | int8 QDQ, only the readout Gemms + rho/mu activations float (scope "
        "`hybrid`) |",
        f"| `{stem}_*_qdq_table.txt` | Q/DQ table of each int8 file (axis audit: every row `ok`) |",
        f"| `{stem}_<file>_valio.npz` | `stedgeai validate -vi` files, one per ONNX file: 256 REAL (phi, state_tokens) rows "
        "from the fp32 replays of fold-C test G + 58 + 71 (oracle init; per-channel extremes + top-2 % pm + uniform), "
        "outputs = that same file in onnxruntime `ORT_DISABLE_ALL` (keys `m_inputs_1..2`, `m_outputs_1..4`, graph "
        "order) |",
        f"| `{stem}_constants.h` | M55 constants (log tau0 / tau0, beta, schedule limits, Ts, R, pi, sigma(eta), r_max, "
        "M_max, k_r, token scale, phi scaling + physical limits, omega0, de-glitch slew, state offsets) + "
        "fingerprint; the correction head is inside the generated network in all builds |",
        f"| `{stem}_c_test_p60_10min.npz` | C test vectors: raw sensors of profile 60, steps 0..1199 (cold start; coolant "
        "dip 14 K and ambient dip 8.6 K inside), expected de-glitched temps, features, phi, the state before each step "
        "(`state_prev`, `pending_prev`), NPU tokens and fp32 outputs, poles k, T_b, states (73) and outputs at every "
        "step (float64 M55, stored float64; NPU I/O and raw float32; `*_m55f32` = float32 M55; `*_f32frontend` = float32 "
        "front-end) |",
        f"| `{stem}_c_test_p60_1min.{{npz,h}}` | the first 120 steps as a C header (`SFAN_TV_*`, float32-rounded values: "
        "compare states with abs 2e-5 K against the header); the full 10-min header is "
        f"`models/export/{stem}/{stem}_c_test_p60_10min.h` (6.5 MB, git-ignored) |",
        "| `sfan_neuralart_ladder.json` | custom Neural-ART profiles, one per mismatch-ladder rung (`base`, "
        "`disable_hw_softmax`, `disable_hw_matmul`, `disable_dilation_split`, `no_epoch_controller`, `optimization_1`, "
        "`optimization_0`) |",
        "",
        "The M55 part (front-end, poles, state update, spine, outputs) is hand-written C following "
        "`src/thermal/export/sfan_export.py` (`M55Reference`, `front_end`) with the constants header; run the state "
        "update in **double** (plan §14; float32 deadband up to 0.03 K on long holds, measured in the report). "
        "[unverified] that the board toolchain enables the M55 double-precision FPU (check `__ARM_FP & 0x8`).",
        "",
        "## Before the first command",
        "",
        "1. Edit `sfan_neuralart_ladder.json`: replace `./mpools/stm32n6.mpool` by the absolute path of the "
        "`stm32n6.mpool` of the installed 4.1.0 (the one referenced by its `user_neuralart.json`), and diff the `base` "
        "options against the installed `default` profile (`--native-float` is mandatory on the N6; the file carries "
        "the options captured in the Developer Cloud).",
        "2. Serial descriptor: the port and baud rate of the flashed validation firmware (`serial:<port>:921600` below; "
        "the DC farm used 115200).",
        "3. `--mode target` needs the board flashed with the validation firmware built from the `generate` output of the "
        "same model, build and profile. Keep the C name `network`.",
        "4. [unverified] whether `validate -vi` uses the `m_outputs_*` arrays as the reference for its metrics or only "
        "the inputs (it always reports the X-cross vs the original model run on the host); the outputs are the ORT "
        "`ORT_DISABLE_ALL` reference either way (plan §13 '1 LSB' gate). `--optimize.export_hybrid True` is copied "
        "from the DC captures (meaning not documented in what was read).",
        "",
        "## Builds, in this order (plan §7: M55-only references first, then the NPU)",
        "",
    ]
    for build, key, tag, desc in builds + extra:
        c = cmds(build, key, tag)
        lines += [f"### {tag}: {desc}", "", "```bash", c["analyze"], c["generate"], c["validate"], "```", ""]
    lines += [
        "Acceptance on the board (plan §10/§13): `validate` outputs within 1 LSB of the `-vi` reference "
        "(`ORT_DISABLE_ALL`) for the int8 files on `m55_int8` and the NPU; the fp32 file within float rounding. Analyze "
        "epoch table of `npu_hybrid`: the 8 float head nodes (`/head/fc_phi/Gemm`, `/head/fc_tok/Gemm`, `/head/Add`, "
        "`/head/Tanh`, `/head/out_rho/Gemm`, `/head/out_rho/Tanh`, `/head/out_mu/Gemm`, `/head/out_mu/Sigmoid`) as SW "
        "epochs plus Q/DQ conversions at the int8/float boundary; no Q/DQ SW epoch inside the int8 part (loss net, "
        "schedule). Record Flash / RAM / per-epoch time for the three builds.",
        "",
        "## Mismatch ladder (only if `npu_hybrid` disagrees with `m55_int8`)",
        "",
        "Generate, flash and validate once per rung (each rung is a profile of `sfan_neuralart_ladder.json`); repeat "
        "`validate` with the same `--st-neural-art <rung>@...` and `-vi` as the flashed build. The dense cell has no "
        "Softmax, activation MatMul or dilated conv, so `disable_hw_softmax` / `disable_hw_matmul` / "
        "`disable_dilation_split` should change nothing (a change would itself be a finding); the informative rungs "
        "are `no_epoch_controller`, `optimization_1` and `optimization_0`:",
        "",
        "```bash",
    ] + [f"{v}   # {k}" for k, v in ladder.items()] + [
        "```",
        "",
        "## M55 C code checks (no NPU needed)",
        "",
        f"1. Front-end: feed `raw` of `{stem}_c_test_p60_10min.npz` (columns u_d, u_q, i_d, i_q, motor_speed, coolant, "
        "ambient) through the slew limiter (state = first sample), derived channels and scaling; compare "
        "`temps_deglitched` (abs 1e-4 K; float32 code: `temps_deglitched_f32`) and `phi` (abs 1e-6).",
        "2. State update: start from `state_prev[0]` with the 'pending valid' flag FALSE (`pending_prev[0]` = 0: the "
        "first step injects the present inputs), feed the recorded NPU outputs `P`, `g`, `rho`, `mu` and the "
        "de-glitched temps; compare `k_poles` (rel 1e-6), `state` (abs 1e-6 in double) and `y`, `margin` (abs 1e-5 K). "
        "A float32 state update should match `state_m55f32` / `y_m55f32` instead.",
        "3. Tokens: `state_tokens[t]` must equal the tokens built from `state_prev[t]` and the present de-glitched "
        "coolant.",
        "4. End to end on the board: network outputs for `phi[t]`, `state_tokens[t]` vs `P`, `g`, `rho`, `mu` (fp32 "
        "file: float rounding; int8 files: compare with an ORT int8 replay, not with these fp32 outputs).",
        "",
        "## ST Edge AI Developer Cloud (no board needed; random-input validation only)",
        "",
        "From `probes/README.md` §3 (verified):",
        "",
        "1. https://stedgeai-dc.st.com, sign in with your myST account yourself; accept the licence prompt yourself "
        "if shown.",
        "2. Upload the `.onnx` file, `Start`, pick **ST Edge AI Core 4.1.0**.",
        "3. Platform: `STM32 MCU and Stellar platforms with Neural-ART` (target stm32n6npu).",
        "4. Quantize page: for the int8 QDQ files press `Go next` (path A; there is no Skip button). Do not let the DC "
        "quantise the fp32 file (path B) -- the fp32 file on this platform maps to SW epochs = the M55-fp32 latency.",
        f"5. Optimize: `Default Configuration`; Extra CLI arguments: `{stedgeai.dc_extra_cli()}`. The DC silently drops "
        "`--atonnOptions.*` and keeps the epoch controller on: the ladder needs the CLI above.",
        "6. Read epochs / Flash / RAM from the terminal report (`Show terminal`), not from the history row.",
        "7. Benchmark on `STM32N6570-DK`; Results -> `Benchmark outputs` -> `validation` for the per-epoch timing and the "
        "X-cross table. The DC validates with ONE random input only; golden-vector validation needs the CLI.",
        "",
    ]
    (PKG / "README_deploy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect(seed: int = 0) -> dict:
    """``reports/export/step7b_results.json``: everything the report quotes."""
    res: dict[str, Any] = {}
    for s in (0, 1, 2):
        d = out_dir(s)
        if not d.exists():
            continue
        res[f"s{s}"] = {k: jload(d / f"{k}.json") for k in ("export", "equiv", "quant", "gate", "package")
                        if (d / f"{k}.json").exists()}
        for k in ("gate",):                                    # rows are large; keep summaries + attribution
            if k in res[f"s{s}"]:
                g = res[f"s{s}"][k]
                res[f"s{s}"][k] = {"summary": g["summary"], "attribution": g.get("attribution"),
                                   "rows": g["rows"]}
    att = out_dir(0, "att") / "attention.json"
    if att.exists():
        res["attention"] = jload(att)
    jdump(res, PKG / "step7b_results.json")
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--stages", nargs="+", default=["export", "equiv", "quant", "gate", "attention", "package"])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--no-diag", action="store_true", help="skip the per-output attribution replays")
    ap.add_argument("--variants", default=None, help="regex: gate only these quantised variants (merged into gate.json)")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    n6 = yaml.safe_load(N6_YAML.read_text(encoding="utf-8")).get("sfan_export", {})
    if n6 and {k: tuple(v) for k, v in n6["scopes"].items()} != se.SCOPES:
        sys.exit(f"configs/export/n6.yaml sfan_export.scopes != sfan_export.SCOPES: {n6['scopes']}")
    data = Data()
    for seed in a.seeds:
        out_dir(seed).mkdir(parents=True, exist_ok=True)
        for st in ("export", "equiv", "quant", "gate"):
            if st in a.stages:
                t0 = time.perf_counter()
                if st == "gate":
                    stage_gate(seed, data, a.variants, diag=not a.no_diag)
                else:
                    globals()[f"stage_{st}"](seed, data)
                log(f"s{seed} stage {st} done in {time.perf_counter() - t0:.0f} s")
    if "attention" in a.stages:
        out_dir(0, "att").mkdir(parents=True, exist_ok=True)
        stage_attention(data)
    if "package" in a.stages:
        stage_package(data, 0)
    elif "collect" in a.stages:
        collect(0)


if __name__ == "__main__":
    main()
