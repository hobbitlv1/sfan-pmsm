"""Step 19 phase B: the bench's arm E6 realized as two int8 Gemm graphs per step (head_float scope),
the development check of the realized build, and the gate stage (implemented here, never run by the
development work).

    python -I scripts/19b_int8_dither_build.py --dry-run
    python -I scripts/19b_int8_dither_build.py --stages build --seeds 0 1 2      # graphs, Q/DQ tables, build.json
    python -I scripts/19b_int8_dither_build.py --stages rows dev --seeds 0       # check 1 (1,024 dev rows), check 2
    python -I scripts/19b_int8_dither_build.py --stages report                   # reports/step19_int8_dither_build_dev.*
    python -I scripts/19b_int8_dither_build.py --stages devcloud-package --seeds 0
    python -I scripts/19b_int8_dither_build.py --stages gate --gate-read         # THE gate read (once)

**Realization** (``thermal.export.dither_graph``): graph A [phi_d | 24 dither columns] -> z_fc1, z_g and graph B
[h_q | 5 dither columns] -> z_P, each Gemm as Gemm_hi (PTQ int8 weights, the dither column codes, the PTQ int32 bias)
+ Gemm_lo (int8 residual on s_hi / 254, quantised output) -> Add -> Q/DQ with the PTQ pre-activation qparams; the
software (float64): phi dither, the column inputs d = u s_z / w_col, tanh, the dithered tanh quantiser (the E6 point),
sigmoid, the float head on the float phi (E8), the fp64 M55 update. Dither: the bench's xorshift32 stream, seed
19 + 1000 pid + init index, 178 draws per step in ``qat.ACT_TENSORS`` order.

**Stages.** ``build`` -- per seed: the two graphs from the base run and the step-7b head_float PTQ file (int8
weights / scales / int32 biases asserted equal to the file), the Gemm_lo output ranges from the full trajectories
of the 55 non-dev fold-C training profiles (+10 % of the span on each side), the files, Q/DQ tables, hygiene, MACs,
weight errors, column map -> ``reports/export/step19_dither/``. ``rows`` -- check 1 on the bench's 1,024 dev rows
(``models/export/step19/s<seed>/dev_rows.npz``) with draws of a fixed stream (seed :data:`ROWS_DITHER_SEED`): ORT
vs the torch twin per graph on identical inputs (LSB), the ORT-driven step vs the torch-driven step, and the
realization vs the bench's E6 cell and its E6 + E8 twin (codes, pre-activations in LSB, outputs). ``dev`` -- check 2:
the 14 dev replays ORT-driven (the twin evaluated on the same feeds every step: code flips, clipping counters)
against the bench's ``reference_fp64.npz``; the bench's E6 + E8 cell replayed beside it; the bench's saved E6
predictions compared. ``report`` -- ``reports/step19_int8_dither_build_dev.{json,md}`` and the clipping section of
``build.json``. ``devcloud-package`` -- the two files plus a 256-row ``*_valio.npz`` per graph (dev rows; inputs and
ORT outputs) in ``reports/export/step19_dither/devcloud/``. ``gate`` -- the plan-§41 read (module :func:`stage_gate`).

**Profiles.** Every stage except ``gate`` reads the development profiles {11, 12, 51, 61, 65, 72, 81} and (``build``)
the 55 non-dev fold-C training profiles through the bench's loader (``scripts/19_int8_dither.py`` ``Data``), whose
guard refuses the gate profiles {16, 20, 48, 53, 60, 58, 71}; no gate file of step 7b is opened.

**Gate stage** (one read): refuses unless called with ``--gate-read`` AND the marker
``reports/step19_int8_dither.read.json`` is absent; writes the marker (status "started") before the first replay and
rewrites it (status "finished") with the record, so a crash or an abort leaves a "started" marker that blocks a rerun
(remove it deliberately only if no int8 replay ran). The fp32 self-check of every seed runs before any int8 replay. Default: the seven
gate profiles x (oracle-lsq, cold) x seeds 0-2, ORT ``ORT_DISABLE_ALL`` with the fp64 M55 update, against
``models/export/sfan_v3d_s<seed>/replay_fp32.npz`` (step 7b; first re-checked by replaying the 7b fp32 cell), gate
criteria unchanged (ΔL∞ <= 0.2 K, ‖Δŷ_pm‖∞ <= 0.3 K, |OLS trend x duration| <= 0.1 K; growth beside) ->
``reports/step19_int8_dither.{json,md}``. With ``--profiles`` (development profiles only, guard applied) the stage
needs ``--reference`` and an ``--out-dir`` other than ``reports/`` (unit tests); ``--max-steps`` only then.

**Variants** (``--variant``, default ``e6r``): ``e6r`` = Gemm_hi + quantised Gemm_lo -> Add -> Q/DQ in the graph
(files ``*_e6r_graph_{a,b}.onnx``, ``build.json``, results ``E6R.json``); ``e6rs`` = "software add": hi and lo each
quantised and both graph outputs, no Add, z = DQ(hi) + DQ(lo) in software (files ``*_e6rs_graph_{a,b}.onnx``,
``build_e6rs.json``, results ``E6RS.json``, ``rows_check_e6rs.json``; appended to the dev report). The gate stage
reads the variant's files and checks their MD5s against the variant's build record; the read marker is shared (one
gate read of the hybrid).

Threads: torch 2, onnxruntime 1.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import onnx
import torch

from thermal.data.load import REPO_ROOT
from thermal.export import dither as D
from thermal.export import dither_graph as G
from thermal.export import qat
from thermal.export import sfan_export as se
from thermal.export.onnx_utils import assert_standard_onnx, io_spec, make_session, op_histogram
from thermal.export.quantize import check_qdq_axes, format_qdq_table


def _load_bench():
    spec = importlib.util.spec_from_file_location("step19_int8_dither", REPO_ROOT / "scripts" / "19_int8_dither.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load_bench()                                    # the dev bench: Data + guard, metrics, files, E6 config

SCOPE = "head_float"
BUILD_NAME = "e6r"
BUILD_DIR = REPO_ROOT / "reports" / "export" / "step19_dither"
BUILD_JSON = BUILD_DIR / "build.json"
PKG_DIR = BUILD_DIR / "devcloud"
REPORTS = REPO_ROOT / "reports"
DEV_JSON = REPORTS / "step19_int8_dither_build_dev.json"
DEV_MD = REPORTS / "step19_int8_dither_build_dev.md"
GATE_STEM = "step19_int8_dither"
MARKER_NAME = f"{GATE_STEM}.read.json"
EXPORT_7B = REPO_ROOT / "models" / "export"
ROWS_DITHER_SEED = 190007                            # row checks' stream (never a replay seed: 19 / 20 mod 1000)
N_PKG_ROWS = 256
GATE_SEEDS = (0, 1, 2)
FP32_SELF_CHECK_K = 1e-3                             # the gate stage aborts if its fp32 replay misses the reference
PKG_HYBRID_S0 = REPO_ROOT / "reports" / "export" / "sfan_v3d_s0_int8_hybrid.onnx"
VARIANTS = G.VARIANTS                                # e6r (Add in the graph), e6rs (software add)
BUILD_JSONS = {"e6r": BUILD_JSON, "e6rs": BUILD_DIR / "build_e6rs.json"}
RESULT_STEM = {"e6r": "E6R", "e6rs": "E6RS"}
ROWS_JSON = {"e6r": "rows_check.json", "e6rs": "rows_check_e6rs.json"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


rel, jdump, jload = B.rel, B.jdump, B.jload


def graph_paths(seed: int, root: Path = BUILD_DIR, variant: str = "e6r") -> tuple[Path, Path]:
    return (root / f"sfan_v3d_s{seed}_{variant}_graph_a.onnx", root / f"sfan_v3d_s{seed}_{variant}_graph_b.onnx")


def dc_gains_pm(base) -> np.ndarray:
    """DC gain of the pm output per learned loss channel P_l (K per unit P): sum over poles of R[pm, k, l + 1] (at DC
    the loss state s_k,j follows its input u_j, and u_1.. are the learned P)."""
    R = np.asarray(se.m55_constants(base)["R"], np.float64)            # [4, K, J]
    return R[0].sum(axis=0)[1:]


def out_dir(seed: int) -> Path:
    return B.seed_dir(seed) / "realized"


def h_qparams(seed: int) -> tuple[float, int]:
    return tuple(qat.scope_qparams(B.ptq_file(seed, SCOPE), SCOPE)["loss_tanh"])


def e6_config(qmodel=None) -> D.DitherConfig:
    return B.arm_config("E6", SCOPE, None, qmodel)


def e68_config(qmodel=None) -> D.DitherConfig:
    return dataclasses.replace(e6_config(qmodel), head_float_phi=True)


# ------------------------------------------------------------------------------------------------
# build
# ------------------------------------------------------------------------------------------------
def pool_phi(data) -> tuple[np.ndarray, list[int]]:
    """phi of the full trajectories of the 55 non-dev fold-C training profiles."""
    ids = list(data.pool_ids)
    return np.concatenate([data.inp(p).phi for p in ids]).astype(np.float32), ids


FLOAT_NODE_NOTE = {
    "e6r": "by sfan_export.float_compute_nodes: every Gemm_hi (its float32 output feeds the Add, not a QuantizeLinear) "
           "and every Add (one input is not a DQ output). By design: the pre-activation is rounded once, at the Add's "
           "quantiser (rounding the hi output on the s_z grid first would discard the sub-LSB lo term). Compute ops in "
           "the file: Gemm and Add only.",
    "e6rs": "by sfan_export.float_compute_nodes: none -- every Gemm reads DQ outputs only and feeds only a "
            "QuantizeLinear; no Add (the software adds DQ(hi) + DQ(lo) in float64). Compute ops in the file: Gemm only.",
}


def hygiene(path: Path, variant: str = "e6r") -> dict:
    """7b's export hygiene of one graph file."""
    m = onnx.load(str(path))
    assert_standard_onnx(m)
    onnx.checker.check_model(m, full_check=True)
    make_session(path, "ORT_DISABLE_ALL")
    rows = check_qdq_axes(m)
    table = path.with_name(path.stem + "_qdq_table.txt")
    table.write_text(format_qdq_table(rows) + "\n", encoding="utf-8")
    ins, outs = io_spec(m)
    fl = se.float_compute_nodes(m)
    return {"file": path, "bytes": path.stat().st_size, "md5": G.file_md5(path), "opset": [(o.domain, o.version)
            for o in m.opset_import], "ir_version": m.ir_version, "inputs": ins, "outputs": outs,
            "ops": op_histogram(m), "op_types": sorted(op_histogram(m)), "onnx_checker_full": "ok",
            "standard_onnx": "ok", "ort_load_ORT_DISABLE_ALL": "ok",
            "qdq_table_file": table, "qdq_rows": len(rows), "qdq_status_all_ok": all(r["status"] == "ok" for r in rows),
            "qdq_table": rows,
            "qdq_rows_by_role": {k: sum(r["role"] == k for r in rows) for k in sorted({r["role"] for r in rows})},
            "float_compute_nodes_7b_rule": fl, "float_compute_nodes_note": FLOAT_NODE_NOTE[variant]}


def stage_build(seeds: Sequence[int], data, variant: str = "e6r") -> dict:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    bjson = BUILD_JSONS[variant]
    phi, ids = pool_phi(data)
    if set(ids) & set(B.DEV_IDS) or set(ids) & set(B.GATE_IDS):
        raise RuntimeError("pool contains a dev or gate profile")
    log(f"pool: {len(ids)} profiles, {len(phi)} steps")
    old = jload(bjson) if bjson.exists() else {"seeds": {}}
    for seed in seeds:
        t0 = time.perf_counter()
        base = B.load_base(seed)
        ptq = B.ptq_file(seed, SCOPE)
        qp = qat.scope_qparams(ptq, SCOPE)
        spec = G.build_spec(base, qp, ptq)
        G.lo_qparams_from_pool(spec, phi, variant=variant)
        pa, pb = graph_paths(seed, variant=variant)
        ma, mb = G.graph_model(spec, "A", seed, variant), G.graph_model(spec, "B", seed, variant)
        onnx.save(ma, str(pa))
        onnx.save(mb, str(pb))
        hyg = {"A": hygiene(pa, variant), "B": hygiene(pb, variant)}
        # read back: the driver / twin parameters from the files equal the spec
        rb = {}
        for graph, path in (("A", pa), ("B", pb)):
            gp = G.GraphParams.from_model(path)
            for bl in gp.blocks:
                g = spec.gemms[bl["point"]]
                rb[bl["point"]] = {"w_col_equal": bool(np.array_equal(bl["w_col"], g.w_col)),
                                   "k_equal": bl["k"] == g.k.astype(int).tolist(),
                                   "s_z_equal": bl["s_z"] == float(np.float32(g.s_z)) and bl["z_z"] == g.z_z,
                                   "input_qparams": [gp.s_in, gp.z_in]}
        qm, _ = B.qat_cell_model(base, seed, SCOPE)
        amps = D.realizable_row_amplitudes(qm, tuple(G.GEMM_BLOCKS))
        bench_k = {p: {"bench_k": amps[p]["k"], "equal": amps[p]["k"] == spec.gemms[p].k.astype(int).tolist(),
                       "bench_widths_max_abs_diff": float(np.abs(np.asarray(amps[p]["widths"])
                                                                 - spec.gemms[p].width).max())} for p in amps}
        pkg = None
        if seed == 0 and PKG_HYBRID_S0.exists():
            pq = qat.scope_qparams(PKG_HYBRID_S0, SCOPE)
            pa_arr, pt_arr = G.ptq_gemm_arrays(PKG_HYBRID_S0), G.ptq_gemm_arrays(ptq)
            pkg = {"file": PKG_HYBRID_S0, "qparams_equal": pq == qp,
                   "gemm_arrays_equal": all(np.array_equal(pa_arr[p][k], pt_arr[p][k]) for p in pa_arr
                                            for k in pa_arr[p])}
        rec = {
            "seed": seed, "base_run": B.run_dir(seed), "ptq_file": ptq, "qparams_ptq": qp,
            "package_hybrid_check": pkg,
            "variant": variant,
            "qparams_used": {"xa (phi grid)": qp["phi"], "xb (tanh grid)": qp["loss_tanh"],
                             **{(f"{G.GEMM_BLOCKS[p][2]}_hi (hi out = PTQ {G.GEMM_BLOCKS[p][3]})" if variant == "e6rs"
                                 else f"{G.GEMM_BLOCKS[p][2]} (Add out = PTQ {G.GEMM_BLOCKS[p][3]})"): qp[p]
                                for p in qp if p in G.GEMM_BLOCKS},
                             "h software quantiser (PTQ /loss/Tanh_output_0)": qp["loss_tanh"]},
            "range_choice": "PTQ ranges of the bench's E6 for the input, pre-activation (Add out in e6r, Gemm_hi out "
                            "in e6rs) and tanh quantisers (plan §41.2 default); E9's safe ranges not used",
            "ptq_arrays_check": spec.checks["ptq"],
            "gemm_lo_output": {p: g.lo_range for p, g in spec.gemms.items()},
            "two_term_weights": {p: g.weight_error() for p, g in spec.gemms.items()},
            "dither_columns": {p: g.column_report(spec.amp) for p, g in spec.gemms.items()},
            "column_mapping": "d_j = u_j * amp * s_z / w_col,j (float64 -> float32), amp = 1 (E6), w_col,j = "
                              "float32(k_j s_hi,j); the graph's input quantiser rounds d_j to its grid",
            "bench_realizable_k": bench_k,
            "read_back": rb,
            "macs": G.mac_counts(spec),
            "graphs": hyg,
            "pool": {"profiles": ids, "steps": int(len(phi))},
            "built": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        }
        old.setdefault("seeds", {})[str(seed)] = rec
        we = {p: round(v["max_ratio_to_bound"], 4) for p, v in rec["two_term_weights"].items()}
        log(f"s{seed} build: A {hyg['A']['bytes']} B, B {hyg['B']['bytes']} B; weight error / (s_hi/508) {we}; "
            f"k = bench {all(v['equal'] for v in bench_k.values())} ({time.perf_counter() - t0:.0f} s)")
    old.update({"plan": "§41.2 (phase B)", "build": variant, "scope": SCOPE, "updated": time.strftime(
        "%Y-%m-%d %H:%M:%S %Z"), "design": DESIGN if variant == "e6r" else DESIGN_E6RS})
    jdump(old, bjson)
    return old


DESIGN = {
    "graph_A": "xa [1, 38] = [phi_d (14) | d_A (24: fc1 rows 0-15, sched rows 16-23)] -> Q(phi qparams) -> DQ -> per "
               "block: Gemm_hi(W_hi with dither column codes k, PTQ int32 bias) + Q/DQ(Gemm_lo(W_lo)) -> Add -> "
               "Q/DQ(PTQ pre-activation) -> z_fc1 [1, 16], z_g [1, 8]",
    "graph_B": "xb [1, 21] = [h_q (16) | d_B (5)] -> Q(PTQ tanh qparams) -> DQ -> fc2 block -> z_P [1, 5]",
    "two_term": "W_hi = PTQ int8 (s_hi = max|W_row| / 127); W_lo = round((W - s_hi W_hi) / s_lo), s_lo = s_hi / 254; "
                "error <= s_hi / 508",
    "hi_output": "not quantised (float32 into the Add); the pre-activation's one rounding is the Add's quantiser",
    "lo_output": "own int8 quantiser: MinMax over the full trajectories of the 55 non-dev training profiles, widened "
                 "by 10 % of the span on each side",
    "software": "phi_d = phi + u_phi s_phi (float32); d = u s_z / w_col; h = tanh(z_fc1) (f64); h_q = E6 dithered "
                "quantiser (f64, dither before the clamp); g = tanh(z_g); P = sigmoid(z_P); float head (f64) on the "
                "float phi (E8); fp64 M55 update",
    "dither": "xorshift32, seed 19 + 1000 pid + init index, 178 draws per step in qat.ACT_TENSORS order; slices phi, "
              "loss_fc1, loss_tanh, loss_fc2, sched_lin (the bench's E6 points)",
}
DESIGN_E6RS = {
    **DESIGN,
    "graph_A": "xa [1, 38] = [phi_d (14) | d_A (24)] -> Q(phi qparams) -> DQ -> per block: Gemm_hi(W_hi with dither "
               "column codes k, PTQ int32 bias) -> Q/DQ(PTQ pre-activation) -> <z>_hi and Gemm_lo(W_lo) -> Q/DQ(lo "
               "range) -> <z>_lo: outputs z_fc1_hi, z_fc1_lo, z_g_hi, z_g_lo [1, 16 / 8]; no Add",
    "graph_B": "xb [1, 21] = [h_q (16) | d_B (5)] -> Q(PTQ tanh qparams) -> DQ -> fc2 block -> z_P_hi, z_P_lo [1, 5]",
    "hi_output": "quantised with the PTQ pre-activation qparams: the dithered rounding (dither columns in W_hi)",
    "software": "as e6r, with z = DQ(hi) + DQ(lo) = (q_hi - z_z) s_z + (q_lo - z_lo) s_lo in float64 for fc1, sched, "
                "fc2",
}


# ------------------------------------------------------------------------------------------------
# check 1: rows
# ------------------------------------------------------------------------------------------------
def _lsb_stats(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))
    return {"max_lsb": float(d.max()), "rows_differing": int((d.max(axis=1) > 0).sum()),
            "elements_differing": int((d > 0).sum()), "n_rows": int(d.shape[0])}


def _abs_stats(a: np.ndarray, b: np.ndarray, tol: float = 1e-9) -> dict:
    """max / mean |a - b|; rows differing by more than ``tol`` (code flips; below it: libm / float32-vs-float64
    rounding) and rows differing at all."""
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()), "rows_differing": int((d.max(axis=1) > tol).sum()),
            "rows_differing_any": int((d.max(axis=1) > 0).sum()), "tol": tol}


def stage_rows(seed: int, data, variant: str = "e6r") -> dict:
    if variant == "e6rs":
        return stage_rows_e6rs(seed, data)
    base = B.load_base(seed)
    rows = B.dev_rows(seed, data, base)
    pid = rows.get("pid")
    if pid is not None:
        for p in np.unique(pid):
            B.assert_not_gate(int(p))
    phi, tok = np.asarray(rows["phi"], np.float32), np.asarray(rows["state_tokens"], np.float32)
    n = len(phi)
    U = D.DitherStream(ROWS_DITHER_SEED).block(n, D.draws_per_step(base.cfg))
    pa, pb = graph_paths(seed)
    hq = h_qparams(seed)
    d_ort = G.make_driver(pa, pb, base, hq, "ort", with_mirror=True)
    d_t = G.make_driver(pa, pb, base, hq, "torch")
    d_ort.enable_trace()
    d_t.enable_trace()
    for i in range(n):
        d_ort.step(phi[i:i + 1], tok[i:i + 1], U[i])
        d_t.step(phi[i:i + 1], tok[i:i + 1], U[i])
    tr_o, tr_t = d_ort.trace, d_t.trace
    st = lambda tr, k: np.stack([np.asarray(r[k], np.float64) for r in tr])  # noqa: E731
    # (a) per graph on identical inputs (the ORT driver's inputs)
    ort, twin = G.OrtBackend(pa, pb), G.TorchRealization.from_files(pa, pb)
    gp = {"A": G.GraphParams.from_model(pa), "B": G.GraphParams.from_model(pb)}
    graph_check = {}
    for graph, X in (("A", st(tr_o, "xa")), ("B", st(tr_o, "xb"))):
        X = X.astype(np.float32)
        oo = {bl["output"]: [] for bl in gp[graph].blocks}
        tt = {bl["output"]: [] for bl in gp[graph].blocks}
        for i in range(n):
            o = ort(graph, X[i:i + 1])
            r = twin.run(graph, X[i:i + 1])
            for bl in gp[graph].blocks:
                oo[bl["output"]].append(G.codes_of(o[bl["output"]][0], bl["s_z"], bl["z_z"]))
                tt[bl["output"]].append(r[bl["output"] + "_code"][0])
        for bl in gp[graph].blocks:
            graph_check[bl["output"]] = _lsb_stats(np.stack(oo[bl["output"]]), np.stack(tt[bl["output"]]))
    # (b) the ORT-driven step vs the torch-driven step (same rows, same draws)
    step_check = {k: _lsb_stats(st(tr_o, k), st(tr_t, k)) for k in ("z_fc1_code", "z_g_code", "h_code", "z_P_code")}
    step_check.update({k: _abs_stats(st(tr_o, k), st(tr_t, k)) for k in ("P", "g", "rho", "mu")})
    # (c) realization (ORT) vs the bench's E6 cell and its E6 + E8 twin
    qm, qp = B.qat_cell_model(base, seed, SCOPE)
    c6, c68 = D.DitherCell(qm, e6_config(qm)), D.DitherCell(qm, e68_config(qm))
    o6 = c6.batch({"phi": phi, "state_tokens": tok}, U)
    o68 = c68.batch({"phi": phi, "state_tokens": tok}, U)
    inter = [G.dithercell_intermediates(c6, phi[i:i + 1], U[i]) for i in range(n)]
    bi = lambda k: np.stack([np.asarray(r[k], np.float64)[0] for r in inter])  # noqa: E731
    real = {"P": st(tr_o, "P"), "g": st(tr_o, "g"), "rho": st(tr_o, "rho"), "mu": st(tr_o, "mu")}
    vs = {"vs_E6E8_outputs": {k: _abs_stats(real[k], o68[k]) for k in real},
          "vs_E6_outputs": {k: _abs_stats(real[k], o6[k]) for k in real},
          "E6_vs_E6E8_outputs": {k: _abs_stats(o6[k], o68[k]) for k in real}}
    codes = {}
    for k in ("z_fc1", "h", "z_P", "z_g"):
        codes[k] = _lsb_stats(st(tr_o, f"{k}_code"), bi(f"{k}_code"))
    z1_same = np.all(st(tr_o, "z_fc1_code") == bi("z_fc1_code"), axis=1)
    codes["h_given_equal_z_fc1"] = _lsb_stats(st(tr_o, "h_code")[z1_same], bi("h_code")[z1_same])
    vs["vs_E6_codes"] = codes
    # pre-activations (dither included) on rows whose input codes agree with the bench's
    XA, XB = st(tr_o, "xa").astype(np.float32), st(tr_o, "xb").astype(np.float32)
    ra = [twin.run("A", XA[i:i + 1]) for i in range(n)]
    rbb = [twin.run("B", XB[i:i + 1]) for i in range(n)]
    pre = {}
    lay = D.draw_layout(base.cfg)
    phi_codes_r = np.stack([r["code:input"][0, :gp["A"].n_main] for r in ra])
    same_phi = np.all(phi_codes_r == bi("phi_code"), axis=1)
    h_same = np.all(st(tr_o, "h_code") == bi("h_code"), axis=1)
    for out, point, graph, rr, ok in (("z_fc1", "loss_fc1", "A", ra, same_phi), ("z_g", "sched_lin", "A", ra, same_phi),
                                      ("z_P", "loss_fc2", "B", rbb, h_same)):
        bl = gp[graph].block(point)
        s_z = bl["s_z"]
        real_pre = np.stack([r[f"pre:{out}"][0] for r in rr]).astype(np.float64)
        X = XA if graph == "A" else XB
        dq_d = (np.clip(np.rint(X[:, bl["col0"]:bl["col0"] + bl["rows"]].astype(np.float64) / gp[graph].s_in)
                        + gp[graph].z_in, -128, 127) - gp[graph].z_in) * gp[graph].s_in
        real_dith = bl["w_col"] * dq_d
        u_pt = U[:, slice(*lay[point])].astype(np.float64)
        bench_dith = (u_pt.astype(np.float32) * np.float32(c6.amp_s[point].item())).astype(np.float64)
        bench_pre = bi(f"{out}_pre")
        tot = np.abs(real_pre - bench_pre)[ok] / s_z
        wpart = np.abs((real_pre - real_dith) - (bench_pre - bench_dith))[ok] / s_z
        dpart = np.abs(real_dith - bench_dith) / s_z
        pre[out] = {"rows_compared": int(ok.sum()), "max_total_lsb": float(tot.max()), "mean_total_lsb": float(tot.mean()),
                    "max_weight_part_lsb": float(wpart.max()), "mean_weight_part_lsb": float(wpart.mean()),
                    "max_dither_part_lsb": float(dpart.max()), "mean_dither_part_lsb": float(dpart.mean()),
                    "lsb": s_z}
    vs["pre_activation_vs_E6"] = pre
    vs["phi_codes_equal_rows"] = int(same_phi.sum())
    vs["h_codes_equal_rows"] = int(h_same.sum())
    res = {"seed": seed, "n_rows": n, "rows_file": B.seed_dir(seed) / "dev_rows.npz",
           "rows_profiles": sorted(int(p) for p in np.unique(pid)) if pid is not None else None,
           "dither_seed": ROWS_DITHER_SEED, "graph_ort_vs_torch_lsb": graph_check,
           "step_ort_vs_torch": step_check, "realization_vs_bench": vs,
           "files": {"A": {"file": pa, "md5": G.file_md5(pa)}, "B": {"file": pb, "md5": G.file_md5(pb)}},
           "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    out_dir(seed).mkdir(parents=True, exist_ok=True)
    jdump(res, out_dir(seed) / "rows_check.json")
    gtxt = ", ".join(f"{k}: {v['max_lsb']:.0f} LSB / {v['rows_differing']} rows" for k, v in graph_check.items())
    ctxt = ", ".join(f"{k}: {v['max_lsb']:.0f} LSB / {v['rows_differing']} rows" for k, v in codes.items())
    log(f"s{seed} rows: ORT vs torch per graph {gtxt}; realization vs E6 codes {ctxt}")
    return res


# ------------------------------------------------------------------------------------------------
# check 2: dev replays
# ------------------------------------------------------------------------------------------------
def _fresh_counters(drv: G.RealizationDriver) -> None:
    drv.reset_counters()


def stage_dev(seed: int, data, variant: str = "e6r") -> dict:
    if variant == "e6rs":
        return stage_dev_e6rs(seed, data)
    base = B.load_base(seed)
    refy = B.ensure_reference(seed, data, base)
    ref = B.m55(base)
    pa, pb = graph_paths(seed)
    drv = G.make_driver(pa, pb, base, h_qparams(seed), "ort", with_mirror=True)
    qm, _ = B.qat_cell_model(base, seed, SCOPE)
    c68 = D.DitherCell(qm, e68_config(qm))
    e6_preds = dict(np.load(B.arm_paths(seed, SCOPE, "E6")[1]))
    e6_rows = {f"{r['pid']}_{r['init']}": r for r in jload(B.arm_paths(seed, SCOPE, "E6")[0])["rows"]}
    cfg = base.cfg
    rows, rows68, preds, preds68 = [], [], {}, {}
    clip_all = G.ClipCounter()
    flips_all = {o: {"steps": 0, "max_lsb": 0.0} for o in ("z_fc1", "z_g", "z_P")}
    t_all = time.perf_counter()
    for init in B.INITS:
        for pid in B.DEV_IDS:
            inp = data.inp(pid)
            T = len(inp.phi)
            y0 = inp.y[0] if init == "oracle" else None
            key = f"{pid}_{init}"
            block = D.DitherStream(D.dither_seed(pid, init)).block(T, D.draws_per_step(cfg))
            _fresh_counters(drv)
            fn, counter = drv.step_fn(block)
            t0 = time.perf_counter()
            y = se.replay_profile(fn, ref, inp.phi, inp.temps, init, y0).records["y"]
            dt = time.perf_counter() - t0
            if counter[0] != T:
                raise RuntimeError(f"step function called {counter[0]} times for {T} steps")
            clip_all.merge(drv.clip)
            for o, f in drv.flips.items():
                flips_all[o]["steps"] += f["steps"]
                flips_all[o]["max_lsb"] = max(flips_all[o]["max_lsb"], f["max_lsb"])
            # the bench's E6 + E8 cell on the same replay (same draws)
            st = B.InputStats(cfg.n_phi, cfg.K * cfg.token_dim)
            fn68, c2 = B.arm_step_fn(c68, block, st)
            y68 = se.replay_profile(fn68, ref, inp.phi, inp.temps, init, y0).records["y"]
            yr = refy[key]
            m = B.metrics(inp.y[:, 0], yr, y)
            m68 = B.metrics(inp.y[:, 0], yr, y68)
            r = {"pid": pid, "init": init, "T": T, "hours": T * 0.5 / 3600, "dither_seed": D.dither_seed(pid, init),
                 **m, "time_s": dt, "flips": {o: dict(f) for o, f in drv.flips.items()},
                 "clip_steps_any": {k: v["clamp_lower_steps"] + v["clamp_upper_steps"] for k, v in drv.clip.c.items()},
                 "max_abs_vs_E6E8_twin": float(np.abs(y - y68).max()),
                 "max_abs_pm_vs_E6E8_twin": float(np.abs(y[:, 0] - y68[:, 0]).max()),
                 "max_abs_vs_bench_E6": float(np.abs(y - e6_preds[key].astype(np.float64)).max()),
                 "max_abs_pm_vs_bench_E6": float(np.abs(y[:, 0] - e6_preds[key][:, 0].astype(np.float64)).max()),
                 "bench_E6": {k: e6_rows[key][k] for k in ("d_linf", "max_abs_diff", "trend_k", "growth_k",
                                                           "promo_pass", "gate_thresholds_pass")}}
            rows.append(r)
            rows68.append({"pid": pid, "init": init, **m68})
            preds[key] = y.astype(np.float32)
            preds68[key] = y68.astype(np.float32)
            log(f"s{seed} E6R {pid}/{init}: |dy|inf {m['max_abs_diff']:.3f} K, trend {m['trend_k']:+.3f} K, dLinf "
                f"{m['d_linf']:.3f} K (E6+E8 twin {m68['max_abs_diff']:.3f} / {m68['trend_k']:+.3f} / "
                f"{m68['d_linf']:.3f}; bench E6 {r['bench_E6']['max_abs_diff']:.3f}); flips "
                f"{sum(f['steps'] for f in drv.flips.values())}; {dt:.0f} s")
    summ, summ68 = B.summarize(rows), B.summarize(rows68)
    e6 = jload(B.arm_paths(seed, SCOPE, "E6")[0])["summary"]
    res = {"seed": seed, "build": BUILD_NAME, "files": {"A": {"file": pa, "md5": G.file_md5(pa)},
                                                       "B": {"file": pb, "md5": G.file_md5(pb)}},
           "reference": B.ref_path(seed), "rows": rows, "summary": summ,
           "E6E8_twin": {"config": e68_config(qm).to_dict(), "rows": rows68, "summary": summ68},
           "bench_E6_summary": e6, "replay_flips_ort_vs_torch": flips_all,
           "steps_total": int(sum(r["T"] for r in rows)),
           "clip": {"steps": clip_all.steps, "points": clip_all.c},
           "max_abs_vs_E6E8_twin": max(r["max_abs_vs_E6E8_twin"] for r in rows),
           "max_abs_pm_vs_E6E8_twin": max(r["max_abs_pm_vs_E6E8_twin"] for r in rows),
           "max_abs_pm_vs_bench_E6": max(r["max_abs_pm_vs_bench_E6"] for r in rows),
           "time_s": time.perf_counter() - t_all, "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    d = out_dir(seed)
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "E6R_y.npz", **preds)
    np.savez_compressed(d / "E68_y.npz", **preds68)
    jdump(res, d / "E6R.json")
    log(f"s{seed} E6R done: worst |dy|inf {summ['worst_max_abs_diff']:.3f} K ({summ['worst_max_abs_diff_replay']}), "
        f"worst |trend| {summ['worst_abs_trend_k']:.3f} K, worst dLinf {summ['worst_d_linf']:.3f} K; promotion "
        f"{'PASS' if summ['promotion_pass'] else 'fail'} ({summ['n_promo_pass']}/14); E6+E8 twin "
        f"{summ68['worst_max_abs_diff']:.3f} / {summ68['worst_abs_trend_k']:.3f} / {summ68['worst_d_linf']:.3f}; "
        f"{res['time_s']:.0f} s")
    return res


# ------------------------------------------------------------------------------------------------
# variant E6R-S ("software add"): checks 1-2
# ------------------------------------------------------------------------------------------------
def lo_error_record(drv: G.RealizationDriver, gains: np.ndarray) -> dict:
    """The deterministic error of the Gemm_lo output rounding seen by a driver with a mirror: max |DQ(Q(lo)) - lo|
    per pre-activation (absolute and in LSB of the pre-activation grid s_z) and, for z_P (E6R-S), max |sigma(hi +
    DQ(Q(lo))) - sigma(hi + lo)| per loss channel, in K of pm through the DC gains (per channel and summed: the bound
    if every channel's error had the same sign at a sustained operating point)."""
    out = {o: dict(v) for o, v in drv.lo_err.items()}
    dP = np.asarray(drv.lo_err_P, np.float64)
    out["P_max_abs_per_channel"] = dP.tolist()
    out["dc_gain_pm_k_per_unit_P"] = np.asarray(gains, np.float64).tolist()
    out["P_error_k_per_channel"] = (dP * np.abs(gains)).tolist()
    out["P_error_k_sum_bound"] = float((dP * np.abs(gains)).sum())
    return out


def _grids(bl: Mapping, variant: str) -> list[tuple[float, int]]:
    return ([(bl["s_z"], bl["z_z"]), (bl["s_lo_out"], bl["z_lo_out"])] if variant == "e6rs"
            else [(bl["s_z"], bl["z_z"])])


def stage_rows_e6rs(seed: int, data) -> dict:
    """Check 1 for E6R-S: ORT vs the torch twin on the six graph outputs (identical inputs), the ORT-driven vs the
    torch-driven step, the lo-rounding error on the rows, and the realization's z vs the bench's E6 cell on the same
    rows and draws (z is no longer on the s_z grid: the difference is reported in LSB of s_z)."""
    variant = "e6rs"
    base = B.load_base(seed)
    rows = B.dev_rows(seed, data, base)
    pid = rows.get("pid")
    if pid is not None:
        for p in np.unique(pid):
            B.assert_not_gate(int(p))
    phi, tok = np.asarray(rows["phi"], np.float32), np.asarray(rows["state_tokens"], np.float32)
    n = len(phi)
    U = D.DitherStream(ROWS_DITHER_SEED).block(n, D.draws_per_step(base.cfg))
    pa, pb = graph_paths(seed, variant=variant)
    hq = h_qparams(seed)
    d_ort = G.make_driver(pa, pb, base, hq, "ort", with_mirror=True)
    d_t = G.make_driver(pa, pb, base, hq, "torch")
    d_ort.enable_trace()
    d_t.enable_trace()
    for i in range(n):
        d_ort.step(phi[i:i + 1], tok[i:i + 1], U[i])
        d_t.step(phi[i:i + 1], tok[i:i + 1], U[i])
    tr_o, tr_t = d_ort.trace, d_t.trace
    st = lambda tr, k: np.stack([np.asarray(r[k], np.float64) for r in tr])  # noqa: E731
    ort, twin = G.OrtBackend(pa, pb), G.TorchRealization.from_files(pa, pb)
    gp = {"A": G.GraphParams.from_model(pa), "B": G.GraphParams.from_model(pb)}
    graph_check = {}
    for graph, X in (("A", st(tr_o, "xa")), ("B", st(tr_o, "xb"))):
        X = X.astype(np.float32)
        oo: dict[str, list] = {}
        tt: dict[str, list] = {}
        for i in range(n):
            o = ort(graph, X[i:i + 1])
            r = twin.run(graph, X[i:i + 1])
            for bl in gp[graph].blocks:
                for name, (sg, zg) in zip(bl["outputs"], _grids(bl, variant)):
                    oo.setdefault(name, []).append(G.codes_of(o[name][0], sg, zg))
                    tt.setdefault(name, []).append(r[name + "_code"][0])
        for name in oo:
            graph_check[name] = _lsb_stats(np.stack(oo[name]), np.stack(tt[name]))
    step_check = {k: _lsb_stats(st(tr_o, k), st(tr_t, k)) for k in ("z_fc1_code", "z_g_code", "h_code", "z_P_code")}
    step_check.update({k: _abs_stats(st(tr_o, k), st(tr_t, k))
                       for k in ("z_fc1", "z_g", "z_P", "P", "g", "rho", "mu")})
    # vs the bench's E6 cell / its E6 + E8 twin on the same rows and draws
    qm, qp = B.qat_cell_model(base, seed, SCOPE)
    c6, c68 = D.DitherCell(qm, e6_config(qm)), D.DitherCell(qm, e68_config(qm))
    o68 = c68.batch({"phi": phi, "state_tokens": tok}, U)
    inter = [G.dithercell_intermediates(c6, phi[i:i + 1], U[i]) for i in range(n)]
    bi = lambda k: np.stack([np.asarray(r[k], np.float64)[0] for r in inter])  # noqa: E731
    zdiff = {}
    for zname, point in (("z_fc1", "loss_fc1"), ("z_g", "sched_lin"), ("z_P", "loss_fc2")):
        s_z, z_z = qp[point]
        zb = (bi(f"{zname}_code") - z_z) * s_z
        d = (st(tr_o, zname) - zb) / s_z
        zdiff[zname] = {"max_abs_lsb": float(np.abs(d).max()), "mean_lsb": float(d.mean()),
                        "mean_abs_lsb": float(np.abs(d).mean()), "lsb": s_z,
                        "hi_code_vs_bench_code_rows_differing": int((st(tr_o, f"{zname}_code") != bi(f"{zname}_code"))
                                                                    .any(axis=1).sum())}
    h_same = np.all(st(tr_o, "h_code") == bi("h_code"), axis=1)
    outs = {k: _abs_stats(st(tr_o, k), o68[k]) for k in ("P", "g", "rho", "mu")}
    gains = dc_gains_pm(base)
    res = {"seed": seed, "variant": variant, "n_rows": n, "rows_file": B.seed_dir(seed) / "dev_rows.npz",
           "dither_seed": ROWS_DITHER_SEED, "graph_ort_vs_torch_lsb": graph_check, "step_ort_vs_torch": step_check,
           "lo_rounding_error_rows": lo_error_record(d_ort, gains),
           "realization_vs_bench": {"z_minus_bench_E6_z": zdiff, "h_codes_equal_rows": int(h_same.sum()),
                                    "vs_E6E8_outputs": outs},
           "files": {"A": {"file": pa, "md5": G.file_md5(pa)}, "B": {"file": pb, "md5": G.file_md5(pb)}},
           "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    out_dir(seed).mkdir(parents=True, exist_ok=True)
    jdump(res, out_dir(seed) / ROWS_JSON[variant])
    gtxt = ", ".join(f"{k}: {v['max_lsb']:.0f} LSB / {v['rows_differing']} rows" for k, v in graph_check.items())
    le = res["lo_rounding_error_rows"]
    log(f"s{seed} e6rs rows: ORT vs torch {gtxt}; lo error max (LSB of s_z) "
        f"{ {k: round(le[k]['max_lsb_of_s_z'], 4) for k in ('z_fc1', 'z_g', 'z_P')} }; P error sum bound "
        f"{le['P_error_k_sum_bound']:.2e} K")
    return res


def stage_dev_e6rs(seed: int, data) -> dict:
    """Check 2 for E6R-S: the 14 dev replays ORT-driven (twin mirror: flips, clipping, lo-rounding error) against the
    bench reference, beside E6R and the E6 + E8 twin (their saved replays of this seed)."""
    variant = "e6rs"
    base = B.load_base(seed)
    refy = B.ensure_reference(seed, data, base)
    ref = B.m55(base)
    pa, pb = graph_paths(seed, variant=variant)
    drv = G.make_driver(pa, pb, base, h_qparams(seed), "ort", with_mirror=True)
    e6r = jload(out_dir(seed) / "E6R.json")
    e6r_rows = {f"{r['pid']}_{r['init']}": r for r in e6r["rows"]}
    tw_rows = {f"{r['pid']}_{r['init']}": r for r in e6r["E6E8_twin"]["rows"]}
    y_e6r = dict(np.load(out_dir(seed) / "E6R_y.npz"))
    y_68 = dict(np.load(out_dir(seed) / "E68_y.npz"))
    gains = dc_gains_pm(base)
    cfg = base.cfg
    rows, preds = [], {}
    clip_all = G.ClipCounter()
    flips_all = {o: {"steps": 0, "max_lsb": 0.0} for o in drv.output_names}
    lo_all = {o: {"max_abs": 0.0, "max_lsb_of_s_z": 0.0} for o in ("z_fc1", "z_g", "z_P")}
    dP_all = np.zeros(len(gains))
    t_all = time.perf_counter()
    for init in B.INITS:
        for pid in B.DEV_IDS:
            inp = data.inp(pid)
            T = len(inp.phi)
            y0 = inp.y[0] if init == "oracle" else None
            key = f"{pid}_{init}"
            block = D.DitherStream(D.dither_seed(pid, init)).block(T, D.draws_per_step(cfg))
            drv.reset_counters()
            fn, counter = drv.step_fn(block)
            t0 = time.perf_counter()
            y = se.replay_profile(fn, ref, inp.phi, inp.temps, init, y0).records["y"]
            dt = time.perf_counter() - t0
            if counter[0] != T:
                raise RuntimeError(f"step function called {counter[0]} times for {T} steps")
            clip_all.merge(drv.clip)
            for o, f in drv.flips.items():
                flips_all[o]["steps"] += f["steps"]
                flips_all[o]["max_lsb"] = max(flips_all[o]["max_lsb"], f["max_lsb"])
            for o, v in drv.lo_err.items():
                for kk in v:
                    lo_all[o][kk] = max(lo_all[o][kk], v[kk])
            np.maximum(dP_all, drv.lo_err_P, out=dP_all)
            m = B.metrics(inp.y[:, 0], refy[key], y)
            r = {"pid": pid, "init": init, "T": T, "hours": T * 0.5 / 3600, "dither_seed": D.dither_seed(pid, init),
                 **m, "time_s": dt, "flips": {o: dict(f) for o, f in drv.flips.items()},
                 "clip_steps_any": {k: v["clamp_lower_steps"] + v["clamp_upper_steps"] for k, v in drv.clip.c.items()},
                 "lo_error": lo_error_record(drv, gains),
                 "max_abs_vs_E6R": float(np.abs(y - y_e6r[key]).max()),
                 "max_abs_pm_vs_E6R": float(np.abs(y[:, 0] - y_e6r[key][:, 0]).max()),
                 "max_abs_pm_vs_E6E8_twin": float(np.abs(y[:, 0] - y_68[key][:, 0]).max()),
                 "E6R": {k: e6r_rows[key][k] for k in ("d_linf", "max_abs_diff", "trend_k", "growth_k", "promo_pass",
                                                      "gate_thresholds_pass")},
                 "E6E8_twin": {k: tw_rows[key][k] for k in ("d_linf", "max_abs_diff", "trend_k", "growth_k",
                                                           "promo_pass", "gate_thresholds_pass")}}
            rows.append(r)
            preds[key] = y.astype(np.float32)
            log(f"s{seed} E6RS {pid}/{init}: |dy|inf {m['max_abs_diff']:.3f} K, trend {m['trend_k']:+.3f} K, dLinf "
                f"{m['d_linf']:.3f} K (E6R {r['E6R']['max_abs_diff']:.3f} / {r['E6R']['trend_k']:+.3f} / "
                f"{r['E6R']['d_linf']:.3f}); |y - y_E6R|pm {r['max_abs_pm_vs_E6R']:.3f} K; flips "
                f"{sum(f['steps'] for f in drv.flips.values())}; {dt:.0f} s")
    summ = B.summarize(rows)
    lo_rec = {**lo_all, "P_max_abs_per_channel": dP_all.tolist(), "dc_gain_pm_k_per_unit_P": gains.tolist(),
              "P_error_k_per_channel": (dP_all * np.abs(gains)).tolist(),
              "P_error_k_sum_bound": float((dP_all * np.abs(gains)).sum())}
    res = {"seed": seed, "build": variant, "files": {"A": {"file": pa, "md5": G.file_md5(pa)},
                                                    "B": {"file": pb, "md5": G.file_md5(pb)}},
           "reference": B.ref_path(seed), "rows": rows, "summary": summ, "E6R_summary": e6r["summary"],
           "E6E8_twin_summary": e6r["E6E8_twin"]["summary"], "bench_E6_summary": e6r["bench_E6_summary"],
           "replay_flips_ort_vs_torch": flips_all, "steps_total": int(sum(r["T"] for r in rows)),
           "clip": {"steps": clip_all.steps, "points": clip_all.c}, "lo_rounding_error": lo_rec,
           "max_abs_pm_vs_E6R": max(r["max_abs_pm_vs_E6R"] for r in rows),
           "max_abs_pm_vs_E6E8_twin": max(r["max_abs_pm_vs_E6E8_twin"] for r in rows),
           "time_s": time.perf_counter() - t_all, "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    d = out_dir(seed)
    np.savez_compressed(d / "E6RS_y.npz", **preds)
    jdump(res, d / "E6RS.json")
    log(f"s{seed} E6RS done: worst |dy|inf {summ['worst_max_abs_diff']:.3f} K ({summ['worst_max_abs_diff_replay']}), "
        f"worst |trend| {summ['worst_abs_trend_k']:.3f} K, worst dLinf {summ['worst_d_linf']:.3f} K; promotion "
        f"{'PASS' if summ['promotion_pass'] else 'fail'} ({summ['n_promo_pass']}/14); lo P error bound "
        f"{lo_rec['P_error_k_sum_bound']:.2e} K; {res['time_s']:.0f} s")
    return res


# ------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------
def fnum(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def stage_report(seeds: Sequence[int] = GATE_SEEDS) -> dict:
    prev = jload(DEV_JSON) if DEV_JSON.exists() else {}
    out: dict[str, Any] = {"plan": "§41.2 phase B (dev check of the realized build; not a gate read)",
                           "created": prev.get("created", time.strftime("%Y-%m-%d %H:%M:%S %Z")),
                           "build_json": BUILD_JSON, "promotion_rule": B.PROMO, "gate_thresholds": B.GATE, "seeds": {}}
    build = jload(BUILD_JSON) if BUILD_JSON.exists() else {"seeds": {}}
    for s in seeds:
        rec: dict[str, Any] = {}
        p_rows, p_dev = out_dir(s) / "rows_check.json", out_dir(s) / "E6R.json"
        if p_rows.exists():
            rec["rows_check"] = jload(p_rows)
        if p_dev.exists():
            dev = jload(p_dev)
            rec["dev"] = dev
            if str(s) in build.get("seeds", {}):
                build["seeds"][str(s)]["clipping_dev_replays"] = {
                    "source": rel(p_dev), "steps": dev["clip"]["steps"], "points": dev["clip"]["points"],
                    "note": "counted on the torch twin's pre-quantiser values of every step's ORT feeds (the twin "
                            "matches ORT up to the code flips listed in E6R.json)"}
        if rec:
            out["seeds"][str(s)] = rec
    if build.get("seeds"):
        jdump(build, BUILD_JSON)
    # variant E6R-S (appended after the E6R report)
    b2 = jload(BUILD_JSONS["e6rs"]) if BUILD_JSONS["e6rs"].exists() else {"seeds": {}}
    e6rs: dict[str, Any] = {"seeds": {}}
    for s in seeds:
        rec = {}
        p_rows, p_dev = out_dir(s) / ROWS_JSON["e6rs"], out_dir(s) / "E6RS.json"
        if p_rows.exists():
            rec["rows_check"] = jload(p_rows)
        if p_dev.exists():
            dev = jload(p_dev)
            rec["dev"] = dev
            if str(s) in b2.get("seeds", {}):
                b2["seeds"][str(s)]["clipping_dev_replays"] = {
                    "source": rel(p_dev), "steps": dev["clip"]["steps"], "points": dev["clip"]["points"],
                    "note": "counted on the torch twin's pre-quantiser values of every step's ORT feeds"}
                b2["seeds"][str(s)]["lo_rounding_error_dev_replays"] = dev["lo_rounding_error"]
        if rec:
            e6rs["seeds"][str(s)] = rec
    if e6rs["seeds"]:
        e6rs["appended"] = prev.get("e6rs", {}).get("appended", time.strftime("%Y-%m-%d %H:%M:%S %Z"))
        e6rs["build_json"] = BUILD_JSONS["e6rs"]
        out["e6rs"] = e6rs
        jdump(b2, BUILD_JSONS["e6rs"])
    jdump(out, DEV_JSON)
    DEV_MD.write_text(render_md(out, build, b2), encoding="utf-8")
    log(f"report -> {rel(DEV_JSON)}, {rel(DEV_MD)}")
    return out


def render_md(r: Mapping, build: Mapping, build_e6rs: Mapping | None = None) -> str:
    L: list[str] = []
    a = L.append
    a("# Step 19 phase B — the E6 arm realized as two int8 Gemm graphs: development check (plan §41.2; not a gate read)")
    a("")
    a(f"Generated {r['created']} by `scripts/19b_int8_dither_build.py`; machine-readable record `{rel(DEV_JSON)}`; "
      f"build record `{rel(BUILD_JSON)}`; per-step predictions in `models/export/step19/s<seed>/realized/` (git-ignored).")
    a("")
    a("Facts only. Dev profiles {11, 12, 51, 61, 65, 72, 81} × (oracle-lsq, cold); reference = the bench's torch float64 "
      "cell + fp64 M55 update (`reference_fp64.npz`). E6R = the two graph files in ORT (`ORT_DISABLE_ALL`, 1 thread) "
      "driven by the software of `thermal.export.dither_graph.RealizationDriver`; E6+E8 twin = the bench's `DitherCell` "
      "with E6's configuration and the float head reading the float phi (what the realization computes, emulated); "
      "bench E6 = the bench's saved E6 rows (float head on the dequantised dithered phi).")
    a("")
    a(f"Promotion rule (every dev replay): ‖Δŷ_pm‖∞ ≤ {B.PROMO['max_abs_diff']} K, |trend| ≤ {B.PROMO['trend']} K, "
      f"ΔL∞ ≤ {B.PROMO['d_linf']} K. Gate thresholds beside: {B.GATE['max_abs_diff']} / {B.GATE['trend']} / "
      f"{B.GATE['d_linf']} K.")
    a("")
    a("## Check 2: dev replays")
    a("")
    a("| seed | build | worst ΔL∞ K | worst ‖Δŷ_pm‖∞ K (replay) | worst \\|trend\\| K (replay) | worst growth K | "
      "promotion | replays passing | gate thresholds |")
    a("|---|---|---|---|---|---|---|---|---|")
    for s, rec in r["seeds"].items():
        if "dev" not in rec:
            continue
        dev = rec["dev"]
        for name, sm in (("E6R (realized, ORT)", dev["summary"]), ("E6+E8 twin (bench cell)", dev["E6E8_twin"]["summary"]),
                         ("bench E6 (saved)", dev["bench_E6_summary"])):
            a(f"| {s} | {name} | {fnum(sm['worst_d_linf'])} | {fnum(sm['worst_max_abs_diff'])} "
              f"({sm['worst_max_abs_diff_replay']}) | {fnum(sm['worst_abs_trend_k'])} ({sm['worst_trend_replay']}) | "
              f"{fnum(sm['worst_growth_k'])} | {'pass' if sm['promotion_pass'] else 'fail'} | {sm['n_promo_pass']}/14 | "
              f"{'pass' if sm['gate_thresholds_pass_all'] else 'fail'} ({sm['n_gate_thresholds_pass']}/14) |")
    a("")
    for s, rec in r["seeds"].items():
        if "dev" not in rec:
            continue
        dev = rec["dev"]
        tw = {f"{x['pid']}_{x['init']}": x for x in dev["E6E8_twin"]["rows"]}
        a(f"### Seed {s}: per replay (E6R / E6+E8 twin / bench E6)")
        a("")
        a("| replay | T | ΔL∞ K | ‖Δŷ_pm‖∞ K | trend K | growth K | promotion | gate thr. | E6R − twin max \\|Δŷ\\| K | "
          "E6R − bench E6 max \\|Δŷ_pm\\| K | code flips ORT vs twin (steps) |")
        a("|---|---|---|---|---|---|---|---|---|---|---|")
        for x in dev["rows"]:
            k = f"{x['pid']}_{x['init']}"
            t, e = tw[k], x["bench_E6"]
            fl = sum(f["steps"] for f in x["flips"].values())
            a(f"| {x['pid']}/{x['init']} | {x['T']} | {fnum(x['d_linf'])} / {fnum(t['d_linf'])} / {fnum(e['d_linf'])} | "
              f"{fnum(x['max_abs_diff'])} / {fnum(t['max_abs_diff'])} / {fnum(e['max_abs_diff'])} | "
              f"{x['trend_k']:+.3f} / {t['trend_k']:+.3f} / {e['trend_k']:+.3f} | "
              f"{x['growth_k']:+.3f} / {t['growth_k']:+.3f} / {e['growth_k']:+.3f} | "
              f"{'pass' if x['promo_pass'] else 'FAIL'} / {'pass' if t['promo_pass'] else 'FAIL'} / "
              f"{'pass' if e['promo_pass'] else 'FAIL'} | {'pass' if x['gate_thresholds_pass'] else 'FAIL'} | "
              f"{x['max_abs_vs_E6E8_twin']:.2e} | {x['max_abs_pm_vs_bench_E6']:.3f} | {fl} |")
        a("")
        fa = dev["replay_flips_ort_vs_torch"]
        a(f"Replay-level equivalence (seed {s}): over {dev['steps_total']} steps, steps with an output code differing "
          f"between ORT and the torch twin on the same feeds: " + ", ".join(
              f"{o} {v['steps']} (max {v['max_lsb']:.0f} LSB)" for o, v in fa.items()) + ".")
        a("")
        cl = dev["clip"]["points"]
        a(f"Clipping (seed {s}, {dev['clip']['steps']} steps; clamp = the code of the value entering the quantiser, "
          "dither included, outside [−128, 127]; range = the undithered value beyond the representable edge by more "
          "than 1e-4 LSB):")
        a("")
        a("| quantiser | (scale, zp) | clamp lower / upper steps | range lower / upper steps | max excess lower / upper LSB |")
        a("|---|---|---|---|---|")
        for k in G.CLIP_POINTS:
            if k not in cl:
                continue
            c = cl[k]
            a(f"| {k} | ({c['scale']:.6g}, {c['zero_point']}) | {c['clamp_lower_steps']} / {c['clamp_upper_steps']} | "
              f"{c['range_lower_steps']} / {c['range_upper_steps']} | {c['max_excess_lower_lsb']:+.2f} / "
              f"{c['max_excess_upper_lsb']:+.2f} |")
        a("")
    a("## Check 1: 1,024 dev rows (`dev_rows.npz` of the bench; draws of the stream with seed "
      f"{ROWS_DITHER_SEED})")
    a("")
    for s, rec in r["seeds"].items():
        if "rows_check" not in rec:
            continue
        rc = rec["rows_check"]
        a(f"### Seed {s}")
        a("")
        a("ORT vs the torch twin, per graph on identical inputs (codes of the graph outputs):")
        a("")
        a("| output | max diff LSB | rows differing | elements differing |")
        a("|---|---|---|---|")
        for k, v in rc["graph_ort_vs_torch_lsb"].items():
            a(f"| {k} | {v['max_lsb']:.0f} | {v['rows_differing']} / {v['n_rows']} | {v['elements_differing']} |")
        a("")
        a("ORT-driven step vs torch-driven step (whole software step, same rows and draws):")
        a("")
        a("| quantity | max diff | rows differing |")
        a("|---|---|---|")
        for k, v in rc["step_ort_vs_torch"].items():
            mx = f"{v['max_lsb']:.0f} LSB" if "max_lsb" in v else f"{v['max_abs']:.2e}"
            a(f"| {k} | {mx} | {v['rows_differing']} |")
        a("")
        vs = rc["realization_vs_bench"]
        a("Realization (ORT) vs the bench's E6 cell, codes:")
        a("")
        a("| code | max diff LSB | rows differing |")
        a("|---|---|---|")
        for k, v in vs["vs_E6_codes"].items():
            a(f"| {k} | {v['max_lsb']:.0f} | {v['rows_differing']} / {v['n_rows']} |")
        a("")
        a(f"Pre-activations entering the output quantiser (dither included), realization − bench E6, on rows whose input "
          f"codes agree (phi codes equal on {vs['phi_codes_equal_rows']} rows, h codes on {vs['h_codes_equal_rows']}):")
        a("")
        a("| output | rows | max / mean total LSB | max / mean weight part LSB | max / mean dither part LSB |")
        a("|---|---|---|---|---|")
        for k, v in vs["pre_activation_vs_E6"].items():
            a(f"| {k} | {v['rows_compared']} | {v['max_total_lsb']:.4f} / {v['mean_total_lsb']:.4f} | "
              f"{v['max_weight_part_lsb']:.4f} / {v['mean_weight_part_lsb']:.4f} | {v['max_dither_part_lsb']:.4f} / "
              f"{v['mean_dither_part_lsb']:.4f} |")
        a("")
        a("Outputs, max |Δ| (rows differing):")
        a("")
        a("| output | realization − E6+E8 twin | realization − bench E6 | bench E6 − E6+E8 twin |")
        a("|---|---|---|---|")
        for k in ("P", "g", "rho", "mu"):
            x, y, z = vs["vs_E6E8_outputs"][k], vs["vs_E6_outputs"][k], vs["E6_vs_E6E8_outputs"][k]
            a(f"| {k} | {x['max_abs']:.2e} ({x['rows_differing']}) | {y['max_abs']:.2e} ({y['rows_differing']}) | "
              f"{z['max_abs']:.2e} ({z['rows_differing']}) |")
        a("")
    if r.get("e6rs"):
        L.extend(render_md_e6rs(r["e6rs"], build_e6rs or {"seeds": {}}))
    a("## Not run")
    a("")
    a("* The gate stage (plan §41 read) was not run: no gate profile was loaded, replayed or evaluated, and no step-7b "
      "file built from gate rows was opened.")
    a("* No Developer Cloud run (the package stage only writes files).")
    if r.get("e6rs"):
        a("* E6R-S: no emulation twin of its own (the bench has no arm with the hi rounding separate from the lo "
          "term); it is compared with E6R and the E6 + E8 twin.")
    a("")
    return "\n".join(L)


def render_md_e6rs(e: Mapping, b2: Mapping) -> list[str]:
    L: list[str] = []
    a = L.append
    a(f"## Variant E6R-S (software add) — appended {e['appended']}")
    a("")
    a("Graphs `reports/export/step19_dither/sfan_v3d_s<seed>_e6rs_graph_{a,b}.onnx` (build record "
      f"`{rel(BUILD_JSONS['e6rs'])}`): Gemm_hi -> Q/DQ with the PTQ pre-activation qparams (the dither columns stay in "
      "W_hi: the dithered rounding) and Gemm_lo -> Q/DQ with the lo range are both graph outputs (graph A: z_fc1_hi, "
      "z_fc1_lo, z_g_hi, z_g_lo; graph B: z_P_hi, z_P_lo); no Add. The software computes z = DQ(hi) + DQ(lo) in "
      "float64 and continues as E6R (tanh, the dithered requantisation of h, sigmoid, the float head on the float phi).")
    a("")
    a("| seed | graph | bytes | md5 | ops | float compute nodes (7b rule) |")
    a("|---|---|---|---|---|---|")
    for s, rec in b2.get("seeds", {}).items():
        for g in ("A", "B"):
            h = rec["graphs"][g]
            ops = ", ".join(f"{k} {v}" for k, v in h["ops"].items())
            a(f"| {s} | {g} | {h['bytes']} | `{h['md5']}` | {ops} | {h['float_compute_nodes_7b_rule'] or 'none'} |")
    a("")
    a("Gemm_lo output quantisers (MinMax of W_lo x over the full trajectories of the 55 non-dev training profiles, "
      "widened by 10 % of the span on each side; graph B's x = the undithered realized h_q):")
    a("")
    a("| seed | lo tensor | pool min / max | widened range | scale | zero point | lo LSB / pre-activation LSB |")
    a("|---|---|---|---|---|---|---|")
    for s, rec in b2.get("seeds", {}).items():
        for p, v in rec["gemm_lo_output"].items():
            a(f"| {s} | {G.GEMM_BLOCKS[p][2]}_lo | {v['pool_min']:+.5f} / {v['pool_max']:+.5f} | "
              f"[{v['widened'][0]:+.5f}, {v['widened'][1]:+.5f}] | {v['qparams'][0]:.4e} | {v['qparams'][1]} | "
              f"{v['lsb_over_s_z']:.4f} |")
    a("")
    a("### Dev replays (E6R-S beside E6R and the E6 + E8 twin)")
    a("")
    a("| seed | build | worst ΔL∞ K | worst ‖Δŷ_pm‖∞ K (replay) | worst \\|trend\\| K (replay) | worst growth K | "
      "promotion | replays passing | gate thresholds |")
    a("|---|---|---|---|---|---|---|---|---|")
    for s, rec in e["seeds"].items():
        if "dev" not in rec:
            continue
        dev = rec["dev"]
        for name, sm in (("E6R-S (ORT)", dev["summary"]), ("E6R (ORT)", dev["E6R_summary"]),
                         ("E6+E8 twin", dev["E6E8_twin_summary"])):
            a(f"| {s} | {name} | {fnum(sm['worst_d_linf'])} | {fnum(sm['worst_max_abs_diff'])} "
              f"({sm['worst_max_abs_diff_replay']}) | {fnum(sm['worst_abs_trend_k'])} ({sm['worst_trend_replay']}) | "
              f"{fnum(sm['worst_growth_k'])} | {'pass' if sm['promotion_pass'] else 'fail'} | {sm['n_promo_pass']}/14 | "
              f"{'pass' if sm['gate_thresholds_pass_all'] else 'fail'} ({sm['n_gate_thresholds_pass']}/14) |")
    a("")
    for s, rec in e["seeds"].items():
        if "dev" not in rec:
            continue
        dev = rec["dev"]
        a(f"#### Seed {s}: per replay (E6R-S / E6R / E6+E8 twin)")
        a("")
        a("| replay | T | ΔL∞ K | ‖Δŷ_pm‖∞ K | trend K | growth K | promotion | gate thr. | E6R-S − E6R max \\|Δŷ_pm\\| K | "
          "code flips ORT vs twin (steps) |")
        a("|---|---|---|---|---|---|---|---|---|---|")
        for x in dev["rows"]:
            e1, t = x["E6R"], x["E6E8_twin"]
            fl = sum(f["steps"] for f in x["flips"].values())
            a(f"| {x['pid']}/{x['init']} | {x['T']} | {fnum(x['d_linf'])} / {fnum(e1['d_linf'])} / {fnum(t['d_linf'])} | "
              f"{fnum(x['max_abs_diff'])} / {fnum(e1['max_abs_diff'])} / {fnum(t['max_abs_diff'])} | "
              f"{x['trend_k']:+.3f} / {e1['trend_k']:+.3f} / {t['trend_k']:+.3f} | "
              f"{x['growth_k']:+.3f} / {e1['growth_k']:+.3f} / {t['growth_k']:+.3f} | "
              f"{'pass' if x['promo_pass'] else 'FAIL'} / {'pass' if e1['promo_pass'] else 'FAIL'} / "
              f"{'pass' if t['promo_pass'] else 'FAIL'} | {'pass' if x['gate_thresholds_pass'] else 'FAIL'} | "
              f"{x['max_abs_pm_vs_E6R']:.3f} | {fl} |")
        a("")
        fa = dev["replay_flips_ort_vs_torch"]
        a(f"Replay-level equivalence (seed {s}, {dev['steps_total']} steps): steps with a graph-output code differing "
          "between ORT and the torch twin on the same feeds: " + ", ".join(
              f"{o} {v['steps']} (max {v['max_lsb']:.0f} LSB)" for o, v in fa.items()) + ".")
        a("")
        lo = dev["lo_rounding_error"]
        a(f"Lo-rounding error (seed {s}, every step of the 14 replays): max |DQ(Q(lo)) − lo| = " + ", ".join(
            f"{k} {lo[k]['max_abs']:.2e} ({lo[k]['max_lsb_of_s_z']:.4f} LSB of the pre-activation)"
            for k in ("z_fc1", "z_g", "z_P")) + "; through σ and the pm DC gains of P_2..P_6 ("
          + ", ".join(f"{g:.1f}" for g in lo["dc_gain_pm_k_per_unit_P"]) + " K per unit P): max |ΔP| per channel "
          + ", ".join(f"{v:.2e}" for v in lo["P_max_abs_per_channel"]) + " -> "
          + ", ".join(f"{v:.2e}" for v in lo["P_error_k_per_channel"]) + f" K; sum {lo['P_error_k_sum_bound']:.2e} K.")
        a("")
        cl = dev["clip"]["points"]
        a(f"Clipping (seed {s}, {dev['clip']['steps']} steps; definitions as for E6R; z_* = the hi quantiser with the "
          "PTQ pre-activation qparams, z_*:lo = the lo quantiser):")
        a("")
        a("| quantiser | (scale, zp) | clamp lower / upper steps | range lower / upper steps | max excess lower / upper LSB |")
        a("|---|---|---|---|---|")
        for k in G.CLIP_POINTS:
            if k not in cl:
                continue
            c = cl[k]
            a(f"| {k} | ({c['scale']:.6g}, {c['zero_point']}) | {c['clamp_lower_steps']} / {c['clamp_upper_steps']} | "
              f"{c['range_lower_steps']} / {c['range_upper_steps']} | {c['max_excess_lower_lsb']:+.2f} / "
              f"{c['max_excess_upper_lsb']:+.2f} |")
        a("")
    a("### Bit-level check, 1,024 dev rows per seed (draws of the stream with seed " f"{ROWS_DITHER_SEED})")
    a("")
    a("| seed | output | max diff LSB (ORT vs twin, identical inputs) | rows differing |")
    a("|---|---|---|---|")
    for s, rec in e["seeds"].items():
        if "rows_check" not in rec:
            continue
        for k, v in rec["rows_check"]["graph_ort_vs_torch_lsb"].items():
            a(f"| {s} | {k} | {v['max_lsb']:.0f} | {v['rows_differing']} / {v['n_rows']} |")
    a("")
    for s, rec in e["seeds"].items():
        if "rows_check" not in rec:
            continue
        rc = rec["rows_check"]
        stp = rc["step_ort_vs_torch"]
        mx = max((v.get("max_lsb", v.get("max_abs", 0.0)) for v in stp.values()))
        z = rc["realization_vs_bench"]["z_minus_bench_E6_z"]
        lo = rc["lo_rounding_error_rows"]
        a(f"Seed {s}: ORT-driven vs torch-driven step, largest difference over codes, z, P, g, ρ, μ: {mx:.2e}. "
          "z (E6R-S, float) − z (bench E6 cell, on its grid) on the same rows and draws, LSB of the pre-activation: "
          + ", ".join(f"{k} max {v['max_abs_lsb']:.3f} / mean {v['mean_lsb']:+.4f} / mean abs {v['mean_abs_lsb']:.3f} "
                      f"(hi code ≠ bench code on {v['hi_code_vs_bench_code_rows_differing']} rows)"
                      for k, v in z.items())
          + f". Lo-rounding error on the rows: " + ", ".join(
              f"{k} {lo[k]['max_lsb_of_s_z']:.4f} LSB" for k in ("z_fc1", "z_g", "z_P"))
          + f"; P error sum {lo['P_error_k_sum_bound']:.2e} K.")
        a("")
    return L


# ------------------------------------------------------------------------------------------------
# Developer Cloud package
# ------------------------------------------------------------------------------------------------
def stage_package(seed: int, data, variant: str = "e6r") -> dict:
    from thermal.export.verify_stateful_ort import write_valio_npz

    base = B.load_base(seed)
    rows = B.dev_rows(seed, data, base)
    phi = np.asarray(rows["phi"], np.float32)[:N_PKG_ROWS]
    tok = np.asarray(rows["state_tokens"], np.float32)[:N_PKG_ROWS]
    U = D.DitherStream(ROWS_DITHER_SEED).block(len(phi), D.draws_per_step(base.cfg))
    pa, pb = graph_paths(seed, variant=variant)
    drv = G.make_driver(pa, pb, base, h_qparams(seed), "ort")
    drv.enable_trace()
    for i in range(len(phi)):
        drv.step(phi[i:i + 1], tok[i:i + 1], U[i])
    XA = np.stack([t["xa"] for t in drv.trace]).astype(np.float32)
    XB = np.stack([t["xb"] for t in drv.trace]).astype(np.float32)
    ort = G.OrtBackend(pa, pb)
    oa = [ort("A", XA[i:i + 1]) for i in range(len(XA))]
    ob = [ort("B", XB[i:i + 1]) for i in range(len(XB))]
    PKG_DIR.mkdir(parents=True, exist_ok=True)
    man = {"seed": seed, "variant": variant, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "rows": int(len(XA)),
           "rows_source": B.seed_dir(seed) / "dev_rows.npz", "dither_seed": ROWS_DITHER_SEED, "files": {}}
    for graph, src, X, outs in (("A", pa, XA, oa), ("B", pb, XB, ob)):
        dst = PKG_DIR / src.name
        shutil.copyfile(src, dst)
        names = [o.name for o in onnx.load(str(src)).graph.output]
        y = {k: np.concatenate([o[k] for o in outs]) for k in names}
        vio = PKG_DIR / (src.stem + "_valio.npz")
        write_valio_npz({G.GRAPH_INPUT[graph]: X}, y, vio, onnx_path=src)
        man["files"][graph] = {"onnx": dst, "md5": G.file_md5(dst), "bytes": dst.stat().st_size, "valio": vio,
                               "valio_md5": G.file_md5(vio), "inputs": [G.GRAPH_INPUT[graph]], "outputs": names}
    jdump(man, PKG_DIR / f"sfan_v3d_s{seed}_{variant}_devcloud.json")
    log(f"s{seed} package -> {rel(PKG_DIR)}")
    return man


# ------------------------------------------------------------------------------------------------
# gate stage (one read; never run by the development work)
# ------------------------------------------------------------------------------------------------
class GateRefused(SystemExit):
    """The gate stage refused to run."""


class GateData(B.Data):
    """The gate stage's loader: the seven gate profiles only, read from the processed cache exactly as the bench
    reads the development profiles (C-contract de-glitch, physical scaling). Constructed only inside
    :func:`stage_gate`, after its refusal checks."""

    def raw(self, pid: int) -> np.ndarray:
        pid = int(pid)
        if pid not in B.GATE_IDS:
            raise B.GateProfileError(f"the gate loader reads the gate profiles {sorted(B.GATE_IDS)} only")
        with np.load(self.proc / B.CACHE_NPZ, allow_pickle=False) as z:
            a = z[B.profile_key(pid)]
        if a.shape != (self.n_rows[pid], len(B.COLUMNS)):
            raise RuntimeError(f"profile {pid}: shape {a.shape} differs from the cache metadata")
        mode, step_k, window = B.DEGLITCH
        return B.deglitch_profile(a, mode, step_k, window)

    def inp(self, pid: int):
        pid = int(pid)
        if pid not in B.GATE_IDS:
            raise B.GateProfileError(f"the gate loader reads the gate profiles {sorted(B.GATE_IDS)} only")
        if pid not in self._cache:
            self._cache[pid] = B.prepare_profile(self.raw(pid), pid, self.stats)
        return self._cache[pid]


def gate_preflight(gate_read: bool, profiles: Sequence[int] | None, out: Path, reference: str | None,
                   max_steps: int | None) -> tuple[list[int], bool]:
    """The refusal logic of the gate stage; returns (profiles, override). Raises :class:`GateRefused`."""
    out = Path(out)
    if not gate_read:
        raise GateRefused("gate stage refused: it runs only with --gate-read (plan §41: one gate read per build)")
    marker = out / MARKER_NAME
    if marker.exists():
        raise GateRefused(f"gate stage refused: the read marker {rel(marker)} exists (the gate read was made)")
    override = profiles is not None
    if not override:
        if reference is not None or max_steps is not None:
            raise GateRefused("gate stage refused: --reference / --max-steps apply only to a --profiles override")
        if set(GATE_ORDER) != set(B.GATE_IDS):
            raise RuntimeError("gate profile list differs from the bench's")
        return list(GATE_ORDER), False
    for p in profiles:
        B.assert_not_gate(p)                         # an override is a development run: the guard applies
    if out.resolve() == REPORTS.resolve():
        raise GateRefused("gate stage refused: a --profiles override must write to an --out-dir other than reports/")
    if reference is None:
        raise GateRefused("gate stage refused: a --profiles override needs --reference")
    return [int(p) for p in profiles], True


GATE_ORDER: tuple[int, ...] = (16, 20, 48, 53, 60, 58, 71)       # 7b's order (fold-C test G + HPO 58 + val 71)


def _reference(seed: int, override: bool, reference: str | None) -> tuple[dict[str, np.ndarray], Path]:
    if override:
        p = Path(reference.format(seed=seed))
        return dict(np.load(p)), p
    p = EXPORT_7B / f"sfan_v3d_s{seed}" / "replay_fp32.npz"
    return dict(np.load(p)), p


def _ref_key(refd: Mapping[str, np.ndarray], pid: int, init: str) -> str:
    for k in (f"{pid}_{init}_fp32", f"{pid}_{init}"):
        if k in refd:
            return k
    raise KeyError(f"no reference for {pid}/{init}")


def stage_gate(gate_read: bool, seeds: Sequence[int] = GATE_SEEDS, profiles: Sequence[int] | None = None,
               reference: str | None = None, out: Path = REPORTS, max_steps: int | None = None,
               build_dir: Path = BUILD_DIR, variant: str = "e6r") -> dict:
    """The plan-§41 gate read of the realized build ``variant`` (module docstring)."""
    out = Path(out)
    if variant not in VARIANTS:
        raise GateRefused(f"gate stage refused: unknown variant {variant!r}")
    plist, override = gate_preflight(gate_read, profiles, out, reference, max_steps)
    build = jload(build_dir / BUILD_JSONS[variant].name)
    files = {}
    for seed in seeds:
        pa, pb = graph_paths(seed, build_dir, variant)
        rec = build["seeds"][str(seed)]["graphs"]
        for graph, p in (("A", pa), ("B", pb)):
            if G.file_md5(p) != rec[graph]["md5"]:
                raise RuntimeError(f"{rel(p)} differs from the file recorded in build.json")
        files[str(seed)] = {"A": {"file": pa, "md5": G.file_md5(pa)}, "B": {"file": pb, "md5": G.file_md5(pb)}}
    out.mkdir(parents=True, exist_ok=True)
    marker = out / MARKER_NAME
    started = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    jdump({"status": "started", "started": started, "variant": variant, "profiles": plist, "seeds": list(seeds),
           "override": override, "files": files, "argv": sys.argv}, marker)
    data = B.Data() if override else GateData()
    torch.set_num_threads(2)
    rows, ref_check, refs = [], {}, {}
    t_all = time.perf_counter()
    # 1) the fp32 self-check of every seed, before any int8 replay: an input mismatch aborts with no int8 number
    for seed in seeds:
        base = B.load_base(seed)
        ref = B.m55(base)
        refd, ref_file = _reference(seed, override, reference)
        refs[seed] = refd
        fp32 = EXPORT_7B / f"sfan_v3d_s{seed}" / f"sfan_v3d_s{seed}_fp32.onnx"
        dev = []
        for pid in plist:
            inp = data.inp(pid)
            T = len(inp.phi) if max_steps is None else min(len(inp.phi), int(max_steps))
            for init in B.INITS:
                y0 = inp.y[0] if init == "oracle" else None
                yf = se.replay_profile(fp32, ref, inp.phi[:T], inp.temps[:T], init, y0).records["y"]
                dev.append(float(np.abs(yf - refd[_ref_key(refd, pid, init)][:T]).max()))
        ref_check[str(seed)] = {"reference": ref_file, "fp32_cell": fp32, "max_abs_fp32_replay_vs_reference": max(dev),
                                "n_replays": len(dev)}
        log(f"s{seed} gate: fp32 replay vs the reference max |dy| {max(dev):.2e} K over {len(dev)} replays")
        if max(dev) > FP32_SELF_CHECK_K:
            raise RuntimeError(f"s{seed}: the fp32 replay misses the reference by {max(dev):.2e} K (> "
                               f"{FP32_SELF_CHECK_K} K): inputs differ; gate read aborted before any int8 replay")
    # 2) the int8 replays of the realized build
    for seed in seeds:
        base = B.load_base(seed)
        ref = B.m55(base)
        refd = refs[seed]
        pa, pb = graph_paths(seed, build_dir, variant)
        drv = G.make_driver(pa, pb, base, h_qparams(seed), "ort")
        for pid in plist:
            inp = data.inp(pid)
            T = len(inp.phi) if max_steps is None else min(len(inp.phi), int(max_steps))
            for init in B.INITS:
                y0 = inp.y[0] if init == "oracle" else None
                block = D.DitherStream(D.dither_seed(pid, init)).block(T, D.draws_per_step(base.cfg))
                fn, counter = drv.step_fn(block)
                rr = se.replay_profile(fn, ref, inp.phi[:T], inp.temps[:T], init, y0)
                if counter[0] != T:
                    raise RuntimeError(f"step function called {counter[0]} times for {T} steps")
                y = rr.records["y"]
                k = _ref_key(refd, pid, init)
                g = se.gate_metrics(inp.y[:T, 0], refd[k][:T], y)
                g["growth_k"] = abs(g["mean_last_h"]) - abs(g["mean_first_h"])
                mk = f"{pid}_{init}_margin"
                if mk in refd:
                    g["margin_max_abs_diff"] = float(np.abs(rr.records["margin"] - refd[mk][:T]).max())
                g["finite"] = bool(np.isfinite(y).all())
                rows.append({"seed": seed, "pid": pid, "init": init, "T": T,
                             "dither_seed": D.dither_seed(pid, init), **g})
    summary = {str(s): _gate_summary([r for r in rows if r["seed"] == s]) for s in seeds}
    res = {"plan": "§41 (gate read of the step-19 build: E6 realized, head_float)", "build": variant,
           "started": started, "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "override": override,
           "protocol": {"profiles": plist, "inits": list(B.INITS), "seeds": list(seeds), "ort_mode": "ORT_DISABLE_ALL",
                        "m55": "float64", "reference": "models/export/sfan_v3d_s{seed}/replay_fp32.npz (step 7b)"
                        if not override else reference, "max_steps": max_steps,
                        "limits": {"d_linf": 0.2, "max_abs_diff": 0.3, "trend": 0.1},
                        "pass": "all three criteria on every profile and init of every seed; growth beside"},
           "files": files, "reference_check": ref_check, "rows": rows, "summary": summary,
           "pass_all_seeds": all(v["pass"] for v in summary.values()), "wall_s": time.perf_counter() - t_all}
    jdump(res, out / f"{GATE_STEM}.json")
    (out / f"{GATE_STEM}.md").write_text(render_gate_md(res), encoding="utf-8")
    jdump({"status": "finished", "started": started, "finished": res["finished"], "variant": variant, "profiles": plist,
           "seeds": list(seeds), "override": override, "files": files, "result": rel(out / f"{GATE_STEM}.json"),
           "argv": sys.argv}, marker)
    log(f"gate stage done ({'override' if override else 'GATE READ'}) -> {rel(out / (GATE_STEM + '.json'))}")
    return res


def _gate_summary(sub: list[dict]) -> dict:
    w = lambda k: max(sub, key=lambda r: abs(r[k]))  # noqa: E731
    return {"n": len(sub), "pass": all(r["pass"] for r in sub), "n_pass": sum(r["pass"] for r in sub),
            "pass_d_linf": all(r["pass_d_linf"] for r in sub), "pass_diff": all(r["pass_diff"] for r in sub),
            "pass_trend": all(r["pass_trend"] for r in sub), "pass_growth": all(r["pass_growth"] for r in sub),
            "worst_d_linf": max(r["d_linf"] for r in sub), "worst_max_abs_diff": w("max_abs_diff")["max_abs_diff"],
            "worst_max_abs_diff_replay": f"{w('max_abs_diff')['pid']}/{w('max_abs_diff')['init']}",
            "worst_abs_trend_k": abs(w("trend_k")["trend_k"]),
            "worst_trend_replay": f"{w('trend_k')['pid']}/{w('trend_k')['init']}",
            "worst_growth_k": max(r["growth_k"] for r in sub)}


def render_gate_md(r: Mapping) -> str:
    L = [f"# Step 19 gate read (plan §41), build {r['build']} — "
         f"{'OVERRIDE (development profiles; not the gate read)' if r['override'] else 'the read'}",
         "", f"Generated {r['finished']} by `scripts/19b_int8_dither_build.py --stages gate`; record "
         f"`{GATE_STEM}.json`. Started {r['started']}.", "",
         f"Protocol: profiles {r['protocol']['profiles']} × {r['protocol']['inits']} × seeds {r['protocol']['seeds']}; "
         f"ORT `ORT_DISABLE_ALL` with the fp64 M55 update; reference {r['protocol']['reference']}; limits ΔL∞ ≤ 0.2 K, "
         "‖Δŷ_pm‖∞ ≤ 0.3 K, |OLS trend × duration| ≤ 0.1 K (growth beside, not a criterion).", "",
         "| seed | pass | replays passing | worst ΔL∞ K | worst ‖Δŷ_pm‖∞ K (replay) | worst \\|trend\\| K (replay) | "
         "worst growth K |", "|---|---|---|---|---|---|---|"]
    for s, v in r["summary"].items():
        L.append(f"| {s} | {'pass' if v['pass'] else 'FAIL'} | {v['n_pass']}/{v['n']} | {v['worst_d_linf']:.3f} | "
                 f"{v['worst_max_abs_diff']:.3f} ({v['worst_max_abs_diff_replay']}) | {v['worst_abs_trend_k']:.3f} "
                 f"({v['worst_trend_replay']}) | {v['worst_growth_k']:+.3f} |")
    L += ["", "| seed | replay | ΔL∞ K | ‖Δŷ_pm‖∞ K | trend K | growth K | pass |", "|---|---|---|---|---|---|---|"]
    for x in r["rows"]:
        L.append(f"| {x['seed']} | {x['pid']}/{x['init']} | {x['d_linf']:.3f} | {x['max_abs_diff']:.3f} | "
                 f"{x['trend_k']:+.3f} | {x['growth_k']:+.3f} | {'pass' if x['pass'] else 'FAIL'} |")
    L.append("")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------------------------
STAGES = ("build", "rows", "dev", "report", "devcloud-package", "gate")


def dry_run(args) -> None:
    print("step 19 phase B -- dry run (no profile is read, nothing is built)")
    print(f"dev profiles {B.DEV_IDS} x {B.INITS}; the gate profiles are refused outside the gate stage: "
          f"{sorted(B.GATE_IDS)}")
    for seed in (args.seeds or [0]):
        for p in (B.run_dir(seed) / "model.pt", B.ptq_file(seed, SCOPE), B.ref_path(seed),
                  B.arm_paths(seed, SCOPE, "E6")[0], *graph_paths(seed, variant=args.variant)):
            print(f"  s{seed} {'ok     ' if Path(p).exists() else 'missing'} {rel(p)}")
    m = REPORTS / MARKER_NAME
    print(f"gate marker {rel(m)}: {'EXISTS (gate stage refuses)' if m.exists() else 'absent'}")
    print(f"stages {args.stages}")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=["build", "rows", "dev", "report"], choices=list(STAGES))
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: 0 (gate: 0 1 2)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--variant", default="e6r", choices=list(VARIANTS),
                    help="e6r: Add in the graph; e6rs: software add (hi and lo graph outputs)")
    ap.add_argument("--gate-read", action="store_true", help="gate stage: make THE plan-§41 read (once)")
    ap.add_argument("--profiles", nargs="+", type=int, default=None,
                    help="gate stage: development profiles instead of the gate set (tests; guard applied)")
    ap.add_argument("--reference", default=None, help="gate stage with --profiles: reference npz ({seed} template)")
    ap.add_argument("--out-dir", default=None, help="gate stage: output folder of the record and the marker "
                                                    "(default reports/)")
    ap.add_argument("--max-steps", type=int, default=None, help="gate stage with --profiles: truncate replays")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run:
        dry_run(args)
        return
    torch.set_num_threads(args.threads)
    if "gate" in args.stages:
        if len(args.stages) != 1:
            sys.exit("the gate stage runs alone")
        stage_gate(args.gate_read, args.seeds or list(GATE_SEEDS), args.profiles, args.reference,
                   Path(args.out_dir) if args.out_dir else REPORTS, args.max_steps, variant=args.variant)
        return
    if args.profiles or args.reference or args.out_dir or args.max_steps or args.gate_read:
        sys.exit("--gate-read / --profiles / --reference / --out-dir / --max-steps belong to the gate stage")
    seeds = args.seeds or [0]
    data = B.Data() if set(args.stages) - {"report"} else None
    if "build" in args.stages:
        stage_build(seeds, data, args.variant)
    for seed in seeds:
        if "rows" in args.stages:
            stage_rows(seed, data, args.variant)
        if "dev" in args.stages:
            stage_dev(seed, data, args.variant)
        if "devcloud-package" in args.stages:
            stage_package(seed, data, args.variant)
    if "report" in args.stages:
        stage_report()


if __name__ == "__main__":
    sys.exit(main())
