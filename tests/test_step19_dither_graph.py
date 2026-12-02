"""Step 19 phase B: the E6 arm realized as two int8 Gemm graphs (``thermal.export.dither_graph``) and
the build script's gate stage (``scripts/19b_int8_dither_build.py``).

Random seeded sfan_v3d models for the construction, the column mapping, ORT vs the torch twin and the comparison
with the bench cell; the checks on the real build files and the dev-profile run of the gate stage skip when the
git-ignored outputs are missing. No test reads a gate profile."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from thermal.export import dither as D
from thermal.export import dither_graph as G
from thermal.export import qat
from thermal.models.sfan import SFAN, SFANConfig

REPO = Path(__file__).resolve().parents[1]
V3D = REPO / "configs" / "model" / "sfan_v3d.yaml"
SCRIPT = REPO / "scripts" / "19b_int8_dither_build.py"
BENCH = REPO / "scripts" / "19_int8_dither.py"
QP: dict[str, tuple[float, int]] = {
    "phi": (float(np.float32(1 / 127.5)), 0), "loss_fc1": (0.021, 42), "loss_tanh": (0.0076, 3),
    "loss_fc2": (0.041, -1), "P": (1 / 256, -128), "sched_lin": (0.028, 40), "g": (0.0078, 1),
}
QP = {k: (float(np.float32(s)), z) for k, (s, z) in QP.items()}


def _model(seed: int = 0) -> SFAN:
    torch.manual_seed(seed)
    m = SFAN(SFANConfig.from_yaml(V3D))
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.startswith("net."):
                p.add_(0.3 * torch.randn(p.shape, generator=gen))
    return m.eval()


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def script():
    return _load(SCRIPT, "step19b_int8_dither_build")


@pytest.fixture(scope="module")
def built():
    """A random model's spec (lo ranges from random phi) and its two graphs."""
    m = _model(3)
    spec = G.build_spec(m, QP)
    rng = np.random.default_rng(0)
    G.lo_qparams_from_pool(spec, rng.uniform(-1, 1, (4000, 14)).astype(np.float32))
    return m, spec, G.graph_model(spec, "A", 0), G.graph_model(spec, "B", 0)


def _rows(n: int = 64, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return (rng.uniform(-0.95, 0.95, (n, 14)).astype(np.float32),
            rng.uniform(-0.5, 1, (n, 56)).astype(np.float32))


# ------------------------------------------------------------------------------------------------
# construction
# ------------------------------------------------------------------------------------------------
def test_two_term_weight_reconstruction(built) -> None:
    _, spec, _, _ = built
    for p, g in spec.gemms.items():
        e = g.weight_error()
        assert e["within_bound"], p
        assert e["max_ratio_to_bound"] <= 1.0 + 1e-6
        assert e["lo_code_max_abs"] <= 127 and e["lo_codes_clamped"] == 0
        assert e["max_abs"] < e["int8_only_max_abs"] / 50          # the lo term removes the int8 weight error
        s_hi = G.ort_weight_scale(g.w.astype(np.float32))
        assert np.array_equal(s_hi, g.s_hi)
        assert np.array_equal(G.ort_quantize_weight(g.w.astype(np.float32), s_hi), g.w_hi)
        assert np.array_equal(g.s_lo, (g.s_hi / np.float32(254)).astype(np.float32))
        b_q, s_b = G.ort_quantize_bias(g.b.astype(np.float32), g.s_in, g.s_hi)
        assert np.array_equal(b_q, g.b_q) and np.array_equal(s_b, g.s_b)


def test_dither_columns_in_hi_only_and_scales_unchanged(built) -> None:
    _, spec, _, _ = built
    for graph in ("A", "B"):
        nm = spec.n_main(graph)
        for g in spec.graph_gemms(graph):
            hi, lo = G.full_weights(spec, graph, g)
            c0 = nm + spec.col0(graph, g.point)
            cols = hi[:, nm:].astype(int)
            assert np.array_equal(np.nonzero(cols)[1], c0 - nm + np.arange(g.n_out))   # one column per row
            assert np.array_equal(hi[np.arange(g.n_out), c0 + np.arange(g.n_out)], g.k)
            assert not lo[:, nm:].any()
            assert np.array_equal(np.abs(hi.astype(int)).max(1), np.abs(g.w_hi.astype(int)).max(1))
            a = g.width
            assert np.all((a >= 1.0) & (a < 2.0))
            assert np.all((g.k - 1) * g.s_hi.astype(np.float64) < g.s_z)             # k is the smallest such integer


def test_k_equals_the_bench_realizable_widths() -> None:
    m = _model(5)
    spec = G.build_spec(m, QP)
    qm = qat.qat_model(m, {**QP, **{k: (0.03, 0) for k in qat.HEAD_KEYS + ("state_tokens",)}}, "head_float").eval()
    amps = D.realizable_row_amplitudes(qm, tuple(G.GEMM_BLOCKS))
    for p in amps:
        assert amps[p]["k"] == spec.gemms[p].k.astype(int).tolist()
        assert np.allclose(amps[p]["widths"], spec.gemms[p].width, rtol=1e-6)


def test_column_mapping_resolution() -> None:
    rng = np.random.default_rng(2)
    s_in = float(np.float32(1 / 127.5))
    for s_z, s_hi in ((0.0212, 0.0116), (0.0277, 0.0031), (0.041, 0.0067)):
        s_hi = np.float32(s_hi)
        k = int(np.ceil(s_z / float(s_hi)))
        w_col = np.array([np.float32(k * s_hi)], np.float64)
        a = w_col[0] / s_z
        assert 1.0 <= a < 2.0
        u = D.u32_to_uniform(rng.integers(0, 2 ** 32, 20000, dtype=np.uint64).astype(np.uint32))
        d = G.column_inputs(u[:, None], w_col, s_z)
        assert np.abs(d).max() <= 0.5 / a + 1e-6
        dq = np.rint(d.astype(np.float64) / s_in) * s_in                  # the graph's input quantiser (zp 0)
        realized = w_col[0] * dq[:, 0]
        err_lsb = np.abs(realized - u.astype(np.float64) * s_z) / s_z
        assert err_lsb.max() <= a * s_in / 2 + 1e-6                        # resolution a s_in LSB
        steps = np.unique(np.round(realized / s_z, 9))
        assert np.allclose(np.diff(steps), a * s_in, rtol=1e-5)
        assert len(steps) >= 1 / (a * s_in)                                # ~64-128 levels over 1 LSB


# ------------------------------------------------------------------------------------------------
# graphs: hygiene, read-back, ORT vs torch
# ------------------------------------------------------------------------------------------------
def test_graph_hygiene_and_read_back(built, tmp_path) -> None:
    from thermal.export.onnx_utils import assert_standard_onnx, op_histogram
    from thermal.export.quantize import check_qdq_axes
    from thermal.export.sfan_export import float_compute_nodes

    _, spec, ma, mb = built
    for graph, m in (("A", ma), ("B", mb)):
        assert_standard_onnx(m)
        check_qdq_axes(m)
        assert set(op_histogram(m)) == {"QuantizeLinear", "DequantizeLinear", "Gemm", "Add"}
        fl = float_compute_nodes(m)
        assert sorted(fl) == sorted([f"{G.GEMM_BLOCKS[p][1]}/hi/Gemm" for p in G.GRAPH_POINTS[graph]]
                                    + [f"{G.GEMM_BLOCKS[p][1]}/Add" for p in G.GRAPH_POINTS[graph]])
        gp = G.GraphParams.from_model(m)
        assert gp.n_in == spec.n_in(graph)
        for bl in gp.blocks:
            g = spec.gemms[bl["point"]]
            assert np.array_equal(bl["w_col"], g.w_col)
            assert bl["k"] == g.k.astype(int).tolist()
            assert (bl["s_lo_out"], bl["z_lo_out"]) == (float(np.float32(g.lo_qparams[0])), g.lo_qparams[1])


def test_ort_equals_torch_twin(built) -> None:
    _, spec, ma, mb = built
    ort = G.OrtBackend(ma, mb)
    twin = G.TorchRealization.from_files(ma, mb)
    rng = np.random.default_rng(4)
    for graph, n_main in (("A", 14), ("B", 16)):
        n = 200
        main = rng.uniform(-0.98, 0.98, (n, n_main))
        cols = rng.uniform(-0.5, 0.5, (n, spec.n_cols(graph)))
        X = np.concatenate([main, cols], 1).astype(np.float32)
        flips = 0
        for i in range(n):
            o = ort(graph, X[i:i + 1])
            r = twin.run(graph, X[i:i + 1])
            for bl in twin.p[graph].blocks:
                dl = np.abs(G.codes_of(o[bl["output"]], bl["s_z"], bl["z_z"]) - r[bl["output"] + "_code"]).max()
                assert dl <= 1
                flips += int(dl > 0)
        assert flips <= 2                                       # float32 accumulation order only


# ------------------------------------------------------------------------------------------------
# software: slices, the E6 point, the realization vs the bench cell
# ------------------------------------------------------------------------------------------------
def test_dither_slices_are_the_bench_e6_points(built) -> None:
    m, _, ma, mb = built
    drv = G.make_driver(ma, mb, m, QP["loss_tanh"], "torch")
    lay = D.draw_layout(m.cfg)
    assert {k: (s.start, s.stop) for k, s in drv.sl.items()} == {k: lay[k] for k in G.E6_POINTS}
    bench = _load(BENCH, "step19_int8_dither_t")
    assert set(bench.arm_config("E6", "head_float", None).dither) == set(G.E6_POINTS)


def test_driver_step_formulae(built) -> None:
    """One step by hand: phi dither, column inputs, the dithered tanh quantiser, P / g from the output codes."""
    m, spec, ma, mb = built
    drv = G.make_driver(ma, mb, m, QP["loss_tanh"], "torch")
    drv.enable_trace()
    phi, tok = _rows(1, 7)
    u = D.DitherStream(123).block(1, D.draws_per_step(m.cfg))[0]
    out = drv.step(phi, tok, u)
    t = drv.trace[0]
    lay = D.draw_layout(m.cfg)
    sl = lambda k: u[slice(*lay[k])]  # noqa: E731
    s_phi = np.float32(QP["phi"][0])
    assert np.array_equal(t["xa"][:14], (phi[0] + sl("phi") * s_phi).astype(np.float32))
    f1, sc, f2 = spec.gemms["loss_fc1"], spec.gemms["sched_lin"], spec.gemms["loss_fc2"]
    assert np.array_equal(t["xa"][14:30], G.column_inputs(sl("loss_fc1"), f1.w_col, f1.s_z))
    assert np.array_equal(t["xa"][30:], G.column_inputs(sl("sched_lin"), sc.w_col, sc.s_z))
    s_h, z_h = QP["loss_tanh"]
    h = np.tanh((t["z_fc1_code"] - f1.z_z) * f1.s_z)
    code = np.clip(np.rint((h + sl("loss_tanh").astype(np.float64) * s_h) / s_h) + z_h, -128, 127)
    assert np.array_equal(code, t["h_code"])
    assert np.allclose(t["xb"][:16], (code - z_h) * s_h, rtol=0, atol=1e-7)
    assert np.array_equal(t["xb"][16:], G.column_inputs(sl("loss_fc2"), f2.w_col, f2.s_z))
    assert np.allclose(out["P"][0], 1 / (1 + np.exp(-(t["z_P_code"] - f2.z_z) * f2.s_z)), rtol=0, atol=1e-15)
    assert np.allclose(out["g"][0], np.tanh((t["z_g_code"] - sc.z_z) * sc.s_z), rtol=0, atol=1e-15)


def test_realization_close_to_bench_e6_cell(built) -> None:
    """Same rows and draws: the realization (torch twin backend) and the bench's E6 + E8 cell differ only by the
    two-term weights and the column grid -- pre-activations within a few hundredths of an LSB, rare one-code flips."""
    m, spec, ma, mb = built
    bench = _load(BENCH, "step19_int8_dither_t2")
    qp_all = {**QP, **{k: (0.03, 0) for k in qat.HEAD_KEYS + ("state_tokens",)}}
    qm = qat.qat_model(m, qp_all, "head_float").eval()
    cfg68 = dataclasses.replace(bench.arm_config("E6", "head_float", None), head_float_phi=True)
    cell = D.DitherCell(qm, cfg68)
    drv = G.make_driver(ma, mb, m, QP["loss_tanh"], "torch")
    drv.enable_trace()
    phi, tok = _rows(128, 8)
    U = D.DitherStream(77).block(len(phi), D.draws_per_step(m.cfg))
    flips = 0
    for i in range(len(phi)):
        o = drv.step(phi[i:i + 1], tok[i:i + 1], U[i])
        c = cell.step(phi[i:i + 1], tok[i:i + 1], U[i])
        inter = G.dithercell_intermediates(cell, phi[i:i + 1], U[i])
        t = drv.trace[-1]
        d1 = np.abs(t["z_fc1_code"] - inter["z_fc1_code"][0]).max()
        assert d1 <= 1
        flips += int(d1 > 0)
        assert np.allclose(o["rho"], c["rho"], atol=1e-5)               # float64 vs float32 head, same float phi
        if d1 == 0 and np.array_equal(t["h_code"], inter["h_code"][0]):
            assert np.abs(t["z_P_code"] - inter["z_P_code"][0]).max() <= 1
    assert flips <= len(phi) // 4


# ------------------------------------------------------------------------------------------------
# gate stage: refusal logic and loader guard
# ------------------------------------------------------------------------------------------------
def test_gate_refuses_without_flag(script, tmp_path) -> None:
    with pytest.raises(script.GateRefused):
        script.gate_preflight(False, None, tmp_path, None, None)
    with pytest.raises(script.GateRefused):
        script.gate_preflight(False, [11, 12], tmp_path, "x", None)


def test_gate_refuses_when_marker_exists(script, tmp_path) -> None:
    (tmp_path / script.MARKER_NAME).write_text("{}")
    with pytest.raises(script.GateRefused):
        script.gate_preflight(True, None, tmp_path, None, None)
    with pytest.raises(script.GateRefused):
        script.gate_preflight(True, [11], tmp_path, "ref_{seed}.npz", None)


def test_gate_default_profiles_and_override_rules(script, tmp_path) -> None:
    plist, override = script.gate_preflight(True, None, tmp_path, None, None)
    assert not override and plist == [16, 20, 48, 53, 60, 58, 71]
    with pytest.raises(script.GateRefused):                 # the read uses the 7b reference and whole profiles
        script.gate_preflight(True, None, tmp_path, "ref.npz", None)
    with pytest.raises(script.GateRefused):
        script.gate_preflight(True, None, tmp_path, None, 100)
    with pytest.raises(script.B.GateProfileError):          # an override is a development run: guard applies
        script.gate_preflight(True, [11, 16], tmp_path, "ref.npz", None)
    with pytest.raises(script.GateRefused):                 # an override never writes the real record / marker
        script.gate_preflight(True, [11], script.REPORTS, "ref.npz", None)
    with pytest.raises(script.GateRefused):
        script.gate_preflight(True, [11], tmp_path, None, None)
    assert script.gate_preflight(True, [11, 12], tmp_path, "ref.npz", 10) == ([11, 12], True)


def test_gate_flags_refused_outside_the_gate_stage(script) -> None:
    for extra in (["--gate-read"], ["--profiles", "11"], ["--out-dir", "x"]):
        with pytest.raises(SystemExit):
            script.main(["--stages", "report", *extra])
    with pytest.raises(SystemExit):
        script.main(["--stages", "gate", "dev"])


def test_gate_loader_reads_gate_profiles_only(script) -> None:
    """The gate stage's loader refuses every non-gate id before reading anything (constructed only if the cache
    exists); the development loader refuses every gate id."""
    try:
        gd = script.GateData()
    except Exception:                                       # processed cache missing
        pytest.skip("processed cache not available")
    for pid in (11, 12, 51):
        with pytest.raises(script.B.GateProfileError):
            gd.inp(pid)
        with pytest.raises(script.B.GateProfileError):
            gd.raw(pid)
    for pid in sorted(script.B.GATE_IDS):
        with pytest.raises(script.B.GateProfileError):
            script.B.assert_not_gate(pid)


# ------------------------------------------------------------------------------------------------
# the real build (skips without the git-ignored outputs)
# ------------------------------------------------------------------------------------------------
def _real_files(script, seed: int = 0) -> tuple[Path, Path]:
    pa, pb = script.graph_paths(seed)
    need = [pa, pb, script.BUILD_JSON, script.B.run_dir(seed) / "model.pt", script.B.ptq_file(seed, "head_float"),
            script.B.seed_dir(seed) / "dev_rows.npz"]
    if not all(p.exists() for p in need):
        pytest.skip("step-19 build outputs not available")
    return pa, pb


def test_real_build_ptq_equality_and_ort_vs_twin(script) -> None:
    pa, pb = _real_files(script)
    b = json.loads(script.BUILD_JSON.read_text())["seeds"]["0"]
    assert all(all(v for k, v in c.items() if k.startswith("equal_")) for c in b["ptq_arrays_check"].values())
    assert all(v["within_bound"] for v in b["two_term_weights"].values())
    assert b["graphs"]["A"]["md5"] == G.file_md5(pa) and b["graphs"]["B"]["md5"] == G.file_md5(pb)
    base = script.B.load_base(0)
    rows = dict(np.load(script.B.seed_dir(0) / "dev_rows.npz"))
    drv = G.make_driver(pa, pb, base, script.h_qparams(0), "ort", with_mirror=True)
    U = D.DitherStream(script.ROWS_DITHER_SEED).block(64, D.draws_per_step(base.cfg))
    for i in range(64):
        drv.step(rows["phi"][i:i + 1], rows["state_tokens"][i:i + 1], U[i])
    assert all(f["steps"] == 0 for f in drv.flips.values())


def test_gate_stage_runs_on_dev_profiles_with_override(script, tmp_path) -> None:
    _real_files(script)
    ref = script.B.ref_path(0)
    if not ref.exists():
        pytest.skip("bench reference not available")
    marker_real = script.REPORTS / script.MARKER_NAME
    had_real = marker_real.exists()
    argv = ["--stages", "gate", "--gate-read", "--profiles", "11", "12", "--seeds", "0", "--reference",
            str(script.B.seed_dir(0).relative_to(REPO).parent / "s{seed}" / "reference_fp64.npz"),
            "--out-dir", str(tmp_path), "--max-steps", "300"]
    import os

    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        script.main(argv)
        res = json.loads((tmp_path / f"{script.GATE_STEM}.json").read_text())
        assert res["override"] and len(res["rows"]) == 4
        assert res["reference_check"]["0"]["max_abs_fp32_replay_vs_reference"] < 1e-3
        assert json.loads((tmp_path / script.MARKER_NAME).read_text())["status"] == "finished"
        with pytest.raises(script.GateRefused):                     # the marker now blocks a second run
            script.main(argv)
    finally:
        os.chdir(cwd)
    assert marker_real.exists() == had_real                         # the real marker was not touched


# ------------------------------------------------------------------------------------------------
# variant E6R-S ("software add"): hi and lo Gemm outputs quantised separately, both graph outputs, no Add
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def built_s():
    m = _model(3)
    spec = G.build_spec(m, QP)
    rng = np.random.default_rng(0)
    G.lo_qparams_from_pool(spec, rng.uniform(-1, 1, (4000, 14)).astype(np.float32), variant="e6rs")
    return m, spec, G.graph_model(spec, "A", 0, "e6rs"), G.graph_model(spec, "B", 0, "e6rs")


def test_e6rs_builder_six_outputs_no_add_no_float_nodes(built_s) -> None:
    from thermal.export.onnx_utils import assert_standard_onnx, op_histogram
    from thermal.export.quantize import check_qdq_axes
    from thermal.export.sfan_export import float_compute_nodes

    _, spec, ma, mb = built_s
    assert [o.name for o in ma.graph.output] == ["z_fc1_hi", "z_fc1_lo", "z_g_hi", "z_g_lo"]
    assert [o.name for o in mb.graph.output] == ["z_P_hi", "z_P_lo"]
    for m in (ma, mb):
        assert_standard_onnx(m)
        check_qdq_axes(m)
        assert set(op_histogram(m)) == {"QuantizeLinear", "DequantizeLinear", "Gemm"}        # no Add
        assert float_compute_nodes(m) == []
        gp = G.GraphParams.from_model(m)
        assert gp.variant == "e6rs"
        for bl in gp.blocks:
            g = spec.gemms[bl["point"]]
            assert bl["outputs"] == [f"{bl['output']}_hi", f"{bl['output']}_lo"]
            assert (bl["s_z"], bl["z_z"]) == (float(np.float32(g.s_z)), g.z_z)      # hi output: PTQ pre-activation
            assert np.array_equal(bl["w_col"], g.w_col)                             # dither columns still in W_hi


def test_e6r_files_unchanged_by_the_variant_code(built) -> None:
    """The default variant builds the E6R graph exactly as before (no variant key in its metadata, an Add)."""
    _, spec, ma, _ = built
    assert "variant" not in G.model_meta(ma)
    assert any(n.op_type == "Add" for n in ma.graph.node)
    assert G.GraphParams.from_model(ma).variant == "e6r"


def test_e6rs_ort_equals_torch_twin(built_s) -> None:
    _, spec, ma, mb = built_s
    ort = G.OrtBackend(ma, mb)
    twin = G.TorchRealization.from_files(ma, mb)
    rng = np.random.default_rng(5)
    for graph, n_main in (("A", 14), ("B", 16)):
        X = np.concatenate([rng.uniform(-0.98, 0.98, (150, n_main)),
                            rng.uniform(-0.5, 0.5, (150, spec.n_cols(graph)))], 1).astype(np.float32)
        flips = 0
        for i in range(len(X)):
            o, r = ort(graph, X[i:i + 1]), twin.run(graph, X[i:i + 1])
            for bl in twin.p[graph].blocks:
                for name, (s, z) in zip(bl["outputs"], [(bl["s_z"], bl["z_z"]), (bl["s_lo_out"], bl["z_lo_out"])]):
                    dl = np.abs(G.codes_of(o[name], s, z) - r[name + "_code"]).max()
                    assert dl <= 1
                    flips += int(dl > 0)
        assert flips <= 2


def test_e6rs_driver_adds_hi_and_lo_in_software(built_s) -> None:
    m, spec, ma, mb = built_s
    drv = G.make_driver(ma, mb, m, QP["loss_tanh"], "torch", with_mirror=True)
    drv.enable_trace()
    phi, tok = _rows(1, 9)
    u = D.DitherStream(321).block(1, D.draws_per_step(m.cfg))[0]
    out = drv.step(phi, tok, u)
    t = drv.trace[0]
    twin = G.TorchRealization.from_files(ma, mb)
    ra, rb = twin.run("A", t["xa"][None]), twin.run("B", t["xb"][None])
    for zname, r, point in (("z_fc1", ra, "loss_fc1"), ("z_g", ra, "sched_lin"), ("z_P", rb, "loss_fc2")):
        g = spec.gemms[point]
        sl, zl = g.lo_qparams
        z = ((r[f"{zname}_hi_code"][0].astype(np.float64) - g.z_z) * g.s_z
             + (r[f"{zname}_lo_code"][0].astype(np.float64) - zl) * float(np.float32(sl)))
        assert np.allclose(t[zname], z, rtol=0, atol=1e-12)
        assert not np.allclose(z, np.rint(z / g.s_z) * g.s_z)               # z is no longer on the s_z grid
    f2 = spec.gemms["loss_fc2"]
    assert np.allclose(out["P"][0], 1 / (1 + np.exp(-t["z_P"])), rtol=0, atol=1e-15)
    s_h, z_h = QP["loss_tanh"]
    code = np.clip(np.rint((np.tanh(t["z_fc1"]) + u[slice(*D.draw_layout(m.cfg)["loss_tanh"])].astype(np.float64)
                            * s_h) / s_h) + z_h, -128, 127)
    assert np.array_equal(code, t["h_code"])
    assert all(v["max_lsb_of_s_z"] <= spec.gemms[p].lo_qparams[0] / spec.gemms[p].s_z / 2 + 1e-6
               for p, v in zip(("loss_fc1", "sched_lin", "loss_fc2"), (drv.lo_err[k] for k in ("z_fc1", "z_g", "z_P"))))
    assert f2.n_out == len(drv.lo_err_P)


def test_gate_stage_variant_e6rs_on_dev_profiles(script, tmp_path) -> None:
    pa, pb = script.graph_paths(0, variant="e6rs")
    if not (pa.exists() and pb.exists() and script.BUILD_JSONS["e6rs"].exists()):
        pytest.skip("E6R-S build not available")
    _real_files(script)
    import os

    marker_real = script.REPORTS / script.MARKER_NAME
    had_real = marker_real.exists()
    argv = ["--stages", "gate", "--variant", "e6rs", "--gate-read", "--profiles", "51", "--seeds", "0",
            "--reference", "models/export/step19/s{seed}/reference_fp64.npz", "--out-dir", str(tmp_path),
            "--max-steps", "200"]
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        script.main(argv)
    finally:
        os.chdir(cwd)
    res = json.loads((tmp_path / f"{script.GATE_STEM}.json").read_text())
    assert res["build"] == "e6rs" and len(res["rows"]) == 2
    assert res["files"]["0"]["A"]["md5"] == G.file_md5(pa)
    assert json.loads((tmp_path / script.MARKER_NAME).read_text())["variant"] == "e6rs"
    assert marker_real.exists() == had_real
