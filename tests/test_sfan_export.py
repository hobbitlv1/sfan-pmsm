"""Step 7b: SFAN export cell, M55 numpy reference, replay equivalence, int8 scopes, gate metrics, header and -vi
files (``thermal.export.sfan_export``, ``thermal.models.sfan.SFANExportCell``).

Models are random (seeded, perturbed off the zero init) so the tests do not depend on git-ignored training runs;
the real-data tests skip when ``data/processed`` is missing (``real_profiles`` fixture)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
import yaml

from thermal.data.features import PHI_NAMES, deglitch_profile, physical_scaling_stats, slew_limit
from thermal.data.load import COLUMNS
from thermal.data.packing import prepare_profile
from thermal.export import sfan_export as se
from thermal.export.c_header import c_identifier, read_header_constants, write_constants_header
from thermal.export.onnx_utils import io_spec, make_session, run_samples
from thermal.export.quantize import make_calibration_set, quantize_qdq_int8, resolve_node_patterns
from thermal.export.verify_stateful_ort import read_valio_npz, write_valio_npz
from thermal.models.sfan import SFAN, SFANConfig

REPO = Path(__file__).resolve().parents[1]
V3D = REPO / "configs" / "model" / "sfan_v3d.yaml"


def _model(attention: bool = False, seed: int = 0) -> SFAN:
    """sfan_v3d (or its attention version) with seeded random weights off the zero init."""
    torch.manual_seed(seed)
    cfg = SFANConfig.from_yaml(V3D)
    if attention:
        cfg = SFANConfig.from_dict({**cfg.to_dict(), "attention": True})
    m = SFAN(cfg)
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.startswith("net."):
                p.add_(0.3 * torch.randn(p.shape, generator=gen))
    return m.eval()


def _synthetic(T: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """phi [T, 14] (float32 random walk in [-1, 1]), temps [T, 2] degC, y0 [4]."""
    rng = np.random.default_rng(seed)
    phi = np.clip(np.cumsum(rng.normal(0, 0.05, (T, 14)), axis=0) + rng.uniform(-0.5, 0.5, 14), -1, 1)
    phi[:, PHI_NAMES.index("i_s2")] = np.abs(phi[:, PHI_NAMES.index("i_s2")])
    tc = 40 + 10 * np.sin(np.arange(T) / 50.0)
    ta = 25 + 2 * np.cos(np.arange(T) / 80.0)
    phi[:, PHI_NAMES.index("coolant")] = tc / 120.0
    phi[:, PHI_NAMES.index("ambient")] = ta / 50.0
    return phi.astype(np.float32), np.stack([tc, ta], 1).astype(np.float32), np.array([70.0, 80.0, 75.0, 60.0])


def _samples(n: int = 64, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"phi": rng.uniform(-1, 1, (n, 14)).astype(np.float32),
            "state_tokens": rng.uniform(-0.5, 1, (n, 56)).astype(np.float32)}


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """(model, fp32 ONNX path) of a random sfan_v3d."""
    d = tmp_path_factory.mktemp("sfan_export")
    m = _model()
    res = se.export_sfan_cell(m, d / "cell_fp32.onnx", check_samples=_samples(16))
    return m, res


# ------------------------------------------------------------------------------------------------
# export cell
# ------------------------------------------------------------------------------------------------
def test_export_round_trip_ops_io(exported) -> None:
    m, res = exported
    model = onnx.load(str(res.path))
    assert [(o.domain, o.version) for o in model.opset_import] == [("", 21)] and model.ir_version == 10
    assert set(res.ops) == {"Gemm", "Tanh", "Sigmoid", "Add"}, res.ops          # Gemm/Tanh/Sigmoid (+ Add)
    ins, outs = io_spec(model)
    assert [(i["name"], i["shape"]) for i in ins] == [("phi", [1, 14]), ("state_tokens", [1, 56])]
    assert [(o["name"], o["shape"]) for o in outs] == [("P", [1, 5]), ("g", [1, 8]), ("rho", [1, 4]), ("mu", [1, 1])]
    assert res.max_abs < 1e-5 and res.float_check["passed"]
    assert res.simplified                                                        # no batch reshapes left for onnxsim


@pytest.mark.parametrize("attention", [False, True])
def test_export_cell_equals_stepnet(attention: bool) -> None:
    """Split readout, zero-bias Gemm and the P1b permutation are exact reparametrisations (float64)."""
    m = _model(attention)
    assert se.compare_cell_to_stepnet(m, _samples(32), torch.float64) < 1e-12


def test_attention_export_p1b_layout(tmp_path: Path) -> None:
    m = _model(attention=True)
    res = se.export_sfan_cell(m, tmp_path / "att.onnx", check_samples=_samples(8))
    model = onnx.load(str(res.path))
    sm = [n for n in model.graph.node if n.op_type == "Softmax"]
    assert len(sm) == 1 and [a.i for a in sm[0].attribute if a.name == "axis"] == [1]     # P1b: softmax on axis 1
    assert res.max_abs < 1e-5
    names = resolve_node_patterns(model, se.SCOPES_ATTENTION["hybrid"])
    assert "/head/Softmax" in names and not any(n.startswith(("/head/q_proj/", "/loss/", "/sched/")) for n in names)


# ------------------------------------------------------------------------------------------------
# M55 numpy reference
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("init", ["cold", "oracle", "oracle-pm"])
def test_m55_reference_equals_torch_step_fp64(init: str) -> None:
    """Numpy M55 update (exact constants, float64 tokens) + float64 export cell == iterated SFAN.step (float64)."""
    m = _model()
    phi, temps, y0 = _synthetic(250)
    ref = se.M55Reference(se.m55_constants(m, round_float32=False), np.float64, np.float64)
    y0a = y0 if init != "cold" else None
    r = se.replay_profile(se.torch_cell_fn(m), ref, phi, temps, init, y0a, full_record=True)
    ys, states = se.torch_step_loop(m, phi, temps, init, y0a)
    assert np.abs(r.records["y"] - ys).max() < 1e-9
    assert np.abs(r.records["state"] - np.stack(states)).max() < 1e-9
    yf, _ = se.torch_profile(m, phi, temps, init, y0a)                            # the parallel training path too
    assert np.abs(r.records["y"] - yf).max() < 1e-9


def test_m55_reference_float32_constants_and_precision() -> None:
    """Deployed configuration (float32-rounded constants, float32 tokens) stays within 1e-4 K of float64 SFAN.step;
    the float32 M55 update stays within 1e-3 K on a short sequence."""
    m = _model()
    phi, temps, _ = _synthetic(250, seed=1)
    consts = se.m55_constants(m)
    cell = se.torch_cell_fn(m, torch.float64)
    y64 = se.replay_profile(cell, se.M55Reference(consts, np.float64), phi, temps, "cold").records["y"]
    y32 = se.replay_profile(cell, se.M55Reference(consts, np.float32), phi, temps, "cold").records["y"]
    ys, _ = se.torch_step_loop(m, phi, temps, "cold")
    assert np.abs(y64 - ys).max() < 1e-4
    assert np.abs(y32.astype(np.float64) - y64).max() < 1e-3


def test_state_layout_matches_sfan_flat() -> None:
    m = _model()
    lay = se.StateLayout(m.cfg.K, m.cfg.J, m.cfg.n_corr)
    assert lay.n_state == m.n_state == 73 and lay.n_tokens == 56
    assert [(n, a, b) for n, a, b, _ in lay.parts] == [("s", 0, 48), ("b", 48, 56), ("cbar", 56, 61),
                                                       ("u_prev", 61, 68), ("c_prev", 68, 73)]
    x = torch.arange(73, dtype=torch.float64)[None]
    st = m.state_from_flat(x)                                                      # SFAN's own unflattening
    assert torch.equal(st.b[0], x[0, lay.slice("b")]) and torch.equal(st.c_prev[0], x[0, lay.slice("c_prev")])


def test_slew_limiter_dtype_matches_contract() -> None:
    rng = np.random.default_rng(3)
    x = 40 + np.cumsum(rng.normal(0, 0.3, (500, 2)), axis=0)
    x[100:108, 0] -= 30.0                                                          # acquisition dip
    y, last = se.slew_limit_dtype(x, 1.0, np.float64)
    assert np.array_equal(y, slew_limit(x, 1.0)) and np.array_equal(last, y[-1])
    y1, s1 = se.slew_limit_dtype(x[:200], 1.0, np.float64)                         # carried state = one pass
    y2, _ = se.slew_limit_dtype(x[200:], 1.0, np.float64, s1)
    assert np.array_equal(np.concatenate([y1, y2]), y)
    y32, _ = se.slew_limit_dtype(x, 1.0, np.float32)
    assert y32.dtype == np.float32 and np.abs(y32 - y).max() < 1e-4


def test_front_end_matches_prepare_profile(real_profiles) -> None:
    """Raw sensors -> slew de-glitch -> derived -> physical scaling == the training pipeline (packing)."""
    consts = se.m55_constants(_model())
    raw = real_profiles[60][:2000]
    inp = prepare_profile(deglitch_profile(raw, "slew", 1.0), 60, physical_scaling_stats())
    for dt, tol in ((np.float64, 1e-7), (np.float32, 1e-6)):
        fe = se.front_end(se.raw_sensors(raw, COLUMNS), consts, dt)
        assert np.abs(fe["phi32"].astype(np.float64) - inp.phi).max() < tol
        assert np.abs(fe["temps"].astype(np.float64) - inp.temps).max() < 1e-4


def test_onnx_replay_equals_forward_profiles_real_segment(exported, real_profiles) -> None:
    """fp32 ONNX cell + numpy float64 M55 update == SFAN.forward_profiles (float64) on a real profile segment."""
    m, res = exported
    inp = prepare_profile(deglitch_profile(real_profiles[60][:1500], "slew", 1.0), 60, physical_scaling_stats())
    ref = se.M55Reference(se.m55_constants(m), np.float64)
    for init in ("cold", "oracle"):
        y0 = inp.y[0] if init == "oracle" else None
        r = se.replay_profile(res.path, ref, inp.phi, inp.temps, init, y0)
        yt, _ = se.torch_profile(m, inp.phi, inp.temps, init, y0, torch.float64)
        assert np.abs(r.records["y"] - yt).max() < 1e-4                           # < 1e-3 K


# ------------------------------------------------------------------------------------------------
# quantisation scopes
# ------------------------------------------------------------------------------------------------
def test_scopes_quantise_as_intended(exported, tmp_path: Path) -> None:
    m, res = exported
    cfg = yaml.safe_load((REPO / "configs" / "export" / "n6.yaml").read_text())["sfan_export"]
    assert {k: tuple(v) for k, v in cfg["scopes"].items()} == se.SCOPES
    assert {k: tuple(v) for k, v in cfg["attention_scopes"].items()} == se.SCOPES_ATTENTION
    pool = _samples(400, seed=5)
    calib = make_calibration_set(pool, 128, extremes=True).arrays
    ov, info = se.input_range_overrides(pool)
    assert info["phi"]["rmin"] == -1.0 and info["phi"]["rmax"] == 1.0 and info["state_tokens"]["rmax"] == 1.0
    hyb_nodes = {"/head/out_rho/Gemm", "/head/out_rho/Tanh", "/head/out_mu/Gemm", "/head/out_mu/Sigmoid"}
    for scope, expect in (("full_int8", set()), ("hybrid", hyb_nodes)):
        q = quantize_qdq_int8(res.path, calib, tmp_path / f"{scope}.onnx", exclude_patterns=se.SCOPES[scope],
                              tensor_quant_overrides=ov)
        assert not q.qdq_problems
        assert set(q.nodes_to_exclude) == expect
        assert set(se.float_compute_nodes(q.int8_path)) == expect                    # no stray float ops; Tanh quantised
        sess = make_session(q.int8_path)
        qp = {i.name: i for i in onnx.load(str(q.int8_path)).graph.initializer}
        scale_phi = [n for n in onnx.load(str(q.int8_path)).graph.node
                     if n.op_type == "QuantizeLinear" and n.input[0] == "phi"][0].input[1]
        assert abs(float(onnx.numpy_helper.to_array(qp[scale_phi])) - 2.0 / 255.0) < 1e-7   # input override applied
        out = run_samples(sess, calib)
        ref = run_samples(make_session(res.path), calib)
        assert np.abs(out["P"] - ref["P"]).max() < 0.05
    assert se.float_compute_nodes(res.path)                                       # an fp32 graph is all float


# ------------------------------------------------------------------------------------------------
# gate metrics
# ------------------------------------------------------------------------------------------------
def test_gate_metrics_synthetic() -> None:
    T = 7200                                                                     # 1 h at 2 Hz
    t = np.arange(T)
    y = 60 + 10 * np.sin(t / 900.0)
    ref = np.stack([y + 1.0 * np.sin(t / 77.0)] * 4, axis=1)
    test = ref.copy()
    test[:, 0] += 0.1 + 0.2 * t / T                                              # offset + 0.2 K/h trend
    g = se.gate_metrics(y, ref, test)
    assert abs(g["max_abs_diff"] - 0.3) < 1e-3 and g["pass_diff"]
    assert abs(g["slope_k_per_h"] - 0.2) < 1e-3 and abs(g["trend_k"] - 0.2) < 1e-3 and not g["pass_trend"]
    assert g["d_linf"] <= g["max_abs_diff"] + 1e-12 and not g["pass"]
    g2 = se.gate_metrics(y, ref, ref + np.array([0.05, 0, 0, 0]))
    assert g2["pass"] and abs(g2["trend_k"]) < 1e-9 and abs(g2["max_abs_diff_rows"][0] - 0.05) < 1e-12


# ------------------------------------------------------------------------------------------------
# package formats
# ------------------------------------------------------------------------------------------------
def test_constants_header_round_trip(tmp_path: Path) -> None:
    m = _model()
    c = se.m55_constants(m)
    p = write_constants_header(c, tmp_path / "sfan_constants.h", "SFAN", comments=se.CONSTANT_COMMENTS)
    back = read_header_constants(p)
    key = lambda k: f"SFAN_{c_identifier(k)}"  # noqa: E731
    assert set(map(key, c)) <= set(back)
    for k, v in c.items():                                    # every constant round-trips exactly (float32 / int)
        assert np.array_equal(np.asarray(back[key(k)], dtype=np.float64).ravel(),
                              np.asarray(v, dtype=np.float64).ravel()), k
    text = p.read_text()
    assert "SFAN_LOG_TAU0_LEN 8" in text.replace("#define ", "") and "SFAN_R_DIM2 6" in text.replace("#define ", "")
    assert np.allclose(np.asarray(c["pi"]).sum(axis=1), 1.0, atol=1e-6)
    ref = se.M55Reference({k: back[key(k)] for k in c}, np.float64)   # the reference runs on the parsed header
    assert ref.layout.n_state == 73 and np.array_equal(ref.log_tau0, np.asarray(c["log_tau0"]))


def test_valio_format(exported, tmp_path: Path) -> None:
    m, res = exported
    x = _samples(64, seed=9)
    y = run_samples(make_session(res.path), x)
    p = write_valio_npz(x, y, tmp_path / "cell_valio.npz", onnx_path=res.path)
    with np.load(p) as z:
        assert sorted(z.keys()) == ["m_inputs_1", "m_inputs_2", "m_outputs_1", "m_outputs_2", "m_outputs_3",
                                    "m_outputs_4"]
        assert z["m_inputs_1"].shape == (64, 14) and z["m_inputs_2"].shape == (64, 56)
        assert z["m_outputs_1"].shape == (64, 5) and z["m_outputs_4"].shape == (64, 1)
        assert all(z[k].dtype == np.float32 for k in z.keys())
    xs, ys = read_valio_npz(p)
    assert np.array_equal(xs[1], x["state_tokens"]) and np.array_equal(ys[1], y["g"])


def test_trend_and_sqnr_helpers() -> None:
    d = np.linspace(0.0, 0.5, 14401)                                             # 2 h
    tr = se.trend(d)
    assert abs(tr["slope_k_per_h"] - 0.25) < 1e-6 and abs(tr["trend_k"] - 0.5) < 1e-6
    a = np.ones(100)
    assert se.sqnr_db(a, a) == float("inf") and abs(se.sqnr_db(a, a * 1.1) - 20.0) < 1e-9
