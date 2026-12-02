"""thermal.export (step 7a): export -> quantize -> verify on a toy cell with the SFAN op mix, report parsers on the
saved Developer Cloud captures, C header, test vectors and the n6.yaml defaults."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
import yaml
from torch import nn

from thermal.data.features import PHI_NAMES, RAW_INPUT_NAMES, feature_matrix, physical_scaling_stats, scale
from thermal.data.load import COLUMNS
from thermal.export import c_header, stedgeai
from thermal.export.onnx_utils import io_spec, make_session, op_histogram, output_lsb, run_samples
from thermal.export.quantize import (
    BASE_EXTRA_OPTIONS,
    check_qdq_axes,
    make_calibration_set,
    preprocess_fp32,
    qdq_table,
    quantize_qdq_int8,
    resolve_node_patterns,
    shared_scale_override,
    tensor_qparams,
)
from thermal.export.testvectors import feature_vectors, write_test_vectors
from thermal.export.to_onnx import export_step_model, torch_outputs
from thermal.export.verify_stateful_ort import (
    compare_float_int8,
    read_valio_npz,
    replay,
    stateful_replay,
    torch_step_fn,
    write_valio_npz,
)

REPO = Path(__file__).resolve().parents[1]
CLOUD = REPO / "probes" / "cloud_reports"
P1H = CLOUD / "p1h_sfan_cell_int8_hybrid"
OUTS = ["P", "g", "rho", "mu"]
N_PHI, N_TOK, TOK_DIM, D, N_Q = 6, 4, 3, 4, 2
HYBRID_PATTERNS = ["^/attn/", "^/head/"]


# ------------------------------------------------------------------------------------------------
# toy cell: same op mix as the SFAN per-step graph (Gemm/Tanh/Sigmoid/MatMul/Softmax/Reshape/Slice/Add/Transpose)
# ------------------------------------------------------------------------------------------------
class _Attn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.W_e = nn.Parameter(torch.randn(TOK_DIM, D, generator=g) / math.sqrt(TOK_DIM))
        self.E = nn.Parameter(0.5 * torch.randn(N_TOK, D, generator=g))
        self.Q0 = nn.Parameter(0.5 * torch.randn(N_Q, D, generator=g))
        self.W_k = nn.Parameter(torch.randn(D, D, generator=g) / D)
        self.W_v = nn.Parameter(torch.randn(D, D, generator=g) / math.sqrt(D))

    def forward(self, state: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        H = torch.matmul(state.reshape(1, N_TOK, TOK_DIM), self.W_e) + self.E
        Q = q.reshape(1, N_Q, D) + self.Q0
        A = torch.softmax(torch.matmul(Q, torch.matmul(H, self.W_k).transpose(1, 2)), dim=2)
        return torch.matmul(A, torch.matmul(H, self.W_v)).reshape(1, N_Q * D)


class _Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(N_Q * D, N_Q + 1)

    def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.fc(c)
        return torch.tanh(z[:, :N_Q]), torch.sigmoid(z[:, N_Q:N_Q + 1])


class ToyCell(nn.Module):
    """phi [1,6], state [1,12] -> P [1,2], g [1,4], rho [1,2], mu [1,1]."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.loss1 = nn.Linear(N_PHI, 8)
        self.loss2 = nn.Linear(8, 2)
        self.sched = nn.Linear(3, N_TOK)
        self.qproj = nn.Linear(N_PHI, N_Q * D)
        self.attn = _Attn()
        self.head = _Head()

    def forward(self, phi: torch.Tensor, state: torch.Tensor):
        P = torch.sigmoid(self.loss2(torch.tanh(self.loss1(phi))))
        g = torch.tanh(self.sched(phi[:, 1:4]))
        rho, mu = self.head(self.attn(state, self.qproj(phi)))
        return P, g, rho, mu


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().double().numpy()


def numpy_cell(m: ToyCell):
    """float64 numpy re-implementation of ToyCell (independent of torch / ORT)."""
    W1, b1, W2, b2 = _np(m.loss1.weight), _np(m.loss1.bias), _np(m.loss2.weight), _np(m.loss2.bias)
    Ws, bs, Wq, bq = _np(m.sched.weight), _np(m.sched.bias), _np(m.qproj.weight), _np(m.qproj.bias)
    a = m.attn
    We, E, Q0, Wk, Wv = _np(a.W_e), _np(a.E), _np(a.Q0), _np(a.W_k), _np(a.W_v)
    Wh, bh = _np(m.head.fc.weight), _np(m.head.fc.bias)

    def sig(x):
        return 1.0 / (1.0 + np.exp(-x))

    def cell(phi: np.ndarray, state: np.ndarray) -> dict[str, np.ndarray]:
        P = sig(W2 @ np.tanh(W1 @ phi + b1) + b2)
        g = np.tanh(Ws @ phi[1:4] + bs)
        H = state.reshape(N_TOK, TOK_DIM) @ We + E
        Q = (Wq @ phi + bq).reshape(N_Q, D) + Q0
        S = Q @ (H @ Wk).T
        A = np.exp(S - S.max(axis=1, keepdims=True))
        A /= A.sum(axis=1, keepdims=True)
        z = Wh @ (A @ (H @ Wv)).reshape(-1) + bh
        return {"P": P, "g": g, "rho": np.tanh(z[:N_Q]), "mu": sig(z[N_Q:])}

    return cell


# toy one-pole state update (stand-in for the SFAN fp32 state code)
TS = 0.5
TAU0 = np.array([2.0, 8.0, 30.0, 120.0])
BETA = math.log(2.0)
W_OUT = np.array([1.0, 0.5, 0.25, 0.125])


def toy_update(state: np.ndarray, out: dict, aux_t: dict, t: int) -> tuple[np.ndarray, dict]:
    """s_kj += k_k (u_j - s_kj), tau_k = tau0_k exp(beta g_k), u = [P_0, P_1, coolant]; record y."""
    dt = state.dtype
    g = np.asarray(out["g"], dtype=np.float64).reshape(-1)
    k = (-np.expm1(-TS / (TAU0 * np.exp(BETA * g)))).astype(dt)
    P = np.asarray(out["P"]).reshape(-1)
    u = np.array([P[0], P[1], aux_t["coolant"]], dtype=dt)
    s = state.reshape(N_TOK, TOK_DIM)
    s = s + k[:, None] * (u[None, :] - s)
    rho = float(np.asarray(out["rho"]).reshape(-1)[0])
    y = W_OUT.astype(dt) @ s.sum(axis=1) + dt.type(0.1) * dt.type(rho)
    return s.reshape(-1), {"y": np.asarray(y)}


def smooth_phi(T: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(T)[:, None]
    base = np.sin(2 * np.pi * t / rng.uniform(80, 900, size=(1, N_PHI)) + rng.uniform(0, 6, size=(1, N_PHI)))
    return (0.8 * base + 0.15 * rng.standard_normal((T, N_PHI))).clip(-1, 1).astype(np.float32)


def uniform_samples(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"phi": rng.uniform(-1, 1, (n, N_PHI)).astype(np.float32),
            "state": rng.uniform(0, 1, (n, N_TOK * TOK_DIM)).astype(np.float32)}


FULL_SCALE = {"phi": np.array([[1.0] * N_PHI, [-1.0] * N_PHI], np.float32),
              "state": np.array([[1.0] * N_TOK * TOK_DIM, [0.0] * N_TOK * TOK_DIM], np.float32)}


# ------------------------------------------------------------------------------------------------
# fixtures (module scope: export and quantise once)
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def work(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("export")


@pytest.fixture(scope="module")
def toy() -> ToyCell:
    return ToyCell().eval()


@pytest.fixture(scope="module")
def exported(toy: ToyCell, work: Path):
    ex = {"phi": torch.zeros(1, N_PHI), "state": torch.full((1, N_TOK * TOK_DIM), 0.5)}
    return export_step_model(toy, ex, work / "toy.onnx", output_names=OUTS)


@pytest.fixture(scope="module")
def calib():
    pool = uniform_samples(4000, seed=0)
    return make_calibration_set(pool, 512, key=pool["phi"][:, 0] ** 2, extra_rows=FULL_SCALE, seed=0)


@pytest.fixture(scope="module")
def quantized(exported, calib, work: Path):
    return quantize_qdq_int8(exported.path, calib.arrays, work / "toy_int8.onnx")


# ------------------------------------------------------------------------------------------------
# export
# ------------------------------------------------------------------------------------------------
def test_export_opset_ir_and_meta(exported) -> None:
    m = onnx.load(str(exported.path))
    assert [(o.domain, o.version) for o in m.opset_import] == [("", 21)]
    assert m.ir_version == 10
    assert all(n.domain == "" for n in m.graph.node)
    ops = op_histogram(m)
    for op in ("Gemm", "Tanh", "Sigmoid", "MatMul", "Softmax", "Reshape", "Slice", "Add"):
        assert ops.get(op, 0) >= 1, (op, ops)
    ins, outs = io_spec(m)
    assert [i["name"] for i in ins] == ["phi", "state"] and [o["name"] for o in outs] == OUTS
    assert [o["shape"] for o in outs] == [[1, 2], [1, 4], [1, 2], [1, 1]]
    meta = yaml.safe_load(exported.meta_path.read_text())          # JSON is YAML
    assert meta["op_histogram"] == ops and meta["ir_version"] == 10 and meta["opset_import"] == [["", 21]]
    assert [i["name"] for i in meta["inputs"]] == ["phi", "state"] and meta["inputs"][1]["shape"] == [1, 12]
    assert meta["float_check"]["passed"] and meta["float_check"]["max_abs"] < 1e-5
    assert exported.opset13_path is not None and exported.opset13_path.exists()
    assert {"torch", "onnx", "onnxruntime", "onnxsim"} <= set(meta["versions"])


def test_ort_float_matches_torch(exported, toy: ToyCell) -> None:
    samples = uniform_samples(32, seed=7)
    ref = torch_outputs(toy, samples, OUTS)
    for mode in ("ORT_DISABLE_ALL", "ORT_ENABLE_ALL"):
        got = run_samples(make_session(exported.path, mode), samples)
        for o in OUTS:
            assert np.abs(got[o] - ref[o]).max() < 1e-5, (mode, o)


def test_export_drops_none_outputs_keeps_names(toy: ToyCell, work: Path) -> None:
    class WithNone(ToyCell):
        def forward(self, phi, state):
            P, g, rho, mu = super().forward(phi, state)
            return P, None, g, rho, mu

    m = WithNone().eval()
    m.load_state_dict(toy.state_dict())
    res = export_step_model(m, {"phi": torch.zeros(1, N_PHI), "state": torch.zeros(1, 12)}, work / "none.onnx",
                            output_names=OUTS)
    names = [n.name for n in onnx.load(str(res.path)).graph.node]
    assert "/attn/Softmax" in names and "/head/fc/Gemm" in names          # no wrapper scope added
    assert any("None output" in n for n in res.notes)


# ------------------------------------------------------------------------------------------------
# quantisation
# ------------------------------------------------------------------------------------------------
def test_quantize_qdq_axes_and_accuracy(quantized, exported) -> None:
    m = onnx.load(str(quantized.int8_path))
    assert [(o.domain, o.version) for o in m.opset_import] == [("", 21)]
    rows = check_qdq_axes(quantized.int8_path)
    assert quantized.axis_check_passed and rows == quantized.qdq_rows
    pc = [r for r in rows if r["mode"] == "per-channel"]
    assert pc and all(r["axis"] == r["expected_axis"] for r in pc)
    assert {r["role"] for r in pc} == {"weight", "bias"}
    assert all(r["zero_point_dtype"] == "int8" for r in rows if r["role"] in ("weight", "activation"))
    # Tanh is quantised (ORT default list + Tanh): every output, g and rho included, comes out of a DQ
    assert all(v is not None for v in output_lsb(m).values())
    assert quantized.settings["extra_options"] == BASE_EXTRA_OPTIONS
    assert "Tanh" in quantized.settings["op_types_to_quantize"]
    assert quantized.fp32_pre_path.exists() and quantized.preprocess.optimized
    assert quantized.warnings == []
    cmp = compare_float_int8(exported.path, quantized.int8_path, uniform_samples(64, seed=1))
    assert cmp["mode"] == "ORT_DISABLE_ALL" and cmp["info_mode"] == "ORT_ENABLE_ALL"
    for o in OUTS:
        r = cmp["outputs"][o]
        assert r["cos"] > 0.999, (o, r)
        assert r["max_abs_lsb"] < 8 and r["info"]["cos"] > 0.999, (o, r)


def test_quantize_percentile_keeps_asymmetric_activations(exported, calib, work: Path) -> None:
    for method in ("minmax", "percentile"):
        q = quantize_qdq_int8(exported.path, calib.arrays, work / f"toy_{method}.onnx", calibrate=method)
        m = onnx.load(str(q.int8_path))
        sig = [n.output[0] for n in m.graph.node if n.op_type == "Sigmoid"]
        assert sig and all(tensor_qparams(m, s)[1] == -128 for s in sig), method   # range [0, max] -> zp -128
        assert q.settings["extra_options"]["CalibTensorRangeSymmetric"] is False
    assert q.settings["extra_options"]["CalibPercentile"] == 99.999


def test_quantize_hybrid_keeps_attention_float(exported, calib, work: Path) -> None:
    names = resolve_node_patterns(exported.path, HYBRID_PATTERNS)
    assert "/attn/Softmax" in names and "/head/fc/Gemm" in names and "/qproj/Gemm" not in names
    q = quantize_qdq_int8(exported.path, calib.arrays, work / "toy_hybrid.onnx", exclude_patterns=HYBRID_PATTERNS)
    lsb = output_lsb(q.int8_path)
    assert lsb["P"] and lsb["g"] and lsb["rho"] is None and lsb["mu"] is None
    m = onnx.load(str(q.int8_path))
    prod = {o: n for n in m.graph.node for o in n.output}
    soft = next(n for n in m.graph.node if n.op_type == "Softmax")
    assert prod[soft.input[0]].op_type == "MatMul"                       # float MatMul -> Softmax, no Q/DQ
    cmp = compare_float_int8(exported.path, q.int8_path, uniform_samples(64, seed=1))
    assert cmp["outputs"]["rho"]["cos"] > 0.9999 and cmp["outputs"]["rho"]["max_abs_lsb"] is None
    with pytest.raises(ValueError):
        resolve_node_patterns(exported.path, ["^/no_such_scope/"])
    with pytest.raises(ValueError):
        quantize_qdq_int8(exported.path, calib.arrays, work / "bad.onnx", nodes_to_exclude=["/nope"])


def test_qdq_axis_check_detects_wrong_axis(quantized, work: Path) -> None:
    m = onnx.load(str(quantized.int8_path))
    dq = next(n for n in m.graph.node if n.name == "loss1.weight_DequantizeLinear")
    for a in dq.attribute:
        if a.name == "axis":
            a.i = 1                                       # Gemm W [8, 6] (transB=1): channel axis is 0
    bad = work / "bad_axis.onnx"
    onnx.save(m, str(bad))
    rows = qdq_table(bad)
    assert next(r for r in rows if r["node"] == dq.name)["status"].startswith("FAIL")
    with pytest.raises(AssertionError, match="loss1.weight_DequantizeLinear"):
        check_qdq_axes(bad)


def test_preprocess_guard_falls_back(work: Path) -> None:
    class TransposedSoftmax(nn.Module):                   # probe P6a pattern: ORT pushes the Transposes through
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(0)
            self.score = nn.Conv2d(4, 1, 1)
            self.fc = nn.Linear(4, 2)

        def forward(self, x):
            a = torch.softmax(self.score(x).permute(0, 3, 2, 1), dim=1).permute(0, 3, 2, 1)
            return self.fc(torch.flatten((x * a).mean(dim=(2, 3), keepdim=True), 1))

    res = export_step_model(TransposedSoftmax(), {"x": torch.zeros(1, 4, 1, 6)}, work / "tp.onnx",
                            output_names=["y"])
    rng = np.random.default_rng(0)
    pre = preprocess_fp32(res.path, work / "tp_pre.onnx", check_samples={"x": rng.normal(size=(8, 4, 1, 6))})
    assert not pre.optimized and "skip_optimization" in pre.note
    assert pre.ops == res.ops and pre.max_abs_vs_input < 1e-6


def test_shared_scale_override_residual_add(work: Path) -> None:
    class Residual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(0)
            self.a = nn.Linear(6, 8)
            self.b = nn.Linear(6, 8)
            self.out = nn.Linear(8, 2)

        def forward(self, x):
            return self.out(torch.tanh(self.a(x)) + 3.0 * self.b(x))

    res = export_step_model(Residual(), {"x": torch.zeros(1, 6)}, work / "res.onnx", output_names=["y"])
    pre = preprocess_fp32(res.path, work / "res_pre.onnx")
    cal = {"x": np.random.default_rng(0).uniform(-1, 1, (256, 6)).astype(np.float32)}
    adds = [n for n in onnx.load(str(pre.path)).graph.node if n.op_type == "Add"]
    assert len(adds) == 1
    overrides, info = shared_scale_override(pre.path, [adds[0].name], cal)
    assert set(overrides) == set(adds[0].input) and info[0]["rmin"] <= 0 <= info[0]["rmax"]

    def operand_qparams(path: Path) -> list[tuple[float, int]]:
        return [tensor_qparams(path, t) for t in adds[0].input]

    q0 = quantize_qdq_int8(pre.path, cal, work / "res_int8.onnx", preprocess=False)
    q1 = quantize_qdq_int8(pre.path, cal, work / "res_int8_shared.onnx", preprocess=False,
                           tensor_quant_overrides=overrides)
    a0, b0 = operand_qparams(q0.int8_path)
    a1, b1 = operand_qparams(q1.int8_path)
    assert a0 != b0                                       # default calibration: unequal operand scales
    assert a1 == b1 and a1[0] == pytest.approx(info[0]["scale"]) and a1[1] == info[0]["zero_point"]
    assert compare_float_int8(res.path, q1.int8_path, cal)["outputs"]["y"]["cos"] > 0.999


def test_make_calibration_set_strata() -> None:
    pool = uniform_samples(3000, seed=5)
    key = pool["phi"][:, 2]
    cs = make_calibration_set(pool, 400, key=key, top_frac=0.05, top_share=0.25, extra_rows=FULL_SCALE, seed=1)
    n_pool = len(cs.indices) - 2
    assert cs.counts["extra"] == 2 and n_pool == 400 and sum(cs.counts.values()) == 402
    assert len(set(cs.indices[:n_pool].tolist())) == n_pool and (cs.indices[n_pool:] == -1).all()
    for k in pool:                                       # per-channel pool extremes are in the set
        np.testing.assert_array_equal(cs.arrays[k][:n_pool].min(0), pool[k].min(0))
        np.testing.assert_array_equal(cs.arrays[k][:n_pool].max(0), pool[k].max(0))
    thr = np.quantile(key, 0.95)
    assert (key[cs.indices[:n_pool]] >= thr).sum() >= cs.counts["top"] == 100
    again = make_calibration_set(pool, 400, key=key, extra_rows=FULL_SCALE, seed=1)
    np.testing.assert_array_equal(again.indices, cs.indices)


# ------------------------------------------------------------------------------------------------
# stateful replay and golden files
# ------------------------------------------------------------------------------------------------
def test_stateful_replay_matches_numpy_reference(exported, toy: ToyCell, quantized) -> None:
    T = 2000
    phi = smooth_phi(T)
    coolant = (0.5 + 0.4 * np.sin(np.arange(T) / 300.0)).astype(np.float64)
    s0 = np.full(N_TOK * TOK_DIM, 0.3)

    # numpy float64 reference: own cell implementation + the same update
    cell = numpy_cell(toy)
    s = s0.copy()
    ref_y, ref_s, ref_rho = [], [], []
    for t in range(T):
        out = cell(phi[t].astype(np.float64), s)
        s, rec = toy_update(s, out, {"coolant": coolant[t]}, t)
        ref_y.append(rec["y"])
        ref_s.append(s.copy())
        ref_rho.append(out["rho"])
    ref_y, ref_s, ref_rho = np.array(ref_y), np.array(ref_s), np.array(ref_rho)

    res = stateful_replay(exported.path, phi, s0.astype(np.float32), toy_update, phi_name="phi",
                          state_name="state", aux_seq={"coolant": coolant}, record_states=True)
    assert res.outputs["rho"].shape == (T, N_Q) and res.records["y"].shape == (T,)
    assert res.final_state.dtype == np.float32
    assert np.abs(res.records["y"] - ref_y).max() < 1e-4
    assert np.abs(res.states - ref_s).max() < 1e-4
    assert np.abs(res.outputs["rho"] - ref_rho).max() < 1e-4
    assert np.ptp(res.records["y"]) > 0.05                # the trajectory actually moves

    def feed(state, aux_t, t):
        return {"state": np.asarray(state, dtype=np.float32).reshape(1, -1)}

    tor = replay(torch_step_fn(toy, ["phi", "state"], OUTS), {"phi": phi}, s0.astype(np.float32), toy_update,
                 feed, {"coolant": coolant})
    assert np.abs(tor.records["y"] - res.records["y"]).max() < 1e-5

    q = stateful_replay(quantized.int8_path, phi, s0.astype(np.float32), toy_update,
                        aux_seq={"coolant": coolant})
    assert np.abs(q.records["y"] - res.records["y"]).max() < 0.01         # int8 cell, fp32 state: 3e-3 seen


def test_valio_npz_roundtrip(exported, work: Path) -> None:
    x = uniform_samples(10, seed=2)
    y = run_samples(make_session(exported.path), x)
    p = write_valio_npz({"state": x["state"], "phi": x["phi"]}, y, work / "toy_valio.npz", onnx_path=exported.path)
    with np.load(p) as z:
        assert sorted(z.keys()) == ["m_inputs_1", "m_inputs_2", "m_outputs_1", "m_outputs_2", "m_outputs_3",
                                    "m_outputs_4"]
        assert z["m_inputs_1"].shape == (10, N_PHI) and z["m_inputs_1"].dtype == np.float32   # graph order
    xs, ys = read_valio_npz(p)
    np.testing.assert_array_equal(xs[1], x["state"])
    np.testing.assert_array_equal(ys[3], y["mu"].astype(np.float32))
    with pytest.raises(ValueError):
        write_valio_npz({"phi": x["phi"][:, :5], "state": x["state"]}, y, work / "bad.npz", onnx_path=exported.path)


# ------------------------------------------------------------------------------------------------
# stedgeai templates and parsers
# ------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not P1H.exists(), reason="probe cloud reports not present")
def test_parse_analyze_report_p1h() -> None:
    a = stedgeai.parse_analyze_report((P1H / "optimize_default" / "terminal_analyze.txt").read_text())
    assert a["core_version"] == "4.1.0-20707" and a["compiler_version"] == "1.1.5-4"
    assert a["macc"] == 2528 and a["params"] == 1441                    # not the UI's "MACC 1687" comment
    assert (a["weights_bytes"], a["activations_bytes"], a["ram_total_bytes"]) == (3057, 1660, 1660)
    assert (a["flash_total_bytes"], a["ram_rw_total_bytes"]) == (66024, 1689)
    assert a["flash_rt_bytes"] == 62967 and a["flash_rt_pct"] == 95.4
    assert a["epochs"] == {"total": 24, "sw": 16, "hybrid": 0, "hw": 8, "ec_blobs": 8}
    rows = a["epoch_table"]
    assert len(rows) == 24 and sum(not r["executed"] for r in rows) == 3
    assert sum(r["type"] == "SW" for r in rows) == 16 and sum(r["type"] == "EC" for r in rows) == 8
    assert rows[0] == {"epochs": "epoch_1", "first": 1, "last": 1, "type": "SW", "op": "QuantizeLinear",
                       "executed": True}
    assert rows[1]["first"] == 2 and rows[1]["last"] == 3
    assert a["sw_epoch_ops"]["Conv(float)"] == 4 and a["sw_epoch_ops"]["Softmax(float)"] == 1
    assert a["qdq_sw_epochs"] == ["epoch_1", "epoch_4", "epoch_5", "epoch_12"]
    assert len(a["warnings"]) == 14 and "rho" in a["not_quantized"] and "mu" in a["not_quantized"]
    assert [i["shape"] for i in a["inputs"]] == [[1, 14], [1, 40]]
    assert [o["shape"] for o in a["outputs"]] == [[1, 3], [1, 8], [1, 5], [1, 1]]
    assert "--enable-epoch-controller" in a["atonn_command"] and a["elapsed_s"] == 5.893


@pytest.mark.skipif(not P1H.exists(), reason="probe cloud reports not present")
def test_parse_validate_report_p1h() -> None:
    v = stedgeai.parse_validate_report((P1H / "benchmark_STM32N6570-DK_default" / "validate_target.txt").read_text())
    assert v["core_version"] == "4.1.0-20732" and v["mode"] == "TARGET" and v["random_inputs"] is True
    assert v["n_samples"] == 1 and v["duration_ms"] == 0.323 and v["duration_std_ms"] == 0.0
    assert v["cpu_cycles"] == [26824, 34459, 197219] and v["cycles_pct"] == [10.4, 13.3, 76.3]
    assert (v["hw_pct"], v["sw_pct"], v["sw_ctrl_pct"]) == (13.3, 75.4, 11.3)
    assert v["inf_per_s"] == 3094.75 and v["init_time_ms"] == 0.02
    nodes = v["nodes"]
    assert len(nodes) == 24 and nodes[0]["op"] == "QuantizeLinear" and nodes[0]["cycles"] == [1923, 750, 13857]
    assert nodes[1]["type"] == "EC" and nodes[1]["name"] == "EpochBlock_2 -> 3"
    assert sum(n["type"] == "SW" for n in nodes) == 16
    assert abs(sum(n["dur_ms"] for n in nodes) - 0.323) < 0.003
    x = v["xcross"]
    assert [r["tensor"] for r in x] == OUTS and all(r["cos"] == 1.0 for r in x)
    assert x[0]["acc"] is None and x[0]["snr"] == math.inf and x[2]["rmse"] == pytest.approx(1.5e-8)
    assert [i["shape"] for i in v["inputs"]] == [[1, 14], [1, 40]] and len(v["outputs"]) == 4


#: Captures seen to parse (condensed P1h layout and the CLI-style P1/P1b layout); a fixed list so that a capture
#: being written by another process cannot break this suite.
KNOWN_CAPTURES = [
    "p1h_sfan_cell_int8_hybrid/optimize_default/terminal_analyze.txt",
    "p1h_sfan_cell_int8_hybrid/benchmark_STM32N6570-DK_default/validate_target.txt",
    "p1_sfan_cell_int8/optimize_default/terminal_analyze.txt",
    "p1_sfan_cell_int8/benchmark_STM32N6570-DK_default/validate_target.txt",
    "p1b_sfan_cell_softmax_ch3d_int8/optimize_default/terminal_analyze.txt",
    "p1b_sfan_cell_softmax_ch3d_int8/benchmark_STM32N6570-DK_default/validate_target.txt",
]


@pytest.mark.parametrize("rel", KNOWN_CAPTURES)
def test_parsers_on_saved_captures(rel: str) -> None:
    """Format robustness (condensed and CLI-style layouts): internal consistency of the parsed fields."""
    path = CLOUD / rel
    if not path.exists():
        pytest.skip(f"{rel} not present")
    text = path.read_text()
    if "validate" in Path(path).name:
        v = stedgeai.parse_validate_report(text)
        assert v["duration_ms"] and len(v["xcross"]) >= 1
        assert all(r["tensor"] and 0 < r["cos"] <= 1.0 for r in v["xcross"])
        if v["nodes"]:
            assert abs(v["nodes"][-1]["cumul_pct"] - 100.0) < 0.05
        return
    a = stedgeai.parse_analyze_report(text)
    e = a["epochs"]
    if e["total"] is not None and None not in (e["sw"], e["hybrid"], e["hw"]):
        assert e["total"] == e["sw"] + e["hybrid"] + e["hw"]
    rows = a["epoch_table"]
    assert rows and a["macc"] and a["flash_total_bytes"] and len(a["inputs"]) == 2 and len(a["outputs"]) == 4
    assert sum(r["type"] == "SW" for r in rows) == e["sw"]
    assert sum(r["type"] == "HYBRID" for r in rows) == e["hybrid"]


def test_hybrid_patterns_of_n6_config_on_sfan_step_net(work: Path) -> None:
    """The n6.yaml hybrid exclusion patterns still select the SFAN attention + readout + rho/mu activations and
    keep the loss net, schedule and query projection int8 (fails loudly if the model scopes change)."""
    sfan = pytest.importorskip("thermal.models.sfan")
    cfg = yaml.safe_load((REPO / "configs" / "export" / "n6.yaml").read_text())
    patterns = cfg["quantization"]["exclude_node_patterns"]["hybrid"]
    net = sfan.SFANStepNet(sfan.SFANConfig()).eval()
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():                                 # off the zero init (constant g / rho otherwise)
        for prm in net.parameters():
            prm.add_(0.2 * torch.randn(prm.shape, generator=gen))
    n_tok = net.cfg.K * net.cfg.token_dim
    res = export_step_model(net, {"phi": torch.zeros(1, 14), "state_tokens": torch.zeros(1, n_tok)},
                            work / "sfan_step.onnx", output_names=OUTS)
    names = resolve_node_patterns(res.path, patterns)
    assert {"/head/Softmax", "/head/readout/Gemm"} <= set(names), names
    assert not any(n.startswith(("/head/q_proj/", "/loss/", "/sched/")) for n in names), names
    rng = np.random.default_rng(0)
    cal = {"phi": rng.uniform(-1, 1, (256, 14)).astype(np.float32),
           "state_tokens": rng.uniform(0, 1, (256, n_tok)).astype(np.float32)}
    q = quantize_qdq_int8(res.path, cal, work / "sfan_step_hybrid.onnx", exclude_patterns=patterns)
    lsb = output_lsb(q.int8_path)
    assert lsb["P"] and lsb["g"] and lsb["rho"] is None and lsb["mu"] is None, lsb
    assert q.warnings == [] and q.preprocess.optimized


def test_command_templates_and_ladder(tmp_path: Path) -> None:
    fp = stedgeai.render_command("generate", "m55_fp32", "cell_fp32.onnx")
    m55 = stedgeai.render_command("analyze", "m55_int8", "cell_int8.onnx")
    npu = stedgeai.render_command("validate", "npu_hybrid", "cell_int8.onnx", valio="real.npz")
    assert "--st-neural-art" not in fp + m55 and "--input-data-type" not in fp
    assert "--input-data-type float32 --output-data-type float32 --inputs-ch-position chfirst" in m55
    assert "--st-neural-art default@user_neuralart.json" in npu and "--mode target -d serial:921600 -vi real.npz" in npu
    assert "--optimize.export_hybrid True" in npu
    with pytest.raises(ValueError):
        stedgeai.render_command("validate", "npu_hybrid", "cell_int8.onnx")
    prof = stedgeai.neural_art_profiles()["Profiles"]
    assert list(prof) == [s.name for s in stedgeai.MISMATCH_LADDER]
    assert prof["base"]["options"].count("--enable-epoch-controller") == 1
    assert "--enable-epoch-controller" not in prof["no_epoch_controller"]["options"]
    assert prof["disable_hw_softmax"]["options"].endswith("--disable-hw-softmax")
    assert "--optimization 0" in prof["optimization_0"]["options"]
    assert all(o["options"].startswith("--native-float") for o in prof.values())
    cmds = stedgeai.ladder_commands("analyze", "cell_int8.onnx")
    assert "--st-neural-art disable_hw_matmul@ladder_neuralart.json" in cmds["disable_hw_matmul"]
    p = stedgeai.write_neural_art_profiles(tmp_path / "ladder.json")
    assert yaml.safe_load(p.read_text())["Profiles"]["base"]["memory_pool"] == stedgeai.DEFAULT_MEMORY_POOL


def test_n6_config_matches_code() -> None:
    cfg = yaml.safe_load((REPO / "configs" / "export" / "n6.yaml").read_text())
    q = cfg["quantization"]
    assert q["extra_options"] == BASE_EXTRA_OPTIONS and q["extra_op_types"] == ["Tanh"]
    assert (cfg["onnx"]["opset_export"], cfg["onnx"]["opset_target"], cfg["onnx"]["ir_version"]) == (13, 21, 10)
    s = cfg["stedgeai"]
    assert s["neural_art"]["default_options"] == stedgeai.DC_DEFAULT_ATONN_OPTIONS
    assert s["core_version"] == stedgeai.CORE_VERSION and s["builds"]["npu_hybrid"]["extra"] == stedgeai.DC_NPU_EXTRA
    ladder = [{"name": st.name, **({"set": dict(st.set)} if st.set else {}),
               **({"remove": list(st.remove)} if st.remove else {})} for st in stedgeai.MISMATCH_LADDER]
    assert s["mismatch_ladder"] == ladder
    assert cfg["verification"]["reference_mode"] == "ORT_DISABLE_ALL"


# ------------------------------------------------------------------------------------------------
# C header and test vectors
# ------------------------------------------------------------------------------------------------
def test_constants_header_roundtrip_and_determinism(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    consts = {
        "tau0_s": np.array([15.0, 40.0, 120.0, 300.0, 720.0, 1500.0, 3000.0, 6000.0]),
        "k_onepole": -np.expm1(-0.5 / np.array([15.0, 6000.0])),
        "R": rng.normal(size=(4, 8, 4)).astype(np.float32),
        "ts_s": 0.5,
        "r_max_k": 6,                                   # int -> #define
        "tiny": np.float32(1.17549435e-38),
        "K": 8,
    }
    h1 = c_header.write_constants_header(consts, tmp_path / "a" / "sfan_consts.h", "sfan", description="test",
                                         test_vector_include="sfan_testvec.h")
    h2 = c_header.write_constants_header(consts, tmp_path / "b" / "sfan_consts.h", "sfan", description="test",
                                         test_vector_include="sfan_testvec.h")
    text = h1.read_text()
    assert text == h2.read_text() and "SFAN_FINGERPRINT 0x" in text
    assert '#ifdef SFAN_WITH_TEST_VECTORS\n#include "sfan_testvec.h"' in text
    assert "#define SFAN_R_DIM0 4" in text and "#define SFAN_R_LEN 128" in text and "#define SFAN_K (8)" in text
    back = c_header.read_header_constants(h1)
    for name, v in consts.items():
        np.testing.assert_array_equal(back[f"SFAN_{name.upper()}"], np.asarray(v).astype(back[f"SFAN_{name.upper()}"].dtype))
    assert back["SFAN_K_ONEPOLE"].dtype == np.float32 and back["SFAN_R"].shape == (4, 8, 4)
    assert c_header.format_float(1.0) == "1.0f" and c_header.format_float(1e-5).endswith("f")
    other = c_header.header_text({**consts, "ts_s": 0.25}, "sfan")
    assert other.split("FINGERPRINT")[1][:12] != text.split("FINGERPRINT")[1][:12]
    with pytest.raises(ValueError):
        c_header.header_text({"bad": np.array([1.0, np.nan])}, "x")


def test_test_vectors_chain(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    T = 50
    raw = np.zeros((T, len(COLUMNS)))
    col = {c: i for i, c in enumerate(COLUMNS)}
    raw[:, col["u_d"]], raw[:, col["u_q"]] = rng.uniform(-100, 100, T), rng.uniform(-100, 100, T)
    raw[:, col["i_d"]], raw[:, col["i_q"]] = rng.uniform(-200, 0, T), rng.uniform(-200, 200, T)
    raw[:, col["motor_speed"]] = rng.uniform(0, 6000, T)
    raw[:, col["coolant"]], raw[:, col["ambient"]] = 25 + rng.normal(0, 0.1, T), 22 + rng.normal(0, 0.1, T)
    raw[10, col["coolant"]] = 5.0                         # one-sample acquisition dip
    stats = physical_scaling_stats()
    vec = feature_vectors(raw, stats, deglitch_mode="median5")
    expected = scale(feature_matrix(_with(raw, vec["raw_deglitched"], col)), stats, PHI_NAMES)
    np.testing.assert_allclose(vec["phi"], expected)
    assert vec["raw"][10, 5] == 5.0 and vec["raw_deglitched"][10, 5] > 20.0
    outs = {"y": rng.normal(size=(T, 4))}
    files = write_test_vectors(tmp_path / "tv" / "golden", {**vec, "out_y": outs["y"]}, "sfan_tv",
                               channel_names={"phi": PHI_NAMES})
    with np.load(files.npz) as z:
        np.testing.assert_array_equal(z["phi"], vec["phi"].astype(np.float32))
        assert list(z["names__phi"]) == list(PHI_NAMES)
    back = c_header.read_header_constants(files.header)
    np.testing.assert_array_equal(back["SFAN_TV_PHI"], vec["phi"].astype(np.float32))
    assert back["SFAN_TV_N_STEPS"] == T and back["SFAN_TV_OUT_Y"].shape == (T, 4)


def _with(raw: np.ndarray, raw_cols: np.ndarray, col: dict) -> np.ndarray:
    """``raw`` with the RAW_INPUT_NAMES columns replaced by ``raw_cols`` (the de-glitched inputs)."""
    out = raw.copy()
    out[:, [col[c] for c in RAW_INPUT_NAMES]] = raw_cols
    return out
