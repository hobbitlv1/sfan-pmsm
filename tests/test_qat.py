"""Step 7c: fake-quant QAT wrapper of the SFAN cell (``thermal.export.qat``) and the step-7c gate helpers.

Random seeded sfan_v3d models (no git-ignored runs needed); the check against the real step-7b int8 file skips when
the base run / step-7b outputs are missing."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from thermal.export import qat
from thermal.export import sfan_export as se
from thermal.export.onnx_utils import make_session, run_samples
from thermal.export.quantize import check_qdq_axes, qdq_table, quantize_qdq_int8
from thermal.models.sfan import SFAN, SFANConfig

REPO = Path(__file__).resolve().parents[1]
V3D = REPO / "configs" / "model" / "sfan_v3d.yaml"
BASE_RUN = REPO / "reports" / "runs" / "sfan__v3-dense__C__oracle__dg-slew1__s0"
PTQ_FULL = REPO / "models" / "export" / "sfan_v3d_s0" / "sfan_v3d_s0_int8_full_int8_minmax.onnx"
EVAL_ROWS = REPO / "models" / "export" / "sfan_v3d_s0" / "eval_samples.npz"

#: plausible fixed (scale, zero-point) per fake-quant point (ranges of the step-7b file, rounded)
QP: dict[str, tuple[float, int]] = {
    "phi": (2 / 255, 0), "state_tokens": (0.035, 23), "loss_fc1": (0.021, 42), "loss_tanh": (0.0076, 3),
    "loss_fc2": (0.041, -1), "P": (1 / 256, -128), "sched_lin": (0.028, 40), "g": (0.0078, 1),
    "head_fc_phi": (0.012, 32), "head_fc_tok": (0.033, -8), "head_add": (0.039, -10), "head_tanh": (0.0078, -1),
    "head_out_rho": (0.014, -9), "rho": (0.0074, -2), "head_out_mu": (0.02, 0), "mu": (1 / 510, -128),
}


def _model(seed: int = 0) -> SFAN:
    """sfan_v3d with seeded random weights off the zero init (as tests/test_sfan_export.py)."""
    torch.manual_seed(seed)
    m = SFAN(SFANConfig.from_yaml(V3D))
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.startswith("net."):
                p.add_(0.3 * torch.randn(p.shape, generator=gen))
    return m.eval()


def _profile(B: int = 2, T: int = 400, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    phi = (torch.cumsum(0.05 * torch.randn(B, T, 14, generator=g), 1) + 0.3).clamp(-1, 1)
    phi[..., 5] = phi[..., 5].abs()                                              # i_s2 >= 0
    tc = 40 + 10 * torch.sin(torch.arange(T) / 50.0).expand(B, T)
    ta = 25 + 2 * torch.cos(torch.arange(T) / 80.0).expand(B, T)
    y0 = torch.tensor([[70.0, 80.0, 75.0, 60.0]] * B)
    return phi, tc, ta, y0


def _samples(n: int = 256, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"phi": rng.uniform(-1, 1, (n, 14)).astype(np.float32),
            "state_tokens": rng.uniform(-0.5, 1, (n, 56)).astype(np.float32)}


# ------------------------------------------------------------------------------------------------
# wrapper round trip
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scope", ["full_int8", "head_float"])
@pytest.mark.parametrize("init", ["cold", "oracle"])
def test_fake_quant_off_equals_float_model(scope: str, init: str) -> None:
    base = _model()
    m = qat.qat_model(base, QP, scope)
    phi, tc, ta, y0 = _profile()
    with torch.no_grad():
        ref = base.forward_profiles(phi, tc, ta, None, init=init, y0=y0, return_aux=True)
        qat.set_fake_quant(m, False)
        off = m.forward_profiles(phi, tc, ta, None, init=init, y0=y0, return_aux=True)
        qat.set_fake_quant(m, True)
        on = m.forward_profiles(phi, tc, ta, None, init=init, y0=y0, return_aux=True)
    assert torch.equal(off.y, ref.y) and torch.equal(off.aux["rho"], ref.aux["rho"])
    d = (on.y - ref.y).abs().max().item()
    assert 0 < d < 5.0                                                           # quantised, but the same function
    # g / P outputs sit on their int8 grids (inside the scan path)
    for key, aux in (("g", on.aux["g"]), ("rho", on.aux["rho"])):
        if key in qat.SCOPE_KEYS[scope]:
            s, z = QP[key]
            q = aux / s + z
            assert torch.allclose(q, q.round(), atol=1e-3)
    n_act = sum(1 for fq in qat.fake_quant_modules(m) if not isinstance(fq, qat.WeightFakeQuant))
    assert n_act == len(qat.SCOPE_KEYS[scope])                                   # 16 / 7 activation points
    plain = qat.strip_qat(m)                                                     # strict state-dict round trip
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), base.state_dict().values()))
    assert set(plain.state_dict()) == set(base.state_dict())


def test_weight_fake_quant_matches_ort_rule_and_gradients() -> None:
    w = torch.randn(5, 7, requires_grad=True)
    fq = qat.WeightFakeQuant()
    y = fq(w)
    s = w.detach().abs().amax(1) / 127                                           # ORT symmetric int8: max|W| / 127
    assert torch.allclose(fq.scale, s, rtol=0, atol=0)
    q = (y.detach() / s[:, None])
    assert torch.allclose(q, q.round(), atol=1e-4) and q.abs().max() <= 127 + 1e-4
    y.sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))                               # straight-through
    m = qat.qat_model(_model(), QP, "full_int8", learnable=True)
    names = [n for n, p in m.named_parameters() if qat.is_fq_key(n) and p.requires_grad]
    assert len(names) == 16 and all(n.endswith(".scale") for n in names)        # zero-points fixed


def test_qat_training_step_updates_weights() -> None:
    m = qat.qat_model(_model(), QP, "full_int8")
    m.train()
    phi, tc, ta, y0 = _profile(T=200)
    w0 = m.net.loss.fc1.weight.detach().clone()
    out = m.forward_profiles(phi, tc, ta, None, init="oracle", y0=y0)
    loss = (out.y - 60.0).pow(2).mean()
    loss.backward()
    g = m.net.loss.fc1.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    assert m.net.head.fc_tok.weight.grad.abs().sum() > 0
    with torch.no_grad():
        m.net.loss.fc1.weight.sub_(0.01 * g.sign())
    assert not torch.equal(w0, m.net.loss.fc1.weight)


# ------------------------------------------------------------------------------------------------
# export: override route (ORT quantize_static) and direct classic export
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scope", ["full_int8", "head_float"])
def test_override_route_equals_fake_quant_cell(scope: str, tmp_path: Path) -> None:
    m = qat.qat_model(_model(), QP, scope)
    plain = qat.strip_qat(m)
    S = _samples()
    fp32 = se.export_sfan_cell(plain, tmp_path / "fp32.onnx", check_samples=_samples(16, 1)).path
    q = quantize_qdq_int8(fp32, S, tmp_path / "int8.onnx", exclude_patterns=se.SCOPES[scope],
                          tensor_quant_overrides=qat.qparam_overrides(QP if scope == "full_int8" else
                                                                      {k: QP[k] for k in qat.STATIC_KEYS}))
    assert not q.qdq_problems
    check_qdq_axes(q.int8_path)                                                  # raises on a wrong axis
    rows = qdq_table(q.int8_path)
    w = [r for r in rows if r["role"] == "weight"]
    assert w and all(r["mode"] == "per-tensor" or r["axis"] == 0 for r in w)    # Gemm channel axis
    file_qp = qat.read_act_qparams(q.int8_path)
    for k in qat.SCOPE_KEYS[scope]:
        assert file_qp[qat.ACT_TENSORS[k]] == (float(np.float32(QP[k][0])), QP[k][1])
    assert set(file_qp) == {qat.ACT_TENSORS[k] for k in qat.SCOPE_KEYS[scope]}  # nothing calibrated on the side
    expect_float = set() if scope == "full_int8" else {
        "/head/fc_phi/Gemm", "/head/fc_tok/Gemm", "/head/Add", "/head/Tanh", "/head/out_rho/Gemm",
        "/head/out_rho/Tanh", "/head/out_mu/Gemm", "/head/out_mu/Sigmoid"}
    assert set(se.float_compute_nodes(q.int8_path)) == expect_float              # no Tanh left in float (full)
    ort = run_samples(make_session(q.int8_path), S)
    tq = qat.torch_qat_cell_fn(m)(S)
    for k in ort:
        lsb = QP[k][0] if k in qat.SCOPE_KEYS[scope] else 1e-5
        assert np.abs(ort[k] - tq[k]).max() <= lsb * 1.0001                     # bit level (<= 1 LSB, rare)
        assert np.mean(np.abs(ort[k] - tq[k]) > 1e-6) < 0.01


def test_direct_export_emits_qdq_pairs(tmp_path: Path) -> None:
    from thermal.export.to_onnx import export_step_model

    m = qat.qat_model(_model(), QP, "full_int8")
    cell = qat.QATExportCell(m).eval()
    ex = {"phi": torch.zeros(1, 14), "state_tokens": torch.zeros(1, 56)}
    res = export_step_model(cell, ex, tmp_path / "direct.onnx", output_names=cell.output_names(),
                            check_samples=_samples(32), atol=0.05, allow_removed_ops=("QuantizeLinear", "Cast"))
    raw = onnx.load(str(res.path))
    ops = [n.op_type for n in raw.graph.node]
    assert ops.count("DequantizeLinear") >= 16 + 7                               # 16 activations + 7 weights
    mod = qat.fold_qdq_constants(raw)                                            # int8 weights, int32 biases
    path = tmp_path / "direct_folded.onnx"
    onnx.save(mod, str(path))
    rows = check_qdq_axes(path)                                                  # raises on a wrong axis
    w = [r for r in rows if r["role"] == "weight"]
    assert len(w) == 7 and all(r["axis"] == 0 for r in w if r["mode"] == "per-channel")
    assert len([r for r in rows if r["role"] == "bias"]) == 7
    assert se.float_compute_nodes(mod) == []                                     # no float Tanh / Gemm left
    prod = {o: x for x in mod.graph.node for o in x.output}
    for n in mod.graph.node:                                                     # every Tanh / Sigmoid wrapped
        if n.op_type in ("Tanh", "Sigmoid"):
            cons = [x for x in mod.graph.node if n.output[0] in x.input]
            assert prod[n.input[0]].op_type == "DequantizeLinear"
            assert cons and all(c.op_type == "QuantizeLinear" for c in cons)
    S = _samples(256, 3)
    tq = qat.torch_qat_cell_fn(m)(S)
    ort = run_samples(make_session(path), S)
    for k in ort:                                                                # folded direct graph == fake-quant cell
        assert np.array_equal(ort[k], tq[k])


@pytest.mark.skipif(not (BASE_RUN.exists() and PTQ_FULL.exists() and EVAL_ROWS.exists()),
                    reason="base run / step-7b outputs not available")
def test_fake_quant_cell_equals_step7b_int8_file() -> None:
    base = se.load_sfan(BASE_RUN)
    qp = qat.scope_qparams(PTQ_FULL, "full_int8")
    m = qat.qat_model(base, qp, "full_int8")
    ev = dict(np.load(EVAL_ROWS))
    ort = run_samples(make_session(PTQ_FULL), ev)
    tq = qat.torch_qat_cell_fn(m)(ev)
    for k in ort:
        assert np.array_equal(ort[k], tq[k])                                     # PTQ = QAT at epoch 0, bit exact


# ------------------------------------------------------------------------------------------------
# gate computation (scripts/07_qat.py) on synthetic replays
# ------------------------------------------------------------------------------------------------
def _script():
    spec = importlib.util.spec_from_file_location("qat_script", REPO / "scripts" / "07_qat.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gate_and_parity_synthetic() -> None:
    s = _script()
    T = 7200
    t = np.arange(T)
    y = 60 + 10 * np.sin(t / 900.0)
    orig = np.stack([y + 1.0 * np.sin(t / 77.0)] * 4, axis=1)
    rows = []
    for pid in s.TEST_G + (58, 71):
        for init in s.INITS:
            flt = orig + np.array([0.05, 0, 0, 0])                               # QAT float: +0.05 K offset
            q = flt.copy()
            q[:, 0] += 0.1 + (0.3 if pid == 20 else 0.0) + (0.15 * t / T if pid == 48 else 0.0)
            e = lambda a: a[:, 0] - y  # noqa: E731
            rows.append({"pid": pid, "init": init, "T": T, "own": se.gate_metrics(y, flt, q),
                         "vs_orig": se.gate_metrics(y, orig, q), "float_vs_orig": se.gate_metrics(y, orig, flt),
                         "sse_orig": float((e(orig) ** 2).sum()), "sse_float": float((e(flt) ** 2).sum()),
                         "sse_int8": float((e(q) ** 2).sum())})
    summ = s.summarize(rows)
    assert abs(summ["own"]["worst_max_abs_diff"] - 0.4) < 1e-9 and summ["own"]["worst_profile"].startswith("20/")
    assert abs(summ["own"]["worst_d_linf"] - 0.4) < 1e-3 and not summ["own"]["pass_diff"]
    assert abs(summ["own"]["worst_trend_k"] - 0.15) < 1e-3 and not summ["own"]["pass_trend"]
    assert abs(summ["vs_orig"]["worst_max_abs_diff"] - 0.45) < 1e-9 and not summ["vs_orig"]["pass"]
    assert summ["float_vs_orig"]["pass"] and abs(summ["float_vs_orig"]["worst_max_abs_diff"] - 0.05) < 1e-9
    par = s.parity(rows)
    for init in s.INITS:
        p = par[init]
        mse_o = float(np.mean((orig[:, 0] - y) ** 2))
        assert abs(p["pooled_mse_orig"] - mse_o) < 1e-9
        assert p["float"]["pass"] and abs(p["float"]["worst_d_linf"] - 0.05) < 1e-3
        assert abs(p["int8"]["d_linf_per_profile"][20] - 0.45) < 1e-3 and abs(p["int8"]["d_linf_per_profile"][16] - 0.15) < 1e-3
        assert not p["int8"]["pass"]
