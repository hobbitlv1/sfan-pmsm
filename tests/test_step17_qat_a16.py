"""the specification (step 17): the 16-bit activation option of the QAT path (``thermal.export.qat`` with ``act_bits=16``,
``scripts/07_qat.py --act-bits 16``) and the append-only rung-(e) row of the ladder (``scripts/17_quant_ladder.py
{build,gate,render} --append-build qat-a16w8``).

Seeded random sfan_v3d models and synthetic fixtures; the two checks against the real step-7b a16w8 file skip when
the base run / step-7b outputs are missing."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper
from torch.ao.quantization import FixedQParamsFakeQuantize

from thermal.export import qat
from thermal.export import sfan_export as se
from thermal.export.onnx_utils import make_session, run_samples
from thermal.export.quantize import A16_ZP_DTYPES, check_qdq_axes, preprocess_fp32, qdq_table
from thermal.models.sfan import SFAN, SFANConfig

REPO = Path(__file__).resolve().parents[1]
V3D = REPO / "configs" / "model" / "sfan_v3d.yaml"
BASE_RUN = REPO / "reports" / "runs" / "sfan__v3-dense__C__oracle__dg-slew1__s0"
D7 = REPO / "models" / "export" / "sfan_v3d_s0"
A16_7B = D7 / "sfan_v3d_s0_a16_full_minmax.onnx"
FP32_7B = REPO / "reports" / "export" / "sfan_v3d_s0_fp32.onnx"

#: plausible int16 (scale, zero-point) per point (the int8 test values of tests/test_qat.py / 256, zero points x 256)
QP8: dict[str, tuple[float, int]] = {
    "phi": (2 / 255, 0), "state_tokens": (0.035, 23), "loss_fc1": (0.021, 42), "loss_tanh": (0.0076, 3),
    "loss_fc2": (0.041, -1), "P": (1 / 256, -128), "sched_lin": (0.028, 40), "g": (0.0078, 1),
    "head_fc_phi": (0.012, 32), "head_fc_tok": (0.033, -8), "head_add": (0.039, -10), "head_tanh": (0.0078, -1),
    "head_out_rho": (0.014, -9), "rho": (0.0074, -2), "head_out_mu": (0.02, 0), "mu": (1 / 510, -128),
}
QP16: dict[str, tuple[float, int]] = {k: (s / 256.0, int(z * 256)) for k, (s, z) in QP8.items()}


def _model(seed: int = 0) -> SFAN:
    torch.manual_seed(seed)
    m = SFAN(SFANConfig.from_yaml(V3D))
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.startswith("net."):
                p.add_(0.3 * torch.randn(p.shape, generator=gen))
    return m.eval()


def _profile(B: int = 2, T: int = 300, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    phi = (torch.cumsum(0.05 * torch.randn(B, T, 14, generator=g), 1) + 0.3).clamp(-1, 1)
    phi[..., 5] = phi[..., 5].abs()
    tc = 40 + 10 * torch.sin(torch.arange(T) / 50.0).expand(B, T)
    ta = 25 + 2 * torch.cos(torch.arange(T) / 80.0).expand(B, T)
    return phi, tc, ta, torch.tensor([[70.0, 80.0, 75.0, 60.0]] * B)


def _samples(n: int = 256, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"phi": rng.uniform(-1, 1, (n, 14)).astype(np.float32),
            "state_tokens": rng.uniform(-0.5, 1, (n, 56)).astype(np.float32)}


def _load(name: str, file: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------
# the 16-bit fake quantisation
# ------------------------------------------------------------------------------------------------
def test_default_path_is_the_7c_int8_path() -> None:
    m = qat.qat_model(_model(), QP8, "full_int8")
    acts = [fq for fq in qat.fake_quant_modules(m) if not isinstance(fq, qat.WeightFakeQuant)]
    assert m.net.act_bits == 8 and len(acts) == 16
    assert all(type(fq) is FixedQParamsFakeQuantize and (fq.quant_min, fq.quant_max) == (-128, 127) for fq in acts)
    ov = qat.qparam_overrides(QP8)
    assert all(v[0]["zero_point"].dtype == np.int8 for v in ov.values())


@pytest.mark.parametrize("init", ["cold", "oracle"])
def test_int16_points_and_grid(init: str) -> None:
    base = _model()
    m = qat.qat_model(base, QP16, "full_int8", act_bits=16)
    acts = {k: m.net.fq_acts[k] for k in qat.SCOPE_KEYS["full_int8"]}
    assert m.net.act_bits == 16
    for k, fq in acts.items():
        assert isinstance(fq, qat.DivFixedQParamsFakeQuantize)
        assert (fq.quant_min, fq.quant_max) == (-32768, 32767)
        assert qat.fq_qparams(fq) == (float(np.float32(QP16[k][0])), QP16[k][1])
    for w in (m.net.loss.fq_w1, m.net.sched.fq_w, m.net.fq_w_out):          # weights stay int8
        assert (w.quant_min, w.quant_max) == (-qat.WQ, qat.WQ)
    phi, tc, ta, y0 = _profile()
    with torch.no_grad():
        ref = base.forward_profiles(phi, tc, ta, None, init=init, y0=y0, return_aux=True)
        qat.set_fake_quant(m, False)
        off = m.forward_profiles(phi, tc, ta, None, init=init, y0=y0, return_aux=True)
        qat.set_fake_quant(m, True)
        on = m.forward_profiles(phi, tc, ta, None, init=init, y0=y0, return_aux=True)
    # fake quant off = the float model (up to the BLAS order of the split readout Gemm, shape dependent; the 7c
    # test sees exact equality at its shapes)
    assert (off.y - ref.y).abs().max() < 1e-4 and torch.equal(off.aux["g"], ref.aux["g"])
    for key, aux in (("g", on.aux["g"]), ("rho", on.aux["rho"])):
        s, z = QP16[key]
        q = aux.double() / s + z
        assert torch.allclose(q, q.round(), atol=2e-2) and q.min() >= -32768 and q.max() <= 32767
    m8 = qat.qat_model(base, QP8, "full_int8")
    with torch.no_grad():
        on8 = m8.forward_profiles(phi, tc, ta, None, init=init, y0=y0)
    assert (on.y - ref.y).abs().max() < (on8.y - ref.y).abs().max()           # the finer grid is closer
    ck = qat.plain_state_dict(m)
    assert set(ck) == set(base.state_dict())


def test_learnable_int16_and_bad_zero_point() -> None:
    m = qat.qat_model(_model(), QP16, "full_int8", learnable=True, act_bits=16)
    names = [n for n, p in m.named_parameters() if qat.is_fq_key(n) and p.requires_grad]
    assert len(names) == 16 and all(n.endswith(".scale") for n in names)
    assert all(fq.quant_max == 32767 for fq in qat.fake_quant_modules(m) if not isinstance(fq, qat.WeightFakeQuant))
    with pytest.raises(ValueError, match="outside the 8-bit grid"):
        qat.act_fake_quant(0.01, 300, bits=8)
    with pytest.raises(ValueError, match="act_bits"):
        qat.act_fake_quant(0.01, 0, bits=12)


def _qdq_node_model(scale: float, zp: int) -> onnx.ModelProto:
    """x -> QuantizeLinear(int16) -> DequantizeLinear -> y (opset 21)."""
    inits = [numpy_helper.from_array(np.array(scale, np.float32), "s"),
             numpy_helper.from_array(np.array(zp, np.int16), "z")]
    nodes = [helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"]),
             helper.make_node("DequantizeLinear", ["q", "s", "z"], ["y"])]
    g = helper.make_graph(nodes, "qdq", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4096])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4096])], inits)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 21)])


def test_division_fake_quant_equals_ort_int16_qdq_and_gradient() -> None:
    s, z = np.float32(3.7e-4), 1234
    rng = np.random.default_rng(0)
    # values clustered near rounding boundaries, where x / s and x * (1 / s) can round differently
    k = rng.integers(-30000, 30000, 4096).astype(np.float64)
    x = ((k + 0.5) * s + rng.normal(0, 1e-7, 4096)).astype(np.float32)
    x[:8] = [-20.0, 20.0, 0.0, s, -s, 12.1, -12.2, 3.3]                       # saturation both sides
    ort = make_session(_qdq_node_model(float(s), z)).run(None, {"x": x[None]})[0][0]
    fq = qat.act_fake_quant(float(s), z, bits=16)
    t = fq(torch.as_tensor(x)).numpy()
    assert np.array_equal(t, ort)                                               # bit for bit, every element
    xt = torch.as_tensor(x, dtype=torch.float32).clone().requires_grad_(True)
    fq(xt).sum().backward()
    inside = (np.rint(x / s) + z >= -32768) & (np.rint(x / s) + z <= 32767)
    assert np.array_equal(xt.grad.numpy(), inside.astype(np.float32))         # masked straight-through
    assert not inside[0] and not inside[1]


def test_int16_bias_rule_is_ort_float64_and_int8_rule_unchanged() -> None:
    w_fq = qat.WeightFakeQuant()
    w = torch.randn(6, 5)
    w_fq(w)
    bias = torch.randn(6) * 3
    for bits, (s_in, z) in ((16, (1.3e-5, 7)), (8, (3.1e-3, 7))):
        a_fq = qat.act_fake_quant(s_in, z, bits=bits)
        got = qat.bias_q(bias, a_fq, w_fq).detach().numpy()
        sb = (np.float32(s_in) * w_fq.scale.numpy().astype(np.float32)).astype(np.float32)   # ORT: float32 product
        if bits == 16:
            q = np.rint(bias.numpy().astype(np.float64) / sb.astype(np.float64))      # ORT: float64 quotient
            want = (q.astype(np.int32).astype(np.float32) * sb).astype(np.float32)
            assert np.abs(q).max() > 2 ** 24                                    # beyond float32's integers
        else:
            want = (np.rint(bias.numpy() / sb) * sb).astype(np.float32)        # the 7c float32 rule, unchanged
        assert np.array_equal(got, want)


def test_overrides_and_bit_width_of_a_file(tmp_path: Path) -> None:
    ov = qat.qparam_overrides(QP16, act_bits=16)
    assert all(v[0]["zero_point"].dtype == np.int16 and v[0]["scale"].dtype == np.float32 for v in ov.values())
    m = _qdq_node_model(1e-3, -5)
    onnx.save(m, str(tmp_path / "q.onnx"))
    assert qat.act_zero_point_bits(tmp_path / "q.onnx") == {16}


def test_pinned_a16w8_route_on_a_random_model(tmp_path: Path) -> None:
    base = _model()
    m = qat.qat_model(base, QP16, "full_int8", act_bits=16).eval()
    fp32 = se.export_sfan_cell(qat.strip_qat(m), tmp_path / "fp32.onnx", check_samples=_samples(16, 1)).path
    pre = preprocess_fp32(fp32, tmp_path / "fp32_pre.onnx").path
    q = qat.quantize_a16_pinned(pre, _samples(256, 2), tmp_path / "a16w8.onnx", QP16)
    assert not q.qdq_problems and q.settings["weight_type"] == "QInt8" and q.settings["per_channel"]
    check_qdq_axes(q.int8_path, zp_dtypes=A16_ZP_DTYPES)
    rows = qdq_table(q.int8_path, zp_dtypes=A16_ZP_DTYPES)
    assert {r["zero_point_dtype"] for r in rows if r["role"] == "activation"} == {"int16"}
    assert {r["zero_point_dtype"] for r in rows if r["role"] == "weight"} == {"int8"}
    file_qp = qat.read_act_qparams(q.int8_path)
    assert file_qp == {qat.ACT_TENSORS[k]: (float(np.float32(v[0])), v[1]) for k, v in QP16.items()}
    assert qat.act_zero_point_bits(q.int8_path) == {16}
    tp, fp = qat.fake_quant_parameters(m), qat.dequantized_gemm_parameters(q.int8_path)
    assert sorted(tp) == sorted(fp)
    for k in tp:                                                                # every constant bit for bit
        assert np.array_equal(tp[k][0], fp[k][0]) and np.array_equal(tp[k][1], fp[k][1]), k
    S = _samples(256, 3)
    node = qat.qdq_node_check(q.int8_path, S)
    assert all(v["division_mismatches"] == 0 for v in node["quantizers"].values())
    ort, tq = run_samples(make_session(q.int8_path), S), qat.torch_qat_cell_fn(m)(S)
    for k in ("P", "g", "rho"):                                                 # float-order flips only: rare, small
        d = np.abs(ort[k].astype(np.float64) - tq[k])
        assert d.max() <= 16 * QP16[k][0] and np.mean(d.max(axis=1) > 0.5 * QP16[k][0]) < 0.1


@pytest.mark.skipif(not (BASE_RUN.exists() and A16_7B.exists() and FP32_7B.exists() and (D7 / "calib.npz").exists()),
                    reason="base run / step-7b outputs not available")
def test_real_pinned_route_reproduces_7b_a16w8_and_epoch0_cell(tmp_path: Path) -> None:
    qp = qat.scope_qparams(A16_7B, "full_int8")
    assert qat.act_zero_point_bits(A16_7B) == {16}
    cal = dict(np.load(D7 / "calib.npz"))
    pre = preprocess_fp32(FP32_7B, tmp_path / "pre.onnx").path
    qat.quantize_a16_pinned(pre, {k: cal[k] for k in se.INPUT_NAMES}, tmp_path / "pinned.onnx", qp)
    assert md5(tmp_path / "pinned.onnx") == md5(A16_7B)                       # the 7b a16w8 file, byte for byte
    m = qat.qat_model(se.load_sfan(BASE_RUN), qp, "full_int8", act_bits=16).eval()
    tp, fp = qat.fake_quant_parameters(m), qat.dequantized_gemm_parameters(A16_7B)
    assert all(np.array_equal(tp[k][0], fp[k][0]) and np.array_equal(tp[k][1], fp[k][1]) for k in tp)
    ev = dict(np.load(D7 / "eval_samples.npz"))
    node = qat.qdq_node_check(A16_7B, ev)
    assert all(v["division_mismatches"] == 0 for v in node["quantizers"].values())
    ort, tq = run_samples(make_session(A16_7B), ev), qat.torch_qat_cell_fn(m)(ev)
    for k in ("P", "g", "rho"):                                                 # measured: <= 4 LSB on <= 1.5 % of rows
        d = np.abs(ort[k].astype(np.float64) - tq[k])
        assert d.max() <= 8 * qp[k][0] and np.mean(d.max(axis=1) > 0.5 * qp[k][0]) < 0.03
    assert np.array_equal(ort["mu"], tq["mu"])


# ------------------------------------------------------------------------------------------------
# scripts/07_qat.py --act-bits 16
# ------------------------------------------------------------------------------------------------
def test_07_qat_act_bits_option(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _load("qat_script_a16_test", "07_qat.py")
    assert s.run_name("full_int8_frozen") == "full_int8_frozen"                # 8 bits: the 7c names
    assert s.run_name("full_int8_frozen", 16) == "a16w8_frozen"
    with pytest.raises(ValueError, match="only the full scope"):
        s.run_name("head_float_frozen", 16)
    assert s._is_7c_tag("full_int8_learn") and not s._is_7c_tag("a16w8_frozen")   # never in the 7c package
    for stages in (["train", "export", "gate"], ["package"]):
        monkeypatch.setattr(sys, "argv", ["07_qat.py", "--act-bits", "16", "--tags", "full_int8_frozen",
                                          "--stages", *stages])
        with pytest.raises(SystemExit, match="train / export only"):
            s.main()
    monkeypatch.setattr(sys, "argv", ["07_qat.py", "--act-bits", "16", "--tags", "head_float_frozen",
                                      "--stages", "train"])
    with pytest.raises(ValueError, match="only the full scope"):
        s.main()


# ------------------------------------------------------------------------------------------------
# the append-only ladder row
# ------------------------------------------------------------------------------------------------
def _sm(dl: float, dy: float, tr: float, worst: str = "20/oracle") -> dict:
    return {"pass": dl <= 0.2 and dy <= 0.3 and tr <= 0.1, "pass_d_linf": dl <= 0.2, "pass_diff": dy <= 0.3,
            "pass_trend": tr <= 0.1, "pass_growth": True, "pass_with_growth": dl <= 0.2 and dy <= 0.3, "n_rows": 14,
            "worst_d_linf": dl, "worst_max_abs_diff": dy, "worst_trend_k": tr,
            "worst_rows_max_abs_diff": [dy, 2 * dy, 1.5 * dy, dy], "mean_abs_diff": 0.02, "worst_profile": worst}


def _append_fixtures(tmp: Path) -> tuple:
    """The ladder rendered from the step-17 fixtures + a section added after it outside the tool, and a rung-(e) build /
    gate record."""
    t17 = _load("test_step17_quant_for_append", "../tests/test_step17_quant.py")
    s17 = t17.ladder_script()
    p = t17.fixtures(tmp)
    s17.stage_render(build_json=p["build"], gate_json=p["gate"], step7b_json=p["step7b"], step7c_json=p["step7c"],
                     report_md=p["md"], report_json=p["json"])
    with p["md"].open("a", encoding="utf-8") as f:                         # a section added after the render
        f.write("\n## 6. Plan 37.1 d — added by hand\n\nKeep this line.\n")
    qd = tmp / "qat_a16w8"
    qd.mkdir()
    rows = [{"build": "qat-a16w8", "seed": 0, "pid": pid, "init": init, "T": 7200, "d_linf": 0.01,
             "max_abs_diff": 0.123 if (pid, init) == (20, "cold") else 0.05, "trend_k": -0.02, "mean_first_h": 0.0,
             "mean_last_h": 0.0, "pass": True} for pid in s17.GATE_IDS for init in s17.INITS]
    b = {"checks_pass": True, "files": {"onnx": {"path": "reports/export/step17/qat_a16w8/x.onnx", "bytes": 16700},
                                        "fp32": {"path": "reports/export/step17/qat_a16w8/x_fp32.onnx", "bytes": 8047}},
         "train": {"train_time_s": 201.3, "median_epoch_s": 3.9, "epochs_run": 50, "best_epoch": 34,
                   "best_score": 3.245, "val_score_start_fq": 3.338, "val_score_base_float": 3.259, "lr_dyn": 1e-3},
         "export_checks": {"weights_widened": [], "int8_vs_torch_fakequant": {
             k: {"max_lsb": 3.0, "rows_differing": 16} for k in ("P", "g", "rho")} | {"mu": {"max_lsb": 0.0,
                                                                                            "rows_differing": 0}},
             "quant_vs_torch_fakequant_calib": {k: {"max_lsb": 4.0, "rows_differing": 60} for k in ("P", "g", "rho", "mu")}},
         "node_check_eval_rows": {"quantizers": {"q": {"n": 100, "division_mismatches": 0,
                                                       "reciprocal_multiply_mismatches": 3}},
                                  "float_ops": {"/loss/fc1/Gemm": {"max_abs_diff": 4.8e-7, "q_flips": 5}}},
         "describe": {"qdq_kinds": {"activation:int16:per-tensor": 32}}, "qdq_rows_not_ok": [],
         "structure_vs_7b_a16w8": {"removed": [], "added": []}, "qdq_kinds_equal_7b_a16w8": True,
         "act_qparams_equal_training": True, "act_qparams_equal_7b_a16w8": True,
         "pinned_route_base_weights_md5_equal_7b_a16w8": True,
         "params_file_vs_fake_quant": {"/loss/fc1/Gemm": {"weight_max_abs": 0.0, "bias_max_abs": 0.0}}}
    (qd / "build.json").write_text(json.dumps(b), encoding="utf-8")
    par = {"pooled_mse_orig": 0.8, "float": {"d_mse": -0.003, "worst_d_linf": 0.01, "pass": True},
           "int8": {"d_mse": 0.004, "worst_d_linf": 0.05, "pass": True}}
    g = {"summary": {"vs_orig": _sm(0.05, 0.123, 0.04, "20/cold"), "own": _sm(0.03, 0.08, 0.02),
                     "float_vs_orig": _sm(0.02, 0.09, 0.03)},
         "rows": rows, "parity": {"oracle": par, "cold": par}, "wall_s": 400.0, "build_json_md5": md5(qd / "build.json"),
         "fp32_reference_check": {"0": {"max_abs_vs_stored_7b_replay": 7.6e-6, "n_replays": 14}},
         "qat_fp32_replay_vs_torch_float64": {"max_abs": 1e-5}}
    (qd / "gate.json").write_text(json.dumps(g), encoding="utf-8")
    sentinels = [tmp / "ladder_build.json", tmp / "ladder_gate.json"]
    for f in sentinels:
        f.write_text('{"untouched": true}', encoding="utf-8")
    return s17, p, qd, sentinels


def test_render_append_keeps_every_existing_row_and_line(tmp_path: Path) -> None:
    s17, p, qd, sentinels = _append_fixtures(tmp_path)
    old_json, old_md = p["json"].read_text(encoding="utf-8"), p["md"].read_text(encoding="utf-8")
    sent = [md5(f) for f in sentinels]
    out = s17.stage_render_append("qat-a16w8", out_dir=qd, report_md=p["md"], report_json=p["json"],
                                  ladder_files=sentinels)
    new = json.loads(p["json"].read_text(encoding="utf-8"))
    old = json.loads(old_json)
    assert new["rows"][:-1] == old["rows"] and len(new["rows"]) == len(old["rows"]) + 1
    assert {k: v for k, v in new.items() if k not in ("rows", "appended")} == \
        {k: v for k, v in old.items() if k != "rows"}
    row = new["rows"][-1]
    assert (row["label"], row["build"], row["source"], row["seed"]) == (s17.QAT_LABEL, "qat-a16w8", "17 (e)", 0)
    assert (row["worst_max_abs_diff"], row["verdict"], row["bytes"]) == (0.123, "PASS", 16700)
    assert new["appended"][0]["row_index"] == len(old["rows"]) and out["row"] == row
    md = p["md"].read_text(encoding="utf-8")
    old_lines, new_lines = old_md.split("\n"), md.split("\n")
    i = next(k for k, x in enumerate(old_lines) if x.startswith("| limits |"))
    assert new_lines[i] == s17.md_ladder_row(row) and new_lines[i + 1] == old_lines[i]   # one line above limits
    assert "\n".join(new_lines[:i] + new_lines[i + 1:]).startswith(old_md)     # everything else: the old file + a tail
    assert "## 6. Plan 37.1 d — added by hand" in md and "Keep this line." in md        # the hand section kept
    assert md.index("Keep this line.") < md.index("## 7. Plan 37.1 e")                   # the new section after it
    assert [md5(f) for f in sentinels] == sent                                          # gated files untouched
    # a second append is refused and changes nothing
    snap = (p["json"].read_bytes(), p["md"].read_bytes())
    with pytest.raises(SystemExit, match="already appended"):
        s17.stage_render_append("qat-a16w8", out_dir=qd, report_md=p["md"], report_json=p["json"],
                                ladder_files=sentinels)
    assert (p["json"].read_bytes(), p["md"].read_bytes()) == snap


def test_render_append_refusals(tmp_path: Path) -> None:
    s17, p, qd, sentinels = _append_fixtures(tmp_path)
    snap = (p["json"].read_bytes(), p["md"].read_bytes())
    with pytest.raises(SystemExit, match="must be one of"):
        s17.stage_render_append("a16w16", out_dir=qd, report_md=p["md"], report_json=p["json"])
    g = json.loads((qd / "gate.json").read_text(encoding="utf-8"))
    g["build_json_md5"] = "0" * 32                                              # gated on another build record
    (qd / "gate.json").write_text(json.dumps(g), encoding="utf-8")
    with pytest.raises(SystemExit, match="gated on a different"):
        s17.stage_render_append("qat-a16w8", out_dir=qd, report_md=p["md"], report_json=p["json"],
                                ladder_files=sentinels)
    p["json"].write_text(p["json"].read_text(encoding="utf-8").replace("\n", "\n "), encoding="utf-8")
    with pytest.raises(SystemExit, match="round-trip"):                         # would not round-trip: no rewrite
        s17.stage_render_append("qat-a16w8", out_dir=qd, report_md=p["md"], report_json=p["json"],
                                ladder_files=sentinels)
    assert p["md"].read_bytes() == snap[1]


def test_gate_and_build_append_refuse_to_overwrite(tmp_path: Path) -> None:
    s17 = _load("step17_quant_ladder_under_test", "17_quant_ladder.py")
    qd = tmp_path / "qat_a16w8"
    qd.mkdir()
    (qd / "gate.json").write_text("{}", encoding="utf-8")
    (qd / "build.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        s17.stage_gate_append("qat-a16w8", out_dir=qd)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        s17.stage_build_append("qat-a16w8", out_dir=qd)
    assert (qd / "gate.json").read_text(encoding="utf-8") == "{}"
    (qd / "gate.json").unlink()
    with pytest.raises(SystemExit, match="checks did not pass"):               # a failed build is never gated
        s17.stage_gate_append("qat-a16w8", out_dir=qd)
    assert s17.QAT_DIR.parent == s17.OUT and s17.QAT_GATE_JSON != s17.GATE_JSON
    assert s17.LADDER_FILES == (s17.BUILD_JSON, s17.GATE_JSON)
