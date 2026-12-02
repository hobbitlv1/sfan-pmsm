"""Step 17 (``thermal.export.quantize.quantize_qdq_a16``, ``scripts/17_quant_ladder.py``): the int16-weight
QDQ path on a tiny cell (Q/DQ table: int16 weights and activations, weight zero points 0, a finite stateful replay;
a16w8 still int8 weights and byte-identical to the step-7b ``quantize_a16``), the ladder's render from fixture JSONs
(rows, verdict logic, refusal to overwrite; the step-7b / 7c rows are read, not recomputed), the gate's refusal and
the Quark interpreter guard. Fast; the one test on the real 7b files skips without them."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from thermal.data.load import REPO_ROOT
from thermal.export.onnx_utils import initializers, load, make_session, run_samples
from thermal.export.quantize import (
    A16_ZP_DTYPES,
    check_qdq_axes,
    preprocess_fp32,
    qdq_table,
    quantize_qdq_a16,
    weight_range_use,
)
from thermal.export.to_onnx import export_step_model
from thermal.export.verify_stateful_ort import stateful_replay


def _load(name: str, file: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def ladder_script():
    return _load("step17_quant_ladder_under_test", "17_quant_ladder.py")


def md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------
# a tiny recurrent cell: h = tanh(W1 phi + W2 state), y = sigmoid(W3 h); one weight row exactly zero (as /head/out_mu)
# ------------------------------------------------------------------------------------------------
class TinyCell(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.fc_phi = nn.Linear(4, 6)
        self.fc_state = nn.Linear(3, 6)
        self.out = nn.Linear(6, 3)
        self.zero = nn.Linear(6, 1)
        with torch.no_grad():
            for lin in (self.fc_phi, self.fc_state, self.out):
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.7)
                lin.bias.copy_(torch.randn(lin.bias.shape, generator=g) * 0.2)
            self.zero.weight.zero_()
            self.zero.bias.zero_()

    def forward(self, phi: torch.Tensor, state: torch.Tensor):
        h = torch.tanh(self.fc_phi(phi) + self.fc_state(state))
        return torch.sigmoid(self.out(h)), torch.sigmoid(self.zero(h))


def _samples(n: int, seed: int) -> dict[str, np.ndarray]:
    r = np.random.default_rng(seed)
    return {"phi": r.uniform(-1, 1, (n, 4)).astype(np.float32), "state": r.uniform(0, 1, (n, 3)).astype(np.float32)}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> dict:
    d = tmp_path_factory.mktemp("step17")
    torch.manual_seed(0)
    m = TinyCell().eval()
    fp32 = d / "tiny_fp32.onnx"
    export_step_model(m, {"phi": torch.zeros(1, 4), "state": torch.zeros(1, 3)}, fp32, output_names=["y", "z"],
                      check_samples=_samples(64, 1))
    pre = preprocess_fp32(fp32, d / "tiny_fp32_pre.onnx").path
    calib = _samples(256, 2)
    ov = {"phi": [{"rmin": -1.0, "rmax": 1.0}]}
    q8 = quantize_qdq_a16(pre, calib, d / "tiny_a16w8.onnx", "a16w8", tensor_quant_overrides=ov)
    q16 = quantize_qdq_a16(pre, calib, d / "tiny_a16w16.onnx", "a16w16", tensor_quant_overrides=ov)
    return {"dir": d, "fp32": fp32, "pre": pre, "calib": calib, "ov": ov, "q8": q8, "q16": q16}


def _rows_by_role(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["role"], []).append(r)
    return out


def _zero_points(path: Path) -> dict[str, list[np.ndarray]]:
    m = load(path)
    inits = initializers(m)
    roles = {r["node"]: r["role"] for r in qdq_table(m, zp_dtypes=A16_ZP_DTYPES)}
    out: dict[str, list[np.ndarray]] = {}
    for n in m.graph.node:
        if n.name in roles and len(n.input) > 2 and n.input[2] in inits:
            out.setdefault(roles[n.name], []).append(inits[n.input[2]])
    return out


def test_a16w16_qdq_table_int16_weights_and_activations(tiny: dict) -> None:
    q = tiny["q16"]
    assert q.qdq_problems == [] and q.settings["weight_type"] == "QInt16" and q.settings["per_channel"] is False
    rows = check_qdq_axes(q.int8_path, zp_dtypes=A16_ZP_DTYPES)            # raises on a row not ok
    by = _rows_by_role(rows)
    assert {r["zero_point_dtype"] for r in by["weight"]} == {"int16"}
    assert {r["mode"] for r in by["weight"]} == {"per-tensor"}
    assert {r["zero_point_dtype"] for r in by["activation"]} == {"int16"}
    assert {r["zero_point_dtype"] for r in by["bias"]} == {"int32"}
    zps = _zero_points(q.int8_path)
    assert all(np.all(z == 0) for z in zps["weight"]) and all(np.all(z == 0) for z in zps["bias"])
    assert all(z.dtype == np.int16 for z in zps["weight"] + zps["activation"])
    # the int8 recipe's table (default zero-point dtypes) still rejects int16 -- behaviour unchanged
    assert any("zero-point dtype int16" in r["status"] for r in qdq_table(q.int8_path))
    with pytest.raises(AssertionError):
        check_qdq_axes(q.int8_path)
    # opset 21 standard ops only, weights use their full int16 range, the all-zero row is reported as such
    assert [(o.domain, o.version) for o in load(q.int8_path).opset_import] == [("", 21)]
    use = weight_range_use(q.int8_path)
    assert {u["dtype"] for u in use} == {"int16"} and not any(u["widened"] for u in use)
    assert [u["all_zero"] for u in use].count(True) == 1


def test_a16w8_still_int8_weights_and_a16w16_closer(tiny: dict) -> None:
    q8 = tiny["q8"]
    assert q8.qdq_problems == [] and q8.settings["weight_type"] == "QInt8" and q8.settings["per_channel"] is True
    by = _rows_by_role(qdq_table(q8.int8_path, zp_dtypes=A16_ZP_DTYPES))
    assert {r["zero_point_dtype"] for r in by["weight"]} == {"int8"}
    assert "per-channel" in {r["mode"] for r in by["weight"]}
    assert {r["zero_point_dtype"] for r in by["activation"]} == {"int16"}
    ev = tiny["calib"]                                     # inside the calibrated ranges: no clipping in either build
    ref = run_samples(make_session(tiny["fp32"]), ev)
    e8 = max(float(np.abs(run_samples(make_session(q8.int8_path), ev)[k] - ref[k]).max()) for k in ref)
    e16 = max(float(np.abs(run_samples(make_session(tiny["q16"].int8_path), ev)[k] - ref[k]).max()) for k in ref)
    assert e16 < e8 / 4 and e16 < 1e-3


def test_a16_stateful_replay_finite(tiny: dict) -> None:
    T = 400
    phi = (0.8 * np.sin(np.linspace(0, 12, T))[:, None] * np.array([1.0, -0.5, 0.3, 0.9])).astype(np.float32)

    def upd(s, out, aux_t, t):
        return 0.9 * s + 0.1 * out["y"][0].astype(np.float64), {"y": out["y"][0].copy()}

    res = {k: stateful_replay(p, phi, np.zeros(3), upd, state_name="state").records["y"]
           for k, p in (("fp32", tiny["fp32"]), ("a16w8", tiny["q8"].int8_path), ("a16w16", tiny["q16"].int8_path))}
    assert all(np.isfinite(v).all() and v.shape == (T, 3) for v in res.values())
    assert np.abs(res["a16w16"] - res["fp32"]).max() < 1e-3
    assert np.abs(res["a16w16"] - res["fp32"]).max() < np.abs(res["a16w8"] - res["fp32"]).max()


def test_a16w8_equals_step7b_quantize_a16(tiny: dict) -> None:
    """The a16w8 build is the step-7b recipe byte for byte (07_export_sfan.quantize_a16 on the same inputs)."""
    s07 = _load("step07_export_under_test", "07_export_sfan.py")
    out = tiny["dir"] / "tiny_a16w8_7b.onnx"
    s07.quantize_a16(tiny["pre"], tiny["calib"], out, (), tiny["ov"])
    assert md5(out) == md5(tiny["q8"].int8_path)


def test_a16_rejects_unknown_build_and_override(tiny: dict) -> None:
    with pytest.raises(ValueError, match="weights must be one of"):
        quantize_qdq_a16(tiny["pre"], tiny["calib"], tiny["dir"] / "x.onnx", "a8w4")
    with pytest.raises(ValueError, match="unknown tensors"):
        quantize_qdq_a16(tiny["pre"], tiny["calib"], tiny["dir"] / "x.onnx", "a16w16",
                         tensor_quant_overrides={"nope": [{"rmin": 0.0, "rmax": 1.0}]})


def test_a16w8_real_cell_equals_7b_file(tmp_path: Path) -> None:
    """On the real step-7b inputs (seed 0): byte-identical to models/export/.../sfan_v3d_s0_a16_full_minmax.onnx."""
    d = REPO_ROOT / "models" / "export" / "sfan_v3d_s0"
    pre, f7 = d / "sfan_v3d_s0_int8_full_int8_minmax_fp32_pre.onnx", d / "sfan_v3d_s0_a16_full_minmax.onnx"
    if not (pre.exists() and f7.exists() and (d / "calib.npz").exists()):
        pytest.skip("step-7b export files not present")
    z = np.load(d / "calib.npz")
    ov = json.loads((d / "quant.json").read_text(encoding="utf-8"))["overrides"]
    q = quantize_qdq_a16(pre, {k: z[k] for k in ("phi", "state_tokens")}, tmp_path / "a16w8.onnx", "a16w8",
                         tensor_quant_overrides=ov)
    assert md5(q.int8_path) == md5(f7)


# ------------------------------------------------------------------------------------------------
# the ladder script
# ------------------------------------------------------------------------------------------------
def test_constants_equal_step7b_script() -> None:
    s07, s17 = _load("step07_export_under_test", "07_export_sfan.py"), ladder_script()
    assert s17.DENSE_RUN == s07.DENSE_RUN and s17.GATE_IDS == s07.GATE_IDS and s17.INITS == s07.INITS
    assert s17.TS == s07.TS


def _sm(dl: float, dy: float, tr: float, growth: bool = True, mean: float = 0.01) -> dict:
    return {"pass": dl <= 0.2 and dy <= 0.3 and tr <= 0.1, "pass_d_linf": dl <= 0.2, "pass_diff": dy <= 0.3,
            "pass_trend": tr <= 0.1, "pass_growth": growth, "pass_with_growth": dl <= 0.2 and dy <= 0.3 and growth,
            "n_rows": 14, "worst_d_linf": dl, "worst_max_abs_diff": dy, "worst_trend_k": tr,
            "worst_rows_max_abs_diff": [dy, 2 * dy, 1.5 * dy, dy], "mean_abs_diff": mean}


def fixtures(tmp: Path) -> dict[str, Path]:
    """Synthetic step-7b / 7c result JSONs and step-17 build / gate JSONs (distinctive values, so the test can see
    that the old rows are read and not recomputed)."""
    s7 = {}
    for s in (0, 1, 2):
        summ = {"int8_full_int8_minmax": _sm(0.2301 + s, 0.8701, 0.2001),
                "int8_hybrid_minmax": _sm(0.2271, 0.8941, 0.2231),
                "int8_head_float_minmax": _sm(0.0501, 0.2991 + 0.05 * s, 0.2591)}
        if s == 0:
            summ["a16_full_minmax"] = _sm(0.0881, 0.2531, 0.1073)
        # a stored verdict that the numbers alone would contradict: the old rows must be read as stored
        summ["int8_hybrid_minmax"]["pass"] = False
        s7[f"s{s}"] = {"gate": {"summary": summ},
                       "quant": {"variants": {k: {"bytes": 1000 + i} for i, k in enumerate(summ)}}}
    s7c = {"tags": {"head_float_learn": {"gate": {"summary": {"vs_orig": _sm(0.0555, 0.2884, 0.2345)}}}},
           "files": {"reports/export/qat/sfan_v3d_s0_qat_head_float_learn_int8.onnx": 11966}}
    seeds = {str(s): {"fp32": "reports/export/sfan_v3d_s0_fp32.onnx", "reexport_md5_equal_7b": True,
                      "fp32_pre_md5_equal_7b": True, "params": {"total": 1355},
                      "calibration": {"rows": 4096, "strata": {"extremes": 61, "top": 1024, "uniform": 3011}}}
             for s in (0, 1, 2)}

    def binfo(b: str, s: int) -> dict:
        return {"onnx": f"reports/export/step17/sfan_v3d_s{s}_{b.replace('-', '_')}.onnx", "bytes": 17000 + s,
                "qdq_kinds": {"activation:int16:per-tensor": 32}, "max_abs_zero_point": {"weight": 0, "activation": 9},
                "compare_eval_rows": {k: {"max_abs": 1e-4, "mean_abs": 1e-5, "cos": 1.0} for k in ("P", "g", "rho", "mu")},
                "sqnr_db": {"P": 90.0, "g": 91.0, "rho": 80.0, "mu": float("inf")},
                "weight_range_use": [{"tensor": "w", "widened": False, "all_zero": False, "min_channel_use": 1.0}],
                "weight_lsb_error_vs_fp32": {"/g": 0.5}, "qdq_problems": [], "domains": ["ai.onnx"],
                **({"md5_equal_7b_a16_full_minmax": True} if b == "a16w8" else {})}

    builds = {"a16w8": {str(s): binfo("a16w8", s) for s in (1, 2)},
              "a16w16": {str(s): binfo("a16w16", s) for s in (0, 1, 2)}, "quark-a8w8": {}, "quark-a16w16": {}}
    built = {"created": "(time of the build)", "seeds": seeds, "builds": builds, "wall_s": 60.0,
             "quark": {"status": "failed", "error": "RuntimeError: no wheel", "failures": ["quark-a8w8 s0: x"]}}
    gate = {"created": "(time of the gate)", "wall_s": 300.0,
            "fp32_reference_check": {str(s): {"max_abs_vs_stored_7b_replay": 3.8e-6} for s in (0, 1, 2)},
            "summary": {"a16w8": {"1": _sm(0.05, 0.21, 0.05), "2": _sm(0.06, 0.31, 0.04)},
                        "a16w16": {str(s): _sm(0.001, 0.004, 0.002 * (s + 1)) for s in (0, 1, 2)}},
            "rows": [{"build": "a16w16", "seed": 0, "pid": pid, "init": init, "d_linf": 0.001,
                      "max_abs_diff": 0.004 if (pid, init) == (53, "oracle") else 0.002, "trend_k": 0.001,
                      "mean_first_h": 0.0, "mean_last_h": 0.0, "pass": True}
                     for pid in (16, 20, 48, 53, 60, 58, 71) for init in ("oracle", "cold")]}
    paths = {}
    for name, obj in (("step7b", s7), ("step7c", s7c), ("build", built), ("gate", gate)):
        paths[name] = tmp / f"{name}.json"
        paths[name].write_text(json.dumps(obj), encoding="utf-8")
    paths["md"], paths["json"] = tmp / "report.md", tmp / "report.json"
    return paths


def _render(tmp: Path):
    s17 = ladder_script()
    p = fixtures(tmp)
    out = s17.stage_render(build_json=p["build"], gate_json=p["gate"], step7b_json=p["step7b"],
                           step7c_json=p["step7c"], report_md=p["md"], report_json=p["json"])
    return s17, p, out


def test_render_rows_old_read_not_recomputed(tmp_path: Path) -> None:
    s17, p, out = _render(tmp_path)
    rows = out["rows"]
    old, new = [r for r in rows if r["source"] != "17"], [r for r in rows if r["source"] == "17"]
    assert len(old) == len(s17.STEP7B_ROWS) == 11 and len(new) == 5
    full = {r["seed"]: r for r in old if r["build"] == "int8 full"}
    assert [full[s]["worst_d_linf"] for s in (0, 1, 2)] == [0.2301, 1.2301, 2.2301]       # the fixture's values
    assert full[0]["bytes"] == 1000                                                       # 7b quant.variants bytes
    hyb = [r for r in old if r["build"] == "int8 readout-hybrid"]
    assert all(r["pass"] is False for r in hyb)                                           # stored verdict kept
    qat = next(r for r in old if r["source"] == "7c")
    assert (qat["worst_max_abs_diff"], qat["bytes"]) == (0.2884, 11966) and qat["verdict"] == "fail (trend)"
    a16_0 = next(r for r in old if r["build"] == "a16w8")
    assert a16_0["seed"] == 0 and a16_0["verdict"] == "fail (trend)"
    assert {(r["build"], r["seed"]) for r in new} == {("a16w8", 1), ("a16w8", 2), ("a16w16", 0), ("a16w16", 1),
                                                      ("a16w16", 2)}
    assert out["params"] == {"0": 1355, "1": 1355, "2": 1355}
    md = p["md"].read_text(encoding="utf-8")
    assert "| a16w16 | onnxruntime | int16 per tensor / int16 | 0 | 17 | 0.001 | 0.004 | 0.002 |" in md
    assert "**ORT only.** failed: RuntimeError: no wheel." in md
    assert "| a16w16 | 0 | 0.002 / 0.002 | 0.002 / 0.002 | 0.002 / 0.002 | 0.004 / 0.002 |" in md
    assert out["per_profile"]["a16w16"]["0"]["53/oracle"]["max_abs_diff"] == 0.004
    assert "a16w16 passes the gate on every profile of every seed" in out["decision"]


def test_verdict_logic(tmp_path: Path) -> None:
    s17, _, out = _render(tmp_path)
    assert s17.verdict(_sm(0.1, 0.2, 0.05)) == "PASS"
    assert s17.verdict(_sm(0.3, 0.2, 0.05)) == "fail (ΔL∞)"
    assert s17.verdict(_sm(0.3, 0.4, 0.15)) == "fail (ΔL∞, ‖Δŷ‖, trend)"
    pb = out["per_build"]
    # a16w8 across seeds 0-2: 7b seed 0 (trend fail) + new seeds 1 (pass) and 2 (‖Δŷ‖ fail)
    assert pb["a16w8"]["seeds"] == ["0", "1", "2"] and pb["a16w8"]["pass"] is False
    assert pb["a16w8"]["failing"] == ["‖Δŷ‖", "trend"] and pb["a16w8"]["worst_max_abs_diff"] == 0.31
    assert pb["a16w16"]["pass"] is True and pb["a16w16"]["worst_trend_k"] == pytest.approx(0.006)
    assert pb["int8 full"]["pass"] is False and pb["int8 full"]["worst_d_linf"] == 2.2301
    # one failing seed fails the build
    one = {"0": _sm(0.01, 0.01, 0.01), "1": _sm(0.01, 0.01, 0.2)}
    assert s17.build_verdict(one)["pass"] is False and s17.build_verdict(one)["failing"] == ["trend"]


def test_render_refuses_to_overwrite(tmp_path: Path) -> None:
    s17, p, _ = _render(tmp_path)
    before = p["json"].read_bytes()
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        s17.stage_render(build_json=p["build"], gate_json=p["gate"], step7b_json=p["step7b"],
                         step7c_json=p["step7c"], report_md=p["md"], report_json=p["json"])
    assert p["json"].read_bytes() == before


def test_render_decision_on_a_fail(tmp_path: Path) -> None:
    s17 = ladder_script()
    p = fixtures(tmp_path)
    g = json.loads(p["gate"].read_text(encoding="utf-8"))
    g["summary"]["a16w16"]["1"] = _sm(0.01, 0.35, 0.02)
    p["gate"].write_text(json.dumps(g), encoding="utf-8")
    out = s17.stage_render(build_json=p["build"], gate_json=p["gate"], step7b_json=p["step7b"],
                           step7c_json=p["step7c"], report_md=p["md"], report_json=p["json"])
    assert out["decision"].startswith("a16w16 fails the gate (‖Δŷ‖): the ladder closes")


def test_summarize_on_synthetic_rows() -> None:
    from thermal.export.sfan_export import gate_metrics

    s17 = ladder_script()
    t = np.arange(7200)
    meas = 60 + np.sin(t / 500.0)
    rows = []
    for pid, (off, slope) in enumerate(((0.01, 0.0), (0.0, 0.15 / 7200), (0.02, 0.0))):
        ref = meas + 0.5
        g = gate_metrics(meas, np.stack([ref] * 4, 1), np.stack([ref + off + slope * t] * 4, 1))
        rows.append({"pid": pid, "init": "cold", **g})
    sm = s17.summarize(rows)
    assert sm["n_rows"] == 3 and sm["pass_d_linf"] and sm["pass_diff"]
    assert sm["pass_trend"] is False and sm["worst_profile"] == "1/cold" and s17.verdict(sm) == "fail (trend)"


def test_gate_refuses_when_read_exists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s17 = ladder_script()
    b, g = tmp_path / "build.json", tmp_path / "gate.json"
    b.write_text(json.dumps({"builds": {}}), encoding="utf-8")
    g.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(s17, "BUILD_JSON", b)
    monkeypatch.setattr(s17, "GATE_JSON", g)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        s17.stage_gate()
    assert g.read_text(encoding="utf-8") == "{}"


def test_quark_guard(tmp_path: Path) -> None:
    s17 = ladder_script()
    with pytest.raises(ValueError, match="not the project's"):
        s17.quark_guard(Path(sys.prefix) / "bin" / "python")
    fake = tmp_path / "bin" / "python"
    fake.parent.mkdir()
    fake.write_text("")
    with pytest.raises(ValueError, match="not the interpreter of a virtual environment"):
        s17.quark_guard(fake)
    (tmp_path / "pyvenv.cfg").write_text("home = /usr/bin\n")
    s17.quark_guard(fake)                                                     # a separate venv outside the repo: ok
    with pytest.raises(FileNotFoundError):
        s17.quark_guard(tmp_path / "nope" / "bin" / "python")
    assert set(s17.QUARK_CONFIGS) == {b for b, v in s17.BUILDS.items() if v["engine"] == "amd-quark"}
    assert importlib.util.find_spec("quark") is None              # never installed into the project's environment
    assert "quark" not in sys.modules
