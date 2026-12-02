"""Step 19: the xorshift32 dither stream, the dithered fake-quant cell and the dev bench's loader guard.

Random seeded sfan_v3d models (no git-ignored runs needed); the checks against the real step-7b int8 files and the
dev rows skip when those git-ignored outputs are missing."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from thermal.export import dither as D
from thermal.export import qat
from thermal.models.sfan import SFAN, SFANConfig

REPO = Path(__file__).resolve().parents[1]
V3D = REPO / "configs" / "model" / "sfan_v3d.yaml"
SCRIPT = REPO / "scripts" / "19_int8_dither.py"
QP: dict[str, tuple[float, int]] = {
    "phi": (2 / 255, 0), "state_tokens": (0.035, 23), "loss_fc1": (0.021, 42), "loss_tanh": (0.0076, 3),
    "loss_fc2": (0.041, -1), "P": (1 / 256, -128), "sched_lin": (0.028, 40), "g": (0.0078, 1),
    "head_fc_phi": (0.012, 32), "head_fc_tok": (0.033, -8), "head_add": (0.039, -10), "head_tanh": (0.0078, -1),
    "head_out_rho": (0.014, -9), "rho": (0.0074, -2), "head_out_mu": (0.02, 0), "mu": (1 / 510, -128),
}


def _model(seed: int = 0) -> SFAN:
    torch.manual_seed(seed)
    m = SFAN(SFANConfig.from_yaml(V3D))
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.startswith("net."):
                p.add_(0.3 * torch.randn(p.shape, generator=gen))
    return m.eval()


def _samples(n: int = 64, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {"phi": rng.uniform(-1, 1, (n, 14)).astype(np.float32),
            "state_tokens": rng.uniform(-0.5, 1, (n, 56)).astype(np.float32)}


def _script():
    spec = importlib.util.spec_from_file_location("step19_int8_dither", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------
# generator
# ------------------------------------------------------------------------------------------------
def test_xorshift32_reference_values() -> None:
    # Marsaglia's xorshift32 (13, 17, 5) from state 1: first outputs
    out, last = D.xorshift32_sequential(1, 3)
    assert out.tolist() == [270369, 67634689, 2647435461]
    assert last == 2647435461
    assert D.dither_seed(11, "oracle") == 11019 and D.dither_seed(81, "cold") == 81020
    assert D.initial_state(D.dither_seed(11, "oracle")) == D.fmix32(11019) != 0


@pytest.mark.parametrize("n", [1, 17, 4095, 4096, 4097, 12_345, 100_003])
def test_block_generator_equals_sequential_loop(n: int) -> None:
    s = D.initial_state(D.dither_seed(65, "cold"))
    a, sa = D.xorshift32_sequential(s, n)
    b, sb = D.xorshift32_block(s, n)
    assert b.dtype == np.uint32 and np.array_equal(a, b) and sa == sb


@pytest.mark.parametrize("n", [5, 4096, 20_011])
def test_numpy_and_torch_streams_identical(n: int) -> None:
    a = D.DitherStream(D.dither_seed(12, 0))
    t = D.TorchDitherStream(D.dither_seed(12, 0))
    ua, ut = a.uniform(n), t.uniform(n)
    assert ut.dtype == torch.float32 and np.array_equal(ua, ut.numpy())
    assert a.state == t.state
    assert np.array_equal(a.block(7, 13), t.block(7, 13).numpy())


def test_stream_deterministic_and_continuous() -> None:
    x = D.DitherStream(42)
    parts = np.concatenate([x.u32(3), x.u32(5000), x.u32(1)])
    y = D.DitherStream(42).u32(5004)
    assert np.array_equal(parts, y)
    assert not np.array_equal(D.DitherStream(43).u32(100), D.DitherStream(42).u32(100))


def test_uniform_range_exact_and_mean() -> None:
    u = D.DitherStream(7).uniform(200_000)
    assert u.dtype == np.float32
    assert u.min() >= -0.5 and u.max() < 0.5
    k = (u.astype(np.float64) + 0.5) * 2 ** 24                     # exact multiples of 2^-24
    assert np.array_equal(k, np.round(k))
    assert abs(float(u.mean())) < 0.005 and abs(float(u.var()) - 1 / 12) < 0.002
    # the mapping of the extreme states
    assert D.u32_to_uniform(np.array([0, 0xFFFFFFFF], np.uint32)).tolist() == [-0.5, 0.5 - 2 ** -24]


def test_draw_layout_covers_every_point() -> None:
    cfg = _model().cfg
    lay = D.draw_layout(cfg)
    assert list(lay) == list(qat.ACT_TENSORS)
    starts = [a for a, _ in lay.values()]
    assert starts[0] == 0 and all(b > a for a, b in lay.values() if b - a)
    assert D.draws_per_step(cfg) == sum(b - a for a, b in lay.values())
    assert lay["phi"] == (0, 14) and lay["state_tokens"] == (14, 70)


# ------------------------------------------------------------------------------------------------
# dithered cell
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scope", ["full_int8", "head_float"])
def test_dither_amplitude_zero_equals_undithered_cell(scope: str) -> None:
    qm = qat.qat_model(_model(), QP, scope).eval()
    smp = _samples()
    ref = D.stepnet_batch(qm, smp)                                   # the step-7c QATStepNet cell
    e0 = D.DitherCell(qm).batch(smp)
    u = D.DitherStream(3).block(len(smp["phi"]), D.draws_per_step(qm.cfg))
    zero = D.DitherCell(qm, D.DitherConfig(dither=frozenset(qat.SCOPE_KEYS[scope]), amp_lsb=0.0)).batch(smp, u)
    one = D.DitherCell(qm, D.DitherConfig(dither=frozenset(qat.SCOPE_KEYS[scope]), amp_lsb=1.0)).batch(smp, u)
    for k in ref:
        assert np.array_equal(ref[k], e0[k]), k
        assert np.array_equal(ref[k], zero[k]), k
    assert not np.array_equal(ref["P"], one["P"])


def test_dithered_quantiser_is_unbiased_and_moves_at_most_one_code() -> None:
    qm = qat.qat_model(_model(), QP, "full_int8").eval()
    cell = D.DitherCell(qm, D.DitherConfig(dither=frozenset({"phi"})))
    s = QP["phi"][0]
    x = torch.full((1, 14), 0.3 * s + 10 * s, dtype=torch.float32)            # 0.3 LSB above a grid point
    plain = cell._fq("phi", x, None)
    blk = torch.from_numpy(D.DitherStream(9).block(20_000, cell.n_draw))
    vals = torch.stack([cell._fq("phi", x, blk[i]) for i in range(blk.shape[0])])
    codes = torch.round(vals / s)
    assert set(torch.unique(codes - torch.round(plain / s)).tolist()) <= {-1.0, 0.0, 1.0}
    assert abs(float(vals.double().mean()) - float(x[0, 0])) < 0.02 * s        # E[fq(x + u s)] = x (RPDF dither)
    assert abs(float(plain[0, 0]) - float(x[0, 0])) > 0.25 * s                 # the undithered rounding is biased


def test_software_outputs_remove_only_the_output_grid() -> None:
    qm = qat.qat_model(_model(), QP, "full_int8").eval()
    smp = _samples()
    e0 = D.DitherCell(qm).batch(smp)
    sw = D.DitherCell(qm, D.DitherConfig(sw_outputs=True)).batch(smp)
    assert sw["P"].dtype == np.float64 and sw["g"].dtype == np.float64 and sw["rho"].dtype == np.float64
    for k in ("P", "g", "rho"):
        assert np.abs(sw[k] - e0[k]).max() <= 0.5 * QP[k][0] + 1e-6, k
    assert np.array_equal(sw["mu"], e0["mu"])


def test_sixteen_bit_weights_and_token_split() -> None:
    qm = qat.qat_model(_model(), QP, "full_int8").eval()
    smp = _samples()
    e0 = D.DitherCell(qm).batch(smp)
    w16 = D.DitherCell(qm, D.DitherConfig(w_bits=16))
    assert torch.equal(w16.b1, D.DitherCell(qm).b1)                           # int8-cell biases kept
    assert float((w16.W1 - qm.net.loss.fc1.weight).abs().max()) < float(qm.net.loss.fc1.weight.abs().max()) / 32767
    split = (D.token_qparams(0.0, 1.0), D.token_qparams(-0.5, 0.0))
    assert split[0] == (pytest.approx(1 / 255), -128)
    ts = D.DitherCell(qm, D.DitherConfig(token_split=split)).batch(smp)
    assert np.array_equal(ts["P"], e0["P"]) and np.array_equal(ts["g"], e0["g"])   # tokens feed only the head
    with pytest.raises(ValueError):
        D.DitherCell(qat.qat_model(_model(), QP, "head_float"), D.DitherConfig(token_split=split))
    with pytest.raises(ValueError):
        D.DitherCell(qat.qat_model(_model(), QP, "head_float"), D.DitherConfig(dither=frozenset({"state_tokens"})))


# ------------------------------------------------------------------------------------------------
# bench script: guard, arms
# ------------------------------------------------------------------------------------------------
def test_guard_refuses_every_gate_profile() -> None:
    s = _script()
    assert s.GATE_IDS == frozenset({16, 20, 48, 53, 60, 58, 71})
    assert s.DEV_IDS == (11, 12, 51, 61, 65, 72, 81) and not set(s.DEV_IDS) & s.GATE_IDS
    for pid in s.GATE_IDS:
        with pytest.raises(s.GateProfileError):
            s.assert_not_gate(pid)
        with pytest.raises(s.GateProfileError):
            s.assert_not_gate(np.int64(pid))
    for pid in s.DEV_IDS:
        assert s.assert_not_gate(pid) == pid


def test_data_loader_refuses_gate_profiles_before_reading() -> None:
    s = _script()
    try:
        data = s.Data()
    except (FileNotFoundError, KeyError, RuntimeError) as exc:      # processed cache not present on this machine
        pytest.skip(f"processed cache unavailable: {exc}")
    for pid in s.GATE_IDS:
        with pytest.raises(s.GateProfileError):
            data.inp(pid)
        with pytest.raises(s.GateProfileError):
            data.raw(pid)
    assert len(data.pool_ids) == 55 and not set(data.pool_ids) & (s.GATE_IDS | set(s.DEV_IDS))


def test_arm_configs() -> None:
    s = _script()
    split = {"loss_qparams": (1 / 255, -128), "boundary_qparams": (0.0347, 23)}
    assert s.arms_for("head_float", s.ARMS) == [a for a in s.ARMS if a != "E2"]
    e0 = s.arm_config("E0", "full_int8", split)
    assert not e0.dither and not e0.sw_outputs and e0.token_split is None and e0.w_bits == 8
    e2 = s.arm_config("E2", "full_int8", split)
    assert e2.dither == {"phi", "state_tokens"} and e2.token_split is not None
    e5h = s.arm_config("E5", "head_float", split)
    assert e5h.dither == {"phi", "loss_fc1", "loss_fc2", "sched_lin"} and e5h.sw_outputs and e5h.w_bits == 16
    e6 = s.arm_config("E6", "full_int8", split)
    assert e6.dither == set(qat.SCOPE_KEYS["full_int8"]) - {"P", "g", "rho"}
    assert s.arm_config("E4a2", "full_int8", split).amp_lsb == 2.0
    assert s.levers_label("E3", "head_float") == "L1+L3"


# ------------------------------------------------------------------------------------------------
# real files (skip when the git-ignored runs / exports are missing)
# ------------------------------------------------------------------------------------------------
def test_dithercell_e0_equals_step7b_int8_file_on_dev_rows() -> None:
    from thermal.export import sfan_export as se
    from thermal.export.onnx_utils import make_session, run_samples

    base_run = REPO / "reports" / "runs" / "sfan__v3-dense__C__oracle__dg-slew1__s0"
    rows = REPO / "models" / "export" / "step19" / "s0" / "dev_rows.npz"
    files = {"full_int8": REPO / "models" / "export" / "sfan_v3d_s0" / "sfan_v3d_s0_int8_full_int8_minmax.onnx",
             "head_float": REPO / "models" / "export" / "sfan_v3d_s0" / "sfan_v3d_s0_int8_head_float_minmax.onnx"}
    if not (base_run / "model.pt").exists() or not rows.exists() or not all(f.exists() for f in files.values()):
        pytest.skip("base run / step-7b int8 files / step-19 dev rows not present")
    z = np.load(rows)
    smp = {k: z[k][:128] for k in ("phi", "state_tokens")}
    base = se.load_sfan(base_run)
    for scope, f in files.items():
        qm = qat.qat_model(base, qat.scope_qparams(f, scope), scope).eval()
        ort = run_samples(make_session(f), smp)
        got = D.DitherCell(qm).batch(smp)
        for k in ("P", "g"):
            assert np.array_equal(ort[k], got[k]), (scope, k)


# ------------------------------------------------------------------------------------------------
# extension: hidden duplication (E7), float head on float phi (E8), realizable per-row widths (E5r)
# ------------------------------------------------------------------------------------------------
def _e5(**kw) -> D.DitherConfig:
    return D.DitherConfig(dither=frozenset({"phi", "loss_fc1", "loss_fc2", "sched_lin"}), sw_outputs=True, w_bits=16,
                          **kw)


def test_hidden_copies_with_identical_draws_equal_the_single_layer() -> None:
    qm = qat.qat_model(_model(), QP, "head_float").eval()
    smp = _samples(32)
    n = D.draws_per_step(qm.cfg)
    u = D.DitherStream(5).block(32, n)
    a, b = D.draw_layout(qm.cfg)["loss_fc1"]
    one = D.DitherCell(qm, _e5())
    two = D.DitherCell(qm, _e5(hidden_copies=2))
    four = D.DitherCell(qm, _e5(hidden_copies=4))
    for i in range(32):
        same = np.repeat(u[i, a:b][None], 3, axis=0)
        r1 = one.step(smp["phi"][i:i + 1], smp["state_tokens"][i:i + 1], u[i])
        r2 = two.step(smp["phi"][i:i + 1], smp["state_tokens"][i:i + 1], u[i], same[:1])
        r4 = four.step(smp["phi"][i:i + 1], smp["state_tokens"][i:i + 1], u[i], same)
        for k in r1:
            assert np.array_equal(r1[k], r2[k]) and np.array_equal(r1[k], r4[k]), k
    other = D.DitherStream(6).block(1, 3 * (b - a)).reshape(3, b - a)
    r4b = four.step(smp["phi"][:1], smp["state_tokens"][:1], u[0], other)
    assert not np.array_equal(r4b["P"], one.step(smp["phi"][:1], smp["state_tokens"][:1], u[0])["P"])
    with pytest.raises(ValueError):
        four.step(smp["phi"][:1], smp["state_tokens"][:1], u[0], None)


def test_dither_blocks_and_copy_seeds() -> None:
    qm = qat.qat_model(_model(), QP, "head_float").eval()
    cell = D.DitherCell(qm, _e5(hidden_copies=4))
    blk, extra = cell.dither_blocks(65, "cold", 50)
    assert blk.shape == (50, D.draws_per_step(qm.cfg)) and extra.shape == (50, 3, qm.cfg.loss_hidden)
    assert np.array_equal(blk, D.DitherStream(D.dither_seed(65, "cold")).block(50, blk.shape[1]))
    assert np.array_equal(extra[:, 1], D.DitherStream(D.copy_seed(65, "cold", 2)).block(50, qm.cfg.loss_hidden))
    seeds = {D.dither_seed(p, i) for p in range(1, 82) for i in (0, 1)}
    copies = {D.copy_seed(p, i, c) for p in range(1, 82) for i in (0, 1) for c in (1, 2, 3)}
    assert not seeds & copies
    assert D.DitherCell(qm, _e5()).dither_blocks(65, "cold", 5)[1] is None


def test_float_head_reads_float_phi() -> None:
    base = _model()
    qm = qat.qat_model(base, QP, "head_float").eval()
    smp = _samples(16)
    u = D.DitherStream(8).block(16, D.draws_per_step(qm.cfg))
    e5 = D.DitherCell(qm, _e5()).batch(smp, u)
    e8 = D.DitherCell(qm, _e5(head_float_phi=True)).batch(smp, u)
    assert np.array_equal(e5["P"], e8["P"]) and np.array_equal(e5["g"], e8["g"])
    assert not np.array_equal(e5["rho"], e8["rho"])
    with torch.no_grad():                                      # the head of the float model on the float inputs
        rho_f, _ = base.net.head_outputs(torch.as_tensor(smp["phi"]), torch.as_tensor(smp["state_tokens"]))
    assert np.abs(rho_f.numpy() - e8["rho"]).max() < 1e-6
    with pytest.raises(ValueError):
        D.DitherCell(qat.qat_model(base, QP, "full_int8"), D.DitherConfig(head_float_phi=True))


def test_realizable_row_widths() -> None:
    qm = qat.qat_model(_model(), QP, "head_float").eval()
    amps = D.realizable_row_amplitudes(qm, ("loss_fc1", "loss_fc2", "sched_lin"))
    for k, v in amps.items():
        w, kk, r = np.array(v["widths"]), np.array(v["k"]), np.array(v["ratio"])
        assert np.allclose(w, kk * r) or not v["in_range"]
        if v["in_range"]:
            assert np.all((w >= 1) & (w < 2)) and np.all((kk == 1) | ((kk - 1) * r < 1))
    smp = _samples(16)
    u = D.DitherStream(4).block(16, D.draws_per_step(qm.cfg))
    ones = tuple((k, tuple(1.0 for _ in amps[k]["widths"])) for k in amps)
    a = D.DitherCell(qm, _e5()).batch(smp, u)
    b = D.DitherCell(qm, _e5(amp_rows=ones)).batch(smp, u)
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    with pytest.raises(ValueError):
        D.DitherCell(qm, _e5(amp_rows=(("loss_fc1", (1.0, 1.0)),)))


def test_extension_arm_configs() -> None:
    s = _script()
    split = {"loss_qparams": (1 / 255, -128), "boundary_qparams": (0.0347, 23)}
    e5 = s.arm_config("E5", "head_float", split)
    assert s.arm_config("E7m4", "head_float", split).hidden_copies == 4
    e78 = s.arm_config("E78", "head_float", split)
    assert e78.hidden_copies == 4 and e78.head_float_phi and e78.dither == e5.dither and e78.w_bits == 16
    assert s.arms_for("full_int8", s.ARMS) == [a for a in s.BASE_ARMS]
    with pytest.raises(ValueError):
        s.arm_config("E8", "full_int8", split)
    qm = qat.qat_model(_model(), QP, "head_float").eval()
    e5r = s.arm_config("E5r", "head_float", split, qm)
    assert dict(e5r.amp_rows).keys() == {"loss_fc1", "loss_fc2", "sched_lin"}


# ------------------------------------------------------------------------------------------------
# extension 2: qparams override (E9 safe ranges), clipping counters
# ------------------------------------------------------------------------------------------------
def test_qparams_override_identity_and_bias_requantisation() -> None:
    qm = qat.qat_model(_model(), QP, "head_float").eval()
    smp = _samples(16)
    u = D.DitherStream(11).block(16, D.draws_per_step(qm.cfg))
    same = tuple((k, QP[k]) for k in ("loss_fc1", "loss_tanh", "loss_fc2", "sched_lin"))
    a = D.DitherCell(qm, _e5()).batch(smp, u)
    b = D.DitherCell(qm, _e5(qparams_override=same)).batch(smp, u)
    for k in a:
        assert np.array_equal(a[k], b[k]), k                     # overriding with the same qparams changes nothing
    c = D.DitherCell(qm, _e5(qparams_override=(("loss_tanh", (2 / 255, 0)),)))
    assert c.scale64["loss_tanh"] == pytest.approx(2 / 255) and c.zp["loss_tanh"] == 0
    s_b = np.float32(2 / 255) * qm.net.loss.fq_w2.scale.detach().numpy()
    k = c.b2.numpy() / s_b
    assert np.allclose(k, np.round(k), atol=1e-3)                # fc2 bias on the new int32 grid
    with pytest.raises(ValueError):
        D.DitherCell(qm, _e5(qparams_override=(("head_tanh", (0.01, 0)),)))


def test_clip_counters_observe_without_changing_outputs() -> None:
    qm = qat.qat_model(_model(), QP, "head_float").eval()
    smp = _samples(40)
    smp["phi"][:5] *= 3.0                                         # beyond phi's representable range on 5 rows
    u = D.DitherStream(12).block(40, D.draws_per_step(qm.cfg))
    plain = D.DitherCell(qm, _e5()).batch(smp, u)
    cell = D.DitherCell(qm, _e5())
    cell.enable_clip_stats()
    counted = cell.batch(smp, u)
    for k in plain:
        assert np.array_equal(plain[k], counted[k]), k
    c = cell.clip
    assert set(c) == {"phi", "loss_fc1", "loss_tanh", "loss_fc2", "sched_lin"}    # P, g removed by L4
    assert all(v["calls"] == 40 for v in c.values())
    assert c["phi"]["range_upper_steps"] + c["phi"]["range_lower_steps"] >= 5
    assert c["phi"]["clamp_upper_steps"] + c["phi"]["clamp_lower_steps"] >= 5
    assert c["phi"]["max_excess_upper_lsb"] > 0 or c["phi"]["max_excess_lower_lsb"] > 0
    # a value exactly representable is never counted
    cell.enable_clip_stats()
    s, z = QP["loss_tanh"]
    x = torch.tensor([[(127 - z) * s, (-128 - z) * s]], dtype=torch.float32)
    cell._fq_vec("loss_tanh", x, None)
    assert cell.clip["loss_tanh"]["clamp_upper_steps"] == 0 and cell.clip["loss_tanh"]["range_upper_steps"] == 0


def test_e9_arm_configs() -> None:
    s = _script()
    split = {"loss_qparams": (1 / 255, -128), "boundary_qparams": (0.0347, 23)}
    e9 = {"points": {k: {"qparams": [0.02, 5]} for k in ("loss_fc1", "loss_fc2", "sched_lin")}}
    e9["points"]["loss_tanh"] = {"qparams": [2 / 255, 0]}
    c9 = s.arm_config("E9", "head_float", split, None, e9)
    c98 = s.arm_config("E98", "head_float", split, None, e9)
    assert dict(c9.qparams_override)["loss_tanh"] == (2 / 255, 0) and not c9.head_float_phi
    assert c98.head_float_phi and c98.qparams_override == c9.qparams_override
    assert c9.dither == s.arm_config("E5", "head_float", split).dither and c9.w_bits == 16 and c9.sw_outputs


# ------------------------------------------------------------------------------------------------
# extension 3: E10 tanh grid (1/127, 0), hidden diagnostics
# ------------------------------------------------------------------------------------------------
def test_e10_configs_and_tanh_grid() -> None:
    s = _script()
    split = {"loss_qparams": (1 / 255, -128), "boundary_qparams": (0.0347, 23)}
    e9 = {"points": {k: {"qparams": [0.02, 5]} for k in ("loss_fc1", "loss_fc2", "sched_lin")}}
    e9["points"]["loss_tanh"] = {"qparams": [2 / 255, 0]}
    c10 = s.arm_config("E10", "head_float", split, None, e9)
    c108 = s.arm_config("E108", "head_float", split, None, e9)
    ov = dict(c10.qparams_override)
    assert ov["loss_tanh"] == s.E10_TANH_QPARAMS and ov["loss_fc1"] == (0.02, 5) and not c10.head_float_phi
    assert c108.head_float_phi and c108.qparams_override == c10.qparams_override
    qm = qat.qat_model(_model(), QP, "head_float").eval()
    cell = D.DitherCell(qm, D.DitherConfig(qparams_override=(("loss_tanh", s.E10_TANH_QPARAMS),)))
    q = cell._fq_vec("loss_tanh", torch.tensor([[1.0, -1.0, 0.9999, -0.99999]]), None)
    assert q[0, 0].item() == pytest.approx(1.0, abs=1e-6) and q[0, 1].item() == pytest.approx(-1.0, abs=1e-6)


def test_loss_hidden_matches_the_step_path() -> None:
    qm = qat.qat_model(_model(), QP, "head_float").eval()
    smp = _samples(8)
    u = D.DitherStream(13).block(8, D.draws_per_step(qm.cfg))
    cell = D.DitherCell(qm, _e5())
    for i in range(8):
        t, hq = cell.loss_hidden(torch.from_numpy(smp["phi"][i:i + 1]), torch.from_numpy(u[i]))
        z = cell._fq("loss_fc2", torch.nn.functional.linear(hq, cell.W2, cell.b2), torch.from_numpy(u[i]))
        P = cell._sw("loss_fc2", z, torch.sigmoid).numpy()
        assert np.array_equal(P, cell.step(smp["phi"][i:i + 1], smp["state_tokens"][i:i + 1], u[i])["P"])
        assert torch.equal(hq, cell._fq("loss_tanh", t, torch.from_numpy(u[i])))
