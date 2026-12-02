"""Step 10 (version A-fb): temperature-dependent losses -- non-negative copper residues (rpos), the
temperature coefficient of the anchored copper channel (fb-copper) and the delayed predicted temperatures as extra
inputs of the learned loss net (fb-all); scan vs step loop with self-feedback; loop gain; default unchanged."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from thermal.data.load import REPO_ROOT
from thermal.data.packing import ProfileInputs
from thermal.models.sfan import FEEDBACK_ROWS, SFAN, SFANConfig

from _golden import assert_golden
from test_sfan import randomize_, synthetic_inputs

V3D = REPO_ROOT / "configs" / "model" / "sfan_v3d.yaml"
GOLDEN = Path(__file__).parent / "data" / "step10_golden_default.npz"
GOLDEN_PLATFORM = "darwin-arm64" if torch.__version__.startswith("2.10.") else "darwin-arm64-torch2.10"

#: Configurations whose forward must stay bit-identical to the pre-step-10 code (golden file generated with the
#: committed sfan.py before the step-10 edits, ``golden_outputs()`` below, 1 thread, float64).
GOLDEN_CONFIGS: dict[str, dict] = {
    "default": {},
    "v3d": {"yaml": True},
    "drift_init": {"drift": True, "drift_gain_schedule": "init"},
    "observer": {"observer": True},
    "zoh_wiener": {"hammerstein": False, "delayed_injection": False},
}


def _golden_model(name: str) -> SFAN:
    kw = dict(GOLDEN_CONFIGS[name])
    if kw.pop("yaml", False):
        m = SFAN(SFANConfig.from_yaml(V3D), chunk=64)
    else:
        m = SFAN(chunk=64, **kw)
    return randomize_(m, seed=11).double()


@torch.no_grad()
def golden_outputs() -> dict[str, np.ndarray]:
    """Forward values of the GOLDEN_CONFIGS on a fixed synthetic batch (scan cold / oracle-lsq, final state, a step
    loop, a closed-form hold forecast, the headroom), plus parameter names, counts and state widths."""
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _golden_outputs()
    finally:
        torch.set_num_threads(n_threads)


def _golden_outputs() -> dict[str, np.ndarray]:
    phi, tc, ta, y0, mask = synthetic_inputs(3, 300, torch.float64, seed=12, lengths=[300, 251, 160])
    sens = y0[:, 1:2] + 2.0 * torch.sin(torch.arange(300, dtype=torch.float64)[None, :] / 50.0)
    out: dict[str, np.ndarray] = {}
    for name in GOLDEN_CONFIGS:
        m = _golden_model(name)
        kw = {"sensor": sens} if m.cfg.observer else {}
        for init in ("cold", "oracle-lsq"):
            o = m.forward_profiles(phi, tc, ta, mask, init=init, y0=y0, **kw)
            out[f"{name}/{init}/y"] = o.y.numpy()
            out[f"{name}/{init}/final"] = o.final_state.flat().numpy()
        st = m.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle-lsq", y0)
        ys = []
        for t in range(40):
            o1, st = m.step(phi[:, t], tc[:, t], ta[:, t], st, sensor_t=sens[:, t] if m.cfg.observer else None)
            ys.append(o1.y)
        out[f"{name}/step/y"] = torch.stack(ys, 1).numpy()
        out[f"{name}/step/final"] = st.flat().numpy()
        if m.cfg.hammerstein:
            fh = m.forecast_hold(st, phi[:, 40], tc[:, 40], ta[:, 40], 120)
            out[f"{name}/hold/y"] = fh.y.numpy()
        if m.cfg.hammerstein and m.cfg.anchored_copper and not m.cfg.observer:
            hr = m.headroom(st, phi[:, 40], tc[:, 40], ta[:, 40], 600, 90.0)
            out[f"{name}/headroom/rho2"] = hr.rho2.numpy()
            out[f"{name}/headroom/G"] = hr.G.numpy()
        out[f"{name}/param_names"] = np.array(sorted(n for n, _ in m.named_parameters()))
        out[f"{name}/n_params"] = np.array(m.param_counts()["total"])
        out[f"{name}/n_state"] = np.array(m.n_state)
    return out


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
ARM_KW: dict[str, dict] = {
    "rpos": {"copper_residue_nonneg": True},
    "fb-copper": {"copper_residue_nonneg": True, "copper_temp_coeff": True},
    "fb-all": {"copper_residue_nonneg": True, "copper_temp_coeff": True, "feedback_inputs": True},
}


def _arm_model(arm: str, seed: int = 3, dtype=torch.float64, **kw) -> SFAN:
    """Randomised step-10 model on the v3d config; feedback weights / alpha set to non-trivial values."""
    m = randomize_(SFAN(SFANConfig.from_yaml(V3D), chunk=64, **ARM_KW[arm], **kw), seed=seed).to(dtype)
    with torch.no_grad():
        if m.cfg.copper_temp_coeff:
            m.dyn.cu_alpha_logit.fill_(0.4)                          # alpha = 0.006 sigmoid(0.4) = 0.0036 / K
        if m.cfg.feedback_inputs:
            m.net.loss.fb_v.copy_(torch.linspace(-2.0, 2.0, m.net.loss.fb_v.numel()).reshape_as(m.net.loss.fb_v))
    return m


def _inputs(B: int = 3, T: int = 400, seed: int = 4, lengths=(400, 310, 170), dtype=torch.float64):
    phi, tc, ta, y0, mask = synthetic_inputs(B, T, dtype, seed=seed, lengths=list(lengths))
    return phi, tc, ta, y0, mask


def _profile_inputs(T: int = 600, seed: int = 5, pid: int = 1) -> ProfileInputs:
    phi, tc, ta, y0, _ = synthetic_inputs(1, T, torch.float64, seed=seed)
    y = (tc[0, :, None] + torch.linspace(0.0, 30.0, T, dtype=torch.float64)[:, None] * torch.ones(1, 4)).numpy()
    y[0] = y0[0].numpy()
    return ProfileInputs(pid, phi[0].numpy().astype(np.float32), torch.stack([tc[0], ta[0]], -1).numpy().astype(
        np.float32), y.astype(np.float32))


# ------------------------------------------------------------------------------------------------
# default unchanged
# ------------------------------------------------------------------------------------------------
def test_default_forward_bit_identical_to_pre_step10_code():
    """Default configs (default, v3d, drift 'init', observer, ZOH Wiener): scan, final state, step loop, hold forecast,
    headroom, parameter names, counts and state widths are bit-identical to the committed step-9 code (on the
    recording platform; elsewhere the float arrays within 1e-11: tests/_golden.py)."""
    if not GOLDEN.exists():
        pytest.skip("golden file missing")
    ref = np.load(GOLDEN)
    new = golden_outputs()
    assert set(ref.files) == set(new)
    for k in ref.files:
        assert_golden(new[k], ref[k], "forward", GOLDEN_PLATFORM, k)


def test_default_config_has_no_step10_parts():
    for m in (SFAN(), SFAN(SFANConfig.from_yaml(V3D))):
        assert not m.cfg.feedback_on and not m.cfg.copper_residue_nonneg
        assert isinstance(m.dyn.R, torch.nn.Parameter) and "dyn.R" in dict(m.named_parameters())
        names = {n for n, _ in m.named_parameters()}
        assert not names & {"dyn.R_raw", "dyn.cu_alpha_logit", "net.loss.fb_v"}
        assert m.n_pending_fb == 0
    assert SFAN().n_state == 55 and SFAN(SFANConfig.from_yaml(V3D)).n_state == 73
    assert SFAN(SFANConfig.from_yaml(V3D)).param_counts()["total"] == 1355


def test_base_run_predictions_reproduced():
    """The finished step-3 base run (v3-dense s0) loaded with the step-10 code reproduces its stored predictions."""
    run = REPO_ROOT / "reports" / "runs" / "sfan__v3-dense__C__oracle__dg-slew1__s0"
    if not (run / "model.pt").exists():
        pytest.skip("base run folder missing")
    if not (run / "preds.npz").exists():
        pytest.skip("the stored predictions of the base run are not there (the bundled checkpoints hold no preds.npz)")
    pytest.importorskip("scipy")
    from thermal.data.features import physical_scaling_stats
    from thermal.train.fold_data import DeglitchSpec, load_fold_data
    from thermal.train.sfan_runner import predict_inputs, prepare_with_sensors

    try:
        data = load_fold_data("C", DeglitchSpec("slew", 5, 1.0))
    except FileNotFoundError:
        pytest.skip("processed data missing")
    ck = torch.load(run / "model.pt", weights_only=False)
    m = SFAN(SFANConfig.from_dict(ck["config"]))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    preds = np.load(run / "preds.npz")
    stats = physical_scaling_stats()
    for pid, split in ((20, "test"), (71, "val")):
        inp = prepare_with_sensors(data.raw[pid], pid, stats)
        yh = predict_inputs(m, inp, init="oracle-lsq")
        assert np.abs(yh - preds[f"{split}/p{pid:03d}/yhat"]).max() < 1e-3


# ------------------------------------------------------------------------------------------------
# rpos: non-negative copper residues
# ------------------------------------------------------------------------------------------------
def test_copper_residues_nonnegative_and_paired_init():
    torch.manual_seed(0)
    base = SFAN(SFANConfig.from_yaml(V3D))
    torch.manual_seed(0)
    m = SFAN(SFANConfig.from_yaml(V3D), copper_residue_nonneg=True)
    assert torch.equal(m.dyn.R, base.dyn.R)                                  # softplus(softplus^-1(2 K)) == 2 K
    sb, sm = base.state_dict(), m.state_dict()
    assert all(torch.equal(sb[k], sm[k]) for k in sb if k in sm) and set(sb) ^ set(sm) == {"dyn.R", "dyn.R_raw"}
    with torch.no_grad():
        m.dyn.R_raw.copy_(torch.linspace(-30.0, 30.0, m.dyn.R_raw.numel()).reshape_as(m.dyn.R_raw))
    R = m.dyn.R
    assert (R[..., 0] >= 0).all() and (R[..., 1:] < 0).any()                 # only the copper column is constrained
    assert torch.equal(R[..., 1:], m.dyn.R_raw[..., 1:])
    phi, tc, ta, y0, mask = _inputs(dtype=torch.float32)
    m.forward_profiles(phi, tc, ta, mask, "oracle-lsq", y0).y.sum().backward()
    assert m.dyn.R_raw.grad is not None and torch.isfinite(m.dyn.R_raw.grad).all()
    with pytest.raises(NotImplementedError):
        m.set_spine(R=torch.zeros_like(R))


def test_trainable_groups_of_step10_parameters():
    from thermal.train.sfan_runner import Trainable

    m = SFAN(SFANConfig.from_yaml(V3D), **ARM_KW["fb-all"])
    groups = {g["name"]: {id(p) for p in g["params"]} for g in Trainable(m, 3e-3, 1e-2, 1e-4).param_groups()}
    assert id(m.dyn.R_raw) in groups["fast(delta,R)"]
    assert id(m.dyn.cu_alpha_logit) in groups["phys(eta,varpi)"]
    assert id(m.net.loss.fb_v) in groups["nets"]


# ------------------------------------------------------------------------------------------------
# fb-copper: copper coefficient
# ------------------------------------------------------------------------------------------------
def test_copper_coefficient_formula_and_bounds():
    m = SFAN(SFANConfig.from_yaml(V3D), **ARM_KW["fb-copper"]).double()
    assert float(m.dyn.alpha_cu().detach()) == pytest.approx(0.0039, rel=1e-6)
    for logit in (-60.0, -5.0, 0.0, 5.0, 60.0):
        with torch.no_grad():
            m.dyn.cu_alpha_logit.fill_(logit)
        a = float(m.dyn.alpha_cu().detach())
        assert 0.0 <= a <= 0.006
    with torch.no_grad():
        m.dyn.cu_alpha_logit.fill_(0.0)                                      # alpha = 0.003 / K
    phi = torch.rand(5, 14, dtype=torch.float64)
    t_sw = torch.tensor([-100.0, -40.0, 20.0, 120.0, 400.0], dtype=torch.float64)
    fb = torch.stack([t_sw, torch.full_like(t_sw, 50.0)], -1)
    P = m.channels(phi, fb=fb)
    t_cl = t_sw.clamp(-40.0, 180.0)
    expect = phi[:, m.copper_idx] * (1.0 + 0.003 * (t_cl - 20.0))
    assert torch.allclose(P[:, 0], expect)
    assert torch.allclose(P[:, 1:], m.net.loss(phi))                         # learned channels do not see fb here
    assert (P[:, 0] >= 0).all()                                               # factor >= 1 - 0.006 * 60 = 0.64
    with pytest.raises(ValueError):
        m.channels(phi)                                                      # feedback models need fb


def test_feedback_weight_bound_fb_all():
    m = SFAN(SFANConfig.from_yaml(V3D), **ARM_KW["fb-all"]).double()
    assert torch.equal(m.net.loss.fb_weight(), torch.zeros(16, 2, dtype=torch.float64))   # starts without feedback
    with torch.no_grad():
        m.net.loss.fb_v.fill_(100.0)
    assert float(m.net.loss.fb_weight().detach().abs().max()) <= m.cfg.feedback_w_max + 1e-12
    phi = torch.rand(4, 14, dtype=torch.float64)
    fb = torch.tensor([[60.0, 50.0], [90.0, 80.0], [200.0, 300.0], [-90.0, -70.0]], dtype=torch.float64)
    P = m.channels(phi, fb=fb)
    lp = m.net.loss(phi, fb.clamp(-40.0, 180.0) / 180.0)
    assert torch.allclose(P[:, 1:], lp) and not torch.allclose(lp, m.net.loss(phi))


# ------------------------------------------------------------------------------------------------
# scan vs step loop with self-feedback
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", ["fb-copper", "fb-all"])
@pytest.mark.parametrize("init", ["cold", "oracle-lsq"])
def test_scan_equals_step_loop_with_feedback(arm, init):
    """The scan fed with the step loop's own delayed outputs reproduces the loop (fp64), and the closed-loop fixed
    point (feedback=None) converges to it."""
    m = _arm_model(arm)
    phi, tc, ta, y0, mask = _inputs()
    lens = mask.sum(1).tolist()
    loop = m.forward_step_loop(phi, tc, ta, mask, init, y0)
    fb0 = m.initial_feedback(m.init_state(phi[:, 0], tc[:, 0], ta[:, 0], init, y0))
    with torch.no_grad():
        sc = m.forward_profiles(phi, tc, ta, mask, init, y0, feedback=m.feedback_sequence(loop.y, fb0))
        cl = m.forward_closed_loop(phi, tc, ta, mask, init, y0, return_aux=True, tol_k=1e-10, max_passes=80)
    for b, n in enumerate(lens):
        assert (sc.y[b, :n] - loop.y[b, :n]).abs().max().item() < 1e-9
        assert (cl.y[b, :n] - loop.y[b, :n]).abs().max().item() < 1e-8
    assert (sc.final_state.flat() - loop.final_state.flat()).abs().max().item() < 1e-9
    hist = cl.aux["fb_resid_hist"]
    assert int(cl.aux["fb_passes"]) > 2 and hist[-1] < hist[0]
    # the default forward of a feedback model IS the closed loop
    with torch.no_grad():
        dflt = m.forward_profiles(phi, tc, ta, mask, init, y0)
    assert float(dflt.aux["fb_resid_k"]) < m.cfg.feedback_tol_k


def test_feedback_is_strictly_proper():
    """A change of the fed-back temperature at step t reaches the outputs only from step t + 1 on (pole + delay)."""
    m = _arm_model("fb-all")
    phi, tc, ta, y0, _ = _inputs(B=1, T=200, lengths=(200,))
    fb = 60.0 + torch.zeros(1, 200, 2, dtype=torch.float64)
    with torch.no_grad():
        y1 = m.forward_profiles(phi, tc, ta, None, "oracle-lsq", y0, feedback=fb).y
        fb2 = fb.clone()
        fb2[:, 100] += 25.0
        y2 = m.forward_profiles(phi, tc, ta, None, "oracle-lsq", y0, feedback=fb2).y
    d = (y2 - y1).abs().amax(-1)[0]
    assert d[:101].max().item() == 0.0 and d[101].item() > 0.0


def test_state_layout_with_feedback():
    m = _arm_model("fb-copper")
    assert m.n_state == 75 and m.n_pending_fb == 2
    phi, tc, ta, y0, mask = _inputs()
    with torch.no_grad():
        out = m.forward_profiles(phi, tc, ta, mask, "oracle-lsq", y0)
    fin = out.final_state
    assert fin.fb_prev.shape == (3, 2)
    for b, n in enumerate(mask.sum(1).tolist()):
        assert torch.allclose(fin.fb_prev[b], out.y[b, n - 1, list(FEEDBACK_ROWS)])
    back = m.state_from_flat(fin.flat())
    assert torch.equal(back.flat(), fin.flat()) and torch.equal(back.fb_prev, fin.fb_prev)
    # continuing from the final state (pending feedback) == one long loop
    st = m.init_state(phi[:1, 0], tc[:1, 0], ta[:1, 0], "oracle-lsq", y0[:1])
    full = m.forward_step_loop(phi[:1], tc[:1], ta[:1], None, st)
    half = m.forward_step_loop(phi[:1, :200], tc[:1, :200], ta[:1, :200], None, st)
    rest = m.forward_step_loop(phi[:1, 200:], tc[:1, 200:], ta[:1, 200:], None, half.final_state)
    assert torch.allclose(torch.cat([half.y, rest.y], 1), full.y, atol=1e-12)


def test_closed_forms_not_defined_for_feedback_models():
    m = _arm_model("fb-copper")
    phi, tc, ta, y0, _ = _inputs()
    st = m.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "cold")
    with pytest.raises(NotImplementedError):
        m.forecast_hold(st, phi[:, 0], tc[:, 0], ta[:, 0], 10)
    with pytest.raises(NotImplementedError):
        m.headroom(st, phi[:, 0], tc[:, 0], ta[:, 0], 10, 90.0)
    with pytest.raises(ValueError):
        SFANConfig(copper_temp_coeff=True, drift=True)


# ------------------------------------------------------------------------------------------------
# runner: teacher forcing, training pass, loop gain, two-init test
# ------------------------------------------------------------------------------------------------
def test_teacher_signal_shift_and_delay():
    from thermal.data.features import slew_limit
    from thermal.data.packing import pack
    from thermal.train.sfan_runner import teacher_feedback, teacher_signal

    a, b = _profile_inputs(T=300, pid=1), _profile_inputs(T=200, seed=6, pid=2)
    y = a.y.copy()
    y[50, 1] += 9.0                                                          # a label glitch: slew-limited
    a = ProfileInputs(1, a.phi, a.temps, y)
    sig = {1: teacher_signal(a.y), 2: teacher_signal(b.y)}
    assert np.allclose(sig[1][:, 0], slew_limit(a.y[:, 1].astype(np.float64), 1.0), atol=1e-4)
    assert np.allclose(sig[1][:, 1], slew_limit(a.y[:, 0].astype(np.float64), 1.0), atol=1e-4)
    batch = pack({1: a, 2: b}, [1, 2])
    fb = teacher_feedback(batch, sig, {1: 2.5, 2: -1.0})
    assert fb.shape == (2, 300, 2)
    assert torch.allclose(fb[0, 0], torch.from_numpy(sig[1][0] + 2.5))
    assert torch.allclose(fb[0, 1:], torch.from_numpy(sig[1][:-1] + 2.5))
    assert torch.allclose(fb[1, 1:200], torch.from_numpy(sig[2][:-1] - 1.0))
    assert torch.allclose(fb[1, 201:], torch.from_numpy(sig[2][-1] - 1.0).expand(99, 2))   # padding: last value


def test_training_pass_and_step_loop_helpers():
    from thermal.train.sfan_runner import predict_step_loop, predict_training_pass

    m = _arm_model("fb-all", dtype=torch.float32)
    inps = [_profile_inputs(T=500, pid=1), _profile_inputs(T=350, seed=7, pid=2)]
    loop = predict_step_loop(m, inps, "oracle-lsq")
    p1 = predict_training_pass(m, inps, "oracle-lsq", passes=1)
    p20 = predict_training_pass(m, inps, "oracle-lsq", passes=20)
    for p in (1, 2):
        assert np.abs(p20[p] - loop[p]).max() < 1e-3                        # converged fixed point == loop (fp32)
        assert np.abs(p1[p] - loop[p]).max() >= np.abs(p20[p] - loop[p]).max()


def test_loop_gain_toy_model():
    """fb-copper with known residues and alpha at a constant operating point: L = alpha i~_s^2 G_sw,1 exactly."""
    from thermal.train.sfan_runner import loop_gain

    m = SFAN(SFANConfig.from_yaml(V3D), **ARM_KW["fb-copper"])
    with torch.no_grad():
        m.dyn.R_raw.fill_(1.0)
        m.dyn.R_raw[1, :, 0] = torch.log(torch.expm1(torch.full((8,), 5.0)))   # R_sw,k,1 = 5 K -> G_sw,1 = 40 K
        m.dyn.cu_alpha_logit.fill_(0.0)                                          # alpha = 0.003 / K
    T, is2 = 400, 0.6
    phi = np.zeros((T, 14), np.float32)
    phi[:, m.copper_idx] = is2
    inp = ProfileInputs(9, phi, np.full((T, 2), 40.0, np.float32), np.full((T, 4), 45.0, np.float32))
    lg = loop_gain(m, [inp], init="oracle-lsq")
    expect = 0.003 * is2 * 40.0
    assert lg["max"]["L_cu"] == pytest.approx(expect, rel=1e-4)
    assert lg["max"]["rho"] == pytest.approx(expect, rel=1e-4)               # learned channels do not see fb
    assert lg["max"]["norm_inf"] == pytest.approx(expect, rel=1e-4)
    assert lg["copper_reference"]["L_cu_at_full_scale"] == pytest.approx(0.003 * 40.0, rel=1e-5)
    # fb-all: the 2 x 2 loop matrix against autograd at one operating point
    m2 = _arm_model("fb-all", dtype=torch.float32)
    lg2 = loop_gain(m2, [_profile_inputs(T=300, pid=3)], init="oracle-lsq")
    assert lg2["max"]["rho"] <= lg2["max"]["norm_inf"] + 1e-9 <= lg2["max"]["norm_inf_abs"] + 2e-9
    phi1 = torch.rand(1, 14)
    fb = torch.tensor([[70.0, 60.0]], requires_grad=True)
    P = m2.channels(phi1, fb=fb)
    J = torch.stack([torch.autograd.grad(P[0, j], fb, retain_graph=True)[0][0] for j in range(P.shape[1])])  # [J, 2]
    G = m2.dyn.R.detach().sum(1)[list(FEEDBACK_ROWS)]
    L_ad = G @ J
    eps = 0.5
    L_fd = torch.stack([(m2.channels(phi1, fb=fb.detach() + torch.tensor([eps, 0.0]))
                         - m2.channels(phi1, fb=fb.detach() - torch.tensor([eps, 0.0])))[0] / (2 * eps),
                        (m2.channels(phi1, fb=fb.detach() + torch.tensor([0.0, eps]))
                         - m2.channels(phi1, fb=fb.detach() - torch.tensor([0.0, eps])))[0] / (2 * eps)], -1)
    assert torch.allclose(G @ L_fd.detach(), L_ad, rtol=1e-2, atol=1e-5)


def test_two_init_convergence_decays():
    from thermal.train.sfan_runner import two_init_convergence

    m = SFAN(SFANConfig.from_yaml(V3D), tau0_span_s=(20.0, 120.0), tau0_init_s=None, **ARM_KW["fb-copper"])
    inp = _profile_inputs(T=4000, pid=4)
    y = inp.y.copy()
    y[0] += 15.0                                                             # warm start: lsq vs cold differ by ~15 K
    inp = ProfileInputs(4, inp.phi, inp.temps, y)
    r = two_init_convergence(m, inp)
    assert r["delta0_k"] > 5.0 and r["final_delta_k"] < 0.1
    assert np.isfinite(r["t_below_thr_s"]) and 0.0 < r["tau_fit_s"] < 600.0


def test_step10_variants_are_paired_with_the_base():
    from thermal.train.sfan_runner import STEP10_VARIANTS, RunSpec, build_model, model_config_dict
    from thermal.train.seed import seed_everything

    ref = SFANConfig.from_dict(model_config_dict(RunSpec.from_variant("v3-dense"))).to_dict()
    extra = {"copper_residue_nonneg", "copper_temp_coeff", "feedback_inputs", "copper_alpha_learn"}
    arms = {"v3d-rpos": "rpos", "v3d-fb-copper": "fb-copper", "v3d-fb-copper-fixed": "fb-copper-fixed",
            "v3d-fb-all": "fb-all"}
    assert set(STEP10_VARIANTS) == set(arms)
    for v, arm in arms.items():
        spec = RunSpec.from_variant(v)
        assert spec.epochs == 800 and spec.loss == "configs/loss/v1.yaml"
        assert spec.fb_finetune_epochs == (0 if arm == "rpos" else 100)
        d = SFANConfig.from_dict(model_config_dict(spec)).to_dict()
        diff = {k for k in d if d[k] != ref[k]}
        base_arm = "fb-copper" if arm == "fb-copper-fixed" else arm
        expected = {k for k, val in ARM_KW[base_arm].items() if val}
        if arm == "fb-copper-fixed":
            expected |= {"copper_alpha_learn"}                      # alpha fixed at copper's value (phase 2)
        assert diff == expected and diff <= extra, (v, diff)
        seed_everything(0)
        torch.manual_seed(0)
        m = build_model(spec)
        seed_everything(0)
        torch.manual_seed(0)
        b = build_model(RunSpec.from_variant("v3-dense"))
        sm, sb = m.state_dict(), b.state_dict()
        assert all(torch.equal(sm[k], sb[k]) for k in sb if k in sm)          # same initial weights as the base
        assert torch.equal(m.dyn.R, b.dyn.R)


def test_fixed_copper_coefficient_is_a_buffer_and_registered():
    """Phase-2 arm fb-copper-fixed: alpha stays at the physical 0.0039/K, is not a parameter, and the arm is registered."""
    import torch
    from thermal.models.sfan import SFAN, SFANConfig
    from thermal.train import sfan_runner as sr
    cfg = SFANConfig.from_yaml("configs/model/sfan_v3d_fb_copper_fixed.yaml")
    assert cfg.copper_temp_coeff and not cfg.copper_alpha_learn
    torch.manual_seed(0)
    m = SFAN(cfg)
    names = {n for n, _ in m.named_parameters()}
    assert "dyn.cu_alpha_logit" not in names
    assert "dyn.cu_alpha_logit" in m.state_dict()
    assert float(m.dyn.alpha_cu().detach()) == pytest.approx(0.0039, rel=1e-6)
    assert not m.dyn.cu_alpha_logit.requires_grad
    assert sr.VARIANTS["v3d-fb-copper-fixed"]["model_yaml"].endswith("sfan_v3d_fb_copper_fixed.yaml")
    learned = SFAN(SFANConfig.from_yaml("configs/model/sfan_v3d_fb_copper.yaml"))
    assert "dyn.cu_alpha_logit" in {n for n, _ in learned.named_parameters()}
