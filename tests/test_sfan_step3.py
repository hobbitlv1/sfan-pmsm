"""Step 3: candidate config sfan_v3 (tau0 re-grid, R_init / K), drift-correction state, S2 observer, S1 sensor
channel, stage-2 runner (§4.2, §20)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from thermal.data.features import PHI_NAMES, slew_limit
from thermal.data.load import REPO_ROOT
from thermal.models.sfan import SFAN, SFANConfig, SFANState, log_spaced_grid

from test_sfan import randomize_, synthetic_inputs

V3 = REPO_ROOT / "configs" / "model" / "sfan_v3.yaml"
SCHED = [PHI_NAMES.index(n) for n in ("motor_speed", "n2", "coolant")]
NON_SCHED = [i for i in range(len(PHI_NAMES)) if i not in SCHED]


def _drift_model(seed: int = 0, frac: float = 0.5, **kw) -> SFAN:
    """Randomised float64 drift model whose gain sits at ``frac`` of kappa_max (randomize_ would make kappa tiny or
    saturated at random)."""
    m = randomize_(SFAN(chunk=32, drift=True, **kw), seed=seed).double()
    with torch.no_grad():
        m.drift_net.gain.weight.mul_(0.5)
        m.drift_net.gain.bias.fill_(math.log(frac / (1 - frac)))
    return m


def _rollout(model: SFAN, phi, tc, ta, state: SFANState, sensor=None):
    ys = []
    for t in range(phi.shape[1]):
        out, state = model.step(phi[:, t], tc[:, t], ta[:, t], state,
                                sensor_t=None if sensor is None else sensor[:, t])
        ys.append(out.y)
    return torch.stack(ys, 1), state


def _sensor(y0: torch.Tensor, T: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return y0[:, 1:2] + 3.0 * torch.tanh(torch.randn(y0.shape[0], T, generator=gen, dtype=y0.dtype).cumsum(1) * 0.05)


# ------------------------------------------------------------------------------------------------
# candidate config sfan_v3
# ------------------------------------------------------------------------------------------------
def test_v3_config_regrid_and_rinit():
    cfg = SFANConfig.from_yaml(V3)
    assert cfg.J == 6 and cfg.r_max_k == 10.0 and cfg.K == 8 and not cfg.drift and not cfg.observer
    grid = np.asarray(cfg.tau0_init_s)
    assert grid[0] == pytest.approx(30.0) and grid[-1] == pytest.approx(2400.0)
    assert np.allclose(np.diff(np.log(grid)), math.log(80.0) / 7)                       # log-spaced, 8 poles
    m = SFAN(cfg)
    assert torch.allclose(m.dyn.tau0().double(), torch.tensor(grid), rtol=1e-5)
    assert cfg.r_init_eff_k == pytest.approx(2.0) and torch.all(m.dyn.R == 2.0)          # 16 K / 8
    assert m.param_counts()["total"] == 1363 and m.n_state == 73
    assert SFAN(cfg, attention=False).param_counts()["total"] == 1355                    # same-size dense readout
    # K override: grid over the same span, R_init = 16 K / K
    m4 = SFAN(cfg, K=4, tau0_init_s=None)
    assert np.allclose(m4.cfg.tau0_init_s, log_spaced_grid(30.0, 2400.0, 4)) and torch.all(m4.dyn.R == 4.0)


def test_runner_k_override_on_v3_uses_span():
    from thermal.train.sfan_runner import RunSpec, build_model

    m = build_model(RunSpec.from_variant("v3", model={"K": 2}))
    assert np.allclose(m.cfg.tau0_init_s, (30.0, 2400.0)) and torch.all(m.dyn.R == 8.0)
    assert build_model(RunSpec.from_variant("v3-dense")).cfg.attention is False


def test_default_model_unchanged_by_step3_options():
    m = SFAN()
    assert not hasattr(m, "drift_net") and not hasattr(m, "obs")
    assert m.param_counts()["total"] == 1249 and m.n_state == 55
    d = SFAN(drift=True)
    assert d.n_state_core == 46 and d.n_pending_extra == (2, 0) and d.n_state == 58
    assert d.param_counts()["drift"] == 14 * 8 + 8 + 8 + 1 + 14 + 1
    o = SFAN(observer=True)
    assert o.n_pending_extra == (0, 2) and o.n_state == 57 and o.param_counts()["observer"] == 14 + 1 + 8 * 4 + 8
    with pytest.raises(ValueError):
        SFAN(observer=True, hammerstein=False)


# ------------------------------------------------------------------------------------------------
# drift-correction state
# ------------------------------------------------------------------------------------------------
DRIFT_KW = [{}, {"drift_z_inputs": "phi_m"}, {"corrections": False}, {"delayed_injection": False},
            {"J": 6, "r_max_k": 10.0}, {"hammerstein": False}, {"attention": False},
            {"drift_gain_schedule": "init", "drift_init_tau_s": 30.0}]


@pytest.mark.parametrize("kw", DRIFT_KW)
@pytest.mark.parametrize("init", ["cold", "oracle"])
def test_drift_forward_equals_step_float64(kw, init):
    model = _drift_model(seed=31, **kw)
    phi, tc, ta, y0, mask = synthetic_inputs(2, 300, torch.float64, seed=32, lengths=[300, 187])
    out = model.forward_profiles(phi, tc, ta, mask, init=init, y0=y0, return_aux=True)
    y, fin = _rollout(model, phi, tc, ta, model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], init, y0))
    assert (out.y[0] - y[0]).abs().max().item() < 1e-8
    assert (out.y[1, :187] - y[1, :187]).abs().max().item() < 1e-8
    assert (out.final_state.flat()[0] - fin.flat()[0]).abs().max().item() < 1e-8
    _, fin1 = _rollout(model, phi[1:, :187], tc[1:, :187], ta[1:, :187],
                       model.init_state(phi[1:, 0], tc[1:, 0], ta[1:, 0], init, y0[1:]))
    assert (out.final_state.flat()[1] - fin1.flat()[0]).abs().max().item() < 1e-8        # padded lane
    if model.has_q and init == "oracle":                                                 # known state: drift off
        assert out.aux["e"].abs().max().item() == 0.0
    else:
        assert out.aux["e"].abs().max().item() > 1e-3                                   # the drift state is active
    assert (out.y[..., 1:] - (out.y_lin[..., 1:] + (out.corrections[..., model.dyn.point_rows[1:]]
                                                    if out.corrections is not None else 0))).abs().max() < 1e-10


@pytest.mark.parametrize("kw", [{}, {"corrections": False}, {"drift_z_inputs": "phi_m"},
                                {"drift_gain_schedule": "init", "drift_init_tau_s": 40.0}])
def test_drift_segments_continue_exactly(kw):
    model = _drift_model(seed=33, **kw)
    phi, tc, ta, y0, mask = synthetic_inputs(2, 260, torch.float64, seed=34)
    full = model.forward_profiles(phi, tc, ta, mask, init="cold", y0=y0)
    t1 = 101
    a = model.forward_profiles(phi[:, :t1], tc[:, :t1], ta[:, :t1], mask[:, :t1], init="cold", y0=y0)
    assert a.final_state.e is not None and a.final_state.d_prev is not None
    assert (a.final_state.q is not None) == model.has_q
    assert a.final_state.flat().shape[1] == model.n_state
    b = model.forward_profiles(phi[:, t1:], tc[:, t1:], ta[:, t1:], mask[:, t1:], init=a.final_state)
    c = model.forward_profiles(phi[:, t1:], tc[:, t1:], ta[:, t1:], mask[:, t1:], init=a.final_state.flat())
    assert (torch.cat([a.y, b.y], 1) - full.y).abs().max().item() < 1e-9
    assert (c.y - b.y).abs().max().item() < 1e-12
    st = model.state_from_flat(a.final_state.flat())
    assert torch.equal(st.flat(), a.final_state.flat())


def test_drift_equation_and_bounds():
    """e_t = lambda (1 - kappa_t-1) e_t-1 + kappa_t-1 (z_t-1 - m_t-1); kappa <= kappa_max; |z - T_c| < Z_max;
    a fresh drift net starts at kappa = 0.1 kappa_max and z = T_c."""
    model = _drift_model(seed=35, drift_tau_obs_min_s=300.0)
    phi, tc, ta, y0, mask = synthetic_inputs(1, 120, torch.float64, seed=36)
    out = model.forward_profiles(phi, tc, ta, mask, init="cold", return_aux=True)
    m, z, k, e = (out.aux[n][0] for n in ("m_pm", "z", "kappa", "e"))
    lam = math.exp(-0.5 / 3600.0)
    assert e[0].item() == pytest.approx((k[0] * (z[0] - m[0])).item(), abs=1e-12)        # first step: present input
    ref = lam * (1 - k[:-1]) * e[:-1] + k[:-1] * (z[:-1] - m[:-1])
    assert (e[1:] - ref).abs().max().item() < 1e-12
    assert (out.y[0, :, 0] - (m + e)).abs().max().item() < 1e-12
    assert k.max().item() <= 0.5 / 300.0 and k.min().item() > 0
    assert ((z - tc[0]).abs() < 60.0).all()
    fresh = SFAN(drift=True).double()
    zf, kf = fresh.drift_net(phi[0], tc[0], m)
    assert torch.allclose(kf, torch.full_like(kf, 0.1 * 0.5 / 600.0), rtol=1e-9)
    assert torch.allclose(zf, tc[0], atol=1e-12)


@pytest.mark.parametrize("corrections", [False, True])
def test_drift_strict_properness(corrections):
    """Constant poles: y_t is bit-identical when phi_t, T_c,t, T_a,t are perturbed (the drift gain and the
    pseudo-measurement of t act at t + 1); schedule on: every non-schedule channel and T_a,t."""
    t = 70
    model = _drift_model(seed=37, schedule=False, corrections=corrections)
    phi, tc, ta, y0, mask = synthetic_inputs(2, 120, torch.float64, seed=38)
    ref = model.forward_profiles(phi, tc, ta, mask, init="oracle", y0=y0).y
    phi2, tc2, ta2 = phi.clone(), tc.clone(), ta.clone()
    phi2[:, t] += 0.3
    tc2[:, t] += 4.0
    ta2[:, t] -= 3.0
    out = model.forward_profiles(phi2, tc2, ta2, mask, init="oracle", y0=y0).y
    assert (out[:, :t + 1] - ref[:, :t + 1]).abs().max().item() == 0.0
    assert (out[:, t + 1, 0] - ref[:, t + 1, 0]).abs().min().item() > 1e-8
    model = _drift_model(seed=39, corrections=corrections)
    ref = model.forward_profiles(phi, tc, ta, mask, init="cold").y
    phi3, ta3 = phi.clone(), ta.clone()
    phi3[:, t, NON_SCHED] += 0.3
    ta3[:, t] += 5.0
    out = model.forward_profiles(phi3, tc, ta3, mask, init="cold").y
    assert (out[:, :t + 1] - ref[:, :t + 1]).abs().max().item() == 0.0
    assert (out[:, t + 1] - ref[:, t + 1]).abs().max().item() > 1e-8


def _base_twin(model: SFAN) -> SFAN:
    """The same weights without the drift state / observer."""
    from dataclasses import replace as dc_replace

    twin = SFAN(dc_replace(model.cfg, drift=False, observer=False)).to(next(model.parameters()).dtype)
    twin.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith(("drift_net.", "obs."))})
    return twin


@pytest.mark.parametrize("kw", [{}, {"corrections": False}, {"delayed_injection": False},
                                {"drift_gain_schedule": "init", "drift_init_tau_s": 600.0}])
def test_drift_hold_forecast_and_headroom(kw):
    """Open-loop hold forecast: pm = base forecast + lambda^N e_t; stators unchanged; chained holds compose;
    headroom reproduces T_lim with the leaking drift state."""
    model = _drift_model(seed=41, **kw)
    twin = _base_twin(model)
    phi, tc, ta, y0, mask = synthetic_inputs(2, 150, torch.float64, seed=42)
    st = model.forward_profiles(phi, tc, ta, mask, init="cold").final_state
    assert st.e.abs().min().item() > 1e-3
    base_st = SFANState(st.s, st.b, st.c, st.u_prev, st.c_prev)
    lam = math.exp(model.log_lambda)
    assert lam == pytest.approx(math.exp(-0.5 / (600.0 if model.has_q else 3600.0)))
    p, c, a = phi[:, -1], tc[:, -1], ta[:, -1]
    for n in (1, 7, 500, 20000):
        f = model.forecast_hold(st, p, c, a, n)
        g = twin.forecast_hold(base_st, p, c, a, n)
        assert (f.y[:, 0] - g.y[:, 0] - lam ** n * st.e).abs().max().item() < 1e-10
        assert (f.y[:, 1:] - g.y[:, 1:]).abs().max().item() < 1e-10
        hs = model.hold_state(st, p, c, a, n)
        assert torch.allclose(hs.e, lam ** n * st.e) and torch.equal(hs.d_prev, torch.zeros_like(hs.d_prev))
        if model.has_q:
            assert torch.allclose(hs.q, lam ** n * st.q)
    s1 = model.hold_state(model.hold_state(st, p, c, a, 40), p, c, a, 60)
    s2 = model.hold_state(st, p, c, a, 100)
    assert (s1.e - s2.e).abs().max().item() < 1e-12
    hr = model.headroom(st, p, c, a, 400, t_lim=95.0)
    yN = model.forecast_hold(st, p, c, a, 400, p1_scale=hr.rho2).y[:, 0]
    assert (yN - 95.0).abs().max().item() < 1e-8


def test_fill_pending_equivalence():
    model = randomize_(SFAN(chunk=32, J=6), seed=43).double()
    phi, tc, ta, y0, mask = synthetic_inputs(2, 90, torch.float64, seed=44)
    st = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "cold")
    st2 = model.fill_pending(st, phi[:, 0], tc[:, 0], ta[:, 0])
    assert st.u_prev is None and st2.u_prev is not None and st2.c_prev is not None
    a = model.forward_profiles(phi, tc, ta, mask, init=st).y
    b = model.forward_profiles(phi, tc, ta, mask, init=st2).y
    assert (a - b).abs().max().item() < 1e-12


# ------------------------------------------------------------------------------------------------
# S2 observer
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [{}, {"drift": True}, {"corrections": False}, {"J": 6}])
def test_observer_forward_equals_step_and_zero_gain_base(kw):
    model = randomize_(SFAN(chunk=32, observer=True, **kw), seed=45).double()
    phi, tc, ta, y0, mask = synthetic_inputs(2, 200, torch.float64, seed=46, lengths=[200, 141])
    sensor = _sensor(y0, 200, seed=47)
    out = model.forward_profiles(phi, tc, ta, mask, init="oracle", y0=y0, sensor=sensor)
    y, fin = _rollout(model, phi, tc, ta, model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle", y0), sensor)
    assert (out.y[0] - y[0]).abs().max().item() < 1e-10
    assert (out.y[1, :141] - y[1, :141]).abs().max().item() < 1e-10
    assert out.final_state.flat().shape[1] == model.n_state
    # padded lane: the final state is the state at its last valid step
    y1, fin1 = _rollout(model, phi[1:, :141], tc[1:, :141], ta[1:, :141],
                        model.init_state(phi[1:, 0], tc[1:, 0], ta[1:, 0], "oracle", y0[1:]), sensor[1:, :141])
    assert (out.final_state.flat()[1] - fin1.flat()[0]).abs().max().item() < 1e-10
    # zero observer gain == the base model's parallel scan (drift models: the base incl. its drift state)
    with torch.no_grad():
        model.obs.nu_s.zero_()
        model.obs.nu_b.zero_()
    from dataclasses import replace as dc_replace

    twin = SFAN(dc_replace(model.cfg, observer=False)).double()
    twin.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("obs.")})
    a = model.forward_profiles(phi, tc, ta, mask, init="cold", sensor=sensor).y
    b = twin.forward_profiles(phi, tc, ta, mask, init="cold").y
    assert (a[0] - b[0]).abs().max().item() < 1e-8 and (a[1, :141] - b[1, :141]).abs().max().item() < 1e-8


def test_observer_strict_properness_and_nudge():
    """y_t does not depend on the sensor at t (delayed form) nor on the non-schedule channels of phi_t; the first
    step has no nudge; the nudge equals g_t-1 * innovation_t-1 * l on the boundary states."""
    model = randomize_(SFAN(chunk=32, observer=True), seed=48).double()
    phi, tc, ta, y0, mask = synthetic_inputs(1, 80, torch.float64, seed=49)
    sensor = _sensor(y0, 80, seed=50)
    t = 40
    ref = model.forward_profiles(phi, tc, ta, mask, init="cold", sensor=sensor).y
    s2 = sensor.clone()
    s2[:, t] += 7.0
    out = model.forward_profiles(phi, tc, ta, mask, init="cold", sensor=s2).y
    assert (out[:, :t + 1] - ref[:, :t + 1]).abs().max().item() == 0.0
    assert (out[:, t + 1] - ref[:, t + 1]).abs().max().item() > 1e-8
    phi2 = phi.clone()
    phi2[:, t, NON_SCHED] += 0.3
    out = model.forward_profiles(phi2, tc, ta, mask, init="cold", sensor=sensor).y
    assert (out[:, :t + 1] - ref[:, :t + 1]).abs().max().item() == 0.0
    # explicit nudge of one step
    st0 = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "cold")
    o0, st1 = model.step(phi[:, 0], tc[:, 0], ta[:, 0], st0, sensor_t=sensor[:, 0])
    assert st1.o_prev[0, 1].item() == pytest.approx((sensor[0, 0] - o0.y[0, 1]).item())
    twin = _base_twin(model)
    base1 = SFANState(st1.s, st1.b, st1.c, st1.u_prev, st1.c_prev)
    _, nb = twin.step(phi[:, 1], tc[:, 1], ta[:, 1], base1)
    _, no = model.step(phi[:, 1], tc[:, 1], ta[:, 1], st1, sensor_t=sensor[:, 1])
    l_s, l_b = model.obs.gains()
    nudge = st1.o_prev[0, 0] * st1.o_prev[0, 1]
    assert torch.allclose(no.b - nb.b, nudge * l_b[None], atol=1e-12)
    assert torch.allclose(no.s - nb.s, nudge * l_s[None], atol=1e-12)
    assert (l_b.abs() <= model.obs.l_max).all() and (l_s.abs() <= model.obs.l_max / 20.0).all()


def test_observer_hold_is_open_loop():
    model = randomize_(SFAN(chunk=32, observer=True), seed=51).double()
    twin = _base_twin(model)
    phi, tc, ta, y0, mask = synthetic_inputs(1, 60, torch.float64, seed=52)
    st = model.forward_profiles(phi, tc, ta, mask, init="cold", sensor=_sensor(y0, 60)).final_state
    base = SFANState(st.s, st.b, st.c, st.u_prev, st.c_prev)
    f = model.forecast_hold(st, phi[:, -1], tc[:, -1], ta[:, -1], 300)
    g = twin.forecast_hold(base, phi[:, -1], tc[:, -1], ta[:, -1], 300)
    assert (f.y - g.y).abs().max().item() < 1e-12
    assert torch.equal(model.hold_state(st, phi[:, -1], tc[:, -1], ta[:, -1], 5).o_prev, torch.zeros(1, 2,
                                                                                                    dtype=torch.float64))


# ------------------------------------------------------------------------------------------------
# S1 sensor channel, metrics helpers, runner
# ------------------------------------------------------------------------------------------------
def test_s1_sensor_channel_plumbing(real_profiles):
    from thermal.data.features import physical_scaling_stats
    from thermal.data.load import COLUMNS
    from thermal.train.sfan_runner import RunSpec, extra_phi_of, prepare_with_sensors

    spec = RunSpec.from_variant("v3-s1")
    extra, scale = extra_phi_of(spec)
    assert extra == ("stator_winding",) and scale == 180.0
    raw = real_profiles[16][:2000]
    inp = prepare_with_sensors(raw, 16, physical_scaling_stats(), extra, scale, 1.0)
    sw = raw[:, COLUMNS.index("stator_winding")]
    assert inp.phi.shape == (2000, 15)
    assert np.allclose(inp.phi[:, 14], slew_limit(sw, 1.0) / 180.0, atol=1e-6)
    assert 0.0 < inp.phi[:, 14].max() < 1.0
    m = SFAN(SFANConfig.from_yaml(V3), extra_phi_names=("stator_winding",))
    assert m.cfg.n_phi == 15
    out = m.forward_profiles(torch.from_numpy(inp.phi)[None], torch.from_numpy(inp.temps[:, 0])[None],
                             torch.from_numpy(inp.temps[:, 1])[None])
    assert torch.isfinite(out.y).all()


def test_recovery_time_definition():
    from thermal.train.sfan_runner import recovery_time_s

    e = np.array([10.0, 6.0, 4.0, 6.0, 3.0, 2.0, 1.0, 1.0])
    assert recovery_time_s(e, 5.0, 0.5) == 2.0                                 # last |e| >= 5 at index 3
    assert recovery_time_s(e, 2.5, 0.5) == 2.5
    assert recovery_time_s(np.zeros(5), 1.0) == 0.0 and math.isinf(recovery_time_s(np.array([0.0, 9.0]), 1.0))


def test_runner_smoke_s1_and_stage2(real_profiles, tmp_path):
    """A tiny v3 base run, then the drift and observer stage-2 fine-tunes on it: folders complete, base weights
    untouched, restart probe runs."""
    from thermal.train.sfan_runner import (RunSpec, Stage2Spec, is_done, predict_batch, restart_probe, run_sfan,
                                           run_stage2)

    base = RunSpec.from_variant("v3", epochs=1, min_epochs=0, eval_every=1, train_ids=(4, 47), eval_ids=(16, 71, 58),
                                truncate=3000, figures=False)
    run_sfan(base, runs_root=tmp_path, log=lambda m: None)
    s1 = RunSpec.from_variant("v3-s1", epochs=1, min_epochs=0, eval_every=1, train_ids=(4,), eval_ids=(16,),
                              truncate=2000, figures=False)
    res = run_sfan(s1, runs_root=tmp_path, log=lambda m: None)
    assert res["oracle"]["n_params"] == 1363 + 16 + 32                    # + phi column in loss net and queries
    ck0 = torch.load(tmp_path / base.primary_name / "model.pt", weights_only=False)
    for name in ("drift10", "s2"):
        sp = Stage2Spec(base_run=base.primary_name, name=name, epochs=1, min_epochs=0, eval_every=1,
                        train_ids=(4, 47), eval_ids=(16, 71, 58), truncate=3000, pretrain_z_steps=20,
                        window_steps=400, window_lanes=4, restarts=1)
        res = run_stage2(sp, runs_root=tmp_path, log=lambda m: None)
        rs = RunSpec.from_variant(f"v3-{name}")
        assert is_done(rs, tmp_path) and set(res) == {"oracle", "cold", "oracle-pm", "_done"}
        met = json.loads((tmp_path / rs.primary_name / "metrics.json").read_text())
        assert met["stage2"]["kind"] == ("drift" if name == "drift10" else "observer")
        ck = torch.load(tmp_path / rs.primary_name / "model.pt", weights_only=False)
        for k, v in ck0["state_dict"].items():                                 # frozen base
            assert torch.equal(ck["state_dict"][k], v), k
        lc = json.loads((tmp_path / rs.primary_name / "learned_constants.json").read_text())
        assert ("drift" in lc) == (name == "drift10") and ("observer" in lc) == (name == "s2")
        m = SFAN(SFANConfig.from_dict(ck["config"]))
        m.load_state_dict(ck["state_dict"])
        from thermal.data.features import physical_scaling_stats
        from thermal.data.packing import prepare_profile

        inp = prepare_profile(real_profiles[16][:3000], 16, physical_scaling_stats())
        assert np.isfinite(predict_batch(m, [inp], "cold")[0]).all()
        pr = restart_probe(m, inp, [100.0])
        assert pr and math.isfinite(pr[0]["linf_robust_after_burn_in"])


def test_drift_init_schedule_semantics():
    """'init' gain schedule: q = 1 after a cold start, 0 after the oracle (measured) init -- the oracle output is
    the base output exactly; under cold init the gain is kappa_t-1 * q_t-1 with q_t = r^(t+1) and leak r."""
    model = _drift_model(seed=61, drift_gain_schedule="init", drift_init_tau_s=50.0)
    twin = _base_twin(model)
    phi, tc, ta, y0, mask = synthetic_inputs(2, 140, torch.float64, seed=62)
    o = model.forward_profiles(phi, tc, ta, mask, init="oracle", y0=y0)
    assert torch.equal(o.y, twin.forward_profiles(phi, tc, ta, mask, init="oracle", y0=y0).y)
    c = model.forward_profiles(phi, tc, ta, mask, init="cold", return_aux=True)
    r = math.exp(-0.5 / 50.0)
    m, z, k, e = (c.aux[n][0] for n in ("m_pm", "z", "kappa", "e"))
    g = k[:-1] * r ** torch.arange(1, 140, dtype=torch.float64)
    assert (e[1:] - (r * (1 - g) * e[:-1] + g * (z[:-1] - m[:-1]))).abs().max().item() < 1e-12
    assert c.final_state.q[0].item() == pytest.approx(r ** 140)
    st = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], SFANState(c.final_state.s, c.final_state.b, c.final_state.c))
    assert torch.equal(st.q, torch.zeros(2, dtype=torch.float64))                       # a running state is known
    assert model.n_state == SFAN(drift=True).n_state + 1


def test_drift_masked_phi_hides_channels():
    model = _drift_model(seed=63, drift_masked_phi=("psi_q", "psi_d"))
    phi, tc, ta, y0, mask = synthetic_inputs(1, 50, torch.float64, seed=64)
    m = tc[0] + 3.0
    z0, k0 = model.drift_net(phi[0], tc[0], m)
    phi2 = phi.clone()
    phi2[..., [PHI_NAMES.index("psi_q"), PHI_NAMES.index("psi_d")]] += 0.5
    z1, k1 = model.drift_net(phi2[0], tc[0], m)
    assert torch.equal(z0, z1) and torch.equal(k0, k1)
    with pytest.raises(ValueError):
        SFANConfig(drift=True, drift_masked_phi=("nope",))
    assert not hasattr(SFAN(drift=True).drift_net, "in_mask") or SFAN(drift=True).drift_net.in_mask is None


def test_recommended_config_v3d_is_v3_with_dense_readout():
    from dataclasses import replace as dc_replace

    v3d = SFANConfig.from_yaml(REPO_ROOT / "configs" / "model" / "sfan_v3d.yaml")
    assert v3d == dc_replace(SFANConfig.from_yaml(V3), attention=False)
    assert SFAN(v3d).param_counts()["total"] == 1355
    v3dd = SFANConfig.from_yaml(REPO_ROOT / "configs" / "model" / "sfan_v3d_drift.yaml")
    assert v3dd == dc_replace(v3d, drift=True, drift_tau_obs_min_s=300.0, drift_gain_schedule="init")
    m = SFAN(v3dd)
    assert m.param_counts()["total"] == 1355 + 144 and m.n_state == 73 + 4 and m.has_q
