"""Step 2b: delayed-injection form (equivalence, strict properness, closed forms), 4-row query layout, the
SFAN runner (smoke run, run-folder completeness), learned constants round trip, augmentation, param groups."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from thermal.data.features import PHI_NAMES, physical_scaling_stats
from thermal.data.load import COLUMNS, TARGET_COLUMNS
from thermal.models.sfan import SFAN, SFANConfig, SFANState
from thermal.models.spen import SPEN
from thermal.train.logging import FILES

from test_sfan import randomize_, rollout, synthetic_inputs

SCHED = [PHI_NAMES.index(n) for n in ("motor_speed", "n2", "coolant")]
NON_SCHED = [i for i in range(len(PHI_NAMES)) if i not in SCHED]


def _perturb(phi, tc, ta, t: int, channels, d_temp: bool):
    phi2, tc2, ta2 = phi.clone(), tc.clone(), ta.clone()
    phi2[:, t, channels] += 0.3
    if d_temp:
        tc2[:, t] += 4.0
        ta2[:, t] -= 3.0
    return phi2, tc2, ta2


# ------------------------------------------------------------------------------------------------
# delayed injection
# ------------------------------------------------------------------------------------------------
def test_defaults_are_step2b():
    cfg = SFANConfig()
    assert cfg.delayed_injection and not cfg.pm_plus_row and cfg.oracle_rule == "lsq" and cfg.chunk == 128
    m = SFAN()
    assert m.param_counts() == {"loss_net": 291, "schedule": 32, "head": 757, "dynamics": 169, "total": 1249}
    assert m.cfg.query_names == ("pm", "sw", "st", "sy") and m.cfg.n_corr == 5
    assert m.n_state_core == 45 and m.n_pending == (5, 5) and m.n_state == 55
    assert SFAN(delayed_injection=False).n_state == 45


@pytest.mark.parametrize("kw", [{}, {"hammerstein": False}, {"corrections": False}, {"attention": False},
                                {"K": 4, "J": 2}, {"pm_plus_row": True}, {"margin_head": False}])
def test_delayed_segments_continue_exactly(kw):
    """forward over [0, T) == forward over [0, t1) then forward from its final state (pending inputs carried)."""
    model = randomize_(SFAN(chunk=32, **kw), seed=21).double()
    phi, tc, ta, y0, mask = synthetic_inputs(2, 300, torch.float64, seed=22)
    full = model.forward_profiles(phi, tc, ta, mask, init="oracle", y0=y0)
    t1 = 137
    a = model.forward_profiles(phi[:, :t1], tc[:, :t1], ta[:, :t1], mask[:, :t1], init="oracle", y0=y0)
    assert a.final_state.u_prev is not None and a.final_state.flat().shape[1] == model.n_state
    b = model.forward_profiles(phi[:, t1:], tc[:, t1:], ta[:, t1:], mask[:, t1:], init=a.final_state)
    assert (torch.cat([a.y, b.y], 1) - full.y).abs().max().item() < 1e-9
    # flat round trip of a full state
    st = SFANState.from_flat(a.final_state.flat(), model.cfg.K, model.state_width, model.n_corr_state,
                             *model.n_pending)
    assert torch.equal(st.flat(), a.final_state.flat())
    c = model.forward_profiles(phi[:, t1:], tc[:, t1:], ta[:, t1:], mask[:, t1:], init=a.final_state.flat())
    assert (c.y - b.y).abs().max().item() < 1e-12


def test_strict_properness_constant_poles_no_corrections():
    """Delayed form, constant poles, no corrections: y_t does not change when phi_t, T_c,t, T_a,t change."""
    model = randomize_(SFAN(schedule=False, corrections=False), seed=23).double()
    phi, tc, ta, y0, mask = synthetic_inputs(2, 120, torch.float64, seed=24)
    t = 60
    ref = model.forward_profiles(phi, tc, ta, mask, init="oracle", y0=y0).y
    p2 = _perturb(phi, tc, ta, t, list(range(14)), d_temp=True)
    out = model.forward_profiles(*p2, mask, init="oracle", y0=y0).y
    assert (out[:, :t + 1] - ref[:, :t + 1]).abs().max().item() == 0.0
    assert (out[:, t + 1] - ref[:, t + 1]).abs().min().item() > 1e-6          # reaches the output one step later
    # the ZOH form passes k = 1 - a of the present input to the same step
    zoh = randomize_(SFAN(schedule=False, corrections=False, delayed_injection=False), seed=23).double()
    r0 = zoh.forward_profiles(phi, tc, ta, mask, init="oracle", y0=y0).y
    r1 = zoh.forward_profiles(*p2, mask, init="oracle", y0=y0).y
    assert (r1[:, t] - r0[:, t]).abs().min().item() > 1e-6


@pytest.mark.parametrize("corrections", [False, True])
def test_strict_properness_non_schedule_channels(corrections):
    """Schedule on: perturbing every non-schedule channel of phi_t and T_a,t leaves y_t unchanged (the
    correction low-pass injects c_t one step later too)."""
    model = randomize_(SFAN(corrections=corrections), seed=25).double()
    phi, tc, ta, y0, mask = synthetic_inputs(2, 120, torch.float64, seed=26)
    t = 70
    ref = model.forward_profiles(phi, tc, ta, mask, init="oracle", y0=y0).y
    phi2, tc2, ta2 = _perturb(phi, tc, ta, t, NON_SCHED, d_temp=False)
    ta2[:, t] += 5.0
    out = model.forward_profiles(phi2, tc2, ta2, mask, init="oracle", y0=y0).y
    assert (out[:, :t + 1] - ref[:, :t + 1]).abs().max().item() == 0.0
    assert (out[:, t + 1] - ref[:, t + 1]).abs().max().item() > 1e-6


def test_schedule_is_the_only_same_step_path():
    """Schedule on, no corrections: the change of y_t after perturbing phi_t equals the spine of
    Delta a_t * (x_t-1 - u_t-1), i.e. it acts only through the pole (|Delta y| <= |Delta a| |x - u|)."""
    model = randomize_(SFAN(corrections=False), seed=27).double()
    phi, tc, ta, y0, mask = synthetic_inputs(1, 90, torch.float64, seed=28)
    t = 50
    ref = model.forward_profiles(phi, tc, ta, mask, init="cold", return_aux=True)
    phi2, tc2, ta2 = _perturb(phi, tc, ta, t, SCHED, d_temp=True)
    out = model.forward_profiles(phi2, tc2, ta2, mask, init="cold", return_aux=True)
    dy = out.y[:, t] - ref.y[:, t]
    assert dy.abs().max().item() > 1e-6
    a0, a1 = torch.exp(ref.aux["log_a"][:, t]), torch.exp(out.aux["log_a"][:, t])        # [1, K]
    s_prev, b_prev = ref.aux["P_states"][:, t - 1], ref.aux["b"][:, t - 1]
    u_prev = model.channels(phi[:, t - 1])                                              # [1, J]
    tb_prev = model.dyn.boundary(tc[:, t - 1], ta[:, t - 1])
    ds = (a1 - a0)[..., None] * (s_prev - u_prev[:, None, :])
    db = (a1 - a0) * (b_prev - tb_prev[:, None])
    pred = torch.einsum("bk,ok->bo", db, model.dyn.pi()) + torch.einsum("bkj,okj->bo", ds, model.dyn.R)
    assert (dy - pred).abs().max().item() < 1e-10


def test_spen_delayed_properness_and_equivalence():
    model = randomize_(SPEN(), seed=29).double()
    phi, tc, ta, y0, mask = synthetic_inputs(2, 150, torch.float64, seed=30, lengths=[150, 97])
    out = model.forward_profiles(phi, tc, ta, mask, init="oracle", y0=y0)
    st = model.init_state(tc[:, 0], ta[:, 0], "oracle", y0)
    ys = []
    for t in range(150):
        y, st = model.step(phi[:, t], tc[:, t], ta[:, t], st)
        ys.append(y)
    y = torch.stack(ys, 1)
    for b, n in enumerate([150, 97]):
        assert (out.y[b, :n] - y[b, :n]).abs().max().item() < 1e-9
    assert out.final_state.shape == (2, 8) and (out.final_state[1, :4] - y[1, 96]).abs().max() < 1e-9
    t = 80
    phi2, tc2, ta2 = _perturb(phi, tc, ta, t, NON_SCHED, d_temp=False)
    o2 = model.forward_profiles(phi2, tc2, ta2, mask, init="oracle", y0=y0)
    assert (o2.y[:, :t + 1] - out.y[:, :t + 1]).abs().max().item() == 0.0


@pytest.mark.parametrize("kw", [{"corrections": False}, {}, {"hammerstein": False, "corrections": False}])
def test_forecast_hold_delayed_equals_rollout(kw):
    """Delayed form: the closed-form hold forecast (first step injects the pending input) == iterated step with
    the held input (corrections: attention frozen at the forecast origin)."""
    model = randomize_(SFAN(**kw), seed=31).double()
    phi, tc, ta, y0, _ = synthetic_inputs(2, 150, torch.float64, seed=32)
    state = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle", y0)
    with torch.no_grad():
        _, _, state = rollout(model, phi, tc, ta, state)
        assert state.u_prev is not None
        ph, c, a = phi[:, -1] * 0.7, tc[:, -1] + 3.0, ta[:, -1]
        frozen = None
        if model.cfg.corrections:
            tok = model.dyn.tokens(model.loss_states(state.s), state.b, c)
            _, _, rho, mu = model.net(ph, tok)
            frozen = model.dyn.correction_inputs(rho, mu)
        for n in (1, 2, 9, 700):
            fc = model.forecast_hold(state, ph, c, a, n)
            st = state
            for _ in range(n):
                out, st = model.step(ph, c, a, st)
                if frozen is not None:
                    st = replace(st, c_prev=frozen)
            assert (fc.y - out.y).abs().max().item() < 1e-8, n
            assert (fc.y_lin - out.y_lin).abs().max().item() < 1e-8, n


def test_headroom_delayed_needs_two_steps():
    model = randomize_(SFAN(), seed=33).double()
    with torch.no_grad():
        model.dyn.R.abs_()
        phi, tc, ta, y0, _ = synthetic_inputs(2, 60, torch.float64, seed=34)
        state = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle", y0)
        _, _, state = rollout(model, phi, tc, ta, state)
        hr1 = model.headroom(state, phi[:, -1], tc[:, -1], ta[:, -1], 1, 90.0)
        assert torch.equal(hr1.G, torch.zeros_like(hr1.G))                    # strictly proper: no 1-step headroom
        hr = model.headroom(state, phi[:, -1], tc[:, -1], ta[:, -1], 600, 90.0)
        fc = model.forecast_hold(state, phi[:, -1], tc[:, -1], ta[:, -1], 600, p1_scale=hr.rho2)
        assert (fc.y[:, 0] - 90.0).abs().max().item() < 1e-8


def test_four_row_layout_and_upper():
    model = randomize_(SFAN(), seed=35)
    phi, tc, ta, y0, mask = synthetic_inputs(2, 80, torch.float32, seed=36)
    out = model.forward_profiles(phi, tc, ta, mask, init="oracle", y0=y0, return_aux=True)
    assert out.aux["rho"].shape == (2, 80, 4) and out.aux["attn"].shape == (2, 80, 4, 8)
    assert out.r_upper is None and out.corrections.shape == (2, 80, 5) and (out.margin >= 0).all()
    assert torch.allclose(out.upper(), out.y[..., 0] + out.margin)
    assert not out.upper().requires_grad or out.upper().grad_fn is not None
    legacy = SFAN(pm_plus_row=True)
    assert legacy.cfg.query_names[1] == "pm_plus" and legacy.n_state == 32 + 8 + 6 + 5 + 6
    lo = randomize_(legacy, seed=35).forward_profiles(phi, tc, ta, mask, init="cold")
    assert lo.r_upper is not None and torch.allclose(lo.upper(), lo.y[..., 0].detach() + lo.r_upper + lo.margin)
    # the margin readout reads the pm context (row 0) in the 4-row layout, pm+ (row 1) in the 5-row layout
    m4 = model.net.head.readout.mask
    assert m4[-1, :8].sum() == 8 and m4[-1, 8:].sum() == 0
    m5 = legacy.net.head.readout.mask
    assert m5[-1, 8:16].sum() == 8 and m5[-1, :8].sum() == 0


def test_oracle_rule_selection():
    model = randomize_(SFAN(oracle_ridge=1e-9), seed=37).double()
    phi, tc, ta, y0, _ = synthetic_inputs(3, 2, torch.float64, seed=38)
    lsq = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle", y0)
    assert torch.allclose(model.dyn.spine(lsq.s, lsq.b), y0, atol=1e-4)
    pm = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle-pm", y0)
    assert torch.allclose(model.dyn.spine(pm.s, pm.b)[:, 0], y0[:, 0], atol=1e-10)
    lsq2 = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle-lsq", y0)
    assert torch.equal(lsq.b, lsq2.b)


# ------------------------------------------------------------------------------------------------
# runner pieces
# ------------------------------------------------------------------------------------------------
def test_param_groups_cover_every_parameter():
    from thermal.train.sfan_runner import Trainable

    for core in (SFAN(), SPEN()):
        wr = Trainable(core, 3e-3, 1e-2, 1e-4)
        groups = wr.param_groups()
        ids = [id(p) for g in groups for p in g["params"]]
        assert len(ids) == len(set(ids)) == sum(1 for p in core.parameters() if p.requires_grad)
        fast = {id(p) for g in groups if g["name"].startswith("fast") for p in g["params"]}
        assert id(core.delta if isinstance(core, SPEN) else core.dyn.delta) in fast
        if isinstance(core, SFAN):
            assert id(core.dyn.R) in fast
            nets = [g for g in groups if g["name"] == "nets"][0]
            assert nets["weight_decay"] == 1e-4 and nets["lr"] == 3e-3
            assert id(core.dyn.varpi) not in {id(p) for p in nets["params"]}
        assert [g for g in groups if g["name"].startswith("fast")][0]["lr"] == 1e-2


def test_augment_raw_noise_and_shift():
    from thermal.train.sfan_runner import augment_raw

    rng0 = np.random.default_rng(0)
    raw = rng0.uniform(-50, 50, (500, len(COLUMNS))).astype(np.float32)
    out = augment_raw(raw, np.random.default_rng(1), 0.01, 5.0)
    col = {c: i for i, c in enumerate(COLUMNS)}
    temps = [col[c] for c in ("coolant", "ambient", *TARGET_COLUMNS)]
    d = out[:, temps] - raw[:, temps]
    assert np.ptp(d) < 1e-4 and abs(d[0, 0]) <= 5.0                              # one joint shift
    for c, lim in (("u_d", 135.0), ("i_q", 320.0)):
        sd = np.std(out[:, col[c]] - raw[:, col[c]])
        assert 0.7 * 0.01 * lim < sd < 1.3 * 0.01 * lim
    for c in ("motor_speed", "torque"):
        assert np.array_equal(out[:, col[c]], raw[:, col[c]].astype(np.float64))


def test_learned_constants_round_trip(tmp_path):
    from thermal.train.sfan_runner import learned_constants, read_constants, write_constants

    stats = physical_scaling_stats()
    for model in (randomize_(SFAN(), seed=39), randomize_(SFAN(schedule=False, attention=False), seed=40),
                  randomize_(SPEN(), seed=41)):
        c = learned_constants(model, stats, {"min": [1.0], "max": [2.0]})
        write_constants(tmp_path / "lc.json", c)
        back = read_constants(tmp_path / "lc.json")
        assert back == json.loads(json.dumps(c))
        tau0 = (model.dyn.tau0() if isinstance(model, SFAN) else model.tau0()).detach().double().numpy()
        assert np.allclose(back["tau0_s"], tau0)
        tau = np.asarray(back["schedule_grid"]["tau_s"])
        assert tau.shape[:2] == (4, 8) and np.isfinite(tau).all()
        if isinstance(model, SFAN):
            assert np.allclose(np.asarray(back["pi"]).sum(1), 1.0)
            assert np.asarray(back["R_k"]).shape == (4, model.cfg.K, model.cfg.J)
            assert "readout" in back and back["param_counts"]["total"] == model.param_counts()["total"]
            if model.cfg.schedule:
                lo, hi = np.asarray(back["tau_bounds_s"]["min"]), np.asarray(back["tau_bounds_s"]["max"])
                assert (tau >= lo * (1 - 1e-6)).all() and (tau <= hi * (1 + 1e-6)).all()


def test_runner_smoke_run_folders(real_profiles, tmp_path):
    """2 epochs on 2 short training profiles (CPU): every evaluation folder is complete."""
    from thermal.train.sfan_runner import RunSpec, is_done, read_constants, run_sfan

    spec = RunSpec.from_variant("default", epochs=2, min_epochs=0, eval_every=1, train_ids=(4, 6),
                                eval_ids=(16, 71, 58), truncate=600, figures=False)
    res = run_sfan(spec, runs_root=tmp_path, log=lambda m: None)
    assert is_done(spec, tmp_path) and set(res) == {"oracle", "cold", "oracle-pm", "_done"}
    for tag, _ in spec.eval_inits:
        run = tmp_path / spec.run_name(tag)
        for f in FILES + ("learned_constants.json", "model.pt"):
            assert (run / f).exists(), (tag, f)
        met = json.loads((run / "metrics.json").read_text())
        assert met["init"] == tag and set(met["splits"]) == {"test", "val", "hpo"}
        assert met["splits"]["test"]["pm"]["n_profiles"] == 1 and met["n_params"] == 1249
        assert met["epochs_run"] == 2 and met["init_train"] == "oracle"
        lc = read_constants(run / "learned_constants.json")
        assert len(lc["tau0_s"]) == 8
        log = (run / "log.csv").read_text().splitlines()
        assert len(log) == 3
    prim = tmp_path / spec.primary_name
    # (best.pt exists only once a finite validation score was reached: 600 steps < the 20-min burn-in here)
    assert (prim / "train_terms.csv").exists() and (prim / "done.json").exists()
    with np.load(prim / "preds.npz") as z:
        assert z["test/p016/yhat"].shape == (600, 4)
    # oracle (lsq) and cold differ at t = 0; the stored model reproduces the oracle predictions
    with np.load(tmp_path / spec.run_name("cold") / "preds.npz") as zc, np.load(prim / "preds.npz") as zo:
        assert not np.allclose(zc["test/p016/yhat"][0], zo["test/p016/yhat"][0])
    ck = torch.load(prim / "model.pt", weights_only=False)
    m = SFAN(SFANConfig.from_dict(ck["config"]))
    m.load_state_dict(ck["state_dict"])
    assert m.param_counts()["total"] == 1249


def test_runner_smoke_spen_and_coldtrain(real_profiles, tmp_path):
    from thermal.train.sfan_runner import RunSpec, run_sfan

    for v in ("spen", "coldtrain-bi"):
        spec = RunSpec.from_variant(v, epochs=1, min_epochs=0, eval_every=1, train_ids=(4,), eval_ids=(16,),
                                    truncate=3000, figures=False)
        res = run_sfan(spec, runs_root=tmp_path, log=lambda m: None)
        assert math.isfinite(res["cold"]["splits"]["test"]["pm"]["pooled"]["mse"])
    assert (tmp_path / "spen__default__C__oracle__dg-slew1__s0" / "done.json").exists()


@pytest.mark.parametrize("kw", [{"corrections": False}, {"delayed_injection": False, "corrections": False}, {}])
def test_hold_state_chains(kw):
    """hold_state(N1) then hold_state(N2) == hold_state(N1 + N2) for the spine (the specification what-if chaining);
    forecast_hold == outputs of hold_state."""
    model = randomize_(SFAN(**kw), seed=43).double()
    phi, tc, ta, y0, _ = synthetic_inputs(2, 100, torch.float64, seed=44)
    state = model.init_state(phi[:, 0], tc[:, 0], ta[:, 0], "oracle", y0)
    with torch.no_grad():
        _, _, state = rollout(model, phi, tc, ta, state)
        ph, c, a = phi[:, -1] * 0.5, tc[:, -1] - 2.0, ta[:, -1]
        one = model.hold_state(state, ph, c, a, 900)
        two = model.hold_state(model.hold_state(state, ph, c, a, 300), ph, c, a, 600)
        y1 = model.dyn.spine(model.loss_states(one.s), one.b)
        y2 = model.dyn.spine(model.loss_states(two.s), two.b)
        assert (y1 - y2).abs().max().item() < 1e-9
        fc = model.forecast_hold(state, ph, c, a, 900)
        assert (fc.y_lin - y1).abs().max().item() < 1e-12
        if model.cfg.corrections:
            assert one.c_prev is not None and one.c.shape == state.c.shape


def test_build_model_k_override_uses_default_grid():
    from thermal.train.sfan_runner import RunSpec, build_model

    for v, K in (("k1", 1), ("k2", 2), ("k4", 4)):
        m = build_model(RunSpec.from_variant(v))
        assert m.cfg.K == K and len(m.cfg.tau0_init_s) == K
    assert build_model(RunSpec.from_variant("default")).cfg.K == 8
