"""Step 15 (track T3): saved-state recovery at key-off / key-on (``thermal.eval.saved_state``). Synthetic, fast."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from thermal.data.features import physical_scaling_stats
from thermal.data.load import COLUMNS, REPO_ROOT
from thermal.data.packing import prepare_profile
from thermal.eval.metrics import compute_spike_mask, median5
from thermal.eval.saved_state import (Standstill, boundary_schedule, cat_states, continuous_run, corrupt_state,
                                      delta_max_cumulative, delta_max_monotone, find_standstills, hold_idle,
                                      idle_phi_rows, inputs_tensors, profile_standstills, resume, state_at,
                                      states_equal, window_metrics)
from thermal.models.sfan import SFAN, SFANConfig

C = {n: i for i, n in enumerate(COLUMNS)}
V3D = REPO_ROOT / "configs" / "model" / "sfan_v3d.yaml"


def randomize_(model: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    """Random non-trivial values for every parameter (as tests/test_sfan.py)."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            r = torch.randn(p.shape, generator=gen, dtype=torch.float64).to(p.dtype)
            if name.endswith("delta"):
                p.add_(0.1 * r)
            elif name.endswith(".R"):
                p.copy_(1.0 + 2.0 * r)
            elif name.endswith("varpi"):
                p.copy_(1.5 * r)
            elif name.endswith("eta"):
                p.copy_(-1.0 + 0.5 * r)
            else:
                p.copy_(0.5 * r)
    return model


def v3d_model(seed: int | None = 3, **overrides) -> SFAN:
    cfg = SFANConfig.from_dict({**SFANConfig.from_yaml(V3D).to_dict(), **overrides})
    torch.manual_seed(0)
    m = SFAN(cfg).double().eval()
    return randomize_(m, seed) if seed is not None else m


def synthetic_profile(n_run1: int = 400, n_stop: int = 300, n_run2: int = 200, tc: float = 45.0, ta: float = 25.0,
                      seed: int = 0) -> tuple[np.ndarray, int, int]:
    """Raw [T, 12] profile: running, an exact standstill (u, i, n = 0), running; constant coolant / ambient.
    Returns (raw, k_off, k_on)."""
    rng = np.random.default_rng(seed)
    T = n_run1 + n_stop + n_run2
    raw = np.zeros((T, len(COLUMNS)))
    t = np.arange(T)
    raw[:, C["i_d"]] = -40.0 + 10.0 * np.sin(t / 37.0) + rng.normal(0, 1, T)
    raw[:, C["i_q"]] = 80.0 + 30.0 * np.sin(t / 53.0) + rng.normal(0, 1, T)
    raw[:, C["u_d"]] = -30.0 + 5.0 * np.cos(t / 41.0)
    raw[:, C["u_q"]] = 60.0 + 10.0 * np.sin(t / 29.0)
    raw[:, C["motor_speed"]] = 2000.0 + 500.0 * np.sin(t / 61.0)
    raw[:, C["torque"]] = 50.0
    raw[:, C["coolant"]], raw[:, C["ambient"]] = tc, ta
    raw[:, C["pm"]] = 60.0 + 5.0 * np.sin(t / 300.0)
    for k in ("stator_winding", "stator_tooth", "stator_yoke"):
        raw[:, C[k]] = 55.0
    k_off, k_on = n_run1, n_run1 + n_stop - 1
    for k in ("u_d", "u_q", "i_d", "i_q", "motor_speed"):
        raw[k_off:k_on + 1, C[k]] = 0.0
    return raw, k_off, k_on


# ----------------------------------------------------------------------------------------------
def test_find_standstills_known_segments_and_edges():
    T = 7000
    speed = np.full(T, 1500.0)
    cur = np.full(T, 50.0)
    speed[:1300], cur[:1300] = 5.0, 1.0                    # standstill at the profile start (1300 samples)
    speed[2000:3200], cur[2000:3200] = -19.9, 2.9          # exactly 1200 samples = 10 min, inside the thresholds
    speed[3500:4699], cur[3500:4699] = 0.0, 0.0            # 1199 samples: too short
    speed[4700:], cur[4700:] = 0.0, 0.0                    # standstill to the profile end, broken twice:
    speed[4800] = 20.0                                     # |n| = 20 rpm is not < 20
    cur[5000] = 3.0                                        # i_s = 3 A is not < 3
    segs = find_standstills(speed, cur, np.zeros(T), pid=7)
    assert [(s.k_off, s.k_on) for s in segs] == [(0, 1299), (2000, 3199), (5001, T - 1)]
    assert segs[0].at_start and not segs[0].at_end and segs[0].post_steps == T - 1300
    assert segs[1].off_steps == 1199 and math.isclose(segs[1].off_min, 1199 * 0.5 / 60)
    assert segs[2].at_end and segs[2].post_steps == 0 and segs[2].name == "7@5001"
    # i_d, i_q enter as the norm
    segs2 = find_standstills(np.zeros(1300), np.full(1300, 2.5), np.full(1300, 2.5))   # i_s = 3.54 A
    assert segs2 == []
    raw = np.zeros((1300, len(COLUMNS)))
    assert profile_standstills({3: raw})[0] == Standstill(3, 0, 1299, 1300)


def test_boundary_schedule_modes():
    sched = boundary_schedule(150, 20.0, 25.0, 60.0, 27.0, "interp", 60)
    assert [n for n, _, _ in sched] == [60, 60, 30]
    assert math.isclose(sched[0][1], 20.0 + 40.0 * 30 / 150) and math.isclose(sched[2][2], 25.0 + 2.0 * 135 / 150)
    assert all((tc, ta) == (20.0, 25.0) for _, tc, ta in boundary_schedule(150, 20.0, 25.0, 60.0, 27.0, "keyoff", 60))
    assert all((tc, ta) == (60.0, 27.0) for _, tc, ta in boundary_schedule(150, 20.0, 25.0, 60.0, 27.0, "keyon", 60))
    assert boundary_schedule(150, 20.0, 25.0, 60.0, 27.0, "interp", None) == [(150, 40.0, 26.0)]
    assert boundary_schedule(0, 20.0, 25.0, 60.0, 27.0) == []


def test_idle_phi_rows_matches_runner_idle_phi():
    from thermal.train.sfan_runner import idle_phi

    stats = physical_scaling_stats()
    raw, _, _ = synthetic_profile()
    row = raw[10]
    ref = idle_phi(row, stats)
    got = idle_phi_rows([row[C["coolant"]]], [row[C["ambient"]]], stats, template_row=row)[0]
    np.testing.assert_array_equal(got, ref)
    np.testing.assert_array_equal(idle_phi_rows([45.0], [25.0], stats)[0], got)   # template columns do not matter


def test_state_at_equals_prefix_final_state():
    model = v3d_model(seed=5)
    raw, k_off, _ = synthetic_profile()
    inp = prepare_profile(raw, 1, physical_scaling_stats())
    out = continuous_run(model, inp, "oracle-lsq", torch.float64)
    _, tc, ta = inputs_tensors(inp, dtype=torch.float64)
    y0 = torch.as_tensor(inp.y[0], dtype=torch.float64)[None]
    with torch.no_grad():
        for t in (0, 17, k_off, inp.length - 1):
            phi_p, tc_p, ta_p = inputs_tensors(inp, slice(0, t + 1), torch.float64)
            ref = model.forward_profiles(phi_p, tc_p, ta_p, None, init="oracle-lsq", y0=y0).final_state
            assert states_equal(state_at(model, out, tc, ta, t), ref, atol=1e-12)


def test_hold_chaining_one_hold_equals_two_for_the_spine():
    model = v3d_model(seed=7)
    raw, k_off, _ = synthetic_profile()
    stats = physical_scaling_stats()
    inp = prepare_profile(raw, 1, stats)
    out = continuous_run(model, inp, "oracle-lsq", torch.float64)
    _, tc, ta = inputs_tensors(inp, dtype=torch.float64)
    st = state_at(model, out, tc, ta, k_off - 50)          # a running state with pending inputs
    n1, n2 = 300, 700
    one = hold_idle(model, st, stats, n1 + n2, 30.0, 24.0, 30.0, 24.0, "keyoff", refresh_steps=None)
    two = hold_idle(model, st, stats, n1 + n2, 30.0, 24.0, 30.0, 24.0, "keyoff", refresh_steps=n1)   # 300+300+300+100
    phi = torch.as_tensor(idle_phi_rows([30.0], [24.0], stats), dtype=torch.float64)
    tcs, tas = torch.tensor([30.0], dtype=torch.float64), torch.tensor([24.0], dtype=torch.float64)
    with torch.no_grad():
        direct = model.hold_state(model.hold_state(st, phi, tcs, tas, n1), phi, tcs, tas, n2)
        y = [model.dyn.spine(model.loss_states(x.s), x.b) for x in (one, two, direct)]
    assert float((y[0] - y[1]).abs().max()) < 1e-9 and float((y[0] - y[2]).abs().max()) < 1e-9
    assert torch.allclose(one.u_prev, two.u_prev, atol=1e-12, rtol=0)        # same pending (held) input


@pytest.mark.parametrize("overrides, seed, refresh", [
    ({"corrections": False}, 11, 60),        # random spine-only model, 30-s sub-holds
    ({}, None, 60),                          # fresh v3d model: zero-initialised head, state-independent corrections
    ({}, 13, 1),                             # random full model, 1-step sub-holds (== the step roll-out)
])
def test_saved_exact_offtime_interp_equals_continuous_on_constant_inputs(overrides, seed, refresh):
    model = v3d_model(seed=seed, **overrides)
    stats = physical_scaling_stats()
    raw, k_off, k_on = synthetic_profile()
    inp = prepare_profile(raw, 2, stats)
    for init in ("oracle-lsq", "cold"):
        out = continuous_run(model, inp, init, torch.float64)
        y_cont = out.y[0].double().numpy()
        _, tc, ta = inputs_tensors(inp, dtype=torch.float64)
        x_off = state_at(model, out, tc, ta, k_off)
        t_off, t_on = inp.temps[k_off], inp.temps[k_on]
        held = hold_idle(model, x_off, stats, k_on - k_off, float(t_off[0]), float(t_off[1]), float(t_on[0]),
                         float(t_on[1]), "interp", refresh_steps=refresh)
        x_on = state_at(model, out, tc, ta, k_on)
        y = resume(model, inp, k_on, [held, x_on])
        assert y.shape == (2, inp.length - k_on, 4)
        np.testing.assert_allclose(y[1], y_cont[k_on:], atol=1e-9, rtol=0)       # own state reproduces the run
        np.testing.assert_allclose(y[0], y_cont[k_on:], atol=1e-8, rtol=0)       # saved == continuous
        assert states_equal(held, x_on, atol=1e-9)


def test_resume_mixed_pending_and_end_of_profile():
    model = v3d_model(seed=17)
    stats = physical_scaling_stats()
    raw, k_off, k_on = synthetic_profile()
    inp = prepare_profile(raw, 3, stats)
    out = continuous_run(model, inp, "oracle-lsq", torch.float64)
    _, tc, ta = inputs_tensors(inp, dtype=torch.float64)
    x_on = state_at(model, out, tc, ta, k_on)
    phi0, tc0, ta0 = inputs_tensors(inp, slice(k_on, k_on + 1), torch.float64)
    with torch.no_grad():
        cold = model.init_state(phi0[:, 0], tc0[:, 0], ta0[:, 0], "cold")
        tb = float(model.dyn.boundary(tc0[:, 0], ta0[:, 0]))
    y = resume(model, inp, k_on, [x_on, cold], horizon_steps=100)
    assert y.shape == (2, 101, 4)
    np.testing.assert_allclose(y[1, 0], tb, atol=1e-9)                  # cold: every output at T_b at key-on
    y_end = resume(model, inp, inp.length - 1, [state_at(model, out, tc, ta, inp.length - 1), cold])
    assert y_end.shape == (2, 1, 4)                                       # mixed pending is fine at the last sample
    np.testing.assert_allclose(y_end[0, 0], out.y[0, -1].double().numpy(), atol=1e-9)
    with pytest.raises(ValueError):
        cat_states([x_on, cold])                                          # pending present in one state only


def test_corruptions_preserve_the_state_layout():
    model = v3d_model(seed=19)
    stats = physical_scaling_stats()
    raw, k_off, k_on = synthetic_profile()
    inp = prepare_profile(raw, 4, stats)
    out = continuous_run(model, inp, "oracle-lsq", torch.float64)
    _, tc, ta = inputs_tensors(inp, dtype=torch.float64)
    held = hold_idle(model, state_at(model, out, tc, ta, k_off), stats, k_on - k_off, 45.0, 25.0, 45.0, 25.0)
    tb_on = model.dyn.boundary(tc[:, k_on], ta[:, k_on])
    rng = np.random.default_rng(0)
    for kind in ("zero_s", "reset_b", "noise_s"):
        x = corrupt_state(held, kind, tb_on=tb_on, rng=rng)
        flat = x.flat()
        assert flat.shape == (1, model.n_state)
        assert states_equal(model.state_from_flat(flat), x)
        for f in ("c", "u_prev", "c_prev"):
            assert torch.equal(getattr(x, f), getattr(held, f))            # corrections and pending inputs kept
    assert float(corrupt_state(held, "zero_s").s.abs().max()) == 0.0
    assert torch.equal(corrupt_state(held, "zero_s").b, held.b)
    xb = corrupt_state(held, "reset_b", tb_on=tb_on)
    assert torch.allclose(xb.b, tb_on.expand(1, model.cfg.K)) and torch.equal(xb.s, held.s)
    xn = corrupt_state(held, "noise_s", rng=np.random.default_rng(1))
    ratio = (xn.s / held.s)[held.s.abs() > 1e-12]
    assert float(ratio.min()) >= 0.8 - 1e-12 and float(ratio.max()) <= 1.2 + 1e-12 and torch.equal(xn.b, held.b)
    with pytest.raises(ValueError):
        corrupt_state(held, "reset_b")


def test_window_metrics_on_a_constructed_error():
    n = 3000                                                              # 25 min after key-on
    y_clean = 50.0 + 0.001 * np.arange(n)                                 # slow ramp: med5 = y
    e = np.zeros(n)
    e[:120], e[120:600], e[600:2400], e[2400:] = 2.0, -1.0, 0.5, -0.25
    yhat = y_clean + e
    y = y_clean.copy()
    y[1000] += 5.0                                                        # one label spike inside [5, 20) min
    med, spike = median5(y), compute_spike_mask(y)
    assert spike[990:1012].all() and spike.sum() == 22      # up and down step, +-10 each
    m = window_metrics(yhat, y, med, spike)
    assert math.isclose(m["e0"], 2.0)
    assert math.isclose(m["0-1"]["mae"], 2.0) and math.isclose(m["0-1"]["bias"], 2.0) and m["0-1"]["n"] == 120
    assert math.isclose(m["0-1"]["max_abs"], 2.0, abs_tol=1e-9) and math.isclose(m["0-1"]["max_under"], -2.0,
                                                                                   abs_tol=1e-9)
    assert math.isclose(m["1-5"]["max_under"], 1.0, abs_tol=1e-9) and m["1-5"]["n"] == 480
    w = m["5-20"]
    assert w["n"] == 1800 and w["n_max"] == 1800 - 22
    assert math.isclose(w["max_abs"], 0.5, abs_tol=1e-9)                  # the spike is not a model error
    assert math.isclose(w["mae"], (1799 * 0.5 + 4.5) / 1800)              # ... but MAE / bias see the raw label
    assert math.isclose(w["bias"], (1799 * 0.5 - 4.5) / 1800)
    assert math.isclose(m["0-20"]["max_abs"], 2.0, abs_tol=1e-9) and m["0-20"]["n"] == 2400
    assert m["20-end"]["n"] == 600 and math.isclose(m["20-end"]["max_under"], 0.25, abs_tol=1e-9)
    assert m["0-end"]["n"] == n
    short = window_metrics(yhat[:1000], y[:1000], med[:1000], spike[:1000])  # truncated at the session end
    assert short["5-20"]["n"] == 400 and short["20-end"]["n"] == 0 and math.isnan(short["20-end"]["mae"])
    one = window_metrics(yhat[:1], y[:1], med[:1], spike[:1])               # key-on sample only
    assert one["0-1"]["n"] == 1 and one["1-5"]["n"] == 0


def test_delta_max_rules():
    d = delta_max_cumulative([10, 12, 15, 20, 30, 60, 90, 120], [1, 1, 1, 1, 1, 1, 0, 0])
    assert d["delta_max_min"] == 60.0 and math.isclose(d["share_all"], 0.75)     # 6/7 < 0.9 at 90, 6/8 at 120
    d2 = delta_max_cumulative([10, 12, 15, 20, 30, 60, 90, 120, 150, 200], [1] * 9 + [0])
    assert d2["delta_max_min"] == 200.0                                           # 9/10 = 0.9 still passes
    assert delta_max_cumulative([10, 20], [0, 1])["delta_max_min"] is None
    assert delta_max_monotone([1, 2, 5, 10], [1.0, 0.95, 0.85, 1.0]) == 2.0
    assert delta_max_monotone([1, 2, 5], [0.5, 1.0, 1.0]) is None
    assert delta_max_monotone([1, 2, 5], [1.0, float("nan"), 0.95]) == 5.0
