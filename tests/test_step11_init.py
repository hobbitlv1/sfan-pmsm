"""Step 11 (``thermal.models.sfan_init``, the step-11 hooks of ``thermal.train.sfan_runner``): the declared start rule
dispatches running / standstill lanes to the running-start and lsq states, the shared boundary fit reproduces the lsq
rule and the running start, f0's outputs are bounded and its parameter budget holds, the assembled state reproduces the
measured temperatures (exactly with a well-conditioned Pi and a vanishing ridge), a tiny end-to-end f0 training on a
synthetic profile runs, and the default SFAN forward is unchanged (step-10 golden file)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from thermal.data.load import REPO_ROOT
from thermal.data.packing import ProfileInputs
from thermal.models.sfan import SFAN, SFANConfig
from thermal.models.sfan_init import (F0Config, F0Init, assemble_state, boundary_fit, collect_samples, f0_config_of,
                                      load_f0_yaml, lsq_rows_state, predict_f0, train_f0, window_batch)
from thermal.train.sfan_runner import (is_running, operating_point, oracle_restarts, predict_start_rule,
                                       running_start_state, start_rule_state)

from test_sfan import randomize_, synthetic_inputs

V3D = REPO_ROOT / "configs" / "model" / "sfan_v3d.yaml"
F0_YAML = REPO_ROOT / "configs" / "init" / "f0.yaml"
GOLDEN = Path(__file__).parent / "data" / "step10_golden_default.npz"   # platform: test_step10_feedback.GOLDEN_PLATFORM


def _model(seed: int = 3, dtype=torch.float64) -> SFAN:
    return randomize_(SFAN(SFANConfig.from_yaml(V3D), chunk=64), seed=seed).to(dtype).eval()


def _phi_with_op(phi0: torch.Tensor, n_rpm: float, i_s_a: float) -> torch.Tensor:
    """phi0 [14] with the operating point set: speed n_rpm, i_d = 0, i_q = i_s_a (physical scaling)."""
    p = phi0.clone()
    p[4] = n_rpm / 6500.0
    p[0], p[1] = 0.0, i_s_a / 320.0
    p[5] = (i_s_a / 370.0) ** 2
    return p


# ------------------------------------------------------------------------------------------------
# start rule
# ------------------------------------------------------------------------------------------------
def test_operating_point_units_and_running_mask():
    phi, *_ = synthetic_inputs(4, 3, torch.float64, seed=1)
    p0 = torch.stack([_phi_with_op(phi[i, 0], n, c) for i, (n, c) in
                      enumerate([(593.0, 97.7), (0.0, 2.3), (3029.0, 28.1), (0.0, 113.0)])])
    n, i_s = operating_point(p0)
    assert torch.allclose(n, torch.tensor([593.0, 0.0, 3029.0, 0.0], dtype=n.dtype), atol=1e-9)
    assert torch.allclose(i_s, torch.tensor([97.7, 2.3, 28.1, 113.0], dtype=i_s.dtype), atol=1e-9)
    assert is_running(p0, 50.0, 10.0).tolist() == [True, False, True, True]
    assert is_running(p0, 50.0, math.inf).tolist() == [True, False, True, False]
    assert is_running(p0, math.inf, math.inf).tolist() == [False] * 4          # always lsq
    assert is_running(p0, -1.0, 3.0).tolist() == [True] * 4                    # always running


@pytest.mark.parametrize("steady", [False, True])
def test_start_rule_dispatch_per_lane(steady):
    m = _model()
    phi, tc, ta, y0, _ = synthetic_inputs(4, 50, torch.float64, seed=2)
    ops = [(800.0, 60.0), (0.0, 2.3), (2500.0, 150.0), (5.0, 2.0)]
    p0 = torch.stack([_phi_with_op(phi[i, 0], *op) for i, op in enumerate(ops)])
    st = start_rule_state(m, p0, tc[:, 0], ta[:, 0], y0, 50.0, 10.0, steady)
    lsq = m.init_state(p0, tc[:, 0], ta[:, 0], "oracle-lsq", y0)
    for i, running in enumerate([True, False, True, False]):
        sl = slice(i, i + 1)
        if running:
            ref = running_start_state(m, p0[sl], tc[sl, 0], ta[sl, 0], y0[sl], steady)
        else:
            ref = type(lsq)(lsq.s[sl], lsq.b[sl], lsq.c[sl])
        assert torch.allclose(st.s[sl], ref.s, atol=1e-12)
        assert torch.allclose(st.b[sl], ref.b, atol=1e-6)                 # damped fixed point: per-lane tolerance
        assert torch.allclose(st.c[sl], ref.c, atol=1e-6)
    # thresholds inf / inf = the lsq rule exactly; standstill lanes keep zero loss states and corrections
    st_lsq = start_rule_state(m, p0, tc[:, 0], ta[:, 0], y0, math.inf, math.inf, steady)
    assert torch.equal(st_lsq.b, lsq.b) and torch.equal(st_lsq.s, lsq.s)
    assert float(st.s[1].abs().max()) == 0.0 and float(st.c[3].abs().max()) == 0.0


def test_predict_start_rule_matches_running_and_lsq_predictions():
    m = _model(dtype=torch.float32)
    phi, tc, ta, y0, _ = synthetic_inputs(2, 300, torch.float64, seed=6)
    inputs = []
    for i, op in enumerate([(1500.0, 120.0), (0.0, 2.3)]):
        ph = phi[i].clone()
        ph[0] = _phi_with_op(ph[0], *op)
        y = (tc[i, :, None] + torch.zeros(300, 4, dtype=torch.float64)).numpy()
        y[0] = y0[i].numpy()
        inputs.append(ProfileInputs(i + 1, ph.numpy().astype(np.float32),
                                    torch.stack([tc[i], ta[i]], -1).numpy().astype(np.float32), y.astype(np.float32)))
    pr = predict_start_rule(m, inputs, 50.0, 10.0, True)
    from thermal.train.sfan_runner import predict_inputs, predict_running_start

    ref_run = predict_running_start(m, inputs[:1], steady_corrections=True)[1]
    ref_lsq = predict_inputs(m, inputs[1], "oracle-lsq")
    assert np.abs(pr[1] - ref_run).max() < 1e-4
    assert np.abs(pr[2] - ref_lsq).max() < 1e-4                  # float32, batch of 2 vs 1


# ------------------------------------------------------------------------------------------------
# boundary fit
# ------------------------------------------------------------------------------------------------
def test_boundary_fit_reproduces_lsq_and_running_start():
    m = _model()
    phi, tc, ta, y0, _ = synthetic_inputs(3, 10, torch.float64, seed=7)
    p0 = phi[:, 0]
    tb0 = m.dyn.boundary(tc[:, 0], ta[:, 0])
    lsq = m.init_state(p0, tc[:, 0], ta[:, 0], "oracle-lsq", y0)
    z = torch.zeros(3, m.cfg.K, m.cfg.J, dtype=torch.float64)
    assert torch.equal(boundary_fit(m, z, torch.zeros(3, m.cfg.n_corr, dtype=torch.float64), tb0, y0), lsq.b)
    assert torch.equal(lsq_rows_state(m, p0, tc[:, 0], ta[:, 0], y0, (0, 1, 2, 3)).b, lsq.b)
    run = running_start_state(m, p0, tc[:, 0], ta[:, 0], y0, False)
    s = m.channels(p0)[:, None, :].expand(3, m.cfg.K, m.cfg.J)
    assert torch.allclose(boundary_fit(m, s, None, tb0, y0), run.b, atol=1e-12)
    steady = running_start_state(m, p0, tc[:, 0], ta[:, 0], y0, True)
    assert torch.allclose(boundary_fit(m, steady.s, steady.c, tb0, y0), steady.b, atol=1e-4)   # fixed point
    # no measured row: the cold boundary
    assert torch.equal(boundary_fit(m, s, None, tb0, y0, rows=()), tb0[:, None].expand(3, m.cfg.K))


@pytest.mark.parametrize("rows", [(0, 1, 2, 3), (1,)])
def test_assembled_state_reproduces_measured_rows(rows):
    """With a well-conditioned Pi and a vanishing ridge the readout of the assembled state equals y0 on the fitted rows
    for ANY loss states / corrections (the f0 hybrid); with the default ridge the residual equals the lsq rule's."""
    m = _model(seed=5)
    with torch.no_grad():
        m.dyn.varpi.copy_(3.0 * torch.eye(4, m.cfg.K, dtype=torch.float64))   # rows dominated by distinct poles
    m.cfg = replace(m.cfg, oracle_ridge=1e-12)
    phi, tc, ta, y0, _ = synthetic_inputs(5, 4, torch.float64, seed=8)
    gen = torch.Generator().manual_seed(0)
    s = torch.rand(5, m.cfg.K, m.cfg.J, generator=gen, dtype=torch.float64)
    c = 4.0 * torch.randn(5, m.cfg.n_corr, generator=gen, dtype=torch.float64)
    st = assemble_state(m, s, c, tc[:, 0], ta[:, 0], y0, rows)
    y = m.output_of_state(st)
    assert torch.allclose(y[:, list(rows)], y0[:, list(rows)], atol=1e-6)


# ------------------------------------------------------------------------------------------------
# f0
# ------------------------------------------------------------------------------------------------
def test_f0_config_variants_and_parameter_budget():
    doc = load_f0_yaml(F0_YAML)
    m = SFAN(SFANConfig.from_yaml(V3D))
    counts = {}
    for v in doc["variants"]:
        for a in (None, *doc["ablations"]):
            cfg = f0_config_of(doc, v, a)
            f0 = F0Init(cfg, m)
            counts[(v, a)] = f0.n_params
            assert f0.n_params <= 500
    assert counts[("dense5-sp", None)] == 443 and counts[("mix10-sp", None)] == 459
    assert counts[("dense5-sp", "sw")] == 428 and counts[("dense5-sp", "notemp")] == 423
    with pytest.raises(ValueError):
        F0Init(F0Config(kind="dense", hidden=8), m)                            # 637 parameters > 500


@pytest.mark.parametrize("kind,temps", [("dense", "all"), ("mix", "all"), ("dense", "sw"), ("mix", "none")])
def test_f0_output_bounds(kind, temps):
    m = _model()
    f0 = F0Init(F0Config(kind=kind, hidden=5 if kind == "dense" else 10, temps=temps), m).double()
    with torch.no_grad():
        for p in f0.parameters():
            p.mul_(0).add_(torch.randn_like(p) * 20.0)                          # saturate every output
    phi, tc, ta, y0, _ = synthetic_inputs(64, 2, torch.float64, seed=9)
    with torch.no_grad():
        s, c = f0.predict(m, phi[:, 0], tc[:, 0], ta[:, 0], y0)
        st = f0(m, phi[:, 0], tc[:, 0], ta[:, 0], y0)
    assert s.shape == (64, m.cfg.K, m.cfg.J) and c.shape == (64, m.cfg.n_corr)
    assert float(s.min()) >= 0.0 and float(s.max()) <= 1.0
    assert float(c[:, :4].abs().max()) <= m.cfg.r_max_k + 1e-12
    assert float(c[:, 4].min()) >= 0.0 and float(c[:, 4].max()) <= m.cfg.margin_max_k + 1e-12
    if temps == "none":
        assert torch.equal(st.b, m.dyn.boundary(tc[:, 0], ta[:, 0])[:, None].expand(64, m.cfg.K))
    else:
        rows = (0, 1, 2, 3) if temps == "all" else (1,)
        ref = boundary_fit(m, s, c, m.dyn.boundary(tc[:, 0], ta[:, 0]), y0, rows)
        assert torch.allclose(st.b, ref, atol=1e-12)


def _profile(pid: int, T: int, seed: int) -> ProfileInputs:
    phi, tc, ta, y0, _ = synthetic_inputs(1, T, torch.float64, seed=seed)
    ramp = torch.linspace(0.0, 25.0, T, dtype=torch.float64)[:, None]
    y = (tc[0, :, None] + ramp * torch.tensor([1.0, 0.8, 0.6, 0.5], dtype=torch.float64)).numpy()
    return ProfileInputs(pid, phi[0].numpy().astype(np.float32),
                         torch.stack([tc[0], ta[0]], -1).numpy().astype(np.float32), y.astype(np.float32))


def test_tiny_end_to_end_f0(tmp_path):
    """Samples from the continuous run, a few f0 iterations (state + prediction terms), save / load, full-session
    prediction and the oracle restart probe on a synthetic profile."""
    torch.manual_seed(0)
    m = _model(dtype=torch.float32)
    inputs = {1: _profile(1, 900, 11), 2: _profile(2, 700, 12)}
    cfg = F0Config(kind="dense", hidden=5, t0_min_s=30.0, samples_per_hour=400.0, horizon_s=60.0, batch=8,
                   iterations=12, lr=1e-2, warmup=2, threads=1)
    smp = collect_samples(m, inputs, cfg, seed=0)
    assert smp.n > 10 and smp.s.shape[1:] == (m.cfg.K, m.cfg.J) and np.all(smp.t0 >= 60)
    # the stored target is the continuous run's state before t0: restarting from it reproduces the run
    i = 0
    p, t0 = int(smp.pid[i]), int(smp.t0[i])
    o = m.forward_profiles(torch.from_numpy(inputs[p].phi)[None], torch.from_numpy(inputs[p].temps[:, 0])[None],
                           torch.from_numpy(inputs[p].temps[:, 1])[None], None, init="oracle-lsq",
                           y0=torch.from_numpy(inputs[p].y[0])[None], return_aux=True)
    assert np.allclose(o.aux["P_states"][0, t0 - 1].detach().numpy(), smp.s[i])
    assert np.allclose(o.corrections[0, t0 - 1].detach().numpy(), smp.c[i])
    req = [q.requires_grad for q in m.parameters()]
    w0 = [q.detach().clone() for q in m.parameters()]
    f0, hist, info = train_f0(m, inputs, cfg, samples=smp, log=None)
    assert [q.requires_grad for q in m.parameters()] == req                     # model untouched
    assert all(torch.equal(a, b) for a, b in zip(w0, m.parameters()))
    assert len(hist) >= 1 and all(math.isfinite(h["loss"]) for h in hist) and info["n_params"] == 443
    f0.save(tmp_path / "f0.pt")
    f1 = F0Init.load(tmp_path / "f0.pt", m)
    preds = predict_f0(m, f1, list(inputs.values()))
    assert preds[1].shape == (900, 4) and np.isfinite(preds[2]).all()
    assert np.allclose(predict_f0(m, f0, list(inputs.values()))[1], preds[1])
    fns = {"lsq": lambda ph, a, b, y: m.init_state(ph, a, b, "oracle-lsq", y),
           "f0": lambda ph, a, b, y: f1(m, ph, a, b, y)}
    rows = oracle_restarts(m, inputs[1], [0, 300, 850], fns, horizon_s=120.0, free_yhat=preds[1])
    assert {r["rule"] for r in rows} == {"lsq", "f0", "free"} and len(rows) == 9
    assert [r["n_steps"] for r in rows if r["rule"] == "lsq"] == [240, 240, 50]
    wb = window_batch(inputs, [1, 2], [850, 0], 120)
    assert wb["mask"].sum(1).tolist() == [50, 120]


# ------------------------------------------------------------------------------------------------
# default forward unchanged
# ------------------------------------------------------------------------------------------------
def test_default_forward_unchanged_with_step11_imports():
    """Importing / using the step-11 code leaves the default SFAN forward bit-identical (step-10 golden file; off the
    recording platform within the forward tolerance of tests/_golden.py)."""
    if not GOLDEN.exists():
        pytest.skip("golden file missing")
    from _golden import assert_golden
    from test_step10_feedback import GOLDEN_PLATFORM, golden_outputs

    m = _model()
    phi, tc, ta, y0, _ = synthetic_inputs(2, 5, torch.float64, seed=1)
    start_rule_state(m, phi[:, 0], tc[:, 0], ta[:, 0], y0, -1.0, 3.0, True)    # exercise the hooks first
    ref = np.load(GOLDEN)
    new = golden_outputs()
    assert set(ref.files) == set(new)
    for k in ref.files:
        assert_golden(new[k], ref[k], "forward", GOLDEN_PLATFORM, k)
