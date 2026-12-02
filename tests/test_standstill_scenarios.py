"""Step 26: the scenario study of the standstill conditions (``scripts/26_standstill_scenarios.py``).
Synthetic, fast, no data file."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys

import numpy as np
import pytest
import torch

from thermal.data.features import physical_scaling_stats
from thermal.data.load import COLUMNS, REPO_ROOT
from thermal.data.packing import prepare_profile
from thermal.eval import saved_state as ss
from thermal.models import lptn
from thermal.models.sfan import SFAN, SFANConfig


def _load():
    name = "step26_standstill_scenarios_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "26_standstill_scenarios.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S = _load()
C = {n: i for i, n in enumerate(COLUMNS)}
V3D = REPO_ROOT / "configs" / "model" / "sfan_v3d.yaml"
TEST_C = (16, 20, 48, 53, 60)


def v3d_model(seed: int = 3) -> SFAN:
    """A random v3d model in float64 (as tests/test_saved_state.py)."""
    cfg = SFANConfig.from_dict(SFANConfig.from_yaml(V3D).to_dict())
    torch.manual_seed(0)
    m = SFAN(cfg).double().eval()
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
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
    return m


def synthetic_raw(n_run: int = 1300, n_stop: int = 1250, n_end: int = 50, seed: int = 0) -> np.ndarray:
    """Raw [T, 12]: running, an exact standstill of ``n_stop`` samples, running; rotor rising while running."""
    rng = np.random.default_rng(seed)
    T = n_run + n_stop + n_end
    t = np.arange(T)
    raw = np.zeros((T, len(COLUMNS)))
    raw[:, C["i_d"]] = -40.0 + 10.0 * np.sin(t / 37.0) + rng.normal(0, 1, T)
    raw[:, C["i_q"]] = 80.0 + 30.0 * np.sin(t / 53.0) + rng.normal(0, 1, T)
    raw[:, C["u_d"]] = -30.0 + 5.0 * np.cos(t / 41.0)
    raw[:, C["u_q"]] = 60.0 + 10.0 * np.sin(t / 29.0)
    raw[:, C["motor_speed"]] = 2000.0 + 500.0 * np.sin(t / 61.0)
    raw[:, C["torque"]] = 50.0
    raw[:, C["coolant"]], raw[:, C["ambient"]] = 45.0, 25.0
    raw[:, C["pm"]] = 50.0 + 20.0 * np.minimum(t, n_run) / n_run
    raw[:, C["stator_winding"]] = 60.0 + 10.0 * np.sin(t / 400.0)
    raw[:, C["stator_tooth"]], raw[:, C["stator_yoke"]] = 55.0, 50.0
    for k in ("u_d", "u_q", "i_d", "i_q", "motor_speed", "torque"):
        raw[n_run:n_run + n_stop, C[k]] = 0.0
    return raw


def pb4_net(seed: int = 0, no_ambient: bool = False) -> lptn.LPTN:
    net = lptn.LPTN("pb4")
    lptn.init_parameters(net, seed)
    if no_ambient:
        with torch.no_grad():
            for e, (_, b) in enumerate(net.spec.bnd_edges):
                if net.spec.boundaries[b] == "ambient":
                    net.a[net.n_pairs + e] = -1e4          # exp(a) = 0: no conductance to the ambient
    return net.eval()


def heat_mean(net: lptn.LPTN, X: torch.Tensor) -> torch.Tensor:
    """Capacity-weighted mean temperature [B, T]."""
    cap = net.capacities().detach()
    return (X * cap).sum(-1) / cap.sum()


# ----------------------------------------------------------------------------------------------
# (a) part A: c = 1 gives zero error; the scenario truth is the direct hold over T / c
# ----------------------------------------------------------------------------------------------
def test_part_a_c1_zero_error_and_ladder_equals_direct_hold():
    model = v3d_model(5)
    stats = physical_scaling_stats()
    raw = synthetic_raw(n_run=400, n_stop=0, n_end=0)
    inp = prepare_profile(raw, 1, stats)
    out = ss.continuous_run(model, inp, "oracle-lsq", torch.float64)
    _, tc, ta = ss.inputs_tensors(inp, dtype=torch.float64)
    k = 350
    st = ss.state_at(model, out, tc, ta, k)
    tcv, tav = float(inp.temps[k, 0]), float(inp.temps[k, 1])
    ns = S.hold_lengths(t_grid_a=(5,), c_grid=(1, 2, 3, 4, 8), t_grid_b=())
    assert ns == [0, 75, 150, 200, 300, 600]
    outs = S.estimator_outputs(model, st, stats, ns, tcv, tav)
    e1 = S.part_a_errors(outs, 5, 1)
    assert np.array_equal(e1["product"], np.zeros(4))                      # c = 1: product rule exact
    assert np.array_equal(S.part_a_errors(outs, 5, 8)["conservative"], np.zeros(4))
    assert np.abs(S.part_a_errors(outs, 5, 2)["product"]).max() > 0.0      # a slower clock is a different scenario
    ladder = S.hold_ladder(model, st, stats, ns, tcv, tav)
    for n in ns:                                                           # truth over T / c = the direct hold_idle
        direct = ss.hold_idle(model, st, stats, n, tcv, tav, tcv, tav, "keyoff")
        assert ss.states_equal(ladder[n], direct, atol=0.0)
    rows = [{"pid": 1, "kind": "H", "k": k, "outputs": np.stack([outs[n] for n in ns])}]
    summ = S.part_a_summary([rows, rows, rows], ns, c_grid=(1, 2), t_grid=(5,))
    cell = summ["product"]["H"]["rotor"]["c1"]["T5"]
    assert cell["mean_over_seeds"] == {"mean": 0.0, "min": 0.0, "max": 0.0}
    assert summ["product"]["D"]["rotor"]["c2"]["T5"]["per_seed"][0]["n"] == 0


def test_hold_steps_divisible_on_the_fixed_grids_and_refused_otherwise():
    for t in S.T_GRID_A_MIN:
        for c in S.C_GRID + (S.K_CONS,):
            assert S.hold_steps(t, c) * c == S.steps_of(t)
    with pytest.raises(ValueError):
        S.hold_steps(0.5, 7)                                               # 60 steps, not divisible by 7


# ----------------------------------------------------------------------------------------------
# (b) one first-order lag: the largest under-estimate is 0.25 (c = 2) and 0.385 (c = 3) of the excess
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("c, share", [(2, 0.25), (3, 0.385)])
def test_single_lag_largest_underestimate(c, share):
    t_min = 60.0
    tau_s = t_min * 60.0 / (c * math.log(c) / (c - 1.0))     # T is the maximizing time t = tau c ln(c) / (c - 1)
    y_inf, excess = 30.0, 10.0

    def lag(t_grid):
        ns = S.hold_lengths(t_grid_a=t_grid, c_grid=(1, c), t_grid_b=())
        return {n: np.full(4, y_inf + excess * math.exp(-n * S.TS / tau_s)) for n in ns}

    e = S.part_a_errors(lag((t_min,)), t_min, c)["product"]
    assert np.all(e < 0.0)                                                 # the product rule under-estimates
    assert abs(-float(e[0]) / excess - share) < 1e-3
    for t_other in (0.8 * t_min, 1.2 * t_min):                             # smaller away from the maximizing time
        e2 = S.part_a_errors(lag((t_other,)), t_other, c)["product"]
        assert -float(e2[0]) < -float(e[0])


# ----------------------------------------------------------------------------------------------
# (c) the network: kappa = 0 without ambient path conserves heat; kappa = 1 cools toward the coolant
# ----------------------------------------------------------------------------------------------
def test_network_kappa0_conserves_heat_and_kappa1_cools():
    net = pb4_net(0, no_ambient=True)
    temps = np.array([[95.0, 80.0, 70.0, 60.0], [70.0, 90.0, 75.0, 65.0]])
    tc, ta = np.array([40.0, 45.0]), np.array([25.0, 20.0])
    batch = S.idle_batch(temps, tc, ta)
    assert float(batch.basis.abs().max()) == 0.0 and float(batch.nabs.abs().max()) == 0.0   # zero losses
    X0 = S.standstill_network(net, batch, 0.0, 2400)
    assert X0.shape == (2, 2401, 4)
    torch.testing.assert_close(X0[:, 0], torch.as_tensor(temps, dtype=X0.dtype), rtol=0, atol=0)
    h = heat_mean(net, X0)
    assert float((h - h[:, :1]).abs().max()) < 1e-9                        # heat content conserved
    spread = X0.max(-1).values - X0.min(-1).values
    assert bool((spread[:, -1] < spread[:, 0]).all())                      # the nodes approach each other
    X1 = S.standstill_network(net, batch, 1.0, 2400)
    h1 = heat_mean(net, X1)
    assert bool((torch.diff(h1, dim=1) <= 1e-12).all()) and bool((h1[:, -1] < h1[:, 0] - 1.0).all())
    dev = (X1 - torch.as_tensor(tc, dtype=X1.dtype)[:, None, None]).abs().max(-1).values
    assert bool((dev[:, -1] < dev[:, 0]).all())                            # toward the coolant


def test_kappa_scales_only_the_coolant_conductances_and_kappa1_is_simulate():
    net = pb4_net(1)
    rng = np.random.default_rng(1)
    T = 40
    nabs = torch.as_tensor(rng.uniform(0, 1, (1, T)))
    tbnd = torch.as_tensor(np.stack([rng.uniform(30, 60, T), rng.uniform(15, 30, T)], -1)[None])
    basis = torch.as_tensor(rng.uniform(0, 1, (1, T, 6)))
    kappa = 0.3
    net2 = copy.deepcopy(net)
    with torch.no_grad():
        for e, (_, b) in enumerate(net2.spec.bnd_edges):
            if net2.spec.boundaries[b] == "coolant":
                net2.a[net2.n_pairs + e] += math.log(kappa)
    with torch.no_grad():
        A, b = S.kappa_system(net, nabs, tbnd, basis, kappa)
        A2, b2 = net2.system(nabs, tbnd, basis)
    torch.testing.assert_close(A, A2, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(b, b2, rtol=1e-12, atol=1e-12)
    sess = lptn.Session(3, nabs[0].numpy(), tbnd[0].numpy(), basis[0].numpy(), rng.uniform(40, 90, (T, 4)))
    batch = lptn.make_batch([sess])
    with torch.no_grad():
        assert torch.equal(S.network_rollout(net, batch, 1.0), net.simulate(batch, "measured"))


# ----------------------------------------------------------------------------------------------
# (d) the session guard
# ----------------------------------------------------------------------------------------------
def test_session_guard_refuses_test_identifiers():
    with pytest.raises(S.TestSessionRefused):
        S.refuse_test_sessions([2, 3, 16], TEST_C)
    S.refuse_test_sessions([2, 3, 71], TEST_C)
    roles = {"train": (3, 2), "val": (71,), "hpo": (58,), "test": TEST_C}
    assert S.fold_sessions(roles, TEST_C) == {"train": (2, 3), "val": (71,)}
    with pytest.raises(S.TestSessionRefused):
        S.fold_sessions({**roles, "train": (2, 3, 48)}, TEST_C)
    with pytest.raises(S.TestSessionRefused):
        S.fold_sessions({**roles, "val": (60,)}, TEST_C)
    with pytest.raises(S.TestSessionRefused):
        S.fold_sessions({**roles, "test": (16, 20)}, TEST_C)               # not the fold's expected test sessions


# ----------------------------------------------------------------------------------------------
# (e) the key-off rules
# ----------------------------------------------------------------------------------------------
def test_keyoff_rules_pick_expected_samples_and_skip_first_ten_minutes():
    T = 3000
    rotor, winding = np.full(T, 50.0), np.full(T, 60.0)
    rotor[100] = 120.0                         # hottest rotor inside the first 10 min: left out
    winding[50] = 300.0                        # largest winding - rotor inside the first 10 min: left out
    rotor[2000] = rotor[2001] = 90.0           # H: first of a tie
    winding[2500] = 100.0                      # D: 100 - 50 = 50 K
    assert S.keyoff_instants(rotor, winding) == {"H": 2000, "D": 2500}
    assert S.keyoff_instants(rotor[:1200], winding[:1200]) == {}            # nothing after the first 10 min
    assert S.keyoff_instants(rotor[:1201], winding[:1201]) == {"H": 1200, "D": 1200}


# ----------------------------------------------------------------------------------------------
# the gate and the whole record on synthetic models (no data file)
# ----------------------------------------------------------------------------------------------
def test_gate_is_the_mean_of_event_means():
    ev = [S.event_stats(np.full(1000, 1.0), np.zeros(1000)), S.event_stats(np.full(10, 3.0), np.zeros(10))]
    g = S.gate_summary([ev, ev, ev])
    assert g["gate_value_k"] == pytest.approx(2.0) and g["passed"]
    assert g["per_seed"][0]["pooled_mae_not_the_gate"] == pytest.approx(1030.0 / 1010.0)   # sample-pooled, not 2.0
    bad = [S.event_stats(np.full(10, 2.5), np.zeros(10))]
    assert not S.gate_summary([bad, bad, bad])["passed"]
    assert not S.gate_summary([[], [], []])["passed"]


def test_synthetic_record_end_to_end():
    model, net = v3d_model(7), pb4_net(2)
    stats = physical_scaling_stats()
    raw = synthetic_raw()
    inst, segs = S.session_events(raw, 9)
    assert set(inst) == {"H", "D"} and len(segs) == 1 and segs[0].off_steps == 1249
    grids = {**S.default_grids([]), "c": [1, 2], "T_part_a_min": [5], "kappa": [1.0, 0.0], "T_part_b_min": [5, 10],
             "horizon_part_b_min": 20}
    ns = S.hold_lengths(t_grid_a=(5,), c_grid=(1, 2), t_grid_b=(5, 10))
    grids["hold_steps"] = ns
    instants = S.instant_rows(9, "train", raw, inst)
    by_k, holds = S.estimator_session(model, raw, 9, stats, inst, segs, ns, dtype=torch.float64)
    assert holds[0]["grid"] == list(range(0, 1250, 60))
    rows_c, e_net, e_grid, e_est = S.check_rows_of(S.check_events(net, raw, 9, segs), holds)
    est_rows = [by_k[i["k"]] for i in instants]
    pa = [{"pid": i["pid"], "kind": i["kind"], "k": i["k"], "outputs": o} for i, o in zip(instants, est_rows)]
    pb = S.part_b_seed(net, instants, est_rows, ns, kappas=(1.0, 0.0), t_grid=(5, 10), horizon_min=20)
    row = pb["kappa0"]["instants"][0]
    assert row["peak_k"] >= 0.0 and 0.0 <= row["t_peak_min"] <= 20.0
    assert row["eT"][0] == pytest.approx(row["rotor_net_at_T"][0] * -1 + by_k[row["k"]][ns.index(600), 0])
    plan = {"train": (9,), "val": ()}
    head = {"time": "t", "command": "python -I -B scripts/26_standstill_scenarios.py", "git_commit": None,
            "files": {}}
    rec = S.clean(S.assemble_record(head, grids, plan, instants, [pa] * 3, [pb] * 3, [rows_c] * 3, [e_net] * 3,
                                    [e_grid] * 3, [e_est] * 3))
    json.dumps(rec, allow_nan=False)
    assert ("part_b" in rec) != ("part_b_not_to_be_used" in rec)
    assert rec["check"]["gate"]["passed"] == (rec["check"]["gate"]["gate_value_k"] <= 2.0)
    md = S.render_md(rec)
    assert "Part A" in md and "Part B" in md and "validation" not in md.lower()
