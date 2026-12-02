"""Step 24: the tests that must exist before any run of the LPTN baseline -- ``thermal.models.lptn`` and
``scripts/24_lptn_ekf.py`` -- on synthetic data only (no dataset file is opened; the stage tests build their own
small caches, run folders and stored predictions under the pytest temporary directory).

the specification list -> test:
  exact step against a fine-step integration (constant input)   test_exact_step_matches_fine_step_integration
  heat balance (equal temperatures, zero loss, stay equal)       test_heat_balance_equal_temperatures_stay_equal
  filter against a textbook Kalman recursion (random LTV)        test_filter_matches_textbook_kalman_random_ltv
  filter against the open loop as r grows (P_0, Q fixed)         test_filter_tends_to_open_loop_as_r_grows
  augmented transition of K2                                     test_k2_augmented_transition
  time line of both starts (z_0 used once)                       test_time_line_measured_start,
                                                                 test_time_line_zero_start
  gradient of the loss against finite differences                test_loss_gradient_matches_finite_differences
  equilibrium start of pb4                                       test_equilibrium_start_pb4
  selection traversal on made-up numbers                         test_selection_traversal_made_up_numbers
  the development read loads no test cycle / session (guard a)   test_loader_guard_refuses_test_profiles,
                                                                 test_stages_before_test_read_load_no_test_profile
  the test-read refusals and its marker (guard b)                test_test_read_go_file_and_read_marker
plus: test_conductance_matrix_symmetric_psd, test_zero_loss_constant_boundary_converges, and smaller checks.

the specification (the comparison rows) -> test:
  the sensor arm named by the comparator file, others refused    test_comparator_sensor_arm_accepted_and_refused
  dev-read without a comparator file: pending, nothing opened    test_dev_read_without_comparator_file_is_pending
  dev-read with a comparator file: markers, then the named arm   test_dev_read_comparator_file_and_twin_markers
  the signed-residue rows copied, no verdict changed             test_signed_rows_pass_through_and_change_no_verdict
  the default SFAN root                                          test_default_sfan_root
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from thermal.models import lptn as L

torch.set_num_threads(2)
REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "24_lptn_ekf.py"


def _load():
    import sys

    spec = importlib.util.spec_from_file_location("s24_lptn_ekf", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                       # the script's dataclasses resolve their module by name
    spec.loader.exec_module(mod)
    return mod


s24 = _load()


def model_of(name: str, seed: int = 0) -> L.LPTN:
    m = L.LPTN(name)
    L.init_parameters(m, seed)
    return m


def synth_session(spec: L.NetworkSpec, T: int, rng: np.random.Generator, pid: int = 1) -> L.Session:
    """Random but plausible inputs and labels of one session."""
    M, nb, m = len(spec.basis), len(spec.boundaries), len(spec.measured)
    nabs = np.abs(np.sin(np.linspace(0, 3, T)) * 0.6 + rng.normal(0, 0.05, T))
    basis = np.abs(rng.normal(0.3, 0.2, (T, M)))
    tbnd = 25.0 + np.cumsum(rng.normal(0, 0.05, (T, nb)), axis=0)
    y = 40.0 + np.cumsum(rng.normal(0, 0.2, (T, m)), axis=0)
    z = y[:, spec.measured.index(spec.sensor)] + rng.normal(0, 0.1, T) if spec.sensor else None
    return L.Session(pid, nabs, tbnd, basis, y, z)


# ----------------------------------------------------------------------------------------------
# the network
# ----------------------------------------------------------------------------------------------
def test_parameter_counts_of_plan_70_1():
    assert {n: model_of(n).n_parameters() for n in L.SPECS} == {"rw2": 18, "rw3": 31, "pb4": 56}
    assert {n: s.n_params for n, s in L.SPECS.items()} == {"rw2": 18, "rw3": 31, "pb4": 56}


@pytest.mark.parametrize("name", ["rw2", "rw3", "pb4"])
def test_exact_step_matches_fine_step_integration(name):
    """One exact step and 20 chained exact steps against RK4 with 400 sub-steps per step, constant input."""
    m = model_of(name, 3)
    with torch.no_grad():
        m.k.add_(1.5)                                  # larger losses: a visible copper feedback
    rng = np.random.default_rng(5)
    nb, M = len(m.spec.boundaries), len(m.spec.basis)
    nabs = torch.tensor([0.4], dtype=torch.float64)
    tbnd = torch.tensor([[30.0, 22.0][:nb]], dtype=torch.float64)
    basis = torch.tensor(np.abs(rng.normal(0.5, 0.3, (1, M))))
    A, b = m.system(nabs, tbnd, basis)
    Phi, Gamma = L.step_matrices(A, b, m.spec.ts_s)
    A_, b_ = A[0].detach().numpy(), b[0].detach().numpy()
    x0 = 30.0 + rng.normal(0, 8, m.spec.n)

    def rk4(x, h, n):
        f = lambda v: A_ @ v + b_                      # noqa: E731
        for _ in range(n):
            k1 = f(x)
            k2 = f(x + 0.5 * h * k1)
            k3 = f(x + 0.5 * h * k2)
            k4 = f(x + h * k3)
            x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    ts = m.spec.ts_s
    x1 = Phi[0].detach().numpy() @ x0 + Gamma[0].detach().numpy()
    np.testing.assert_allclose(x1, rk4(x0, ts / 400, 400), rtol=0, atol=1e-10)
    x = x0.copy()
    for _ in range(20):
        x = Phi[0].detach().numpy() @ x + Gamma[0].detach().numpy()
    np.testing.assert_allclose(x, rk4(x0, ts / 400, 20 * 400), rtol=0, atol=1e-9)


@pytest.mark.parametrize("name", ["rw2", "rw3", "pb4"])
def test_heat_balance_equal_temperatures_stay_equal(name):
    """Every node at the boundary temperature(s), zero losses, a varying speed: the state stays there."""
    m = model_of(name, 1)
    T, nb, M = 400, len(m.spec.boundaries), len(m.spec.basis)
    rng = np.random.default_rng(2)
    sess = L.Session(1, np.abs(rng.normal(0.5, 0.4, T)), np.full((T, nb), 37.5), np.zeros((T, M)),
                     np.full((T, len(m.spec.measured)), 37.5), np.full(T, 37.5) if m.spec.sensor else None)
    b = L.make_batch([sess])
    with torch.no_grad():
        X = m.simulate(b, "measured")
    assert float((X - 37.5).abs().max()) < 1e-10


@pytest.mark.parametrize("name", ["rw2", "rw3", "pb4"])
def test_conductance_matrix_symmetric_psd(name):
    rng = np.random.default_rng(11)
    for seed in range(5):
        m = model_of(name, seed)
        with torch.no_grad():
            m.a.copy_(torch.as_tensor(rng.normal(0, 2, m.a.shape)))
            m.b.copy_(torch.as_tensor(rng.normal(0, 2, m.b.shape)))
        nabs = torch.as_tensor(np.abs(rng.normal(0, 1, 50)))
        Lm, G = m.matrices(nabs)
        assert torch.allclose(Lm, Lm.transpose(-1, -2), rtol=0, atol=0)
        lam = torch.linalg.eigvalsh(Lm.detach())
        assert float(lam.min()) > -1e-12 * float(lam.abs().max())
        # the pair part alone is a Laplacian (rows sum to zero); with the boundary conductances on the diagonal the
        # row sums equal the boundary coupling G summed over the boundaries
        torch.testing.assert_close(Lm.sum(-1), G.sum(-1), rtol=1e-12, atol=1e-12)
        g = m.conductances(nabs)
        assert bool((g > 0).all())
        g2 = m.conductances(nabs + 0.3)
        assert bool((g2 >= g).all())                    # non-decreasing in speed


@pytest.mark.parametrize("name", ["rw2", "rw3", "pb4"])
def test_zero_loss_constant_boundary_converges(name):
    m = model_of(name, 4)
    with torch.no_grad():
        m.c.sub_(math.log(20.0))                        # 20 times faster: a short test
    nb, M = len(m.spec.boundaries), len(m.spec.basis)
    with torch.no_grad():
        lam = torch.linalg.eigvalsh(m.symmetric_form(torch.full((1,), 0.3, dtype=torch.float64),
                                                     torch.zeros(1, M, dtype=torch.float64)))
    slowest = 1.0 / float(-lam.max())
    T = int(40 * slowest / m.spec.ts_s) + 10            # 40 times the slowest time constant
    assert T < 60_000
    sess = L.Session(1, np.full(T, 0.3), np.full((T, nb), 21.0), np.zeros((T, M)),
                     np.tile(np.array([70.0, 60.0, 55.0, 50.0][:len(m.spec.measured)]), (T, 1)),
                     np.full(T, 60.0) if m.spec.sensor else None)
    b = L.make_batch([sess])
    with torch.no_grad():
        X = m.simulate(b, "measured")
    assert float((X[:, -1] - 21.0).abs().max()) < 1e-6
    assert float((X[:, 0] - 21.0).abs().min()) > 1.0


def test_copper_feedback_matches_heat_balance():
    """A_t x + b_t equals the heat balance with P_w = softplus(k) i^2 (1 + alpha (T_w - 20)) at the winding node."""
    m = model_of("pb4", 2)
    rng = np.random.default_rng(3)
    nabs = torch.tensor([0.37], dtype=torch.float64)
    tbnd = torch.tensor([[33.0, 24.0]], dtype=torch.float64)
    basis = torch.as_tensor(np.abs(rng.normal(0.4, 0.2, (1, 6))))
    x = torch.as_tensor(rng.normal(60, 10, (1, 4)))
    A, b = m.system(nabs, tbnd, basis)
    lhs = (A[0] @ x[0] + b[0]).detach()
    Lm, G = m.matrices(nabs)
    w = torch.nn.functional.softplus(m.k).detach()
    P = (basis[0] @ w.T).clone()
    wi, ci = m.spec.index("W"), m.spec.basis.index("is2")
    P[wi] += w[wi, ci] * basis[0, ci] * L.ALPHA_CU * (x[0, wi] - 20.0)
    rhs = (-Lm[0] @ x[0] + G[0] @ tbnd[0] + P) / m.capacities()
    torch.testing.assert_close(lhs, rhs.detach(), rtol=1e-12, atol=1e-12)


def test_equilibrium_start_pb4():
    m = model_of("pb4", 6)
    rng = np.random.default_rng(7)
    sess = synth_session(m.spec, 50, rng)
    sess.tbnd[0] = [31.0, 19.0]
    sess.basis[:] = 0.0
    sess.tbnd[:] = sess.tbnd[0]
    sess.nabs[:] = sess.nabs[0]
    b = L.make_batch([sess])
    with torch.no_grad():
        x0 = m.start_state(b, "zero")
        Lm, G = m.matrices(b.nabs[:, 0])
        resid = Lm[0] @ x0[0] - G[0] @ b.tbnd[0, 0]
        assert float(resid.abs().max()) < 1e-10
        assert bool(((x0 > 19.0) & (x0 < 31.0)).all())
        X = m.simulate(b, "zero")                       # zero losses, constant inputs: a fixed point
        assert float((X - x0[:, None]).abs().max()) < 1e-9
        for name in ("rw2", "rw3"):                     # one boundary: the equilibrium is T_c(0)
            mr = model_of(name, 1)
            br = L.make_batch([synth_session(mr.spec, 5, rng)])
            torch.testing.assert_close(mr.start_state(br, "zero"),
                                       br.tbnd[:, 0, :1].expand(-1, mr.spec.n), rtol=0, atol=1e-10)


def test_measured_start_and_hidden_node():
    m = model_of("rw3", 0)
    with torch.no_grad():
        m.l.fill_(0.4)
    rng = np.random.default_rng(8)
    b = L.make_batch([synth_session(m.spec, 5, rng, 1), synth_session(m.spec, 5, rng, 2)])
    with torch.no_grad():
        x0 = m.start_state(b, "measured")
    torch.testing.assert_close(x0[:, :2], b.y[:, 0])
    lam = 1.0 / (1.0 + math.exp(-0.4))
    torch.testing.assert_close(x0[:, 2], b.tbnd[:, 0, 0] + lam * (b.y[:, 0, 1] - b.tbnd[:, 0, 0]))


def test_loss_gradient_matches_finite_differences():
    """torch.autograd.gradcheck of the identification loss (mean squared error of the measured nodes) with respect
    to every parameter, measured start (rw3: the hidden node's start fraction too) and zero start (pb4)."""
    rng = np.random.default_rng(9)
    for name, kind in (("rw3", "measured"), ("pb4", "zero"), ("rw2", "measured")):
        m = model_of(name, 2)
        b = L.make_batch([synth_session(m.spec, 7, rng, 1), synth_session(m.spec, 5, rng, 2)])
        names = [n for n, _ in m.named_parameters()]
        buffers = dict(m.named_buffers())

        def loss(*params, m=m, b=b, names=names, kind=kind):
            X = torch.func.functional_call(m, {**dict(zip(names, params)), **buffers}, (b, kind))
            e = (X[..., m.meas_idx] - b.y) * b.mask.unsqueeze(-1)
            return (e * e).sum() / (b.mask.sum() * len(m.meas_idx))

        params = tuple(p.detach().clone().requires_grad_(True) for p in m.parameters())
        assert torch.autograd.gradcheck(loss, params, eps=1e-6, atol=1e-5, rtol=1e-4)


def test_session_features_on_a_synthetic_row():
    from thermal.data.external import RWTH_COLUMNS
    from thermal.data.load import COLUMNS

    T = 6
    raw = np.zeros((T, len(RWTH_COLUMNS)), dtype=np.float32)
    c = {n: j for j, n in enumerate(RWTH_COLUMNS)}
    raw[:, c["i"]] = 300.0
    raw[:, c["motor_speed"]] = -3250.0
    raw[:, c["coolant"]] = 25.0
    raw[:, c["rotor"]] = 50.0
    raw[:, c["stator"]] = [40.0, 45.0, 45.0, 45.0, 30.0, 30.0]
    s = L.rwth_session(raw, 7)
    np.testing.assert_allclose(s.basis[0], [0.25, 0.25, 0.5, 0.25, 0.125])
    np.testing.assert_allclose(s.nabs, 0.5)
    np.testing.assert_allclose(s.z, [40.0, 42.0, 44.0, 45.0, 43.0, 41.0])   # the 2-K slew limiter
    np.testing.assert_allclose(s.y[:, 1], raw[:, c["stator"]])
    rawp = np.zeros((T, len(COLUMNS)), dtype=np.float32)
    cp = {n: j for j, n in enumerate(COLUMNS)}
    rawp[:, cp["i_d"]], rawp[:, cp["i_q"]] = -222.0, 296.0                  # |i| = 370 A
    rawp[:, cp["u_d"]], rawp[:, cp["u_q"]] = 81.0, 108.0                    # |u| = 135 V
    rawp[:, cp["motor_speed"]] = 300.0                                      # n = n0
    sp = L.pb_session(rawp, 3)
    n0 = 300.0 / 6500.0
    np.testing.assert_allclose(sp.basis[0], [1.0, 1.0, n0 / (2 * n0 * n0), n0 ** 2, n0, n0 ** 2], rtol=1e-6)


def test_cut_windows():
    rng = np.random.default_rng(1)
    s = synth_session(L.SPECS["pb4"], 2 * 7 + 1, rng)
    w = L.cut_windows(s, 7)
    assert [x.T for x in w] == [7, 7]                   # a 1-sample remainder is dropped
    assert [x.start for x in w] == [0, 7]
    np.testing.assert_array_equal(w[1].y, s.y[7:14])
    s2 = synth_session(L.SPECS["pb4"], 2 * 7 + 2, rng)
    assert [x.T for x in L.cut_windows(s2, 7)] == [7, 7, 2]


def test_cosine_lr_and_continuation_rule():
    assert L.cosine_lr(0, 1200, 3e-2, 1e-3) == pytest.approx(3e-2)
    assert L.cosine_lr(1199, 1200, 3e-2, 1e-3) == pytest.approx(1e-3)
    rng = np.random.default_rng(4)
    m = model_of("rw2", 0)
    sp = m.spec
    tr = L.make_batches([synth_session(sp, 20, rng, p) for p in (1, 2)])
    va = L.make_batches([synth_session(sp, 15, rng, 3)])
    st = L.FitSettings().smoke(5)
    res = L.fit(m, tr, va, st)
    want = res["losses"][5] < 0.99 * res["losses"][st.compare_epoch]
    assert res["continued"] == want
    assert res["epochs_run"] == (10 if want else 5)
    vals = [r["val_rotor_mse"] for r in res["history"] if "val_rotor_mse" in r]
    assert vals and res["best_val_rotor_mse"] == min(vals)


STABILITY_KEYS = {"max_eigenvalue_per_s", "n_samples_eigenvalue_nonneg", "n_samples", "unstable_at_some_sample"}


def test_stability_report_equals_direct_eigenvalues_of_real_samples():
    """``stability`` against the largest eigenvalue of the symmetric form computed sample by sample with
    numpy over the real samples only: two batches (the first with two sessions of different length, so padded), every
    sample stable, then a large copper feedback at some real samples (an eigenvalue >= 0) and a larger one written
    into the padded samples (which the mask must exclude from the maximum and the count)."""
    m = model_of("pb4", 4)
    cu = m.cu_idx
    rng = np.random.default_rng(30)
    sess = [synth_session(m.spec, 90, rng, 1), synth_session(m.spec, 61, rng, 2), synth_session(m.spec, 40, rng, 3)]

    def largest(nabs: np.ndarray, basis: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            S = m.symmetric_form(torch.as_tensor(nabs), torch.as_tensor(basis)).numpy()
        return np.array([np.linalg.eigvalsh(St)[-1] for St in S])

    def check(batches: list[L.Batch], sessions: list[L.Session]) -> tuple[dict, np.ndarray]:
        rep = L.stability(m, batches)
        lam = np.concatenate([largest(s.nabs, s.basis) for s in sessions])
        assert np.abs(lam).min() > 1e-8                   # no sample at zero: the count is well defined
        assert set(rep) == STABILITY_KEYS
        assert rep["n_samples"] == lam.size == sum(s.T for s in sessions)
        assert rep["max_eigenvalue_per_s"] == pytest.approx(float(lam.max()), rel=1e-12, abs=0)
        assert rep["n_samples_eigenvalue_nonneg"] == int((lam >= 0).sum())
        assert rep["unstable_at_some_sample"] is bool((lam >= 0).any())
        return rep, lam

    rep, lam = check([L.make_batch(sess[:2]), L.make_batch(sess[2:])], sess)
    assert rep["n_samples"] == 191 and rep["n_samples_eigenvalue_nonneg"] == 0 and lam.max() < 0
    hot = [L.Session(s.pid, s.nabs, s.tbnd, s.basis.copy(), s.y, s.z) for s in sess]
    hot[0].basis[10:20, cu] = 1e5
    hot[1].basis[-1, cu] = 1e5                            # the last real sample of the shorter session
    hot[2].basis[0, cu] = 1e5
    batches = [L.make_batch(hot[:2]), L.make_batch(hot[2:])]
    assert float(batches[0].mask[1].sum()) == 61.0
    batches[0].basis[1, 61:, cu] = 1e6                    # the padded samples: larger eigenvalues still
    pad_max = float(largest(batches[0].nabs[1, 61:].numpy(), batches[0].basis[1, 61:].numpy()).max())
    rep, lam = check(batches, hot)
    assert rep["n_samples_eigenvalue_nonneg"] == 12 and rep["unstable_at_some_sample"] is True
    assert pad_max > rep["max_eigenvalue_per_s"] > 0      # the padding would have changed the maximum


def batch_rows_on(b: L.Batch, rows: slice, device: str | torch.device) -> L.Batch:
    """The windows ``rows`` of a batch, moved to ``device``."""
    def mv(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else t[rows].to(device)

    return L.Batch(b.pids[rows], b.starts[rows], b.lengths[rows], mv(b.nabs), mv(b.tbnd), mv(b.basis), mv(b.y),
                   mv(b.mask), mv(b.z))


def stability_on_device_and_processor(device: str, n_full: int, T: int, short: tuple[int, ...],
                                      chunk: int = 16) -> tuple[dict, dict, int, L.Batch]:
    """``stability`` of pb4 for one batch on ``device`` (``n_full`` windows of ``T`` steps and windows of the lengths
    ``short``, made-up inputs, some samples with a copper feedback large enough for an eigenvalue >= 0, the last
    sample of the last window among them), and the same report with the model and the batch moved to the processor
    (the batch in slices of ``chunk`` windows, to bound the memory). Returns both reports, the number of real samples
    and the batch."""
    model = model_of("pb4", 5)
    cu = model.cu_idx
    rng = np.random.default_rng(32)
    lengths = [T] * n_full + list(short)
    sessions = []
    for k, n in enumerate(lengths):
        s = synth_session(model.spec, n, rng, k + 1)
        if k % 20 == 0:
            s.basis[::997, cu] = 1e5
        sessions.append(s)
    sessions[-1].basis[-1, cu] = 1e5
    b = L.make_batch(sessions, device=device)
    del sessions
    rep = L.stability(model.to(device), [b])
    model.cpu()
    ref = L.stability(model, [batch_rows_on(b, slice(i, i + chunk), "cpu") for i in range(0, len(lengths), chunk)])
    return rep, ref, sum(lengths), b


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")
def test_stability_on_a_card_at_the_size_of_a_pb4_run():
    """the specification and 5: on a card the report for one batch of the size of a Paderborn run (107 windows of
    14,400 steps and two shorter ones, 1.57 million 4-by-4 matrices; the card's batched solver refused a batch of this
    size) returns, counts every real sample, and agrees with the same report on the processor."""
    rep, ref, n_real, b = stability_on_device_and_processor("cuda", 107, L.WINDOW_STEPS, (9_000, 2))
    assert b.nabs.is_cuda and b.basis.is_cuda and b.mask.is_cuda
    assert tuple(b.basis.shape) == (109, L.WINDOW_STEPS, 6)
    assert set(rep) == set(ref) == STABILITY_KEYS
    assert rep["n_samples"] == ref["n_samples"] == n_real == 107 * L.WINDOW_STEPS + 9_002
    assert abs(rep["max_eigenvalue_per_s"] - ref["max_eigenvalue_per_s"]) <= 1e-9
    assert rep["n_samples_eigenvalue_nonneg"] == ref["n_samples_eigenvalue_nonneg"] > 0
    assert rep["unstable_at_some_sample"] is ref["unstable_at_some_sample"] is True


# ----------------------------------------------------------------------------------------------
# the filter
# ----------------------------------------------------------------------------------------------
def textbook_kf(F, g, h, z, x0, P0, r, Q, assim):
    """The textbook Kalman recursion (covariance update P = (I - K h) P^-), numpy, one sequence."""
    T, N = g.shape
    x, P = x0.copy(), P0.copy()

    def upd(x, P, zt):
        S = h @ P @ h + r
        K = P @ h / S
        return x + K * (zt - h @ x), (np.eye(N) - np.outer(K, h)) @ P

    xp = [x.copy()]
    if assim:
        x, P = upd(x, P, z[0])
    xf = [x.copy()]
    for t in range(1, T):
        x = F[t - 1] @ x + g[t - 1]
        P = F[t - 1] @ P @ F[t - 1].T + Q
        xp.append(x.copy())
        x, P = upd(x, P, z[t])
        xf.append(x.copy())
    return np.array(xf), np.array(xp)


@pytest.mark.parametrize("assim", [False, True])
def test_filter_matches_textbook_kalman_random_ltv(assim):
    from scipy.linalg import expm

    rng = np.random.default_rng(12)
    B, T, N = 3, 60, 4
    F = np.empty((B, T, N, N))
    for bb in range(B):
        for t in range(T):
            F[bb, t] = expm(rng.normal(0, 0.3, (N, N)))
    g = rng.normal(0, 1, (B, T, N))
    h = rng.normal(0, 1, N)
    z = rng.normal(0, 2, (B, T))
    x0 = rng.normal(0, 3, (B, N))
    A0 = rng.normal(0, 1, (N, N))
    P0 = A0 @ A0.T + np.eye(N)
    q = np.abs(rng.normal(0.2, 0.1, N))
    r = 0.7
    tt = lambda a: torch.as_tensor(a, dtype=torch.float64)      # noqa: E731
    xf, xp = L.kalman_filter(tt(F), tt(g), tt(h), tt(z), tt(x0), tt(np.broadcast_to(P0, (B, N, N)).copy()), r,
                             tt(q), assim)
    for bb in range(B):
        ef, ep = textbook_kf(F[bb], g[bb], h, z[bb], x0[bb], P0, r, np.diag(q), assim)
        np.testing.assert_allclose(xf[bb].numpy(), ef, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(xp[bb].numpy(), ep, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("start", ["measured", "zero"])
def test_filter_tends_to_open_loop_as_r_grows(start):
    """P_0 and Q held fixed, r growing: estimate F tends to the open loop of the same start."""
    m = model_of("rw3", 5)
    rng = np.random.default_rng(13)
    b = L.make_batch([synth_session(m.spec, 300, rng, 1), synth_session(m.spec, 250, rng, 2)])
    F, g, h = L.filter_system(m, b, "K1")
    with torch.no_grad():
        X = m.simulate(b, start)
        x0 = m.start_state(b, start)
    P0 = torch.diag(torch.tensor([4.0, 4.0, 25.0], dtype=torch.float64)).expand(2, -1, -1).clone()
    qs = torch.tensor([1e-3, 1e-3, 1e-3], dtype=torch.float64)
    gaps = []
    for r in (1e0, 1e4, 1e8, 1e12):
        xf, xp = L.kalman_filter(F, g, h, b.z, x0, P0, r, qs, start == "zero")
        gaps.append(float(((xf - X).abs() * b.mask.unsqueeze(-1)).max()))
    assert all(gaps[i + 1] < gaps[i] for i in range(len(gaps) - 1))
    assert gaps[-1] < 1e-6


def test_k2_augmented_transition():
    m = model_of("rw3", 7)
    rng = np.random.default_rng(14)
    sess = synth_session(m.spec, 120, rng)
    b = L.make_batch([sess])
    F1, g1, h1 = L.filter_system(m, b, "K1")
    F2, g2, h2 = L.filter_system(m, b, "K2")
    n = m.spec.n
    torch.testing.assert_close(F2[..., :n, :n], F1)
    torch.testing.assert_close(g2[..., :n], g1)
    assert float(g2[..., n].abs().max()) == 0.0
    assert torch.equal(F2[..., n, :], torch.cat([torch.zeros(n), torch.ones(1)]).to(F2).expand_as(F2[..., n, :]))
    assert torch.equal(h2, torch.cat([h1, torch.zeros(1, dtype=h1.dtype)]))
    # Psi = the response of x_{t+1} to a unit d held over the step: Gamma(T_c + d) - Gamma(T_c) = Psi d
    d = 2.5
    shifted = L.Session(1, sess.nabs, sess.tbnd + d, sess.basis, sess.y, sess.z)
    bs = L.make_batch([shifted])
    with torch.no_grad():
        A, bb = m.system(bs.nabs, bs.tbnd, bs.basis)
        _, gs = L.step_matrices(A, bb, m.spec.ts_s)
    torch.testing.assert_close(gs - g1, d * F2[..., :n, n], rtol=1e-9, atol=1e-10)
    # the augmented open loop with d held at 2.5 K equals the network's open loop with the coolant shifted
    with torch.no_grad():
        x0 = torch.cat([m.start_state(b, "measured"), torch.full((1, 1), d, dtype=torch.float64)], dim=-1)
        Xa = L.rollout(F2, g2, x0)
        Xs = L.rollout(*L.step_matrices(A, bb, m.spec.ts_s), m.start_state(b, "measured"))
    torch.testing.assert_close(Xa[..., :n], Xs, rtol=1e-10, atol=1e-9)
    torch.testing.assert_close(Xa[..., n], torch.full_like(Xa[..., n], d))
    # K2 with q_d = 0 and P_0 of d = 0 is K1
    x0m, P0m, _ = L.filter_start(m, b, "K1", "measured")
    x02, P02, _ = L.filter_start(m, b, "K2", "measured")
    P02[:, n, n] = 0.0
    q1 = torch.tensor([1e-3, 2e-3, 3e-3], dtype=torch.float64)
    xf1, xp1 = L.kalman_filter(F1, g1, h1, b.z, x0m, P0m, L.R_SENSOR, q1, False)
    xf2, xp2 = L.kalman_filter(F2, g2, h2, b.z, x02, P02, L.R_SENSOR, torch.cat([q1, torch.zeros(1).to(q1)]), False)
    torch.testing.assert_close(xf2[..., :n], xf1, rtol=1e-10, atol=1e-10)
    assert float(xf2[..., n].abs().max()) < 1e-12


def test_time_line_measured_start():
    """Measured start: x_{0|0} = the start, z_0 is not assimilated (changing it changes nothing), t = 1 is one
    prediction with the inputs of step 0 and one update with z_1."""
    m = model_of("rw2", 8)
    rng = np.random.default_rng(15)
    b = L.make_batch([synth_session(m.spec, 40, rng)])
    for variant in ("K1", "K2"):
        F, g, h = L.filter_system(m, b, variant)
        x0, P0, assim = L.filter_start(m, b, variant, "measured")
        assert assim is False
        N = F.shape[-1]
        assert torch.equal(torch.diagonal(P0[0])[:2], torch.full((2,), L.R_SENSOR, dtype=torch.float64))
        if variant == "K2":
            assert float(P0[0, 2, 2]) == L.P0_UNMEASURED and float(x0[0, 2]) == 0.0
        q = torch.full((N,), 1e-3, dtype=torch.float64)
        xf, xp = L.kalman_filter(F, g, h, b.z, x0, P0, L.R_SENSOR, q, assim)
        torch.testing.assert_close(xf[:, 0], x0, rtol=0, atol=0)
        torch.testing.assert_close(xp[:, 0], x0, rtol=0, atol=0)
        z2 = b.z.clone()
        z2[:, 0] += 7.0
        xf2, xp2 = L.kalman_filter(F, g, h, z2, x0, P0, L.R_SENSOR, q, assim)
        torch.testing.assert_close(xf2, xf, rtol=0, atol=0)
        # t = 1 by hand
        x1m = F[0, 0] @ x0[0] + g[0, 0]
        P1m = F[0, 0] @ P0[0] @ F[0, 0].T + torch.diag(q)
        K = P1m @ h / (h @ P1m @ h + L.R_SENSOR)
        torch.testing.assert_close(xp[0, 1], x1m)
        torch.testing.assert_close(xf[0, 1], x1m + K * (b.z[0, 1] - h @ x1m))


def test_time_line_zero_start():
    """Zero start: the prior x_{0|-1} = the zero start with P = sigma0^2 I (and (5 K)^2 for d); z_0 assimilated
    exactly once; estimate P at t = 0 is the prior."""
    m = model_of("rw3", 9)
    rng = np.random.default_rng(16)
    b = L.make_batch([synth_session(m.spec, 40, rng)])
    sig = 6.0
    for variant in ("K1", "K2"):
        F, g, h = L.filter_system(m, b, variant)
        x0, P0, assim = L.filter_start(m, b, variant, "zero", sigma0=sig)
        assert assim is True
        N = F.shape[-1]
        want = [sig ** 2] * 3 + ([L.P0_UNMEASURED] if variant == "K2" else [])
        torch.testing.assert_close(torch.diagonal(P0[0]), torch.tensor(want, dtype=torch.float64))
        with torch.no_grad():
            torch.testing.assert_close(x0[:, :3], m.start_state(b, "zero"))
        q = torch.full((N,), 1e-3, dtype=torch.float64)
        xf, xp = L.kalman_filter(F, g, h, b.z, x0, P0, L.R_SENSOR, q, assim)
        torch.testing.assert_close(xp[:, 0], x0, rtol=0, atol=0)
        K0 = P0[0] @ h / (h @ P0[0] @ h + L.R_SENSOR)
        x00 = x0[0] + K0 * (b.z[0, 0] - h @ x0[0])
        torch.testing.assert_close(xf[0, 0], x00)
        P00 = (torch.eye(N, dtype=torch.float64) - torch.outer(K0, h)) @ P0[0]
        x1m = F[0, 0] @ x00 + g[0, 0]
        P1m = F[0, 0] @ P00 @ F[0, 0].T + torch.diag(q)
        K1 = P1m @ h / (h @ P1m @ h + L.R_SENSOR)
        torch.testing.assert_close(xp[0, 1], x1m)
        torch.testing.assert_close(xf[0, 1], x1m + K1 * (b.z[0, 1] - h @ x1m))   # z_0 not used a second time
        z2 = b.z.clone()
        z2[:, 0] += 7.0
        xf2, _ = L.kalman_filter(F, g, h, z2, x0, P0, L.R_SENSOR, q, assim)
        assert float((xf2[:, 0] - xf[:, 0]).abs().max()) > 1e-3


def test_tune_q_returns_the_lowest_final_objective():
    m = model_of("rw2", 10)
    rng = np.random.default_rng(17)
    b = L.make_batch([synth_session(m.spec, 60, rng, p) for p in (1, 2)])
    F, g, h = L.filter_system(m, b, "K2")
    x0, P0, assim = L.filter_start(m, b, "K2", "measured")
    prob = L.FilterProblem(F, g, h, b.z, x0, P0, assim, b.y[..., 0], b.mask)
    res = L.tune_q([prob], 1.0, iters=4)
    finals = [s["objective_final"] for s in res["starts"]]
    assert [s["q_start"] for s in res["starts"]] == [1e-6, 1e-4, 1e-2]
    assert res["objective"] == min(finals) and len(res["q"]) == 3
    with torch.no_grad():
        direct = float(L.filter_sse(prob, torch.log(torch.tensor(res["q"], dtype=torch.float64)), 1.0)) \
            / float(b.mask.sum())
    assert direct == pytest.approx(res["objective"], rel=1e-12)
    # merging problems of different lengths (as the tune stage does) leaves the pooled objective unchanged
    b2 = L.make_batch([synth_session(m.spec, 35, rng, 3)])
    F2, g2, h2 = L.filter_system(m, b2, "K2")
    x02, P02, _ = L.filter_start(m, b2, "K2", "measured")
    prob2 = L.FilterProblem(F2, g2, h2, b2.z, x02, P02, assim, b2.y[..., 0], b2.mask)
    merged = L.merge_problems([prob, prob2])
    assert merged.F.shape[:2] == (3, 60) and float(merged.mask.sum()) == 155.0
    logq = torch.log(torch.tensor([1e-3, 2e-4, 5e-5], dtype=torch.float64))
    with torch.no_grad():
        sep = float(L.filter_sse(prob, logq, 1.0)) + float(L.filter_sse(prob2, logq, 1.0))
        assert float(L.filter_sse(merged, logq, 1.0)) == pytest.approx(sep, rel=1e-12)


# ----------------------------------------------------------------------------------------------
# rules of the script
# ----------------------------------------------------------------------------------------------
def ms(mean, sd):
    return {"mean": mean, "sd": sd}


def test_selection_traversal_made_up_numbers():
    sel = s24.select_configuration
    same = {c: ms(1.0, 0.1) for c in s24.CONFIGS}
    assert sel(same)["selected"] == "rw2-K1"
    # rw2-K2 beats rw2-K1 by more than the larger sd; rw3-K1 is lower than rw2-K1 by enough but not lower than the
    # new incumbent rw2-K2 by enough; rw3-K2 beats rw2-K2 by more than the larger sd
    rows = {"rw2-K1": ms(2.0, 0.1), "rw2-K2": ms(1.5, 0.2), "rw3-K1": ms(1.4, 0.15), "rw3-K2": ms(1.0, 0.3)}
    r = sel(rows)
    assert [s["replaces"] for s in r["steps"]] == [True, False, True] and r["selected"] == "rw3-K2"
    assert r["steps"][1]["incumbent"] == "rw2-K2" and r["steps"][1]["threshold"] == pytest.approx(0.2)
    # a difference exactly equal to the larger sd does not replace
    rows = {"rw2-K1": ms(1.0, 0.25), "rw2-K2": ms(0.75, 0.1), "rw3-K1": ms(2.0, 0.0), "rw3-K2": ms(1.0, 0.0)}
    assert sel(rows)["selected"] == "rw2-K1"
    # path dependence: rw3-K2 beats rw2-K1 but not the incumbent rw3-K1 it meets
    rows = {"rw2-K1": ms(3.0, 0.1), "rw2-K2": ms(3.0, 0.1), "rw3-K1": ms(1.0, 0.1), "rw3-K2": ms(0.95, 0.1)}
    assert sel(rows)["selected"] == "rw3-K1"
    # a non-finite value never replaces
    rows = {"rw2-K1": ms(1.0, 0.1), "rw2-K2": ms(math.nan, 0.1), "rw3-K1": ms(0.5, math.nan), "rw3-K2": ms(0.1, 0.0)}
    r = sel(rows)
    assert [s["replaces"] for s in r["steps"]] == [False, False, True] and r["selected"] == "rw3-K2"


def test_larger_sd_verdict_and_statistics():
    v = s24.verdict
    assert v(ms(1.0, 0.1), ms(1.5, 0.2))["class"] == "better"
    assert v(ms(1.5, 0.1), ms(1.0, 0.2))["class"] == "worse"
    assert v(ms(1.0, 0.25), ms(1.25, 0.1))["class"] == "indistinguishable"
    assert v(ms(math.nan, 0.1), ms(1.0, 0.1))["class"] == "n/a"
    m = s24.mean_sd([1.0, 2.0, 3.0])
    assert m["mean"] == 2.0 and m["sd"] == pytest.approx(math.sqrt(2.0 / 3.0))          # ddof 0
    cs = [s24.cycle_stats(np.zeros(4), np.array([1.0, -1.0, 2.0, 0.0])),
          s24.cycle_stats(np.zeros(2), np.array([3, 3.0]))]
    p = s24.pooled(cs)
    assert p["mae"] == pytest.approx(10 / 6) and p["mse"] == pytest.approx(24 / 6) and p["worst"] == 3.0
    bs = s24.paired_bootstrap([0.1, -0.2, 0.3, 0.05])
    assert bs["lo"] <= bs["mean"] <= bs["hi"] and bs["n_resamples"] == 10_000


# ----------------------------------------------------------------------------------------------
# the two guards, on synthetic caches
# ----------------------------------------------------------------------------------------------
def write_cache(d: Path, profiles: dict[int, np.ndarray], columns, folds: dict[str, dict[str, list[int]]]) -> None:
    from thermal.data.load import save_cache

    save_cache(profiles, d, {"synthetic": True}, tuple(columns))
    ids = sorted(profiles)
    out = {"profile_ids": ids, "folds": {}}
    for name, roles in folds.items():
        held = set(roles.get("test", [])) | set(roles.get("val", [])) | set(roles.get("hpo", []))
        out["folds"][name] = {"train": [p for p in ids if p not in held], "val": sorted(roles.get("val", [])),
                              "hpo": sorted(roles.get("hpo", [])), "test": sorted(roles.get("test", [])),
                              "cv_groups": []}
    (d / "splits.json").write_text(json.dumps(out), encoding="utf-8")


def rwth_cache(d: Path) -> dict[str, dict[str, list[int]]]:
    from thermal.data.external import RWTH_COLUMNS

    rng = np.random.default_rng(21)
    c = {n: j for j, n in enumerate(RWTH_COLUMNS)}
    prof = {}
    for p in range(1, 39):
        T = int(rng.integers(30, 60))
        a = np.zeros((T, len(RWTH_COLUMNS)), dtype=np.float32)
        a[:, c["i"]] = np.abs(rng.normal(150, 80, T))
        a[:, c["motor_speed"]] = np.abs(rng.normal(2500, 1500, T))
        a[:, c["coolant"]] = a[:, c["ambient"]] = 25.0 + rng.normal(0, 0.1)
        a[:, c["rotor"]] = 40.0 + np.cumsum(rng.normal(0, 0.1, T))
        a[:, c["stator"]] = 35.0 + np.cumsum(rng.normal(0, 0.1, T))
        if p in (32, 34):
            a[:] = np.nan                                   # a leak would poison every number
        prof[p] = a
    pool = [p for p in range(1, 39) if p not in (32, 34, 12, 14, 23)]
    groups = [pool[k::5] for k in range(5)]
    folds = {"paper": {"test": [32, 34], "val": [25]}}
    for k, g in enumerate(groups):
        val = next(p for p in pool if p not in g)
        folds[f"cv{k}"] = {"test": g, "val": [val], "hpo": [32, 34]}
    write_cache(d, prof, RWTH_COLUMNS, folds)
    return folds


def pb_cache(d: Path) -> None:
    from thermal.data.load import COLUMNS

    rng = np.random.default_rng(22)
    c = {n: j for j, n in enumerate(COLUMNS)}
    ids = sorted({2, 3, 4, 58, 71} | set(s24.PB_ALL_TEST))
    prof = {}
    for p in ids:
        T = int(rng.integers(40, 70))
        a = np.zeros((T, len(COLUMNS)), dtype=np.float32)
        for k in ("u_d", "u_q"):
            a[:, c[k]] = rng.normal(0, 40, T)
        for k in ("i_d", "i_q"):
            a[:, c[k]] = rng.normal(0, 80, T)
        a[:, c["motor_speed"]] = np.abs(rng.normal(2000, 1000, T))
        a[:, c["coolant"]], a[:, c["ambient"]] = 25.0, 24.0
        for k, base in (("pm", 50.0), ("stator_winding", 60.0), ("stator_tooth", 55.0), ("stator_yoke", 45.0)):
            a[:, c[k]] = base + np.cumsum(rng.normal(0, 0.1, T))
        prof[p] = a
    folds = {"C": {"test": [16, 20, 48, 53, 60], "val": [71], "hpo": [58]},
             "A_prime": {"test": [60, 62, 74], "val": [58, 65, 72]}, "B_prime": {"test": [65, 72], "val": [58]}}
    write_cache(d, prof, COLUMNS, folds)


def fake_run(paths, model: str, fold: str, seed: int) -> None:
    d = paths.run_dir(model, fold, seed)
    d.mkdir(parents=True, exist_ok=True)
    m = model_of(model, seed)
    torch.save(m.state_dict(), d / "params.pt")
    (d / "run.json").write_text(json.dumps({"settings": L.FitSettings().to_dict(), "status": "done"}),
                                encoding="utf-8")
    (d / "done.json").write_text(json.dumps({"status": "done"}), encoding="utf-8")


def fake_sfan(paths, folds, rw_dir: Path) -> None:
    """Stored SFAN cv predictions (the three allowed sensor arms and the sensor-free arm) with the test split AND an
    hpo split holding cycles 32 / 34 (which must never be read)."""
    from thermal.data.external import RWTH_COLUMNS
    from thermal.data.load import load_cache

    prof = load_cache(rw_dir, None, RWTH_COLUMNS)
    rng = np.random.default_rng(23)
    for variant in s24.SFAN_SENSOR_ARMS + (s24.SFAN_FREE,):
        for start in s24.STARTS:
            for f in s24.CV_FOLDS:
                for s in s24.SEEDS:
                    d = s24.sfan_run_dir(paths, variant, f, start, s)
                    d.mkdir(parents=True, exist_ok=True)
                    arrs = {"targets": np.array(["rotor", "stator"])}
                    for split, ids in (("test", folds[f]["test"]), ("hpo", [32, 34])):
                        for p in ids:
                            y = prof[p][:, [5, 6]].astype(np.float64)
                            arrs[f"{split}/p{p:03d}/y"] = y
                            arrs[f"{split}/p{p:03d}/yhat"] = y + rng.normal(0, 0.5, y.shape)
                    np.savez(d / "preds.npz", **arrs)


class KeySpy:
    """Records every array read from any .npz (file, key)."""

    def __init__(self, mp):
        from numpy.lib._npyio_impl import NpzFile

        self.seen: list[tuple[str, str]] = []
        orig = NpzFile.__getitem__
        spy = self

        def getitem(self_, key):
            spy.seen.append((str(getattr(self_.zip, "filename", "")), str(key)))
            return orig(self_, key)

        mp.setattr(NpzFile, "__getitem__", getitem)

    def keys(self, part: str) -> list[str]:
        return [k for f, k in self.seen if part in f]

    def clear(self):
        self.seen.clear()


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """Synthetic caches, smoke identifications, fake run folders, the tune and the development read, with every
    .npz key read recorded per stage."""
    root = tmp_path_factory.mktemp("s24")
    rw, pb = root / "rwth", root / "pb"
    rw.mkdir()
    pb.mkdir()
    folds = rwth_cache(rw)
    pb_cache(pb)
    reads: dict[str, list[tuple[str, str]]] = {}
    base = ["--processed-rwth", str(rw), "--processed-pb", str(pb), "--reports-dir", str(root / "reports"),
            "--sfan-root", str(root / "sfan")]
    with pytest.MonkeyPatch.context() as mp:
        spy = KeySpy(mp)
        smoke = base + ["--runs-root", str(root / "smoke")]
        for model, fold in (("rw2", "paper"), ("rw3", "cv0"), ("pb4", "pb-dev"), ("pb4", "C"), ("pb4", "A_prime")):
            spy.clear()
            rc = s24.main(["identify", "--model", model, "--fold", fold, "--seed", "0", "--epochs", "3"] + smoke)
            assert rc == 0
            reads[f"identify/{model}/{fold}"] = list(spy.seen)
        args = base + ["--runs-root", str(root / "runs")]
        paths = s24.paths_of(s24.parser().parse_args(["dev-read"] + args))
        for r in s24.matrix_runs("rwth") + s24.matrix_runs("pb-dev") + s24.matrix_runs("pb-folds"):
            fake_run(paths, *r)
        fake_sfan(paths, folds, rw)
        orig = L.tune_q
        mp.setattr(L, "tune_q", lambda *a_, **k_: orig(*a_, **{**k_, "iters": 2}))
        spy.clear()
        assert s24.main(["tune"] + args) == 0
        reads["tune"] = list(spy.seen)
        spy.clear()
        assert not paths.comparators.exists()
        assert s24.main(["dev-read"] + args) == 0                       # no comparator file: comparison pending
        reads["dev-read"] = list(spy.seen)
        dev_pending = json.loads(paths.dev_out.with_suffix(".json").read_text(encoding="utf-8"))
        markers = [root / "twins" / "S1S3.cv.read.json", root / "twins" / "S3.cv.read.json"]
        markers[0].parent.mkdir()
        for m in markers:
            m.write_text("{}\n", encoding="utf-8")
        cmp_dev = root / "cmp_dev.json"
        comparators_file(cmp_dev, s24.SFAN_SENSOR_ARMS[0], signed=SIGNED_ROWS, markers=[str(m) for m in markers])
        spy.clear()
        assert s24.main(["dev-read", "--comparators", str(cmp_dev)] + args) == 0   # every marker present: computed
        reads["dev-read-compare"] = list(spy.seen)
        dev_compare = json.loads(paths.dev_out.with_suffix(".json").read_text(encoding="utf-8"))
    return {"root": root, "args": args, "paths": paths, "reads": reads, "rw": rw, "pb": pb, "smoke": root / "smoke",
            "dev_pending": dev_pending, "dev_compare": dev_compare}


def test_loader_guard_refuses_test_profiles(project):
    paths = project["paths"]
    for stage in ("identify", "tune", "dev-read"):
        g = s24.loader_for(stage, "rwth", "paper", paths)
        for p in (32, 34):
            with pytest.raises(s24.TestDataRefused):
                g.raw(p)
        assert g.raw(25).shape[1] == 7
        for fold in ("cv0", "cv4", None):
            with pytest.raises(s24.TestDataRefused):
                s24.loader_for(stage, "rwth", fold, paths).raw(32)
        for fold, test in s24.PB_TEST.items():
            gp = s24.loader_for(stage, "pb", fold, paths)
            for p in test:
                with pytest.raises(s24.TestDataRefused):
                    gp.raw(p)
        gd = s24.loader_for(stage, "pb", "pb-dev", paths)
        for p in sorted(s24.PB_ALL_TEST):
            with pytest.raises(s24.TestDataRefused):
                gd.raw(p)
        assert gd.raw(58).shape[1] == 12
    with pytest.raises(s24.TestDataRefused):           # no go file, no read marker: no test-read loader
        s24.loader_for("test-read", "rwth", None, paths)
    assert s24.forbidden_ids("pb", "C") == frozenset({16, 20, 48, 53, 60})
    assert s24.forbidden_ids("pb", "pb-dev") == frozenset({16, 20, 48, 53, 60, 62, 65, 72, 74})


def test_stages_before_test_read_load_no_test_profile(project):
    """Every .npz key read by identify (smoke), tune and dev-read: never RWTH cycle 32 / 34, never a stored key of
    the role hpo, never a Paderborn test session of the fold in work."""
    reads = project["reads"]
    rwth_keys = {"p032", "p034"}
    for stage, seen in reads.items():
        rw = [k for f, k in seen if f.endswith(str(Path("rwth") / "profiles.npz"))]
        assert not rwth_keys & set(rw), stage
        sf = [k for f, k in seen if "sfan__" in f]
        assert not [k for k in sf if k.startswith("hpo/") or "p032" in k or "p034" in k], stage
        pbk = {int(k[1:]) for f, k in seen if f.endswith(str(Path("pb") / "profiles.npz"))}
        fold = stage.split("/")[-1] if stage.startswith("identify/pb4") else "pb-dev"
        assert not pbk & s24.forbidden_ids("pb", fold), stage
    assert {k for f, k in reads["identify/pb4/C"] if "pb" in f} >= {"p062", "p065"}       # C trains on them
    assert not any("sfan__" in f for f, _ in reads["dev-read"])                         # no comparator file
    assert any("sfan__" in f for f, _ in reads["dev-read-compare"])                     # the guarded reader ran
    dev = project["dev_compare"]
    assert dev["rwth"]["status"] == "complete" and dev["rwth"]["selection"]["selected"] in s24.CONFIGS
    assert not set(dev["rwth"]["loaded_ids"]) & s24.RWTH_TEST
    assert dev["pb"]["status"] == "complete" and dev["pb"]["loaded_ids"] == [58]
    comp = dev["rwth"]["comparisons_cv"]["sensor/measured"]
    assert comp["verdicts"] is not None and comp["bootstrap_mae_diff"]["n_cycles"] == 33
    run = json.loads((project["smoke"] / "rwth" / "lptn__rw2__paper__s0" / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "done" and not set(run["loaded_ids"]) & s24.RWTH_TEST and 25 in run["loaded_ids"]


def test_dry_runs_read_no_profile_and_write_nothing(project, monkeypatch, capsys):
    root, args = project["root"], project["args"]
    before = sorted(str(p) for p in root.rglob("*"))
    spy = KeySpy(monkeypatch)
    calls = [["identify", "--model", "rw3", "--fold", "paper", "--seed", "1"],
             ["identify", "--model", "pb4", "--fold", "B_prime", "--seed", "2"],
             ["matrix", "--set", "rwth"], ["tune"], ["dev-read"], ["test-read", "--dataset", "pb"]]
    for c in calls:
        assert s24.main(c + args + ["--dry-run"]) in (0, 2)
    out = capsys.readouterr().out
    assert "lptn__rw3__paper__s1" in out and "refused_ids" in out
    assert not [k for f, k in spy.seen if "profiles.npz" in f or "preds.npz" in f]
    assert sorted(str(p) for p in root.rglob("*")) == before


def rwth_rows(mean: float, sd: float) -> dict:
    return {st: {k: {"mean": mean, "sd": sd} for k in ("mae", "rmse", "linf")} for st in ("lsq", "cold")}


#: Made-up signed-residue rows: far from every other row (they would change the verdicts if they were used), one of
#: them under the sensor arm's own name, and values of other JSON types (copied unchanged).
SIGNED_ROWS = {"v3d-rwth-S1S3": rwth_rows(1000.0, 0.0), "v3d-rwth-A": rwth_rows(0.001, 0.0),
               s24.SFAN_SENSOR_ARMS[0]: rwth_rows(1000.0, 0.0), "note": ["synthetic", 1, None, True]}


def comparators_file(path: Path, arm: str = s24.SFAN_SENSOR_ARMS[0], signed=None, markers=None) -> dict:
    """A synthetic comparator file naming ``arm`` (with ``signed_rows`` / ``twin_read_markers`` when given)."""
    pbc = {f: {st: {"pooled_mse": {"mean": 2.0, "sd": 0.2}, "linf_max": {"mean": 5.0, "sd": 0.5}}
               for st in ("f0-rest", "lsq", "cold")} for f in s24.PB_FOLDS}
    c = {"sensor_arm": arm, "rwth_test": {arm: rwth_rows(0.6, 0.03), s24.SFAN_FREE: rwth_rows(1.0, 0.1)},
         "pb_test": pbc, "source": "synthetic"}
    if signed is not None:
        c["signed_rows"] = signed
    if markers is not None:
        c["twin_read_markers"] = markers
    path.write_text(json.dumps(c), encoding="utf-8")
    return c


def test_test_read_go_file_and_read_marker(project, monkeypatch):
    paths, args = project["paths"], project["args"]
    comparators_file(paths.comparators)
    spy = KeySpy(monkeypatch)
    marker = paths.read_marker("rwth")
    # (1) no go file: refused, nothing written, nothing loaded
    with pytest.raises(SystemExit, match="go file"):
        s24.main(["test-read", "--dataset", "rwth"] + args)
    assert not marker.exists() and not [k for f, k in spy.seen if "profiles.npz" in f]
    assert s24.main(["test-read", "--dataset", "rwth", "--dry-run"] + args) == 2
    # (2) a comparator file naming a signed-residue sensor arm, or lacking the rows of one of the two arms, is refused
    # before the marker (the specification and 5)
    paths.go_file.write_text("go\n", encoding="utf-8")
    badf = project["root"] / "bad_comparators.json"
    bad = json.loads(paths.comparators.read_text(encoding="utf-8"))
    bad["sensor_arm"] = "v3d-rwth-S1S3"
    bad["rwth_test"] = {"v3d-rwth-S1S3": rwth_rows(0.61, 0.03), s24.SFAN_FREE: rwth_rows(1.0, 0.1)}
    badf.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SystemExit, match="sensor_arm 'v3d-rwth-S1S3' is refused"):
        s24.main(["test-read", "--dataset", "rwth", "--comparators", str(badf)] + args)
    assert not marker.exists()
    bad = json.loads(paths.comparators.read_text(encoding="utf-8"))
    del bad["rwth_test"][s24.SFAN_FREE]
    badf.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(SystemExit, match="expected exactly"):
        s24.main(["test-read", "--dataset", "rwth", "--comparators", str(badf)] + args)
    assert not marker.exists() and not [k for f, k in spy.seen if "profiles.npz" in f]
    # (3) the read: the marker exists before the first profile is loaded
    orig_raw = s24.GuardedCache.raw
    first: dict[str, bool] = {}

    def raw(self, pid):
        first.setdefault("marker_at_first_load", paths.read_marker(self.dataset).is_file())
        return orig_raw(self, pid)

    monkeypatch.setattr(s24.GuardedCache, "raw", raw)
    spy.clear()
    assert s24.main(["test-read", "--dataset", "rwth"] + args) == 0
    assert first["marker_at_first_load"] is True and marker.is_file()
    rw = [k for f, k in spy.seen if f.endswith(str(Path("rwth") / "profiles.npz"))]
    assert {"p032", "p034"} <= set(rw)
    rec = json.loads(paths.test_out.with_suffix(".json").read_text(encoding="utf-8"))
    assert rec["rwth"]["test_ids"] == [32, 34]
    assert set(rec["rwth"]["verdicts"]) == {"sensor/measured", "sensor/zero", "sensor-free/measured",
                                            "sensor-free/zero"}
    arm = s24.SFAN_SENSOR_ARMS[0]
    assert rec["rwth"]["sensor_arm"] == arm and set(rec["rwth"]["comparators"]) == {arm, s24.SFAN_FREE}
    assert rec["rwth"]["verdicts"]["sensor/zero"]["sfan"] == f"{arm} (cold)"
    assert rec["rwth"]["verdicts"]["sensor-free/measured"]["sfan"] == f"{s24.SFAN_FREE} (lsq)"
    # (4) a second read is refused (its own marker exists), nothing loaded
    spy.clear()
    with pytest.raises(SystemExit, match="read already"):
        s24.main(["test-read", "--dataset", "rwth"] + args)
    assert not [k for f, k in spy.seen if "profiles.npz" in f]
    # (5) a read that fails after its marker keeps the marker: it cannot be repeated
    def boom(self, pid):
        raise RuntimeError("simulated failure during the read")

    monkeypatch.setattr(s24.GuardedCache, "raw", boom)
    pm = paths.read_marker("pb")
    with pytest.raises(RuntimeError, match="simulated failure"):
        s24.main(["test-read", "--dataset", "pb"] + args)
    assert pm.is_file()
    with pytest.raises(SystemExit, match="read already"):
        s24.main(["test-read", "--dataset", "pb"] + args)


def test_pb_test_read_rows(project, monkeypatch, tmp_path):
    """The Paderborn read end to end on the synthetic cache (separate reports folder): rows at 2 Hz for every fold,
    the 0.25-Hz rows of B', verdicts against f0-rest and cold only."""
    import shutil

    paths, args = project["paths"], list(project["args"])
    rep = tmp_path / "reports"
    rep.mkdir()
    shutil.copy(paths.dev_out.with_suffix(".json"), rep / "step24_lptn_ekf_dev.json")
    (rep / "step24_lptn_ekf.go").write_text("go\n", encoding="utf-8")
    comparators_file(rep / "step24_comparators.json")
    i = args.index("--reports-dir")
    args[i + 1] = str(rep)
    assert s24.main(["test-read", "--dataset", "pb"] + args) == 0
    rec = json.loads((rep / "step24_lptn_ekf.json").read_text(encoding="utf-8"))["pb"]
    assert set(rec["folds"]) == set(s24.PB_FOLDS)
    assert "pooled_mse@0.25Hz" in rec["folds"]["B_prime"]["rows"]["measured"]
    assert "pooled_mse@0.25Hz" not in rec["folds"]["C"]["rows"]["measured"]
    assert set(rec["folds"]["C"]["verdicts"]["measured"]["verdicts"]) == {"pooled_mse", "linf_max"}
    assert rec["loaded_ids"] == sorted(s24.PB_ALL_TEST)


# ----------------------------------------------------------------------------------------------
# the comparison rows
# ----------------------------------------------------------------------------------------------
def args_with_reports(project, rep: Path) -> list[str]:
    """The project's arguments with another reports folder."""
    args = list(project["args"])
    args[args.index("--reports-dir") + 1] = str(rep)
    return args


def trap_sfan_files(mp) -> list[str]:
    """Every opening of a stored prediction file (``preds.npz``) and every call of the guarded SFAN reader fails (and
    is recorded): a read that completes opened none."""
    opened: list[str] = []
    orig = np.load

    def load(file, *a, **k):
        if "preds.npz" in str(file):
            opened.append(str(file))
            raise AssertionError(f"a stored SFAN prediction file was opened: {file}")
        return orig(file, *a, **k)

    def reader(path, *a, **k):
        opened.append(str(path))
        raise AssertionError("the stored SFAN predictions were read")

    mp.setattr(np, "load", load)
    mp.setattr(s24, "sfan_cv_rotor", reader)
    return opened


def test_comparator_sensor_arm_accepted_and_refused(project, tmp_path):
    for arm in s24.SFAN_SENSOR_ARMS:
        f = tmp_path / "ok.json"
        comparators_file(f, arm)
        got = s24.load_comparators(f, "rwth")
        assert got["sensor_arm"] == arm and set(got["rwth_test"]) == {arm, s24.SFAN_FREE}
        assert "signed_residue_rows" not in got
        assert s24.dev_comparison_state(f)["sensor_arm"] == arm
    f = tmp_path / "bad.json"
    for name in ("v3d-rwth-S1S3", "v3d-rwth-S3", "v3d-rwth-S1", "v3d-rwth-A", "v3d-rpos-rwth-A", "v3d-rpos-rwth-A2",
                 "v3d-rpos-rwth-s1s3", "", None, ["v3d-rpos-rwth-S1S3"]):
        c = comparators_file(f, s24.SFAN_SENSOR_ARMS[0])
        if name is None:
            del c["sensor_arm"]
        else:
            c["sensor_arm"] = name
        f.write_text(json.dumps(c), encoding="utf-8")
        with pytest.raises(ValueError, match="is refused"):
            s24.load_comparators(f, "rwth")
        with pytest.raises(ValueError, match="is refused"):
            s24.dev_comparison_state(f)
        assert set(s24.load_comparators(f, "pb")["pb_test"]) == set(s24.PB_FOLDS)    # the Paderborn part unchanged
    # rwth_test must hold the rows of exactly the named arm and the sensor-free arm
    c = comparators_file(f, s24.SFAN_SENSOR_ARMS[1])
    c["rwth_test"]["v3d-rwth-S1S3"] = rwth_rows(0.61, 0.03)
    f.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(ValueError, match="expected exactly"):
        s24.load_comparators(f, "rwth")
    c = comparators_file(f, s24.SFAN_SENSOR_ARMS[1])
    c["rwth_test"] = {s24.SFAN_SENSOR_ARMS[0]: rwth_rows(0.6, 0.03), s24.SFAN_FREE: rwth_rows(1.0, 0.1)}
    f.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(ValueError, match="expected exactly"):
        s24.load_comparators(f, "rwth")
    # the development read refuses a file naming another arm before it loads or writes anything (dry run too)
    rep = tmp_path / "reports"
    rep.mkdir()
    comparators_file(f, "v3d-rwth-S1S3")
    for extra in ([], ["--dry-run"]):
        with pytest.raises(SystemExit, match="dev-read refused"):
            s24.main(["dev-read", "--comparators", str(f)] + extra + args_with_reports(project, rep))
    assert list(rep.iterdir()) == []


def test_dev_read_without_comparator_file_is_pending(project, monkeypatch, tmp_path, capsys):
    dev = project["dev_pending"]["rwth"]
    assert dev["status"] == "complete" and dev["selection"]["selected"] in s24.CONFIGS
    assert set(dev["gates"]) == set(s24.ORDERS) and dev["rows"]
    assert dev["comparisons_cv"] is None and dev["comparator_file"]["sensor_arm"] is None
    assert dev["status_comparisons_cv"].startswith("pending: no comparator file")
    assert "named after the twins' own selection" in dev["status_comparisons_cv"]
    assert "signed_residue_rows" not in dev
    assert not [f for f, _ in project["reads"]["dev-read"] if "sfan__" in f]
    # the read again (it may be repeated), every opening of a stored prediction file made to fail
    rep = tmp_path / "reports"
    rep.mkdir()
    args = args_with_reports(project, rep)
    opened = trap_sfan_files(monkeypatch)
    assert s24.main(["dev-read"] + args) == 0
    assert opened == []
    again = json.loads((rep / "step24_lptn_ekf_dev.json").read_text(encoding="utf-8"))["rwth"]
    assert again["comparisons_cv"] is None and again["selection"] == dev["selection"]
    md = (rep / "step24_lptn_ekf_dev.md").read_text(encoding="utf-8")
    assert "cv pool comparison: pending: no comparator file" in md
    capsys.readouterr()
    assert s24.main(["dev-read", "--dry-run"] + args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sfan_runs_sensor"].startswith("the sensor arm is not named yet")
    assert len(out["sfan_runs_sensor_free"]) == 30
    assert all(f"sfan__{s24.SFAN_FREE}__" in p for p in out["sfan_runs_sensor_free"])


def test_dev_read_comparator_file_and_twin_markers(project, monkeypatch, tmp_path, capsys):
    rep = tmp_path / "reports"
    rep.mkdir()
    args = args_with_reports(project, rep)
    arm = "v3d-rpos-rwth-S3"
    have, lack = tmp_path / "twin_a.read.json", tmp_path / "twin_b.read.json"
    have.write_text("{}\n", encoding="utf-8")
    cmp = tmp_path / "cmp.json"
    comparators_file(cmp, arm, markers=[str(have), str(lack)])
    # (1) a listed marker is missing: pending with that marker named, no stored prediction file opened
    with pytest.MonkeyPatch.context() as mp:
        opened = trap_sfan_files(mp)
        assert s24.main(["dev-read", "--comparators", str(cmp)] + args) == 0
    assert opened == []
    dev = json.loads((rep / "step24_lptn_ekf_dev.json").read_text(encoding="utf-8"))["rwth"]
    assert dev["comparisons_cv"] is None and dev["comparator_file"]["sensor_arm"] == arm
    assert dev["comparator_file"]["missing_markers"] == [str(lack)]
    assert str(lack) in dev["status_comparisons_cv"] and str(have) not in dev["status_comparisons_cv"]
    capsys.readouterr()
    assert s24.main(["dev-read", "--dry-run", "--comparators", str(cmp)] + args) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["sfan_runs_sensor"]) == 30 and all(f"sfan__{arm}__" in p for p in out["sfan_runs_sensor"])
    assert out["comparison_cv"]["missing_markers"] == [str(lack)]
    # no marker listed (key absent, empty, null): pending; a value that is not a list of paths: refused
    c = comparators_file(cmp, arm)
    assert "lists no twin_read_markers" in s24.dev_comparison_state(cmp)["pending"]
    for marks in ([], None):
        c["twin_read_markers"] = marks
        cmp.write_text(json.dumps(c), encoding="utf-8")
        assert "lists no twin_read_markers" in s24.dev_comparison_state(cmp)["pending"]
    c["twin_read_markers"] = str(have)
    cmp.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(ValueError, match="twin_read_markers"):
        s24.dev_comparison_state(cmp)
    # relative marker paths resolve against the repository root, not the working directory
    c["twin_read_markers"] = ["scripts/24_lptn_ekf.py", "reports/no_such_marker_70_15.json"]
    cmp.write_text(json.dumps(c), encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp_path)
        st = s24.dev_comparison_state(cmp)
    assert st["twin_read_markers"][0] == str(REPO / "scripts" / "24_lptn_ekf.py")
    assert st["missing_markers"] == [str(REPO / "reports" / "no_such_marker_70_15.json")]
    # (2) every listed marker exists: the comparison against the named arm and the sensor-free arm
    comparators_file(cmp, arm, markers=[str(have), str(lack)])
    lack.write_text("{}\n", encoding="utf-8")
    spy = KeySpy(monkeypatch)
    assert s24.main(["dev-read", "--comparators", str(cmp)] + args) == 0
    dev = json.loads((rep / "step24_lptn_ekf_dev.json").read_text(encoding="utf-8"))["rwth"]
    assert dev["comparator_file"]["pending"] is None and dev["comparator_file"]["missing_markers"] == []
    assert dev["status_comparisons_cv"] == f"computed against {arm} and {s24.SFAN_FREE}"
    cv = dev["comparisons_cv"]
    assert set(cv) == {"sensor/measured", "sensor/zero", "sensor-free/measured", "sensor-free/zero"}
    assert cv["sensor/measured"]["sfan"] == f"{arm} (lsq)" and cv["sensor/zero"]["sfan"] == f"{arm} (cold)"
    assert cv["sensor-free/zero"]["sfan"] == f"{s24.SFAN_FREE} (cold)"
    assert all(x["verdicts"] is not None and x["bootstrap_mae_diff"]["n_cycles"] == 33 for x in cv.values())
    files = {f for f, _ in spy.seen if "sfan__" in f}
    assert {Path(f).parent.name.split("__")[1] for f in files} == {arm, s24.SFAN_FREE}
    assert len(files) == 2 * 2 * len(s24.CV_FOLDS) * len(s24.SEEDS)
    assert not [k for f, k in spy.seen if "sfan__" in f and (k.startswith("hpo/") or "p032" in k or "p034" in k)]


def test_signed_rows_pass_through_and_change_no_verdict(project, monkeypatch, tmp_path):
    import shutil

    want = {"label": s24.SIGNED_LABEL, "rows": SIGNED_ROWS}
    assert project["dev_compare"]["rwth"]["signed_residue_rows"] == want           # the development record
    assert "signed_residue_rows" not in project["dev_pending"]["rwth"]
    orig_raw = s24.GuardedCache.raw

    def raw(self, pid):
        # the synthetic test cycles hold NaN (a leak would poison every number): here cycles 1 and 2 stand in for
        # them, so that the verdicts are finite
        return orig_raw(self, {32: 1, 34: 2}.get(int(pid), pid))

    monkeypatch.setattr(s24.GuardedCache, "raw", raw)
    recs = {}
    for name, signed in (("without", None), ("with", SIGNED_ROWS)):
        rep = tmp_path / name
        rep.mkdir()
        shutil.copy(project["paths"].dev_out.with_suffix(".json"), rep / "step24_lptn_ekf_dev.json")
        (rep / "step24_lptn_ekf.go").write_text("go\n", encoding="utf-8")
        comparators_file(rep / "step24_comparators.json", signed=signed)
        assert s24.main(["test-read", "--dataset", "rwth"] + args_with_reports(project, rep)) == 0
        recs[name] = json.loads((rep / "step24_lptn_ekf.json").read_text(encoding="utf-8"))["rwth"]
    a, b = recs["without"], recs["with"]
    assert "signed_residue_rows" not in a and b["signed_residue_rows"] == want
    assert b["verdicts"] == a["verdicts"] and b["comparators"] == a["comparators"]
    classes = [x["class"] for v in a["verdicts"].values() for x in v["verdicts"].values()]
    assert len(classes) == 12 and "n/a" not in classes
    arm = s24.SFAN_SENSOR_ARMS[0]
    for label, v in b["verdicts"].items():                 # the rule applied to the two arms' own rows, nothing else
        ref = b["comparators"][arm if label.startswith("sensor/") else s24.SFAN_FREE]
        ref = ref["lsq" if label.endswith("measured") else "cold"]
        for k, x in v["verdicts"].items():
            assert x == s24.verdict(b["rows"][v["lptn_row"]][k], ref[k])
    assert s24.SIGNED_LABEL in (tmp_path / "with" / "step24_lptn_ekf.md").read_text(encoding="utf-8")


def test_default_sfan_root(capsys):
    want = REPO / "reports" / "runs" / "step25_transfer_rpos" / "rwth"
    assert s24.default_paths().sfan_root == want
    p = s24.paths_of(s24.parser().parse_args(["dev-read"]))
    assert p.sfan_root == want
    run = s24.sfan_run_dir(p, s24.SFAN_FREE, "cv0", "zero", 1)
    assert run == want / "sfan__v3d-rpos-rwth-A__cv0__cold__dg-slew2__s1"
    with pytest.raises(SystemExit):
        s24.main(["dev-read", "--help"])
    out = capsys.readouterr().out
    assert "reports/runs/step25_transfer_rpos/rwth" in out and "--comparators" in out
    assert "reports/runs/step25_transfer_rpos/rwth" in s24.__doc__


# ----------------------------------------------------------------------------------------------
# the extended filter K3 (tests before any run on data), on synthetic data only
#
#   the exact step at theta against the network with its coolant conductances multiplied
#       test_k3_exact_step_at_theta_equals_network_with_multiplied_coolant_conductances
#   the Jacobian (both blocks) against finite differences of the exact step
#       test_k3_jacobian_against_finite_differences_of_the_exact_step
#   K3 with q_theta = 0 and a zero start variance of theta reproduces K1 (F and P, both starts, random systems)
#       test_k3_without_theta_noise_reproduces_k1
#   the time line of both starts (z_0 used once)              test_k3_time_line_measured_start, ..._zero_start
#   the gradient of the K3 objective against finite differences
#       test_k3_objective_gradient_against_finite_differences
#   the search: starting points, winner, no win without a finite final objective, merging
#       test_tune_q_k3_starts_winner_and_merging, test_k3_search_state_of_a_record
#   eligibility from the cv values (measured start, F and P, all three seeds)
#       test_k3_eligibility_from_the_cv_values
#   the selection over six candidates and the extended-filter row on made-up numbers
#       test_selection_over_six_candidates_and_the_extended_filter_row
#   tune and dev-read end to end (the K1 / K2 records unchanged, eligibility, no test cycle loaded)
#       test_k3_tune_and_dev_read_on_the_project
#   the development record without the K3 searches, with searches without result
#       test_dev_read_without_k3_searches_and_without_result
#   the refusal to overwrite a search record                    test_tune_refuses_to_overwrite_a_search_record
#   the refusal of the test read without a decision on the extended-filter row
#       test_test_read_refused_without_extended_row_decision
#   the rows (a), (b), (c) in one read                          test_test_read_rows_a_b_c
#   a non-finite estimate on a test cycle                       test_test_read_nonfinite_estimate_is_recorded
#   the timing prints no value of the objective                 test_time_one_prints_no_value_of_the_objective
# ----------------------------------------------------------------------------------------------
def coolant_edges(spec: L.NetworkSpec) -> list[int]:
    """Indices (in the parameter vectors a, b) of the conductances from every node to the coolant."""
    return [len(spec.pairs) + e for e, (_, bb) in enumerate(spec.bnd_edges) if bb == 0]


def multiplied(m: L.LPTN, theta: float) -> L.LPTN:
    """A copy of the network whose coolant conductances are multiplied by exp(theta) (a_e + theta)."""
    m2 = L.LPTN(m.spec.name)
    m2.load_state_dict(m.state_dict())
    with torch.no_grad():
        m2.a[coolant_edges(m.spec)] += theta
    return m2


def random_model(name: str, seed: int, rng: np.random.Generator) -> L.LPTN:
    m = model_of(name, seed)
    with torch.no_grad():
        m.a.add_(torch.as_tensor(rng.normal(0, 0.5, m.a.shape)))
        m.b.add_(torch.as_tensor(rng.normal(0, 0.5, m.b.shape)))
        m.k.add_(torch.as_tensor(rng.normal(0.5, 0.5, m.k.shape)))
    return m


@pytest.mark.parametrize("name", ["rw2", "rw3"])
def test_k3_exact_step_at_theta_equals_network_with_multiplied_coolant_conductances(name):
    rng = np.random.default_rng(40)
    m = random_model(name, 3, rng)
    b = L.make_batch([synth_session(m.spec, 30, rng, 1), synth_session(m.spec, 22, rng, 2)])
    ks = L.k3_system(m, b)
    cool = coolant_edges(m.spec)
    assert len(cool) == m.spec.n
    for theta in (0.0, 0.7, -0.9, 1.6):
        m2 = multiplied(m, theta)
        with torch.no_grad():
            g1, g2 = m.conductances(b.nabs), m2.conductances(b.nabs)
            torch.testing.assert_close(g2[..., cool], math.exp(theta) * g1[..., cool], rtol=1e-14, atol=0)
            other = [e for e in range(m.spec.n_edges) if e not in cool]
            assert torch.equal(g2[..., other], g1[..., other])
            A2, b2 = m2.system(b.nabs, b.tbnd, b.basis)
            Phi2, Gam2 = L.step_matrices(A2, b2, m.spec.ts_s)
            Phi, Gam, _, _ = L.k3_step(ks.tsA, ks.tsb, ks.tsc, ks.tscT, torch.full(b.nabs.shape, theta,
                                                                                   dtype=torch.float64))
        torch.testing.assert_close(Phi, Phi2, rtol=0, atol=1e-12)
        torch.testing.assert_close(Gam, Gam2, rtol=0, atol=1e-11)
    # at theta = 0 the K3 step is the K1 step
    F1, g1_, _ = L.filter_system(m, b, "K1")
    with torch.no_grad():
        Phi, Gam, _, _ = L.k3_step(ks.tsA, ks.tsb, ks.tsc, ks.tscT, torch.zeros(b.nabs.shape, dtype=torch.float64))
    torch.testing.assert_close(Phi, F1, rtol=0, atol=1e-13)
    torch.testing.assert_close(Gam, g1_, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", ["rw2", "rw3"])
def test_k3_jacobian_against_finite_differences_of_the_exact_step(name):
    """J = [Phi(theta), j ; 0, 1] of ``k3_transition`` and dPhi/dtheta, dGamma/dtheta of ``k3_step`` against central
    differences of the exact step of the network with the coolant conductances multiplied (an independent route)."""
    rng = np.random.default_rng(41)
    m = random_model(name, 5, rng)
    b = L.make_batch([synth_session(m.spec, 25, rng, 1), synth_session(m.spec, 25, rng, 2)])
    ks = L.k3_system(m, b)
    n, B = m.spec.n, 2

    def step_at(theta: float, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            A2, b2 = multiplied(m, theta).system(b.nabs[:, t], b.tbnd[:, t], b.basis[:, t])
            return L.step_matrices(A2, b2, m.spec.ts_s)

    def gmap(temps: torch.Tensor, theta: float, t: int) -> torch.Tensor:
        Phi, Gam = step_at(theta, t)
        mean = torch.matmul(Phi, temps.unsqueeze(-1)).squeeze(-1) + Gam
        return torch.cat([mean, torch.full((B, 1), theta, dtype=torch.float64)], dim=-1)

    for t, theta in ((0, 0.0), (7, 0.45), (19, -0.6)):
        temps = torch.as_tensor(rng.normal(50, 10, (B, n)))
        x = torch.cat([temps, torch.full((B, 1), theta, dtype=torch.float64)], dim=-1)
        with torch.no_grad():
            mean, J = L.k3_transition(ks.tsA[:, t], ks.tsb[:, t], ks.tsc[:, t], ks.tscT[:, t], x)
            _, _, dPhi, dGam = L.k3_step(ks.tsA[:, t], ks.tsb[:, t], ks.tsc[:, t], ks.tscT[:, t], x[:, n])
        torch.testing.assert_close(mean, gmap(temps, theta, t), rtol=0, atol=1e-11)
        Jfd = torch.empty(B, n + 1, n + 1, dtype=torch.float64)
        for i in range(n):                                  # the temperature block (the map is affine in them)
            e = torch.zeros(n, dtype=torch.float64)
            e[i] = 1e-3
            Jfd[:, :, i] = (gmap(temps + e, theta, t) - gmap(temps - e, theta, t)) / 2e-3
        # the theta column; h = 1e-4: truncation error about h^2 |d3/dtheta3| / 6 and rounding about 1e-16 / h are both
        # near 1e-12 relative to the entries
        hth = 1e-4
        Jfd[:, :, n] = (gmap(temps, theta + hth, t) - gmap(temps, theta - hth, t)) / (2 * hth)
        torch.testing.assert_close(J, Jfd, rtol=1e-7, atol=1e-9)
        assert torch.equal(J[:, n, :], torch.cat([torch.zeros(n), torch.ones(1)]).to(J).expand(B, -1))
        assert float(J[:, :n, n].abs().max()) > 1e-6        # the theta column is not trivially zero
        (Pp, Gp), (Pm, Gm) = step_at(theta + hth, t), step_at(theta - hth, t)
        torch.testing.assert_close(dPhi, (Pp - Pm) / (2 * hth), rtol=1e-7, atol=1e-10)
        torch.testing.assert_close(dGam, (Gp - Gm) / (2 * hth), rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("start", ["measured", "zero"])
def test_k3_without_theta_noise_reproduces_k1(start):
    """q_theta = 0 and a zero start variance of theta: theta stays 0 and K3 is K1, estimates F and P, to 1e-9 K."""
    rng = np.random.default_rng(42)
    for name in ("rw2", "rw3"):
        for seed in range(3):
            m = random_model(name, seed, rng)
            b = L.make_batch([synth_session(m.spec, 220, rng, 1), synth_session(m.spec, 170, rng, 2)])
            n = m.spec.n
            q = torch.as_tensor(np.exp(rng.uniform(math.log(1e-5), math.log(1e-2), n)))
            F, g, h = L.filter_system(m, b, "K1")
            x0, P0, assim = L.filter_start(m, b, "K1", start, sigma0=6.0)
            xf1, xp1 = L.kalman_filter(F, g, h, b.z, x0, P0, L.R_SENSOR, q, assim)
            x03, P03, assim3 = L.filter_start_k3(m, b, start, sigma0=6.0)
            assert assim3 == assim
            P03[:, n, n] = 0.0
            with torch.no_grad():
                xf3, xp3 = L.ekf_k3(L.k3_system(m, b), b.z, x03, P03, L.R_SENSOR,
                                    torch.cat([q, torch.zeros(1, dtype=torch.float64)]), assim3)
            torch.testing.assert_close(xf3[..., :n], xf1, rtol=0, atol=1e-9)
            torch.testing.assert_close(xp3[..., :n], xp1, rtol=0, atol=1e-9)
            assert float(xf3[..., n].abs().max()) == 0.0 and float(xp3[..., n].abs().max()) == 0.0


def test_k3_time_line_measured_start():
    """Measured start: x_{0|0} = (the start, theta = 0), P_{0|0} = diag(r, r, (5 K)^2 for the hidden node, 0.35^2);
    z_0 not assimilated (changing it changes nothing); t = 1 is one prediction at the filtered estimate with the inputs
    of step 0 and one update with z_1."""
    m = model_of("rw3", 8)
    rng = np.random.default_rng(43)
    b = L.make_batch([synth_session(m.spec, 40, rng)])
    ks = L.k3_system(m, b)
    x0, P0, assim = L.filter_start_k3(m, b, "measured")
    assert assim is False
    with torch.no_grad():
        torch.testing.assert_close(x0[:, :3], m.start_state(b, "measured"))
    assert float(x0[0, 3]) == 0.0
    want = torch.tensor([L.R_SENSOR, L.R_SENSOR, L.P0_UNMEASURED, 0.35 ** 2], dtype=torch.float64)
    assert torch.equal(P0[0], torch.diag(want))                       # zero cross terms
    h = ks.h
    assert torch.equal(h, torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64))
    q = torch.tensor([1e-3, 2e-3, 3e-3, 1e-4], dtype=torch.float64)
    with torch.no_grad():
        xf, xp = L.ekf_k3(ks, b.z, x0, P0, L.R_SENSOR, q, assim)
        torch.testing.assert_close(xf[:, 0], x0, rtol=0, atol=0)
        torch.testing.assert_close(xp[:, 0], x0, rtol=0, atol=0)
        z2 = b.z.clone()
        z2[:, 0] += 7.0
        xf2, _ = L.ekf_k3(ks, z2, x0, P0, L.R_SENSOR, q, assim)
        torch.testing.assert_close(xf2, xf, rtol=0, atol=0)
        x1m, J = L.k3_transition(ks.tsA[:, 0], ks.tsb[:, 0], ks.tsc[:, 0], ks.tscT[:, 0], x0)
        P1m = J[0] @ P0[0] @ J[0].T + torch.diag(q)
        K = P1m @ h / (h @ P1m @ h + L.R_SENSOR)
        torch.testing.assert_close(xp[0, 1], x1m[0])
        torch.testing.assert_close(xf[0, 1], x1m[0] + K * (b.z[0, 1] - h @ x1m[0]))
        assert float(K[3].abs()) > 0.0                                # theta is updated through its covariance
        # t = 2 is predicted at the filtered estimate of t = 1 (its theta among it)
        x2m, _ = L.k3_transition(ks.tsA[:, 1], ks.tsb[:, 1], ks.tsc[:, 1], ks.tscT[:, 1], xf[:, 1])
        torch.testing.assert_close(xp[:, 2], x2m)


def test_k3_time_line_zero_start():
    """Zero start: the prior is the zero start with sigma0^2 I and 0.35^2 for theta, z_0 assimilated exactly once;
    estimate P at t = 0 is the prior."""
    m = model_of("rw2", 9)
    rng = np.random.default_rng(44)
    b = L.make_batch([synth_session(m.spec, 40, rng)])
    ks = L.k3_system(m, b)
    sig = 6.0
    x0, P0, assim = L.filter_start_k3(m, b, "zero", sigma0=sig)
    assert assim is True
    assert torch.equal(P0[0], torch.diag(torch.tensor([sig ** 2, sig ** 2, 0.35 ** 2], dtype=torch.float64)))
    with torch.no_grad():
        torch.testing.assert_close(x0[:, :2], m.start_state(b, "zero"))
    assert float(x0[0, 2]) == 0.0
    h = ks.h
    q = torch.tensor([1e-3, 2e-3, 1e-4], dtype=torch.float64)
    with torch.no_grad():
        xf, xp = L.ekf_k3(ks, b.z, x0, P0, L.R_SENSOR, q, assim)
        torch.testing.assert_close(xp[:, 0], x0, rtol=0, atol=0)
        K0 = P0[0] @ h / (h @ P0[0] @ h + L.R_SENSOR)
        x00 = x0[0] + K0 * (b.z[0, 0] - h @ x0[0])
        torch.testing.assert_close(xf[0, 0], x00)
        P00 = (torch.eye(3, dtype=torch.float64) - torch.outer(K0, h)) @ P0[0]
        x1m, J = L.k3_transition(ks.tsA[:, 0], ks.tsb[:, 0], ks.tsc[:, 0], ks.tscT[:, 0], x00.unsqueeze(0))
        P1m = J[0] @ P00 @ J[0].T + torch.diag(q)
        K1 = P1m @ h / (h @ P1m @ h + L.R_SENSOR)
        torch.testing.assert_close(xp[0, 1], x1m[0])
        torch.testing.assert_close(xf[0, 1], x1m[0] + K1 * (b.z[0, 1] - h @ x1m[0]))   # z_0 not used again
        z2 = b.z.clone()
        z2[:, 0] += 7.0
        xf2, _ = L.ekf_k3(ks, z2, x0, P0, L.R_SENSOR, q, assim)
    assert float((xf2[:, 0] - xf[:, 0]).abs().max()) > 1e-3


def k3_problem(m: L.LPTN, b: L.Batch, start: str = "measured") -> L.K3Problem:
    x0, P0, assim = L.filter_start_k3(m, b, start, sigma0=6.0)
    return L.K3Problem(L.k3_system(m, b), b.z, x0, P0, assim, b.y[..., 0], b.mask)


def test_k3_objective_gradient_against_finite_differences():
    """torch.autograd.gradcheck of the K3 objective (pooled rotor MSE of estimate F) with respect to the logarithms of
    the noise terms (the temperature q's and q_theta); backward mode through the filter and its matrix exponentials."""
    rng = np.random.default_rng(45)
    for name, start in (("rw2", "measured"), ("rw3", "measured"), ("rw3", "zero")):
        m = random_model(name, 11, rng)
        b = L.make_batch([synth_session(m.spec, 25, rng, 1), synth_session(m.spec, 18, rng, 2)])
        p = k3_problem(m, b, start)
        n_tot = float(b.mask.sum())
        logq = torch.log(torch.tensor([1e-3] * m.spec.n + [1e-4], dtype=torch.float64)).requires_grad_(True)

        def f(lq, p=p, n_tot=n_tot):
            return L.filter_sse_k3(p, lq, 1.0) / n_tot

        assert torch.autograd.gradcheck(f, (logq,), eps=1e-6, atol=1e-6, rtol=1e-4)
        xf, _ = L.ekf_k3(p.sys, p.z, p.x0, p.P0, L.R_SENSOR, torch.exp(logq.detach()), p.assimilate_z0)
        assert float(xf[..., -1].abs().max()) > 1e-3          # theta moved: the nonlinear path is exercised


def test_tune_q_k3_starts_winner_and_merging(monkeypatch):
    rng = np.random.default_rng(46)
    m = model_of("rw3", 10)
    b = L.make_batch([synth_session(m.spec, 40, rng, p) for p in (1, 2)])
    prob = k3_problem(m, b)
    starts = L.k3_starts(3)
    assert starts == ((1e-6, 1e-6, 1e-6, 1e-10), (1e-4, 1e-4, 1e-4, 1e-8), (1e-2, 1e-2, 1e-2, 1e-6))
    res = L.tune_q([prob], 1.0, starts=starts, iters=3)
    assert [s["q_start"] for s in res["starts"]] == [list(s) for s in starts]
    finals = [s["objective_final"] for s in res["starts"]]
    assert res["objective"] == min(finals) and len(res["q"]) == 4 and res["winner"] == int(np.argmin(finals))
    with torch.no_grad():
        direct = float(L.filter_sse_k3(prob, torch.log(torch.tensor(res["q"], dtype=torch.float64)), 1.0)) \
            / float(b.mask.sum())
    assert direct == pytest.approx(res["objective"], rel=1e-12)
    # merging K3 problems of different lengths leaves the pooled objective unchanged
    b2 = L.make_batch([synth_session(m.spec, 23, rng, 3)])
    prob2 = k3_problem(m, b2)
    merged = L.merge_k3_problems([prob, prob2])
    assert merged.sys.tsA.shape[:2] == (3, 40) and float(merged.mask.sum()) == 103.0
    logq = torch.log(torch.tensor([1e-3, 2e-4, 5e-5, 1e-5], dtype=torch.float64))
    with torch.no_grad():
        sep = float(L.filter_sse_k3(prob, logq, 1.0)) + float(L.filter_sse_k3(prob2, logq, 1.0))
        assert float(L.filter_sse_k3(merged, logq, 1.0)) == pytest.approx(sep, rel=1e-12)
    # a starting point whose final objective is not finite cannot win; with none finite there is no finite result
    orig = L.filter_sse_k3

    def nan_near_first_start(p, lq, ts, r=L.R_SENSOR):
        out = orig(p, lq, ts, r)
        return out * math.nan if float(lq[0].detach()) < math.log(1e-5) else out

    monkeypatch.setattr(L, "filter_sse_k3", nan_near_first_start)
    res = L.tune_q([prob], 1.0, starts=starts, iters=2)
    assert not math.isfinite(res["starts"][0]["objective_final"]) and res["winner"] != 0
    assert math.isfinite(res["objective"])
    monkeypatch.setattr(L, "filter_sse_k3", lambda p, lq, ts, r=L.R_SENSOR: orig(p, lq, ts, r) * math.nan)
    res = L.tune_q([prob], 1.0, starts=starts, iters=1)
    assert not math.isfinite(res["objective"])
    assert s24.k3_search_state(res)[0] is False
    with pytest.raises(ValueError):                         # K3 and K1 problems are never mixed
        F, g, h = L.filter_system(m, b, "K1")
        x0, P0, assim = L.filter_start(m, b, "K1", "measured")
        L.tune_q([prob, L.FilterProblem(F, g, h, b.z, x0, P0, assim, b.y[..., 0], b.mask)], 1.0, iters=1)


def test_k3_search_state_of_a_record():
    st = s24.k3_search_state
    assert st(None)[0] is None and "not done yet" in st(None)[1]
    assert st({"no_result": True})[0] is False and "budget" in st({"no_result": True})[1]
    assert st({"objective": None, "starts": [{"objective_final": None}] * 3})[0] is False
    assert st({"objective": float("nan"), "starts": []})[0] is False
    assert "no starting point" in st({"objective": None, "starts": []})[1]
    assert st({"objective": 1.25, "starts": []})[0] is True


def test_k3_eligibility_from_the_cv_values():
    """Eligible: a search result and finite per-seed pooled cv values (F and P, measured start) for all three seeds;
    a non-finite value under the zero start does not matter; every failure says what happened."""
    def row(vals):
        return {k: s24.mean_sd(vals) for k in ("mse", "mae", "rmse", "worst")}

    ok = [1.0, 1.1, 0.9]
    rows = {f"{c}/{e}/{st}": row(ok) for c in s24.K3_CONFIGS for e in "FP" for st in s24.STARTS}
    rows["rw2-K3/F/zero"] = row([1.0, math.nan, 1.0])                  # zero start: no effect on eligibility
    rows["rw3-K3/P/measured"] = row([1.0, 1.0, math.inf])              # measured start, estimate P, seed 2
    nf = {"rw3-K3/P/measured": {2: {7: 5}}}
    has = (True, "a result")
    el = s24.k3_eligibility({"rw2-K3": has, "rw3-K3": has}, rows, nf)
    assert el["rw2-K3"]["eligible"] is True and el["rw2-K3"]["nonfinite_values"] == []
    assert el["rw3-K3"]["eligible"] is False and el["rw3-K3"]["status"].startswith("failed")
    assert el["rw3-K3"]["nonfinite_values"] == [{"row": "rw3-K3/P/measured", "seed": 2, "metric": k}
                                                for k in ("mse", "mae", "rmse", "worst")]
    assert el["rw3-K3"]["nonfinite_samples"] == nf
    el = s24.k3_eligibility({"rw2-K3": (None, "pending"), "rw3-K3": (False, "failed: no result")}, {}, {})
    assert el["rw2-K3"]["eligible"] is None and el["rw3-K3"] == {"eligible": False, "status": "failed: no result"}


def test_selection_over_six_candidates_and_the_extended_filter_row():
    sw = s24.select_with_k3
    assert s24.CONFIGS == ("rw2-K1", "rw2-K2", "rw3-K1", "rw3-K2", "rw2-K3", "rw3-K3")
    both = {"rw2-K3": True, "rw3-K3": True}
    # (1) the case of the second opinion: the six-candidate traversal ends at rw3-K3, while the K3-only traversal
    # would keep rw2-K3: one row, the selected one
    rows = {"rw2-K1": ms(2.0, 0.1), "rw2-K2": ms(2.0, 0.1), "rw3-K1": ms(2.0, 0.1), "rw3-K2": ms(1.0, 0.05),
            "rw2-K3": ms(0.9, 0.2), "rw3-K3": ms(0.8, 0.05)}
    sel, ext = sw(rows, both)
    assert sel["order"] == list(s24.CONFIGS)
    assert [s["replaces"] for s in sel["steps"]] == [False, False, True, False, True]
    assert sel["selected"] == "rw3-K3"
    assert s24.select_configuration(rows, s24.K3_CONFIGS)["selected"] == "rw2-K3"      # the other traversal
    assert ext["config"] == "rw3-K3" and ext["same_as_selected"] is True and ext["k3_traversal"] is None
    assert ext["decided"] is True and ext["failure"] is None
    # (2) no K3 selected, both eligible: the K3-only traversal (rw2-K3 incumbent, rw3-K3 challenger)
    rows2 = {**rows, "rw2-K3": ms(3.0, 0.1), "rw3-K3": ms(2.5, 0.1)}
    sel, ext = sw(rows2, both)
    assert sel["selected"] == "rw3-K2"
    assert ext["config"] == "rw3-K3" and ext["same_as_selected"] is False
    assert ext["k3_traversal"]["order"] == ["rw2-K3", "rw3-K3"] and ext["k3_traversal"]["steps"][0]["replaces"]
    rows3 = {**rows, "rw2-K3": ms(3.0, 0.1), "rw3-K3": ms(2.85, 0.2)}                   # inside the threshold
    assert sw(rows3, both)[1]["config"] == "rw2-K3"
    # (3) a K3 configuration that is not eligible is skipped in the selection and in the extended-filter row, even
    # with a value that would win (or a non-finite one)
    for bad in (ms(0.01, 0.0), ms(math.nan, math.nan)):
        sel, ext = sw({**rows, "rw3-K3": bad}, {"rw2-K3": True, "rw3-K3": False})
        assert sel["order"] == list(s24.CONFIGS[:5]) and sel["selected"] == "rw3-K2"
        assert ext["config"] == "rw2-K3" and ext["same_as_selected"] is False and ext["k3_traversal"] is None
    sel, ext = sw({k: v for k, v in rows.items() if k != "rw3-K3"}, {"rw2-K3": True, "rw3-K3": False})
    assert ext["config"] == "rw2-K3"                                   # no row of it needed at all
    sel, ext = sw({**rows, "rw2-K3": ms(0.5, 0.01)}, {"rw2-K3": True, "rw3-K3": False})
    assert sel["selected"] == "rw2-K3" and ext["config"] == "rw2-K3" and ext["same_as_selected"] is True
    sel, ext = sw(rows2, {"rw2-K3": False, "rw3-K3": True})
    assert sel["order"] == ["rw2-K1", "rw2-K2", "rw3-K1", "rw3-K2", "rw3-K3"] and ext["config"] == "rw3-K3"
    # (4) both not eligible: the four registered candidates, no extended-filter row, the failure recorded
    sel, ext = sw({**rows, "rw2-K3": ms(0.01, 0.0), "rw3-K3": ms(0.01, 0.0)}, {"rw2-K3": False, "rw3-K3": False})
    assert sel["order"] == list(s24.REGISTERED_CONFIGS) and sel["selected"] == "rw3-K2"
    assert ext["config"] is None and ext["decided"] is True and "failed on the development pool" in ext["failure"]
    # (5) an eligibility not yet decided (a search not done) refuses
    with pytest.raises(ValueError, match="not decided"):
        sw(rows, {"rw2-K3": True, "rw3-K3": None})
    # the registered traversal itself is unchanged
    reg = {c: rows[c] for c in s24.REGISTERED_CONFIGS}
    assert s24.select_configuration(reg) == s24.select_configuration(reg, s24.REGISTERED_CONFIGS)


#: The keys of a search record of K1 / K2 as the registered code writes them (unchanged).
TUNE_KEYS = {"starts", "winner", "q", "objective", "lr", "iters", "n_samples", "r", "ts_s", "config", "plan", "wall_s",
             "finished", "models", "q_names", "loaded_ids", "device_record"}


def test_k3_tune_and_dev_read_on_the_project(project):
    paths = project["paths"]
    recs = {c: json.loads(paths.tune_file(c).read_text(encoding="utf-8")) for c in s24.CONFIGS}
    for c in s24.REGISTERED_CONFIGS:                                   # the K1 / K2 records as before
        r = recs[c]
        assert set(r) == TUNE_KEYS and r["plan"] == "plan 70.3" and r["config"] == c
        assert [s["q_start"] for s in r["starts"]] == list(L.Q_STARTS)
        assert set(r["starts"][0]) == {"q_start", "q_final", "objective_final", "objective_history"}
    for c, n in (("rw2-K3", 2), ("rw3-K3", 3)):
        r = recs[c]
        assert r["plan"] == "plan 70.34" and r["q_names"][-1] == "theta" and len(r["q"]) == n + 1
        assert [s["q_start"] for s in r["starts"]] == [list(s) for s in L.k3_starts(n)]
        assert r["p0_theta"] == pytest.approx(0.35 ** 2)
        assert not set(r["loaded_ids"]) & s24.RWTH_TEST and r["n_samples"] == recs["rw2-K1"]["n_samples"]
    for dev in (project["dev_pending"], project["dev_compare"]):
        rw = dev["rwth"]
        assert rw["status"] == "complete" and not set(rw["loaded_ids"]) & s24.RWTH_TEST
        for c in s24.K3_CONFIGS:
            assert {f"{c}/{e}/{st}" for e in "FP" for st in s24.STARTS} <= set(rw["rows"])
            assert rw["k3_eligibility"][c]["eligible"] is True and rw["k3_eligibility"][c]["nonfinite_values"] == []
        sel, ext = rw["selection"], rw["extended_filter_row"]
        assert sel["order"] == list(s24.CONFIGS) and sel["selected"] in s24.CONFIGS
        want_sel, want_ext = s24.select_with_k3({c: rw["rows"][f"{c}/F/measured"]["mse"] for c in s24.CONFIGS},
                                                {c: True for c in s24.K3_CONFIGS})
        assert sel == json.loads(json.dumps(s24.jsonable(want_sel))) and ext["config"] == want_ext["config"]
        assert ext["decided"] is True and ext["config"] in s24.K3_CONFIGS
        assert rw["test_read_rows"]["c (extended-filter row)"] == ext["config"]
    cmp = project["dev_compare"]["rwth"]
    if cmp["extended_filter_row"]["same_as_selected"]:
        assert cmp["comparisons_cv_extended"] is None
    else:
        assert set(cmp["comparisons_cv_extended"]) == {"sensor/measured", "sensor/zero"}
    md = (paths.dev_out.with_suffix(".md")).read_text(encoding="utf-8")
    assert "extended-filter row (plan 70.34)" in md and "Eligibility of the extended filter" in md
    # no stage before the test read loaded a test cycle (the keys of every .npz read, K3 included)
    for stage in ("tune", "dev-read", "dev-read-compare"):
        rw_keys = [k for f, k in project["reads"][stage] if f.endswith(str(Path("rwth") / "profiles.npz"))]
        assert rw_keys and not {"p032", "p034"} & set(rw_keys)


def runs_copy(project, tmp_path: Path, drop: tuple[str, ...]) -> tuple[list[str], Path, Path]:
    """The project's run folders copied (without the search records ``drop``), a new reports folder; the arguments."""
    import shutil

    runs, rep = tmp_path / "runs", tmp_path / "reports"
    shutil.copytree(project["root"] / "runs", runs)
    rep.mkdir()
    for c in drop:
        (runs / "rwth" / f"tune__{c}.json").unlink()
    args = args_with_reports(project, rep)
    args[args.index("--runs-root") + 1] = str(runs)
    return args, runs, rep


def test_dev_read_without_k3_searches_and_without_result(project, monkeypatch, tmp_path):
    args, runs, rep = runs_copy(project, tmp_path, s24.K3_CONFIGS)
    spy = KeySpy(monkeypatch)
    devf = rep / "step24_lptn_ekf_dev.json"
    # (1) the K3 searches not done yet: the record is written, says so, and names no selected configuration
    assert s24.main(["dev-read"] + args) == 0
    rw = json.loads(devf.read_text(encoding="utf-8"))["rwth"]
    assert rw["status"] == "complete" and rw["selection"] is None and rw["extended_filter_row"] is None
    assert "the K3 searches of plan 70.34 not done yet (rw2-K3, rw3-K3)" in rw["status_selection"]
    assert all(rw["k3_eligibility"][c]["eligible"] is None for c in s24.K3_CONFIGS)
    assert not [r for r in rw["rows"] if "-K3/" in r] and "rw3-K2/F/measured" in rw["rows"]
    assert "selection: pending" in (rep / "step24_lptn_ekf_dev.md").read_text(encoding="utf-8")
    (rep / "step24_lptn_ekf.go").write_text("go\n", encoding="utf-8")
    comparators_file(rep / "step24_comparators.json")
    with pytest.raises(SystemExit, match="no selection"):
        s24.main(["test-read", "--dataset", "rwth"] + args)
    assert not (rep / "step24_lptn_ekf.rwth.read.json").exists()
    # (2) one K3 search without result (the budget): not eligible, the other still pending
    assert s24.main(["tune", "--config", "rw3-K3", "--no-result"] + args) == 0
    nr = json.loads((runs / "rwth" / "tune__rw3-K3.json").read_text(encoding="utf-8"))
    assert nr["no_result"] is True and nr["config"] == "rw3-K3" and "budget" in nr["reason"]
    assert s24.main(["dev-read"] + args) == 0
    rw = json.loads(devf.read_text(encoding="utf-8"))["rwth"]
    assert rw["selection"] is None and "(rw2-K3)" in rw["status_selection"]
    assert rw["k3_eligibility"]["rw3-K3"]["eligible"] is False and "budget" in rw["k3_eligibility"]["rw3-K3"]["status"]
    assert rw["k3_eligibility"]["rw2-K3"]["eligible"] is None
    # (3) both without result: decided, the four registered candidates, no extended-filter row, the failure recorded
    assert s24.main(["tune", "--config", "rw2-K3", "--no-result"] + args) == 0
    assert s24.main(["dev-read"] + args) == 0
    rw = json.loads(devf.read_text(encoding="utf-8"))["rwth"]
    assert rw["selection"]["order"] == list(s24.REGISTERED_CONFIGS)
    assert rw["selection"]["selected"] in s24.REGISTERED_CONFIGS
    ext = rw["extended_filter_row"]
    assert ext["decided"] is True and ext["config"] is None and "failed on the development pool" in ext["failure"]
    assert set(ext["failure_detail"]) == set(s24.K3_CONFIGS)
    assert not [k for f, k in spy.seen if f.endswith(str(Path("rwth") / "profiles.npz")) and k in ("p032", "p034")]
    # the test read then holds rows (a) and (b) and records that no extended-filter row was read
    assert s24.main(["test-read", "--dataset", "rwth"] + args) == 0
    rec = json.loads((rep / "step24_lptn_ekf.json").read_text(encoding="utf-8"))["rwth"]
    assert rec["extended_filter"]["config"] is None and rec["extended_filter"]["read"] is False
    assert not [r for r in rec["rows"] if "-K3/" in r]
    marker = json.loads((rep / "step24_lptn_ekf.rwth.read.json").read_text(encoding="utf-8"))
    assert marker["extended_filter_row"] is None
    # --no-result refuses an existing record
    with pytest.raises(SystemExit, match="refused"):
        s24.main(["tune", "--config", "rw2-K3", "--no-result"] + args)


def test_tune_refuses_to_overwrite_a_search_record(project, monkeypatch, capsys):
    paths, args = project["paths"], project["args"]
    files = {c: paths.tune_file(c) for c in s24.CONFIGS}
    before = {c: f.read_bytes() for c, f in files.items()}
    spy = KeySpy(monkeypatch)
    for extra in (["--config", "rw2-K1"], ["--config", "rw3-K2"], ["--config", "rw3-K3"], [],
                  ["--config", "rw2-K3", "--no-result"]):
        with pytest.raises(SystemExit, match="refused"):
            s24.main(["tune"] + extra + args)
    assert not [k for f, k in spy.seen if "profiles.npz" in f]
    assert {c: f.read_bytes() for c, f in files.items()} == before
    capsys.readouterr()
    assert s24.main(["tune", "--config", "rw2-K2", "--dry-run"] + args) == 2
    assert "a search record exists for rw2-K2" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="never overwritten"):
        s24.jdump_new({"x": 1}, files["rw2-K1"])
    assert files["rw2-K1"].read_bytes() == before["rw2-K1"]
    assert not [p for p in files["rw2-K1"].parent.iterdir() if p.name.endswith(".tmp")]
    # without hard links (os.link fails): exclusive creation, the same text, and an existing name still refused
    with pytest.MonkeyPatch.context() as mp:
        def no_link(*a_, **k_):
            raise OSError("no hard links here")

        mp.setattr(s24.os, "link", no_link)
        new = files["rw2-K1"].parent / "tune__made-up.json"
        s24.jdump_new({"q": [1.0, 2.0], "objective": math.nan}, new)
        assert new.read_text(encoding="utf-8") == json.dumps({"q": [1.0, 2.0], "objective": None}, indent=1) + "\n"
        with pytest.raises(SystemExit, match="never overwritten"):
            s24.jdump_new({"x": 2}, new)
        new.unlink()
    assert not [p for p in files["rw2-K1"].parent.iterdir() if p.name.endswith(".tmp")]
    with pytest.raises(SystemExit, match="K3 configurations"):
        s24.main(["tune", "--config", "rw2-K1", "--no-result"] + args)
    with pytest.raises(SystemExit, match="K3 configurations"):
        s24.main(["tune", "--config", "rw2-K1", "--time-one"] + args)
    with pytest.raises(SystemExit, match="one configuration"):
        s24.main(["tune", "--config", "rw2-K3", "--config", "rw3-K3", "--time-one"] + args)


def dev_edited(project, edit) -> dict:
    import copy

    dev = copy.deepcopy(project["dev_compare"])
    edit(dev["rwth"])
    return dev


def reports_with(project, tmp_path: Path, name: str, dev: dict) -> list[str]:
    """A reports folder with the given development record, a go file and a comparator file; the arguments."""
    rep = tmp_path / name
    rep.mkdir()
    (rep / "step24_lptn_ekf_dev.json").write_text(json.dumps(dev), encoding="utf-8")
    (rep / "step24_lptn_ekf.go").write_text("go\n", encoding="utf-8")
    comparators_file(rep / "step24_comparators.json")
    return args_with_reports(project, rep)


def test_test_read_refused_without_extended_row_decision(project, monkeypatch, tmp_path):
    spy = KeySpy(monkeypatch)

    def drop(rw):
        del rw["extended_filter_row"]

    def pending(rw):
        rw["extended_filter_row"] = None

    def undecided(rw):
        rw["extended_filter_row"] = {**rw["extended_filter_row"], "decided": False}

    def none_without_failure(rw):
        rw["extended_filter_row"] = {**rw["extended_filter_row"], "config": None, "failure": None}

    def old_order(rw):                                   # a selection over the four registered candidates only
        rw["selection"] = {**rw["selection"], "order": list(s24.REGISTERED_CONFIGS)}

    def not_eligible(rw):
        c = rw["extended_filter_row"]["config"]
        rw["k3_eligibility"][c] = {**rw["k3_eligibility"][c], "eligible": False}

    for k, (edit, why) in enumerate(((drop, "no decision on the extended-filter row"),
                                     (pending, "no decision on the extended-filter row"),
                                     (undecided, "no decision on the extended-filter row"),
                                     (none_without_failure, "holds no failure"),
                                     (old_order, "not over the eligible candidates"),
                                     (not_eligible, "not over the eligible candidates"))):
        args = reports_with(project, tmp_path, f"r{k}", dev_edited(project, edit))
        with pytest.raises(SystemExit, match=why):
            s24.main(["test-read", "--dataset", "rwth"] + args)
        assert s24.main(["test-read", "--dataset", "rwth", "--dry-run"] + args) == 2
        assert not (tmp_path / f"r{k}" / "step24_lptn_ekf.rwth.read.json").exists()
    assert not [kk for f, kk in spy.seen if "profiles.npz" in f]


def substitute_test_cycles(monkeypatch) -> None:
    """The synthetic test cycles hold NaN: cycles 1 and 2 stand in for them, so that the numbers are finite."""
    orig_raw = s24.GuardedCache.raw

    def raw(self, pid):
        return orig_raw(self, {32: 1, 34: 2}.get(int(pid), pid))

    monkeypatch.setattr(s24.GuardedCache, "raw", raw)


def with_selected(selected: str, ext: str | None):
    """An edit of the development record: the selected configuration and the extended-filter row (both K3 eligible,
    or both not eligible when ``ext`` is None)."""
    def edit(rw):
        if ext is None:
            for c in s24.K3_CONFIGS:
                rw["k3_eligibility"][c] = {**rw["k3_eligibility"][c], "eligible": False, "status": "failed: made up"}
            rw["selection"] = {**rw["selection"], "order": list(s24.REGISTERED_CONFIGS), "selected": selected}
            rw["extended_filter_row"] = {"decided": True, "config": None, "same_as_selected": False,
                                         "failure": "the extended filter failed on the development pool (made up)"}
        else:
            assert all(rw["k3_eligibility"][c]["eligible"] is True for c in s24.K3_CONFIGS)
            rw["selection"] = {**rw["selection"], "order": list(s24.CONFIGS), "selected": selected}
            rw["extended_filter_row"] = {"decided": True, "config": ext, "same_as_selected": ext == selected,
                                         "failure": None}
    return edit


@pytest.mark.parametrize("case", [("rw2-K1", "rw3-K3"), ("rw3-K3", "rw3-K3"), ("rw2-K2", "rw2-K3"),
                                  ("rw3-K1", None)])
def test_test_read_rows_a_b_c(project, monkeypatch, tmp_path, case):
    selected, ext = case
    substitute_test_cycles(monkeypatch)
    args = reports_with(project, tmp_path, "rep", dev_edited(project, with_selected(selected, ext)))
    assert s24.main(["test-read", "--dataset", "rwth"] + args) == 0
    rec = json.loads((tmp_path / "rep" / "step24_lptn_ekf.json").read_text(encoding="utf-8"))["rwth"]
    order = selected.split("-")[0]
    want = {f"{selected}/{e}/{st}" for e in "FP" for st in s24.STARTS} | {f"open/{order}/{st}" for st in s24.STARTS}
    if ext is not None:
        want |= {f"{ext}/{e}/{st}" for e in "FP" for st in s24.STARTS}
    assert set(rec["rows"]) == want                                     # rows (a), (b) and (c), one read
    assert set(rec["verdicts"]) == {"sensor/measured", "sensor/zero", "sensor-free/measured", "sensor-free/zero"}
    assert rec["selected"] == selected and rec["nonfinite_samples"] == {}
    ef = rec["extended_filter"]
    marker = json.loads((tmp_path / "rep" / "step24_lptn_ekf.rwth.read.json").read_text(encoding="utf-8"))
    assert marker["selected"] == selected and marker["extended_filter_row"] == ext
    if ext is None:
        assert ef["config"] is None and ef["read"] is False and "made up" in json.dumps(ef["failure"])
        return
    tune = json.loads(project["paths"].tune_file(ext).read_text(encoding="utf-8"))
    assert ef["config"] == ext and ef["read"] is True and ef["same_row_as_selected"] == (ext == selected)
    assert ef["q"] == tune["q"]
    arm = s24.SFAN_SENSOR_ARMS[0]
    for start, sst in (("measured", "lsq"), ("zero", "cold")):
        v = ef["verdicts"][f"sensor/{start}"]
        assert v["lptn_row"] == f"{ext}/F/{start}" and v["sfan"] == f"{arm} ({sst})"
        for k, x in v["verdicts"].items():
            assert x == s24.verdict(rec["rows"][f"{ext}/F/{start}"][k], rec["comparators"][arm][sst][k])
            assert x["class"] != "n/a"
        if ext == selected:
            assert v == rec["verdicts"][f"sensor/{start}"]                # rows (a) and (c) are one row
    md = (tmp_path / "rep" / "step24_lptn_ekf.md").read_text(encoding="utf-8")
    assert f"extended-filter row (plan 70.34): {ext}" in md


def test_test_read_nonfinite_estimate_is_recorded(project, monkeypatch, tmp_path):
    """A non-finite estimate on a test cycle changes no choice: it is recorded against its row with the samples
    concerned, and that row's metrics are reported as not available ("Eligibility")."""
    substitute_test_cycles(monkeypatch)
    orig = s24.rwth_estimates_k3

    def with_nan(model, batch, q, sigma0):
        out = orig(model, batch, q, sigma0)
        out["K3/F/measured"][0, 3:7] = np.nan              # cycle 32 (the first test cycle), four samples
        return out

    monkeypatch.setattr(s24, "rwth_estimates_k3", with_nan)
    args = reports_with(project, tmp_path, "rep", dev_edited(project, with_selected("rw2-K1", "rw3-K3")))
    assert s24.main(["test-read", "--dataset", "rwth"] + args) == 0
    rec = json.loads((tmp_path / "rep" / "step24_lptn_ekf.json").read_text(encoding="utf-8"))["rwth"]
    row = "rw3-K3/F/measured"
    assert rec["nonfinite_samples"] == {row: {str(s): {"32": 4} for s in s24.SEEDS}}
    assert all(v["not_available"] and v["mean"] is None for v in rec["rows"][row].values())
    assert rec["extended_filter"]["verdicts"]["sensor/measured"]["verdicts"]["mae"]["class"] == "n/a"
    assert rec["rows"]["rw3-K3/F/zero"]["mae"]["mean"] is not None
    assert rec["selected"] == "rw2-K1" and rec["extended_filter"]["config"] == "rw3-K3"
    assert "not available (non-finite estimate)" in (tmp_path / "rep" / "step24_lptn_ekf.md").read_text(
        encoding="utf-8")


def test_time_one_prints_no_value_of_the_objective(project, monkeypatch, capsys):
    import re

    root, args = project["root"], project["args"]
    before = sorted(str(p) for p in root.rglob("*"))
    sentinel = 123456.789
    orig = L.filter_sse_k3
    calls: list[torch.Tensor] = []

    def fake(p, logq, ts, r=L.R_SENSOR):
        calls.append(logq.detach().clone())
        return orig(p, logq, ts, r) * 0.0 + sentinel

    monkeypatch.setattr(L, "filter_sse_k3", fake)
    monkeypatch.setattr(L, "tune_q", lambda *a_, **k_: pytest.fail("the timing started a search"))
    capsys.readouterr()
    assert s24.main(["tune", "--config", "rw2-K3", "--time-one"] + args) == 0
    out = capsys.readouterr().out
    n = int(json.loads(project["paths"].tune_file("rw2-K3").read_text(encoding="utf-8"))["n_samples"])
    lines = [x for x in out.splitlines() if x.startswith("time-one")]
    assert len(lines) == 1
    assert re.fullmatch(rf"time-one rw2-K3: \d+\.\d{{3}} s for one evaluation of the objective with its gradient, "
                        rf"{n} samples", lines[0])
    obj = sentinel / n
    for s in ("123456", "1.23457e+05", f"{obj:.6g}", f"{obj:.4g}", f"{obj:.3f}", repr(obj)):
        assert s not in out
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], torch.log(torch.tensor(L.k3_starts(2)[0], dtype=torch.float64)))
    assert sorted(str(p) for p in root.rglob("*")) == before            # nothing written


# ----------------------------------------------------------------------------------------------
# the three starting points of a K3 search as processes of their own, and their merge
# ----------------------------------------------------------------------------------------------
#: The keys of a K3 search record as the sequential search writes them.
K3_TUNE_KEYS = TUNE_KEYS | {"q_units", "p0_theta"}
#: The fields of the search that the merged record takes from the parts.
SEARCH_FIELDS = ("lr", "iters", "n_samples", "r", "ts_s", "models", "q_names", "q_units", "p0_theta", "loaded_ids",
                 "device_record")


def test_winner_of_non_finite_and_tie(monkeypatch):
    wo = L.winner_of

    def res(*finals):
        return [{"objective_final": v} for v in finals]

    assert wo(res(math.nan, 2.0, 3.0)) == 1                          # a non-finite final objective never wins
    assert wo(res(2.0, math.inf, 1.5)) == 2
    assert wo(res(-math.inf, 2.0, 1.0)) == 2
    assert wo(res(math.nan, math.nan, 0.5)) == 2
    assert wo(res(2.0, 1.0, 1.0)) == 1                               # a tie goes to the earlier start
    assert wo(res(1.0, 1.0, 1.0)) == 0
    assert wo(res(math.nan, math.inf, math.nan)) == 0                # none finite: the first, as before
    # tune_q applies this rule (all finite, and with a starting point whose final objective is not finite)
    rng = np.random.default_rng(48)
    m = model_of("rw2", 10)
    b = L.make_batch([synth_session(m.spec, 30, rng, p) for p in (1, 2)])
    prob = k3_problem(m, b)
    out = L.tune_q([prob], 1.0, starts=L.k3_starts(2), iters=2)
    assert out["winner"] == wo(out["starts"]) and out["q"] == out["starts"][out["winner"]]["q_final"]
    orig = L.filter_sse_k3

    def nan_near_last_start(p, lq, ts, r=L.R_SENSOR):
        val = orig(p, lq, ts, r)
        return val * math.nan if not float(lq[0].detach()) < math.log(1e-3) else val

    monkeypatch.setattr(L, "filter_sse_k3", nan_near_last_start)
    out = L.tune_q([prob], 1.0, starts=L.k3_starts(2), iters=2)
    assert not math.isfinite(out["starts"][2]["objective_final"])
    assert out["winner"] == wo(out["starts"]) and out["winner"] != 2
    out = L.tune_q([prob], 1.0, starts=L.k3_starts(2), iters=1)
    assert out["winner"] == wo(out["starts"])
    out = L.tune_q([k3_problem(m, b)], 1.0, starts=[L.k3_starts(2)[2], L.k3_starts(2)[0]], iters=1)
    assert out["winner"] == wo(out["starts"]) == 1


def test_merged_single_starts_equal_one_search_of_three(monkeypatch):
    """the specification: the three starting points computed by three calls of ``tune_q`` with one starting point each and
    merged by the code of ``--merge-starts`` (``merge_start_results``) equal one call with the three starting points,
    field by field and every entry exactly (its objective history included), and also after the round trip through
    the JSON of a record, where a non-finite final objective is null."""
    rng = np.random.default_rng(49)
    m = model_of("rw3", 10)
    b = L.make_batch([synth_session(m.spec, 40, rng, p) for p in (1, 2)])
    prob = k3_problem(m, b)
    starts = L.k3_starts(3)
    keys = {"starts", "winner", "q", "objective", "lr", "iters", "n_samples", "r", "ts_s"}

    def rt(x):
        return json.loads(json.dumps(s24.jsonable(x), indent=1))

    def both():
        full = L.tune_q([prob], 1.0, starts=starts, iters=3)
        parts = [L.tune_q([prob], 1.0, starts=[s], iters=3) for s in starts]
        assert all(len(p["starts"]) == 1 and p["winner"] == 0 for p in parts)
        assert [p["starts"][0]["q_start"] for p in parts] == [list(s) for s in starts]
        merged = s24.merge_start_results(parts)
        assert set(merged) == set(full) == keys
        from_records = s24.merge_start_results([rt(p) for p in parts])
        assert rt(from_records) == rt(full)
        assert json.dumps(s24.jsonable(from_records), indent=1) == json.dumps(s24.jsonable(full), indent=1)
        return full, merged

    full, merged = both()
    assert all(math.isfinite(s["objective_final"]) for s in full["starts"])
    for k in keys:
        assert merged[k] == full[k], k
    assert len({s["objective_final"] for s in full["starts"]}) == 3
    # a starting point whose final objective is not finite: the same winner, from the results and from the records
    orig = L.filter_sse_k3

    def nan_near_first_start(p, lq, ts, r=L.R_SENSOR):
        val = orig(p, lq, ts, r)
        return val * math.nan if not float(lq[0].detach()) > math.log(1e-5) else val

    monkeypatch.setattr(L, "filter_sse_k3", nan_near_first_start)
    full, merged = both()
    assert not math.isfinite(full["starts"][0]["objective_final"]) and full["winner"] != 0
    assert merged["winner"] == full["winner"] and merged["q"] == full["q"]
    assert merged["objective"] == full["objective"] and rt(merged) == rt(full)
    assert rt(full)["starts"][0]["objective_final"] is None
    assert s24.k3_search_state(rt(full))[0] is True
    # none finite: the first starting point, with a null objective, and no result
    monkeypatch.setattr(L, "filter_sse_k3", lambda p, lq, ts, r=L.R_SENSOR: orig(p, lq, ts, r) * math.nan)
    full = L.tune_q([prob], 1.0, starts=starts, iters=1)
    parts = [rt(L.tune_q([prob], 1.0, starts=[s], iters=1)) for s in starts]
    rec = s24.merge_start_results(parts)
    assert rec["winner"] == full["winner"] == 0 and rec["objective"] is None and rt(rec) == rt(full)
    assert s24.k3_search_state(rec)[0] is False


def part_files(runs: Path, cfg: str = "rw2-K3") -> list[Path]:
    return [runs / "rwth" / f"tunepart__{cfg}__start{i}.json" for i in s24.K3_START_INDICES]


@pytest.fixture(scope="module")
def k3_parts(project, tmp_path_factory):
    """the specification on the test project: a copy of its runs root without the search record of rw2-K3, in which
    ``tune --config rw2-K3 --start-index I --stage-id ...`` ran for I = 0, 1, 2 (two iterations, as the project's
    searches); the starting points passed to ``tune_q`` and every .npz key read are recorded."""
    import shutil

    root = tmp_path_factory.mktemp("s24_parts")
    runs, rep = root / "runs", root / "reports"
    shutil.copytree(project["root"] / "runs", runs)
    rep.mkdir()
    (runs / "rwth" / "tune__rw2-K3.json").unlink()
    args = args_with_reports(project, rep)
    args[args.index("--runs-root") + 1] = str(runs)
    calls: list = []
    with pytest.MonkeyPatch.context() as mp:
        spy = KeySpy(mp)
        orig = L.tune_q

        def two_iterations(*a_, **k_):
            calls.append(k_.get("starts"))
            return orig(*a_, **{**k_, "iters": 2})

        mp.setattr(L, "tune_q", two_iterations)
        for i in s24.K3_START_INDICES:
            assert s24.main(["tune", "--config", "rw2-K3", "--start-index", str(i), "--stage-id",
                             f"made-up-stage-{i}"] + args) == 0
    return {"root": root, "runs": runs, "args": args, "calls": calls, "reads": list(spy.seen)}


def tree_state(root: Path) -> dict[str, bytes | None]:
    """Every path under ``root`` with the bytes of every file (None for a folder)."""
    return {str(p): (p.read_bytes() if p.is_file() else None) for p in sorted(root.rglob("*"))}


def test_start_index_parts_merge_and_dev_read(project, k3_parts, tmp_path, capsys):
    import hashlib
    import shutil

    runs, rep = tmp_path / "runs", tmp_path / "reports"
    shutil.copytree(k3_parts["runs"], runs)
    rep.mkdir()
    args = args_with_reports(project, rep)
    args[args.index("--runs-root") + 1] = str(runs)
    paths = s24.paths_of(s24.parser().parse_args(["tune"] + args))
    seq = json.loads(project["paths"].tune_file("rw2-K3").read_text(encoding="utf-8"))    # the sequential search
    # the three part records and their claims, one starting point each
    assert k3_parts["calls"] == [[L.k3_starts(2)[i]] for i in s24.K3_START_INDICES]
    assert not [k for f, k in k3_parts["reads"] if "profiles.npz" in f and k in ("p032", "p034")]
    parts, part_bytes = [], []
    for i in s24.K3_START_INDICES:
        assert paths.tune_part_file("rw2-K3", i) == part_files(runs.resolve())[i]
        part_bytes.append(paths.tune_part_file("rw2-K3", i).read_bytes())
        p = json.loads(part_bytes[-1])
        assert set(p) == K3_TUNE_KEYS | {"part", "start_index", "stage_id"}
        assert p["part"] is True and p["start_index"] == i and p["stage_id"] == f"made-up-stage-{i}"
        assert p["plan"] == "plan 70.34, 70.46" and p["config"] == "rw2-K3" and p["winner"] == 0
        assert [s["q_start"] for s in p["starts"]] == [list(L.k3_starts(2)[i])]
        assert not set(p["loaded_ids"]) & s24.RWTH_TEST
        claim_f = paths.tune_claim_file("rw2-K3", i)
        assert claim_f.name == f"tunepart__rw2-K3__start{i}.claim"
        claim = json.loads(claim_f.read_text(encoding="utf-8"))
        assert set(claim) == {"config", "start_index", "stage_id", "pid", "created", "plan"}
        assert claim["config"] == "rw2-K3" and claim["start_index"] == i and claim["plan"] == "plan 70.46"
        assert claim["stage_id"] == f"made-up-stage-{i}" and isinstance(claim["pid"], int)
        assert not [v for v in claim.values() if "/" in str(v) or "\\" in str(v)]               # no path
        parts.append(p)
    claims = {i: paths.tune_claim_file("rw2-K3", i).read_bytes() for i in s24.K3_START_INDICES}
    assert not paths.tune_file("rw2-K3").exists()
    # the merge: no data, no network, no search, no value printed
    with pytest.MonkeyPatch.context() as mp:
        spy = KeySpy(mp)
        mp.setattr(L, "tune_q", lambda *a_, **k_: pytest.fail("the merge started a search"))
        mp.setattr(s24, "setup_torch", lambda *a_, **k_: pytest.fail("the merge set up torch"))
        mp.setattr(s24, "load_model", lambda *a_, **k_: pytest.fail("the merge loaded a network"))
        mp.setattr(s24, "loader_for", lambda *a_, **k_: pytest.fail("the merge made a loader"))
        capsys.readouterr()
        assert s24.main(["tune", "--config", "rw2-K3", "--merge-starts", "--dry-run"] + args) == 0
        assert not paths.tune_file("rw2-K3").exists()
        assert s24.main(["tune", "--config", "rw2-K3", "--merge-starts"] + args) == 0
        cap = capsys.readouterr()
        assert not spy.seen
    rec = json.loads(paths.tune_file("rw2-K3").read_text(encoding="utf-8"))
    assert set(rec) == K3_TUNE_KEYS | {"parallel_starts"}
    assert rec["config"] == "rw2-K3" and rec["plan"] == "plan 70.34"
    assert rec["starts"] == [p["starts"][0] for p in parts]
    assert rec["winner"] == L.winner_of(rec["starts"]) and rec["q"] == rec["starts"][rec["winner"]]["q_final"]
    assert rec["objective"] == rec["starts"][rec["winner"]]["objective_final"]
    assert rec["wall_s"] == pytest.approx(sum(p["wall_s"] for p in parts), rel=1e-12)
    for k in SEARCH_FIELDS:
        assert rec[k] == parts[0][k], k
    assert s24.k3_search_state(rec)[0] is True
    ps = rec["parallel_starts"]
    assert set(ps) == {"plan", "parts"} and ps["plan"] == "plan 70.46" and len(ps["parts"]) == 3
    for i, (x, p, raw) in enumerate(zip(ps["parts"], parts, part_bytes)):
        assert x == {"file": f"tunepart__rw2-K3__start{i}.json", "sha256": hashlib.sha256(raw).hexdigest(),
                     "start_index": i, "stage_id": f"made-up-stage-{i}", "wall_s": p["wall_s"],
                     "finished": p["finished"]}
    # the same search record as the sequential search of the project (same machine, same threads), the times aside
    for k in sorted(K3_TUNE_KEYS - {"wall_s", "finished"}):
        assert rec[k] == seq[k], k
    # the part records and the claims stay as they were
    assert [f.read_bytes() for f in part_files(runs)] == part_bytes
    assert {i: paths.tune_claim_file("rw2-K3", i).read_bytes() for i in s24.K3_START_INDICES} == claims
    # what the merge printed: one line, no value of an objective and no noise term
    out = cap.out + cap.err
    lines = [x for x in cap.out.splitlines() if "written from the three part records" in x]
    assert len(lines) == 1 and "tune__rw2-K3.json" in lines[0]
    vals = [rec["objective"]] + list(rec["q"])
    for p in parts:
        vals += [p["objective"], p["starts"][0]["objective_final"]] + list(p["q"]) + list(p["starts"][0]["q_final"])
    assert len(vals) == 1 + 3 + 3 * 8
    for v in vals:
        for s in (repr(v), f"{v:.6g}"):
            assert s not in out, s
    # a second merge is refused (the search record is never overwritten)
    before = tree_state(runs)
    with pytest.raises(SystemExit, match="refused"):
        s24.main(["tune", "--config", "rw2-K3", "--merge-starts"] + args)
    assert tree_state(runs) == before
    # the development read reads it as a K3 search with a result
    assert s24.main(["dev-read"] + args) == 0
    rw = json.loads((rep / "step24_lptn_ekf_dev.json").read_text(encoding="utf-8"))["rwth"]
    assert rw["status"] == "complete" and not set(rw["loaded_ids"]) & s24.RWTH_TEST
    assert rw["q"]["rw2-K3"]["q"] == rec["q"] and rw["q"]["rw2-K3"]["objective"] == rec["objective"]
    assert rw["k3_eligibility"]["rw2-K3"]["eligible"] is True
    assert {f"rw2-K3/{e}/{st}" for e in "FP" for st in s24.STARTS} <= set(rw["rows"])
    sel, ext = rw["selection"], rw["extended_filter_row"]
    assert sel["order"] == list(s24.CONFIGS) and sel["selected"] in s24.CONFIGS
    assert ext["decided"] is True and ext["config"] in s24.K3_CONFIGS
    ref = project["dev_pending"]["rwth"]
    assert rw["rows"]["rw2-K3/F/measured"] == ref["rows"]["rw2-K3/F/measured"]
    assert sel == ref["selection"] and ext == ref["extended_filter_row"]


def test_start_index_refusals(project, monkeypatch, tmp_path, capsys):
    args, runs, rep = runs_copy(project, tmp_path, ("rw2-K3",))
    paths = s24.paths_of(s24.parser().parse_args(["tune"] + args))
    spy = KeySpy(monkeypatch)
    monkeypatch.setattr(L, "tune_q", lambda *a_, **k_: pytest.fail("a refused launch started a search"))
    seq = project["paths"].tune_file("rw2-K3").read_bytes()
    cases = ((paths.tune_file("rw2-K3"), seq, 0), (paths.tune_part_file("rw2-K3", 1), b"{}\n", 1),
             (paths.tune_claim_file("rw2-K3", 2), b"{}\n", 2))
    for f, content, i in cases:
        f.write_bytes(content)
        before = tree_state(tmp_path)
        with pytest.raises(SystemExit, match="refused") as e:
            s24.main(["tune", "--config", "rw2-K3", "--start-index", str(i), "--stage-id", "made-up"] + args)
        assert f.name in str(e.value) and "nothing loaded" in str(e.value)
        capsys.readouterr()
        assert s24.main(["tune", "--config", "rw2-K3", "--start-index", str(i), "--dry-run"] + args) == 2
        plan = json.loads(capsys.readouterr().out)
        assert len(plan["refusals"]) == 1 and f.name in plan["refusals"][0]
        assert tree_state(tmp_path) == before
        f.unlink()
    assert not [k for f_, k in spy.seen if "profiles.npz" in f_ or "preds.npz" in f_]
    # without them: the dry run plans the part record and the claim and writes nothing
    before = tree_state(tmp_path)
    capsys.readouterr()
    assert s24.main(["tune", "--config", "rw2-K3", "--start-index", "1", "--stage-id", "s1", "--dry-run"] + args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["config"] == "rw2-K3" and plan["start_index"] == 1 and plan["stage_id"] == "s1"
    assert plan["start"] == list(L.k3_starts(2)[1]) and plan["refusals"] == []
    assert plan["writes"] == [str(paths.tune_part_file("rw2-K3", 1)), str(paths.tune_claim_file("rw2-K3", 1))]
    assert tree_state(tmp_path) == before
    # a claim that appears between the check and the exclusive creation: refused, the claim unchanged
    paths.tune_claim_file("rw2-K3", 0).write_bytes(b"{}\n")
    with pytest.raises(SystemExit, match="refused"):
        s24.claim_start(paths, "rw2-K3", 0, "made-up")
    assert paths.tune_claim_file("rw2-K3", 0).read_bytes() == b"{}\n"
    assert not spy.seen


def test_merge_starts_refusals(project, k3_parts, tmp_path, capsys):
    good = [f.read_bytes() for f in part_files(k3_parts["runs"])]
    seq = project["paths"].tune_file("rw2-K3").read_bytes()

    def edited(i: int, edit) -> bytes:
        rec = json.loads(good[i])
        edit(rec)
        return (json.dumps(rec, indent=1) + "\n").encode("utf-8")

    def setup(name: str, files: dict[str, bytes]) -> tuple[Path, list[str]]:
        runs = tmp_path / name / "runs"
        (runs / "rwth").mkdir(parents=True)
        for fname, b in files.items():
            (runs / "rwth" / fname).write_bytes(b)
        args = args_with_reports(project, tmp_path / name / "reports")
        args[args.index("--runs-root") + 1] = str(runs)
        return runs, args

    names = [f.name for f in part_files(Path("."))]
    rw3 = [f.name for f in part_files(Path("."), "rw3-K3")]

    def three(**repl: bytes) -> dict[str, bytes]:
        out = dict(zip(names, good))
        for k, v in repl.items():
            out[names[int(k[1:])]] = v
        return out

    def as_rw3(i: int) -> bytes:                       # an rw2 part named rw3-K3, its starting point not that of rw3
        return edited(i, lambda r: r.update(config="rw3-K3"))

    def bad_threads(r):
        r["device_record"]["threads"] = r["device_record"]["threads"] + 4

    cases = [
        ("search record", ["rw2-K3"], {**three(), "tune__rw2-K3.json": seq}, "a search record exists"),
        ("missing", ["rw2-K3"], {k: v for k, v in three().items() if k != names[1]}, "is missing"),
        ("not json", ["rw2-K3"], three(p2=b"{not json\n"), "cannot be read as JSON"),
        ("index", ["rw2-K3"], three(p1=edited(1, lambda r: r.update(start_index=2))), "'start_index'"),
        ("other start", ["rw2-K3"],
         three(p1=edited(1, lambda r: r["starts"][0].update(q_start=list(L.k3_starts(2)[0])))), "'q_start'"),
        ("iters", ["rw2-K3"], three(p2=edited(2, lambda r: r.update(iters=r["iters"] + 1))), "'iters'"),
        ("threads", ["rw2-K3"], three(p0=edited(0, bad_threads)), "'device_record'"),
        ("config", ["rw2-K3"], three(p0=edited(0, lambda r: r.update(config="rw3-K3"))), "'config'"),
        ("not a part", ["rw2-K3"], three(p0=edited(0, lambda r: r.update(part=False))), "'part'"),
        ("two starts", ["rw2-K3"], three(p0=edited(0, lambda r: r.update(starts=r["starts"] * 2))), "'starts'"),
        ("no field", ["rw2-K3"], three(p2=edited(2, lambda r: r.pop("loaded_ids"))), "'loaded_ids'"),
        ("both, one missing", ["rw2-K3", "rw3-K3"], three(), "rw3-K3 is missing"),
        ("both, one failing", ["rw2-K3", "rw3-K3"], {**three(), **{rw3[i]: as_rw3(i) for i in range(3)}},
         "rw3-K3: the part record of starting point 0 fails the check of the field 'q_start'"),
    ]
    for name, configs, files, msg in cases:
        runs, args = setup(name, files)
        before = tree_state(runs)
        cmd = ["tune"] + [x for c in configs for x in ("--config", c)] + ["--merge-starts"] + args
        with pytest.raises(SystemExit) as e:
            s24.main(cmd)
        assert "refused" in str(e.value) and msg in str(e.value), (name, str(e.value))
        assert tree_state(runs) == before, name                          # nothing created or changed
        capsys.readouterr()
        rc = s24.main(cmd + ["--dry-run"])
        assert rc == (2 if name in ("search record", "missing", "not json", "both, one missing") else 0), name
        assert tree_state(runs) == before, name
    # the unedited part records merge (the cases above are refused for their edit alone)
    runs, args = setup("good", three())
    assert s24.main(["tune", "--config", "rw2-K3", "--merge-starts"] + args) == 0
    assert set(json.loads((runs / "rwth" / "tune__rw2-K3.json").read_text(encoding="utf-8"))) == \
        K3_TUNE_KEYS | {"parallel_starts"}


def test_start_index_and_merge_starts_only_for_k3(project, capsys):
    root, args = project["root"], project["args"]
    before = tree_state(root)
    for extra in (["--config", "rw2-K1", "--start-index", "0"], ["--config", "rw3-K2", "--start-index", "2"],
                  ["--config", "rw2-K2", "--merge-starts"], ["--config", "rw2-K3", "--config", "rw3-K1",
                                                            "--merge-starts"],
                  ["--merge-starts"], ["--start-index", "1"]):
        with pytest.raises(SystemExit, match="K3 configurations"):
            s24.main(["tune"] + extra + args)
    with pytest.raises(SystemExit, match="one configuration"):
        s24.main(["tune", "--config", "rw2-K3", "--config", "rw3-K3", "--start-index", "0"] + args)
    with pytest.raises(SystemExit, match="it is for --start-index"):
        s24.main(["tune", "--config", "rw2-K3", "--merge-starts", "--stage-id", "made-up"] + args)
    # the modes exclude each other, and the index is 0, 1 or 2 (argparse)
    for extra in (["--start-index", "0", "--merge-starts"], ["--start-index", "0", "--time-one"],
                  ["--merge-starts", "--no-result"], ["--merge-starts", "--time-one"], ["--start-index", "3"]):
        with pytest.raises(SystemExit) as e:
            s24.main(["tune", "--config", "rw2-K3"] + extra + args)
        assert e.value.code == 2
    capsys.readouterr()
    assert tree_state(root) == before


# ----------------------------------------------------------------------------------------------
# retry 1 of the RWTH identification: the hidden node's initial time constant
# ----------------------------------------------------------------------------------------------
RETRY1 = REPO / "configs" / "step24_rwth_retry1.json"

#: ``FitSettings().to_dict()`` of the committed code before the hidden-node bounds existed (commit 68eb635), written
#: out: the dict of the default settings must stay exactly this one (records of finished runs are compared with it).
COMMITTED_DEFAULT_SETTINGS = {"lr_max": 0.03, "lr_min": 0.001, "epochs": 1200, "compare_epoch": 960,
                              "cont_epochs": 1200, "cont_lr": 0.001, "cont_ratio": 0.99, "val_every": 10,
                              "tau_min_s": 60.0, "tau_max_s": 3600.0, "a_logsd": 0.5, "b_median": 0.5, "b_logsd": 0.5,
                              "k_mean": 1.0, "k_sd": 0.5, "l_sd": 0.5}

# the names the verbatim copy below uses
LPTN, FitSettings = L.LPTN, L.FitSettings


def _reference_init(model: LPTN, seed: int, settings: FitSettings = FitSettings()) -> None:
    """The initialisation from ``numpy.random.default_rng(seed)``: tau_i log-uniform in
    [tau_min, tau_max]; exp(a_e) log-normal (median 1, log-sd a_logsd); C_i = tau_i x sum of exp(a_e) over the edges
    at node i; exp(b_e) log-normal (median b_median, log-sd b_logsd); k_im normal (k_mean, k_sd); l normal (0, l_sd)."""
    s = model.spec
    rng = np.random.default_rng(int(seed))
    # CHOICE: the specification fixes the distributions, not the order of the draws: tau (nodes), a (edges), b (edges),
    # k (nodes x basis, row-major), l, from one generator.
    tau = np.exp(rng.uniform(math.log(settings.tau_min_s), math.log(settings.tau_max_s), s.n))
    a = rng.normal(0.0, settings.a_logsd, s.n_edges)
    b = rng.normal(math.log(settings.b_median), settings.b_logsd, s.n_edges)
    k = rng.normal(settings.k_mean, settings.k_sd, (s.n, len(s.basis)))
    l = rng.normal(0.0, settings.l_sd, 1) if s.hidden else None
    deg = np.zeros(s.n)
    ga = np.exp(a)
    for e, (i, j) in enumerate(s.pairs):
        deg[i] += ga[e]
        deg[j] += ga[e]
    for e, (i, _) in enumerate(s.bnd_edges):
        deg[i] += ga[len(s.pairs) + e]
    with torch.no_grad():
        model.c.copy_(torch.as_tensor(np.log(tau * deg)))
        model.a.copy_(torch.as_tensor(a))
        model.b.copy_(torch.as_tensor(b))
        model.k.copy_(torch.as_tensor(k))
        if model.l is not None:
            model.l.copy_(torch.as_tensor(l))


def retry1_settings() -> L.FitSettings:
    return L.FitSettings(tau_hidden_min_s=3600.0, tau_hidden_max_s=7200.0)


def init_params(name: str, seed: int, init, settings: L.FitSettings | None = None) -> dict[str, torch.Tensor]:
    """The parameters of a fresh network after ``init`` (``settings`` None: the function's default argument)."""
    m = L.LPTN(name)
    if settings is None:
        init(m, seed)
    else:
        init(m, seed, settings)
    return {k: v.detach().clone() for k, v in m.named_parameters()}


def taus_of(params: dict[str, torch.Tensor], spec: L.NetworkSpec) -> torch.Tensor:
    """tau_i = C_i / sum of exp(a_e) over the edges at node i (the inverse of the initialisation's C_i)."""
    ga = torch.exp(params["a"])
    deg = torch.zeros(spec.n, dtype=torch.float64)
    for e, (i, j) in enumerate(spec.pairs):
        deg[i] += ga[e]
        deg[j] += ga[e]
    for e, (i, _) in enumerate(spec.bnd_edges):
        deg[i] += ga[len(spec.pairs) + e]
    return torch.exp(params["c"]) / deg


@pytest.mark.parametrize("name", ["rw2", "rw3", "pb4"])
def test_init_default_settings_bit_for_bit_the_committed_draw(name):
    for seed in (0, 1, 2):
        ref = init_params(name, seed, _reference_init, L.FitSettings())
        for new in (init_params(name, seed, L.init_parameters, L.FitSettings()),
                    init_params(name, seed, L.init_parameters)):
            assert new.keys() == ref.keys()
            for k in ref:
                assert torch.equal(new[k], ref[k]), (name, seed, k)


def test_default_settings_dict_is_the_committed_one():
    d = L.FitSettings().to_dict()
    assert not [k for k in d if k.startswith("tau_hidden")]
    assert d == COMMITTED_DEFAULT_SETTINGS and list(d) == list(COMMITTED_DEFAULT_SETTINGS)
    assert list(L.FitSettings().smoke(5).to_dict()) == list(COMMITTED_DEFAULT_SETTINGS)


def test_init_retry1_moves_only_the_hidden_capacity():
    st = retry1_settings()
    for name in ("rw2", "pb4"):                     # no hidden node: the setting changes nothing and does not raise
        for seed in (0, 1, 2):
            new, ref = init_params(name, seed, L.init_parameters, st), init_params(name, seed, _reference_init, st)
            for k in ref:
                assert torch.equal(new[k], ref[k]), (name, seed, k)
    spec = L.SPECS["rw3"]
    h = spec.index(spec.hidden)
    others = [i for i in range(spec.n) if i != h]
    lo, hi = math.log(60.0), math.log(3600.0)
    for seed, want in zip((0, 1, 2), (3703.7, 3978.3, 6330.1)):
        new, ref = init_params("rw3", seed, L.init_parameters, st), init_params("rw3", seed, _reference_init, st)
        assert new.keys() == ref.keys()
        for k in ref:
            if k != "c":
                assert torch.equal(new[k], ref[k]), (seed, k)
        assert torch.equal(new["c"][others], ref["c"][others]), seed
        # the reference's tau draw (its first call on the generator), the hidden node's entry
        tau_old = float(np.exp(np.random.default_rng(seed).uniform(lo, hi, spec.n))[h])
        u = (math.log(tau_old) - lo) / (hi - lo)
        tau_new = 3600.0 * 2.0 ** u
        assert abs(float(new["c"][h] - ref["c"][h]) - math.log(tau_new / tau_old)) <= 1e-12, seed
        assert round(tau_new, 1) == want, (seed, tau_new)
        taus = taus_of(new, spec)
        assert float(taus[h]) == pytest.approx(tau_new, rel=1e-12)
        assert int(torch.argmax(taus)) == h and bool((taus[others] < taus[h]).all()), (seed, taus)


def test_hidden_bounds_settings_validation_and_round_trip():
    from dataclasses import fields

    bad = [{"tau_hidden_min_s": 3600.0}, {"tau_hidden_max_s": 7200.0},
           {"tau_hidden_min_s": 3600.0, "tau_hidden_max_s": 3600.0},
           {"tau_hidden_min_s": 7200.0, "tau_hidden_max_s": 3600.0},
           {"tau_hidden_min_s": 0.0, "tau_hidden_max_s": 7200.0},
           {"tau_hidden_min_s": -1.0, "tau_hidden_max_s": 7200.0},
           {"tau_hidden_min_s": -2.0, "tau_hidden_max_s": -1.0},
           {"tau_hidden_min_s": 3600.0, "tau_hidden_max_s": math.inf},
           {"tau_hidden_min_s": math.nan, "tau_hidden_max_s": 7200.0}]
    for kw in bad:
        with pytest.raises(ValueError):
            L.FitSettings(**kw)
        with pytest.raises(ValueError):
            L.FitSettings.from_dict(kw)
    for st in (L.FitSettings(), retry1_settings()):
        assert L.FitSettings.from_dict(st.to_dict()) == st
        assert L.FitSettings.from_dict(json.loads(json.dumps(st.to_dict()))) == st
    d = retry1_settings().to_dict()
    assert (d["tau_hidden_min_s"], d["tau_hidden_max_s"]) == (3600.0, 7200.0)
    assert {k: v for k, v in d.items() if not k.startswith("tau_hidden")} == COMMITTED_DEFAULT_SETTINGS
    assert L.FitSettings.from_dict(dict(COMMITTED_DEFAULT_SETTINGS)) == L.FitSettings()      # a committed record
    assert L.FitSettings.from_dict({}) == L.FitSettings()
    with pytest.raises(KeyError):
        L.FitSettings.from_dict({"tau_hidden_s": 3600.0})                                   # unknown keys still refused
    loaded = s24.load_settings(str(RETRY1))
    default = L.FitSettings()
    assert {f.name for f in fields(L.FitSettings)
            if getattr(loaded, f.name) != getattr(default, f.name)} == {"tau_hidden_min_s", "tau_hidden_max_s"}
    assert loaded == retry1_settings()
    assert (loaded.smoke(3).tau_hidden_min_s, loaded.smoke(3).tau_hidden_max_s) == (3600.0, 7200.0)


def test_retry1_settings_reach_the_fit_through_identify(project, tmp_path, monkeypatch):
    seen: list[tuple[L.FitSettings, dict[str, torch.Tensor]]] = []
    orig = L.fit

    def spy(model, train, val, settings=L.FitSettings(), log=None):
        seen.append((settings, {k: v.detach().clone() for k, v in model.named_parameters()}))
        return orig(model, train, val, settings, log=log)

    monkeypatch.setattr(L, "fit", spy)
    base = ["--processed-rwth", str(project["rw"]), "--processed-pb", str(project["pb"]),
            "--reports-dir", str(tmp_path / "reports")]
    run = ["identify", "--model", "rw3", "--fold", "cv0", "--seed", "0", "--epochs", "3"]
    assert s24.main(run + base + ["--runs-root", str(tmp_path / "retry"), "--settings", str(RETRY1)]) == 0
    assert s24.main(run + base + ["--runs-root", str(tmp_path / "default")]) == 0
    retry = json.loads((tmp_path / "retry" / "rwth" / "lptn__rw3__cv0__s0" / "run.json").read_text(encoding="utf-8"))
    dflt = json.loads((tmp_path / "default" / "rwth" / "lptn__rw3__cv0__s0" / "run.json").read_text(encoding="utf-8"))
    assert retry["status"] == "done" and dflt["status"] == "done"
    assert (retry["settings"]["tau_hidden_min_s"], retry["settings"]["tau_hidden_max_s"]) == (3600.0, 7200.0)
    assert not [k for k in dflt["settings"] if k.startswith("tau_hidden")]
    assert dflt["settings"] == L.FitSettings().smoke(3).to_dict()
    assert retry["settings"] == retry1_settings().smoke(3).to_dict()
    # what reached the fit: the settings and the initial draw of each run
    assert len(seen) == 2
    assert seen[0][0] == retry1_settings().smoke(3) and seen[1][0] == L.FitSettings().smoke(3)
    want_retry = init_params("rw3", 0, L.init_parameters, retry1_settings())
    want_default = init_params("rw3", 0, _reference_init, L.FitSettings())
    for (_, got), want in zip(seen, (want_retry, want_default)):
        for k in want:
            assert torch.equal(got[k], want[k]), k
    assert not torch.equal(seen[0][1]["c"], seen[1][1]["c"])
