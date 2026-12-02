"""Closed-form anchors: fast one-pole, streaming ridge, Foster features (exact fit of a synthetic
one-pole system), Hammerstein vs Wiener, EWMA features (TPEL eq. 2)."""

from __future__ import annotations

import numpy as np
import pytest

from thermal.data.features import onepole
from thermal.data.load import COLUMNS
from thermal.models.baselines import (
    LOSS_CHANNELS,
    TAU_GRID_S,
    ewma_feature_names,
    ewma_features,
    foster_feature_names,
    foster_features,
    make_ridge_foster,
    onepole_bank,
    onepole_fast,
)
from thermal.models.ridge import StreamingRidge

_C = {c: i for i, c in enumerate(COLUMNS)}


def _synthetic_profile(rng: np.random.Generator, n: int = 6000) -> np.ndarray:
    """Piecewise-constant random operating points + slow boundary temperatures, cached-array layout."""
    raw = np.zeros((n, len(COLUMNS)))
    seg = rng.integers(60, 600, size=n // 60)
    edges = np.cumsum(seg)
    lvl = lambda lo, hi: np.repeat(rng.uniform(lo, hi, len(seg)), seg)[:n]  # noqa: E731
    raw[:, _C["i_d"]] = lvl(-250, 0)
    raw[:, _C["i_q"]] = lvl(-200, 250)
    raw[:, _C["u_d"]] = lvl(-120, 60)
    raw[:, _C["u_q"]] = lvl(-20, 125)
    raw[:, _C["motor_speed"]] = lvl(0, 6000)
    t = np.arange(n)
    raw[:, _C["coolant"]] = 30 + 15 * np.sin(t / 3000.0 + rng.uniform(0, 3))
    raw[:, _C["ambient"]] = 24 + 2 * np.cos(t / 5000.0 + rng.uniform(0, 3))
    assert edges[-1] >= n
    return raw


def test_onepole_fast_equals_reference(rng: np.random.Generator) -> None:
    x = rng.standard_normal((500, 3)).cumsum(axis=0)
    taus = np.array([15.0, 300.0, 6000.0])
    for init in ("first", "zero", 2.5):
        np.testing.assert_allclose(onepole_fast(x, taus, init=init), onepole(x, taus, init=init), atol=1e-10)


def test_onepole_bank_layout(rng: np.random.Generator) -> None:
    x = rng.standard_normal((100, 2))
    b = onepole_bank(x, (15.0, 600.0))
    np.testing.assert_allclose(b[:, 1], onepole(x[:, 0], 600.0), atol=1e-12)
    np.testing.assert_allclose(b[:, 2], onepole(x[:, 1], 15.0), atol=1e-12)


def test_streaming_ridge_matches_lstsq(rng: np.random.Generator) -> None:
    X = rng.standard_normal((900, 5)) * [1, 10, 100, 0.1, 3] + [5, -2, 300, 0, 1]
    w = rng.standard_normal((5, 2))
    Y = X @ w + [1.0, -4.0] + 0.01 * rng.standard_normal((900, 2))
    acc = StreamingRidge(5, 2)
    for k in range(0, 900, 250):                          # accumulate in chunks
        acc.add(X[k:k + 250], Y[k:k + 250])
    sol = acc.solve([0.0])[0]
    A = np.c_[X, np.ones(900)]
    ref = np.linalg.lstsq(A, Y, rcond=None)[0]
    np.testing.assert_allclose(sol.W, ref[:5], atol=1e-8)
    np.testing.assert_allclose(sol.b, ref[5], atol=1e-6)
    # stronger alpha shrinks the standardised weights
    big = acc.solve([10.0])[0]
    assert np.linalg.norm(big.W * X.std(axis=0)[:, None]) < np.linalg.norm(sol.W * X.std(axis=0)[:, None])


def test_foster_feature_shapes_and_names(rng: np.random.Generator) -> None:
    raw = _synthetic_profile(rng, 800)
    for v in ("hammerstein", "wiener"):
        F = foster_features(raw, v)
        assert F.shape == (800, (len(LOSS_CHANNELS) + 2) * len(TAU_GRID_S))
        assert len(foster_feature_names(v)) == F.shape[1]
    # boundary features are coolant-relative and start at T(0) - T_c(0) (init 'first')
    F = foster_features(raw, "hammerstein")
    nb = len(LOSS_CHANNELS) * len(TAU_GRID_S)
    np.testing.assert_allclose(F[0, nb:nb + 8], 0.0, atol=1e-12)
    np.testing.assert_allclose(F[0, nb + 8:], raw[0, _C["ambient"]] - raw[0, _C["coolant"]], atol=1e-12)


def test_hammerstein_differs_from_wiener(rng: np.random.Generator) -> None:
    raw = _synthetic_profile(rng, 3000)
    h = foster_features(raw, "hammerstein")
    w = foster_features(raw, "wiener")
    j = LOSS_CHANNELS.index("i_s2") * len(TAU_GRID_S) + 5           # i_s^2 through tau = 25 min
    # filtered square >= square of filtered (Jensen); strictly greater under a switching load
    assert np.all(h[:, j] >= w[:, j] - 1e-12) and np.mean(h[:, j] - w[:, j]) > 1e-4


def test_ridge_foster_fits_a_synthetic_one_pole_system_exactly(rng: np.random.Generator) -> None:
    """pm = T_c + 30 OnePole_300s(i_s^2 / I^2) + 4 OnePole_1500s(|n| / N) + 0.5 (OnePole_720s(T_a) - T_c):
    a member of the Hammerstein Foster model class -> near-zero error on a held-out profile."""

    def target(raw: np.ndarray) -> np.ndarray:
        i_s2 = (raw[:, _C["i_d"]] ** 2 + raw[:, _C["i_q"]] ** 2) / 370.0**2
        n = np.abs(raw[:, _C["motor_speed"]]) / 6500.0
        tc, ta = raw[:, _C["coolant"]], raw[:, _C["ambient"]]
        return tc + 30 * onepole(i_s2, 300.0) + 4 * onepole(n, 1500.0) + 0.5 * (onepole(ta, 720.0) - tc)

    profs = []
    for _ in range(4):
        r = _synthetic_profile(rng)
        r[:, _C["pm"]] = target(r)
        for t in ("stator_winding", "stator_tooth", "stator_yoke"):
            r[:, _C[t]] = r[:, _C["coolant"]] + 0.1 * r[:, _C["pm"]]
        profs.append(r)
    # full 8-tau grid: exact in-sample (slow features are collinear on short synthetic profiles, so the
    # held-out check uses a well-conditioned grid that contains the true time constants)
    model = make_ridge_foster("hammerstein", alphas=[1e-13])
    model.fit(profs[:3], profs[2:3])
    for p in profs[:3]:
        assert np.abs(model.predict(p)[:, 0] - p[:, _C["pm"]]).max() < 1e-6
    small = make_ridge_foster("hammerstein", taus=(300.0, 720.0, 1500.0), alphas=[1e-13])
    small.fit(profs[:3], profs[2:3])
    err = np.abs(small.predict(profs[3])[:, 0] - profs[3][:, _C["pm"]])
    assert err.max() < 1e-6, err.max()
    assert model.n_params == 4 * (80 + 1)


def test_ewma_features_match_tpel_eq2(rng: np.random.Generator) -> None:
    raw = _synthetic_profile(rng, 120)
    F = ewma_features(raw, ("coolant", "i_d"), spans=(10,))
    assert F.shape == (120, 2 * 3) and ewma_feature_names(("coolant", "i_d"), (10,))[2] == "coolant_ewma10"
    x = raw[:, _C["coolant"]]
    a = 2.0 / 11.0
    t = 77
    w = (1 - a) ** np.arange(t + 1)
    mu = np.sum(w * x[t::-1]) / w.sum()
    assert F[t, 2] == pytest.approx(mu, rel=1e-10)
    # first EW-std sample is undefined in pandas -> 0
    assert F[0, 4] == 0.0
