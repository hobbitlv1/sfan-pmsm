"""Feature / one-pole reference tests (the C contract)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from thermal.data.features import (
    ALL_FEATURE_NAMES, DERIVED_NAMES, PHI_NAMES, ScalingStats, compute_scaling, derived_channels,
    feature_matrix, load_stats, onepole, onepole_coeffs, onepole_hold, save_stats, scale, unscale,
)
from thermal.data.load import COLUMNS


def naive_onepole(x: np.ndarray, taus: list[float], ts: float, y_init: list[float]) -> np.ndarray:
    """Per-sample, per-channel Python loop: y <- y + (1 - a)(x - y), a = exp(-ts/tau)."""
    T, C = x.shape
    y = np.empty((T, C))
    for c in range(C):
        a = math.exp(-ts / taus[c])
        state = y_init[c]
        for t in range(T):
            state = state + (1.0 - a) * (float(x[t, c]) - state)
            y[t, c] = state
    return y


def random_raw(rng: np.random.Generator, T: int = 500) -> np.ndarray:
    """Synthetic profile array [T, len(COLUMNS)] with plausible ranges (speed crosses zero)."""
    raw = np.empty((T, len(COLUMNS)))
    lo_hi = {"u_d": (-130, 130), "u_q": (-130, 130), "i_d": (-250, 0), "i_q": (-300, 300),
             "motor_speed": (-300, 6000), "coolant": (10, 100), "ambient": (8, 31), "torque": (-250, 260),
             "pm": (20, 115), "stator_winding": (18, 141), "stator_tooth": (18, 112), "stator_yoke": (18, 101)}
    for j, c in enumerate(COLUMNS):
        lo, hi = lo_hi[c]
        raw[:, j] = rng.uniform(lo, hi, T)
    raw[:5, COLUMNS.index("motor_speed")] = 0.0  # standstill samples
    return raw


@pytest.mark.parametrize("init", ["first", "zero", 3.5])
def test_onepole_matches_naive_loop(rng: np.random.Generator, init: object) -> None:
    x = rng.normal(size=(400, 4)) * 10 + 50
    taus = [0.7, 15.0, 600.0, 6000.0]
    y = onepole(x, np.array(taus), ts=0.5, init=init)
    y0 = {"first": list(x[0]), "zero": [0.0] * 4}.get(init, [init] * 4) if isinstance(init, str) else [init] * 4
    ref = naive_onepole(x, taus, 0.5, y0)
    np.testing.assert_allclose(y, ref, rtol=0, atol=1e-10)
    if init == "first":
        np.testing.assert_allclose(y[0], x[0], atol=1e-12)


def test_onepole_1d_and_float32(rng: np.random.Generator) -> None:
    x = rng.normal(size=1000) + 80.0
    y64 = onepole(x, 120.0)
    assert y64.shape == x.shape and y64.dtype == np.float64
    np.testing.assert_allclose(y64, naive_onepole(x[:, None], [120.0], 0.5, [x[0]])[:, 0], atol=1e-10)
    y32 = onepole(x.astype(np.float32), 120.0)
    assert y32.dtype == np.float32
    np.testing.assert_allclose(y32, y64, atol=2e-4)  # fp32 state, k precomputed in double


def test_onepole_coeffs_precision_and_validation() -> None:
    a, k = onepole_coeffs(np.array([15.0, 6000.0]))
    np.testing.assert_allclose(a + k, 1.0, rtol=0, atol=1e-15)
    assert k[1] == pytest.approx(0.5 / 6000.0, rel=1e-4)
    with pytest.raises(ValueError):
        onepole_coeffs(0.0)


@pytest.mark.parametrize("tau", [0.7, 40.0, 1500.0, 6000.0])
@pytest.mark.parametrize("n_steps", [1, 7, 600, 7200])
def test_closed_form_hold_matches_iteration(tau: float, n_steps: int) -> None:
    y0, x_hold = np.array([20.0, 95.0, -3.0]), np.array([80.0, 30.0, 4.0])
    x = np.broadcast_to(x_hold, (n_steps, 3))
    iterated = onepole(x, tau, init=y0)[-1]
    closed = onepole_hold(y0, x_hold, tau, n_steps)
    np.testing.assert_allclose(closed, iterated, rtol=1e-11, atol=1e-9)


def test_closed_form_broadcasts_over_horizons() -> None:
    horizons = np.array([60, 240, 600, 1800])[:, None]
    taus = np.array([15.0, 300.0, 6000.0])
    out = onepole_hold(np.zeros(3), np.ones(3), taus, horizons)
    assert out.shape == (4, 3)
    np.testing.assert_allclose(out, 1.0 - np.exp(-horizons * 0.5 / taus))


def test_derived_channels_match_naive_formulas(rng: np.random.Generator) -> None:
    raw = random_raw(rng, 200)
    col = {c: i for i, c in enumerate(COLUMNS)}
    d = derived_channels(*(raw[:, col[c]] for c in ("u_d", "u_q", "i_d", "i_q", "motor_speed")), omega0_rpm=300.0)
    assert tuple(d) == DERIVED_NAMES
    w0 = 2 * math.pi * 300.0 / 60
    for t in range(raw.shape[0]):
        ud, uq, i_d, i_q, n = (float(raw[t, col[c]]) for c in ("u_d", "u_q", "i_d", "i_q", "motor_speed"))
        w = 2 * math.pi * n / 60
        ref = {"i_s": math.hypot(i_d, i_q), "u_s": math.hypot(ud, uq), "i_s2": i_d**2 + i_q**2,
               "u_s2": ud**2 + uq**2, "abs_n": abs(n), "n2": n * n, "abs_n_u_s": abs(n) * math.hypot(ud, uq),
               "p_el": 1.5 * (ud * i_d + uq * i_q), "psi_q": uq * w / (w * w + w0 * w0),
               "psi_d": ud * w / (w * w + w0 * w0)}
        for k, v in ref.items():
            assert d[k][t] == pytest.approx(v, rel=1e-12, abs=1e-12), k
    assert np.all(d["psi_q"][:5] == 0.0)  # standstill -> 0, no division by zero


def test_feature_matrix_order_and_dtype(rng: np.random.Generator) -> None:
    raw = random_raw(rng, 50).astype(np.float32)
    phi = feature_matrix(raw, PHI_NAMES)
    assert phi.shape == (50, 14) and phi.dtype == np.float64
    np.testing.assert_array_equal(phi[:, PHI_NAMES.index("coolant")], raw[:, COLUMNS.index("coolant")])
    phi32 = feature_matrix(raw, PHI_NAMES, dtype=np.float32)
    assert phi32.dtype == np.float32
    np.testing.assert_allclose(phi32, phi, rtol=1e-5, atol=1e-6)
    with pytest.raises(KeyError):
        feature_matrix(raw, ["torque_hat"])


def test_scaling_round_trip_and_train_only(rng: np.random.Generator, tmp_path) -> None:
    profiles = {i: random_raw(rng, 300).astype(np.float32) for i in (1, 2, 3)}
    st = compute_scaling(profiles, [1, 2], "toy", ALL_FEATURE_NAMES, headroom=1.0)
    f_train = np.concatenate([feature_matrix(profiles[i], ALL_FEATURE_NAMES) for i in (1, 2)])
    x_t = scale(f_train, st)
    assert np.abs(x_t).max() == pytest.approx(1.0)
    np.testing.assert_allclose(unscale(x_t, st), f_train, rtol=1e-14, atol=1e-9)
    # subset by name
    phi = feature_matrix(profiles[1], PHI_NAMES)
    np.testing.assert_allclose(unscale(scale(phi, st, PHI_NAMES), st, PHI_NAMES), phi, rtol=1e-14, atol=1e-9)
    # a held-out profile never changes the constants
    profiles[3] *= 100.0
    st2 = compute_scaling(profiles, [1, 2], "toy", ALL_FEATURE_NAMES)
    np.testing.assert_array_equal(st.scale, st2.scale)
    # json round trip
    save_stats(st, tmp_path / "stats_toy.json")
    back = load_stats(tmp_path / "stats_toy.json")
    assert isinstance(back, ScalingStats) and back.names == st.names and back.train_ids == (1, 2)
    np.testing.assert_array_equal(back.scale, st.scale)
    assert back.targets["pm"]["max"] == st.targets["pm"]["max"]


def test_real_stats_files_match_recomputation(real_profiles, processed_dir, cfg) -> None:
    from thermal.data.splits import load_splits

    folds, _ = load_splits(processed_dir / "splits.json")
    st = load_stats(processed_dir / "stats_C.json")
    re = compute_scaling(real_profiles, folds["C"].train, "C", ALL_FEATURE_NAMES,
                         cfg["scaling"]["headroom"], cfg["features"]["omega0_rpm"])
    np.testing.assert_allclose(st.scale, re.scale, rtol=1e-15)
    assert set(st.train_ids).isdisjoint(folds["C"].test)


def test_config_matches_code_constants(cfg) -> None:
    """configs/data.yaml and the code constants describe the same contract."""
    from thermal.data.features import SCHED_NAMES
    from thermal.data.load import INPUT_COLUMNS, TARGET_COLUMNS
    from thermal.data.targets import FORECAST_HORIZONS

    assert tuple(cfg["columns"]["order"]) == COLUMNS
    assert tuple(cfg["columns"]["inputs"]) == INPUT_COLUMNS
    assert tuple(cfg["columns"]["targets"]) == TARGET_COLUMNS
    assert tuple(cfg["features"]["derived"]) == DERIVED_NAMES
    assert tuple(cfg["features"]["phi"]) == PHI_NAMES
    assert tuple(cfg["features"]["sched"]) == SCHED_NAMES
    assert tuple(cfg["forecast"]["horizons_steps"]) == FORECAST_HORIZONS
    assert "torque" not in PHI_NAMES and "torque" not in ALL_FEATURE_NAMES
