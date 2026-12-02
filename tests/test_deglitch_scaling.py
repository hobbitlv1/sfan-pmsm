"""thermal.data.features step-1 additions: causal de-glitch (C contract) and fixed physical scaling."""

from __future__ import annotations

import numpy as np
import pytest

from thermal.data.features import (
    ALL_FEATURE_NAMES,
    PHYSICAL_LIMITS,
    causal_median,
    deglitch,
    deglitch_profile,
    feature_matrix,
    physical_limit_for,
    physical_scaling_stats,
    slew_limit,
)
from thermal.data.load import COLUMNS


def _naive_median(x: np.ndarray, w: int) -> np.ndarray:
    buf = [x[0]] * w
    out = []
    for v in x:
        buf = buf[1:] + [v]
        out.append(sorted(buf)[w // 2])
    return np.array(out)


def _naive_slew(x: np.ndarray, m: float) -> np.ndarray:
    y = x[0]
    out = []
    for v in x:
        d = min(max(v - y, -m), m)
        y = y + d
        out.append(y)
    return np.array(out)


@pytest.mark.parametrize("w", [1, 3, 5, 21])
def test_causal_median_matches_ring_buffer(rng: np.random.Generator, w: int) -> None:
    x = rng.standard_normal(300).cumsum()
    np.testing.assert_allclose(causal_median(x, w), _naive_median(x, w), atol=0)


def test_slew_matches_loop_and_is_vectorised(rng: np.random.Generator) -> None:
    X = rng.standard_normal((400, 2)).cumsum(axis=0) * 2.0
    out = slew_limit(X, 1.0)
    for c in range(2):
        np.testing.assert_allclose(out[:, c], _naive_slew(X[:, c], 1.0), atol=1e-12)
    assert np.all(np.abs(np.diff(out, axis=0)) <= 1.0 + 1e-12)


@pytest.mark.parametrize("mode", ["median5", "slew", "median5+slew"])
def test_causality(rng: np.random.Generator, mode: str) -> None:
    x = 20.0 + rng.standard_normal(200)
    x2 = x.copy()
    x2[120:] += 30.0                                   # future change
    np.testing.assert_array_equal(deglitch(x, mode)[:120], deglitch(x2, mode)[:120])


def test_dip_removal_and_bounding() -> None:
    base = np.full(100, 40.0)
    short = base.copy()
    short[50:52] = 5.0                                 # 2-sample dip: the 5-median removes it
    np.testing.assert_allclose(deglitch(short, "median5"), base)
    long = base.copy()
    long[50:58] = 5.0                                  # 8-sample dip (coolant median duration)
    assert deglitch(long, "median5").min() == 5.0      # passes the 5-median (delayed by 2 samples)
    s = deglitch(long, "slew", max_step_k=1.0)
    assert 40.0 - s.min() == pytest.approx(8.0)        # excursion bounded by m * duration
    np.testing.assert_allclose(s[-20:], 40.0)          # recovers
    np.testing.assert_array_equal(deglitch(long, "none"), long)
    np.testing.assert_array_equal(deglitch(long, "median+slew", window=21), deglitch(long, "median5+slew", window=21))
    with pytest.raises(ValueError):
        deglitch(long, "median3")


def test_deglitch_profile_touches_only_boundary_columns(rng: np.random.Generator) -> None:
    raw = rng.standard_normal((50, len(COLUMNS))).astype(np.float32) * 10
    out = deglitch_profile(raw, "slew", max_step_k=0.5)
    changed = np.flatnonzero(np.any(out != raw, axis=0))
    assert set(COLUMNS[i] for i in changed) <= {"coolant", "ambient"}
    assert out.dtype == raw.dtype


def test_physical_limits_values() -> None:
    st = physical_scaling_stats()
    s = dict(zip(st.names, st.scale))
    assert s["u_d"] == s["u_q"] == s["u_s"] == 135.0
    assert s["i_d"] == s["i_q"] == 320.0 and s["i_s"] == 370.0
    assert s["motor_speed"] == s["abs_n"] == 6500.0
    assert s["coolant"] == 120.0 and s["ambient"] == 50.0
    assert s["i_s2"] == 370.0**2 and s["u_s2"] == 135.0**2 and s["n2"] == 6500.0**2
    assert s["abs_n_u_s"] == 6500.0 * 135.0 and s["p_el"] == 1.5 * 135.0 * 370.0
    assert physical_limit_for("i_s2_abs_n") == 370.0**2 * 6500.0
    # psi bound: max over w of U w / (w^2 + w0^2)
    w0 = 2 * np.pi * 300 / 60
    w = np.linspace(0, 50 * w0, 200001)
    assert s["psi_q"] == pytest.approx(np.max(135.0 * w / (w * w + w0 * w0)), rel=1e-6)
    assert st.fold == "physical" and st.train_ids == ()
    with pytest.raises(KeyError):
        physical_limit_for("torque")


def test_physical_limits_cover_all_observed_values(real_profiles: dict[int, np.ndarray]) -> None:
    st = physical_scaling_stats(PHYSICAL_LIMITS, ALL_FEATURE_NAMES)
    mx = np.zeros(len(ALL_FEATURE_NAMES))
    for arr in real_profiles.values():
        mx = np.maximum(mx, np.abs(feature_matrix(arr, ALL_FEATURE_NAMES)).max(axis=0))
    ratio = mx / st.scale
    assert np.all(ratio < 1.0), dict(zip(ALL_FEATURE_NAMES, ratio.round(3)))
