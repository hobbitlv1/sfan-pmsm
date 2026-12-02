"""thermal.eval.metrics: hand-computed cases, robust L-inf variants, burn-in NaN handling, aggregation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from thermal.eval.metrics import (
    aggregate,
    compute_spike_mask,
    decimate_mean,
    mean_over_targets,
    multi_target_metrics,
    onepole_error_filter,
    profile_metrics,
    start_class,
)


def test_hand_computed_basic() -> None:
    y = np.zeros(6)
    yh = np.array([1.0, -2.0, 0.0, 0.0, 3.0, 0.0])
    m = profile_metrics(y, yh, ts=0.5, burn_in_s=1.0)          # burn-in = 2 samples
    assert m["n"] == 6
    assert m["mse"] == pytest.approx(14 / 6)
    assert m["rmse"] == pytest.approx(math.sqrt(14 / 6))
    assert m["mae"] == pytest.approx(1.0)
    assert m["bias"] == pytest.approx(2 / 6)
    assert m["linf"] == 3.0 and m["linf_med5"] == 3.0 and m["linf_robust"] == 3.0
    assert m["linf_after_burn_in"] == 3.0                        # samples 2..5
    assert m["linf_first_burn_in"] == 2.0                        # samples 0..1
    assert m["max_under"] == 2.0                                 # y - yhat at t = 1
    assert m["err_at_argmax_y"] == 1.0                           # argmax of a constant = 0
    assert m["mean_abs_err_top5pct_y"] == pytest.approx(1.0)     # all samples are >= q95 of a constant
    assert m["share_gt_2p5"] == pytest.approx(1 / 6)
    assert m["share_gt_5"] == 0.0
    # 5-min one-pole of e with ebar_{-1} = 0
    k = -math.expm1(-0.5 / 300.0)
    eb, ref = 0.0, 0.0
    for v in yh:
        eb += k * (v - eb)
        ref = max(ref, abs(eb))
    assert m["linf_filtered_5min"] == pytest.approx(ref)


def test_sign_convention_and_top5() -> None:
    y = np.arange(100, dtype=float)                               # top 5 % = samples 95..99
    yh = y.copy()
    yh[97] -= 4.0                                                 # under-prediction of 4 K at a hot sample
    m = profile_metrics(y, yh)
    assert m["max_under"] == 4.0 and m["bias"] == pytest.approx(-0.04)
    assert m["mean_abs_err_top5pct_y"] == pytest.approx(4.0 / 5)
    assert m["err_at_argmax_y"] == 0.0


def test_single_sample_spike_is_removed_by_both_robust_variants() -> None:
    y = np.full(200, 10.0)
    y[50] = 15.0                                                  # telemetry glitch on the label
    yh = np.full(200, 10.0)
    m = profile_metrics(y, yh)
    assert m["linf"] == 5.0
    assert m["linf_med5"] == 0.0                                  # the centred median removes it
    assert m["linf_spikemask"] == 0.0                             # +-10 samples around steps 50, 51 masked
    assert m["linf_robust"] == 0.0
    assert m["n_spike_masked"] == 22                              # samples 40..61


def test_long_glitch_needs_the_mask() -> None:
    y = np.full(200, 10.0)
    y[50:56] = 16.0                                               # 6-sample transient: median-5 keeps it
    yh = np.full(200, 10.0)
    m = profile_metrics(y, yh)
    assert m["linf_med5"] == pytest.approx(6.0)
    assert m["linf_spikemask"] == 0.0 and m["linf_robust"] == 0.0


def test_spike_mask_threshold_and_width() -> None:
    y = np.zeros(30)
    y[10:] = 2.5
    m = compute_spike_mask(y, threshold_k=2.0, half_width=2)
    assert np.flatnonzero(m).tolist() == [8, 9, 10, 11, 12]
    assert not compute_spike_mask(y, threshold_k=3.0).any()


def test_burn_in_longer_than_profile_gives_nan() -> None:
    m = profile_metrics(np.zeros(10), np.ones(10), ts=0.5, burn_in_s=1200.0)
    assert math.isnan(m["linf_after_burn_in"]) and math.isnan(m["linf_robust_after_burn_in"])
    assert m["linf_first_burn_in"] == 1.0


def test_peaks_metrics() -> None:
    y = np.zeros(20)
    yh = np.zeros(20)
    yh[5] = -3.0
    yh[15] = 1.0
    mask = np.zeros(20, bool)
    mask[3:8] = True
    m = profile_metrics(y, yh, peaks_mask=mask)
    assert m["linf_peaks"] == 3.0 and m["max_under_peaks"] == 3.0 and m["mae_peaks"] == pytest.approx(0.6)
    m0 = profile_metrics(y, yh, peaks_mask=np.zeros(20, bool))
    assert math.isnan(m0["linf_peaks"])


def test_onepole_error_filter_matches_loop() -> None:
    e = np.random.default_rng(1).standard_normal(500)
    k = -math.expm1(-0.5 / 300.0)
    ref = np.empty_like(e)
    s = 0.0
    for t, v in enumerate(e):
        s += k * (v - s)
        ref[t] = s
    np.testing.assert_allclose(onepole_error_filter(e), ref, rtol=0, atol=1e-12)


def test_start_class() -> None:
    assert start_class(50.6, 18.6, 26.4) == "warm"               # profile 53
    assert start_class(45.7, 81.5, 25.8) == "hot_coolant"        # profile 59
    assert start_class(27.0, 22.0, 25.0) == "near_coolant"       # +5 K vs coolant but near ambient
    assert start_class(30.0, 24.0, 23.0, threshold_k=5.0) == "warm"


def test_multi_target_and_mean_over_targets() -> None:
    Y = np.zeros((10, 2))
    Yh = np.zeros((10, 2))
    Yh[:, 0] = 1.0
    Yh[:, 1] = 3.0
    pt = multi_target_metrics(Y, Yh, ("pm", "sw"), peaks_mask=np.ones(10, bool))
    assert pt["pm"]["mse"] == 1.0 and pt["sw"]["mse"] == 9.0
    assert "linf_peaks" in pt["pm"] and "linf_peaks" not in pt["sw"]
    avg = mean_over_targets(pt)
    assert avg["mse"] == 5.0 and avg["linf"] == 2.0 and "linf_peaks" not in avg


def test_aggregate_pooled_and_classes() -> None:
    a = {**profile_metrics(np.zeros(10), np.ones(10)), "profile_id": 1, "start_class": "warm"}
    b = {**profile_metrics(np.zeros(30), np.full(30, 2.0)), "profile_id": 2, "start_class": "near_coolant"}
    agg = aggregate([a, b])
    assert agg["metrics"]["mse"]["mean"] == pytest.approx(2.5)        # (1 + 4) / 2
    assert agg["pooled"]["mse"] == pytest.approx((10 * 1 + 30 * 4) / 40)
    assert agg["metrics"]["linf"]["max"] == 2.0 and agg["metrics"]["linf"]["std"] == pytest.approx(0.5)
    assert agg["by_start_class"]["warm"]["profiles"] == [1]
    assert agg["by_start_class"]["near_coolant"]["metrics"]["linf"]["max"] == 2.0
    # nan-aware: the burn-in metric is NaN for these short profiles
    assert agg["metrics"]["linf_after_burn_in"]["n"] == 0


def test_decimate_mean() -> None:
    x = np.arange(20, dtype=float)
    np.testing.assert_allclose(decimate_mean(x, 8), [3.5, 11.5])
    X = np.stack([x, -x], axis=1)
    assert decimate_mean(X, 4).shape == (5, 2)
