"""thermal.eval.conformal: conformal rank / quantile, profile scores, cross-conformal offset and CV+,
upper-bound metrics (hand-computed), Monte-Carlo coverage on exchangeable synthetic profiles, run files."""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

from thermal.eval.conformal import (
    UpperProfile,
    aggregate_upper,
    apply_offset,
    conformal_quantile,
    conformal_rank,
    cross_conformal_offset,
    cv_plus_upper,
    evaluate_upper,
    min_calibration_profiles,
    offset_table,
    profile_score,
    profile_scores,
    score_mask,
    upper_metrics,
    upper_per_profile_table,
    upper_table,
    write_conformal_run,
)


# ----------------------------------------------------------------------------------------------
# conformal rank and quantile
# ----------------------------------------------------------------------------------------------
def test_rank_and_minimum_profiles() -> None:
    assert conformal_rank(9, 0.1) == 9 and conformal_rank(8, 0.1) == 9      # (n+1)(1-a) = 9.0 / 8.1
    assert conformal_rank(19, 0.1) == 18 and conformal_rank(20, 0.1) == 19  # 18.0 / 18.9
    assert conformal_rank(64, 0.1) == 59                                     # 58.5 -> 59
    assert min_calibration_profiles(0.10) == 9
    assert min_calibration_profiles(0.05) == 19
    assert min_calibration_profiles(0.20) == 4
    for a in (0.3, 0.1, 0.05, 0.01):                                         # n_min = ceil((1 - a) / a)
        n = min_calibration_profiles(a)
        assert conformal_rank(n, a) <= n and conformal_rank(n - 1, a) > n - 1
    with pytest.raises(ValueError):
        conformal_rank(10, 1.0)


def test_conformal_quantile_exact_order_statistic(rng: np.random.Generator) -> None:
    s = rng.permutation(np.arange(1.0, 20.0))                                 # 1 .. 19
    c, k, n = conformal_quantile(s, 0.1)
    assert (c, k, n) == (18.0, 18, 19)                                        # not np.quantile's 17.2
    c, k, n = conformal_quantile(np.arange(1.0, 10.0), 0.1)                   # n = 9: k = 9 -> the max
    assert (c, k, n) == (9.0, 9, 9)
    c, k, n = conformal_quantile([3.0, 1.0, np.nan, 2.0, 5.0], 0.2)           # NaN dropped, n = 4, k = 4
    assert (c, k, n) == (5.0, 4, 4)
    with pytest.warns(RuntimeWarning, match=">= 9 calibration profiles"):
        c, k, n = conformal_quantile(np.arange(8.0), 0.1)
    assert math.isinf(c) and (k, n) == (9, 8)
    with pytest.raises(ValueError):
        conformal_quantile(np.arange(8.0), 0.1, strict=True)


# ----------------------------------------------------------------------------------------------
# masks and scores
# ----------------------------------------------------------------------------------------------
def test_score_mask_spikes_and_burn_in() -> None:
    y = np.full(300, 50.0)
    y[100] = 56.0                                                             # 6 K label glitch
    m = score_mask(y)
    assert not m[90:112].any() and m[:90].all() and m[112:].all()             # +-10 around the steps at 100, 101
    m = score_mask(y, ts=0.5, burn_in_s=20.0)                                 # first 40 samples
    assert not m[:40].any() and m[40:90].all()
    m = score_mask(y, exclude_spikes=False, valid=np.arange(300) < 250)
    assert m[:250].all() and not m[250:].any()


def test_profile_score_modes() -> None:
    r = np.arange(100.0)                                                      # residuals y - y+ = 0 .. 99
    y, yp = r + 10.0, np.full(100, 10.0)
    assert profile_score(y, yp, mode="max") == 99.0
    assert profile_score(y, yp, mode="quantile", q=0.9) == 89.0               # 90th smallest (inverted CDF)
    assert profile_score(y, yp, mode="quantile", q=0.99) == 98.0
    assert profile_score(y, yp, mode="quantile", q=1.0) == 99.0
    for q in (0.5, 0.9, 0.95, 0.975, 0.99):                                   # #{r <= s} >= q n
        s = profile_score(y, yp, mode="quantile", q=q)
        assert np.sum(r <= s) >= q * r.size
    mask = np.arange(100) < 50
    assert profile_score(y, yp, mask, mode="max") == 49.0
    assert math.isnan(profile_score(y, yp, np.zeros(100, dtype=bool)))
    d = profile_scores({1: y, 2: y - 5.0}, {1: yp, 2: yp}, mode="max")
    assert d == {1: 99.0, 2: 94.0}
    assert profile_scores(y, yp) == 99.0
    with pytest.raises(ValueError):
        profile_score(y, yp, mode="mean")


# ----------------------------------------------------------------------------------------------
# cross-conformal offset and CV+
# ----------------------------------------------------------------------------------------------
def test_cross_conformal_offset_pooled_and_groups() -> None:
    groups = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12, 13]]                # 13 is unscored
    scores = {p: float(p) for p in range(1, 13)}                              # n = 12
    off = cross_conformal_offset(scores, groups, alpha=0.2, mode="max")
    assert (off.n, off.k) == (12, 11)                                         # ceil(13 * 0.8) = ceil(10.4)
    assert off.c_conf == 11.0 and off.coverage_exact == pytest.approx(11 / 13)
    assert off.n_unscored == 1 and off.group_of[5] == 1 and off.min_profiles == 4
    g0, g2 = off.groups[0], off.groups[2]
    assert g0["n"] == 4 and g0["offset_within"] == 4.0                        # k = ceil(5 * 0.8) = 4 -> max
    assert g0["n_loo"] == 8 and g0["offset_loo"] == 12.0                      # scores 5..12, k = ceil(7.2) = 8
    assert g0["coverage_loo"] == 1.0
    assert g2["offset_loo"] == 8.0 and g2["coverage_loo"] == 0.0              # scores 1..8 vs 9..12
    d = off.to_dict()
    assert d["scores"]["3"] == 3.0 and d["c_conf"] == 11.0
    tab = offset_table(off)
    assert "pooled" in tab and "group 2" in tab and "11/12" in tab
    with pytest.raises(ValueError, match="not out-of-fold"):
        cross_conformal_offset({99: 1.0, **scores}, groups)
    with pytest.raises(ValueError, match="CV groups"):
        cross_conformal_offset(scores, [[1, 2], [2, 3]])
    with pytest.warns(RuntimeWarning):
        small = cross_conformal_offset({1: 1.0, 2: 2.0, 5: 3.0}, groups, alpha=0.1)
    assert math.isinf(small.c_conf)


def test_cv_plus_reduces_to_offset_for_identical_fold_models(rng: np.random.Generator) -> None:
    groups = [list(range(g * 4, g * 4 + 4)) for g in range(5)]                # 20 profiles in 5 groups
    scores = {p: float(rng.normal()) for g in groups for p in g}
    base = 60.0 + rng.normal(size=300)
    c, _, _ = conformal_quantile(scores.values(), 0.1)
    same = cv_plus_upper({g: base for g in range(5)}, scores, groups, 0.1)
    assert np.allclose(same, base + c, atol=1e-12)
    # different fold models: per step the k-th smallest of yplus_g(i) + s_i
    yp = {g: base + 0.5 * g for g in range(5)}
    got = cv_plus_upper(yp, scores, groups, 0.1)
    k = conformal_rank(20, 0.1)
    vals = np.stack([yp[p // 4] + scores[p] for p in scores])
    assert np.allclose(got, np.sort(vals, axis=0)[k - 1])
    with pytest.raises(ValueError, match="no y\\+"):
        cv_plus_upper({0: base}, scores, groups, 0.1)
    with pytest.warns(RuntimeWarning):
        inf = cv_plus_upper({0: base}, {0: 1.0, 1: 2.0}, groups, 0.1)
    assert np.isinf(inf).all()
    assert np.allclose(apply_offset(base, 2.0), base + 2.0)
    assert np.allclose(apply_offset({7: base}, 2.0)[7], base + 2.0)


# ----------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------
def test_upper_metrics_hand_computed() -> None:
    y = np.array([0.0, 0.0, 2.0, 2.0, 0.0, 3.0, 0.0, 0.0])
    yp = np.ones(8)
    yh = np.full(8, 0.5)
    m = upper_metrics(y, yp, yh, ts=0.5)                                      # violations at t = 2, 3, 5
    assert m["n"] == 8 and m["coverage"] == pytest.approx(5 / 8)
    assert m["violated"] == 1.0 and m["n_violation_steps"] == 3 and m["n_violation_episodes"] == 2
    assert m["violation_duration_s"] == 1.5 and m["longest_violation_s"] == 1.0
    assert m["max_violation_k"] == 2.0 and m["score_max"] == 2.0
    assert m["mean_margin_k"] == pytest.approx(0.5) and m["mean_excess_k"] == pytest.approx(1 - 7 / 8)
    mask = np.ones(8, dtype=bool)
    mask[3] = False                                                           # masked step ends the run
    m = upper_metrics(y, yp, yh, mask, ts=0.5)
    assert m["n"] == 7 and m["coverage"] == pytest.approx(5 / 7) and m["n_violation_episodes"] == 2
    assert m["longest_violation_s"] == 0.5
    m = upper_metrics(y, yp + 5.0, None)
    assert m["violated"] == 0.0 and m["max_violation_k"] == 0.0 and m["score_max"] == -3.0
    assert m["longest_violation_s"] == 0.0 and math.isnan(m["mean_margin_k"])
    m = upper_metrics(y, yp, mask=np.zeros(8, dtype=bool))
    assert m["n"] == 0 and math.isnan(m["coverage"])


def test_aggregate_upper_pooled() -> None:
    a = {"profile_id": 1, "start_class": "warm", **upper_metrics(np.array([0, 0, 2, 2, 0, 3, 0, 0.0]),
                                                                 np.ones(8), np.zeros(8))}
    b = {"profile_id": 2, "start_class": "near_coolant", **upper_metrics(np.zeros(2), np.ones(2), np.zeros(2))}
    agg = aggregate_upper([a, b])
    p = agg["pooled"]
    assert agg["n_profiles"] == 2 and agg["n_samples"] == 10
    assert p["coverage"] == pytest.approx(0.7)                                # (5 + 2) / 10
    assert p["share_profiles_violated"] == 0.5 and p["n_profiles_violated"] == 1
    assert p["violation_duration_s"] == 1.5 and p["n_violation_episodes"] == 2 and p["max_violation_k"] == 2.0
    assert p["mean_margin_k"] == pytest.approx(1.0)
    assert agg["metrics"]["coverage"]["min"] == pytest.approx(0.625)
    assert set(agg["by_start_class"]) == {"warm", "near_coolant"}


# ----------------------------------------------------------------------------------------------
# Monte-Carlo coverage on exchangeable synthetic profiles
# ----------------------------------------------------------------------------------------------
def _synthetic_profiles(rng: np.random.Generator, n: int, T: int = 60):
    """n exchangeable profiles: y = yhat + profile bias + AR(1) noise; raw bound y+ = yhat + 1 K."""
    yhat = 50.0 + 10.0 * rng.random((n, 1)) + np.linspace(0, 5, T)[None, :]
    e = rng.normal(size=(n, T))
    for t in range(1, T):
        e[:, t] = 0.9 * e[:, t - 1] + 0.44 * e[:, t]
    y = yhat + rng.normal(0.0, 0.7, size=(n, 1)) + e
    return y, yhat, yhat + 1.0


@pytest.mark.parametrize("alpha,n_cal,mode", [(0.10, 19, "max"), (0.20, 12, "max"), (0.10, 20, "quantile")])
def test_split_conformal_coverage_monte_carlo(alpha: float, n_cal: int, mode: str) -> None:
    """P(s_new <= c) = k / (n + 1) >= 1 - alpha for exchangeable scores; and the event means "the calibrated
    bound is never violated on the new profile" (max) / "covers >= q of its steps" (quantile)."""
    rng = np.random.default_rng(1234)
    q, draws = 0.9, 2000
    k = conformal_rank(n_cal, alpha)
    hits = 0
    for d in range(draws):
        y, yh, yp = _synthetic_profiles(rng, n_cal + 1)
        s = np.array([profile_score(y[i], yp[i], mode=mode, q=q) for i in range(n_cal + 1)])
        c, _, _ = conformal_quantile(s[:n_cal], alpha)
        ok = s[n_cal] <= c
        hits += int(ok)
        if d < 200:                                                           # event semantics
            m = upper_metrics(y[n_cal], yp[n_cal] + c, yh[n_cal])
            if mode == "max":
                assert m["violated"] == float(not ok)
            elif ok:
                assert m["coverage"] >= q
    cov, exact = hits / draws, k / (n_cal + 1)
    se = math.sqrt(exact * (1 - exact) / draws)
    print(f"\n  alpha {alpha} n {n_cal} {mode}: coverage {cov:.4f}, exact k/(n+1) = {exact:.4f}, SE {se:.4f}")
    assert exact >= 1 - alpha - 1e-12
    assert abs(cov - exact) < 4 * se
    assert cov >= 1 - alpha - 4 * se


# ----------------------------------------------------------------------------------------------
# evaluation, tables, run files
# ----------------------------------------------------------------------------------------------
def test_evaluate_upper_tables_and_run_files(tmp_path, rng: np.random.Generator) -> None:
    y, yh, yp = _synthetic_profiles(rng, 12, T=400)
    groups = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    masks = {i: score_mask(y[i]) for i in range(12)}
    scores = profile_scores({i: y[i] for i in range(12)}, {i: yp[i] for i in range(12)}, masks)
    off = cross_conformal_offset(scores, groups, alpha=0.2)
    profs = [UpperProfile(100 + i, y[i], yh[i], yp[i] - 0.5, score_mask(y[i]), "test",
                          "warm" if i else "near_coolant") for i in range(3)]
    rows, summary = evaluate_upper(profs, off.c_conf)
    assert len(rows) == 6 and set(summary) == {"raw", "calibrated"}
    raw, cal = summary["raw"]["test"]["pooled"], summary["calibrated"]["test"]["pooled"]
    assert cal["coverage"] >= raw["coverage"]
    assert cal["mean_margin_k"] == pytest.approx(raw["mean_margin_k"] + off.c_conf)
    tab = upper_table(summary)
    assert tab.splitlines()[2].startswith("| raw |") and "calibrated" in tab
    pp = upper_per_profile_table(rows)
    assert "| 100 | 101 | 102 |" in pp.splitlines()[0]
    p = write_conformal_run(tmp_path / "run", off, rows, summary, meta={"run_name": "toy"})
    doc = json.loads((p / "conformal.json").read_text())
    assert doc["run_name"] == "toy" and doc["offset"]["c_conf"] == pytest.approx(off.c_conf)
    assert "calibrated" in doc["summary"]
    lines = (p / "upper_per_profile.csv").read_text().splitlines()
    assert len(lines) == 7 and lines[0].startswith("variant,split,profile_id")
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                        # inf offset still serialises
        _, s_inf = evaluate_upper(profs, math.inf)
        write_conformal_run(tmp_path / "run_inf", off, rows, s_inf)
