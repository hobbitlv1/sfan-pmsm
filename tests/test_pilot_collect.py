"""Step 15 pilot collector (``thermal.eval.pilot``, ``scripts/15_pilot_collect.py``): the {58, 71} rule and its
tie-breaker, the test-split exclusion, the decision rule (better / worse / indistinguishable, the §36.5 elimination,
the four gates of §36.2) and the restart-probe J against ``window_metrics``. Synthetic, fast."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from thermal.data.features import physical_scaling_stats
from thermal.data.load import COLUMNS, REPO_ROOT
from thermal.data.packing import ProfileInputs, prepare_profile
from thermal.eval import pilot as P
from thermal.eval.metrics import compute_spike_mask, median5
from thermal.eval.saved_state import window_metrics as startup_metrics
from thermal.models.sfan import SFAN, SFANConfig
from thermal.train.sfan_runner import window_metrics

V3D = REPO_ROOT / "configs" / "model" / "sfan_v3d.yaml"
FIELDS = ["split", "profile_id", "target", "start_class", "n", "mse", "mae", "rmse", "bias", "linf", "linf_robust",
          "linf_robust_after_burn_in", "status"]


def write_pp(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def pp_rows(rbi58: float, rbi71: float, mse58: float, mse71: float, n58: int = 300, n71: int = 100) -> list[dict]:
    """pm + one stator row for 58 (hpo) and 71 (val), and test rows whose numeric fields are not even numbers."""
    rows = []
    for split, pid, n, mse, rbi in (("val", 71, n71, mse71, rbi71), ("hpo", 58, n58, mse58, rbi58)):
        for tgt, scale in (("pm", 1.0), ("stator_winding", 10.0)):
            rows.append({"split": split, "profile_id": pid, "target": tgt, "start_class": "near_coolant", "n": n,
                         "mse": mse * scale, "mae": 0.5, "rmse": 1.0, "bias": 0.0, "linf": 9.0, "linf_robust": 8.0,
                         "linf_robust_after_burn_in": rbi * scale, "status": "ok"})
    for pid in (16, 20):
        rows.append({"split": "test", "profile_id": pid, "target": "pm", "start_class": "warm", "n": "TEST",
                     "mse": "never-parsed", "linf_robust_after_burn_in": "x", "status": "ok"})
    return rows


# ----------------------------------------------------------------------------------------------
# the {58, 71} rule, tie-breaker, test-split exclusion
# ----------------------------------------------------------------------------------------------
def test_rule_signals_and_tiebreak_on_synthetic_per_profile(tmp_path) -> None:
    cold = P.read_nontest_rows(write_pp(tmp_path / "cold.csv", pp_rows(4.0, 2.0, 3.0, 1.0)))
    orc = P.read_nontest_rows(write_pp(tmp_path / "orc.csv", pp_rows(3.0, 1.5, 2.0, 0.4)))
    assert sorted((r["split"], r["profile_id"], r["target"]) for r in cold) == [("hpo", 58, "pm"), ("val", 71, "pm")]
    s = P.rule_signals(cold, orc)
    assert s["rule"] == pytest.approx(3.0) and s["rule_58"] == 4.0 and s["rule_71"] == 2.0
    assert s["cold_pooled_mse"] == pytest.approx((300 * 3.0 + 100 * 1.0) / 400)          # n-weighted, not 2.0
    assert s["oracle_pooled_mse"] == pytest.approx((300 * 2.0 + 100 * 0.4) / 400)
    assert s["oracle_rbi"] == pytest.approx(2.25) and s["oracle_rbi_max"] == 3.0
    # tie-breaker: |d| < 0.1 K -> the lower cold pooled MSE ranks first; otherwise the lower rule
    t = P.rule_tiebreak(3.05, 3.0, 1.0, 2.0)
    assert t["tie"] and t["winner"] == "arm"
    t = P.rule_tiebreak(2.95, 3.0, 2.5, 2.0)
    assert t["tie"] and t["winner"] == "base"
    assert P.rule_tiebreak(3.0, 3.0, 2.0, 2.0)["winner"] == "base"                         # equal MSE: base stays
    t = P.rule_tiebreak(3.2, 3.0, 0.1, 2.0)
    assert not t["tie"] and t["winner"] == "base"                                          # MSE ignored outside a tie
    assert P.rule_tiebreak(2.8, 3.0, 9.0, 2.0)["winner"] == "arm"
    assert not P.rule_tiebreak(3.1 + 1e-9, 3.0, 0.1, 2.0)["tie"]


def test_test_split_rows_are_excluded_and_asserted(tmp_path) -> None:
    path = write_pp(tmp_path / "pp.csv", pp_rows(4.0, 2.0, 3.0, 1.0))
    rows = P.read_nontest_rows(path)                    # the test rows hold non-numbers: they are never parsed
    assert {r["split"] for r in rows} <= set(P.NONTEST_SPLITS)
    assert all(r["profile_id"] not in (16, 20) for r in rows)
    bad = rows + [{"split": "test", "profile_id": 16, "target": "pm", "n": 1.0, "mse": 1.0,
                   "linf_robust_after_burn_in": 1.0}]
    with pytest.raises(AssertionError, match="test"):
        P.assert_nontest(bad)
    with pytest.raises(AssertionError, match="test"):
        P.rule_signals(bad, rows)
    with pytest.raises(AssertionError, match="test"):
        P.rule_signals(rows, bad)
    # wrong split of a rule profile, missing profile
    wrong = [dict(r, split="val") if r["profile_id"] == 58 else r for r in rows]
    with pytest.raises(ValueError, match="split"):
        P.rule_signals(wrong, rows)
    with pytest.raises(ValueError, match="missing"):
        P.rule_signals([r for r in rows if r["profile_id"] != 71], rows)


def test_run_meta_and_constants_never_return_test_keys(tmp_path) -> None:
    (tmp_path / "metrics.json").write_text(json.dumps({
        "best_epoch": 799, "n_params": 1355, "state_layout": "v3d-73", "correction_share": 0.25,
        "splits": {"test": {"pm": {"pooled": {"mse": 1.0}}}}}), encoding="utf-8")
    meta = P.read_run_meta(tmp_path / "metrics.json")
    assert "splits" not in meta and "splits" not in P.META_KEYS
    assert meta["best_epoch"] == 799 and meta["correction_share"] == 0.25
    tau = [[[10.0 * (k + 1) * (1 + 0.1 * i + 0.01 * j) for k in range(8)] for j in range(8)] for i in range(4)]
    (tmp_path / "lc.json").write_text(json.dumps({
        "config": {"beta": 1.1, "beta_slow": None}, "tau0_s": [1.0] * 8,
        "tau_bounds_s": {"min": [0.5] * 8, "max": [2.0] * 8},
        "schedule_grid": {"speed_rpm": [0.0, 500, 1000, 2000, 3000, 4000, 5000, 6000.0],
                          "coolant_c": [20.0, 40.0, 60.0, 80.0], "tau_s": tau},
        "tau_at_speed_s": {"coolant_c": 40.0, "speed_0rpm": tau[1][0], "speed_6000rpm": tau[1][7]},
        "tau_observed_s": {"profiles": [16, 20], "min": [0.0] * 8}}), encoding="utf-8")
    t = P.read_tau(tmp_path / "lc.json")
    assert "tau_observed_s" not in t and t["beta"] == 1.1
    assert t["tau_0rpm_s"] == tau[1][0] and t["tau_6000rpm_s"] == tau[1][7]
    assert t["tau_6000rpm_coolant_range_s"]["min"] == tau[0][7] and t["tau_6000rpm_coolant_range_s"]["max"] == tau[3][7]


# ----------------------------------------------------------------------------------------------
# decision rule
# ----------------------------------------------------------------------------------------------
BASE = [1.0, 1.1, 0.9]                                   # mean 1.0, sd (ddof 0) 0.08165
SD = float(np.std(BASE))


def test_classify_and_compare() -> None:
    assert P.mean_sd(BASE) == pytest.approx((1.0, SD))
    c = P.compare([1.0 - SD - 1e-3], BASE)                # single-seed arm: the base's sd is the threshold
    assert c["class"] == P.BETTER and c["threshold"] == pytest.approx(SD) and c["arm_sd"] == 0.0
    assert P.compare([1.0 + SD + 1e-3], BASE)["class"] == P.WORSE
    assert P.compare([1.0 + SD - 1e-3], BASE)["class"] == P.SAME
    assert P.compare([1.0 - 0.5 * SD], BASE)["class"] == P.SAME
    assert P.classify(SD, SD) == P.SAME                   # 'exceeds' is strict
    # three-seed arm: the larger of the two sds
    arm = [0.6, 0.85, 1.1]                                 # mean 0.85, sd 0.204 > base sd
    c = P.compare(arm, BASE)
    assert c["threshold"] == pytest.approx(float(np.std(arm))) and c["class"] == P.SAME
    assert P.compare([0.5, 0.52, 0.48], BASE)["class"] == P.BETTER
    assert P.compare([math.nan], BASE)["class"] == P.NA and P.compare([math.inf], BASE)["class"] == P.NA
    assert P.classify(math.nan, 0.1) == P.NA


def cmp_all(**over: float) -> dict:
    """Comparisons of every gate signal; each arm value is the base mean 1.0 (indistinguishable) unless overridden."""
    keys = ("rule", "J", "oracle_pooled_mse", "oracle_rbi") + P.BACKBONE_KEYS
    return {k: P.compare([over.get(k, 1.0)], BASE) for k in keys}


def test_elimination_rule() -> None:
    worse, better = 1.0 + 2 * SD, 1.0 - 2 * SD
    d = P.decide("s15-beta-ln3", cmp_all(rule=worse, J=worse), 0.25, 0.25)
    assert d["eliminated"] and d["verdict"].startswith("dropped") and "gates" not in d
    for over in ({"rule": worse}, {"J": worse}, {"rule": worse, "J": better}, {}):
        d = P.decide("s15-underhot05", cmp_all(**over), 0.25, 0.25)
        assert not d["eliminated"] and d["verdict"].startswith("survives")
    assert P.decide("s15-x", cmp_all(rule=better, J=better), 1.0, 0.25)["verdict"].startswith("survives")


def test_restart_arm_gates() -> None:
    worse, better = 1.0 + 2 * SD, 1.0 - 2 * SD
    d = P.decide("s15-restart", cmp_all(J=better), 0.30, 0.25)
    g = d["gates"]
    assert d["restart_arm"] and g["passed"] and g["share_ratio"] == pytest.approx(1.2)
    assert d["verdict"].startswith("passes")
    # (ii) J must be better, indistinguishable is not enough
    d = P.decide("s15-restart", cmp_all(), 0.25, 0.25)
    assert not d["gates"]["ii"] and "fails gate(s) ii" in d["verdict"]
    # trading (i) or (iii) for (ii): reported, not adopted
    d = P.decide("s15-restart", cmp_all(J=better, oracle_pooled_mse=worse), 0.25, 0.25)
    assert not d["gates"]["i"] and "reported, not adopted" in d["verdict"] and "i" in d["verdict"]
    d = P.decide("s15-restart-start", cmp_all(J=better, bb_lsq_linf=worse), 0.25, 0.25)
    assert not d["gates"]["iii_backbone"] and d["gates"]["backbone_failed"] == ["bb_lsq_linf"]
    assert "reported, not adopted" in d["verdict"]
    d = P.decide("s15-restart", cmp_all(J=better), 0.25 * 1.5 + 1e-6, 0.25)       # share above 1.5 x base
    assert not d["gates"]["iii_share"] and not d["gates"]["iii"] and "reported, not adopted" in d["verdict"]
    assert P.decide("s15-restart", cmp_all(J=better), 0.25 * 1.5, 0.25)["gates"]["iii_share"]   # <= is allowed
    # (iv) fails alone: not adopted, but not a (i)/(iii) trade
    d = P.decide("s15-restart", cmp_all(J=better, oracle_rbi=worse), 0.25, 0.25)
    assert not d["gates"]["iv"] and not d["gates"]["passed"] and "fails gate(s) iv" in d["verdict"]
    # better on (i) / (iii) / (iv) counts as not worse; n/a never does
    assert P.decide("s15-restart", cmp_all(J=better, oracle_pooled_mse=better, bb_cold_mae=better),
                    0.2, 0.25)["gates"]["passed"]
    assert not P.decide("s15-restart", cmp_all(J=better, oracle_rbi=math.nan), 0.25, 0.25)["gates"]["iv"]
    # the elimination is still reported for an R-A arm, the gates decide it
    d = P.decide("s15-restart", cmp_all(rule=worse, J=worse), 0.25, 0.25)
    assert d["eliminated"] and d["verdict"].startswith("fails")


# ----------------------------------------------------------------------------------------------
# restart probe J
# ----------------------------------------------------------------------------------------------
def test_restart_summary_known_answer() -> None:
    def r(t0, v, n1=120, mae=1.0):
        return {"t0": t0, "finite": True, "pm_linf_robust": v,
                **{w: {"mae": mae, "max_abs": 2 * mae, "max_under": 3 * mae, "n": n1 if w == "0-1" else 0}
                   for w in P.BREAKDOWN_WINDOWS}}
    rows = [r(0, 2.0, mae=1.0), r(0, 4.0, mae=3.0), r(700, 10.0, mae=5.0), r(900, 20.0, mae=7.0)]
    s = P.restart_summary(rows)
    assert s["J"] == pytest.approx(9.0) and s["J_start"] == pytest.approx(3.0) and s["J_mid"] == pytest.approx(15.0)
    assert (s["n_restarts"], s["n_start"], s["n_mid"]) == (4, 2, 2)
    assert s["bd_0-1_mae"] == pytest.approx(4.0) and s["bd_0-1_max_under"] == pytest.approx(12.0)
    assert math.isnan(s["bd_5-20_mae"]) and "J_lsq" not in s                  # no restart reaches the window
    assert P.restart_summary(rows + [dict(r(5, 1.0), finite=False)])["J"] == math.inf
    assert P.restart_summary([])["J"] == math.inf


def tiny_profile(T: int = 1500, seed: int = 0) -> ProfileInputs:
    C = {n: i for i, n in enumerate(COLUMNS)}
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    raw = np.zeros((T, len(COLUMNS)))
    raw[:, C["i_d"]] = -40.0 + 10.0 * np.sin(t / 37.0)
    raw[:, C["i_q"]] = 80.0 + 30.0 * np.sin(t / 53.0)
    raw[:, C["u_d"]] = -30.0 + 5.0 * np.cos(t / 41.0)
    raw[:, C["u_q"]] = 60.0 + 10.0 * np.sin(t / 29.0)
    raw[:, C["motor_speed"]] = 2000.0 + 1500.0 * np.sin(t / 211.0)
    raw[:, C["torque"]] = 50.0
    raw[:, C["coolant"]], raw[:, C["ambient"]] = 45.0, 25.0
    raw[:, C["pm"]] = 60.0 + 15.0 * np.sin(t / 300.0) + rng.normal(0, 0.2, T)
    raw[200, C["pm"]] += 30.0                                  # a label spike: masked in the robust metric
    for k in ("stator_winding", "stator_tooth", "stator_yoke"):
        raw[:, C[k]] = 55.0 + 5.0 * np.sin(t / 250.0)
    return prepare_profile(raw.astype(np.float32), 7, physical_scaling_stats())


def test_probe_restarts_J_matches_window_metrics() -> None:
    torch.manual_seed(0)
    model = SFAN(SFANConfig.from_yaml(V3D)).eval()
    inp = tiny_profile()
    t0s, horizon_s, ts = [0, 180, 1000], 400.0, 0.5               # the last window is truncated at the profile end
    rows = P.probe_restarts(model, inp, t0s, horizon_s=horizon_s, ts=ts, with_lsq=True)
    assert [r["t0"] for r in rows] == t0s and [r["n_steps"] for r in rows] == [800, 800, 500]
    ypm = inp.y[:, 0].astype(np.float64)
    med, spike = median5(ypm), compute_spike_mask(ypm)
    assert spike[200]
    ref = []
    with torch.no_grad():
        for t0, r in zip(t0s, rows):
            sl = slice(t0, min(t0 + 800, inp.length))
            f = lambda a: torch.as_tensor(np.asarray(a[sl], dtype=np.float32))[None]   # noqa: E731
            yh = model.forward_profiles(f(inp.phi), f(inp.temps[:, 0]), f(inp.temps[:, 1]), None,
                                        init="cold").y[0].double().numpy()
            wm = window_metrics(yh, inp.y[sl], med[sl], spike[sl])
            assert r["pm_linf_robust"] == pytest.approx(wm["pm_linf_robust"], abs=1e-5)
            assert r["pm_linf_robust_check"] == pytest.approx(wm["pm_linf_robust"], abs=1e-5)
            sm = startup_metrics(yh[:, 0], ypm[sl], med[sl], spike[sl], ts)
            for w in P.BREAKDOWN_WINDOWS:
                for m in P.BREAKDOWN_METRICS:
                    assert r[w][m] == pytest.approx(sm[w][m], abs=1e-5, nan_ok=True)
            ref.append(wm["pm_linf_robust"])
    s = P.restart_summary(rows)
    assert s["J"] == pytest.approx(float(np.mean(ref)), abs=1e-5)
    assert s["J_start"] == pytest.approx(ref[0], abs=1e-5)
    assert s["J_mid"] == pytest.approx(float(np.mean(ref[1:])), abs=1e-5)
    assert s["n_restarts"] == 3 and math.isfinite(s["J_lsq"])
    # windows of 400 s: [0, 1) and [1, 5) min are reached by every restart, [5, 20) min by the two full windows
    assert rows[0]["5-20"]["n"] == 200 and rows[2]["5-20"]["n"] == 0


def test_step11_t0_generator_and_stored_lists() -> None:
    path = REPO_ROOT / "scripts" / "11_start_rule.py"
    spec = importlib.util.spec_from_file_location("_pilot_s11", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    for pid, T in ((58, 33382), (71, 14656), (5, 4000), (9, 3000)):
        assert P.step11_t0s(pid, T) == mod.restart_t0s(pid, T, mod.PROBE_N, mod.PROBE_RNG)
    t = P.step11_t0s(58, 33382)
    assert t[0] == 0 and len(t) == 41 and t[1:] == sorted(t[1:]) and min(t[1:]) >= 600 and max(t[1:]) < 33382 - 3600
    runs = P.STEP11_PROBE_RUNS
    rows = [{"signal": "probe", "rule": rule, "run": run, "pid": pid, "t0": t0, "pm_linf_robust": 1.0}
            for run in runs for pid in (58, 71) for t0 in (0, 700, 900) for rule in ("lsq", "run")]
    rows.append({"signal": "cv", "rule": "lsq", "run": "other", "pid": 58, "t0": 5, "pm_linf_robust": 1.0})
    assert P.stored_step11_t0s({"A": {"restarts": rows}}) == {58: [0, 700, 900], 71: [0, 700, 900]}
    bad = rows + [{"signal": "probe", "rule": "lsq", "run": runs[1], "pid": 71, "t0": 1234, "pm_linf_robust": 1.0}]
    with pytest.raises(ValueError, match="differ"):
        P.stored_step11_t0s({"A": {"restarts": bad}})
    assert P.stored_step11_rows({"A": {"restarts": rows}}, runs[0])[(71, 900)] == 1.0


# ----------------------------------------------------------------------------------------------
# step 16: the arm protocol f0, the gates of §36.21, --base, the collector on synthetic folders
# ----------------------------------------------------------------------------------------------
def test_start_signals_and_protocol_map(tmp_path) -> None:
    rows = P.read_nontest_rows(write_pp(tmp_path / "f0.csv", pp_rows(3.0, 1.5, 2.0, 0.4)))
    cold = P.read_nontest_rows(write_pp(tmp_path / "cold.csv", pp_rows(4.0, 2.0, 3.0, 1.0)))
    s = P.start_signals(rows, "f0")
    assert set(s) == set(P.F0_START_KEYS)
    r = P.rule_signals(cold, rows)
    assert all(s[f"f0_{k}"] == r[f"oracle_{k}"] for k in P.START_SUFFIXES)
    assert P.start_signals(rows, "oracle") == {k: v for k, v in r.items() if k.startswith("oracle_")}
    bad = rows + [{"split": "test", "profile_id": 16, "target": "pm", "n": 1.0, "mse": 1.0,
                   "linf_robust_after_burn_in": 1.0}]
    with pytest.raises(AssertionError, match="test"):
        P.start_signals(bad, "f0")
    assert P.protocol_map("oracle") == {}
    m = P.protocol_map("f0")
    assert m["oracle_pooled_mse"] == "f0_pooled_mse" and m["oracle_rbi"] == "f0_rbi"
    assert m["bb_lsq_rbi"] == "bb_f0_rbi" and m["full_lsq_mae"] == "full_f0_mae"
    assert not any(k.startswith(("bb_cold", "rule", "J")) for k in m)        # the cold side is never remapped
    assert set(m.values()) == set(P.F0_START_KEYS + P.F0_BACKBONE_KEYS + P.F0_FULL_KEYS)
    with pytest.raises(ValueError, match="protocol"):
        P.protocol_map("lsq")
    assert "correction_share_f0" in P.META_KEYS and "splits" not in P.META_KEYS


def test_f0_joint_gates() -> None:
    worse, better = 1.0 + 2 * SD, 1.0 - 2 * SD
    d = P.decide_f0_joint("s16-f0joint-mix10", cmp_all(), 0.30, 0.35, 0.25)       # J indistinguishable: not worse
    g = d["gates"]
    assert g["passed"] and g["ii"] and d["verdict"].startswith("passes the §36.21")
    assert g["share_ratio"] == pytest.approx(1.2) and g["share_ratio_f0"] == pytest.approx(1.4)
    assert d["f0_joint_arm"] and "f0" in d["protocol"]["arm"] and "lsq" in d["protocol"]["base"]
    assert not P.decide_f0_joint("x", cmp_all(J=worse), 0.25, 0.25, 0.25)["gates"]["ii"]
    # (iii): both shares <= 1.5 x the base's lsq mean, each one alone fails it
    d = P.decide_f0_joint("x", cmp_all(), 0.25, 0.25 * 1.5 + 1e-6, 0.25)
    assert d["gates"]["iii_share_lsq"] and not d["gates"]["iii_share_f0"] and not d["gates"]["iii"]
    assert d["verdict"] == "fails gate(s) iii of §36.21: reported, not adopted"
    d = P.decide_f0_joint("x", cmp_all(), 0.25 * 1.5 + 1e-6, 0.25, 0.25)
    assert not d["gates"]["iii_share_lsq"] and d["gates"]["iii_share_f0"] and not d["gates"]["passed"]
    assert P.decide_f0_joint("x", cmp_all(), 0.25 * 1.5, 0.25 * 1.5, 0.25)["gates"]["iii_share"]
    d = P.decide_f0_joint("x", cmp_all(bb_lsq_rbi=worse), 0.25, 0.25, 0.25)
    assert d["gates"]["backbone_failed"] == ["bb_lsq_rbi"] and not d["gates"]["iii"]
    d = P.decide_f0_joint("x", cmp_all(oracle_pooled_mse=worse, oracle_rbi=math.nan), 0.25, 0.25, 0.25)
    assert not d["gates"]["i"] and not d["gates"]["iv"] and "fails gate(s) i, iv" in d["verdict"]
    d = P.decide_f0_joint("x", cmp_all(rule=worse, J=worse), 0.25, 0.25, 0.25)
    assert d["eliminated"] and not d["gates"]["passed"]                       # reported; the gates decide
    assert P.decide_f0_joint("x", cmp_all(rule=worse, J=better), 0.25, 0.25, 0.25)["gates"]["passed"]
    # the fold-D candidate: mix10 first, dense5 only when mix10 fails, none when both fail
    ok = P.decide_f0_joint("s16-f0joint-mix10", cmp_all(), 0.25, 0.25, 0.25)
    bad = P.decide_f0_joint("s16-f0joint-dense5", cmp_all(J=worse), 0.25, 0.25, 0.25)
    assert P.fold_d_candidate({"s16-f0joint-dense5": ok, "s16-f0joint-mix10": ok})["candidate"] == "s16-f0joint-mix10"
    assert P.fold_d_candidate({"s16-f0joint-mix10": bad, "s16-f0joint-dense5": ok})["candidate"] == "s16-f0joint-dense5"
    fd = P.fold_d_candidate({"s16-f0joint-mix10": bad, "s16-f0joint-dense5": bad})
    assert fd["candidate"] is None and "nothing adopted" in fd["text"]


def _collector():
    name = "pilot_collect_under_test"
    if name in sys.modules:
        return sys.modules[name]
    n_threads = torch.get_num_threads()
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "15_pilot_collect.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        torch.set_num_threads(n_threads)                  # the script sets 2 threads at import
    return mod


def _lc() -> dict:
    tau = [[[10.0 * (k + 1) for k in range(8)] for _ in range(8)] for _ in range(4)]
    return {"config": {"beta": 0.69}, "tau0_s": [1.0] * 8, "tau_bounds_s": {"min": [0.5] * 8, "max": [2.0] * 8},
            "schedule_grid": {"speed_rpm": [0.0, 500, 1000, 2000, 3000, 4000, 5000, 6000.0],
                              "coolant_c": [20.0, 40.0, 60.0, 80.0], "tau_s": tau},
            "tau_at_speed_s": {"coolant_c": 40.0, "speed_0rpm": tau[1][0], "speed_6000rpm": tau[1][7]}}


def write_synthetic_run(root: Path, variant: str, seed: int, folders: dict[str, tuple], listed: list[str],
                        meta: dict) -> None:
    """One run set: per_profile.csv per folder (``pp_rows`` arguments), done.json in the primary listing ``listed``,
    metrics.json (+ learned_constants.json) in the primary."""
    def name(init):
        return f"sfan__{variant}__C__{init}__dg-slew1__s{seed}"
    for init, args in folders.items():
        d = root / name(init)
        d.mkdir(parents=True, exist_ok=True)
        write_pp(d / "per_profile.csv", pp_rows(*args))
    od = root / name("oracle")
    (od / "done.json").write_text(json.dumps({"primary": name("oracle"), "folders": [name(i) for i in listed]}))
    (od / "metrics.json").write_text(json.dumps({"variant": variant, "seed": seed, "n_params": 1814, **meta,
                                                 "splits": {"test": "never read"}}))
    (od / "learned_constants.json").write_text(json.dumps(_lc()))


def _fake_model_signals(shares: dict[str, tuple[float, float]], bb: dict[str, dict[str, float]]):
    """Stand-in of ``model_signals`` (no model, no data): per variant the lsq / f0 correction shares and the
    backbone-only values per init label; J equal for every model."""
    def fake(od, variant, seed, cache, t0s, protocol="oracle"):
        j = 1.0 + 0.01 * (seed - 1)
        inits = P.BB_INITS_F0 if protocol == "f0" else P.BB_INITS
        sig = {"correction_share": shares[variant][0] * j}
        for init in inits:
            for m in P.BB_METRICS:
                sig[f"bb_{init}_{m}"] = bb[variant][init] * j
                sig[f"full_{init}_{m}"] = bb[variant][init] * j
        if protocol == "f0":
            sig["correction_share_f0"] = shares[variant][1] * j
        rs = {"J": 5.0 * j, "J_start": 6.0 * j, "J_mid": 4.0 * j, "J_lsq": 3.0 * j, "n_restarts": 2, "n_start": 1,
              "n_mid": 1, **{k: 1.0 for k in P.BREAKDOWN_KEYS}}
        sig.update({k: rs[k] for k in ("J", "J_start", "J_mid", "J_lsq") + P.BREAKDOWN_KEYS})
        per = {71: {init: {kind: {v: 1.0 for v in P.BB_METRICS.values()} for kind in ("backbone", "full")}
                    for init in inits}}
        rows = [{"pid": 58, "t0": 0, "pm_linf_robust": 5.0, "pm_linf_robust_check": 5.0, "pm_linf_robust_lsq": 3.0}]
        return {"signals": sig, "bb": {"per_profile": per}, "bb_inits": inits, "rows": rows, "restart_summary": rs,
                "n_train": 62, "layout": "v3d-73", "spec": None}
    return fake


@pytest.mark.parametrize("f0_share", [0.30, 0.40])
def test_collector_f0_protocol_on_synthetic_folders(tmp_path, monkeypatch, f0_share) -> None:
    S = _collector()
    root = tmp_path / "runs"
    base, arm, arm2 = "v3d-rpos", "s16-f0joint-mix10", "s16-f0joint-dense5"
    for s in (0, 1, 2):
        j = 1.0 + 0.01 * (s - 1)
        cold = (4.0 * j, 2.0 * j, 3.0 * j, 1.0 * j)
        write_synthetic_run(root, base, s, {"oracle": (3.0 * j, 1.5 * j, 2.0 * j, 0.4 * j), "cold": cold,
                                            "oracle-pm": (9, 9, 9, 9)}, ["oracle", "cold", "oracle-pm"],
                            {"correction_share": 0.25 * j})
        # the arm: lsq folder clearly worse (context), f0 folder equal to the base's lsq (the comparable start)
        write_synthetic_run(root, arm, s, {"oracle": (9.0 * j, 4.5 * j, 6.0 * j, 1.2 * j), "cold": cold,
                                           "oracle-pm": (9, 9, 9, 9), "f0": (3.0 * j, 1.5 * j, 2.0 * j, 0.4 * j)},
                            ["oracle", "cold", "oracle-pm", "f0"],
                            {"correction_share": 0.26 * j, "correction_share_f0": f0_share * j})
    # dense5 seed 0: its done.json does not list an f0 folder -> skipped under --arm-protocol f0
    write_synthetic_run(root, arm2, 0, {"oracle": (3, 1.5, 2, 0.4), "cold": (4, 2, 3, 1), "oracle-pm": (9, 9, 9, 9),
                                        "f0": (3, 1.5, 2, 0.4)}, ["oracle", "cold", "oracle-pm"], {})
    sel = {"A": {"restarts": [{"signal": "probe", "rule": "lsq", "run": r, "pid": p, "t0": t, "pm_linf_robust": 1.0}
                              for r in P.STEP11_PROBE_RUNS for p in (58, 71) for t in (0, 700)]}}
    (tmp_path / "select.json").write_text(json.dumps(sel))
    monkeypatch.setattr(S, "SELECT_JSON", tmp_path / "select.json")
    shares = {base: (0.25, None), arm: (0.26, f0_share)}
    bb = {base: {"cold": 2.0, "lsq": 2.0}, arm: {"cold": 2.0, "lsq": 2.6, "f0": 2.0}}
    monkeypatch.setattr(S, "model_signals", _fake_model_signals(shares, bb))
    n_threads = torch.get_num_threads()
    md, js = tmp_path / "out.md", tmp_path / "out.json"
    try:
        assert S.main(["--arms", arm, arm2, "--seeds", "0", "1", "2", "--base", base, "--arm-protocol", "f0",
                       "--runs-root", str(root), "--out-md", str(md), "--out-json", str(js)]) == 0
    finally:
        torch.set_num_threads(n_threads)
    doc = json.loads(js.read_text(encoding="utf-8"))
    assert doc["settings"]["base_variant"] == base and doc["settings"]["arm_protocol"] == "f0"
    assert doc["settings"]["key_map"] == P.protocol_map("f0")
    assert list(doc["arms"]) == [arm] and any(arm2 in n and "not listed" in n for n in doc["notes"])
    a = doc["arms"][arm]
    assert a["seeds"] == [0, 1, 2] and a["protocol"] == "f0" and a["per_seed"][0]["f0_run"].endswith("__f0__dg-slew1__s0")
    # gates (i) / (iv): the arm's f0 folder against the base's oracle folder (equal), the arm's lsq folder as context
    c, ctx = a["compare"], a["compare_context"]
    assert c["oracle_pooled_mse"]["arm_mean"] == pytest.approx(c["oracle_pooled_mse"]["base_mean"])
    assert c["oracle_pooled_mse"]["class"] == P.SAME and c["oracle_rbi"]["class"] == P.SAME
    assert ctx["oracle_pooled_mse"]["class"] == P.WORSE and ctx["oracle_rbi"]["class"] == P.WORSE
    assert c["bb_lsq_mae"]["class"] == P.SAME and ctx["bb_lsq_mae"]["class"] == P.WORSE
    assert c["J"]["class"] == P.SAME and c["rule"]["class"] == P.SAME
    assert a["summary"]["correction_share_f0"]["mean"] == pytest.approx(f0_share)
    ck = a["per_seed"][1]["checks"]
    assert ck["correction_share_f0_abs_diff"] == pytest.approx(0.0) and ck["correction_share_abs_diff"] == pytest.approx(0)
    d = doc["verdicts"][arm]
    g = d["gates"]
    assert g["i"] and g["ii"] and g["iv"] and g["iii_backbone"] and g["iii_share_lsq"]
    assert g["share_ratio"] == pytest.approx(0.26 / 0.25) and g["share_ratio_f0"] == pytest.approx(f0_share / 0.25)
    text = md.read_text(encoding="utf-8")
    assert "# Step 16 (plan §36.21)" in text and f"`sfan__{base}__C__{{oracle,cold}}__dg-slew1__s{{0,1,2}}`" in text
    assert "own `oracle` (lsq) folder, context" in text and "— under f0" in text and "**base** `v3d-rpos`" in text
    assert f"the base `{base}` is read under lsq" in text and "comparable start f0" in text
    if f0_share <= 0.375:
        assert g["passed"] and doc["fold_d"]["candidate"] == arm and f"fold-D candidate: `{arm}`" in text
    else:
        assert not g["iii_share_f0"] and not g["passed"] and doc["fold_d"]["candidate"] is None
        assert "fails gate(s) iii of §36.21" in d["verdict"] and "(share f0)" in text and "no fold-D run" in text
    assert "never" not in json.dumps(doc["base"])                         # metrics.json 'splits' never read


def test_collector_output_paths_and_completeness(tmp_path) -> None:
    S = _collector()
    assert S.output_paths("v3-dense", "oracle", None, None) == (S.OUT_MD, S.OUT_JSON)
    md, js = S.output_paths("v3d-rpos", "f0", None, None)
    assert md.name == "step16_f0_joint_pilot.md" and js.name == "step16_f0_joint_pilot.json"
    assert S.output_paths("v3d-rpos", "oracle", None, None)[0].name == "step15_pilot_tables_base-v3d-rpos.md"
    assert S.output_paths("v3d-rpos", "f0", tmp_path / "a.md", tmp_path / "a.json") == (tmp_path / "a.md",
                                                                                      tmp_path / "a.json")
    write_synthetic_run(tmp_path, "s16-f0joint-mix10", 0, {"oracle": (3, 1, 2, 1), "cold": (3, 1, 2, 1)},
                        ["oracle", "cold", "f0"], {})
    assert S.completeness(tmp_path, "s16-f0joint-mix10", 0) == (False, "evaluation folder "
                                                                "sfan__s16-f0joint-mix10__C__f0__dg-slew1__s0 incomplete")
    write_pp((tmp_path / "sfan__s16-f0joint-mix10__C__f0__dg-slew1__s0").mkdir() or
             tmp_path / "sfan__s16-f0joint-mix10__C__f0__dg-slew1__s0" / "per_profile.csv", pp_rows(3, 1, 2, 1))
    assert S.completeness(tmp_path, "s16-f0joint-mix10", 0, ("f0",)) == (True, "")
    write_synthetic_run(tmp_path, "s16-f0joint-dense5", 0, {"oracle": (3, 1, 2, 1), "cold": (3, 1, 2, 1)},
                        ["oracle", "cold"], {})
    ok, why = S.completeness(tmp_path, "s16-f0joint-dense5", 0, ("f0",))
    assert not ok and "not listed" in why
    assert S.completeness(tmp_path, "s16-f0joint-dense5", 0) == (True, "")
