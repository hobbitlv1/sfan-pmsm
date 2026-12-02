"""Step 15 confirmation scorer (``thermal.eval.confirm``, ``scripts/15_confirm_collect.py``): startup-window and
session metrics, pooling, the decision rules (larger-sd, 4-of-5), the fold-D-only split guard, run-completeness
skipping and both collectors end to end on synthetic run folders. Synthetic, fast; never reads the cache or
``reports/runs``."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from thermal.data.load import REPO_ROOT
from thermal.eval import confirm as C
from thermal.eval import pilot as P
from thermal.eval.metrics import aggregate, profile_metrics

TARGETS = ["pm", "stator_winding", "stator_tooth", "stator_yoke"]


# ----------------------------------------------------------------------------------------------
# synthetic run folders
# ----------------------------------------------------------------------------------------------
def make_label(pid: int, T: int) -> np.ndarray:
    """Smooth rotor trace (no spike: |dy| << 2 K), float32-exact."""
    t = np.arange(T, dtype=np.float64)
    y = 40.0 + 0.3 * pid + 15.0 * np.sin(2 * np.pi * t / (1.7 * T + 50.0)) + 0.002 * t
    return y.astype(np.float32).astype(np.float64)


def make_pred(y: np.ndarray, scale: float, pid: int, seed: int) -> np.ndarray:
    t = np.arange(y.shape[0], dtype=np.float64)
    err = scale * (0.6 + np.sin(2 * np.pi * t / 400.0 + 0.1 * pid + 0.7 * seed))
    return (y + err).astype(np.float32).astype(np.float64)


def write_folder(root: Path, name: str, spec: dict, scored: dict[str, dict[int, np.ndarray]],
                 labels: dict[int, np.ndarray], classes: dict[int, str], extra_rows: list[dict] | None = None) -> Path:
    """config.yaml (spec), preds.npz (4 targets), per_profile.csv (rows from ``profile_metrics``) of one folder;
    ``scored`` = {split: {pid: yhat_pm}}."""
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(yaml.safe_dump({"spec": spec}), encoding="utf-8")
    arrays, rows = {}, []
    for split, preds in scored.items():
        for pid, yh in preds.items():
            y = labels[pid]
            Y = np.stack([y + 2.0 * j for j in range(4)], 1).astype(np.float32)
            Yh = np.stack([yh + 2.0 * j for j in range(4)], 1).astype(np.float32)
            arrays[f"{split}/p{pid:03d}/y"], arrays[f"{split}/p{pid:03d}/yhat"] = Y, Yh
            for j, tgt in enumerate(TARGETS):
                m = profile_metrics(Y[:, j].astype(np.float64), Yh[:, j].astype(np.float64))
                rows.append({"split": split, "profile_id": pid, "target": tgt, "start_class": classes[pid], **m})
    arrays["targets"] = np.array(TARGETS)
    np.savez_compressed(d / "preds.npz", **arrays)
    rows += extra_rows or []
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(d / "per_profile.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return d


def write_set(root: Path, oracle_name: str, spec: dict, scored_by_init: dict[str, dict], labels, classes,
              done: dict | None | str = "ok", extra_rows: list[dict] | None = None) -> None:
    """One run set: an ``oracle`` and a ``cold`` folder (names from the oracle name) + done.json in the oracle one
    (``done`` = 'ok' -> finished, a dict -> written as is, None -> no done.json)."""
    names = {}
    for init, scored in scored_by_init.items():
        parts = oracle_name.split("__")
        name = "__".join(parts[:3] + [init] + parts[4:])
        names[init] = name
        write_folder(root, name, spec, scored, labels, classes, extra_rows)
    if done == "ok":
        (root / oracle_name / "done.json").write_text(json.dumps({"primary": oracle_name,
                                                                   "folders": list(names.values())}))
    elif isinstance(done, dict):
        (root / oracle_name / "done.json").write_text(json.dumps(done))


D_LEN = {11: 2600, 18: 3000, 32: 2700, 41: 2500, 46: 600, 47: 700, 64: 2800, 73: 2900}
GARBAGE_TEST = [{"split": "test", "profile_id": 16, "target": "pm", "start_class": "warm", "n": "TEST",
                 "mse": "never-parsed", "linf_robust_after_burn_in": "x", "status": "ok"}]


def d_world(tmp_path: Path):
    labels = {p: make_label(p, T) for p, T in D_LEN.items()}
    classes = dict(C.D_CLASSES)
    return tmp_path / "runs", labels, classes


def write_d_set(root, variant, seed, scale, labels, classes, done="ok", skip_cold=False):
    scored = {init: {"test": {p: make_pred(labels[p], scale * (1.3 if init == "cold" else 1.0), p, seed)
                              for p in C.D_TEST}} for init in C.INITS}
    if skip_cold:
        scored.pop("cold")
    write_set(root, C.d_run_name(variant, "oracle", seed), {"variant": variant, "fold": "D", "seed": seed},
              scored, labels, classes, done)


# ----------------------------------------------------------------------------------------------
# per-session metrics, startup windows
# ----------------------------------------------------------------------------------------------
def test_session_metrics_startup_windows() -> None:
    T = 3000
    y = make_label(3, T)
    e = np.empty(T)
    e[:120], e[120:600], e[600:2400], e[2400:] = 1.0, -3.0, 2.0, 0.5
    s = C.session_metrics(y, y + e)
    assert s["n"] == T and math.isclose(s["hours"], T * 0.5 / 3600)
    for w, n, mae, bias, mx, under in (("0-1", 120, 1.0, 1.0, 1.0, -1.0), ("1-5", 480, 3.0, -3.0, 3.0, 3.0),
                                       ("5-20", 1800, 2.0, 2.0, 2.0, -2.0), ("20-end", 600, 0.5, 0.5, 0.5, -0.5)):
        assert s[f"w{w}_n"] == n
        assert s[f"w{w}_mae"] == pytest.approx(mae) and s[f"w{w}_bias"] == pytest.approx(bias)
        assert s[f"w{w}_max_abs"] == pytest.approx(mx, abs=1e-3)       # med5 of a smooth trace ~ the trace
        assert s[f"w{w}_max_abs_raw"] == pytest.approx(mx)
        assert s[f"w{w}_max_under"] == pytest.approx(under, abs=1e-3)
    assert s["mse"] == pytest.approx((120 * 1 + 480 * 9 + 1800 * 4 + 600 * 0.25) / T)
    assert s["rmse"] == pytest.approx(math.sqrt(s["mse"]))
    assert s["linf"] == pytest.approx(3.0) and s["max_under"] == pytest.approx(3.0)
    assert s["rbi"] == pytest.approx(s["w20-end_max_abs"])              # same burn-in index, reference, mask
    assert s["status"] == "ok"

    short = C.session_metrics(y[:1000], y[:1000] + 1.0)                    # 8.3 min: no burn-in, no >20 min
    assert math.isnan(short["rbi"]) and short["w20-end_n"] == 0 and math.isnan(short["w20-end_mae"])
    assert short["w5-20_n"] == 400 and short["w0-1_n"] == 120


def test_session_metrics_failed_prediction_is_nan() -> None:
    y = make_label(1, 3000)
    yh = y + 0.5
    yh[10] = np.nan
    s = C.session_metrics(y, yh)
    assert s["status"] == "invalid_prediction"
    assert all(math.isnan(s[k]) for k in C.SESSION_KEYS)


# ----------------------------------------------------------------------------------------------
# pooling
# ----------------------------------------------------------------------------------------------
def test_pool_sessions_matches_aggregate_and_windows() -> None:
    lens = {1: 3000, 2: 5000, 3: 900}
    ses, prows = [], []
    for k, (pid, T) in enumerate(lens.items()):
        y = make_label(pid, T)
        yh = make_pred(y, 0.5 + 0.4 * k, pid, 0)
        ses.append({"pid": pid, "start_class": "near_coolant", **C.session_metrics(y, yh)})
        prows.append({"profile_id": pid, "start_class": "near_coolant", **profile_metrics(y, yh)})
    pool = C.pool_sessions(ses)
    agg = aggregate(prows)
    for k in ("mse", "mae", "bias", "rmse"):
        assert pool[f"pooled_{k}"] == pytest.approx(agg["pooled"][k], rel=1e-12)
    assert pool["linf_max"] == pytest.approx(agg["metrics"]["linf"]["max"])
    assert pool["max_under_max"] == pytest.approx(agg["metrics"]["max_under"]["max"])
    assert pool["rbi_max"] == pytest.approx(agg["metrics"]["linf_robust_after_burn_in"]["max"])
    n = np.array([s["n"] for s in ses], dtype=float)
    assert pool["pooled_mse"] == pytest.approx((n * [s["mse"] for s in ses]).sum() / n.sum())
    # session 3 (7.5 min) reaches neither the burn-in nor the [5, 20) window's end
    assert pool["n_rbi"] == 2 and pool["rbi_median"] == pytest.approx(np.median([ses[0]["rbi"], ses[1]["rbi"]]))
    assert pool["w20-end_n_sessions"] == 2 and pool["w5-20_n_sessions"] == 3
    nw = np.array([s["w5-20_n"] for s in ses], dtype=float)
    assert pool["w5-20_mae"] == pytest.approx((nw * [s["w5-20_mae"] for s in ses]).sum() / nw.sum())
    assert pool["w0-1_max_abs"] == pytest.approx(max(s["w0-1_max_abs"] for s in ses))
    assert pool["n_sessions"] == 3 and pool["n_samples"] == int(n.sum())

    bad = dict(ses[0], status="invalid_prediction", pid=9)
    p2 = C.pool_sessions(ses[1:] + [bad])
    assert p2["failed_ids"] == [9] and all(math.isnan(p2[k]) for k in C.POOLED_KEYS)

    by = C.pool_by_class([dict(ses[0], start_class="warm"), ses[1], ses[2]])
    assert list(by) == ["warm", "near_coolant"] and by["warm"]["pids"] == [1]
    assert by["near_coolant"]["pooled_mse"] == pytest.approx(C.pool_sessions(ses[1:])["pooled_mse"])


# ----------------------------------------------------------------------------------------------
# decision rules
# ----------------------------------------------------------------------------------------------
def test_larger_sd_rule() -> None:
    base = [1.5, 1.6, 1.7]                                            # sd 0.0816
    c = C.larger_sd([1.0, 1.2, 1.4], base)                             # sd 0.163 > base sd; diff -0.3
    assert c["threshold"] == pytest.approx(np.std([1.0, 1.2, 1.4])) and c["class"] == P.BETTER
    assert C.larger_sd([1.5, 1.55, 1.6], base)["class"] == P.SAME      # diff -0.05, thr 0.0816
    assert C.larger_sd([1.45, 1.5, 1.55], base)["class"] == P.BETTER   # diff -0.1, thr 0.0816
    assert C.larger_sd([1.8, 1.9, 2.0], base)["class"] == P.WORSE
    assert C.larger_sd([1.6, 1.6, 1.6], base)["class"] == P.SAME
    one = C.larger_sd([1.0], [1.1])
    assert one["degenerate"] and one["threshold"] == 0.0 and one["class"] == P.BETTER
    assert not C.larger_sd([1.0], base)["degenerate"]                  # base sd exists
    assert C.larger_sd([math.nan, 1.0, 1.0], base)["class"] == P.NA


def test_four_of_five_rule() -> None:
    base = [2.0, 1.0, 3.0, 1.5, 0.9]
    better4 = [1.9, 0.9, 2.9, 1.4, 1.2]                                # lower on 4, higher on 1
    assert C.four_of_five(better4, base, 1.6, 1.7)["class"] == P.BETTER
    r = C.four_of_five(better4, base, 1.75, 1.7)                       # 4 groups but the pooled value is higher
    assert r["class"] == P.SAME and r["n_better"] == 4
    assert C.four_of_five([1.9, 0.9, 2.9, 1.6, 1.2], base, 1.6, 1.7)["class"] == P.SAME   # 3 of 5
    assert C.four_of_five([2.1, 1.1, 3.1, 1.6, 0.8], base, 1.8, 1.7)["class"] == P.WORSE  # mirror rule
    assert C.four_of_five(base, base, 1.7, 1.7)["class"] == P.SAME                         # ties are not lower
    assert C.four_of_five([math.nan] * 5, base, 1.0, 1.7)["class"] == P.NA
    assert C.governing_reading(1, 1) == "4-of-5" and C.governing_reading(3, 1) == "4-of-5"
    assert C.governing_reading(3, 3) == "larger-sd" and C.governing_reading(2, 3) == "larger-sd"


# ----------------------------------------------------------------------------------------------
# split guard: fold-D test rows only, never a C / A' / B' test row
# ----------------------------------------------------------------------------------------------
def test_guard_refuses_test_rows_of_other_folds_before_opening(tmp_path) -> None:
    missing = tmp_path / "does_not_exist.csv"                          # the guard fires before the file is opened
    for fold in ("C", "A_prime", "B_prime", None):
        with pytest.raises(AssertionError, match="fold-D runs"):
            C.read_split_rows(missing, "test", fold)
        with pytest.raises(AssertionError, match="fold-D runs"):
            C.read_split_preds(tmp_path / "x.npz", "test", fold, [11])
    with pytest.raises(AssertionError):
        C.read_split_rows(missing, "cal", "D")
    with pytest.raises(AssertionError):
        C.read_split_rows(missing, "val", "D")


def test_fold_d_run_with_a_c_test_row_raises(tmp_path) -> None:
    root, labels, classes = d_world(tmp_path)
    write_d_set(root, "v3d-v1", 0, 0.5, labels, classes)
    rd = root / C.d_run_name("v3d-v1", "oracle", 0)
    assert len(C.read_split_rows(rd / "per_profile.csv", "test", "D")) == 8
    # a fold-C test row (session 16) inside a fold-D run's per_profile.csv
    with open(rd / "per_profile.csv", "a", newline="", encoding="utf-8") as fh:
        fh.write("test,16,pm,near_coolant,100,1.0\n")
    with pytest.raises(AssertionError, match=r"historical test session\(s\) \[16\]"):
        C.read_split_rows(rd / "per_profile.csv", "test", "D")
    with pytest.raises(AssertionError, match="historical"):
        C.score_folder(rd, "test", C.D_TEST, labels, classes, "D")
    # a non-D session among the test rows
    rd2 = root / C.d_run_name("v3d-v1", "cold", 0)
    with open(rd2 / "per_profile.csv", "a", newline="", encoding="utf-8") as fh:
        fh.write("test,12,pm,near_coolant,100,1.0\n")
    with pytest.raises(AssertionError, match="non-D"):
        C.read_split_rows(rd2 / "per_profile.csv", "test", "D")


def test_fold_d_preds_with_a_historical_test_key_raise(tmp_path) -> None:
    root, labels, classes = d_world(tmp_path)
    labels[60] = make_label(60, 500)
    classes[60] = "near_coolant"
    d = write_folder(root, "x", {"variant": "v3d-v1", "fold": "D", "seed": 0},
                     {"test": {11: labels[11] + 0.1, 60: labels[60] + 0.1}}, labels, classes)
    with pytest.raises(AssertionError, match="historical"):
        C.read_split_preds(d / "preds.npz", "test", "D", [11])


def test_score_folder_refuses_a_fold_c_spec_for_test_rows(tmp_path) -> None:
    root, labels, classes = d_world(tmp_path)
    labels.update({p: make_label(p, 400) for p in (16, 20)})
    classes.update({16: "near_coolant", 20: "near_coolant"})
    d = write_folder(root, "sfan__v3d-v1__D__oracle__dg-slew1__s0", {"variant": "v3d-v1", "fold": "C", "seed": 0},
                     {"test": {16: labels[16] + 0.1, 20: labels[20] + 0.1}}, labels, classes)
    with pytest.raises(AssertionError, match="spec fold 'C'"):
        C.score_folder(d, "test", C.D_TEST, labels, classes, "D")
    with pytest.raises(AssertionError, match="fold-D runs"):
        C.score_folder(d, "test", (16, 20), labels, classes, "C")


def test_oof_reader_never_parses_the_fold_c_test_rows(tmp_path) -> None:
    labels = {p: make_label(p, 3000) for p in (2, 3)}
    classes = {2: "near_coolant", 3: "warm"}
    d = write_folder(tmp_path, "sfan__v3d-cv0__C__oracle__dg-slew1__s0",
                     {"variant": "v3d-cv0", "fold": "C", "seed": 0, "cv_group": 0},
                     {"cal": {p: make_pred(labels[p], 0.4, p, 0) for p in (2, 3)}}, labels, classes, GARBAGE_TEST)
    r = C.score_folder(d, "cal", (2, 3), labels, classes, "C", expect_cv_group=0, group=0)
    assert [s["pid"] for s in r["sessions"]] == [2, 3] and r["stored_max_abs_diff"] < 1e-9
    with pytest.raises(AssertionError, match="cv_group"):
        C.score_folder(d, "cal", (2, 3), labels, classes, "C", expect_cv_group=1)
    with pytest.raises(ValueError, match="expected"):
        C.score_folder(d, "cal", (2,), labels, classes, "C", expect_cv_group=0)


def test_score_folder_checks_label_and_stored_values(tmp_path) -> None:
    labels = {2: make_label(2, 3000)}
    classes = {2: "near_coolant"}
    d = write_folder(tmp_path, "r", {"variant": "v", "fold": "C", "seed": 0, "cv_group": 0},
                     {"cal": {2: make_pred(labels[2], 0.4, 2, 0)}}, labels, classes)
    with pytest.raises(ValueError, match="cached label"):
        C.score_folder(d, "cal", (2,), {2: labels[2] + 0.01}, classes, "C")
    with pytest.raises(ValueError, match="start class"):
        C.score_folder(d, "cal", (2,), labels, {2: "warm"}, "C")
    with open(d / "per_profile.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rows[0]["mse"] = str(float(rows[0]["mse"]) + 0.01)
    with open(d / "per_profile.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="differ from per_profile"):
        C.score_folder(d, "cal", (2,), labels, classes, "C")


# ----------------------------------------------------------------------------------------------
# completeness and the collectors
# ----------------------------------------------------------------------------------------------
def test_run_completeness_skipping(tmp_path) -> None:
    root, labels, classes = d_world(tmp_path)
    write_d_set(root, "v3d-v1", 0, 0.5, labels, classes)                                    # complete
    write_d_set(root, "v3d-v1", 1, 0.5, labels, classes, done={"status": "failed", "error": "nan"})
    write_d_set(root, "v3d-v1", 2, 0.5, labels, classes, done=None)                         # still running
    write_d_set(root, "v3d-rpos", 0, 0.4, labels, classes, skip_cold=True)                  # cold folder missing
    assert C.run_set_complete(root, C.d_run_name("v3d-v1", "oracle", 0)) == (True, "")
    assert C.run_set_complete(root, C.d_run_name("v3d-v1", "oracle", 1), warn=False)[1].startswith("failed")
    assert C.run_set_complete(root, C.d_run_name("v3d-v1", "oracle", 2))[1].startswith("not finished")
    ok, why = C.run_set_complete(root, C.d_run_name("v3d-rpos", "oracle", 0))
    assert not ok and "cold" in why
    assert C.run_set_complete(root, C.d_run_name("v3d-v1", "oracle", 7))[1] == "no run folder"

    notes: list[str] = []
    res = C.collect_d(root, ["v3d-rpos"], [0, 1, 2], labels, classes, notes)
    assert list(res["arms"]) == ["v3d-v1"] and res["arms"]["v3d-v1"]["inits"]["oracle"]["seeds"] == [0]
    assert res["decisions"] == {}
    joined = " ".join(notes)
    assert "failed run" in joined and "not finished" in joined and "v3d-rpos" in joined
    reasons = {s["run"]: s["reason"] for s in res["skipped"]}
    assert reasons[C.d_run_name("v3d-v1", "oracle", 1)].startswith("failed run")
    assert reasons[C.d_run_name("v3d-v1", "oracle", 2)].startswith("not finished")
    assert "cold" in reasons[C.d_run_name("v3d-rpos", "oracle", 0)]
    assert "v3d-rpos" not in res["arms"]


def test_collect_d_end_to_end(tmp_path) -> None:
    root, labels, classes = d_world(tmp_path)
    for s in (0, 1, 2):
        write_d_set(root, "v3d-v1", s, 0.5, labels, classes)
        write_d_set(root, "v3d-rpos", s, 0.25, labels, classes)                            # clearly better
    write_d_set(root, "s15-beta-ln3", 0, 0.5, labels, classes)                              # one seed, base-like
    notes: list[str] = []
    res = C.collect_d(root, ["v3d-rpos", "s15-beta-ln3"], [0, 1, 2], labels, classes, notes)
    assert list(res["arms"]) == ["v3d-v1", "v3d-rpos", "s15-beta-ln3"]
    b = res["arms"]["v3d-v1"]["inits"]["oracle"]
    assert b["seeds"] == [0, 1, 2] and len(b["sessions"]) == 8
    assert list(b["by_class"]) == ["warm", "hot_coolant", "near_coolant"]
    assert b["by_class"]["warm"]["pids"] == [47] and b["by_class"]["hot_coolant"]["pids"] == [41, 46]
    ps = b["per_seed"][1]
    assert ps["pooled"]["n_rbi"] == 6                                                       # 46 and 47 < burn-in
    assert b["pooled"]["pooled_mse"]["values"][1] == pytest.approx(ps["pooled"]["pooled_mse"])
    assert b["pooled"]["pooled_mse"]["sd"] == pytest.approx(np.std(b["pooled"]["pooled_mse"]["values"]))
    sp = b["spread"]["mse"]
    means = [b["sessions"][p]["mse"]["mean"] for p in C.D_TEST]
    assert sp["min"] == pytest.approx(min(means)) and sp["max"] == pytest.approx(max(means))
    dec = res["decisions"]["v3d-rpos"]
    assert dec["oracle"]["pooled_mse"]["class"] == P.BETTER and dec["cold"]["pooled_mae"]["class"] == P.BETTER
    assert set(dec["oracle"]) == set(C.DECISION_KEYS)
    one = res["decisions"]["s15-beta-ln3"]["oracle"]["pooled_mse"]
    assert one["arm_n"] == 1 and one["threshold"] == pytest.approx(one["base_sd"])
    assert "s15-beta-ln3: seed s1, s2: no run folder" in " ".join(notes)


GROUPS = [[2, 3], [4, 5], [6, 7], [8, 9], [10, 12]]
POOL = [p for g in GROUPS for p in g]


def oof_world(tmp_path: Path):
    labels = {p: make_label(p, 2600 + 100 * p) for p in POOL}
    classes = {p: ("warm" if p == 3 else "hot_coolant" if p in (6, 9) else "near_coolant") for p in POOL}
    return tmp_path / "runs", labels, classes


def write_cv(root, arm, seed, scales, labels, classes):
    """Five CV run sets of ``arm`` (error scale per group); fold-C test garbage rows in every per_profile.csv."""
    for g, members in enumerate(GROUPS):
        var = f"{arm}-cv{g}"
        scored = {init: {"cal": {p: make_pred(labels[p], scales[g] * (1.4 if init == "cold" else 1.0), p, seed)
                                 for p in members}} for init in C.INITS}
        write_set(root, C.cv_run_name(arm, g, "oracle", seed),
                  {"variant": var, "fold": "C", "seed": seed, "cv_group": g, "cv_val": None},
                  scored, labels, classes, extra_rows=GARBAGE_TEST)


def test_collect_oof_end_to_end_and_four_of_five(tmp_path) -> None:
    root, labels, classes = oof_world(tmp_path)
    write_cv(root, "v3d", 0, [0.5] * 5, labels, classes)
    write_cv(root, "v3d-rpos", 0, [0.4, 0.4, 0.4, 0.4, 0.6], labels, classes)             # lower on 4 of 5
    write_cv(root, "s15-beta-ln3", 0, [0.4, 0.4, 0.6, 0.6, 0.6], labels, classes)         # lower on 2 of 5
    write_cv(root, "s15-beta-slow-ln3", 0, [0.4] * 5, labels, classes)
    (root / C.cv_run_name("s15-beta-slow-ln3", 3, "oracle", 0) / "done.json").unlink()   # group 3 unfinished
    notes: list[str] = []
    res = C.collect_oof(root, list(C.CANDIDATES), [0], labels, classes, GROUPS, POOL, notes)
    assert list(res["arms"]) == ["v3d", "v3d-rpos", "s15-beta-ln3"]
    assert "s15-beta-slow-ln3: seed/group s0/cv3: not finished" in " ".join(notes)
    b = res["arms"]["v3d"]["inits"]["oracle"]
    assert sorted(b["sessions"]) == sorted(POOL) and b["sessions"][4]["group"] == 1
    allses = b["per_seed"][0]["sessions"]
    assert b["pooled"]["pooled_mse"]["mean"] == pytest.approx(C.pool_sessions(allses)["pooled_mse"])
    gm = [g["pooled_mse"]["mean"] for g in b["groups"]]
    assert gm[1] == pytest.approx(C.pool_sessions([s for s in allses if s["pid"] in (4, 5)])["pooled_mse"])
    assert b["groups"][1]["pids"] == [4, 5]
    d = res["decisions"]["v3d-rpos"]["oracle"]["pooled_mse"]
    assert d["governing"] == "4-of-5" and d["four_of_five"]["n_better"] == 4
    assert d["four_of_five"]["class"] == d["class"]
    assert d["larger_sd"]["arm_mean"] < d["larger_sd"]["base_mean"] and d["class"] == P.BETTER
    assert d["larger_sd"]["degenerate"] and d["larger_sd"]["threshold"] == 0.0
    d2 = res["decisions"]["s15-beta-ln3"]["oracle"]["pooled_mse"]
    assert d2["four_of_five"]["n_better"] == 2 and d2["class"] == P.SAME
    assert set(res["arms"]["v3d"]["runs"]) >= {C.cv_run_name("v3d", g, "cold", 0) for g in range(5)}


def test_collect_oof_base_seeds_differ_from_the_arms(tmp_path) -> None:
    """the specification: the base read with seeds 1-3, the arms with 0-2; without ``base_seeds`` the base follows ``seeds``."""
    root, labels, classes = oof_world(tmp_path)
    for s in (1, 2, 3):
        write_cv(root, "v3d", s, [0.5 + 0.01 * s] * 5, labels, classes)
    for s in (0, 1, 2):
        write_cv(root, "v3d-rpos", s, [0.4 + 0.01 * s] * 5, labels, classes)
    notes: list[str] = []
    res = C.collect_oof(root, ["v3d-rpos"], [0, 1, 2], labels, classes, GROUPS, POOL, notes, base_seeds=[1, 2, 3])
    assert res["seeds"] == {"arms": [0, 1, 2], "base": [1, 2, 3]}
    assert res["arms"]["v3d"]["inits"]["oracle"]["seeds"] == [1, 2, 3]
    assert res["arms"]["v3d-rpos"]["inits"]["oracle"]["seeds"] == [0, 1, 2]
    assert notes == []                                                   # no seed reported missing on either side
    d = res["decisions"]["v3d-rpos"]["oracle"]["pooled_mse"]
    assert d["governing"] == "larger-sd" and d["larger_sd"]["base_n"] == 3 and d["larger_sd"]["arm_n"] == 3
    assert d["class"] == P.BETTER
    assert set(res["arms"]["v3d"]["runs"]) >= {C.cv_run_name("v3d", g, "cold", 3) for g in range(5)}
    # without base_seeds the base follows ``seeds``: its seed 0 does not exist here, so it has two seeds and a note
    notes2: list[str] = []
    res2 = C.collect_oof(root, ["v3d-rpos"], [0, 1, 2], labels, classes, GROUPS, POOL, notes2)
    assert res2["seeds"] == {"arms": [0, 1, 2], "base": [0, 1, 2]}
    assert res2["arms"]["v3d"]["inits"]["oracle"]["seeds"] == [1, 2]
    assert "OOF v3d: seed/group s0/cv0, s0/cv1, s0/cv2, s0/cv3, s0/cv4: no run folder" in " ".join(notes2)


def test_collect_oof_checks_groups(tmp_path) -> None:
    root, labels, classes = oof_world(tmp_path)
    with pytest.raises(AssertionError, match="overlap"):
        C.collect_oof(root, [], [0], labels, classes, [[2, 3], [3, 4]], [2, 3, 4], [])
    with pytest.raises(AssertionError, match="pool"):
        C.collect_oof(root, [], [0], labels, classes, GROUPS, POOL + [13], [])
    with pytest.raises(AssertionError, match="fold-C test"):
        C.collect_oof(root, [], [0], labels, classes, [[2, 16]], [2, 16], [])


def test_collect_oof_across_two_runs_roots(tmp_path) -> None:
    root, labels, classes = oof_world(tmp_path)
    pulled = tmp_path / "runs_gpu"
    write_cv(root, "v3d", 0, [0.5] * 5, labels, classes)                    # step-5b base under reports/runs
    write_cv(pulled, "v3d-rpos", 0, [0.4] * 5, labels, classes)             # candidates in a pull folder
    notes: list[str] = []
    res = C.collect_oof([root, pulled], ["v3d-rpos"], [0], labels, classes, GROUPS, POOL, notes)
    assert list(res["arms"]) == ["v3d", "v3d-rpos"]
    assert {r["root"] for r in res["arms"]["v3d-rpos"]["runs"].values()} == {str(pulled)}
    assert res["decisions"]["v3d-rpos"]["oracle"]["pooled_mse"]["class"] == P.BETTER
    write_cv(root, "v3d-rpos", 0, [0.4] * 5, labels, classes)               # now present under both roots
    notes = []
    C.collect_oof([root, pulled], ["v3d-rpos"], [0], labels, classes, GROUPS, POOL, notes)
    assert any("present under 2 runs roots" in n for n in notes)


# ----------------------------------------------------------------------------------------------
# the script end to end (synthetic labels / splits injected)
# ----------------------------------------------------------------------------------------------
def _load_script():
    spec = importlib.util.spec_from_file_location("confirm_collect", REPO_ROOT / "scripts" / "15_confirm_collect.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["confirm_collect"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_script_writes_both_scorings(tmp_path, monkeypatch) -> None:
    mod = _load_script()
    root, dl, dc = d_world(tmp_path)
    _, ol, oc = oof_world(tmp_path)
    labels, classes = {**dl, **ol}, {**dc, **oc}
    for s in (0, 1, 2):
        write_d_set(root, "v3d-v1", s, 0.5, labels, classes)
        write_d_set(root, "v3d-rpos", s, 0.3, labels, classes)
    write_cv(root, "v3d", 0, [0.5] * 5, labels, classes)
    write_cv(root, "v3d-rpos", 0, [0.4, 0.4, 0.4, 0.4, 0.6], labels, classes)
    monkeypatch.setattr(mod, "load_labels_classes", lambda: (labels, classes))
    monkeypatch.setattr(mod, "load_splits", lambda path: ({"C": SimpleNamespace(pool=tuple(POOL))}, {"C": GROUPS}))
    md, js = tmp_path / "t.md", tmp_path / "t.json"
    assert mod.main(["--runs-root", str(root), "--arms", "v3d-rpos", "--seeds", "0", "1", "2",
                     "--out-md", str(md), "--out-json", str(js)]) == 0
    text = md.read_text(encoding="utf-8")
    assert "## A. Fold D confirmation" in text and "### A.6 Decisions" in text
    assert "single 0.3-h session, no evidence" in text
    assert "no published counterpart" in text
    assert text.index("no published counterpart") < text.index("### B.1")
    assert "### B.6 Decisions" in text and "## Verdicts" in text and "4-of-5" in text
    doc = json.loads(js.read_text(encoding="utf-8"))
    assert doc["D"]["decisions"]["v3d-rpos"]["oracle"]["pooled_mse"]["class"] == "better"
    assert doc["oof"]["decisions"]["v3d-rpos"]["cold"]["pooled_mse"]["governing"] == "4-of-5"
    assert len(doc["oof"]["arms"]["v3d"]["inits"]["oracle"]["groups"]) == 5
