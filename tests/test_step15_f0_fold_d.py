"""Step 15 (``thermal.eval.f0_fold_d``, ``scripts/15_f0_rest.py`` ``train --set foldD`` /
``test-read-d``): the fold-D job table, the f0 checks, one evaluation folder -> row (first-20-min values and the 0.25 Hz
block-mean values against a direct numpy computation, the fold-D guard), the pre-registered rule D1-D4 on hand-built
per-seed rows (every branch of D1, the stator-only D3 failure, D4), the combined verdict, the fold-D dry runs and
refusals, and the report rendered from a synthetic read. Synthetic, fast; never reads the cache or ``reports/runs``."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from thermal.data.load import REPO_ROOT
from thermal.eval import confirm as C
from thermal.eval import f0_fold_d as FD
from thermal.eval import pilot as P
from thermal.eval.evaluate import EvalProfile, evaluate_predictions

from test_confirm_collect import D_LEN, TARGETS, make_label, make_pred, write_folder

D_SORTED = sorted(C.D_TEST)


def _load_script():
    name = "step15_f0_rest_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "15_f0_rest.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------
# jobs and f0 checks
# ----------------------------------------------------------------------------------------------
def test_foldd_jobs_module_and_script():
    jobs = FD.foldd_jobs()
    assert len(jobs) == 6
    want = [f"sfan__{v}__D__oracle__dg-slew1__s{s}" for v in ("v3d-v1", "v3d-rpos") for s in (0, 1, 2)]
    assert [j["run"] for j in jobs] == want
    assert [j["name"] for j in jobs] == [f"{r}__dense5-sp-rest" for r in want]
    for j in jobs:
        assert j["variant"] == "dense5-sp-rest" and j["ablation"] is None and j["exclude"] == D_SORTED
    assert [j["run"] for j in FD.foldd_jobs(["v3d-rpos"])] == want[3:]
    with pytest.raises(ValueError):
        FD.foldd_jobs(["v3d"])

    S = _load_script()
    sj = S.jobs_of("foldD")
    assert sj == jobs
    historical = {r for runs in S.S11.HEADLINE.values() for r in runs} | set(S.S11.CV_RUNS)
    assert not {j["run"] for j in sj} & historical
    assert all("__D__" in j["run"] and "__C__" not in j["run"] for j in sj)
    assert not any("__D__" in j["run"] for j in S.jobs_of("all"))          # fold D is not part of 'all'
    assert FD.parse_d_run(want[4]) == ("v3d-rpos", 1)
    with pytest.raises(ValueError):
        FD.parse_d_run("sfan__v3-dense__C__oracle__dg-slew1__s0")


def _train_ids() -> list[int]:
    ids = [p for p in range(1, 100) if p not in C.D_TEST and p not in (58, 71)]
    return ids[:59]


def valid_info(variant: str = "v3d-v1", seed: int = 1) -> dict:
    return {"base_run": C.d_run_name(variant, "oracle", seed), "fold": "D", "seed": seed, "cv_group": None,
            "train_ids": _train_ids(), "excluded_ids": D_SORTED,
            "f0_config": {"kind": "dense", "hidden": 5, "temps": "all", "t0_zero_frac": 0.33, "iterations": 1500,
                          "w_state": 1.0, "w_pred": 1.0, "threads": 2, "lr": 0.01},
            "n_samples": 100, "n_start_samples": 33, "n_profiles": 59, "n_params": 443, "macs": 400,
            "train_time_s": 750.0}


def _swap(ids: list[int], new: int) -> list[int]:
    return [new] + ids[1:]


@pytest.mark.parametrize("bad", ["d_in_train", "val_in_train", "hpo_in_train", "fold_c", "excluded_empty",
                                 "excluded_partial", "base_run_seed", "base_run_variant", "train_58", "hidden_10",
                                 "frac_0", "iter_2000", "temps_none", "duplicate_ids"])
def test_f0_info_ok_rejects(bad):
    FD.f0_info_ok(valid_info(), "v3d-v1", 1)                               # the valid one passes
    info = valid_info()
    if bad == "d_in_train":
        info["train_ids"] = _swap(info["train_ids"], 41)
    elif bad == "val_in_train":
        info["train_ids"] = _swap(info["train_ids"], 71)
    elif bad == "hpo_in_train":
        info["train_ids"] = _swap(info["train_ids"], 58)
    elif bad == "fold_c":
        info["fold"] = "C"
    elif bad == "excluded_empty":
        info["excluded_ids"] = []
    elif bad == "excluded_partial":
        info["excluded_ids"] = D_SORTED[:-1]
    elif bad == "base_run_seed":
        info["base_run"] = C.d_run_name("v3d-v1", "oracle", 2)
    elif bad == "base_run_variant":
        info["base_run"] = C.d_run_name("v3d-rpos", "oracle", 1)
    elif bad == "train_58":
        info["train_ids"] = info["train_ids"][:58]
    elif bad == "hidden_10":
        info["f0_config"]["hidden"] = 10
    elif bad == "frac_0":
        info["f0_config"]["t0_zero_frac"] = 0.0
    elif bad == "iter_2000":
        info["f0_config"]["iterations"] = 2000
    elif bad == "temps_none":
        info["f0_config"]["temps"] = "none"
    elif bad == "duplicate_ids":
        info["train_ids"] = info["train_ids"][:58] + info["train_ids"][:1]
    with pytest.raises(AssertionError):
        FD.f0_info_ok(info, "v3d-v1", 1)


# ----------------------------------------------------------------------------------------------
# one evaluation folder -> row
# ----------------------------------------------------------------------------------------------
def write_eval_folder(root: Path, variant: str, seed: int, init: str, scale: float, labels, fold: str = "D",
                      pids=C.D_TEST) -> Path:
    """config.yaml (spec), preds.npz (4 targets), per_profile.csv (``test_confirm_collect.write_folder``) and the
    metrics.json of the runner (``evaluate_predictions`` on the stored arrays) of one fold-D evaluation folder."""
    name = C.d_run_name(variant, init, seed)
    preds = {p: make_pred(labels[p], scale, p, seed) for p in pids}
    classes = {p: C.D_CLASSES.get(p, "near_coolant") for p in pids}
    d = write_folder(root, name, {"variant": variant, "fold": fold, "seed": seed}, {"test": preds}, labels, classes)
    with np.load(d / "preds.npz") as z:
        Y = {p: z[f"test/p{p:03d}/y"].astype(np.float64) for p in pids}
        Yh = {p: z[f"test/p{p:03d}/yhat"].astype(np.float64) for p in pids}
    profs = [EvalProfile(p, "test", Y[p], classes[p], None) for p in pids]
    _, summary = evaluate_predictions(Yh, profs, TARGETS)
    (d / "metrics.json").write_text(json.dumps({"init": init, "targets": TARGETS, "splits": summary}),
                                    encoding="utf-8")
    return d


@pytest.fixture()
def d_labels():
    return {p: make_label(p, T) for p, T in D_LEN.items()}


def test_folder_rows_against_numpy(tmp_path, d_labels):
    d = write_eval_folder(tmp_path, "v3d-v1", 0, "oracle", 0.8, d_labels)
    row = FD.folder_rows(d, d_labels)
    assert row["init"] == "oracle" and row["variant"] == "v3d-v1" and row["seed"] == 0 and row["fold"] == "D"
    assert [s["pid"] for s in row["sessions"]] == list(C.D_TEST)
    with np.load(d / "preds.npz") as z:
        Y = {p: z[f"test/p{p:03d}/y"].astype(np.float64) for p in C.D_TEST}
        Yh = {p: z[f"test/p{p:03d}/yhat"].astype(np.float64) for p in C.D_TEST}
    # first 20 min: plain MAE over the first 2,400 samples (the whole session when shorter), sample-weighted
    num, den = 0.0, 0
    for s in row["sessions"]:
        p = s["pid"]
        e = np.abs(Yh[p][:2400, 0] - Y[p][:2400, 0])
        assert s["first20_n"] == min(2400, D_LEN[p]) == e.size
        assert s["first20_mae"] == pytest.approx(e.mean(), rel=1e-12)
        assert s["first20_max_abs"] == pytest.approx(e.max(), abs=2e-3)     # smooth label: med5 ~ the label
        num, den = num + e.sum(), den + e.size
    assert row["first20_mae"] == pytest.approx(num / den, rel=1e-12)
    assert row["first20_n"] == den
    # 0.25 Hz: non-overlapping 8-sample block means of label and prediction, incomplete last block dropped
    se_pm, se_4, nb, lmax = 0.0, 0.0, 0, 0.0
    for p in C.D_TEST:
        m = (D_LEN[p] // 8) * 8
        yb = Y[p][:m].reshape(-1, 8, 4).mean(1)
        hb = Yh[p][:m].reshape(-1, 8, 4).mean(1)
        e = hb - yb
        se_pm, se_4, nb = se_pm + float((e[:, 0] ** 2).sum()), se_4 + float((e ** 2).sum()), nb + e.shape[0]
        lmax = max(lmax, float(np.abs(e).max()))
    assert row["pooled_mse_025"] == pytest.approx(se_pm / nb, rel=1e-9)
    assert row["t4_pooled_mse_025"] == pytest.approx(se_4 / (4 * nb), rel=1e-9)
    assert row["t4_linf_max_025"] == pytest.approx(lmax, rel=1e-9)
    # 2 Hz headline = metrics.json = the direct computation
    e2 = np.concatenate([Yh[p][:, 0] - Y[p][:, 0] for p in C.D_TEST])
    assert row["pooled_mse"] == pytest.approx(float(np.mean(e2 ** 2)), rel=1e-9)
    assert row["linf_max"] == pytest.approx(float(np.abs(e2).max()), rel=1e-9)
    e4 = np.concatenate([Yh[p] - Y[p] for p in C.D_TEST])
    assert row["t4_pooled_mse"] == pytest.approx(float(np.mean(e4 ** 2)), rel=1e-9)
    assert row["t4_linf_max"] == pytest.approx(float(np.abs(e4).max()), rel=1e-9)
    # sessions shorter than the 20-min burn-in: rbi NaN; the rest finite
    short = {s["pid"] for s in row["sessions"] if math.isnan(s["rbi"])}
    assert short == {p for p, T in D_LEN.items() if T <= 2400}
    assert row["checks"]["headline_recomputed_max_abs_diff"] < 1e-9


def test_folder_rows_guards(tmp_path, d_labels):
    d = write_eval_folder(tmp_path, "v3d-v1", 0, "oracle", 0.8, d_labels, fold="C")
    with pytest.raises(AssertionError, match="fold"):
        FD.folder_rows(d, d_labels)
    labels = {**d_labels, 16: make_label(16, 900)}
    pids = (16,) + tuple(C.D_TEST[1:])
    d2 = write_eval_folder(tmp_path / "b", "v3d-v1", 0, "oracle", 0.8, labels, pids=pids)
    with pytest.raises(AssertionError, match="historical"):
        FD.folder_rows(d2, labels)
    with pytest.raises(AssertionError):
        FD.read_test_preds(d / "preds.npz", "C", C.D_TEST)
    d3 = write_eval_folder(tmp_path / "c", "v3d-v1", 0, "oracle", 0.8, d_labels)
    off = {**d_labels, 11: d_labels[11] + 0.5}                              # cache != stored label
    with pytest.raises(ValueError, match="cached label"):
        FD.folder_rows(d3, off)


# ----------------------------------------------------------------------------------------------
# the decision rule
# ----------------------------------------------------------------------------------------------
LSQ = {"linf_max": 5.0, "first20_mae": 1.0, "pooled_mse": 0.6, "t4_pooled_mse": 0.7, "pooled_mse_025": 0.55,
       "t4_pooled_mse_025": 0.65, "t4_linf_max": 6.0, "rbi_max": 3.0, "rbi_mean": 2.0, "first20_max_abs": 4.0,
       "t4_linf_max_025": 5.0, "linf_max_025": 4.0}
JITTER = (-0.01, 0.0, 0.01)       # seed sd ~ 0.008 x value scale


def sess(first20: dict[int, float] | None = None, rbi: dict[int, float] | None = None) -> list[dict]:
    first20, rbi = first20 or {}, rbi or {}
    return [{"pid": p, "start_class": C.D_CLASSES[p], "hours": 1.0, "n": 7200,
             "first20_max_abs": first20.get(p, 2.0), "rbi": rbi.get(p, 3.0)} for p in C.D_TEST]


def mk_rows(variant: str, init: str, over: dict[str, float] | None = None, sessions: list[dict] | None = None
            ) -> list[dict]:
    """Three per-seed rows: the LSQ values (+ ``over``) times (1 + jitter)."""
    vals = {**LSQ, **(over or {})}
    return [{"variant": variant, "seed": s, "init": init, "run": C.d_run_name(variant, init, s),
             **{k: v * (1.0 + j) for k, v in vals.items()}, "sessions": sessions or sess()}
            for s, j in zip((0, 1, 2), JITTER)]


def lsq_rows(variant="v3d-v1", sessions=None):
    return mk_rows(variant, "oracle", sessions=sessions)


def f0_rows(variant="v3d-v1", **over):
    return mk_rows(variant, FD.TAG, over)


WIN = {"linf_max": 3.5, "first20_mae": 0.5, "pooled_mse": 0.5, "t4_pooled_mse": 0.6, "pooled_mse_025": 0.45,
       "t4_pooled_mse_025": 0.55, "t4_linf_max": 5.0}


def test_decide_clear_win():
    d = FD.decide_d(f0_rows(**WIN), lsq_rows())
    assert d["all_pass"] and not d["stator_only_d3_failure"] and d["outcome"] == "pass"
    g = d["gates"]
    assert g["D1"]["verdict"] == P.BETTER and g["D1"]["basis"] == "better than lsq"
    assert g["D2"]["verdict"] == P.BETTER and g["D3"]["pass"] and g["D3"]["failed"] == [] and g["D4"]["pass"]
    x = g["D1"]
    assert x["f0"]["mean"] == pytest.approx(3.5) and x["lsq"]["mean"] == pytest.approx(5.0)
    assert x["delta"] == pytest.approx(-1.5) and x["threshold"] == pytest.approx(5.0 * np.std(JITTER))
    assert x["f0"]["values"] == pytest.approx([3.5 * (1 + j) for j in JITTER])
    assert g["D1"]["nothing_to_fix"]["ok"]                                 # reported even when D1 is 'better'


def test_decide_d1_tie_nothing_to_fix_branches():
    tie = {**WIN, "linf_max": 5.0}
    d = FD.decide_d(f0_rows(**tie), lsq_rows())                            # first20 2.0 <= rbi 3.0 everywhere
    g = d["gates"]["D1"]
    assert g["verdict"] == P.SAME and g["pass"] and g["basis"].startswith("no harm") and d["all_pass"]
    # one D session where lsq's first-20-min max exceeds its robust max after the burn-in: something to fix
    d = FD.decide_d(f0_rows(**tie), lsq_rows(sessions=sess(first20={32: 3.5})))
    g = d["gates"]["D1"]
    assert g["verdict"] == P.SAME and not g["pass"] and not d["all_pass"]
    assert g["nothing_to_fix"]["violations"] == [32] and not g["nothing_to_fix"]["ok"]
    assert g["basis"] == "indistinguishable with something to fix"
    # a session shorter than the burn-in (rbi NaN) is skipped and listed, whatever its first-20-min max
    d = FD.decide_d(f0_rows(**tie), lsq_rows(sessions=sess(first20={47: 9.0}, rbi={47: math.nan})))
    g = d["gates"]["D1"]
    assert g["pass"] and g["nothing_to_fix"]["skipped"] == [47] and g["nothing_to_fix"]["n_evaluated"] == 7
    assert g["nothing_to_fix"]["sessions"]["47"]["status"].startswith("skipped")
    # a NaN first-20-min maximum cannot show 'nothing to fix'
    d = FD.decide_d(f0_rows(**tie), lsq_rows(sessions=sess(first20={11: math.nan})))
    assert not d["gates"]["D1"]["pass"] and d["gates"]["D1"]["nothing_to_fix"]["violations"] == [11]
    # every session shorter than the burn-in: nothing evaluable, the condition fails
    d = FD.decide_d(f0_rows(**tie), lsq_rows(sessions=sess(rbi={p: math.nan for p in C.D_TEST})))
    assert not d["gates"]["D1"]["pass"] and d["gates"]["D1"]["nothing_to_fix"]["n_evaluated"] == 0


def test_decide_d1_worse_and_na_fail():
    d = FD.decide_d(f0_rows(**{**WIN, "linf_max": 6.0}), lsq_rows())
    assert d["gates"]["D1"]["verdict"] == P.WORSE and not d["gates"]["D1"]["pass"] and not d["all_pass"]
    assert not d["stator_only_d3_failure"]
    rows = f0_rows(**WIN)
    rows[1]["linf_max"] = math.nan
    d = FD.decide_d(rows, lsq_rows())
    assert d["gates"]["D1"]["verdict"] == P.NA and not d["gates"]["D1"]["pass"]
    rows = f0_rows(**WIN)
    rows[0]["t4_pooled_mse_025"] = math.nan                                # n/a is never "not worse"
    d = FD.decide_d(rows, lsq_rows())
    assert not d["gates"]["D3"]["pass"] and d["gates"]["D3"]["failed"] == ["t4_pooled_mse_025"]


def test_decide_d2():
    d = FD.decide_d(f0_rows(**{**WIN, "first20_mae": 1.0}), lsq_rows())
    assert d["gates"]["D2"]["verdict"] == P.SAME and d["gates"]["D2"]["pass"] and d["all_pass"]
    d = FD.decide_d(f0_rows(**{**WIN, "first20_mae": 1.5}), lsq_rows())
    assert d["gates"]["D2"]["verdict"] == P.WORSE and not d["all_pass"] and not d["stator_only_d3_failure"]


def test_decide_stator_only_d3_failure():
    d = FD.decide_d(f0_rows(**{**WIN, "t4_pooled_mse": 0.9}), lsq_rows())
    assert not d["gates"]["D3"]["pass"] and d["gates"]["D3"]["failed"] == ["t4_pooled_mse"]
    assert d["stator_only_d3_failure"] and not d["all_pass"] and d["outcome"].startswith("rotor better")
    d = FD.decide_d(f0_rows(**{**WIN, "t4_pooled_mse": 0.9, "t4_pooled_mse_025": 0.9}), lsq_rows())
    assert d["stator_only_d3_failure"] and d["gates"]["D3"]["failed"] == ["t4_pooled_mse", "t4_pooled_mse_025"]
    # a pm key of D3 worse (here at 0.25 Hz): not stator-only
    d = FD.decide_d(f0_rows(**{**WIN, "t4_pooled_mse": 0.9, "pooled_mse_025": 0.8}), lsq_rows())
    assert not d["stator_only_d3_failure"] and not d["all_pass"] and d["outcome"] == "fail"
    d = FD.decide_d(f0_rows(**{**WIN, "pooled_mse": 0.8}), lsq_rows())
    assert not d["stator_only_d3_failure"] and d["gates"]["D3"]["failed"] == ["pooled_mse"]
    # stator D3 failure with D4 also worse: outside "D3 fails on the stator targets alone"
    d = FD.decide_d(f0_rows(**{**WIN, "t4_pooled_mse": 0.9, "t4_linf_max": 7.0}), lsq_rows())
    assert not d["stator_only_d3_failure"] and not d["gates"]["D4"]["pass"]
    # stator D3 failure with D1 failing: not the "rotor better" outcome
    d = FD.decide_d(f0_rows(**{**WIN, "t4_pooled_mse": 0.9, "linf_max": 6.0}), lsq_rows())
    assert not d["stator_only_d3_failure"]


def test_decide_d4():
    d = FD.decide_d(f0_rows(**{**WIN, "t4_linf_max": 7.0}), lsq_rows())
    assert d["gates"]["D4"]["verdict"] == P.WORSE and not d["gates"]["D4"]["pass"] and not d["all_pass"]
    d = FD.decide_d(f0_rows(**{**WIN, "t4_linf_max": 6.0}), lsq_rows())
    assert d["gates"]["D4"]["verdict"] == P.SAME and d["all_pass"]


def test_decide_row_checks():
    with pytest.raises(ValueError, match="own lsq"):
        FD.decide_d(f0_rows(**WIN), lsq_rows("v3d-rpos"))
    with pytest.raises(ValueError, match="init"):
        FD.decide_d(lsq_rows(), lsq_rows())
    with pytest.raises(ValueError, match="seeds"):
        FD.decide_d(f0_rows(**WIN)[:2], lsq_rows())


def test_decide_both():
    win = {v: FD.decide_d(f0_rows(v, **WIN), lsq_rows(v)) for v in FD.VARIANTS}
    b = FD.decide_both(win)
    assert b["adopt"] and b["complete"] and not b["stator_only_d3_failure"] and b["outcome"].startswith("adopted")
    fail = FD.decide_d(f0_rows("v3d-rpos", **{**WIN, "linf_max": 6.0}), lsq_rows("v3d-rpos"))
    b = FD.decide_both({"v3d-v1": win["v3d-v1"], "v3d-rpos": fail})
    assert not b["adopt"] and not b["stator_only_d3_failure"] and b["outcome"] == "not adopted"
    assert b["variants"]["v3d-v1"]["all_pass"] and not b["variants"]["v3d-rpos"]["D1"]
    stator = {v: FD.decide_d(f0_rows(v, **{**WIN, "t4_pooled_mse": 0.9}), lsq_rows(v)) for v in FD.VARIANTS}
    b = FD.decide_both(stator)
    assert not b["adopt"] and b["stator_only_d3_failure"] and b["outcome"].startswith("rotor better")
    b = FD.decide_both({"v3d-v1": win["v3d-v1"], "v3d-rpos": stator["v3d-rpos"]})
    assert not b["adopt"] and b["stator_only_d3_failure"]
    b = FD.decide_both({"v3d-v1": stator["v3d-v1"], "v3d-rpos": fail})
    assert not b["adopt"] and not b["stator_only_d3_failure"]
    b = FD.decide_both({"v3d-v1": win["v3d-v1"]})                           # one variant read: not decidable
    assert not b["adopt"] and not b["complete"] and b["missing"] == ["v3d-rpos"]
    assert b["outcome"].startswith("not decidable")


# ----------------------------------------------------------------------------------------------
# the script: dry runs, refusals, the report
# ----------------------------------------------------------------------------------------------
@pytest.fixture()
def script(tmp_path, monkeypatch):
    S = _load_script()
    runs, f0s = tmp_path / "runs", tmp_path / "runs" / "_step11_f0"
    runs.mkdir()
    monkeypatch.setattr(S, "RUNS", runs)
    monkeypatch.setattr(S, "F0_DIR", f0s)
    monkeypatch.setattr(S, "FOLDD_JSON", tmp_path / "step15_f0_rest_foldD.json")
    monkeypatch.setattr(S, "FOLDD_MD", tmp_path / "step15_f0_rest_foldD.md")
    return S


def _tree(p: Path) -> list[str]:
    return sorted(str(x.relative_to(p)) for x in p.rglob("*"))


def test_train_foldd_requires_finished_runs(script, tmp_path, capsys):
    before = _tree(tmp_path)
    with pytest.raises(SystemExit, match="without done.json"):
        script.main(["train", "--set", "foldD", "--dry-run"])
    with pytest.raises(SystemExit, match="nothing queued"):
        script.main(["train", "--set", "foldD"])                        # the check fires before anything is claimed
    assert _tree(tmp_path) == before
    for j in FD.foldd_jobs()[:5]:                                       # five of six finished: still refused
        (script.RUNS / j["run"]).mkdir()
        (script.RUNS / j["run"] / "done.json").write_text("{}")
    last = FD.foldd_jobs()[5]["run"]
    with pytest.raises(SystemExit, match=last):
        script.main(["train", "--set", "foldD", "--dry-run"])
    (script.RUNS / last).mkdir()
    (script.RUNS / last / "done.json").write_text(json.dumps({"status": "failed"}))
    with pytest.raises(SystemExit, match=last):                          # a failed run is not finished
        script.main(["train", "--set", "foldD", "--dry-run"])
    (script.RUNS / last / "done.json").write_text("{}")
    capsys.readouterr()
    before = _tree(tmp_path)
    assert script.main(["train", "--set", "foldD", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.count("dense5-sp-rest |") == 6 and "11 18 32 41 46 47 64 73" in out and "to run" in out
    assert _tree(tmp_path) == before                                    # the dry run trains and claims nothing
    assert script.main(["train", "--set", "foldD", "--variants", "v3d-rpos", "--dry-run"]) == 0
    assert capsys.readouterr().out.count("dense5-sp-rest |") == 3
    with pytest.raises(SystemExit, match="foldD only"):
        script.main(["train", "--set", "probe", "--variants", "v3d-v1", "--dry-run"])


def test_test_read_d_dry_run_and_refusals(script, tmp_path, capsys):
    before = _tree(tmp_path)
    assert script.main(["test-read-d", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.count("create  sfan__") == 6 and "oracle-f0rest" in out and "no run folder" in out
    assert _tree(tmp_path) == before
    with pytest.raises(SystemExit, match="refused"):                     # nothing to read
        script.main(["test-read-d"])
    script.FOLDD_JSON.write_text("{}")
    with pytest.raises(SystemExit, match="done once"):
        script.main(["test-read-d"])


def test_report_from_a_synthetic_read(script, tmp_path, d_labels):
    """``foldd_result`` on 18 synthetic folders (2 variants x 3 seeds x lsq / cold / f0-rest) and the report rendered
    from the .json; the prose outside the markers survives a re-render."""
    scale = {"oracle": 0.8, "cold": 1.2, FD.TAG: 0.5}
    plan = script.foldd_plan(list(FD.VARIANTS))
    for it in plan:
        for init in FD.INITS:
            write_eval_folder(script.RUNS, it["variant"], it["seed"], init, scale[init], d_labels)
    meta = {it["f0"]: {"n_samples": 100, "n_start_samples": 33, "n_profiles": 59, "n_params": 443, "macs": 400,
                       "train_time_s": 750.0, "excluded_ids": D_SORTED, "n_train_ids": 59} for it in plan}
    res = script.foldd_result(plan, d_labels, meta, {it["primary"]: 1e-6 for it in plan})
    assert set(res["decisions"]) == set(FD.VARIANTS)
    for v in FD.VARIANTS:
        assert res["summary"][v][FD.TAG]["first20_mae"]["mean"] < res["summary"][v]["oracle"]["first20_mae"]["mean"]
        assert res["decisions"][v]["all_pass"]                         # a smaller error everywhere: a clear win
    assert res["combined"]["adopt"]
    from thermal.train.logging import _jsonable

    script.FOLDD_JSON.write_text(json.dumps(_jsonable(res)))
    script.main(["render-test-d"])
    md = script.FOLDD_MD.read_text()
    for t in ("T1-D", "T2-D (v3d-v1)", "T2-D (v3d-rpos)", "T3-D", "T3b-D", "T4-D", "T5-D", "Readings fixed in code",
              "§36.14 A", "**adopt**"):
        assert t in md, t
    assert md.count("| `v3d-v1` |") >= 3 and not re.search(r"\|\s*nan|nan ±|± nan", md.lower())
    script.FOLDD_MD.write_text("# title\n\nprose before\n\n" + md[md.index("<!-- foldD:begin -->"):] + "\nprose after\n")
    script.main(["render-test-d"])
    md2 = script.FOLDD_MD.read_text()
    assert md2.startswith("# title\n\nprose before") and md2.rstrip().endswith("prose after")
