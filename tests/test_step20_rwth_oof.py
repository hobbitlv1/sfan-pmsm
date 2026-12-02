"""Step 20: scripts/20_rwth_oof.py -- the GRU out of fold on the 33 RWTH cv cycles against the stored SFAN
runs. Fast unit tests (no training): the statistics of the four signals, the §34 verdict, the bootstrap, the
leave-one-out R², the outcome line, the run matrix, the guards that keep cycles 32 / 34 (role hpo) out, the collector's
refusals, the cv transfer set inside gru_runner, and the resolved config against the stored paper-fold runs (skips when
those run folders or the RWTH cache are absent)."""

from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "20_rwth_oof.py"


def _load():
    spec = importlib.util.spec_from_file_location("s20_rwth_oof", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s20 = _load()

STORED = {r: REPO / "reports" / "runs" / f"gru__{r}__rwthA__oracle__dg-slew2__s0" for r in ("ref", "hpobest")}
RWTH_SPLITS = REPO / "data" / "processed" / "rwth" / "splits.json"


# ----------------------------------------------------------------------------------------------
# signal 1: pooled metrics and seed statistics
# ----------------------------------------------------------------------------------------------
def test_cycle_stats_and_pooled_equal_the_concatenation():
    rng = np.random.default_rng(1)
    ys = [rng.normal(40, 5, n) for n in (50, 120, 7)]
    es = [rng.normal(0.3, 1.2, y.size) for y in ys]
    cyc = [s20.cycle_stats(y, y + e) for y, e in zip(ys, es)]
    e = np.concatenate(es)
    p = s20.pooled(cyc)
    assert p["n"] == e.size
    assert p["mae"] == pytest.approx(np.abs(e).mean(), rel=1e-12)
    assert p["mse"] == pytest.approx((e ** 2).mean(), rel=1e-12)
    assert p["rmse"] == pytest.approx(math.sqrt((e ** 2).mean()), rel=1e-12)
    assert p["worst"] == pytest.approx(max(np.abs(x).max() for x in es), rel=1e-12)
    for c, x in zip(cyc, es):                            # residual = prediction - measurement
        assert c["bias"] == pytest.approx(x.mean(), rel=1e-12) and c["mae"] == pytest.approx(np.abs(x).mean())


def test_seed_statistics_ddof0_and_failed_runs():
    assert s20.mean_sd([1.0, 2.0, 3.0]) == {"mean": 2.0, "sd": pytest.approx(math.sqrt(2.0 / 3.0)), "n": 3,
                                             "n_failed": 0, "values": [1.0, 2.0, 3.0]}
    bad = s20.mean_sd([1.0, math.nan, 3.0])
    assert math.isnan(bad["mean"]) and bad["n_failed"] == 1
    # signal 1 of one row: per seed pooled over the cycles, then mean ± sd over seeds
    rng = np.random.default_rng(2)
    pids = [3, 8, 13]
    row = {s: {p: s20.cycle_stats(np.zeros(20 + p), rng.normal(0.1 * s, 1.0, 20 + p)) for p in pids} for s in (0, 1, 2)}
    s1 = s20.signal1(row, (0, 1, 2), pids)
    per = [s20.pooled([row[s][p] for p in pids])["mae"] for s in (0, 1, 2)]
    assert s1["mae"]["mean"] == pytest.approx(np.mean(per)) and s1["mae"]["sd"] == pytest.approx(np.std(per, ddof=0))
    assert set(s1) == {"per_seed", "mae", "mse", "rmse", "worst"}


def test_verdict_at_and_around_the_threshold():
    sf = {"mean": 1.5, "sd": 0.25}
    assert s20.verdict({"mean": 1.0, "sd": 0.5}, sf)["class"] == "indistinguishable"     # |d| = thr exactly
    assert s20.verdict({"mean": 0.9375, "sd": 0.5}, sf)["class"] == "better"             # d = -0.5625
    assert s20.verdict({"mean": 2.0, "sd": 0.5}, sf)["class"] == "indistinguishable"     # d = +0.5 = thr
    assert s20.verdict({"mean": 2.0625, "sd": 0.5}, sf)["class"] == "worse"
    v = s20.verdict({"mean": 1.0, "sd": 0.125}, sf)                                       # the larger sd is SFAN's
    assert v == {"class": "better", "diff": -0.5, "threshold": 0.25}
    assert s20.verdict({"mean": 1.25, "sd": 0.125}, sf)["class"] == "indistinguishable"
    assert s20.verdict({"mean": math.nan, "sd": 0.1}, sf)["class"] == "n/a"


# ----------------------------------------------------------------------------------------------
# signal 2: cycle-paired bootstrap
# ----------------------------------------------------------------------------------------------
def test_bootstrap_is_deterministic_and_detects_a_lead():
    rng = np.random.default_rng(3)
    d = rng.normal(0.0, 0.3, 33)
    a, b = s20.paired_bootstrap(d), s20.paired_bootstrap(d)
    assert (a["lo"], a["hi"]) == (b["lo"], b["hi"]) and a["seed"] == 20261109 and a["n_resamples"] == 10_000
    # a fresh Generator per call: an unrelated draw in between does not move the interval
    s20.paired_bootstrap(rng.normal(size=33))
    assert s20.paired_bootstrap(d)["lo"] == a["lo"]
    lead = s20.paired_bootstrap(-0.4 + rng.normal(0.0, 0.1, 33))
    assert lead["hi"] < 0 and lead["excludes_zero"] and lead["side"] == "below zero"
    assert lead["n_gru_lower"] + lead["n_sfan_lower"] + lead["n_equal"] == 33
    assert lead["lo"] <= lead["mean"] <= lead["hi"]
    lag = s20.paired_bootstrap(0.4 + rng.normal(0.0, 0.1, 33))
    assert lag["side"] == "above zero" and lag["excludes_zero"]
    zero = s20.paired_bootstrap(np.r_[np.full(16, -1.0), np.full(17, 1.0)])
    assert zero["side"] == "includes zero" and not zero["excludes_zero"]
    assert (zero["n_gru_lower"], zero["n_sfan_lower"]) == (16, 17)


# ----------------------------------------------------------------------------------------------
# signals 3 and 4
# ----------------------------------------------------------------------------------------------
def test_level_statistics():
    s = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    g = 0.5 * s + 0.25
    v = s20.level_stats(g, s)
    assert v["sd_sfan"] == pytest.approx(np.std(s)) and v["sd_gru"] == pytest.approx(0.5 * np.std(s))
    assert v["ratio"] == pytest.approx(0.5) and v["pearson_r"] == pytest.approx(1.0)
    assert s20.level_stats(-g, s)["pearson_r"] == pytest.approx(-1.0)
    # per-cycle level = mean over samples, then over seeds
    row = {sd: {7: s20.cycle_stats(np.zeros(4), np.array([1.0, 1.0, 1.0, 1.0]) * (sd + 1))} for sd in (0, 1, 2)}
    assert s20.per_cycle(row, "bias", [7])[0] == pytest.approx(2.0)


def test_loo_r2_signal_and_noise():
    rng = np.random.default_rng(4)
    x = rng.normal(0.0, 1.0, (33, 1))
    y = 3.0 * x[:, 0] + 1.0
    assert s20.loo_r2(x, y)["r2"] > 0.9                   # the feature determines the target (ridge 1.0 shrinks a bit)
    X = np.c_[x, 1e3 * rng.normal(size=33), np.full(33, 5.0)]   # scale-free (standardised), a constant feature is safe
    assert s20.loo_r2(X, y)["r2"] > 0.85
    noise = s20.loo_r2(rng.normal(size=(33, 9)), rng.normal(size=33))
    assert noise["r2"] < 0.2 and noise["k"] == 9 and noise["alpha"] == 1.0
    # SST about the mean of all targets; a constant prediction equal to that mean would give 0
    r = s20.loo_r2(x, y)
    assert r["sst"] == pytest.approx(((y - y.mean()) ** 2).sum())


def test_cycle_features():
    a = np.zeros((7200, 7))                               # i, motor_speed, torque, coolant, ambient, rotor, stator
    a[:, 0] = np.r_[np.full(3600, 2.0), np.full(3600, -4.0)]
    a[:, 1] = np.r_[np.full(1800, 5.0), np.full(5400, 100.0)]
    a[:, 3] = np.r_[np.full(3600, 20.0), np.full(3600, 30.0)]
    a[0, 5], a[0, 6] = 27.0, 23.0
    f = s20.cycle_features(a, 1.0)
    assert f["rotor0_minus_coolant0"] == 7.0 and f["stator0_minus_coolant0"] == 3.0
    assert f["mean_abs_i"] == pytest.approx(3.0) and f["mean_i2"] == pytest.approx(10.0)
    assert f["mean_abs_speed"] == pytest.approx(76.25) and f["mean_speed2"] == pytest.approx((25 * 1800 + 1e4 * 5400) / 7200)
    assert f["mean_abs_i_abs_speed"] == pytest.approx((2 * 5 * 1800 + 2 * 100 * 1800 + 4 * 100 * 3600) / 7200)
    assert f["mean_coolant"] == pytest.approx(25.0) and f["sd_coolant"] == pytest.approx(5.0)
    assert f["duration_h"] == pytest.approx(2.0) and f["share_abs_speed_lt_10"] == pytest.approx(0.25)
    assert set(f) == set(s20.START_FEATURES) | set(s20.INPUT_FEATURES)


# ----------------------------------------------------------------------------------------------
# outcome line
# ----------------------------------------------------------------------------------------------
def _pr(verdict: str, hi: float, ratio: float, lo: float | None = None) -> dict:
    lo = hi - 0.2 if lo is None else lo
    side = "below zero" if hi < 0 else ("above zero" if lo > 0 else "includes zero")
    return {"verdict_mae": verdict, "boot": {"hi": hi, "lo": lo, "side": side}, "ratio": ratio}


def test_outcome_mechanics():
    both = s20.outcome({"ref": _pr("better", -0.1, 0.7), "hpobest": _pr("better", -0.05, 0.75)})
    assert both["label"] == "holds" and "sensor-free arm for SFAN is justified" in both["text"]
    split = s20.outcome({"ref": _pr("better", -0.1, 0.7), "hpobest": _pr("better", -0.05, 0.9)})
    assert split["label"] == "holds" and "authors' decision" in split["text"]
    no_arm = s20.outcome({"ref": _pr("better", -0.1, 0.8), "hpobest": _pr("better", -0.05, 0.9)})
    assert no_arm["spread_below"] == {"ref": False, "hpobest": False} and "no SFAN arm" in no_arm["text"]
    mixed = s20.outcome({"ref": _pr("better", -0.1, 0.7), "hpobest": _pr("indistinguishable", 0.1, 0.9)})
    assert mixed["label"] == "mixed" and mixed["holds"] == {"ref": True, "hpobest": False}
    none = s20.outcome({"ref": _pr("indistinguishable", 0.1, 0.9), "hpobest": _pr("worse", 0.3, 1.1)})
    assert none["label"] == "does not hold" and not none["flags"]
    # 'better' on the pooled MAE with an interval that includes zero: not holding, and flagged
    unnamed = s20.outcome({"ref": _pr("better", 0.05, 0.7), "hpobest": _pr("indistinguishable", 0.1, 0.9)})
    assert unnamed["label"] == "does not hold" and len(unnamed["flags"]) == 1 and "ref" in unnamed["flags"][0]
    # 'better' with the interval wholly ABOVE zero: a sign conflict, does not hold, flagged
    conflict = s20.outcome({"ref": _pr("better", 0.3, 0.7, lo=0.1), "hpobest": _pr("indistinguishable", 0.1, 0.9)})
    assert conflict["label"] == "does not hold" and not conflict["holds"]["ref"] and len(conflict["flags"]) == 1
    assert "ABOVE zero" in conflict["flags"][0] and "not holding" in conflict["flags"][0]
    assert s20.outcome({"ref": _pr("n/a", math.nan, 0.7), "hpobest": _pr("better", -0.1, 0.7)})["label"] == "n/a"


# ----------------------------------------------------------------------------------------------
# run matrix and names
# ----------------------------------------------------------------------------------------------
def test_matrix_list(capsys):
    assert s20.main(["matrix", "--list"]) == 0
    names = capsys.readouterr().out.split()
    assert len(names) == 30 and len(set(names)) == 30
    pat = re.compile(r"^gru__(ref|hpobest)__rwthA-cv[0-4]__oracle__dg-slew2__s([0-2])$")
    assert all(pat.match(n) for n in names)
    assert [int(pat.match(n).group(2)) for n in names] == [0] * 10 + [1] * 10 + [2] * 10   # seed-major
    assert all(re.fullmatch(r"[A-Za-z0-9_\-]+", n) for n in names)                           # Windows-safe
    assert s20.sfan_run_name("cv3", 2) == "sfan__v3d-rwth-A__cv3__oracle__dg-slew2__s2"


def test_epochs_refused_under_the_batch_root():
    with pytest.raises(SystemExit, match="smoke"):
        s20.main(["train", "--recipe", "ref", "--fold", "cv0", "--seed", "0", "--epochs", "2", "--dry-run"])


# ----------------------------------------------------------------------------------------------
# guards: role hpo and cycles 32 / 34
# ----------------------------------------------------------------------------------------------
def _write_preds(path: Path, splits: dict[str, list[int]], n: int = 10) -> None:
    arrays = {}
    for split, pids in splits.items():
        for p in pids:
            y = np.c_[np.arange(n, dtype=np.float32) + p, np.zeros(n, dtype=np.float32)]
            arrays[f"{split}/p{p:03d}/y"] = y
            arrays[f"{split}/p{p:03d}/yhat"] = y + 1.0
    arrays["targets"] = np.array(["rotor", "stator"])
    np.savez_compressed(path, **arrays)


def test_guarded_reader_refuses_hpo_and_cycles_32_34(tmp_path):
    f = tmp_path / "preds.npz"
    _write_preds(f, {"test": [3, 8], "val": [25], "hpo": [32, 34]})
    got = s20.read_rotor(f, "test", [3, 8])
    assert sorted(got) == [3, 8] and np.allclose(got[3][1] - got[3][0], 1.0)
    with s20.GuardedNpz(f) as z:
        assert "hpo/p032/y" in z.names                    # names may be listed
        for key in ("hpo/p032/y", "hpo/p034/yhat", "hpo/p003/y", "test/p032/y", "p034", "p032"):
            with pytest.raises(s20.ForbiddenKeyError):
                z[key]
        assert z["targets"][0] == "rotor"
    with pytest.raises(s20.ForbiddenKeyError):
        s20.read_rotor(f, "hpo", [32])
    with pytest.raises(s20.ForbiddenKeyError):
        s20.read_rotor(f, "test", [3, 32])
    with pytest.raises(ValueError, match="expected"):     # the split's cycles must be the fold's
        s20.read_rotor(f, "test", [3])


def test_check_run_outputs_flags_hpo_keys(tmp_path):
    class F:
        test, val = (3, 8), (25,)

    def folder(name: str, splits: dict[str, list[int]]) -> Path:
        d = tmp_path / name
        d.mkdir()
        _write_preds(d / "preds.npz", splits)
        (d / "metrics.json").write_text(json.dumps({"splits": {s: {} for s in splits}}), encoding="utf-8")
        rows = ["split,profile_id,target"] + [f"{s},{p},rotor" for s, ps in splits.items() for p in ps]
        (d / "per_profile.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        return d

    assert s20.check_run_outputs(folder("ok", {"test": [3, 8], "val": [25]}), F) == []
    bad = s20.check_run_outputs(folder("bad", {"test": [3, 8], "val": [25], "hpo": [32, 34]}), F)
    assert any("hpo" in p for p in bad) and any("metrics.json" in p for p in bad) and any("per_profile" in p for p in bad)
    assert s20.check_run_outputs(folder("bad2", {"test": [3, 8, 34], "val": [25]}), F)


# ----------------------------------------------------------------------------------------------
# collector refusals
# ----------------------------------------------------------------------------------------------
def _fake_roots(tmp_path: Path) -> tuple[Path, Path]:
    gru, sfan = tmp_path / "gru", tmp_path / "sfan"
    for recipe, fold, seed in s20.matrix_runs():
        d = gru / s20.gru_run_name(recipe, fold, seed)
        d.mkdir(parents=True)
        for f in ("config.yaml", "metrics.json", "preds.npz", "step20.json"):
            (d / f).write_text("", encoding="utf-8")
        (d / "done.json").write_text(json.dumps({"primary": d.name}), encoding="utf-8")
    for fold in s20.CV_FOLDS:
        for seed in s20.SEEDS:
            d = sfan / s20.sfan_run_name(fold, seed)
            d.mkdir(parents=True)
            for f in ("config.yaml", "preds.npz"):
                (d / f).write_text("", encoding="utf-8")
            (d / "done.json").write_text(json.dumps({"primary": d.name}), encoding="utf-8")
    return gru, sfan


def test_collect_refuses_smoke_and_incomplete_matrices(tmp_path):
    gru, sfan = _fake_roots(tmp_path)
    assert s20.inventory(gru, sfan)["problems"] == []
    out = tmp_path / "record"
    name = s20.gru_run_name("hpobest", "cv2", 1)
    (gru / name / "smoke.json").write_text("{}", encoding="utf-8")
    with pytest.raises(s20.CollectRefused, match="smoke"):
        s20.collect(gru, sfan, out)
    (gru / name / "smoke.json").unlink()
    (gru / s20.gru_run_name("ref", "cv4", 2) / "done.json").unlink()
    with pytest.raises(s20.CollectRefused, match="not finished"):
        s20.collect(gru, sfan, out)
    (gru / s20.gru_run_name("ref", "cv4", 2) / "done.json").write_text('{"status": "failed"}', encoding="utf-8")
    with pytest.raises(s20.CollectRefused, match="failed"):
        s20.collect(gru, sfan, out)
    (gru / s20.gru_run_name("ref", "cv4", 2) / "done.json").write_text("{}", encoding="utf-8")
    import shutil

    shutil.rmtree(sfan / s20.sfan_run_name("cv0", 0))
    with pytest.raises(s20.CollectRefused, match="missing"):
        s20.collect(gru, sfan, out)
    assert not out.with_suffix(".md").exists() and not out.with_suffix(".json").exists()
    # the CLI exits 2 and writes nothing
    assert s20.main(["collect", "--runs-root", str(gru), "--sfan-root", str(sfan), "--out", str(out)]) == 2
    assert not out.with_suffix(".md").exists()


def test_analysis_and_record_on_synthetic_rows():
    rng = np.random.default_rng(5)
    pids = list(range(1, 34))
    lev = {r: rng.normal(0.0, 1.0, 33) for r in s20.ROWS}
    stats = {r: {s: {p: s20.cycle_stats(np.zeros(60), lev[r][j] + rng.normal(0.0, 0.5, 60)) for j, p in enumerate(pids)}
                 for s in s20.SEEDS} for r in s20.ROWS}
    prof = {p: np.c_[rng.normal(0, 50, (60, 3)), np.full((60, 2), 20.0), rng.normal(30, 5, (60, 2))] for p in pids}
    ref = {"profiles": prof, "ts_s": 1.0, "setpoint": {p: 20 for p in pids}}
    a = s20.analyse(stats, ref, {p: "cv0" for p in pids}, pids)
    assert a["outcome"]["label"] in ("holds", "mixed", "does not hold")
    assert len(a["per_cycle"]) == 33 and set(a["verdicts"]) == {"gru-ref", "gru-hpobest"}
    rec = {"generated": "now", "git_head": None, "runs_root": "r", "sfan_root": "s",
           "device": {"device": "cpu", "device_id": "cpu: x", "threads": 2}, "gru_runs": [], "analysis": a}
    md = s20.render_md(rec)
    assert "## Outcome" in md and "Signal 4" in md and "32 and 34" in md


# ----------------------------------------------------------------------------------------------
# the cv transfer set inside gru_runner; the resolved config against the stored paper-fold runs
# ----------------------------------------------------------------------------------------------
def test_cv_transfer_set_is_scoped():
    from thermal.train import gru_runner as gr

    before = dict(gr.TRANSFER_SETS)
    with s20.cv_transfer_set("cv2") as t:
        assert (t.tag, t.fold, t.dataset, t.version) == ("rwthA-cv2", "cv2", "rwth", "A")
        assert gr.transfer_set("rwth", "A") is t and gr.TRANSFER_SETS["rwthA"].fold == "paper"
        assert gr.transfer_overrides("rwth", "A", "cv2")["fold"] == "cv2"
    assert gr.TRANSFER_SETS == before and gr.transfer_set("rwth", "A").fold == "paper"
    with pytest.raises(RuntimeError, match="boom"):
        with s20.cv_transfer_set("cv4"):
            raise RuntimeError("boom")
    assert gr.TRANSFER_SETS == before
    with pytest.raises(ValueError):
        with s20.cv_transfer_set("paper"):
            pass


@pytest.mark.parametrize("recipe", ["ref", "hpobest"])
def test_resolved_config_equals_the_stored_paper_run(recipe):
    import yaml

    if not (STORED[recipe] / "config.yaml").is_file():
        pytest.skip(f"stored run folder {STORED[recipe].name} absent")
    old = yaml.safe_load((STORED[recipe] / "config.yaml").read_text(encoding="utf-8"))
    with s20.cv_transfer_set("cv3"):
        spec, cfg = s20.build_spec(recipe, "cv3", 0, "cpu", 2)
        new = s20.resolved_config(spec, cfg, "scripts/20_rwth_oof.py train ...")
        assert spec.primary_name == s20.gru_run_name(recipe, "cv3", 0) and spec.name_slot == "rwthA-cv3"
        spec_c, cfg_c = s20.build_spec(recipe, "cv3", 0, "cuda", 1)
        new_c = s20.resolved_config(spec_c, cfg_c, "x")
    assert set(s20.dict_diff(old, new)) == {"spec.fold", "fold", "command"}
    assert new["spec"]["fold"] == new["fold"] == "cv3" and old["fold"] == "paper"
    assert set(s20.dict_diff(old, new_c)) == {"spec.fold", "fold", "command", "spec.device", "spec.threads",
                                              "train.device", "train.num_threads"}


def test_train_dry_run_cli(capsys):
    import yaml

    if not (STORED["ref"] / "config.yaml").is_file() or not RWTH_SPLITS.is_file():
        pytest.skip("stored run folder or data/processed/rwth absent")
    assert s20.main(["train", "--recipe", "ref", "--fold", "cv1", "--seed", "0", "--dry-run"]) == 0
    d = json.loads(capsys.readouterr().out)
    old = yaml.safe_load((STORED["ref"] / "config.yaml").read_text(encoding="utf-8"))
    assert set(s20.dict_diff(old, d["config"])) == {"spec.fold", "fold", "command"}
    assert d["run"] == "gru__ref__rwthA-cv1__oracle__dg-slew2__s0" and d["transfer"] == "rwthA-cv1"
    assert d["excluded_hpo_ids"] == [32, 34] and not set(d["evaluated_ids"]) & {32, 34}
    assert d["param_counts"]["recurrent_head"] == d["expected_counts"]["base"]


def test_oof_fold_data_drops_the_hpo_role():
    if not RWTH_SPLITS.is_file():
        pytest.skip("data/processed/rwth absent")
    with s20.cv_transfer_set("cv1") as t:
        data = s20.oof_fold_data(t)
    fold = data.fold
    assert sorted(e.pid for e in data.evals) == sorted(fold.test + fold.val)
    assert {e.split for e in data.evals} == {"test", "val"}
    assert not ({32, 34} & set(data.raw)) and set(fold.train) <= set(data.raw)
    assert fold.name == "cv1" and sorted(fold.hpo) == [32, 34]
