"""Step 17 (implementation note 37.3 (2)-(3)): ``scripts/17_f0_rest_ladder.py`` -- the f0-rest initializers
of the size ladder (six new rungs + the default ``v3d-rpos``, folds C / A' / B', seeds 0-2: 63 runs) and their
``oracle-f0rest`` folders: the run table, the per-rung f0 counts and caps, the recipe, the distillation sessions per
fold, the record check, idempotency, and a truncated end-to-end smoke on real data (30 iterations, a test-only
override of the module's ``ITERATIONS``; the CLI keeps the recipe's 1,500) read by ``thermal.eval.size_ladder``'s
checks."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from thermal.data.load import REPO_ROOT
from thermal.eval import confirm as CF
from thermal.eval import size_ladder as L
from thermal.eval.ensemble import headline_row
from thermal.models.sfan_init import F0Init, f0_config_of, load_f0_yaml

F0_YAML = REPO_ROOT / "configs" / "init" / "f0.yaml"
#: rung: (K, J), dense5 f0 parameters 5·(19 + J) + 6·(K·J + 5), cap (each new rung its own count; the default
#: the YAML's)
SIZES = {"xs": (4, 3), "s": (6, 4), "m": (8, 4), "default": (8, 6), "l": (8, 8), "xl": (12, 8), "xxl": (16, 10)}
COUNTS = {"xs": 212, "s": 289, "m": 337, "default": 443, "l": 549, "xl": 741, "xxl": 1135}
CAPS = {**COUNTS, "default": 500}
VARIANTS = {**{r: f"s17-size-{r}" for r in SIZES if r != "default"}, "default": "v3d-rpos"}
N_TRAIN = {"C": 62, "A_prime": 63, "B_prime": 66}


def _load():
    name = "step17_f0_rest_ladder_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "17_f0_rest_ladder.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


LAD = _load()


@pytest.fixture()
def splits_present(processed_dir):
    if not (processed_dir / "splits.json").exists():
        pytest.skip("data/processed/splits.json missing")


def _item(rung: str, fold: str, seed: int) -> dict:
    return next(it for it in LAD.ladder_items() if (it["rung"], it["fold"], it["seed"]) == (rung, fold, seed))


# ------------------------------------------------------------------------------------------------
# the run table
# ------------------------------------------------------------------------------------------------
def test_ladder_table():
    items = LAD.ladder_items()
    assert len(items) == 63 and len({it["primary"] for it in items}) == 63
    assert sum(it["rung"] != "default" for it in items) == 54 and sum(it["rung"] == "default" for it in items) == 9
    assert [it["fold"] for it in items] == ["C"] * 21 + ["A_prime"] * 21 + ["B_prime"] * 21      # fold-major, C first
    assert [it["rung"] for it in items[:21:3]] == ["xs", "s", "m", "default", "l", "xl", "xxl"]
    for it in items:
        r, f, s = it["rung"], it["fold"], it["seed"]
        assert it["variant"] == VARIANTS[r] and (it["K"], it["J"]) == SIZES[r]
        assert it["n_f0"] == COUNTS[r] == LAD.f0_param_count(*SIZES[r]) and it["cap"] == CAPS[r]
        assert it["primary"] == f"sfan__{VARIANTS[r]}__{f}__oracle__dg-slew1__s{s}"
        assert it["out"] == f"sfan__{VARIANTS[r]}__{f}__oracle-f0rest__dg-slew1__s{s}"
        assert it["cold"] == f"sfan__{VARIANTS[r]}__{f}__cold__dg-slew1__s{s}"
        assert it["oracle_pm"] == f"sfan__{VARIANTS[r]}__{f}__oracle-pm__dg-slew1__s{s}"
        assert it["f0"] == it["primary"] + "__dense5-sp-rest"
    # the reader's table and folder names (thermal.eval.size_ladder)
    assert {r.name: r.f0_params for r in L.RUNGS} == COUNTS
    plan = {(it["variant"], it["fold"], it["seed"]): it["folders"]["oracle-f0rest"] for it in L.folder_plan()}
    assert plan == {(it["variant"], it["fold"], it["seed"]): it["out"] for it in items}
    # --only: rungs / variants and folds
    assert len(LAD.select(items, ["xs", "C"])) == 3 and len(LAD.select(items, ["v3d-rpos"])) == 9
    assert len(LAD.select(items, ["default", "xxl", "A_prime", "B_prime"])) == 12
    with pytest.raises(SystemExit):
        LAD.select(items, ["D"])


@pytest.mark.parametrize("rung", list(SIZES))
def test_recipe_count_and_cap(rung):
    """The 36.11 recipe unchanged (YAML + 2 threads) with the rung's cap; the network has the formula's count, and
    a cap one below it refuses the new rungs."""
    from thermal.train.sfan_runner import RunSpec, build_model

    r = LAD.rungs()[rung]
    base = f0_config_of(load_f0_yaml(F0_YAML), "dense5-sp-rest", None)
    cfg = LAD.recipe_config(r)
    assert base.max_params == 500 and LAD.ITERATIONS == LAD.RECIPE_ITERATIONS == 1500
    assert cfg == replace(base, threads=2, max_params=CAPS[rung])
    assert (cfg.kind, cfg.hidden, cfg.temps, cfg.use_p0, cfg.t0_zero_frac, cfg.iterations, cfg.w_state, cfg.w_pred) == \
        ("dense", 5, "all", True, 0.33, 1500, 1.0, 1.0)
    if rung == "default":                         # the fold-D f0-rest recipe exactly (36.14 A)
        from thermal.eval import f0_fold_d as FD

        assert cfg == replace(base, threads=2) and all(cfg.to_dict()[k] == v for k, v in FD.F0_EXPECT.items())
    torch.manual_seed(0)
    model = build_model(RunSpec.from_variant(VARIANTS[rung]))
    f0 = F0Init(cfg, model)
    assert f0.n_params == COUNTS[rung] and f0.net.l1.in_features == 4 + 14 + SIZES[rung][1]
    assert f0.net.l2.out_features == SIZES[rung][0] * SIZES[rung][1] + 5
    if rung != "default":
        with pytest.raises(ValueError, match="max_params"):
            F0Init(replace(cfg, max_params=COUNTS[rung] - 1), model)


# ------------------------------------------------------------------------------------------------
# distillation sessions
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fold", ["C", "A_prime", "B_prime"])
def test_distillation_sessions(fold, splits_present):
    roles = LAD.fold_roles(fold)
    ids = LAD.distill_ids(fold)
    assert ids == list(roles["train"]) and len(ids) == N_TRAIN[fold] == L.TRAIN_SESSIONS[fold]
    assert tuple(roles["test"]) == tuple(sorted(CF.HISTORICAL_TEST[fold]))
    for role in ("test", "val", "hpo"):
        assert not set(ids) & set(roles[role]), role
    if fold == "C":                               # fold C's training split holds A' / B' test sessions (its own split)
        assert roles["val"] == (71,) and roles["hpo"] == (58,) and {62, 65, 72, 74} <= set(ids)
    if fold == "A_prime":
        assert roles["val"] == (58, 65, 72) and roles["hpo"] == ()
    if fold == "B_prime":
        assert roles["val"] == (58,) and 71 in ids
    bad = {**roles, "train": tuple(sorted(roles["train"] + (roles["val"][0],)))}
    with pytest.raises(AssertionError, match="overlaps"):
        LAD.check_roles(fold, bad)
    with pytest.raises(AssertionError, match="test"):
        LAD.check_roles(fold, {**roles, "test": roles["test"][1:]})


def test_f0_record_check(splits_present):
    it = _item("l", "B_prime", 1)
    good = {"base_run": it["primary"], "fold": "B_prime", "seed": 1, "cv_group": None,
            "train_ids": LAD.distill_ids("B_prime"), "excluded_ids": [65, 72], "n_params": 549,
            "f0_config": LAD.recipe_config(LAD.rungs()["l"]).to_dict()}
    LAD.check_f0_record(json.loads(json.dumps(good)), it)           # through JSON, as read from f0_info.json
    cfg = good["f0_config"]
    for bad, why in [({"train_ids": sorted(good["train_ids"] + [65])}, "test session"),
                     ({"train_ids": sorted(good["train_ids"] + [58])}, "val session"),
                     ({"train_ids": good["train_ids"][1:]}, "differ from the fold's training split"),
                     ({"excluded_ids": []}, "excluded_ids"),
                     ({"f0_config": {**cfg, "iterations": 30}}, "f0_config"),
                     ({"f0_config": {**cfg, "max_params": 500}}, "f0_config"),
                     ({"f0_config": {**cfg, "temps": "none"}}, "f0_config"),
                     ({"n_params": 548}, "n_params"),
                     ({"base_run": _item("l", "B_prime", 2)["primary"]}, "base_run"),
                     ({"seed": 2}, "seed"), ({"fold": "C"}, "fold"), ({"cv_group": 0}, "cv_group")]:
        with pytest.raises(AssertionError, match=why):
            LAD.check_f0_record({**good, **bad}, it)


# ------------------------------------------------------------------------------------------------
# idempotency (existence only; no model)
# ------------------------------------------------------------------------------------------------
def _touch(d: Path, *files: str, text: str = "x") -> None:
    d.mkdir(parents=True, exist_ok=True)
    for f in files:
        (d / f).write_text(text, encoding="utf-8")


def test_idempotent_train_and_write(tmp_path, monkeypatch, processed_ready):
    root, f0r = tmp_path / "runs", tmp_path / "runs" / "_step11_f0"
    it0, it1, it2 = (_item("xs", "C", s) for s in (0, 1, 2))
    for it in (it0, it1, it2):
        _touch(root / it["primary"], "model.pt", "config.yaml", "metrics.json", "preds.npz")
        (root / it["primary"] / "done.json").write_text(json.dumps({"primary": it["primary"]}), encoding="utf-8")
    _touch(f0r / it0["f0"], "f0.pt", "f0_info.json", "log.csv", text="keep")       # an f0: never retrained
    _touch(f0r / it1["f0"], "stdout.txt")                                          # claimed (running or failed)
    _touch(root / it0["out"], "sentinel", text="keep")                             # an evaluation folder: kept
    calls = []

    def fake_train(root_, f0_root, item, log_=None):
        calls.append(("train", item["primary"]))
        _touch(f0_root / item["f0"], "f0.pt", "log.csv")
        _touch(f0_root / item["f0"], "f0_info.json", text="{}")
        return {}

    def fake_write(root_, f0_root, item, cache, log_=None):
        calls.append(("write", item["primary"]))
        _touch(root_ / item["out"], *LAD.OUT_FILES)
        return {}

    monkeypatch.setattr(LAD, "train_one", fake_train)
    monkeypatch.setattr(LAD, "write_one", fake_write)
    monkeypatch.setattr(LAD, "check_f0_record", lambda info, item: None)
    args = ["--runs-root", str(root), "--only", "xs", "C"]
    assert LAD.main(["train", *args, "--parallel", "1"]) == 0
    assert calls == [("train", it2["primary"])]
    assert LAD.main(["train", *args, "--parallel", "1"]) == 0 and len(calls) == 1      # nothing left to train
    assert LAD.main(["write", *args]) == 0
    assert calls[1:] == [("write", it2["primary"])]                                 # s0 exists, s1 has no f0
    assert LAD.main(["write", *args]) == 0 and len(calls) == 2
    assert (root / it0["out"] / "sentinel").read_text() == "keep" and not (root / it0["out"] / "metrics.json").exists()
    assert (f0r / it0["f0"] / "f0.pt").read_text() == "keep" and not (f0r / it1["f0"] / "f0.pt").exists()
    assert LAD.main(["check", *args]) == 1                                          # cold / oracle-pm absent
    monkeypatch.undo()
    with pytest.raises(SystemExit, match="never overwritten"):                       # the real functions refuse too
        LAD.train_one(root, f0r, it0)
    with pytest.raises(SystemExit, match="never overwritten"):
        LAD.write_one(root, f0r, it0, {})
    assert (root / it0["out"] / "sentinel").read_text() == "keep"


def test_dry_runs_touch_nothing(tmp_path, capsys):
    root = tmp_path / "runs"
    root.mkdir()
    assert LAD.main(["train", "--runs-root", str(root), "--dry-run"]) == 0
    assert LAD.main(["write", "--runs-root", str(root), "--dry-run"]) == 0
    assert list(root.iterdir()) == []
    out = capsys.readouterr().out
    assert "0 f0 trainings to run" in out and "primary not finished: 63" in out


# ------------------------------------------------------------------------------------------------
# truncated end-to-end smoke on real data (fold C, the 62 training sessions, eval 71 / 58 only)
# ------------------------------------------------------------------------------------------------
def test_end_to_end_smoke_xs(real_profiles, tmp_path, monkeypatch):
    """A two-epoch s17-size-xs run (train 4 / 6, eval 71 / 58, 3,000 steps), its f0 (30 iterations here, the only
    change to the recipe) distilled on fold C's 62 training sessions, the ``oracle-f0rest`` folder written and passing
    the reader's checks; a second train / write changes nothing."""
    from thermal.train.sfan_runner import RunSpec, run_sfan

    threads = torch.get_num_threads()
    root = tmp_path / "runs"
    try:
        spec = RunSpec.from_variant("s17-size-xs", epochs=2, min_epochs=0, eval_every=1, train_ids=(4, 6),
                                    eval_ids=(71, 58), truncate=3000, figures=False)
        run_sfan(spec, runs_root=root, log=lambda *_: None)
        it = _item("xs", "C", 0)
        assert spec.primary_name == it["primary"]
        monkeypatch.setattr(LAD, "ITERATIONS", 30)
        args = ["--runs-root", str(root), "--only", "xs", "C"]
        assert LAD.main(["train", *args, "--parallel", "1"]) == 0
        f0d = root / "_step11_f0" / it["f0"]
        info = json.loads((f0d / "f0_info.json").read_text(encoding="utf-8"))
        assert info["n_params"] == 212 and info["f0_config"]["max_params"] == 212
        assert info["f0_config"]["iterations"] == 30 and info["f0_config"]["threads"] == 2
        assert info["train_ids"] == LAD.distill_ids("C") and len(info["train_ids"]) == 62
        assert info["excluded_ids"] == [16, 20, 48, 53, 60] and not {58, 71} & set(info["train_ids"])
        assert LAD.main(["write", *args]) == 0
        out = root / it["out"]
        for f in L.FOLDER_FILES + L.F0_FILES + ("f0.pt", "f0_log.csv", "model.pt", "learned_constants.json"):
            assert (out / f).exists(), f
        # the reader's checks (thermal.eval.size_ladder), the iterations of this smoke accepted
        monkeypatch.setitem(L.F0_EXPECT, "iterations", 30)
        rung = L.RUNG_BY_NAME["xs"]
        assert L.check_f0_info(out, rung, "C", 0)["n_params"] == 212
        L.check_folder_spec(out, rung, "C", 0)
        met = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        assert L._check_metrics_meta(met, out.name, rung, "C", 0, "oracle-f0rest")["params"] == 408
        assert met["init"] == "oracle-f0rest" and met["evaluation_only"] and met["primary_run"] == it["primary"]
        assert "212 parameters, cap 212" in met["init_arg"]
        assert sorted(met["splits"]) == ["hpo", "val"]
        for split in ("val", "hpo"):
            row = headline_row(met["splits"], split)
            assert all(math.isfinite(row[k]) for k in L.READ_KEYS), (split, row)
        with np.load(out / "preds.npz") as a, np.load(root / it["primary"] / "preds.npz") as b:
            keys = sorted(k for k in a.files if k.endswith("/yhat"))
            assert keys == sorted(k for k in b.files if k.endswith("/yhat")) == ["hpo/p058/yhat", "val/p071/yhat"]
            for k in keys:
                assert a[k].shape == b[k].shape == (3000, 4) and np.isfinite(a[k]).all()
                assert not np.array_equal(a[k], b[k])                  # the f0 start, not the lsq one
        assert LAD._complete(LAD.status(root, root / "_step11_f0", it))
        # idempotent: nothing retrained, nothing rewritten
        stamps = {p: p.stat().st_mtime_ns for p in (f0d / "f0.pt", out / "metrics.json", out / "preds.npz")}
        assert LAD.main(["train", *args, "--parallel", "1"]) == 0 and LAD.main(["write", *args]) == 0
        assert {p: p.stat().st_mtime_ns for p in stamps} == stamps
        assert LAD.main(["check", *args]) == 1                         # seeds 1-2 absent
    finally:
        torch.set_num_threads(threads)
