"""Step 17: the static tree baselines -- every-10th-row subsampling, the 122-feature design on a synthetic
fold, the grid (order, validation-only scoring, the tie rule), the run-folder contract read by
``scripts/16_gru_collect.py``, and the refusals to overwrite (grid JSON, run folders)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys

import numpy as np
import pytest

from thermal.data.features import PHI_NAMES, physical_scaling_stats
from thermal.data.load import COLUMNS, REPO_ROOT, TARGET_COLUMNS
from thermal.data.splits import Fold
from thermal.eval.evaluate import eval_profiles
from thermal.models.baselines import EWMA_INPUTS12, ewma_feature_names, ewma_features
from thermal.train import gru_runner as G
from thermal.train import static_baselines as S
from thermal.train.fold_data import FoldData

TRAIN = (1, 2, 3, 4, 5)
LENGTHS = {1: 95, 2: 100, 3: 101, 4: 250, 5: 37, 16: 130, 20: 90, 48: 61, 53: 120, 60: 75, 71: 140, 58: 80}
TEST = (16, 20, 48, 53, 60)
MEAN = {"pm": 60.0, "stator_winding": 70.0, "stator_tooth": 65.0, "stator_yoke": 55.0}
STD = {"pm": 19.0, "stator_winding": 29.0, "stator_tooth": 23.0, "stator_yoke": 20.0}


def _load_script(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _raw(T: int, rng: np.random.Generator) -> np.ndarray:
    """Synthetic cached profile [T, 12] (plausible magnitudes; targets loosely tied to the inputs)."""
    raw = np.zeros((T, len(COLUMNS)), dtype=np.float32)
    for j, c in enumerate(COLUMNS):
        scale = {"motor_speed": 3000.0, "coolant": 40.0, "ambient": 25.0}.get(c, 60.0)
        raw[:, j] = scale * (0.5 + 0.2 * rng.standard_normal(T))
    col = {c: i for i, c in enumerate(COLUMNS)}
    for t in TARGET_COLUMNS:
        raw[:, col[t]] = raw[:, col["coolant"]] + 0.3 * raw[:, col["i_q"]] + rng.standard_normal(T)
    return raw


@pytest.fixture(scope="module")
def fold_data() -> FoldData:
    rng = np.random.default_rng(17)
    raw = {p: _raw(T, rng) for p, T in LENGTHS.items()}
    fold = Fold("C", TRAIN, (71,), (58,), TEST)
    stats = physical_scaling_stats(targets={t: {"mean": MEAN[t], "std": STD[t]} for t in TARGET_COLUMNS})
    peaks = {"profiles": {}}
    evals = eval_profiles(fold, raw, peaks)
    return FoldData(fold, raw, stats, peaks, evals, S.DG)


@pytest.fixture(scope="module")
def static_fold(fold_data) -> S.StaticFold:
    return S.build_static_fold(fold_data)


def _tiny(model: str) -> dict:
    return ({**S.REF_PARAMS["rf"], "n_estimators": 3} if model == "rf" else {**S.REF_PARAMS["hgb"], "max_iter": 4})


# ----------------------------------------------------------------------------------------------
# rows and features
# ----------------------------------------------------------------------------------------------
def test_every_tenth_row_from_row_zero() -> None:
    assert S.subsample_index(25).tolist() == [0, 10, 20]
    assert S.subsample_index(30).tolist() == [0, 10, 20]
    assert S.subsample_index(31).tolist() == [0, 10, 20, 30]
    assert S.subsample_index(1).tolist() == [0] and S.subsample_index(10).tolist() == [0]
    assert all(len(S.subsample_index(T)) == -(-T // 10) for T in range(1, 200))


def test_feature_assembly_is_phi_then_ewma_122(fold_data, static_fold) -> None:
    sf = static_fold
    names = S.feature_names()
    assert len(names) == len(set(names)) == 122 and names[:14] == [f"phi:{n}" for n in PHI_NAMES]
    assert names[14:] == [f"ewma:{n}" for n in ewma_feature_names()] and "phi:coolant" in names and "ewma:coolant" in names
    n_sub = sum(-(-LENGTHS[p] // 10) for p in TRAIN)
    assert sf.X_train.shape == (n_sub, 122) and sf.Y_train.shape == (n_sub, 4) and sf.n_train_rows == n_sub
    assert sf.X_train.dtype == np.float32 and sf.n_rows_full == sum(LENGTHS[p] for p in TRAIN)
    assert set(sf.eval_X) == {p.pid for p in fold_data.evals} == set(TEST) | {71, 58}
    assert all(sf.eval_X[p].shape == (LENGTHS[p], 122) for p in sf.eval_X)
    # EWMA standardisation over EVERY training row (step 1), each session's EWMA from its own first sample
    full = np.concatenate([ewma_features(fold_data.raw[p], EWMA_INPUTS12) for p in TRAIN])
    np.testing.assert_allclose(sf.ewma_mu, full.mean(axis=0))
    mean, std = G.target_standardisation(fold_data.stats)
    np.testing.assert_allclose(sf.mean, mean) and np.testing.assert_allclose(sf.std, std)
    off = 0
    for p in TRAIN:                                      # the training rows = rows 0, 10, 20, ... of the full design
        inp = G.gru_inputs(fold_data.raw[p], p, mean, std, physical_scaling_stats())
        z = (ewma_features(fold_data.raw[p], EWMA_INPUTS12) - sf.ewma_mu) / sf.ewma_sd
        X = np.concatenate([inp.phi, z.astype(np.float32)], axis=1)
        idx = S.subsample_index(LENGTHS[p])
        np.testing.assert_array_equal(sf.X_train[off:off + len(idx)], X[idx])
        np.testing.assert_array_equal(sf.Y_train[off:off + len(idx)], inp.y_std[idx])
        off += len(idx)
    np.testing.assert_array_equal(sf.eval_y[16], fold_data.evals[0].y)       # held-out targets in degC, every row


# ----------------------------------------------------------------------------------------------
# grid
# ----------------------------------------------------------------------------------------------
def test_grid_configurations_and_order() -> None:
    rf, hgb = S.grid_configs("rf"), S.grid_configs("hgb")
    assert [(c["min_samples_leaf"], round(c["max_features"], 4)) for c in rf] == [
        (5, 0.3333), (5, 0.6667), (5, 1.0), (20, 0.3333), (20, 0.6667), (20, 1.0), (80, 0.3333), (80, 0.6667), (80, 1.0)]
    assert all(isinstance(c["max_features"], float) for c in rf) and all(c["n_estimators"] == 200 for c in rf)
    assert rf[3] == S.REF_PARAMS["rf"]                   # the RF recipe point lies in its grid (index 3)
    assert [(c["max_leaf_nodes"], c["learning_rate"]) for c in hgb] == [
        (15, 0.03), (15, 0.1), (15, 0.3), (31, 0.03), (31, 0.1), (31, 0.3), (63, 0.03), (63, 0.1), (63, 0.3)]
    assert all(c["max_iter"] == 500 and c["l2_regularization"] == 0.0 for c in hgb)
    assert S.REF_PARAMS["hgb"] not in hgb                # the HGB recipe's learning rate 0.05 is not a grid point


def test_selection_rule_ties_by_fewer_leaves_then_lower_index() -> None:
    rows = [{"index": 0, "val_score": 0.50, "n_leaves": 10}, {"index": 1, "val_score": 0.40, "n_leaves": 900},
            {"index": 2, "val_score": 0.40, "n_leaves": 300}, {"index": 3, "val_score": 0.40, "n_leaves": 300},
            {"index": 4, "val_score": math.inf, "n_leaves": 1}, {"index": 5, "val_score": math.nan, "n_leaves": 1}]
    assert S.select_winner(rows)["index"] == 2
    assert S.select_winner(rows[:2])["index"] == 1
    assert S.select_winner([rows[3], rows[2]])["index"] == 2
    assert S.select_winner([rows[0], rows[4], rows[5]])["index"] == 0       # a non-finite score is not selectable
    with pytest.raises(ValueError):
        S.select_winner(rows[4:])


def test_grid_scores_the_validation_session_only(fold_data, static_fold) -> None:
    with pytest.raises(AssertionError):                  # features of test sessions exist: refused
        S.run_grid("rf", static_fold, (71,), configs=[_tiny("rf")], log=lambda m: None)
    sf = S.build_static_fold(fold_data, eval_ids=(71,), val_ids=(71,))
    assert set(sf.eval_X) == {71}
    for model in S.MODELS:
        cfgs = [_tiny(model), {**_tiny(model), ("min_samples_leaf" if model == "rf" else "max_leaf_nodes"): 15}]
        g = S.run_grid(model, sf, (71,), seed=0, n_jobs=1, log=lambda m: None, configs=cfgs)
        assert [r["index"] for r in g["rows"]] == [0, 1] and g["winner"] == S.select_winner(g["rows"])
        assert all(math.isfinite(r["val_score"]) and r["n_leaves"] > 0 and r["serialized_bytes"] > 0 for r in g["rows"])
        est, _ = S.fit_one(model, cfgs[0], 0, sf, n_jobs=1)
        yh = S.predict_degc(est, sf.eval_X[71], sf.mean, sf.std)
        e = (yh - sf.eval_y[71]) / sf.std
        assert g["rows"][0]["val_score"] == pytest.approx(float((e ** 2).sum() / e.size), rel=1e-12)


def test_leaf_counts_and_hgb_seed_independence(static_fold) -> None:
    rf, _ = S.fit_one("rf", _tiny("rf"), 0, static_fold, n_jobs=1)
    lc = S.leaf_counts(rf)
    assert lc["n_leaves"] == sum(t.tree_.n_leaves for t in rf.estimators_) and lc["n_trees"] == 3
    assert S.estimator_params(rf)["n_estimators"] == 3 and S.estimator_params(rf)["min_samples_leaf"] == 20
    h0, _ = S.fit_one("hgb", _tiny("hgb"), 0, static_fold)
    h1, _ = S.fit_one("hgb", _tiny("hgb"), 1, static_fold)
    l0 = S.leaf_counts(h0)
    assert l0["n_leaves"] == sum(l0["n_leaves_per_target"].values()) and list(l0["n_leaves_per_target"]) == list(
        TARGET_COLUMNS)
    assert l0["n_iter_per_target"] == {t: 4 for t in TARGET_COLUMNS} and len(h0.estimators_) == 4
    assert S.estimator_params(h0)["early_stopping"] is False and S.estimator_params(h0)["max_iter"] == 4
    # reading 5: early stopping off and < 200,000 rows -> no random draw, the seeds give the same model
    X = static_fold.eval_X[16]
    np.testing.assert_array_equal(h0.predict(X), h1.predict(X))


# ----------------------------------------------------------------------------------------------
# run folder: the GRU contract, read by scripts/16_gru_collect.py
# ----------------------------------------------------------------------------------------------
def test_run_folder_is_read_by_the_gru_collector(fold_data, static_fold, tmp_path) -> None:
    from thermal.eval.confirm import read_spec
    from thermal.train.logging import FILES, run_complete

    coll = _load_script("_gru16_collect_s17", "scripts/16_gru_collect.py")
    coll.RUNS = tmp_path
    for model, variant, seed in (("rf", "ref", 1), ("hgb", "tuned", 2)):
        res = S.run_static(model, variant, _tiny(model), seed, fold_data, static_fold, tmp_path, n_jobs=1,
                           log=lambda m: None, grid_json="x.json" if variant == "tuned" else None)
        name = f"{model}__{variant}__C__cold__dg-slew1__s{seed}"
        run = tmp_path / name
        assert S.run_folder_name(model, variant, "C", seed) == name and run_complete(run)
        for f in FILES + ("done.json",):
            assert (run / f).exists(), f
        assert not list(run.glob("*.pkl")) and not list(run.glob("*.pt"))      # no fitted model stored
        done = json.loads((run / "done.json").read_text(encoding="utf-8"))
        assert done["primary"] == name and done["folders"] == [name] and res["_done"] == done
        assert read_spec(run) == {"variant": variant, "fold": "C", "seed": seed, "cv_group": None, "cv_val": None}
        met = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        assert met["init"] == "cold" and met["arch"] == model and met["n_features"] == 122
        assert met["n_params"] == met["n_leaves"] > 0 and met["n_params_unit"] == "leaves"
        assert met["serialized_bytes"] > 0 and met["n_train_rows"] == static_fold.n_train_rows
        assert met["val_ids"] == [71] and math.isfinite(met["best_val_score"])
        assert set(met["splits"]) == {"test", "val", "hpo"} and met["targets"] == list(TARGET_COLUMNS)
        if model == "hgb":
            assert sum(met["leaf_counts"]["n_leaves_per_target"].values()) == met["n_leaves"]
        out = coll.read_folder(name, "C", require_init="cold")
        assert set(out["per_session_linf"]) == set(TEST) and all(v >= 0 for v in out["per_session_linf"].values())
        assert out["facts"]["n_params"] == met["n_leaves"] and out["facts"]["init"] == "cold"
        assert all(k in out["test"] for k in ("pooled_mse", "linf_max", "t4_pooled_mse", "t4_linf_max"))
        assert math.isfinite(out["test"]["pooled_mse"]) and math.isfinite(out["test"]["t4_linf_max"])
        assert coll.msd([out["test"]["pooled_mse"]] * 3)[1] == 0.0   # the collector's seed mean / sd (the synthetic
        # sessions are shorter than the 20-min burn-in, so its after-burn-in fields are NaN here: not summarised)
    # never re-fitted: the folder exists -> refused before any work
    with pytest.raises(FileExistsError):
        S.run_static("rf", "ref", _tiny("rf"), 1, fold_data, static_fold, tmp_path, n_jobs=1, log=lambda m: None)


# ----------------------------------------------------------------------------------------------
# refusals (grid JSON, run folders) through the command line
# ----------------------------------------------------------------------------------------------
def test_refuses_to_overwrite(tmp_path, capsys) -> None:
    gj = tmp_path / "_matrix" / "grid.json"
    S.write_grid_json(gj, {"models": {"rf": {"winner": {"params": {"a": 1}}}}})
    with pytest.raises(FileExistsError):
        S.write_grid_json(gj, {"models": {}})
    assert S.tuned_params(gj, "rf") == {"a": 1}
    with pytest.raises(FileNotFoundError):
        S.tuned_params(tmp_path / "missing.json", "rf")
    cli = _load_script("_static17_cli", "scripts/17_static_baselines.py")
    assert cli.main(["grid", "--grid-json", str(gj)]) == 1
    assert "refuse" in capsys.readouterr().out
    done = tmp_path / "rf__ref__A_prime__cold__dg-slew1__s1"
    done.mkdir()
    (done / "done.json").write_text(json.dumps({"primary": done.name, "folders": [done.name]}), encoding="utf-8")
    assert cli.main(["fit", "--model", "rf", "--variant", "ref", "--fold", "A_prime", "--seed", "1",
                     "--runs-root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == f"skip (done) {done.name}"
    crashed = tmp_path / "hgb__ref__B_prime__cold__dg-slew1__s0"
    crashed.mkdir()
    assert S.folder_state(tmp_path, crashed.name) == "incomplete"
    assert cli.main(["--runs-root", str(tmp_path), "fit", "--model", "hgb", "--variant", "ref", "--fold", "B_prime",
                     "--seed", "0"]) == 1
    assert "refuse" in capsys.readouterr().out and not (crashed / "metrics.json").exists()
    assert cli.main(["fit", "--model", "hgb", "--variant", "tuned", "--fold", "C", "--seed", "0",
                     "--grid-json", str(tmp_path / "missing.json"), "--runs-root", str(tmp_path)]) == 1
    assert cli.main(["all", "--grid-json", str(tmp_path / "missing.json"), "--runs-root", str(tmp_path)]) == 1


# ----------------------------------------------------------------------------------------------
# real fold C (skips without data/processed/): the row count and the grid's feature set
# ----------------------------------------------------------------------------------------------
def test_real_fold_c_rows_and_grid_features(real_profiles) -> None:
    data = S.load_data("C")
    assert data.deglitch.tag == "dg-slew1" and tuple(data.fold.val) == (71,) and 71 not in data.fold.test
    sf = S.build_static_fold(data, eval_ids=(71,), val_ids=(71,))
    assert sf.n_rows_full == 1_149_194 and sf.n_train_rows == 114_947 and sf.X_train.shape == (114_947, 122)
    assert set(sf.eval_X) == {71} and np.isfinite(sf.X_train).all() and np.isfinite(sf.Y_train).all()
    assert abs(float(sf.Y_train.mean())) < 0.2
