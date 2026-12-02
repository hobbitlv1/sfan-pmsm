"""Step 9d (5-seed ensembles): N-member combinatorics of ``thermal.eval.ensemble.analyse_members`` on
synthetic predictions, the exact subset-mean curve ``mse_vs_k``, worst-sample locations, the unchanged default 3-seed
path of ``scripts/09_ensemble.py`` (old step-9a loop reimplemented here as the reference), the member config check, the
early-stopping replay of the report script, and the keys of ``reports/step9d_ensemble5.json`` (skipped if absent)."""

from __future__ import annotations

import importlib.util
import json
import math

import numpy as np
import pandas as pd
import pytest
import yaml

from thermal.data.load import REPO_ROOT
from thermal.eval import ensemble as ens
from thermal.eval.evaluate import EvalProfile
from thermal.train.logging import _jsonable

DEC = {"test": 8}


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), REPO_ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _profiles(rng, T: int = 3000) -> list[EvalProfile]:
    t = np.arange(T) * 0.5
    out = []
    for i, split in enumerate(("test", "test", "val")):
        Y = np.stack([40 + 20 * np.sin(t / (900 + 100 * i + 50 * k)) for k in range(4)], axis=1)
        out.append(EvalProfile(200 + i, split, Y, "near_coolant" if i else "warm", None))
    return out


def _members(rng, profs: list[EvalProfile], seeds=(0, 1, 2, 3, 4)) -> dict[int, dict[int, np.ndarray]]:
    common = {p.pid: rng.normal(0.0, 0.4, size=p.y.shape) for p in profs}           # shared (systematic) error
    return {s: {p.pid: p.y + common[p.pid] + rng.normal(0.1 * s, 0.6 + 0.1 * s, size=p.y.shape) for p in profs}
            for s in seeds}


def _canon(x) -> str:
    return json.dumps(_jsonable(x), sort_keys=False)


# ----------------------------------------------------------------------------------------------
# combinatorics
# ----------------------------------------------------------------------------------------------
def test_subset_counts_keys_and_sizes():
    seeds = [0, 1, 2, 3, 4]
    assert [len(ens.member_subsets(seeds, k)) for k in range(1, 6)] == [5, 10, 10, 5, 1]
    loo = ens.member_subsets(seeds, 4)
    assert sorted(tuple(sorted(set(seeds) - set(s))) for s in loo) == [(0,), (1,), (2,), (3,), (4,)]
    assert ens.subset_key((0, 1, 2, 3, 4)) == "m01234" and ens.subset_key([1, 3]) == "m13"
    assert ens.ensemble_sizes(5) == [5, 4, 3, 2]
    assert ens.ensemble_sizes(3) == [3, 2] and ens.ensemble_sizes(2) == [2]


def test_analyse_members_five_seeds(rng):
    profs = _profiles(rng)
    members = _members(rng, profs)
    r = ens.analyse_members(members, profs, DEC, extras=True)
    keys = list(r["ensembles"])
    assert len(keys) == 1 + 5 + 10 + 10 and keys[0] == "m01234"
    assert {k for k, v in r["ensembles"].items() if v["k"] == 4} == {"m1234", "m0234", "m0134", "m0124", "m0123"}
    assert {f"ens{k}_mean_std" for k in (2, 3, 4)} <= set(r) and "ens5_mean_std" not in r
    assert set(r["seeds"]) == {0, 1, 2, 3, 4} and set(r["seeds"][0]) == {"test", "test@0.25Hz", "val"}
    assert math.isnan(r["consistency_max_abs_dmse"])                    # no recorded metrics given
    # ens4_mean_std = mean / std (ddof 0) of the five leave-one-out ensembles
    loo = [v["test"]["pooled_mse"] for v in r["ensembles"].values() if v["k"] == 4]
    m, s = r["ens4_mean_std"]["test"]["pooled_mse"]
    assert m == pytest.approx(np.mean(loo)) and s == pytest.approx(np.std(loo))
    # the full ensemble is the plain mean, evaluated like a model
    full = ens.evaluate(ens.ensemble_mean(list(members.values())), profs, DEC)[1]
    assert r["ensembles"]["m01234"]["test"]["pooled_mse"] == pytest.approx(full["test"]["pm"]["pooled"]["mse"])
    # Jensen per subset: ensemble MSE <= mean member MSE of its subset (pm and 4-target, also at 0.25 Hz)
    for v in r["ensembles"].values():
        for sp in ("test", "test@0.25Hz"):
            for f in ("pooled_mse", "t4_pooled_mse"):
                assert v[sp][f] <= np.mean([r["seeds"][s][sp][f] for s in v["members"]]) + 1e-12
    # per-profile numbers of every sub-ensemble
    assert set(r["ensembles"]["m024"]["per_profile"]) == set(ens.PER_PROFILE_METRICS)
    assert set(r["ensembles"]["m024"]["per_profile"]["mse"]) == {200, 201}


def test_mse_vs_k_is_exact(rng):
    profs = _profiles(rng)
    members = _members(rng, profs)
    r = ens.analyse_members(members, profs, DEC, extras=True)
    for sp in ("test", "test@0.25Hz"):
        for f in ens.QUADRATIC_FIELDS:
            c = r["mse_vs_k"][sp][f]
            assert c["max_abs_dev"] < 1e-10
            assert c["D"] == pytest.approx(np.mean([r["seeds"][s][sp][f] for s in members]))
            assert c["E"][5] == pytest.approx(r["ensembles"]["m01234"][sp][f])
            assert c["C"] < c["E"][5] < c["E"][1]                   # members differ -> strictly decreasing to C
    cur = ens.mse_vs_k([2.0, 4.0], 2.5)                             # D = 3, C = (2*2.5 - 3) / 1 = 2
    assert cur["D"] == 3.0 and cur["C"] == 2.0 and cur["E"][2] == pytest.approx(2.5)
    assert cur["gain_share"][2] == 0.5
    with pytest.raises(ValueError):
        ens.mse_vs_k([1.0], 1.0)


def test_worst_sample_location(rng):
    profs = _profiles(rng)
    yhat = {p.pid: p.y + rng.normal(0, 0.1, size=p.y.shape) for p in profs}
    yhat[201][1001, 0] -= 7.0                                       # pm, profile 201, sample 1001
    yhat[200][2000, 2] += 9.0                                       # stator tooth owns the 4-target worst
    w = ens.worst_samples(yhat, profs, DEC)
    assert w["test"]["pm"]["pid"] == 201 and w["test"]["pm"]["index"] == 1001
    assert w["test"]["pm"]["t_s"] == pytest.approx(500.5) and w["test"]["pm"]["err"] < -6.5
    assert w["test"]["t4"]["target"] == "stator_tooth" and w["test"]["t4"]["pid"] == 200
    assert w["test@0.25Hz"]["t4"]["index"] == 2000 // 8 and w["test@0.25Hz"]["t4"]["t_s"] == pytest.approx(250 * 4.0)
    assert ens.worst_sample(yhat, profs, "nope") == {}


# ----------------------------------------------------------------------------------------------
# the default 3-seed path is the step-9a computation
# ----------------------------------------------------------------------------------------------
def _step9a_loop(members, evals, dec, recorded):
    """The per-init loop of scripts/09_ensemble.py as it was in step 9a (before the N-member generalisation)."""
    done = list(members)
    r = {"seeds": {}, "consistency_max_abs_dmse": 0.0}
    seed_rows, seed_pp = {}, {}
    for s, yh in members.items():
        rows, summ = ens.evaluate(yh, evals, dec)
        sps = [x for x in summ if x.startswith("test")]
        d = abs(summ["test"]["pm"]["pooled"]["mse"] - recorded[s])
        r["consistency_max_abs_dmse"] = max(r["consistency_max_abs_dmse"], float(d))
        r["seeds"][s] = {sp: ens.headline_row(summ, sp) for sp in sps}
        r["seeds"][s]["test"].update(ens.shares_after_burn_in(yh, evals))
        r["seeds"][s]["val"] = ens.headline_row(summ, "val") if "val" in summ else None
        seed_pp[s] = {m: ens.per_profile_metric(rows, m) for m in ("linf", "linf_robust_after_burn_in", "mse")}
        for sp in sps:
            seed_rows.setdefault(sp, []).append(r["seeds"][s][sp])
    r["seed_mean_std"] = {sp: ens.mean_std(v) for sp, v in seed_rows.items()}
    r["seed_per_profile"] = seed_pp
    r["ensembles"] = {}
    for k in sorted({len(done), 2}, reverse=True):
        for sub in ens.member_subsets(list(done), k):
            yh = ens.ensemble_mean([members[s] for s in sub])
            rows, summ = ens.evaluate(yh, evals, dec)
            key = "m" + "".join(str(s) for s in sub)
            r["ensembles"][key] = {"members": list(sub), "k": k,
                                   **{sp: ens.headline_row(summ, sp) for sp in summ if sp.startswith("test")},
                                   "per_profile": {m: ens.per_profile_metric(rows, m)
                                                   for m in ("linf", "linf_robust_after_burn_in", "mse")}}
            r["ensembles"][key]["test"].update(ens.shares_after_burn_in(yh, evals))
    pairs = [v for v in r["ensembles"].values() if v["k"] == 2]
    r["ens2_mean_std"] = {sp: ens.mean_std([p[sp] for p in pairs]) for sp in seed_rows}
    return r


@pytest.mark.parametrize("seeds", [(0, 1, 2), (0, 2)])
def test_default_path_equals_step9a_loop(rng, seeds):
    profs = _profiles(rng)
    members = _members(rng, profs, seeds)
    recorded = {s: ens.evaluate(members[s], profs, DEC)[1]["test"]["pm"]["pooled"]["mse"] + 1e-6 * s for s in seeds}
    new = ens.analyse_members(members, profs, DEC, recorded)
    old = _step9a_loop(members, profs, DEC, recorded)
    assert list(new) == list(old) and list(new["ensembles"]) == list(old["ensembles"])
    assert _canon(new) == _canon(old)
    assert new["consistency_max_abs_dmse"] == pytest.approx(1e-6 * max(seeds))
    if seeds == (0, 1, 2):
        assert list(new["ensembles"]) == ["m012", "m01", "m02", "m12"]


def test_script_defaults_and_strict_seeds(tmp_path):
    mod = _load_script("09_ensemble.py")
    a = mod.parse_args([])
    assert a.seeds == [0, 1, 2] == list(mod.DEFAULT_SEEDS) and a.out is None and a.arm is None and not a.extras
    assert mod.default_out((0, 1, 2)) == REPO_ROOT / "reports" / "step9a_ensemble.json"
    assert mod.default_out((0, 1, 2, 3, 4)).name == "step9d_ensemble5.json"
    assert mod.default_out((0, 1, 2), extras=True).name == "step9d_ensemble3.json"   # never the step-9a file
    assert mod.parse_args(["--seeds", "0", "1", "2", "3", "4"]).seeds == [0, 1, 2, 3, 4]
    with pytest.raises(FileNotFoundError):                         # an explicit seed set must be complete
        mod.analyse_fold("A_prime", write_runs=False, seeds=(0, 97, 98), log=lambda m: None)
    assert callable(_load_script("09_ensemble5_report.py").main)


def test_config_check(tmp_path):
    mod = _load_script("09_ensemble.py")
    base = {"spec": {"seed": 0, "device": "cpu", "threads": 2, "lr_net": 0.003}, "seed": 0, "command": "a"}
    other = {"spec": {"seed": 3, "device": "cuda", "threads": 1, "lr_net": 0.003, "fb_finetune_epochs": 0},
             "seed": 3, "command": "b"}
    dirs = {}
    for s, cfg in ((0, base), (3, other)):
        d = tmp_path / f"s{s}"
        d.mkdir()
        (d / "config.yaml").write_text(yaml.safe_dump(cfg))
        dirs[s] = d
    cc = mod.config_check(dirs)
    assert cc["differing_keys"] == {}
    assert set(cc["expected_differences"]) == {"spec.seed", "spec.device", "spec.threads", "seed", "command"}
    assert cc["keys_missing_in_some_members"] == {"spec.fb_finetune_epochs": {3: 0}}
    other["spec"]["lr_net"] = 0.001
    (dirs[3] / "config.yaml").write_text(yaml.safe_dump(other))
    assert mod.config_check(dirs)["differing_keys"] == {"spec.lr_net": {0: 0.003, 3: 0.001}}


def test_replay_stop():
    rep = _load_script("09_ensemble5_report.py")
    ep = np.arange(800)
    score = np.where(ep < 400, 10.0 - ep / 100.0, 6.5 + 0.001 * (ep - 400))   # best at the eval of epoch 399
    log = pd.DataFrame({"epoch": ep, "val_score": np.where((ep + 1) % 5 == 0, score, np.nan)})
    r = rep.replay_stop(log)
    assert r["best_epoch"] == 399 and r["stop_epoch"] == 399 + 100 and r["longest_bad_run"] == 20
    log2 = pd.DataFrame({"epoch": ep, "val_score": np.where((ep + 1) % 5 == 0, 10.0 - ep / 100.0, np.nan)})
    assert rep.replay_stop(log2)["stop_epoch"] is None
    early = pd.DataFrame({"epoch": ep[:120], "val_score": np.where((ep[:120] + 1) % 5 == 0, 5.0, np.nan)})
    assert rep.replay_stop(early)["stop_epoch"] == 104                 # 20 bad evals at 104 >= min_epochs - 1


# ----------------------------------------------------------------------------------------------
# the step-9d JSON on disk
# ----------------------------------------------------------------------------------------------
def test_step9d_json_keys():
    p = REPO_ROOT / "reports" / "step9d_ensemble5.json"
    if not p.exists():
        pytest.skip("reports/step9d_ensemble5.json not generated")
    d = json.loads(p.read_text())
    assert {"C", "A_prime", "B_prime", "meta", "step9a_reference", "early_stop", "worst_summary"} <= set(d)
    assert d["meta"]["seeds"] == [0, 1, 2, 3, 4]
    assert set(d["early_stop"]) == {"A_prime_s4", "B_prime_s3"}
    ref9a = REPO_ROOT / "reports" / "step9a_ensemble.json"
    e9a = json.loads(ref9a.read_text()) if ref9a.exists() else None
    for fold in ("C", "A_prime", "B_prime"):
        fe = d[fold]
        assert fe["members"] == [0, 1, 2, 3, 4] and fe["arm"] == "v3d-v1"
        assert {"member_arm", "member_info", "config_check", "mcu_cost", "start_class", "split_of"} <= set(fe)
        assert fe["config_check"]["differing_keys"] == {}
        assert set(fe["mcu_cost"]) == {"1", "2", "3", "4", "5"} and fe["mcu_cost"]["5"]["params"] == 5 * 1355
        assert {fe["member_info"][s]["device"] for s in ("3", "4")} == {"cuda"}
        assert {"oracle", "oracle-pm", "cold"} <= set(fe["inits"])
        for init, r in fe["inits"].items():
            assert {"seeds", "consistency_max_abs_dmse", "seed_mean_std", "seed_per_profile", "ensembles",
                    "ens2_mean_std", "ens3_mean_std", "ens4_mean_std", "worst", "mse_vs_k", "time_s"} <= set(r)
            assert r["consistency_max_abs_dmse"] == pytest.approx(0.0, abs=1e-9)
            assert len(r["ensembles"]) == 26 and r["ensembles"]["m01234"]["k"] == 5
            assert (fold == "B_prime") == ("test@0.25Hz" in r["ensembles"]["m01234"])
            assert r["mse_vs_k"]["test"]["pooled_mse"]["max_abs_dev"] < 1e-9
            if e9a is not None and init in e9a[fold]["inits"]:
                assert r["ensembles"]["m012"] == e9a[fold]["inits"][init]["ensembles"]["m012"]
