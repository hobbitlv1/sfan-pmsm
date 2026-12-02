"""Step 17 (``thermal.eval.size_ladder``, ``scripts/17_size_ladder.py``): the rung table, completeness,
the non-test knee (its verdicts, its two statements, and a guard that it opens no metrics.json, no prediction file and
parses no test row), the test read once per fold, the refusals, the figure. Synthetic run folders in the real layout
under pytest's tmp_path; never reads ``reports/runs`` or the cache."""

from __future__ import annotations

import builtins
import csv
import importlib.util
import io
import json
import math
import pathlib
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pytest
import yaml

from thermal.data.load import REPO_ROOT
from thermal.eval import pilot as P
from thermal.eval import size_ladder as L

TARGETS = ("pm", "stator_winding", "stator_tooth", "stator_yoke")
NONTEST = {"hpo": (58,), "val": (71,)}
JITTER = {0: -0.05, 1: 0.0, 2: 0.05}                 # sd (ddof 0) 0.0408 on every signal
BASE_KNEE = {"lsq": (1.0, 3.0), "cold": (2.0, 4.0)}  # default's (MSE, robust L∞ after burn-in) on 58 and 71
POISON = "POISON"


def _load_script():
    name = "step17_size_ladder_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "17_size_ladder.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------
# synthetic run folders (layout of sfan_runner / evaluate.write_run / 15_f0_rest)
# ----------------------------------------------------------------------------------------------
def _agg(value_mse: float, value_linf: float, pids, cls: str = "near_coolant") -> dict[str, Any]:
    return {"n_profiles": len(pids), "n_samples": 1000 * len(pids),
            "metrics": {"linf": {"mean": value_linf, "std": 0.0, "min": value_linf, "max": value_linf, "n": len(pids)},
                        "linf_robust_after_burn_in": {"mean": value_linf, "max": value_linf, "n": len(pids)}},
            "pooled": {"mse": value_mse, "mae": math.sqrt(value_mse), "bias": 0.0, "rmse": math.sqrt(value_mse)},
            "by_start_class": {cls: {"profiles": list(pids), "metrics": {}}}, "n_failed_profiles": 0,
            "failed_profile_ids": []}


def _splits(fold: str, test: Mapping[str, float]) -> dict[str, Any]:
    """metrics.json 'splits': test from ``test`` (pooled_mse, linf_max, t4_pooled_mse, t4_linf_max; the stator
    targets carry the 4-target L∞ on one of them), val / hpo filler."""
    pids = L.TEST_SESSIONS[fold]
    t = {"pm": _agg(test["pooled_mse"], test["linf_max"], pids)}
    for j, name in enumerate(TARGETS[1:]):
        t[name] = _agg(0.5, test["t4_linf_max"] if j == 0 else 0.1, pids)
    t["mean4"] = _agg(test["t4_pooled_mse"], 0.0, pids)
    return {"test": t, "val": {k: _agg(9.0, 9.0, (71,)) for k in (*TARGETS, "mean4")},
            "hpo": {k: _agg(9.0, 9.0, (58,)) for k in (*TARGETS, "mean4")}}


def _per_profile(path: Path, fold: str, knee: tuple[float, float] | None) -> None:
    """per_profile.csv: test rows poisoned (any parse raises), 58 / 71 rows with (mse, robust L∞) = ``knee`` for pm."""
    cols = ["split", "profile_id", "target", "start_class", "n", "mse", "mae", "rmse", "bias", "linf", "linf_robust",
            "linf_after_burn_in", "linf_robust_after_burn_in", "max_under", "status", "n_invalid_target",
            "n_invalid_pred"]
    mse, rbi = knee if knee is not None else (1.0, 1.0)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for p in L.TEST_SESSIONS[fold]:
            for t in TARGETS:
                w.writerow(["test", p, t, "near_coolant"] + [POISON] * 10 + ["ok", 0, 0])
        for split, pids in NONTEST.items():
            for p in pids:
                for t in TARGETS:
                    m, r = (mse, rbi) if t == "pm" else (7.0, 7.0)
                    w.writerow([split, p, t, "near_coolant", 1000, m, math.sqrt(m), math.sqrt(m), 0.0, r + 1.0, r,
                                r + 0.5, r, r, "ok", 0, 0])


def make_folder(root: Path, rung: L.Rung, fold: str, tag: str, seed: int, knee: tuple[float, float] | None,
                test: Mapping[str, float], **over: Any) -> Path:
    name = L.run_name(rung.variant, fold, tag, seed)
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    K = over.get("K", rung.K)
    cfg = {"spec": {"variant": rung.variant, "arch": "sfan", "model_yaml": L.MODEL_YAML, "fold": fold, "seed": seed,
                    "epochs": 800, "min_epochs": 800, "device": "cuda", "init_train": "oracle",
                    "loss": "configs/loss/v1.yaml"},
           "model_config": {"K": K, "J": rung.J, "loss_hidden": rung.loss_hidden,
                            "dense_hidden": None if rung.is_default else rung.dense_hidden, "R_init_total_k": 16.0,
                            "tau0_init_s": np.geomspace(30.0, 2400.0, K).tolist()},
           "eval_init": tag}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    met = {"run_name": name, "init": tag, "variant": rung.variant, "fold": fold, "seed": seed,
           "n_params": over.get("params", rung.params),
           "param_counts": {"total": over.get("params", rung.params)}, "n_state": rung.states, "best_epoch": 790,
           "epochs_run": 800, "train_time_s": 3600.0, "targets": list(TARGETS), "splits": _splits(fold, test)}
    (d / "metrics.json").write_text(json.dumps(met), encoding="utf-8")
    _per_profile(d / "per_profile.csv", fold, knee)
    np.savez(d / "preds.npz", targets=np.array(TARGETS))
    if tag == "oracle":
        prim_folders = [L.run_name(rung.variant, fold, t, seed) for t in ("oracle", "cold", "oracle-pm")]
        (d / "done.json").write_text(json.dumps({"primary": name, "folders": prim_folders}), encoding="utf-8")
    if tag == L.F0_TAG:
        train = [p for p in range(2, 82) if p not in L.TEST_SESSIONS[fold] and p not in (58, 71)]
        info = {"n_params": over.get("f0_params", rung.f0_params), "base_run": L.run_name(rung.variant, fold, "oracle", seed),
                "fold": fold, "seed": seed, "train_ids": over.get("f0_train_ids", train),
                "f0_config": {**L.F0_EXPECT, "threads": 2}, "train_time_s": 500.0, "n_profiles": len(train)}
        (d / "f0_info.json").write_text(json.dumps(info), encoding="utf-8")
    return d


def knee_value(case: Mapping[str, Mapping[str, tuple[float, float]]], rung: str, start: str, seed: int
               ) -> tuple[float, float]:
    dm, dr = case.get(rung, {}).get(start, (0.0, 0.0))
    m, r = BASE_KNEE[start]
    return m + dm + JITTER[seed], r + dr + JITTER[seed]


def read_value(rung_index: int, start: str, seed: int) -> dict[str, float]:
    off = {"f0-rest": 0.0, "lsq": 0.2, "cold": 1.0}[start]
    return {"pooled_mse": 3.0 - 0.2 * rung_index + off + JITTER[seed], "linf_max": 6.0 - 0.3 * rung_index + off,
            "t4_pooled_mse": 1.5 - 0.1 * rung_index + off, "t4_linf_max": 7.0 - 0.3 * rung_index + off + JITTER[seed]}


def build_tree(root: Path, folds=L.FOLDS, case: Mapping[str, Any] | None = None, tags=tuple(L.TAGS)) -> Path:
    case = case or {}
    for fold in folds:
        for i, r in enumerate(L.RUNGS):
            for s in L.SEEDS:
                for tag in tags:
                    st = L.TAGS[tag]
                    kn = knee_value(case, r.name, st, s) if (fold == "C" and st in BASE_KNEE) else None
                    make_folder(root, r, fold, tag, s, kn, read_value(i, st, s))
    return root


#: Case 1: xs worse; s and m indistinguishable; l indistinguishable; xl better on pooled MSE only; xxl worse.
CASE_1 = {"xs": {"lsq": (0.5, 0.5), "cold": (0.5, 0.5)}, "xl": {"lsq": (-0.5, 0.0), "cold": (-0.5, 0.0)},
          "xxl": {"lsq": (0.5, 0.5), "cold": (0.5, 0.5)}}
#: Case 2: xs indistinguishable; s worse on cold robust L∞ only; xl better on both under lsq only; xxl better on both
#: under both starts; m better on lsq MSE (a smaller rung better, listed apart).
CASE_2 = {"s": {"cold": (0.0, 0.5)}, "m": {"lsq": (-0.5, 0.0)},
          "xl": {"lsq": (-0.5, -0.5)}, "xxl": {"lsq": (-0.5, -0.5), "cold": (-0.5, -0.5)}}
#: Case 3: every smaller rung worse, no larger rung better.
CASE_3 = {r: {"lsq": (0.5, 0.0), "cold": (0.0, 0.5)} for r in ("xs", "s", "m")}


@pytest.fixture()
def no_test_access(monkeypatch):
    """``arm()`` installs a guard under which any open of a metrics.json or preds.npz (builtins / io / pathlib) raises
    and is recorded; the knee must open neither. Armed after the synthetic tree is written."""
    real_open, real_io_open = builtins.open, io.open
    real_rt, real_rb = pathlib.Path.read_text, pathlib.Path.read_bytes
    touched: list[str] = []

    def guard(p) -> None:
        name = str(p)
        if name.endswith("metrics.json") or name.endswith("preds.npz"):
            touched.append(name)
            raise AssertionError(f"forbidden read of {name}")

    def g_open(file, *a, **k):
        guard(file)
        return real_open(file, *a, **k)

    def g_io_open(file, *a, **k):
        guard(file)
        return real_io_open(file, *a, **k)

    def g_rt(self, *a, **k):
        guard(self)
        return real_rt(self, *a, **k)

    def g_rb(self, *a, **k):
        guard(self)
        return real_rb(self, *a, **k)

    def arm() -> list[str]:
        monkeypatch.setattr(builtins, "open", g_open)
        monkeypatch.setattr(io, "open", g_io_open)
        monkeypatch.setattr(pathlib.Path, "read_text", g_rt)
        monkeypatch.setattr(pathlib.Path, "read_bytes", g_rb)
        return touched

    return arm


# ----------------------------------------------------------------------------------------------
# the rung table
# ----------------------------------------------------------------------------------------------
def test_rung_table_matches_the_plan():
    assert [r.name for r in L.RUNGS] == ["xs", "s", "m", "default", "l", "xl", "xxl"]
    assert [r.params for r in L.RUNGS] == [408, 775, 1097, 1355, 2341, 4281, 8223]
    assert [r.states for r in L.RUNGS] == [30, 45, 55, 73, 91, 127, 197]
    assert all(r.states == r.states_formula for r in L.RUNGS)
    assert {r.name: round(L.TRAIN_ROWS["C"] / r.params) for r in L.RUNGS} == L.PLAN_SPP_C
    assert L.RUNG_BY_NAME["default"].f0_params == 443                     # the stored f0_info.json of the default
    assert [r.f0_params for r in L.RUNGS] == [212, 289, 337, 443, 549, 741, 1135]
    assert L.SMALLER == ("xs", "s", "m") and L.LARGER == ("l", "xl", "xxl")
    assert L.RUNG_BY_NAME["default"].variant == "v3d-rpos"
    assert all(r.variant == f"s17-size-{r.name}" for r in L.RUNGS if not r.is_default)
    assert L.run_name("s17-size-xl", "A_prime", "oracle-f0rest", 2) == "sfan__s17-size-xl__A_prime__oracle-f0rest__dg-slew1__s2"


def test_train_rows(tmp_path):
    t = L.train_rows(tmp_path / L.SAMPLES_JSON)
    assert {f: t[f]["rows"] for f in L.FOLDS} == L.TRAIN_ROWS and "absent" in t["C"]["source"]
    (tmp_path / L.SAMPLES_JSON).write_text(json.dumps({"folds": {"C": {"train_rows": 1_000_000, "train_sessions": 62},
                                                                 "B_prime": {"rows": L.TRAIN_ROWS["B_prime"]}}}))
    t = L.train_rows(tmp_path / L.SAMPLES_JSON)
    assert t["C"]["rows"] == 1_000_000 and t["C"]["source"] == L.SAMPLES_JSON and "differs" in t["C"]["note"]
    assert t["B_prime"]["rows"] == L.TRAIN_ROWS["B_prime"] and "note" not in t["B_prime"]
    assert t["A_prime"]["rows"] == L.TRAIN_ROWS["A_prime"] and "no folds.A_prime" in t["A_prime"]["source"]


# ----------------------------------------------------------------------------------------------
# completeness
# ----------------------------------------------------------------------------------------------
def test_completeness(tmp_path):
    root = build_tree(tmp_path / "runs", folds=("C",))
    assert L.completeness_problems(root, ("C",)) == []
    assert L.completeness_problems(root, ("A_prime",))                    # nothing of A' exists
    xl = L.RUNG_BY_NAME["xl"]
    (root / L.run_name(xl.variant, "C", "oracle-f0rest", 1) / "f0_info.json").unlink()
    probs = L.completeness_problems(root, ("C",))
    assert probs == [f"{L.run_name(xl.variant, 'C', 'oracle-f0rest', 1)}: f0_info.json missing"]
    assert L.completeness_problems(root, ("C",), tags=tuple(L.KNEE_TAGS)) == []   # the knee needs no f0-rest
    cold = root / L.run_name("s17-size-s", "C", "cold", 2)
    (cold / "preds.npz").unlink()
    assert f"{cold.name}: preds.npz missing" in L.completeness_problems(root, ("C",), tags=tuple(L.KNEE_TAGS))
    prim = root / L.run_name("s17-size-m", "C", "oracle", 0)
    done = json.loads((prim / "done.json").read_text())
    done["folders"] = done["folders"][:1]
    (prim / "done.json").write_text(json.dumps(done))
    probs = L.completeness_problems(root, ("C",), tags=tuple(L.KNEE_TAGS))
    assert f"{L.run_name('s17-size-m', 'C', 'cold', 0)}: not listed in {prim.name}/done.json" in probs
    (prim / "done.json").write_text(json.dumps({**done, "status": "failed"}))
    assert any(p.startswith(prim.name) and "failed" in p for p in L.completeness_problems(root, ("C",)))
    (prim / "done.json").unlink()
    assert f"{prim.name}: not finished (no done.json)" in L.completeness_problems(root, ("C",))
    with pytest.raises(ValueError):
        L.folder_plan(("D",))


# ----------------------------------------------------------------------------------------------
# the knee
# ----------------------------------------------------------------------------------------------
def test_knee_case_1(tmp_path, no_test_access):
    root = build_tree(tmp_path / "runs", folds=("C",), case=CASE_1, tags=tuple(L.KNEE_TAGS))
    touched = no_test_access()
    with pytest.raises(AssertionError, match="forbidden read"):           # the guard is armed
        json.loads((root / L.run_name("v3d-rpos", "C", "oracle", 0) / "metrics.json").read_text())
    touched.clear()
    K = L.knee(root)
    assert touched == []
    d = K["summary"]["default"]["lsq"]
    assert d["pooled_mse"]["mean"] == pytest.approx(1.0) and d["rbi"]["mean"] == pytest.approx(3.0)
    assert d["pooled_mse"]["sd"] == pytest.approx(np.std([-0.05, 0.0, 0.05]))
    assert K["summary"]["default"]["cold"]["rbi_max"]["mean"] == pytest.approx(4.0)
    cmp = K["compare"]
    assert "default" not in cmp
    assert cmp["xs"]["lsq"]["pooled_mse"]["class"] == P.WORSE and cmp["xs"]["cold"]["rbi"]["class"] == P.WORSE
    assert cmp["xs"]["lsq"]["pooled_mse"]["diff"] == pytest.approx(0.5)
    assert cmp["xs"]["lsq"]["pooled_mse"]["threshold"] == pytest.approx(np.std([-0.05, 0.0, 0.05]))
    assert all(cmp[r][st][sg]["class"] == P.SAME for r in ("s", "m", "l") for st in L.KNEE_STARTS
               for sg in L.KNEE_SIGNALS)
    assert cmp["xl"]["lsq"]["pooled_mse"]["class"] == P.BETTER and cmp["xl"]["lsq"]["rbi"]["class"] == P.SAME
    s1, s2 = K["statements"]["smallest_indistinguishable"], K["statements"]["larger_better"]
    for k in ("lsq", "cold", "combined"):
        assert s1[k]["smallest"] == "s" and s1[k]["indistinguishable"] == ["s", "m"] and s1[k]["contiguous"]
        assert not s2[k]["any"] and s2[k]["better"] == []
        assert {d["rung"] for d in s2[k]["better_partly"]} == {"xl"}
    assert K["fold_d"]["candidates"] == [] and "no fold-D candidate" in K["fold_d"]["text"]
    assert len(K["per_seed"]["xxl"]["cold"]) == 3 and K["per_seed"]["xxl"]["cold"][2]["seed"] == 2
    assert K["run_facts"][L.run_name("v3d-rpos", "C", "oracle", 0)]["dense_hidden"] is None


def test_knee_case_2_per_start_and_combined(tmp_path):
    root = build_tree(tmp_path / "runs", folds=("C",), case=CASE_2, tags=tuple(L.KNEE_TAGS))
    K = L.knee(root)
    s1, s2 = K["statements"]["smallest_indistinguishable"], K["statements"]["larger_better"]
    assert s1["lsq"]["smallest"] == "xs" and s1["lsq"]["indistinguishable"] == ["xs", "s"]
    assert not s1["lsq"]["contiguous"]                                 # m is better on lsq MSE, not indistinguishable
    assert s1["lsq"]["smaller_better"] == [{"rung": "m", "start": "lsq", "signal": "pooled_mse"}]
    assert s1["cold"]["indistinguishable"] == ["xs", "m"] and not s1["cold"]["contiguous"]
    assert s1["combined"]["smallest"] == "xs" and s1["combined"]["indistinguishable"] == ["xs"]
    assert s2["lsq"]["better"] == ["xl", "xxl"] and s2["cold"]["better"] == ["xxl"]
    assert s2["combined"]["better"] == ["xxl"] and s2["combined"]["any"]
    assert {d["rung"] for d in s2["combined"]["better_partly"]} == {"xl"}
    assert K["fold_d"]["candidates"] == ["xxl"] and "`xxl`" in K["fold_d"]["text"]


def test_knee_case_3_knee_at_default(tmp_path):
    root = build_tree(tmp_path / "runs", folds=("C",), case=CASE_3, tags=tuple(L.KNEE_TAGS))
    K = L.knee(root)
    for k in ("lsq", "cold", "combined"):
        assert K["statements"]["smallest_indistinguishable"][k]["smallest"] is None
        assert "the knee is the default" in K["statements"]["smallest_indistinguishable"][k]["text"]
        assert not K["statements"]["larger_better"][k]["any"]
    md = L.render_knee(json.loads(json.dumps(K)), "now", "cmd")
    assert "the knee is the default" in md and "## 4. The knee statements" in md


def test_knee_refusals_and_guards(tmp_path):
    root = build_tree(tmp_path / "runs", folds=("C",), tags=tuple(L.KNEE_TAGS))
    cold = root / L.run_name("s17-size-l", "C", "cold", 1)
    (cold / "per_profile.csv").rename(cold / "per_profile.bak")
    with pytest.raises(RuntimeError, match="knee refused"):
        L.knee(root)
    (cold / "per_profile.bak").rename(cold / "per_profile.csv")
    # a parse of a poisoned test row raises: the reader drops them before parsing
    with pytest.raises(ValueError):
        float(POISON)
    assert L.knee_signals(cold / "per_profile.csv", "cold")["pooled_mse"] == pytest.approx(2.0)
    # a misplaced spec (wrong K) is refused before any row is read
    make_folder(root, L.RUNG_BY_NAME["xl"], "C", "oracle", 0, (1.0, 3.0), read_value(5, "lsq", 0), K=10)
    with pytest.raises(AssertionError, match="K 10"):
        L.knee(root)
    make_folder(root, L.RUNG_BY_NAME["xl"], "C", "oracle", 0, (1.0, 3.0), read_value(5, "lsq", 0))
    # a null dense_hidden is accepted for the default only
    cfgp = root / L.run_name("s17-size-xs", "C", "cold", 0) / "config.yaml"
    cfg = yaml.safe_load(cfgp.read_text())
    cfg["model_config"]["dense_hidden"] = None
    cfgp.write_text(yaml.safe_dump(cfg))
    with pytest.raises(AssertionError, match="dense_hidden null"):
        L.knee(root)
    cfg["model_config"]["dense_hidden"] = 5
    cfgp.write_text(yaml.safe_dump(cfg))
    # profile 71 labelled test: it is dropped with the test rows and the read stops ("missing")
    pp = root / L.run_name("s17-size-xs", "C", "oracle", 2) / "per_profile.csv"
    pp.write_text(pp.read_text().replace("\nval,71,", "\ntest,71,"))
    with pytest.raises(ValueError, match=r"profiles \[71\] missing"):
        L.knee(root)


def test_knee_non_finite_is_na_and_renders(tmp_path):
    from thermal.train.logging import _jsonable

    root = build_tree(tmp_path / "runs", folds=("C",), tags=tuple(L.KNEE_TAGS))
    pp = root / L.run_name("s17-size-xs", "C", "oracle", 1) / "per_profile.csv"
    rows = list(csv.reader(pp.open(newline="", encoding="utf-8")))
    hdr = rows[0]
    for r in rows[1:]:
        if r[0] == "hpo" and r[2] == "pm":
            r[hdr.index("mse")] = "nan"
    with pp.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    K = L.knee(root)
    assert K["compare"]["xs"]["lsq"]["pooled_mse"]["class"] == P.NA
    assert K["compare"]["xs"]["cold"]["pooled_mse"]["class"] == P.SAME
    s1 = K["statements"]["smallest_indistinguishable"]
    assert s1["lsq"]["smallest"] == "s" and s1["cold"]["smallest"] == "xs" and s1["combined"]["smallest"] == "s"
    J = json.loads(json.dumps(_jsonable(K)))                              # NaN -> null, as the script writes it
    assert J["summary"]["xs"]["lsq"]["pooled_mse"]["mean"] is None
    md = L.render_knee(J, "now", "cmd")
    assert "| `xs` | 408 | – | – | – | n/a |" in md


# ----------------------------------------------------------------------------------------------
# the read
# ----------------------------------------------------------------------------------------------
def test_read_aggregation(tmp_path):
    root = build_tree(tmp_path / "runs", folds=("A_prime",))
    R = L.read(root, "A_prime", samples_json=tmp_path / "absent.json")
    assert R["test_sessions"] == [60, 62, 74] and R["train"]["rows"] == L.TRAIN_ROWS["A_prime"]
    assert list(R["rungs"]) == [r.name for r in L.RUNGS] and list(R["starts"].values()) == ["f0-rest", "lsq", "cold"]
    for i, r in enumerate(L.RUNGS):
        x = R["rungs"][r.name]
        assert x["params"] == r.params and x["states"] == r.states and x["f0_params_stored"] == [r.f0_params]
        assert x["samples_per_param"] == pytest.approx(L.TRAIN_ROWS["A_prime"] / r.params)
        for st in ("f0-rest", "lsq", "cold"):
            s = x["summary"][st]
            exp = read_value(i, st, 1)                                   # seed 1 has zero jitter = the seed mean
            for k in L.READ_KEYS:
                assert s[k]["mean"] == pytest.approx(exp[k]), (r.name, st, k)
            assert s["pooled_mse"]["sd"] == pytest.approx(np.std([-0.05, 0.0, 0.05]))
            assert s["linf_max"]["sd"] == pytest.approx(0.0)
            assert [d["seed"] for d in x["per_seed"][st]] == [0, 1, 2]
    assert len(R["metrics_meta"]) == 7 * 3 * 3 and len(R["f0_facts"]) == 7 * 3


def test_read_checks_before_metrics(tmp_path, monkeypatch):
    root = build_tree(tmp_path / "runs", folds=("B_prime",))
    xxl = L.RUNG_BY_NAME["xxl"]
    f0 = root / L.run_name(xxl.variant, "B_prime", L.F0_TAG, 2)
    info = json.loads((f0 / "f0_info.json").read_text())
    opened: list[str] = []
    real = json.loads

    def spy(s, *a, **k):
        d = real(s, *a, **k)
        if isinstance(d, dict) and "splits" in d:
            opened.append(d.get("run_name"))
        return d

    monkeypatch.setattr(L.json, "loads", spy)
    for bad, msg in (({"n_params": 500}, "n_params 500"), ({"train_ids": [3, 65]}, r"test sessions \[65\]"),
                     ({"f0_config": {**L.F0_EXPECT, "hidden": 10}}, "f0_config.hidden 10"),
                     ({"base_run": "x"}, "base_run")):
        (f0 / "f0_info.json").write_text(json.dumps({**info, **bad}))
        with pytest.raises(AssertionError, match=msg):
            L.read(root, "B_prime")
        assert opened == []                                              # refused before any metrics.json
    (f0 / "f0_info.json").write_text(json.dumps(info))
    make_folder(root, L.RUNG_BY_NAME["m"], "B_prime", "cold", 1, None, read_value(2, "cold", 1), params=1000)
    with pytest.raises(AssertionError, match="effective parameters 1000"):
        L.read(root, "B_prime")
    make_folder(root, L.RUNG_BY_NAME["m"], "B_prime", "cold", 1, None, read_value(2, "cold", 1))
    mp = root / L.run_name("s17-size-m", "B_prime", "cold", 1) / "metrics.json"
    m = real(mp.read_text())
    m["splits"]["test"]["pm"]["by_start_class"]["near_coolant"]["profiles"] = [65, 60]
    mp.write_text(json.dumps(m))
    with pytest.raises(AssertionError, match=r"sessions \[60, 65\], expected \[65, 72\]"):
        L.read(root, "B_prime")


# ----------------------------------------------------------------------------------------------
# the script: order, refusals, outputs, figure
# ----------------------------------------------------------------------------------------------
def test_script_end_to_end(tmp_path, capsys):
    S = _load_script()
    root = build_tree(tmp_path / "runs", folds=("C", "A_prime"), case=CASE_2)
    rep = tmp_path / "reports"
    rep.mkdir()
    a = ["--runs-root", str(root), "--reports-dir", str(rep)]
    assert S.main(["check", "--folds", "C", "A_prime", *a]) == 0
    assert S.main(["check", *a]) == 1                                    # B' absent
    with pytest.raises(SystemExit, match="knee comes first"):
        S.main(["read", "--fold", "C", *a])
    assert not (rep / "step17_size_ladder.json").exists()
    assert S.main(["knee", *a]) == 0
    K = json.loads((rep / "step17_size_knee.json").read_text())
    assert set(K) >= {"plan", "fold", "seeds", "profiles", "starts", "signals", "readings", "rungs", "run_facts",
                      "per_seed", "summary", "compare", "statements", "fold_d", "decision", "time", "command"}
    assert K["fold_d"]["candidates"] == ["xxl"]
    md = (rep / "step17_size_knee.md").read_text()
    assert "Statement 1" in md and "`xxl`" in md and "no `metrics.json`" in md
    with pytest.raises(SystemExit, match="read once"):
        S.main(["knee", *a])
    assert S.main(["read", "--fold", "C", *a]) == 0
    with pytest.raises(SystemExit, match="already in"):
        S.main(["read", "--fold", "C", *a])
    with pytest.raises(SystemExit, match="refused"):
        S.main(["read", "--fold", "B_prime", *a])
    doc = json.loads((rep / "step17_size_ladder.json").read_text())
    assert list(doc["folds"]) == ["C"]
    md = (rep / "step17_size_ladder.md").read_text()
    md = md.replace(S.MARK_END, S.MARK_END + "\n\nOwner's prose kept between renders.")
    (rep / "step17_size_ladder.md").write_text(md)
    assert S.main(["read", "--fold", "A_prime", *a]) == 0
    doc = json.loads((rep / "step17_size_ladder.json").read_text())
    assert list(doc["folds"]) == ["C", "A_prime"]
    assert set(doc["folds"]["C"]) >= {"fold", "seeds", "test_sessions", "train", "starts", "keys", "caveats",
                                      "rungs", "run_facts", "f0_facts", "metrics_meta", "time", "command"}
    assert set(doc["folds"]["C"]["rungs"]["xs"]) >= {"name", "variant", "K", "J", "params", "states", "f0_params",
                                                     "samples_per_param", "f0_params_stored", "per_seed", "summary"}
    md = (rep / "step17_size_ladder.md").read_text()
    assert md.count(S.MARK_BEGIN) == 1 and "## Fold C" in md and "## Fold A'" in md and "Owner's prose kept" in md
    assert "independent unit is the session" in md
    pts = tmp_path / "points.json"
    pts.write_text(json.dumps([["GRU (published)", 24700, 2.2, 4.1], {"label": "TCN", "params": 49000, "mse": 10.4,
                                                                        "linf": 24.3}]))
    assert S.main(["figure", *a, "--points", str(pts)]) == 0
    png = rep / "figures" / "step17" / "size_ladder.png"
    assert png.exists() and png.stat().st_size > 10_000 and png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    out = tmp_path / "fig_default.png"
    assert S.main(["figure", *a, "--out", str(out)]) == 0 and out.exists()


def test_figure_needs_a_read(tmp_path):
    with pytest.raises(ValueError, match="no fold"):
        L.figure({"folds": {}}, tmp_path / "x.png")
