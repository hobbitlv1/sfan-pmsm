"""Step 17 (``thermal.eval.baselines_collect``, ``scripts/17_baselines_collect.py``): the combined read
of the retrained baselines -- row names, parameter counts, completeness and spec checks before any metrics.json,
per-class reads that refuse a re-read, the §34 verdicts (better / worse / indistinguishable / n/a, constructed), the
render, and the SFAN rows (and the GRU / LSTM / TCN rows) equal to what ``scripts/16_gru_collect.py`` produces on the
same folders. FABRICATED run folders in the real layout (``eval.evaluate.write_run``) under pytest's tmp dirs; the
per_profile.csv of every model folder and the EWMA-TCN's done.json summary are poisoned (never parsed); never reads
``reports/runs``."""

from __future__ import annotations

import builtins
import contextlib
import importlib.util
import io
import json
import math
import pathlib
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from thermal.data.load import REPO_ROOT, TARGET_COLUMNS
from thermal.eval import baselines_collect as B
from thermal.eval import pilot as P
from thermal.eval.evaluate import EvalProfile, write_run
from thermal.train import static_baselines as SB
from thermal.train.logging import RunDir
from thermal.train.sfan_runner import FOLD_DECIMATE

TESTS = {"C": (16, 20, 48, 53, 60), "A_prime": (60, 62, 74), "B_prime": (65, 72)}
T = 2600
POISON = "POISON"
#: (width, cell + head, oracle start map) per (class, variant): the plan's numbers, independent of the module
EXP = {("gru", "ref"): (83, 24_987, 1_577), ("gru", "hpobest"): (83, 24_987, 1_577),
       ("lstm", "ref"): (71, 24_996, 2_698), ("lstm", "hpobest"): (110, 55_884, 4_180),
       ("tcn", "cold"): (27, 25_627, 0), ("tcn", "oracle"): (27, 25_951, 0)}
RF_TUNED = {**SB.REF_PARAMS["rf"], "min_samples_leaf": 5, "max_features": 2.0 / 3.0}
HGB_TUNED = {**SB.REF_PARAMS["hgb"], "max_leaf_nodes": 63, "learning_rate": 0.1}
#: pm offsets per seed (raw L∞ = c, pooled MSE = c²; the stator targets carry 0.5 c)
SFAN_C = {"oracle-f0rest": (0.8, 0.85, 0.75), "oracle": (1.0, 1.1, 0.9), "cold": (2.0, 2.1, 1.9)}
ROW_C = {"gru/ref/oracle": (0.9, 0.95, 0.85),        # f0-rest: worse on both; lsq: better on both
         "tcn/oracle/oracle": (0.98, 1.0, 1.02),     # f0-rest: worse; lsq: indistinguishable on both
         "ewma_tcn/tpel/cold": (1.0, 1.05, 0.95),    # cold: better on both
         "rf/ref/cold": (2.0, 2.02, 1.98),           # cold: indistinguishable on both
         "hgb/ref/cold": (2.5, 2.5, 2.5)}            # cold: worse on both (sd 0: SFAN's sd is the threshold)
DEFAULT_C = {"oracle": (1.5, 1.6, 1.4), "cold": (3.0, 3.1, 2.9)}


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _y(pid: int) -> np.ndarray:
    r = np.random.default_rng(1000 + pid)
    return 50 + np.cumsum(0.02 * r.standard_normal((T, 4)), axis=0)


def _folder(root: Path, name: str, fold: str, c: float, meta: dict, config: dict, done: dict | None = None,
            poison: bool = True) -> None:
    profs, preds = [], {}
    for pid in TESTS[fold]:
        y = _y(pid)
        profs.append(EvalProfile(pid, "test", y, "cold", np.zeros(T, dtype=bool)))
        preds[pid] = y + np.array([c, 0.5 * c, 0.5 * c, 0.5 * c])
    write_run(RunDir(name, root), {"run_name": name, **meta}, config, preds, profs, TARGET_COLUMNS,
              FOLD_DECIMATE.get(fold))
    if done is not None:
        (root / name / "done.json").write_text(json.dumps({"primary": name, "folders": [name], **done}), encoding="utf-8")
    if poison:                                            # the reader never parses per_profile.csv
        (root / name / "per_profile.csv").write_text("split,profile_id,target,mse,linf\ntest,16,pm,POISON,POISON\n",
                                                     encoding="utf-8")


def offsets(key: str, start_class: str) -> tuple[float, float, float]:
    return ROW_C.get(key, DEFAULT_C[start_class])


def write_row(root: Path, r: B.RowSpec, fold: str, seed: int, c: float | None = None, **over: Any) -> str:
    name = r.run(fold, seed)
    c = offsets(r.key, r.start_class)[seed] if c is None else c
    common = {"variant": r.variant, "fold": fold, "seed": seed, "init": r.start, "best_epoch": 10, "epochs_run": 110,
              "stopped_early": True, "train_time_s": 3.0, "device": "cuda", "best_val_score": 0.001, "val_ids": [71]}
    if r.cls in ("gru", "lstm", "tcn"):
        w, base, sm = EXP[(r.cls, r.variant)]
        sm = sm if r.start == "oracle" else 0
        meta = {**common, "model": r.cls, "n_params": over.get("n_params", base), "n_params_h0_map": sm,
                "n_params_total": base + sm, "n_state": 0 if r.cls == "tcn" else (w if r.cls == "gru" else 2 * w)}
        if r.cls == "tcn":
            meta.update({"arch": "tcn", "receptive_field_steps": 8191, "chunks_per_epoch": 8})
        cfg = {"spec": {"fold": fold, "seed": seed, "init": r.start, "arch": r.cls, "variant": r.variant,
                        "hidden": over.get("hidden", w), "deglitch": "slew", "deglitch_window": 5,
                        "deglitch_max_step_k": 1.0, "epochs": 800, "patience": 20},
               "model_config": {"model": r.cls, "variant": r.variant, "n_params": base}}
        _folder(root, name, fold, c, meta, cfg, {"epochs_run": 110})
    elif r.cls == "ewma_tcn":
        meta = {**common, "model": "ewma_tcn", "arch": "ewma_tcn", "n_params": 7_924, "n_params_h0_map": 0,
                "n_params_total": 7_924, "best_epoch": (3, 2, 0)[seed] if fold == "C" else 0, "epochs_run": 16}
        cfg = {"spec": {"arch": "ewma_tcn", "variant": "tpel", "fold": fold, "seed": seed, "init": "cold",
                        "threads": 4, "device": "cpu"}, "deglitch": {"mode": "slew", "window": 5, "max_step_k": 1.0}}
        _folder(root, name, fold, c, meta, cfg, {"summary": POISON, "per_session_linf": POISON, "n_params": 7_924})
    else:
        params = (SB.REF_PARAMS[r.cls] if r.variant == "ref" else RF_TUNED if r.cls == "rf" else HGB_TUNED)
        leaves = over.get("leaves", (400_000 + 1_000 * seed) if r.cls == "rf" else 7_000)
        nbytes = (50_000_000 + 10 * seed) if r.cls == "rf" else 900_000
        meta = {**common, "model": r.cls, "arch": r.cls, "n_params": leaves, "n_params_unit": "leaves",
                "n_params_h0_map": 0, "n_params_total": leaves, "n_leaves": leaves, "serialized_bytes": nbytes,
                "train_samples_per_leaf": 114_947 / leaves, "best_epoch": None, "epochs_run": None,
                "device": "cpu", "n_train_rows": 114_947}
        cfg = {"spec": {"model": r.cls, "arch": r.cls, "variant": r.variant, "fold": fold, "seed": seed,
                        "init": "cold", "params": dict(over.get("params", params)), "row_step": 10,
                        "deglitch": "slew", "deglitch_window": 5, "deglitch_max_step_k": 1.0}}
        _folder(root, name, fold, c, meta, cfg, {"n_params": leaves, "n_params_unit": "leaves",
                                                 "serialized_bytes": nbytes, "n_train_rows": 114_947})
    return name


def write_sfan(root: Path, scale: float = 1.0) -> None:
    for fold in B.FOLDS:
        for init, names in B.sfan_folders(fold).items():
            for seed, name in enumerate(names):
                _folder(root, name, fold, scale * SFAN_C[init][seed],
                        {"variant": "v3d", "fold": fold, "seed": seed, "init": init, "n_params": 1_355,
                         "best_epoch": 799, "epochs_run": 800}, {"spec": {}}, None, poison=False)


def build_tree(root: Path, classes=B.CLASSES) -> Path:
    write_sfan(root)
    for r in B.rows_of(classes):
        for fold in B.FOLDS:
            for seed in B.SEEDS:
                write_row(root, r, fold, seed)
    return root


def make_configs(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for f in ("gru_ref.yaml", "gru_hpo_best.yaml", "lstm_ref.yaml", "tcn_cold.yaml", "tcn_oracle.yaml"):
        shutil.copy(REPO_ROOT / "configs" / "model" / f, d / f)
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "model" / "lstm_ref.yaml").read_text(encoding="utf-8"))
    cfg.update({"variant": "hpobest", "hidden": 110, "n_params": None, "hpo": {"index": 5}})
    (d / "lstm_hpo_best.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return d


def make_grid(path: Path) -> Path:
    path.write_text(json.dumps({"models": {"rf": {"winner": {"params": RF_TUNED}},
                                           "hgb": {"winner": {"params": HGB_TUNED}}}}), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def base(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("bc17")
    return {"runs": build_tree(d / "runs"), "configs": make_configs(d / "configs"),
            "grid": make_grid(d / "grid.json")}


@pytest.fixture()
def env(base, tmp_path) -> dict[str, Path]:
    """A private copy of the fabricated tree, with its reports folder."""
    runs = tmp_path / "runs"
    shutil.copytree(base["runs"], runs)
    configs = tmp_path / "configs"
    shutil.copytree(base["configs"], configs)
    rep = tmp_path / "reports"
    rep.mkdir()
    return {"runs": runs, "configs": configs, "grid": base["grid"], "reports": rep}


def _args(e: dict[str, Path], cmd: str, *more: str) -> list[str]:
    a = [cmd, "--reports-dir", str(e["reports"])]
    if cmd != "render":
        a += ["--runs-root", str(e["runs"]), "--configs-dir", str(e["configs"]), "--grid-json", str(e["grid"])]
    return a + list(more)


@pytest.fixture()
def no_test_access(monkeypatch):
    """``arm()``: any open of a metrics.json or preds.npz (builtins / io / pathlib) raises and is recorded."""
    real_open, real_io_open = builtins.open, io.open
    real_rt, real_rb = pathlib.Path.read_text, pathlib.Path.read_bytes
    touched: list[str] = []

    def guard(p) -> None:
        name = str(p)
        if name.endswith("metrics.json") or name.endswith("preds.npz"):
            touched.append(name)
            raise AssertionError(f"forbidden read of {name}")

    def arm() -> list[str]:
        monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (guard(f), real_open(f, *a, **k))[1])
        monkeypatch.setattr(io, "open", lambda f, *a, **k: (guard(f), real_io_open(f, *a, **k))[1])
        monkeypatch.setattr(pathlib.Path, "read_text", lambda s, *a, **k: (guard(s), real_rt(s, *a, **k))[1])
        monkeypatch.setattr(pathlib.Path, "read_bytes", lambda s, *a, **k: (guard(s), real_rb(s, *a, **k))[1])
        return touched

    return arm


def _script():
    return _load("_bc17_script", "scripts/17_baselines_collect.py")


def _run(S, argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = S.main(argv)
    return rc, buf.getvalue()


def _strip_times(doc: dict) -> dict:
    d = json.loads(json.dumps(doc))
    d["reads"] = [{k: v for k, v in r.items() if k in ("classes", "sfan")} for r in d["reads"]]
    for c in d["classes"].values():
        c.pop("time", None)
        c.pop("command", None)
    return d


# ----------------------------------------------------------------------------------------------
# rows, names, counts
# ----------------------------------------------------------------------------------------------
def test_rows_names_and_start_classes():
    assert B.CLASSES == ("gru", "lstm", "tcn", "ewma_tcn", "rf", "hgb") and len(B.ROWS) == 15
    got = {r.key: r.run("A_prime", 2) for r in B.ROWS}
    assert got["gru/hpobest/cold"] == "gru__hpobest__A_prime__cold__dg-slew1__s2"
    assert got["lstm/ref/oracle"] == "lstm__ref__A_prime__oracle__dg-slew1__s2"
    assert got["tcn/oracle/oracle"] == "tcn__oracle__A_prime__oracle__dg-slew1__s2"
    assert got["tcn/cold/cold"] == "tcn__cold__A_prime__cold__dg-slew1__s2"
    assert got["ewma_tcn/tpel/cold"] == "ewma_tcn__tpel__A_prime__cold__dg-slew1__s2"
    assert got["rf/tuned/cold"] == SB.run_folder_name("rf", "tuned", "A_prime", 2) == "rf__tuned__A_prime__cold__dg-slew1__s2"
    assert got["hgb/ref/cold"] == "hgb__ref__A_prime__cold__dg-slew1__s2"
    oracle = {r.key for r in B.ROWS if r.start_class == "oracle"}
    assert oracle == {"gru/ref/oracle", "gru/hpobest/oracle", "lstm/ref/oracle", "lstm/hpobest/oracle",
                      "tcn/oracle/oracle"}
    assert B.COMPARATORS == {"oracle": ("f0-rest", "lsq"), "cold": ("cold",)}
    with pytest.raises(ValueError):
        B.check_classes(["gru", "mlp"])
    assert B.check_classes(["hgb", "gru"]) == ["gru", "hgb"]


def test_recipe_counts(tmp_path):
    cdir = make_configs(tmp_path / "configs")
    got = {k: B.recipe_params(*k, cdir) for k in EXP}
    for k, (w, base, sm) in EXP.items():
        assert (got[k]["width"], got[k]["base"], got[k]["start_map"]) == (w, base, sm), k
    assert got[("lstm", "hpobest")]["n_params_stated"] is None              # null -> the formula at 110
    assert got[("gru", "hpobest")]["hpo_index"] == 3                          # the real GRU winner file
    cfg = yaml.safe_load((cdir / "lstm_hpo_best.yaml").read_text(encoding="utf-8"))
    cfg["n_params"] = 55_000
    (cdir / "lstm_hpo_best.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="formula"):
        B.recipe_params("lstm", "hpobest", cdir)


# ----------------------------------------------------------------------------------------------
# completeness and specs (before any metrics.json)
# ----------------------------------------------------------------------------------------------
def test_completeness_check_and_refusals_open_no_metrics(env, no_test_access):
    runs = env["runs"]
    shutil.rmtree(runs / "lstm__hpobest__B_prime__cold__dg-slew1__s1")
    (runs / "tcn__cold__C__cold__dg-slew1__s0" / "done.json").unlink()
    (runs / "rf__ref__A_prime__cold__dg-slew1__s2" / "done.json").write_text(json.dumps({"status": "failed"}))
    (runs / "hgb__tuned__C__cold__dg-slew1__s0" / "preds.npz").unlink()
    (env["configs"] / "lstm_hpo_best.yaml").unlink()          # the LSTM search's selection not made yet
    S = _script()
    touched = no_test_access()
    rc, out = _run(S, _args(env, "check"))
    assert rc == 1
    assert "gru: complete (36 folders)" in out and "ewma_tcn: complete (9 folders)" in out
    assert "lstm__hpobest__B_prime__cold__dg-slew1__s1: no folder" in out
    assert "lstm_hpo_best.yaml: missing" in out
    assert "tcn__cold__C__cold__dg-slew1__s0: not finished" in out
    assert "rf__ref__A_prime__cold__dg-slew1__s2: failed run" in out
    assert "hgb__tuned__C__cold__dg-slew1__s0: preds.npz missing" in out
    assert "specs of the complete classes ['gru', 'ewma_tcn']: ok" in out
    assert _run(S, _args(env, "check", "--only", "gru", "ewma_tcn"))[0] == 0
    for only in ([], ["--only", "lstm"], ["--only", "gru", "tcn"]):
        with pytest.raises(SystemExit, match="refused"):
            _run(S, _args(env, "read", *only))
    assert touched == []
    assert not (env["reports"] / "step17_baselines.json").exists()


def test_sfan_folder_and_samples_json_are_part_of_completeness(env):
    shutil.rmtree(env["runs"] / "sfan__v3d-v1__A_prime__oracle-f0rest__dg-slew1__s2")
    comp = B.completeness(env["runs"], ["gru"], env["configs"], tmp := env["reports"] / "none.json")
    assert comp["classes"]["gru"] == []
    assert comp["sfan"] == ["sfan__v3d-v1__A_prime__oracle-f0rest__dg-slew1__s2: no folder"]
    assert comp["files"] and str(tmp) in comp["files"][0]
    with pytest.raises(RuntimeError, match="refused"):
        B.read(env["runs"], ["gru"], None, env["configs"], log=lambda m: None)


def test_spec_refusals_open_no_metrics(env, no_test_access, tmp_path):
    runs = env["runs"]
    # a GRU folder trained at another width
    write_row(runs, B.ROW_BY_KEY["gru/ref/cold"], "A_prime", 1, hidden=64)
    # a tuned RF folder with other hyper-parameters than its siblings and the grid winner
    shutil.rmtree(runs / "rf__tuned__B_prime__cold__dg-slew1__s0")
    write_row(runs, B.ROW_BY_KEY["rf/tuned/cold"], "B_prime", 0, params={**RF_TUNED, "min_samples_leaf": 80})
    # an HGB folder whose done.json lacks its size
    p = runs / "hgb__ref__C__cold__dg-slew1__s2" / "done.json"
    d = json.loads(p.read_text())
    d.pop("serialized_bytes")
    p.write_text(json.dumps(d))
    # a samples-per-parameter file that disagrees on the TCN
    sj = json.loads((REPO_ROOT / "reports" / "step17_samples_per_param.json").read_text(encoding="utf-8"))
    for m in sj["models"]:
        if m["key"] == "tcn-raw-cold":
            m["params"] = 25_000
    bad_sj = tmp_path / "samples.json"
    bad_sj.write_text(json.dumps(sj))
    touched = no_test_access()
    spec = B.spec_checks(runs, None, env["configs"], bad_sj, env["grid"])
    text = "\n".join(spec["problems"])
    assert "gru__ref__A_prime__cold__dg-slew1__s1: config.yaml: hidden (width) 64 (expected 83)" in text
    assert "rf/tuned/cold: the tuned folders disagree" in text
    assert "rf/tuned/cold: hyper-parameters of ['rf__tuned__B_prime__cold__dg-slew1__s0'] differ from the grid winner" in text
    assert "hgb__ref__C__cold__dg-slew1__s2: done.json carries no leaves" in text
    assert "tcn/cold/cold: samples.json tcn-raw-cold has 25000 parameters, expected 25627" in text
    assert len(spec["problems"]) == 5
    with pytest.raises(RuntimeError, match="spec checks"):
        B.read(runs, ["gru"], None, env["configs"], bad_sj, env["grid"], log=lambda m: None)
    assert touched == []


def test_counts_reported_by_the_runs_must_match(env):
    write_row(env["runs"], B.ROW_BY_KEY["lstm/ref/oracle"], "C", 2, n_params=25_000)
    out = env["reports"] / "step17_baselines.json"
    with pytest.raises(RuntimeError, match="disagree with their rows"):
        B.read(env["runs"], ["lstm"], None, env["configs"], grid_json=env["grid"], log=lambda m: None)
    assert not out.exists()


# ----------------------------------------------------------------------------------------------
# the read, its verdicts and its render
# ----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def full(base, tmp_path_factory) -> dict[str, Any]:
    rep = tmp_path_factory.mktemp("bc17_full")
    e = {**base, "reports": rep}
    rc, out = _run(_script(), _args(e, "read"))
    assert rc == 0, out
    return {"env": e, "doc": json.loads((rep / "step17_baselines.json").read_text(encoding="utf-8")),
            "md": (rep / "step17_baselines.md").read_text(encoding="utf-8"), "log": out}


def test_full_read_schema_counts_and_samples(full):
    doc = full["doc"]
    assert doc["schema_version"] == 1 and doc["pending"] == [] and list(doc["classes"]) == list(B.CLASSES)
    assert set(doc) >= {"plan", "script", "folds", "seeds", "test_sessions", "keys", "verdict_keys", "comparators",
                        "rule", "decision", "train_rows", "samples_json", "caveats", "row_order", "sfan", "classes",
                        "reads", "pending"}
    assert doc["train_rows"]["C"]["rows"] == 1_149_194 and len(doc["caveats"]) == 2
    assert doc["reads"][0]["classes"] == list(B.CLASSES) and doc["reads"][0]["sfan"] == "first read"
    C = {k: v for c in doc["classes"].values() for k, v in c["folds"]["C"].items()}
    assert len(C) == 15
    g = C["gru/ref/oracle"]
    assert g["params"]["effective"] == 26_564 and g["params"]["start_map"] == 1_577
    assert round(g["samples_per_param"], 2) == 43.26                       # = step17_samples_per_param.json
    assert C["gru/ref/cold"]["params"]["effective"] == 24_987 and round(C["gru/ref/cold"]["samples_per_param"], 2) == 45.99
    assert C["lstm/ref/oracle"]["params"]["effective"] == 27_694
    assert C["lstm/hpobest/oracle"]["params"]["effective"] == 55_884 + 4_180
    assert (C["tcn/oracle/oracle"]["params"]["effective"], C["tcn/cold/cold"]["params"]["effective"]) == (25_951, 25_627)
    assert C["ewma_tcn/tpel/cold"]["params"]["effective"] == 7_924 and round(C["ewma_tcn/tpel/cold"]["samples_per_param"], 1) == 145.0
    rf = C["rf/ref/cold"]["params"]
    assert rf["unit"] == "leaves" and rf["per_seed"] == [400_000, 401_000, 402_000] and rf["mean"] == 401_000
    assert rf["serialized_bytes"]["mean"] == 50_000_010 and math.isclose(C["rf/ref/cold"]["samples_per_param"], 1_149_194 / 401_000)
    assert rf["hyperparameters"] == SB.REF_PARAMS["rf"]
    assert C["hgb/tuned/cold"]["params"]["hyperparameters"] == HGB_TUNED and C["hgb/tuned/cold"]["params"]["sd"] == 0.0
    assert doc["classes"]["rf"]["tree_params"]["rf/tuned/cold"]["grid_json"] == "grid.json"
    # values: pooled pm MSE = c², raw L∞ = c (constant offsets), per seed and per session
    assert [round(s["pooled_mse"], 6) for s in g["per_seed"]["test"]] == [0.81, 0.9025, 0.7225]
    assert [round(s["linf_max"], 6) for s in g["per_seed"]["test"]] == [0.9, 0.95, 0.85]
    assert set(g["per_session"]) == {"16", "20", "48", "53", "60"} and math.isclose(g["per_session"]["53"][0], 0.9, abs_tol=1e-5)   # preds.npz is float32
    assert g["test"]["n_seeds"] == 3 and round(g["test"]["pooled_mse"]["mean"], 6) == round((0.81 + 0.9025 + 0.7225) / 3, 6)
    Bp = doc["classes"]["tcn"]["folds"]["B_prime"]["tcn/cold/cold"]
    assert "test@0.25Hz" in Bp and len(Bp["per_seed"]["test@0.25Hz"]) == 3
    assert "test@0.25Hz" not in doc["classes"]["tcn"]["folds"]["C"]["tcn/cold/cold"]
    facts = doc["classes"]["tcn"]["folds"]["C"]["tcn/oracle/oracle"]["facts"][0]
    assert facts["receptive_field_steps"] == 8191 and facts["n_state"] == 0 and "splits" not in facts


def test_verdicts_constructed(full):
    doc = full["doc"]
    for fold in B.FOLDS:
        F = {k: v for c in doc["classes"].values() for k, v in c["folds"][fold].items()}

        def cls(key: str, comp: str, sig: str) -> str:
            return F[key]["verdicts"][comp][sig]["class"]

        for sig in ("pooled_mse", "linf_max", "t4_pooled_mse", "t4_linf_max"):
            assert cls("gru/ref/oracle", "f0-rest", sig) == P.WORSE
            assert cls("gru/ref/oracle", "lsq", sig) == P.BETTER
            assert cls("tcn/oracle/oracle", "f0-rest", sig) == P.WORSE
            assert cls("tcn/oracle/oracle", "lsq", sig) == P.SAME
            assert cls("ewma_tcn/tpel/cold", "cold", sig) == P.BETTER
            assert cls("rf/ref/cold", "cold", sig) == P.SAME
            assert cls("hgb/ref/cold", "cold", sig) == P.WORSE
            assert cls("lstm/ref/cold", "cold", sig) == P.WORSE
            assert cls("lstm/hpobest/oracle", "lsq", sig) == P.WORSE
        assert set(F["gru/ref/oracle"]["verdicts"]) == {"f0-rest", "lsq"}
        assert set(F["hgb/tuned/cold"]["verdicts"]) == {"cold"}
        v = F["gru/ref/oracle"]["verdicts"]["lsq"]["pooled_mse"]
        assert math.isclose(v["diff"], (0.81 + 0.9025 + 0.7225) / 3 - (1.0 + 1.21 + 0.81) / 3, abs_tol=1e-9)
        assert math.isclose(v["threshold"], max(v["arm_sd"], v["base_sd"])) and v["base_n"] == v["arm_n"] == 3
        h = F["hgb/ref/cold"]["verdicts"]["cold"]["linf_max"]
        assert h["arm_sd"] == 0.0 and math.isclose(h["threshold"], h["base_sd"])     # one model, three seeds
        # the SFAN side of every verdict is the stored SFAN summary
        lab = doc["sfan"]["labels"]["cold"]
        s = doc["sfan"]["folds"][fold]["rows"][lab]["test"]["pooled_mse"]
        c = F["rf/ref/cold"]["verdicts"]["cold"]["pooled_mse"]
        assert math.isclose(c["base_mean"], s["mean"], rel_tol=1e-12) and math.isclose(c["base_sd"], s["sd"], rel_tol=1e-9)


def test_verdict_rule_edges_and_na():
    seeds = lambda vals: [{k: v for k in B.KEYS} for v in vals]           # noqa: E731
    v = B._verdicts(seeds([1.0, float("nan"), 1.0]), {"cold": seeds([2.0, 2.0, 2.0])}, "cold")
    assert v["cold"]["pooled_mse"]["class"] == P.NA
    v = B._verdicts(seeds([None, 1.0, 1.0]), {"cold": seeds([2.0, 2.0, 2.0])}, "cold")    # null in the JSON form
    assert v["cold"]["linf_max"]["class"] == P.NA
    assert B.verdict_cell(v["cold"]["linf_max"]) == "n/a"
    # inside the larger sd -> indistinguishable; outside -> better / worse (the row's view: lower is better)
    v = B._verdicts(seeds([1.0, 1.2, 1.4]), {"f0-rest": seeds([1.1, 1.1, 1.1]), "lsq": seeds([3.0, 3.0, 3.0])},
                    "oracle")
    assert v["f0-rest"]["pooled_mse"]["class"] == P.SAME and v["lsq"]["pooled_mse"]["class"] == P.BETTER
    assert B.verdict_cell(v["lsq"]["pooled_mse"]).startswith("better (-1.80; > 0.16")
    assert B.verdict_cell(v["f0-rest"]["pooled_mse"]).startswith("indistinguishable (+0.10; ≤ 0.16")


def test_render_and_its_notes(full, tmp_path):
    md, doc = full["md"], full["doc"]
    assert md.startswith("# Step 17, plan §37.2: the baselines retrained under the protocol, against SFAN v3d")
    assert "Every model class is read." in md and "Pending" not in md
    for t in ("**Table B0.", "**Table B0b.", "**Table B1. Fold C", "**Table B2. Fold A'", "**Table B3. Fold B'",
              "**Table B4. B' at 0.25 Hz", "**Table B5. Retrained baselines against SFAN v3d", "**Table B5b.",
              "**Table B6.", "**Table B7."):
        assert md.count(t) == 1, t
    assert "26,564 (24,987 + 1,577)" in md and "60,064 (55,884 + 4,180)" in md and "401,000 leaves" in md
    assert "108 EWMA features of the 12 TPEL inputs" in md and "not the 14 φ channels" in md
    assert "best epoch at 0–3" in md and "C 3 / 2 / 0; A' 0 / 0 / 0; B' 0 / 0 / 0" in md
    assert "independent unit is the session" in md and "may differ from ours by a validation session" in md
    assert "fitted on every 10th of those rows" in md and "(equal to the winner in `grid.json`)" in md
    assert "| GRU (fixed recipe, §36.14 B), oracle start | SFAN f0-rest | worse (+0.17; > 0.07)" in md
    assert "| GRU (fixed recipe, §36.14 B), oracle start | SFAN lsq | better (-0.19; > 0.16)" in md
    assert "| random forest (fixed recipe, §37.2 D)ᵇ | SFAN cold | indistinguishable (" in md
    assert "| EWMA-TCN (step-1 recipe, §37.2 C)ᵃ | SFAN cold | better (" in md
    assert "dissertation" not in md                                # no borrowed / published row beside a retrain
    # render reproduces the read's markdown from the JSON alone (no run folder)
    e = {**full["env"], "reports": tmp_path}
    shutil.copy(full["env"]["reports"] / "step17_baselines.json", tmp_path / "step17_baselines.json")
    assert _run(_script(), ["render", "--reports-dir", str(tmp_path)])[0] == 0
    assert (tmp_path / "step17_baselines.md").read_text(encoding="utf-8") == md
    assert e["reports"] == tmp_path


def test_full_read_is_done_once(full):
    S = _script()
    e = full["env"]
    for argv in (_args(e, "read"), _args(e, "read", "--only", "gru"), _args(e, "read", "--only", "hgb", "lstm")):
        with pytest.raises(SystemExit, match="exists|already in the JSON"):
            _run(S, argv)
    assert json.loads((e["reports"] / "step17_baselines.json").read_text(encoding="utf-8")) == full["doc"]


# ----------------------------------------------------------------------------------------------
# staged reads (one read per model class)
# ----------------------------------------------------------------------------------------------
def test_staged_reads_refuse_rereads_and_equal_the_full_read(env, full):
    S = _script()
    runs, jp = env["runs"], env["reports"] / "step17_baselines.json"
    held = env["runs"].parent / "held"
    held.mkdir()
    for n in [n for n in (p.name for p in runs.iterdir()) if n.startswith(("lstm__", "rf__"))]:
        shutil.move(str(runs / n), str(held / n))          # the LSTM and RF runs "not finished yet"
    with pytest.raises(SystemExit, match="refused"):
        _run(S, _args(env, "read"))                         # a full read needs every class
    assert _run(S, _args(env, "read", "--only", "gru", "tcn"))[0] == 0
    doc = json.loads(jp.read_text(encoding="utf-8"))
    assert list(doc["classes"]) == ["gru", "tcn"] and doc["pending"] == ["lstm", "ewma_tcn", "rf", "hgb"]
    md = (env["reports"] / "step17_baselines.md").read_text(encoding="utf-8")
    assert "**Pending (not read yet): `lstm`, `ewma_tcn`, `rf`, `hgb`**" in md and "LSTM (fixed" not in md
    with pytest.raises(SystemExit, match="already in the JSON"):
        _run(S, _args(env, "read", "--only", "tcn", "ewma_tcn"))
    with pytest.raises(SystemExit, match="refused"):
        _run(S, _args(env, "read", "--only", "lstm"))
    assert json.loads(jp.read_text(encoding="utf-8")) == doc
    assert _run(S, _args(env, "read", "--only", "ewma_tcn", "hgb"))[0] == 0
    for n in held.iterdir():
        shutil.move(str(n), str(runs / n.name))
    rc, out = _run(S, _args(env, "read", "--only", "rf", "lstm"))
    assert rc == 0 and "SFAN rows: re-read, identical to the stored rows" in out
    staged = json.loads(jp.read_text(encoding="utf-8"))
    assert staged["pending"] == [] and [r["classes"] for r in staged["reads"]] == [["gru", "tcn"], ["ewma_tcn", "hgb"],
                                                                                   ["lstm", "rf"]]
    a, b = _strip_times(staged), _strip_times(full["doc"])
    assert a["classes"].keys() == b["classes"].keys()
    for c in B.CLASSES:                                    # the same rows as the one-shot read
        a["classes"][c].pop("runs_root"), b["classes"][c].pop("runs_root")
        assert a["classes"][c] == b["classes"][c], c
    assert a["sfan"] == b["sfan"]
    (env["reports"] / "step17_baselines.md").unlink()
    assert _run(S, ["render", "--reports-dir", str(env["reports"])])[0] == 0
    md = (env["reports"] / "step17_baselines.md").read_text(encoding="utf-8")
    assert "Every model class is read." in md and md.count("LSTM (tuned on validation, §37.2 A), oracle start") >= 4


def test_a_changed_sfan_folder_refuses_the_next_read(env):
    S = _script()
    assert _run(S, _args(env, "read", "--only", "gru"))[0] == 0
    jp = env["reports"] / "step17_baselines.json"
    before = jp.read_text(encoding="utf-8")
    name = B.sfan_folders("A_prime")["cold"][1]
    shutil.rmtree(env["runs"] / name)
    _folder(env["runs"], name, "A_prime", 2.2, {"variant": "v3d", "fold": "A_prime", "seed": 1, "init": "cold",
                                                 "n_params": 1_355}, {"spec": {}}, None, poison=False)
    with pytest.raises(SystemExit, match="SFAN comparison rows differ"):
        _run(S, _args(env, "read", "--only", "tcn"))
    assert jp.read_text(encoding="utf-8") == before


# ----------------------------------------------------------------------------------------------
# the SFAN rows (and the GRU / LSTM / TCN rows) are 16_gru_collect's
# ----------------------------------------------------------------------------------------------
def test_sfan_rows_equal_16_gru_collect(full, tmp_path):
    e, doc = full["env"], full["doc"]
    col = _load("_bc17_g16", "scripts/16_gru_collect.py")            # a separate instance of the step-16 script
    col.RUNS = e["runs"]
    with contextlib.redirect_stdout(io.StringIO()):
        ref = B.plain(col.collect(True))                               # --sfan-only: the step-16 SFAN rows
    for fold in B.FOLDS:
        for part in ("rows", "per_session", "facts"):
            assert doc["sfan"]["folds"][fold][part] == ref["folds"][fold][part], (fold, part)
    assert list(doc["sfan"]["labels"].values()) == [lab for lab, _ in col.SFAN_ROWS]
    # the step-16 / step-17 single-model reads on the same folders give the same model rows
    for argv, keys in ((["--arch", "gru"], {"oracle": "gru/ref/oracle", "cold": "gru/ref/cold"}),
                       (["--arch", "gru", "--gru-variant", "hpobest"], {"oracle": "gru/hpobest/oracle",
                                                                         "cold": "gru/hpobest/cold"}),
                       (["--arch", "lstm"], {"oracle": "lstm/ref/oracle", "cold": "lstm/ref/cold"}),
                       (["--arch", "tcn"], {"oracle": "tcn/oracle/oracle", "cold": "tcn/cold/cold"})):
        js = tmp_path / f"{'_'.join(argv)}.json"
        with contextlib.redirect_stdout(io.StringIO()):
            assert col.main(argv + ["--out-json", str(js), "--out-md", str(tmp_path / "x.md")]) == 0
        res = B.plain(json.loads(js.read_text(encoding="utf-8")))
        for fold in B.FOLDS:
            for label, row in res["folds"][fold]["rows"].items():
                if label.startswith("SFAN"):
                    assert row == doc["sfan"]["folds"][fold]["rows"][label]
                    continue
                key = keys[row["init"]]
                mine = doc["classes"][key.split("/")[0]]["folds"][fold][key]
                assert mine["runs"] == row["runs"] and mine["test"] == row["test"], (argv, fold, key)
                assert mine.get("test@0.25Hz") == row.get("test@0.25Hz")
                assert mine["per_session"] == res["folds"][fold]["per_session"][label]
    col.ARCH, col.GRU_VARIANT = "gru", "ref"


def test_poisoned_fields_are_never_used(full):
    """The EWMA-TCN's done.json summary and every model folder's per_profile.csv hold POISON: the read went through
    (no parse of either) and its numbers come from metrics.json / preds.npz."""
    e = full["env"]
    d = json.loads((e["runs"] / "ewma_tcn__tpel__C__cold__dg-slew1__s0" / "done.json").read_text(encoding="utf-8"))
    assert d["summary"] == POISON
    assert POISON in (e["runs"] / "rf__ref__C__cold__dg-slew1__s0" / "per_profile.csv").read_text(encoding="utf-8")
    row = full["doc"]["classes"]["ewma_tcn"]["folds"]["C"]["ewma_tcn/tpel/cold"]
    assert [round(s["linf_max"], 6) for s in row["per_seed"]["test"]] == [1.0, 1.05, 0.95]
    assert POISON not in json.dumps(full["doc"]) and POISON not in full["md"]
