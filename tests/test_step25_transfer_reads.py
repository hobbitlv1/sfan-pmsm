"""Step 25: ``scripts/25_transfer_reads.py``, the reads of the transfer study on the
headline-form twins. Made-up run folders and made-up arrays only: no run folder of the record, no RWTH or HUST file
(the folds, the meta data and the raw cycles of the dev stage are made-up stand-ins patched in; the cycle numbers 32,
34, 6, 15 appear only as labels of made-up arrays).

Covered: the names (twin tables, folder names equal to the record's name functions); ``check`` (a missing run, an
unfinished run, a failed run, a wrong variant and a wrong model config in a stored config; nothing opened); the dev
marker written before any metrics or prediction file is opened, the role hpo and cycles 32 / 34 never read in dev,
no metrics.json of a twin opened, a second dev read refused, an unfinished read reported; the selection rule of 38.3
on made-up numbers for every outcome; the out-of-fold numbers and the cv pool against a direct numpy computation;
``test`` refused without the dev record, its marker first, only the selected arm's fold-paper folders opened (the
others raise if opened), a null outcome opening no arm folder, a second test read refused; ``verdicts`` on the made-up
records (a better, a worse and an indistinguishable cell, a changed cell, the bold marks); the bold rule on the
submitted cells; ASCII-only outputs."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from thermal.data import external
from thermal.data.load import REPO_ROOT
from thermal.data.splits import Fold


def _load():
    name = "step25_transfer_reads_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "25_transfer_reads.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load()
S18, S20, BC = T.S18, T.S20, T.BC
TW = {k: T.twin_of(f"v3d-{k}") for k in ("rwth-A", "rwth-S1", "rwth-A2", "rwth-S3", "rwth-S1S3", "hust4", "hust10")}

# ------------------------------------------------------------------------------------------------
# the made-up world: folds, cycles, errors
# ------------------------------------------------------------------------------------------------
N = 60                                                       # samples per made-up cycle
CV_PIDS = list(range(1, 32)) + [33, 35]                      # 33 made-up cycle ids, none of them 32 or 34
CV_TEST = {f"cv{k}": tuple(sorted(CV_PIDS[k::5])) for k in range(5)}
FOLDS = {
    "rwth": {**{f"cv{k}": Fold(f"cv{k}", (40, 41), (36 + k,), (32, 34), CV_TEST[f"cv{k}"]) for k in range(5)},
             "paper": Fold("paper", (40, 41), (25,), (), (32, 34))},
    "hust": {"released": Fold("released", (1, 2), (13,), (14,), (6, 15))},
}
SETPOINTS = (20, 25, 30, 35, 40)
TARGETS = {TW["rwth-A"]: ("rotor", "stator"), TW["rwth-S1"]: ("rotor", "stator"), TW["rwth-A2"]: ("rotor", "stator"),
           TW["rwth-S3"]: ("rotor", "stator"), TW["rwth-S1S3"]: ("rotor", "stator"),
           TW["hust4"]: tuple(external.HUST4), TW["hust10"]: tuple(external.HUST10)}
#: the error level of each twin: S1S3 and S3 well below S1 (both pass 38.3, S1S3 lower), A2 a tie with A
BASE = {TW["rwth-A"]: 1.5, TW["rwth-S1"]: 1.4, TW["rwth-A2"]: 1.48, TW["rwth-S3"]: 0.6, TW["rwth-S1S3"]: 0.5,
        TW["hust4"]: 1.5, TW["hust10"]: 3.0}
INIT_OFF = {"oracle": 0.0, "cold": 0.4, "oracle-pm": 0.2}


def _y(pid: int, n_out: int) -> np.ndarray:
    t = np.arange(N, dtype=np.float64)
    rot = 40.0 + pid + 2.0 * np.sin(t / 7.0)
    return np.stack([rot - 3.0 * j for j in range(n_out)], axis=1).astype(np.float32)


def _pair(level: float, seed: int, pid: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """A made-up (y, yhat) pair: a constant positive error per cycle and output."""
    y = _y(pid, n_out)
    e = np.array([level + 0.1 * seed + 0.01 * (pid % 3) + 0.2 * j for j in range(n_out)])
    return y, (y.astype(np.float64) + e[None, :]).astype(np.float32)


def _sfan_pair(variant: str, init: str, seed: int, pid: int):
    return _pair(BASE[variant] + INIT_OFF[init], seed, pid, len(TARGETS[variant]))


def _gru_pair(recipe: str, seed: int, pid: int):
    y = _y(pid, 2)
    e = np.array([(1.2 if recipe == "ref" else 1.25) + 0.05 * seed + 0.03 * (pid % 4) + 0.2 * j for j in range(2)])
    return y, (y.astype(np.float64) + e[None, :]).astype(np.float32)


def _save_preds(path: Path, splits: dict, targets, pair) -> None:
    arrays = {"targets": np.array(list(targets))}
    for split, pids in splits.items():
        for p in pids:
            y, yh = pair(p)
            arrays[f"{split}/p{p:03d}/y"] = y
            arrays[f"{split}/p{p:03d}/yhat"] = yh
    np.savez(path, **arrays)


def _splits(ds: str, fold: str) -> dict:
    f = FOLDS[ds][fold]
    return {"test": f.test, "val": f.val, **({"hpo": f.hpo} if f.hpo else {})}


def build_twin_runs(root: Path) -> None:
    cfgs = {tw: T.resolved_model_config(tw) for tw in TARGETS}
    for r in T.twin_runs():
        d = root / r["dataset"]
        for name, tag in zip(r["folders"], r["tags"]):
            f = d / name
            f.mkdir(parents=True)
            cfg = {"spec": {"variant": r["twin"], "dataset": r["dataset"], "fold": r["fold"], "seed": r["seed"]},
                   "model_config": cfgs[r["twin"]], "fold": r["fold"], "seed": r["seed"], "eval_init": tag}
            (f / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            (f / "metrics.json").write_text("NOT JSON: a metrics file of a twin is never opened", encoding="utf-8")
            (f / "per_profile.csv").write_text("", encoding="utf-8")
            _save_preds(f / "preds.npz", _splits(r["dataset"], r["fold"]), TARGETS[r["twin"]],
                        lambda p, tw=r["twin"], tag=tag, s=r["seed"]: _sfan_pair(tw, tag, s, p))
        prim = d / r["folders"][0]
        (prim / "done.json").write_text(json.dumps({"primary": prim.name, "folders": r["folders"]}), encoding="utf-8")
        (prim / "model.pt").write_bytes(b"")


def build_gru_runs(root: Path) -> None:
    for recipe, fold, seed in S20.matrix_runs():
        name = S20.gru_run_name(recipe, fold, seed)
        d = root / name
        d.mkdir(parents=True)
        with S20.cv_transfer_set(fold):
            spec, cfg = S20.build_spec(recipe, fold, seed, "cpu", 2)
            conf = S20.resolved_config(spec, cfg, "made-up")
        (d / "config.yaml").write_text(yaml.safe_dump(conf, sort_keys=False), encoding="utf-8")
        (d / "metrics.json").write_text(json.dumps({"transfer": S20.cv_tag(fold), "fold": fold, "device": "cpu",
                                                    "splits": {"test": {}, "val": {}}, "epochs_run": 10,
                                                    "best_epoch": 5}), encoding="utf-8")
        (d / S20.STEP20_RECORD).write_text(json.dumps({"smoke": False, "post_check": "passed",
                                                       "device_record": {"device_id": "cpu: made-up"}}),
                                           encoding="utf-8")
        f = FOLDS["rwth"][fold]
        _save_preds(d / "preds.npz", {"test": f.test, "val": f.val}, ("rotor", "stator"),
                    lambda p, r=recipe, s=seed: _gru_pair(r, s, p))
        (d / "done.json").write_text(json.dumps({"primary": name}), encoding="utf-8")


#: designed stored baseline rows (37.5): against the twin of v3d-rwth-A under lsq (MAE 1.615 +- 0.082, L-inf 1.62)
DESIGNED = {"rwthA/gru/ref/oracle": {"rotor_mae": [1.0, 1.0, 1.0], "rotor_linf": [1.62, 1.62, 1.62]},     # better / tie
            "rwthA/lstm/ref/oracle": {"rotor_mae": [1.615, 1.615, 1.615], "rotor_linf": [9.0, 9.0, 9.0]}}  # tie / worse


def build_baselines(path: Path) -> None:
    doc = {"datasets": {}}
    for ds in BC.TRANSFER_DATASETS:
        classes: dict = {}
        for r in BC.transfer_rows(ds):
            vals = {k: DESIGNED.get(r.key, {}).get(k, [9.0, 9.0, 9.0]) for k in BC.TRANSFER_KEYS[ds]}
            row = {"key": r.key, "class": r.cls, "start_class": r.start_class, "label": r.label,
                   "params": {"effective": 1000},
                   "test": {k: {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v))} for k, v in vals.items()},
                   "verdicts": {k: {"class": "worse"} for k in BC.TRANSFER_PRIMARY[ds] + BC.TRANSFER_SECONDARY[ds]}}
            classes.setdefault(r.cls, {"rows": {}})["rows"][r.key] = row
        doc["datasets"][ds] = {"classes": classes}
    path.write_text(json.dumps(doc), encoding="utf-8")


def build_step12(path: Path) -> None:
    nan = float("nan")
    lptn = {"model": "shipped 3rd-order LPTN (scored here)", "variant": "paper", "init": "oracle", "seeds": [0],
            "targets": ["rotor", "active_wind", "stator"],
            "nodes": {n: {"mse": {"mean": m, "std": nan, "n": 1, "values": [m]},
                          "linf": {"mean": w, "std": nan, "n": 1, "values": [w]}}
                      for n, m, w in (("rotor", 5.95, 7.32), ("active_wind", 5.93, 8.79), ("stator", 6.94, 8.24))}}
    doc = {"hust_released": {"rows": [lptn]},
           "analyses": {"verdicts_rwth_paper": [{"variant": "v3d-rwth-A", "init": "oracle", "verdicts": {
               "TNN-VN mean": {"mae": "indistinguishable", "rmse": "better", "linf": "better"}}}],
               "verdicts_hust_released": []}}
    path.write_text(json.dumps(doc), encoding="utf-8")


def fake_reference(test_ids):
    """The made-up raw cycles of ``20_rwth_oof.rwth_reference`` (rotor = the made-up label of the runs)."""
    prof = {}
    for p in test_ids:
        t = np.arange(N, dtype=np.float64)
        raw = np.zeros((N, 7))
        raw[:, 0], raw[:, 1] = 100.0 * np.sin(t / 5.0 + p), 1000.0 * np.cos(t / 9.0 + p)
        raw[:, 3] = 20.0 + 5.0 * (p % 5) + 0.1 * np.sin(t)
        raw[:, 4] = raw[:, 3]
        raw[:, 5] = _y(p, 1)[:, 0].astype(np.float64)
        raw[:, 6] = raw[:, 5] - 3.0
        prof[int(p)] = raw
    return {"columns": list(S20.RWTH_COLUMNS), "ts_s": 1.0, "profiles": prof,
            "setpoint": {int(p): SETPOINTS[p % 5] for p in test_ids}}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("world")
    runs, gru = base / "runs", base / "gru"
    build_twin_runs(runs)
    build_gru_runs(gru)
    return {"runs": runs, "gru": gru}


@pytest.fixture()
def data(monkeypatch):
    """The made-up stand-ins of the RWTH cache (folds, meta, raw cycles) and of the learned constants."""
    monkeypatch.setattr(external, "load_folds", lambda name, processed_dir=None: FOLDS[name])
    monkeypatch.setattr(external, "load_meta", lambda name, processed_dir=None: {
        "ts_s": 1.0, "profiles": {str(p): {"setpoint_c": SETPOINTS[p % 5]} for p in range(0, 60)}})
    monkeypatch.setattr(S20, "rwth_reference", fake_reference)
    monkeypatch.setattr(S18, "learned_constants", lambda d: {"tau_inn_s": 200.0, "gain_at_phi0": 0.85})
    monkeypatch.setattr(T, "data_problems", lambda: [])


def reports_dir(tmp_path: Path) -> Path:
    rep = tmp_path / "reports"
    rep.mkdir()
    build_baselines(rep / "step17_transfer_baselines.json")
    build_step12(rep / "step12_tables.json")
    return rep


def args(world, rep: Path) -> list[str]:
    return ["--runs-root", str(world["runs"]), "--reports-dir", str(rep), "--gru-root", str(world["gru"])]


class Spy:
    """Records every preds.npz opened and every array key read; asserts that the marker exists when a prediction
    or metrics file under the run roots is opened, and raises for a folder that must never be opened."""

    def __init__(self, monkeypatch, roots, marker: Path, forbid=()):
        self.opened, self.keys, self.metrics = [], [], []
        roots = [Path(r) for r in roots]
        under = lambda p: any(r in Path(p).parents for r in roots)  # noqa: E731
        real_load, real_get, real_read = np.load, np.lib.npyio.NpzFile.__getitem__, Path.read_text

        def load(file, *a, **k):
            p = Path(file)
            if under(p):
                for f in forbid:
                    if f in p.as_posix():
                        raise AssertionError(f"a forbidden folder was opened: {p}")
                assert marker.exists(), f"{p} was opened before the read marker"
                self.opened.append(p)
            return real_load(file, *a, **k)

        def getitem(z, key):
            self.keys.append(str(key))
            return real_get(z, key)

        def read_text(path, *a, **k):
            if path.name == "metrics.json" and under(path):
                assert marker.exists(), f"{path} was opened before the read marker"
                self.metrics.append(path)
            return real_read(path, *a, **k)

        monkeypatch.setattr(np, "load", load)
        monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", getitem)
        monkeypatch.setattr(Path, "read_text", read_text)


def _ascii_files(rep: Path) -> None:
    for f in rep.glob("step25_transfer_*"):
        assert all(b < 128 for b in f.read_bytes()), f"{f.name} is not ASCII"


# ------------------------------------------------------------------------------------------------
# names
# ------------------------------------------------------------------------------------------------
def test_names_and_tables():
    assert T.TWIN_ARMS == {TW["rwth-A2"]: TW["rwth-A"], TW["rwth-S3"]: TW["rwth-S1"], TW["rwth-S1S3"]: TW["rwth-S1"]}
    assert T.TWIN_CLASS == {TW["rwth-A2"]: "A", TW["rwth-S3"]: "S", TW["rwth-S1S3"]: "S"}
    assert T.TWIN_A == "v3d-rpos-rwth-A" and T.INITS == ("oracle", "cold", "oracle-pm")
    runs = T.twin_runs()
    assert len(runs) == 96 and len({f for r in runs for f in r["folders"]}) == 288
    for v in (TW["rwth-S1S3"], TW["rwth-A"]):
        for fold in ("paper", "cv3"):
            for init in ("oracle", "cold"):
                assert T.folder_name(v, fold, init, 2) == S18.run_dir(Path("x"), v, fold, init, 2).name
    with T.step20_twin():
        assert S20.sfan_run_name("cv1", 0) == T.folder_name(TW["rwth-A"], "cv1", "oracle", 0)
    assert S20.SFAN_VARIANT == "v3d-rwth-A" and S18.ARMS["v3d-rwth-S1S3"] == "v3d-rwth-S1"     # restored


def test_ascii_helpers():
    assert T.to_ascii("1.55 \u00b1 0.19 K\u00b2, L\u221e, 20 \u00b0C, \u00a738.3 \u2014 x") == \
        "1.55 +- 0.19 K^2, Linf, 20 degC, section 38.3 - x"
    assert T.to_ascii("a\u4e2db") == "a\\u4e2db"
    assert T.json_text({"k\u00b1": [1.0, float("nan"), "\u221e"]}).isascii()


# ------------------------------------------------------------------------------------------------
# check
# ------------------------------------------------------------------------------------------------
def test_check_passes_and_opens_nothing(world, tmp_path, monkeypatch, capsys):
    rep = reports_dir(tmp_path)
    spy = Spy(monkeypatch, [world["runs"], world["gru"]], rep / "never.json")
    assert T.main(["check", *args(world, rep)]) == 0
    assert spy.opened == [] and spy.metrics == []
    assert "pass: 96 twin runs" in capsys.readouterr().out


def test_check_names_every_failure(world, tmp_path, monkeypatch, capsys):
    runs = tmp_path / "runs"
    shutil.copytree(world["runs"], runs)
    rw = runs / "rwth"
    gone = T.folder_name(TW["rwth-S3"], "cv2", "oracle", 1)
    shutil.rmtree(rw / gone)
    unfinished = T.folder_name(TW["rwth-A"], "cv0", "oracle", 0)
    (rw / unfinished / "done.json").unlink()
    failed = T.folder_name(TW["rwth-S1"], "paper", "oracle", 2)
    (rw / failed / "done.json").write_text(json.dumps({"status": "failed", "error": "made-up"}), encoding="utf-8")
    wrong = rw / T.folder_name(TW["rwth-A2"], "cv4", "cold", 0) / "config.yaml"
    c = yaml.safe_load(wrong.read_text(encoding="utf-8"))
    c["spec"]["variant"] = "v3d-rwth-A2"
    wrong.write_text(yaml.safe_dump(c), encoding="utf-8")
    key = runs / "hust" / T.folder_name(TW["hust4"], "released", "oracle-pm", 1) / "config.yaml"
    c = yaml.safe_load(key.read_text(encoding="utf-8"))
    c["model_config"][T.KEY] = False
    key.write_text(yaml.safe_dump(c), encoding="utf-8")
    rep = reports_dir(tmp_path)
    spy = Spy(monkeypatch, [runs], rep / "never.json")
    assert T.main(["check", "--runs-root", str(runs), "--reports-dir", str(rep)]) == 1
    out = capsys.readouterr().out
    assert f"{gone}: missing" in out
    assert f"{unfinished}: not finished (no done.json)" in out
    assert f"{failed}: FAILED" in out
    assert "spec.variant 'v3d-rwth-A2' (expected 'v3d-rpos-rwth-A2')" in out
    assert "model_config differs from the resolved config of v3d-hust4" in out
    assert spy.opened == [] and spy.metrics == []


def test_check_refuses_the_step12_runs_root(tmp_path, monkeypatch, capsys):
    s12 = tmp_path / "made_up_step12"                       # stands for reports/runs/step12 (never touched here)
    monkeypatch.setattr(T.S25, "STEP12_RUNS_ROOT", s12)
    monkeypatch.setattr(T, "STEP12_RUNS_ROOT", s12)
    rep = reports_dir(tmp_path)
    assert T.main(["check", "--runs-root", str(s12 / "rwth"), "--reports-dir", str(rep)]) == 1
    assert T.main(["check", "--runs-root", str(tmp_path / "x"), "--reports-dir", str(rep), "--gru-root",
                   str(s12)]) == 1
    out = capsys.readouterr().out
    assert "step-12 runs root" in out and "GRU runs root" in out


# ------------------------------------------------------------------------------------------------
# the selection rule on the twins (made-up numbers)
# ------------------------------------------------------------------------------------------------
def _row(mse, mse_sd=0.1, linf=5.0, linf_sd=0.5, stator=1.0, stator_sd=0.1, n=15):
    ms = lambda m, s: {"mean": m, "sd": s, "n": n, "n_failed": 0, "values": []}  # noqa: E731
    return {"mse": ms(mse, mse_sd), "mae": ms(1.0, 0.1), "linf": ms(linf, linf_sd), "bias": ms(0.0, 0.1),
            "stator_mae": ms(stator, stator_sd), "stator_bias": ms(0.0, 0.1)}


def _cv(a2, s3, s1s3):
    return {TW["rwth-A"]: {"oracle": _row(2.97, 0.91)}, TW["rwth-S1"]: {"oracle": _row(2.31, 0.47)},
            TW["rwth-A2"]: {"oracle": a2}, TW["rwth-S3"]: {"oracle": s3}, TW["rwth-S1S3"]: {"oracle": s1s3}}


SEL_CASES = {
    "A2 selected": (_cv(_row(1.0, 0.3), _row(2.3, 0.4), _row(2.3, 0.4)), [TW["rwth-A2"]]),
    "A2 tie to the base": (_cv(_row(2.39, 0.69), _row(2.3, 0.4), _row(2.3, 0.4)), []),
    "S3 only": (_cv(_row(2.9, 0.5), _row(0.89, 0.31), _row(2.2, 0.4)), [TW["rwth-S3"]]),
    "S1S3 only": (_cv(_row(2.9, 0.5), _row(2.2, 0.4), _row(0.88, 0.40)), [TW["rwth-S1S3"]]),
    "both pass, S1S3 lower": (_cv(_row(2.9, 0.5), _row(0.89, 0.31), _row(0.88, 0.40)), [TW["rwth-S1S3"]]),
    "both pass, S3 lower": (_cv(_row(2.9, 0.5), _row(0.70, 0.31), _row(0.88, 0.40)), [TW["rwth-S3"]]),
    "S arm with a worse stator": (_cv(_row(2.9, 0.5), _row(0.89, 0.31, stator=1.5), _row(2.3, 0.4)), []),
    "A2 and S1S3": (_cv(_row(1.0, 0.3), _row(2.3, 0.4), _row(0.88, 0.40)), [TW["rwth-A2"], TW["rwth-S1S3"]]),
    "null outcome": (_cv(_row(2.9, 0.9), _row(2.2, 0.5), _row(2.1, 0.5)), []),
}


@pytest.mark.parametrize("case", sorted(SEL_CASES))
def test_selection_rule_on_the_twins(case):
    cv, want = SEL_CASES[case]
    sel = T.select_twins(cv)
    assert sel["selected"] == sorted(want) and sel["null_outcome"] == (not want)
    assert set(sel["arms"]) == set(T.TWIN_ARMS) and all(r["base"] == T.TWIN_ARMS[a] for a, r in sel["arms"].items())
    if case.startswith("both pass"):
        other = TW["rwth-S3"] if want == [TW["rwth-S1S3"]] else TW["rwth-S1S3"]
        assert sel["arms"][other]["status"].startswith("passes_not_read")
    if case == "A2 tie to the base":
        assert sel["arms"][TW["rwth-A2"]]["status"] == "not_better"
        assert sel["arms"][TW["rwth-A2"]]["mse"]["class"] == "indistinguishable"
    assert S18.ARMS == {"v3d-rwth-A2": "v3d-rwth-A", "v3d-rwth-S3": "v3d-rwth-S1", "v3d-rwth-S1S3": "v3d-rwth-S1"}


# ------------------------------------------------------------------------------------------------
# dev, test, verdicts on the made-up world
# ------------------------------------------------------------------------------------------------
def _pooled_mae_mse(variant, init, seed, pids, recipe=None):
    e = []
    for p in pids:
        y, yh = _gru_pair(recipe, seed, p) if recipe else _sfan_pair(variant, init, seed, p)
        e.append(yh[:, 0].astype(np.float64) - y[:, 0].astype(np.float64))
    e = np.concatenate(e)
    return float(np.mean(np.abs(e))), float(np.mean(e * e)), float(np.max(np.abs(e)))


def test_dev_test_verdicts_end_to_end(world, tmp_path, monkeypatch, data, capsys):
    rep = reports_dir(tmp_path)
    a = args(world, rep)
    mk_dev = rep / T.MARKERS["dev"]
    spy = Spy(monkeypatch, [world["runs"], world["gru"]], mk_dev)
    assert T.main(["test", *a]) == 1                                        # no dev record yet
    assert "the test stage waits for it" in capsys.readouterr().out
    assert not (rep / T.MARKERS["test"]).exists()

    assert T.main(["dev", *a]) == 0
    capsys.readouterr()
    assert spy.opened, "the dev stage read nothing"
    bad = [k for k in spy.keys if k.startswith("hpo/") or "/p032/" in k or "/p034/" in k]
    assert bad == [], f"the dev stage read keys of the role hpo or of cycles 32 / 34: {bad[:5]}"
    assert all(world["gru"] in m.parents for m in spy.metrics)              # no metrics.json of a twin opened
    paper_reads = [p for p in spy.opened if "__paper__" in p.name or "__paper__" in p.parent.name]
    assert paper_reads and all(k.startswith(("val/", "test/", "targets")) for k in spy.keys)
    dev = json.loads((rep / "step25_transfer_dev.json").read_text(encoding="utf-8"))
    assert dev["selected_arms"] == [TW["rwth-S1S3"]] and not dev["null_outcome"]
    assert dev["selection"]["arms"][TW["rwth-A2"]]["status"] == "not_better"
    assert dev["selection"]["arms"][TW["rwth-S3"]]["status"].startswith("passes_not_read")

    # the cv pool of 38.3 against numpy (the twin S1S3, lsq: rotor MSE per fold-seed run, mean +- sd over 15)
    mses = [_pooled_mae_mse(TW["rwth-S1S3"], "oracle", s, CV_TEST[f])[1] for f in S18.CV_FOLDS for s in (0, 1, 2)]
    got = dev["step18_dev"]["cv"][TW["rwth-S1S3"]]["oracle"]["mse"]
    assert got["n"] == 15 and abs(got["mean"] - np.mean(mses)) < 1e-9 and abs(got["sd"] - np.std(mses)) < 1e-9

    # the out-of-fold numbers of step 20 against numpy (33 cycles, each from the fold model that held it out)
    an = dev["step20_oof"]["analysis"]
    rows = {"sfan": None, "gru-ref": "ref", "gru-hpobest": "hpobest"}
    per_cycle_mae = {}
    for row, recipe in rows.items():
        mae = []
        for s in (0, 1, 2):
            m, _, w = _pooled_mae_mse(TW["rwth-A"], "oracle", s, CV_PIDS, recipe)
            mae.append(m)
            assert abs(an["signal1"][row]["per_seed"][str(s)]["mae"] - m) < 1e-9
            assert abs(an["signal1"][row]["per_seed"][str(s)]["worst"] - w) < 1e-6
        assert abs(an["signal1"][row]["mae"]["mean"] - np.mean(mae)) < 1e-9
        assert abs(an["signal1"][row]["mae"]["sd"] - np.std(mae)) < 1e-9
        per_cycle_mae[row] = np.array([np.mean([_pooled_mae_mse(TW["rwth-A"], "oracle", s, [p], recipe)[0]
                                                for s in (0, 1, 2)]) for p in sorted(CV_PIDS)])
    for row in ("gru-ref", "gru-hpobest"):
        d = per_cycle_mae[row] - per_cycle_mae["sfan"]
        assert abs(an["signal2"][row]["mean"] - d.mean()) < 1e-9
        assert an["signal2"][row]["n_gru_lower"] == int((d < 0).sum())
    assert "SFAN v3d-rpos-rwth-A (stored, lsq)" in (rep / "step25_transfer_dev.md").read_text(encoding="utf-8")
    assert S20.SFAN_VARIANT == "v3d-rwth-A" and S20.ROW_LABEL["sfan"] == "SFAN v3d-rwth-A (stored, lsq)"

    # a second dev read is refused, and so is a read after an unfinished one
    assert T.main(["dev", *a]) == 1
    assert "dev read marker" in capsys.readouterr().out

    # test: the marker before the first prediction file; the selected arm S1S3 is read, A2 and S3 are not
    mk_test = rep / T.MARKERS["test"]
    forbid = [f"sfan__{TW['rwth-A2']}__paper__", f"sfan__{TW['rwth-S3']}__paper__"]
    monkeypatch.undo()
    _redo_data(monkeypatch)
    spy = Spy(monkeypatch, [world["runs"], world["gru"]], mk_test, forbid)
    assert T.main(["test", *a]) == 0
    capsys.readouterr()
    rec = json.loads((rep / "step25_transfer_test.json").read_text(encoding="utf-8"))
    assert rec["selected_arms"] == [TW["rwth-S1S3"]]
    assert any(f"sfan__{TW['rwth-S1S3']}__paper__" in p.as_posix() for p in spy.opened)
    row = next(r for r in rec["step12"]["rwth_paper"]["rows"] if r["variant"] == TW["rwth-A"] and r["init"] == "oracle")
    want = [_pooled_mae_mse(TW["rwth-A"], "oracle", s, [32, 34]) for s in (0, 1, 2)]
    assert abs(row["rotor"]["mae"]["mean"] - np.mean([w[0] for w in want])) < 1e-9
    assert abs(row["rotor"]["linf"]["std"] - np.std([w[2] for w in want])) < 1e-6
    assert {r["init"] for r in rec["step12"]["rwth_paper"]["rows"]} == {"oracle", "cold", "oracle-pm"}
    arm = rec["step18_test"]["arms"][TW["rwth-S1S3"]]
    assert arm["base"] == TW["rwth-S1"] and set(arm["rows"]) == {f"{v}/{i}" for v in (TW["rwth-S1S3"], TW["rwth-S1"])
                                                                for i in ("oracle", "cold")}
    assert rec["ten_output"]["variant"] == TW["hust10"] and rec["ten_output"]["n_nodes"] == 10
    assert T.main(["test", *a]) == 1                                         # once
    assert "test read marker" in capsys.readouterr().out

    # verdicts: no file of a run is opened
    monkeypatch.undo()
    spy = Spy(monkeypatch, [world["runs"], world["gru"]], rep / "never.json")
    assert T.main(["verdicts", *a]) == 0
    capsys.readouterr()
    assert spy.opened == [] and spy.metrics == []
    v = json.loads((rep / "step25_transfer_verdicts.json").read_text(encoding="utf-8"))
    blk = next(b for b in v["tab_transferretrained"] if b["block"] == "rwthA" and b["start_class"] == "oracle")
    cells = {c["cell"].split(" | ")[2]: c for c in blk["columns"]}
    assert cells["GRU, fixed recipe"]["new"] == "better / tie" and cells["GRU, fixed recipe"]["same"]
    assert cells["LSTM, fixed recipe"]["new"] == "tie / worse" and cells["LSTM, fixed recipe"]["same"]
    assert cells["GRU, Paderborn-tuned"]["new"] == "worse / worse" and not cells["GRU, Paderborn-tuned"]["same"]
    assert cells["GRU, Paderborn-tuned"]["record_signed"] == "worse / worse"
    assert any("rwthA | oracle | GRU, Paderborn-tuned" in c for c in v["changed"])
    sf = next(c for c in v["tab_transfer"]["cells"] if c["cell"] == "RWTH | SFAN v3d, sensor-free | mean error")
    assert sf["new"] == T.fmt_ms(np.mean([w[0] for w in want]), np.std([w[0] for w in want]))
    assert v["tab_transfer"]["bold"]["RWTH | mean_error"]["new"] == T.SUBMITTED_ARM_LABEL
    s33 = next(x for x in v["section33"] if x["row"] == f"{TW['rwth-A']} / oracle" and x["against"] == "TNN-VN mean"
               and x["metric"] == "mae")
    assert s33["new"] == "indistinguishable" and s33["record_signed"] == "indistinguishable" and s33["same"]
    inn = next(b for b in v["tab_transferretrained"] if b["block"] == "rwthS1" and b["start_class"] == "oracle")
    assert inn["arms"] and inn["arms"][0]["arm"] == TW["rwth-S1S3"]
    assert inn["arms"][0]["cells"][2]["submitted"] == "better / tie"
    sel = next(c for c in v["level_anchoring"]["cells"] if c["cell"] == "selection | selected arms")
    assert sel["new"] == TW["rwth-S1S3"] and sel["same"]
    md = (rep / "step25_transfer_verdicts.md").read_text(encoding="utf-8")
    assert all(ln.count("|") in (5, 7) for ln in md.splitlines() if ln.startswith("|")), "a broken Markdown table"
    _ascii_files(rep)


def _redo_data(monkeypatch):
    monkeypatch.setattr(external, "load_folds", lambda name, processed_dir=None: FOLDS[name])
    monkeypatch.setattr(T, "data_problems", lambda: [])


def _made_up_dev_record(rep: Path, selected: list[str]) -> None:
    arms = {a: {"base": b, "status": ("passes" if a in selected else "not_better")} for a, b in T.TWIN_ARMS.items()}
    sel = {"arms": arms, "selected": sorted(selected), "null_outcome": not selected}
    doc = {"selection": sel, "selected_arms": sorted(selected), "null_outcome": not selected,
           "step18_dev": {"selection": sel}}
    (rep / "step25_transfer_dev.json").write_text(json.dumps(doc), encoding="utf-8")
    (rep / "step25_transfer_dev.md").write_text("made-up\n", encoding="utf-8")
    (rep / T.MARKERS["dev"]).write_text("{}", encoding="utf-8")


@pytest.mark.parametrize("selected", [[TW["rwth-S3"]], []], ids=["S3 selected", "null outcome"])
def test_test_opens_only_the_selected_arm(world, tmp_path, monkeypatch, data, capsys, selected):
    rep = reports_dir(tmp_path)
    _made_up_dev_record(rep, selected)
    forbid = [f"sfan__{arm}__paper__" for arm in T.TWIN_ARMS if arm not in selected]
    spy = Spy(monkeypatch, [world["runs"]], rep / T.MARKERS["test"], forbid)
    assert T.main(["test", *args(world, rep)]) == 0
    capsys.readouterr()
    rec = json.loads((rep / "step25_transfer_test.json").read_text(encoding="utf-8"))
    assert rec["selected_arms"] == selected
    opened_arms = {a for a in T.TWIN_ARMS if any(f"sfan__{a}__paper__" in p.as_posix() for p in spy.opened)}
    assert opened_arms == set(selected)
    if not selected:
        assert rec["step18_test"] is None
        assert "Null outcome" in (rep / "step25_transfer_test.md").read_text(encoding="utf-8")
    assert all("hust" in p.parts or "rwth" in p.parts for p in spy.opened)
    _ascii_files(rep)


def test_unfinished_read_is_reported_and_never_resumed(world, tmp_path, data, capsys):
    rep = reports_dir(tmp_path)
    (rep / T.MARKERS["dev"]).write_text("{}", encoding="utf-8")               # a marker without a record
    assert T.main(["dev", *args(world, rep)]) == 1
    out = capsys.readouterr().out
    assert "UNFINISHED" in out and not (rep / "step25_transfer_dev.json").exists()
    assert T.main(["test", *args(world, rep)]) == 1                            # no dev record: refused
    assert "waits for it" in capsys.readouterr().out and not (rep / T.MARKERS["test"]).exists()


def test_create_marker_never_replaces(tmp_path):
    p = tmp_path / "m.read.json"
    T.create_marker(p, {"a": 1})
    with pytest.raises(T.MarkerExists):
        T.create_marker(p, {"a": 2})
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": 1} and [f.name for f in tmp_path.iterdir()] == [p.name]


# ------------------------------------------------------------------------------------------------
# the bold rule and the verdict words on the submitted cells
# ------------------------------------------------------------------------------------------------
def test_bold_rule_reproduces_the_submitted_marks():
    # tab:transfer, RWTH block, mean error and worst case (the submitted cells)
    rw = [(lab, *T.SUBMITTED_TRANSFER[("RWTH", lab)]) for _, lab in T.SUBMITTED_TRANSFER if _ == "RWTH"]
    assert T.bold_of([(r[0], r[1], r[2]) for r in rw]) == T.SUBMITTED_TRANSFER_BOLD[("RWTH", "mean_error")]
    assert T.bold_of([(r[0], r[3], r[4]) for r in rw]) == T.SUBMITTED_TRANSFER_BOLD[("RWTH", "worst_case")]
    hu = [(lab, *T.SUBMITTED_TRANSFER[("HUST", lab)]) for _, lab in T.SUBMITTED_TRANSFER if _ == "HUST"]
    assert T.bold_of([(r[0], r[1], r[2]) for r in hu]) == T.SUBMITTED_TRANSFER_BOLD[("HUST", "mean_error")]
    assert T.bold_of([(r[0], r[3], r[4]) for r in hu]) == T.SUBMITTED_TRANSFER_BOLD[("HUST", "worst_case")]
    # tab:transferretrained: every row of the submitted table (paper/symmetry/main.tex), SFAN first, the innovation
    # column second in the sensor block, then the retrained columns; values without a sd are single models
    for key, values in SUBMITTED_RETRAINED_ROWS.items():
        items = [(lab, m, s) for lab, m, s in values]
        assert T.bold_of(items) == T.SUBMITTED_RETRAINED_BOLD[key], key
    assert T.bold_of([("a", 1.0, 0.1), ("b", float("nan"), 0.1)]) == "n/a"


_A = T.SUBMITTED_ARM_LABEL
#: the rows of tab:transferretrained as submitted (mean, sd); the labels of the retrained columns are short names
SUBMITTED_RETRAINED_ROWS = {
    ("rwthA", "oracle", "mean_error"): [("SFAN v3d", 1.55, 0.19), ("g", 1.14, 0.11), ("gt", 1.17, 0.24),
                                        ("l", 1.55, 0.13), ("lt", 1.33, 0.21), ("t", 1.14, 0.11)],
    ("rwthA", "oracle", "worst_case"): [("SFAN v3d", 3.50, 0.09), ("g", 3.35, 0.33), ("gt", 3.59, 0.42),
                                        ("l", 4.95, 0.48), ("lt", 4.16, 0.30), ("t", 5.43, 0.91)],
    ("rwthA", "cold", "mean_error"): [("SFAN v3d", 1.87, 0.03), ("g", 1.09, 0.13), ("gt", 0.99, 0.03),
                                      ("l", 1.47, 0.19), ("lt", 1.55, 0.30), ("t", 1.55, 0.03), ("rf", 2.18, 0.01),
                                      ("hgb", 4.14, None), ("hgb2", 3.42, None)],
    ("rwthA", "cold", "worst_case"): [("SFAN v3d", 4.77, 0.16), ("g", 7.89, 0.61), ("gt", 11.02, 1.10),
                                      ("l", 8.12, 1.40), ("lt", 8.17, 0.72), ("t", 8.60, 1.28), ("rf", 13.00, 0.18),
                                      ("hgb", 10.55, None), ("hgb2", 11.13, None)],
    ("rwthS1", "oracle", "mean_error"): [("SFAN v3d", 1.47, 0.33), (_A, 0.61, 0.03), ("g", 0.83, 0.14),
                                         ("gt", 0.78, 0.04), ("l", 0.85, 0.19), ("lt", 1.00, 0.16), ("t", 1.14, 0.17)],
    ("rwthS1", "oracle", "worst_case"): [("SFAN v3d", 3.46, 0.51), (_A, 2.58, 0.01), ("g", 2.82, 0.62),
                                         ("gt", 2.72, 0.53), ("l", 4.23, 0.89), ("lt", 4.90, 0.24), ("t", 4.58, 0.31)],
    ("rwthS1", "cold", "mean_error"): [("SFAN v3d", 1.81, 0.23), (_A, 0.64, 0.03), ("g", 0.57, 0.12),
                                       ("gt", 0.53, 0.13), ("l", 0.76, 0.07), ("lt", 0.55, 0.09), ("t", 0.61, 0.06)],
    ("rwthS1", "cold", "worst_case"): [("SFAN v3d", 3.84, 0.27), (_A, 3.42, 0.04), ("g", 7.28, 2.01),
                                       ("gt", 6.53, 1.96), ("l", 7.03, 2.07), ("lt", 6.70, 1.69), ("t", 7.84, 0.47)],
    ("hust4", "oracle", "mean_error"): [("SFAN v3d", 2.40, 0.27), ("g", 10.14, 7.44), ("gt", 17.08, 3.84),
                                        ("l", 29.94, 18.47), ("lt", 32.97, 30.94), ("t", 16.44, 5.07)],
    ("hust4", "oracle", "worst_case"): [("SFAN v3d", 3.85, 0.12), ("g", 7.18, 1.53), ("gt", 9.07, 0.94),
                                        ("l", 15.94, 7.94), ("lt", 13.23, 3.08), ("t", 10.85, 0.21)],
    ("hust4", "cold", "mean_error"): [("SFAN v3d", 4.23, 0.28), ("g", 20.09, 9.61), ("gt", 34.25, 1.49),
                                      ("l", 54.33, 15.59), ("lt", 33.17, 8.32), ("t", 15.77, 1.91), ("e", 55.95, 4.95),
                                      ("rf", 23.98, 0.01), ("hgb", 46.29, None), ("hgb2", 43.39, None)],
    ("hust4", "cold", "worst_case"): [("SFAN v3d", 4.91, 0.13), ("g", 19.52, 0.82), ("gt", 21.10, 0.37),
                                      ("l", 19.24, 0.67), ("lt", 19.78, 0.43), ("t", 10.73, 0.72), ("e", 25.11, 1.46),
                                      ("rf", 21.10, 0.39), ("hgb", 21.47, None), ("hgb2", 23.02, None)],
}


def test_verdict_words_and_cells():
    better = T.larger_sd([1.0, 1.0, 1.0], {"values": [2.0, 2.1, 2.2], "n_failed": 0})
    worse = T.larger_sd([3.0, 3.0, 3.0], {"values": [2.0, 2.1, 2.2], "n_failed": 0})
    tie = T.larger_sd([2.1, 2.1, 2.1], {"values": [2.0, 2.1, 2.2], "n_failed": 0})
    assert [T.PAPER_WORD[x["class"]] for x in (better, worse, tie)] == ["better", "worse", "tie"]
    assert T.larger_sd([1.0, 1.0, 1.0], {"values": [2.0, 2.1], "n_failed": 1})["class"] == "n/a"
    assert T.combine({"a": "worse", "b": "worse"}) == "worse"
    assert T.combine({"a": "worse", "b": "tie"}) == "mixed (a: worse; b: tie)"
    assert T.fmt_ms(1.615, 0.0816) == "1.61 +- 0.08" or T.fmt_ms(1.615, 0.0816) == "1.62 +- 0.08"
    assert T.fmt_ms(None, 0.1) == "n/a" and T.fmt_ms(1.22, None) == "1.22"
    assert T.cell("x", "a", None)["submitted"] == T.NOT_SUBMITTED and not T.cell("x", "a", "b")["same"]
    assert math.isnan(T._num(None))
