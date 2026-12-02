"""Step 16 gate (v) (``thermal.eval.f0_joint``, ``scripts/16_f0_joint.py read-d``): the read plan, the
completeness check before anything is opened, the refusal once the JSON exists, (v-a) through the generalised
``f0_fold_d.decide_d``, (v-b) against f0-rest, and a pass and a not-adopted read on synthetic fold-D folders
(the helpers of ``tests/test_step15_f0_fold_d.py``). Synthetic, fast; never reads the cache or ``reports/runs``."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest
import yaml

from thermal.data.load import REPO_ROOT
from thermal.eval import confirm as C
from thermal.eval import f0_fold_d as FD
from thermal.eval import f0_joint as F
from thermal.eval import pilot as P

from test_confirm_collect import D_LEN, make_label
from test_step15_f0_fold_d import LSQ, JITTER, WIN, f0_rows, lsq_rows, mk_rows, write_eval_folder

CAND, BASE = "s16-f0joint-mix10", "v3d-rpos"


def _load_script():
    name = "step16_f0_joint_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "16_f0_joint.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------
# plan and rules
# ----------------------------------------------------------------------------------------------
def test_read_plan():
    plan = F.read_plan()
    assert [it["seed"] for it in plan] == [0, 1, 2]
    it = plan[1]
    assert it["cand_primary"] == "sfan__s16-f0joint-mix10__D__oracle__dg-slew1__s1"
    assert it["folders"]["cand"] == {t: f"sfan__s16-f0joint-mix10__D__{t}__dg-slew1__s1" for t in ("f0", "oracle", "cold")}
    assert it["folders"]["base"] == {t: f"sfan__v3d-rpos__D__{t}__dg-slew1__s1"
                                     for t in ("oracle", "cold", "oracle-f0rest")}
    assert F.read_plan("s16-f0joint-dense5", seeds=[2])[0]["cand_primary"] == C.d_run_name("s16-f0joint-dense5",
                                                                                           "oracle", 2)
    with pytest.raises(ValueError):
        F.read_plan("v3d-rpos")
    with pytest.raises(ValueError):
        F.read_plan(CAND, base=CAND)


def test_decide_d_generalised_for_the_candidate():
    cand = [dict(r, variant=CAND, init="f0", run=C.d_run_name(CAND, "f0", r["seed"])) for r in f0_rows(BASE, **WIN)]
    base = lsq_rows(BASE)
    with pytest.raises(ValueError, match="init"):                          # the §36.14 A call refuses it
        FD.decide_d(cand, base)
    with pytest.raises(ValueError, match="own lsq"):
        FD.decide_d(cand, base, arm_init="f0")
    d = FD.decide_d(cand, base, arm_init="f0", same_variant=False)
    assert d["all_pass"] and d["variant"] == CAND and d["base_variant"] == BASE and d["arm_init"] == "f0"
    assert d["gates"]["D1"]["nothing_to_fix"]["ok"]                        # on the base's lsq rows
    assert "base_variant" not in FD.decide_d(f0_rows(BASE, **WIN), base)   # the default result is unchanged
    with pytest.raises(ValueError, match="init"):
        FD.decide_d(cand, base, arm_init="cold", same_variant=False)


def _rows(variant: str, init: str, **over) -> list[dict]:
    return [dict(r, variant=variant, init=init, run=C.d_run_name(variant, init, r["seed"]))
            for r in mk_rows(variant, init, over)]


@pytest.mark.parametrize("over, ok, outcome", [
    ({"first20_mae": 0.5}, True, "pass"),                                   # better on one, same on the other
    ({"first20_mae": 0.5, "linf_max": 3.0}, True, "pass"),
    ({}, False, "indistinguishable on both: reported, not adopted"),
    ({"first20_mae": 0.5, "linf_max": 6.0}, False, "fail (linf_max worse)"),
    ({"first20_mae": 1.5}, False, "fail (first20_mae worse)")])
def test_decide_vb(over, ok, outcome):
    d = F.decide_vb(_rows(CAND, "f0", **over), _rows(BASE, FD.TAG))
    assert d["pass"] is ok and d["outcome"] == outcome and set(d["checks"]) == set(F.VB_KEYS)
    assert d["checks"]["first20_mae"]["base"]["mean"] == pytest.approx(LSQ["first20_mae"])
    nan = _rows(CAND, "f0", first20_mae=0.5)
    nan[0]["linf_max"] = math.nan
    assert not F.decide_vb(nan, _rows(BASE, FD.TAG))["pass"]                # n/a never passes
    with pytest.raises(ValueError, match="init"):
        F.decide_vb(_rows(CAND, "oracle"), _rows(BASE, FD.TAG))
    with pytest.raises(ValueError, match="same variant"):
        F.decide_vb(_rows(BASE, "f0"), _rows(BASE, FD.TAG))


def test_decide_v():
    rows = {"cand": {"f0": _rows(CAND, "f0", **WIN), "oracle": _rows(CAND, "oracle"), "cold": _rows(CAND, "cold")},
            "base": {"oracle": _rows(BASE, "oracle"), "cold": _rows(BASE, "cold"),
                     FD.TAG: _rows(BASE, FD.TAG, linf_max=4.5)}}
    d = F.decide_v(rows)
    assert d["passed"] and d["v_a"]["all_pass"] and d["v_b"]["pass"] and d["verdict"].startswith("gate (v) passes")
    assert d["context_lsq"]["gates"]["D1"]["verdict"] == P.SAME and set(d["context_cold"]["checks"]) == {
        "pooled_mse", "linf_max"}
    rows["base"][FD.TAG] = _rows(BASE, FD.TAG, **WIN)                      # f0-rest as good as the candidate
    d = F.decide_v(rows)
    assert not d["passed"] and d["v_a"]["all_pass"] and "not passed (v-b)" in d["verdict"]
    rows["cand"]["f0"] = _rows(CAND, "f0", **{**WIN, "linf_max": 6.0})
    d = F.decide_v(rows)
    assert not d["v_a"]["all_pass"] and "not passed (v-a" in d["verdict"]


# ----------------------------------------------------------------------------------------------
# the script on synthetic folders
# ----------------------------------------------------------------------------------------------
@pytest.fixture()
def d_labels():
    return {p: make_label(p, T) for p, T in D_LEN.items()}


@pytest.fixture()
def script(tmp_path, monkeypatch):
    S = _load_script()
    monkeypatch.setattr(S, "OUT_JSON", tmp_path / "step16_f0_joint_foldD.json")
    monkeypatch.setattr(S, "OUT_MD", tmp_path / "step16_f0_joint_foldD.md")
    return S


def write_world(root: Path, labels, scale: dict, seeds=(0, 1, 2), list_f0: bool = True, skip=()) -> None:
    """The candidate's f0 / oracle / cold and the base's oracle / cold / oracle-f0rest folders per seed (scales of the
    prediction error), the two done.json files and the candidate's training facts in its primary config.yaml."""
    for s in seeds:
        for side, variant, tags in (("cand", CAND, F.CAND_INITS), ("base", BASE, F.BASE_INITS)):
            for tag in tags:
                if (side, tag, s) in skip:
                    continue
                write_eval_folder(root, variant, s, tag, scale[(side, tag)], labels)
        listed = ["oracle", "cold", "oracle-pm"] + (["f0"] if list_f0 else [])
        cp, bp = root / C.d_run_name(CAND, "oracle", s), root / C.d_run_name(BASE, "oracle", s)
        if cp.exists():
            (cp / "done.json").write_text(json.dumps({"primary": cp.name, "folders": [
                C.d_run_name(CAND, t, s) for t in listed]}))
            cfg = yaml.safe_load((cp / "config.yaml").read_text())
            cfg["spec"].update({"init_train": "f0", "epochs": 800, "min_epochs": 800,
                                "model_yaml": "configs/model/sfan_v3d_rpos.yaml"})
            cfg["model_config"] = {"f0_joint": {"kind": "mix", "hidden": 10}}
            (cp / "config.yaml").write_text(yaml.safe_dump(cfg))
        if bp.exists():
            (bp / "done.json").write_text(json.dumps({"primary": bp.name, "folders": [
                C.d_run_name(BASE, t, s) for t in ("oracle", "cold", "oracle-pm")]}))


SCALE_WIN = {("cand", "f0"): 0.4, ("cand", "oracle"): 0.8, ("cand", "cold"): 1.2, ("base", "oracle"): 0.8,
             ("base", "cold"): 1.2, ("base", FD.TAG): 0.6}


def _tree(p: Path) -> list[str]:
    return sorted(str(x.relative_to(p)) for x in p.rglob("*"))


def test_dry_run_refusal_and_completeness_before_any_read(script, tmp_path, d_labels, monkeypatch, capsys):
    root = tmp_path / "runs"
    root.mkdir()
    before = _tree(tmp_path)
    assert script.main(["read-d", "--runs-root", str(root), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.count("    read    sfan__") == 18 and "no run folder" in out and _tree(tmp_path) == before

    def boom(*a, **k):
        raise AssertionError("opened before the completeness check")
    monkeypatch.setattr(script, "load_labels", boom)
    monkeypatch.setattr(script, "check_specs", boom)
    monkeypatch.setattr(FD, "folder_rows", boom)
    with pytest.raises(SystemExit, match="refused"):
        script.main(["read-d", "--runs-root", str(root)])
    # everything present but the base's f0-rest of seed 2 (preds.npz removed) and the candidate's f0 not listed
    write_world(root, d_labels, SCALE_WIN, list_f0=False)
    (root / C.d_run_name(BASE, FD.TAG, 2) / "preds.npz").unlink()
    probs = F.completeness_problems(root, F.read_plan())
    assert any("oracle-f0rest__dg-slew1__s2: preds.npz missing" in p for p in probs)
    assert sum("not listed in done.json" in p for p in probs) == 3
    with pytest.raises(SystemExit, match="refused") as e:
        script.main(["read-d", "--runs-root", str(root)])
    assert "preds.npz missing" in str(e.value) and not script.OUT_JSON.exists()
    # the JSON exists: a real read is refused, the dry run still lists
    script.OUT_JSON.write_text("{}")
    with pytest.raises(SystemExit, match="done once"):
        script.main(["read-d", "--runs-root", str(root)])
    assert script.main(["read-d", "--runs-root", str(root), "--dry-run"]) == 0
    assert "EXISTS" in capsys.readouterr().out


def _read(script, root, labels, monkeypatch):
    monkeypatch.setattr(script, "load_labels", lambda r, plan: labels)
    assert script.main(["read-d", "--runs-root", str(root)]) == 0
    return json.loads(script.OUT_JSON.read_text())


def test_read_d_pass(script, tmp_path, d_labels, monkeypatch):
    root = tmp_path / "runs"
    write_world(root, d_labels, SCALE_WIN)
    assert F.completeness_problems(root, F.read_plan()) == []
    R = _read(script, root, d_labels, monkeypatch)
    D = R["decision"]
    assert R["candidate"] == CAND and R["base"] == BASE and R["seeds"] == [0, 1, 2]
    assert D["passed"] and D["v_a"]["all_pass"] and D["v_b"]["pass"] and D["v_b"]["outcome"] == "pass"
    assert D["v_b"]["checks"]["first20_mae"]["verdict"] == P.BETTER
    assert D["context_lsq"]["gates"]["D1"]["verdict"] == P.SAME                # identical lsq predictions
    assert D["context_cold"]["checks"]["pooled_mse"]["verdict"] == P.SAME
    assert R["folders"]["cand"]["f0"] == [C.d_run_name(CAND, "f0", s) for s in (0, 1, 2)]
    assert R["run_facts"][C.d_run_name(CAND, "oracle", 0)]["f0_joint"] == {"kind": "mix", "hidden": 10}
    assert R["summary"]["cand"]["f0"]["first20_mae"]["mean"] < R["summary"]["base"][FD.TAG]["first20_mae"]["mean"]
    md = script.OUT_MD.read_text()
    for t in ("Table T1.", "Table T1b.", "Table T2.", "Table T3.", "Table T4.", "Table T5.", "Table T6.", "Table T7.",
              "Table T8.", "§36.21", "gate (v) passes", "**PASS**"):
        assert t in md, t
    assert not re.search(r"\|\s*nan|nan ±|± nan", md.lower())
    with pytest.raises(SystemExit, match="done once"):                        # read once
        script.main(["read-d", "--runs-root", str(root)])
    script.OUT_MD.write_text("# title\n\nprose\n\n" + md[md.index("<!-- step16-foldD:begin -->"):] + "\nafter\n")
    assert script.main(["render"]) == 0
    md2 = script.OUT_MD.read_text()
    assert md2.startswith("# title\n\nprose") and md2.rstrip().endswith("after") and "Table T7." in md2


def test_read_d_not_adopted(script, tmp_path, d_labels, monkeypatch):
    root = tmp_path / "runs"
    write_world(root, d_labels, {**SCALE_WIN, ("cand", "f0"): 0.6})          # the same as the frozen f0-rest
    R = _read(script, root, d_labels, monkeypatch)
    D = R["decision"]
    assert D["v_a"]["all_pass"] and not D["v_b"]["pass"] and not D["passed"]
    assert D["v_b"]["outcome"] == "indistinguishable on both: reported, not adopted"
    assert "not passed (v-b)" in D["verdict"] and "ablation record" in D["verdict"]
    assert "**FAIL**" in script.OUT_MD.read_text()


def test_read_d_guards(script, tmp_path, d_labels, monkeypatch):
    root = tmp_path / "runs"
    write_world(root, d_labels, SCALE_WIN)
    cp = root / C.d_run_name(CAND, "oracle", 1)
    cfg = yaml.safe_load((cp / "config.yaml").read_text())
    cfg["spec"]["init_train"] = "oracle"                                    # not a jointly trained run
    (cp / "config.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(script, "load_labels", lambda r, plan: d_labels)
    with pytest.raises(AssertionError, match="init_train"):
        script.main(["read-d", "--runs-root", str(root)])
    assert not script.OUT_JSON.exists()
