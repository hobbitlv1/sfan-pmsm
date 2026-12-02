"""Tests of scripts/25_headline_quant.py: the driver of the quantization study on the headline
checkpoints. Made-up modules and folders only (no dataset, no model, no torch); the comparison is also read, read-only,
on the signed form's result files tracked in this repository."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("step25_headline_quant", REPO / "scripts" / "25_headline_quant.py")
D = importlib.util.module_from_spec(_SPEC)
sys.modules["step25_headline_quant"] = D
_SPEC.loader.exec_module(D)

SUB = "reports/runs/" + D.SUBMITTED_RUN
NEW = "reports/runs/" + D.HEADLINE_RUN
VERS = {"python": "3.11.9", "torch": "2.10.0", "onnx": "1.20.1", "onnxruntime": "1.24.4", "numpy": "2.4.2",
        "onnxsim": "v0.8.1"}
FAKE = "scripts/fake.py"
FAKE_SRC = '''
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN = "reports/runs/sfan__v3-dense__C__oracle__dg-slew1__s{seed}"
OPTIONS = ("--x", "--y", "--gate", "--gate2")


def main(argv=None):
    gates = REPO_ROOT / "_headline_quant" / "gates"
    out = REPO_ROOT / "out" / ("result_" + "_".join(a.strip("-") for a in sys.argv[1:]) + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"argv": sys.argv, "run": RUN,
                               "gate_markers": sorted(p.name for p in gates.glob("*.json")) if gates.is_dir() else []}))
    if (REPO_ROOT / "FAIL").exists():
        raise RuntimeError("boom")
    if (REPO_ROOT / "EXIT").exists():
        sys.exit("refused by the script")
'''
FAKE_SUBS = (D.Substitution(FAKE, "RUN", "str", SUB, NEW, (FAKE, "RUN")),)


def stub_env(versions=None):
    v = dict(VERS if versions is None else versions)
    return D.Env(versions=lambda: dict(v), thermal_check=None, recipe_check=None, import_check=None)


def write(p: Path, text: str = "x") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


SIGNED_RECORDS = ("reports/export/step7b_results.json", "reports/export/README_deploy.md",
                  "reports/export/sfan_v3d_s0_fp32.onnx", "reports/export/qat/step7c_results.json",
                  "reports/export/step17/build.json", "reports/export/step17/qat_a16w8/gate.json",
                  "reports/export/step19_dither/build_e6rs.json", "reports/export/step19_dither/devcloud/a.json",
                  "reports/step17_quant_ladder.json", "reports/step17_quant_ladder.md",
                  "reports/step19_int8_dither_dev.json", "reports/step19_int8_dither.read.json")
KEPT = ("reports/export/devcloud/keep.json", "reports/export/rpos/keep.json", "reports/step7b_export.md")


def make_q(tmp_path: Path, *, marker=True, rpos=True) -> Path:
    q = tmp_path / "Q"
    q.mkdir(parents=True)
    if marker:
        write(q / D.MARKER_NAME, "Q\n")
    for s in D.SEEDS:
        p = q / "reports" / "runs" / D.HEADLINE_RUN.format(seed=s) / "model.pt"
        p.parent.mkdir(parents=True)
        p.write_bytes((b"PK state R_raw copper_residue_nonneg " if rpos else b"PK state ") + bytes([s]))
    for f in D.DATA_FILES:
        write(q / "data" / "processed" / f, f"data {f}")
    for r in SIGNED_RECORDS + KEPT:
        write(q / r, f"signed {r}")
    write(q / D.SIGNED_META, json.dumps({"versions": VERS}))
    write(q / FAKE, FAKE_SRC)
    return q


def fake_stages(*extra):
    return (D.Stage("prepare", "prepare"),
            D.Stage("w1", "work", FAKE, ("--x",), ("prepare",), produces=("out/result_x.json",)),
            D.Stage("g1", "gate", FAKE, ("--gate",), ("w1",)),
            *extra)


def prepared(tmp_path: Path, stages=None) -> Path:
    q = make_q(tmp_path)
    D.run_stage(q, "prepare", stages=stages or fake_stages(), subs=FAKE_SUBS, env=stub_env(), commit="abc1234")
    return q


# ------------------------------------------------------------------------------------------------
# the substitution
# ------------------------------------------------------------------------------------------------
def test_constant_replaced_only_after_the_assertion(tmp_path):
    m = types.ModuleType("m")
    m.DENSE_RUN = D.SUBMITTED_RUN
    m.B = types.SimpleNamespace(RUN=SUB)
    subs = (D.Substitution("s.py", "DENSE_RUN", "str", D.SUBMITTED_RUN, D.HEADLINE_RUN, ("s.py", "DENSE_RUN")),
            D.Substitution("s.py", "B.RUN", "str", SUB, NEW, ("b.py", "RUN")))
    out = D.apply_substitutions(m, "s.py", tmp_path, subs)
    assert m.DENSE_RUN == D.HEADLINE_RUN and m.B.RUN == NEW
    assert [o["attr"] for o in out] == ["DENSE_RUN", "B.RUN"]
    with pytest.raises(D.SubstitutionError):           # a second application finds the headline value: refused
        D.apply_substitutions(m, "s.py", tmp_path, subs)


def test_constant_with_another_value_is_refused_and_nothing_replaced(tmp_path):
    m = types.ModuleType("m")
    m.DENSE_RUN = D.SUBMITTED_RUN
    m.B = types.SimpleNamespace(RUN="reports/runs/something_else_s{seed}")
    subs = (D.Substitution("s.py", "DENSE_RUN", "str", D.SUBMITTED_RUN, D.HEADLINE_RUN, ("s.py", "DENSE_RUN")),
            D.Substitution("s.py", "B.RUN", "str", SUB, NEW, ("b.py", "RUN")))
    with pytest.raises(D.SubstitutionError, match="not the submitted value"):
        D.apply_substitutions(m, "s.py", tmp_path, subs)
    assert m.DENSE_RUN == D.SUBMITTED_RUN                # the first row was asserted but not replaced
    with pytest.raises(D.SubstitutionError, match="no row"):
        D.apply_substitutions(m, "other.py", tmp_path, subs)
    m2 = types.ModuleType("m2")
    with pytest.raises(D.SubstitutionError, match="no attribute"):
        D.apply_substitutions(m2, "s.py", tmp_path, subs[:1])


def test_path_constant(tmp_path):
    row = [s for s in D.SUBSTITUTIONS if s.kind == "path"][0]
    m = types.ModuleType("m")
    m.BASE_RUN = tmp_path / "reports" / "runs" / D.SUBMITTED_RUN.format(seed=0)
    D.apply_substitutions(m, row.script, tmp_path, (row,))
    assert m.BASE_RUN == tmp_path / "reports" / "runs" / D.HEADLINE_RUN.format(seed=0)
    m.BASE_RUN = tmp_path / "elsewhere" / D.SUBMITTED_RUN.format(seed=0)
    with pytest.raises(D.SubstitutionError):
        D.apply_substitutions(m, row.script, tmp_path, (row,))
    m.BASE_RUN = str(tmp_path / "reports" / "runs" / D.SUBMITTED_RUN.format(seed=0))      # a str, not a Path
    with pytest.raises(D.SubstitutionError):
        D.apply_substitutions(m, row.script, tmp_path, (row,))


def test_table_matches_the_scripts_as_written():
    assert {s.script for s in D.SUBSTITUTIONS} == set(D.SCRIPTS)
    for s in D.SUBSTITUTIONS:
        assert D.static_constant(REPO / s.static[0], s.static[1]) == s.submitted, s
        assert s.headline == s.submitted.replace("v3-dense", "v3d-rpos")
    # 19b has no run constant of its own: it reads the one of the bench it loads (19_int8_dither.py) as module B
    assert D.static_constant(REPO / D.S19B, "RUN") is None
    src = (REPO / D.S19B).read_text(encoding="utf-8")
    assert '"19_int8_dither.py"' in src and "B = _load_bench()" in src


def test_stage_options_exist_in_their_scripts():
    for st in D.STAGES:
        if st.script is None:
            continue
        strings = D.static_strings(REPO / st.script)
        assert [a for a in st.args if a.startswith("--") and a not in strings] == [], st.name


# ------------------------------------------------------------------------------------------------
# the stage table
# ------------------------------------------------------------------------------------------------
def test_order_of_the_stages():
    names = [s.name for s in D.STAGES]
    assert len(names) == len(set(names))
    assert names[0] == "prepare" and names[-1] == "collect"
    for i, st in enumerate(D.STAGES):
        assert set(st.deps) <= set(names[:i]), st.name              # every dependency comes earlier
        if st.script:
            assert st.script in D.SCRIPTS and any(s.script == st.script for s in D.SUBSTITUTIONS)
    pos = {n: i for i, n in enumerate(names)}
    gates = [s.name for s in D.STAGES if s.kind == "gate"]
    assert gates == ["s07_seed0_gate", "s07_seeds12_gate", "s07c_frozen_gate", "s07c_ptq_gate", "s07c_learn_gate",
                     "s17_gate", "s17_append_gate", "s19b_e6rs_gate"]
    for a, b in (("s07_seeds12_gate", "s07_package"), ("s07_package", "s07c_frozen_train"),
                 ("s07c_package", "s17_render"), ("s17_render", "s17_append_build"), ("s07c_a16_train", "s17_append_build"),
                 ("s19_bench_head_float_e6", "s19b_e6r_build"), ("s19b_e6r_rows_dev", "s19b_e6rs_build"),
                 ("s19b_report", "s19b_promotion"), ("s19b_promotion", "s19b_e6rs_gate")):
        assert pos[a] < pos[b]
    for st in D.STAGES:                                              # each gate follows its own build stage
        if st.kind == "gate":
            assert len(st.deps) == 1 and pos[st.deps[0]] == pos[st.name] - 1
    g = D.stage_by_name(D.STAGES, "s19b_e6rs_gate")
    assert g.requires_met == "s19b_promotion" and g.args == ("--stages", "gate", "--variant", "e6rs", "--gate-read")
    collect = D.stage_by_name(D.STAGES, "collect")
    assert set(collect.deps) == set(names[1:-1]) - {"s19b_e6rs_gate"}
    # the record's command lines, split at the gate (the arguments of the two halves are those of the record)
    assert D.stage_by_name(D.STAGES, "s07_seeds12_build").args[-3:] == ("--variants", D.V12, "--no-diag")
    assert D.stage_by_name(D.STAGES, "s17_build").args == ("build",)                       # no --quark-python
    assert all("attention" not in s.args and "devcloud-package" not in s.args for s in D.STAGES)


# ------------------------------------------------------------------------------------------------
# the marked folder, prepare, the record files
# ------------------------------------------------------------------------------------------------
def test_refusal_outside_a_marked_folder(tmp_path):
    q = make_q(tmp_path, marker=False)
    with pytest.raises(D.Refused, match="not marked"):
        D.require_marked_folder(q)
    with pytest.raises(D.Refused, match="not marked"):
        D.run_stage(q, "prepare", stages=fake_stages(), subs=FAKE_SUBS, env=stub_env(), commit="abc1234")
    with pytest.raises(D.Refused, match="not marked"):
        D.check(q, stub_env(), fake_stages(), FAKE_SUBS)
    assert D.cli(["status"], q=q, env=stub_env()) == 2
    assert (q / "reports/export/step7b_results.json").is_file()           # nothing moved
    write(q / D.MARKER_NAME)
    (q / ".git").mkdir()
    with pytest.raises(D.Refused, match="git checkout"):
        D.require_marked_folder(q)


def test_prepare_moves_the_records_and_writes_the_manifest(tmp_path):
    q = prepared(tmp_path)
    for r in SIGNED_RECORDS + (D.SIGNED_META,):
        assert not (q / r).exists() and (q / D.SIGNED_DIR / r).read_text(encoding="utf-8")
    for r in KEPT:
        assert (q / r).read_text(encoding="utf-8") == f"signed {r}"
    for t in D.RECORD_TREES:
        assert not (q / t).exists()                                       # emptied folders removed
    moved = json.loads((q / D.SIGNED_DIR / "MOVED.json").read_text(encoding="utf-8"))
    assert moved["status"] == "moved"
    assert sorted(x["path"] for x in moved["moved"]) == sorted(SIGNED_RECORDS + (D.SIGNED_META,))
    m = D.load_manifest(q)
    assert m["commit"] == "abc1234" and m["versions"] == VERS and set(m["runs"]) == {"0", "1", "2"}
    assert m["runs"]["0"]["model_pt_sha256"] == D.sha256(q / "reports/runs" / D.HEADLINE_RUN.format(seed=0) / "model.pt")
    assert D.read_stage(q, "prepare")["status"] == "done"
    with pytest.raises(D.Refused, match="done"):
        D.run_stage(q, "prepare", stages=fake_stages(), subs=FAKE_SUBS, env=stub_env(), commit="abc1234")


@pytest.mark.parametrize("case", ["models", "signed_run", "no_rpos", "commit", "versions", "no_data"])
def test_prepare_refusals_move_nothing(tmp_path, case):
    q = make_q(tmp_path, rpos=case != "no_rpos")
    env, commit = stub_env(), "abc1234"
    if case == "models":
        (q / "models").mkdir()
    elif case == "signed_run":
        (q / "reports/runs" / D.SUBMITTED_RUN.format(seed=1)).mkdir(parents=True)
    elif case == "commit":
        commit = "HEAD"
    elif case == "versions":
        env = stub_env({**VERS, "onnxruntime": "1.23.0"})
    elif case == "no_data":
        (q / "data/processed/profiles.npz").unlink()
    with pytest.raises(D.Refused):
        D.run_stage(q, "prepare", stages=fake_stages(), subs=FAKE_SUBS, env=env, commit=commit)
    assert all((q / r).is_file() for r in SIGNED_RECORDS)
    assert not (q / D.SIGNED_DIR).exists()
    assert D.read_stage(q, "prepare")["status"] == "pending"


def test_refusal_when_a_record_file_that_would_be_overwritten_is_present(tmp_path):
    q = prepared(tmp_path)
    cases = (("s07_package", "reports/export/step7b_results.json"), ("s07c_package", "reports/export/qat/x.onnx"),
             ("s17_build", "reports/export/step17/build.json"), ("s17_render", "reports/step17_quant_ladder.json"),
             ("s19_bench_report", "reports/step19_int8_dither_dev.md"),
             ("s19b_e6r_build", "reports/export/step19_dither/build.json"),
             ("s19b_e6rs_gate", "reports/step19_int8_dither.read.json"),
             ("s07_seed0_gate", "models/export/sfan_v3d_s0/gate.json"))
    for name, r in cases:
        st = D.stage_by_name(D.STAGES, name)
        D.check_fresh(q, st)                                              # absent: passes
        write(q / r, "signed")
        with pytest.raises(D.Refused, match="overwrite, merge with or refuse on"):
            D.check_fresh(q, st)
        (q / r).unlink()
    # through run_stage: a stage whose dependencies are done refuses on its first attempt
    stages = fake_stages(D.Stage("w2", "work", FAKE, ("--y",), ("prepare",),
                                 fresh=(("no_top_files", "reports/export"),)))
    q2 = prepared(tmp_path / "b", stages)
    write(q2 / "reports/export/step7b_results.json", "signed")
    with pytest.raises(D.Refused, match="step7b_results.json"):
        D.run_stage(q2, "w2", stages=stages, subs=FAKE_SUBS, env=stub_env())
    assert not (q2 / "out").exists()                                      # the script was not called


# ------------------------------------------------------------------------------------------------
# running stages: argv, substitution, dependencies, retries, gate markers
# ------------------------------------------------------------------------------------------------
def test_stage_calls_the_entry_with_the_record_command_line(tmp_path):
    q = prepared(tmp_path)
    argv = list(sys.argv)
    rec = D.run_stage(q, "w1", stages=fake_stages(), subs=FAKE_SUBS, env=stub_env())
    assert sys.argv == argv
    out = json.loads((q / "out/result_x.json").read_text(encoding="utf-8"))
    assert out["argv"] == [FAKE, "--x"] and out["run"] == NEW
    assert rec["status"] == "done" and rec["result"]["substitutions"][0]["headline"] == NEW
    assert (q / D.STATE_DIR / "logs" / "w1.1.log").is_file()


def test_dependencies_and_retry(tmp_path):
    q = prepared(tmp_path)
    st, env = fake_stages(), stub_env()
    with pytest.raises(D.Refused, match="not done: w1"):
        D.run_stage(q, "g1", stages=st, subs=FAKE_SUBS, env=env)
    write(q / "FAIL")
    with pytest.raises(D.StageFailed, match="boom"):
        D.run_stage(q, "w1", stages=st, subs=FAKE_SUBS, env=env)
    assert D.read_stage(q, "w1")["status"] == "failed"
    (q / "FAIL").unlink()
    with pytest.raises(D.Refused, match="--retry-cause"):
        D.run_stage(q, "w1", stages=st, subs=FAKE_SUBS, env=env)
    rec = D.run_stage(q, "w1", stages=st, subs=FAKE_SUBS, env=env, retry_cause="plan 71.36: test")
    assert rec["status"] == "done" and [a["status"] for a in rec["attempts"]] == ["failed", "done"]
    assert rec["attempts"][1]["retry_cause"] == "plan 71.36: test"
    with pytest.raises(D.Refused, match="done"):
        D.run_stage(q, "w1", stages=st, subs=FAKE_SUBS, env=env, retry_cause="again")


def test_script_exit_and_wrong_constant_fail_the_stage(tmp_path):
    q = prepared(tmp_path)
    st = fake_stages()
    write(q / "EXIT")
    with pytest.raises(D.StageFailed, match="refused by the script"):
        D.run_stage(q, "w1", stages=st, subs=FAKE_SUBS, env=stub_env())
    (q / "EXIT").unlink()
    (q / "out/result_x.json").unlink()
    write(q / FAKE, FAKE_SRC.replace("v3-dense", "v3-other"))
    with pytest.raises(D.StageFailed, match="not the submitted value"):
        D.run_stage(q, "w1", stages=st, subs=FAKE_SUBS, env=stub_env(), retry_cause="test")
    assert not (q / "out/result_x.json").exists()                         # main was not called


def test_gate_marker_written_before_and_second_gate_run_refused(tmp_path):
    q = prepared(tmp_path)
    st, env = fake_stages(D.Stage("g2", "gate", FAKE, ("--gate2",), ("w1",))), stub_env()
    D.run_stage(q, "w1", stages=st, subs=FAKE_SUBS, env=env)
    D.run_stage(q, "g1", stages=st, subs=FAKE_SUBS, env=env)
    out = json.loads((q / "out/result_gate.json").read_text(encoding="utf-8"))
    assert "g1.json" in out["gate_markers"]                              # the marker existed when the script ran
    marker = json.loads(D.gate_marker_path(q, "g1").read_text(encoding="utf-8"))
    assert marker["status"] == "finished" and marker["commit"] == "abc1234"
    D.stage_record_path(q, "g1").unlink()                                 # even without its stage record
    with pytest.raises(D.Refused, match="second run of this gate is refused"):
        D.run_stage(q, "g1", stages=st, subs=FAKE_SUBS, env=env)
    write(q / "FAIL")                                                     # a gate that fails keeps its marker
    with pytest.raises(D.StageFailed):
        D.run_stage(q, "g2", stages=st, subs=FAKE_SUBS, env=env)
    assert json.loads(D.gate_marker_path(q, "g2").read_text(encoding="utf-8"))["status"] == "failed"
    (q / "FAIL").unlink()
    with pytest.raises(D.Refused, match="second run of this gate is refused"):
        D.run_stage(q, "g2", stages=st, subs=FAKE_SUBS, env=env, retry_cause="plan: cause")


def test_real_stage_table_refuses_out_of_order(tmp_path):
    q = prepared(tmp_path, D.STAGES)
    for name in ("s07_seed0_gate", "s07_package", "s17_build", "s19b_e6rs_gate", "s19b_promotion"):
        with pytest.raises(D.Refused, match="not done"):
            D.run_stage(q, name, env=stub_env())
    with pytest.raises(D.Refused, match="not done"):
        D.run_stage(q, "collect", env=stub_env())
    assert D.status_lines(q)[-1] == "runnable now: s07_seed0_build"


def test_environment_change_after_prepare_is_refused(tmp_path):
    q = prepared(tmp_path)
    with pytest.raises(D.Refused, match="onnx"):
        D.run_stage(q, "w1", stages=fake_stages(), subs=FAKE_SUBS, env=stub_env({**VERS, "onnx": "1.21.0"}))
    (q / "reports/runs" / D.HEADLINE_RUN.format(seed=2) / "model.pt").write_bytes(b"other R_raw")
    with pytest.raises(D.Refused, match="differs from the manifest"):
        D.run_stage(q, "w1", stages=fake_stages(), subs=FAKE_SUBS, env=stub_env())


def test_check_without_running_anything(tmp_path):
    q = make_q(tmp_path)
    lines = D.check(q, stub_env(), fake_stages(), FAKE_SUBS)
    assert any("would move" in x for x in lines)
    assert (q / "reports/export/step7b_results.json").is_file()
    D.run_stage(q, "prepare", stages=fake_stages(), subs=FAKE_SUBS, env=stub_env(), commit="abc1234")
    lines = D.check(q, stub_env(), fake_stages(), FAKE_SUBS)
    assert any("signed records intact" in x for x in lines)
    (q / D.SIGNED_DIR / "reports/export/README_deploy.md").write_text("changed", encoding="utf-8")
    with pytest.raises(D.Refused, match="missing or changed"):
        D.check(q, stub_env(), fake_stages(), FAKE_SUBS)
    with pytest.raises(D.Refused, match="written as"):
        D.check(q, stub_env(), fake_stages(), (D.Substitution(FAKE, "RUN", "str", "x", "y", (FAKE, "RUN")),))


# ------------------------------------------------------------------------------------------------
# the promotion rule
# ------------------------------------------------------------------------------------------------
def dev_rows(diff=0.03, trend=0.02, dlinf=0.01):
    return [{"pid": p, "init": i, "max_abs_diff": diff, "trend_k": trend, "d_linf": dlinf}
            for p in D.DEV_IDS for i in D.INITS]


def test_promotion_rule_arithmetic():
    ok = {str(s): dev_rows() for s in D.SEEDS}
    assert D.promotion_rule(ok)["met"]
    edge = {str(s): dev_rows(0.15, -0.05, 0.10) for s in D.SEEDS}          # at the limits: met
    assert D.promotion_rule(edge)["met"]
    for field, value, crit in (("max_abs_diff", 0.1501, "max_abs_diff"), ("trend_k", -0.0501, "trend"),
                               ("trend_k", 0.0501, "trend"), ("d_linf", 0.1001, "d_linf"),
                               ("max_abs_diff", float("nan"), "max_abs_diff")):
        rows = {str(s): dev_rows() for s in D.SEEDS}
        rows["1"][5] = {**rows["1"][5], field: value}
        res = D.promotion_rule(rows)
        assert not res["met"] and len(res["failing"]) == 1 and crit in res["failing"][0] and "s1" in res["failing"][0]
        assert res["seeds"]["1"]["n_met"] == 13 and res["seeds"]["0"]["n_met"] == 14
    short = {str(s): dev_rows() for s in D.SEEDS}
    short["2"] = short["2"][:-1]
    with pytest.raises(ValueError, match="development replays"):
        D.promotion_rule(short)
    assert D.PROMOTION_RULE == {"max_abs_diff": 0.15, "trend": 0.05, "d_linf": 0.10}
    assert D.GATE_LIMITS == {"d_linf": 0.2, "max_abs_diff": 0.3, "trend": 0.1}


def _promo_stages():
    return (D.Stage("prepare", "prepare"), D.Stage("s19b_promotion", "promotion", deps=("prepare",)),
            D.Stage("gate_e6rs", "gate", FAKE, ("--gate",), ("s19b_promotion",), requires_met="s19b_promotion"),
            D.Stage("collect", "collect", deps=("s19b_promotion",)))


def _write_e6rs(q: Path, bad: bool) -> None:
    for s in D.SEEDS:
        rows = dev_rows()
        if bad and s == 2:
            rows[0]["trend_k"] = -0.07
        for r in rows:
            r["promo_pass"] = abs(r["trend_k"]) <= 0.05
        write(q / "models/export/step19" / f"s{s}" / "realized" / "E6RS.json",
              json.dumps({"seed": s, "build": "e6rs", "rows": rows}))


@pytest.mark.parametrize("bad", [True, False])
def test_promotion_stage_decides_the_gate_read(tmp_path, bad):
    st = _promo_stages()
    q = prepared(tmp_path, st)
    _write_e6rs(q, bad)
    rec = D.run_stage(q, "s19b_promotion", stages=st, subs=FAKE_SUBS, env=stub_env())
    assert rec["outcome"]["met"] is (not bad)
    p = json.loads((q / D.STATE_DIR / "promotion_e6rs.json").read_text(encoding="utf-8"))
    assert p["met"] is (not bad) and (p["gate_read"] == "allowed") is (not bad)
    if bad:
        assert p["failing"] == ["s2 11/oracle (trend)"]
        with pytest.raises(D.Refused, match="promotion rule of s19b_promotion is not met"):
            D.run_stage(q, "gate_e6rs", stages=st, subs=FAKE_SUBS, env=stub_env())
        assert not D.gate_marker_path(q, "gate_e6rs").exists()
        assert "gate_e6rs" not in D.status_lines(q, st)[-1]
    else:
        D.run_stage(q, "gate_e6rs", stages=st, subs=FAKE_SUBS, env=stub_env())
        assert D.gate_marker_path(q, "gate_e6rs").exists()


# ------------------------------------------------------------------------------------------------
# collect
# ------------------------------------------------------------------------------------------------
def _summ(dl, df, tr, ok, **kw):
    return {"worst_d_linf": dl, "worst_max_abs_diff": df, "worst_trend_k": tr, "pass": ok, "pass_trend": tr <= 0.1,
            **kw}


def made_up_results(root: Path, scale: float = 1.0) -> None:
    x = scale
    s7b = {}
    for s in D.SEEDS:
        s7b[f"s{s}"] = {
            "export": {"cell_vs_stepnet_fp64": 1e-16 * (s + 1) * x, "ort_vs_torch_max_abs": 1e-7 * (s + 1) * x},
            "equiv": {"rows": [{"ort_m55f64_vs_torch_f64": 1e-6 * (s + 1) * x}],
                      "front_end": [{"dtype": "float64", "phi_max_abs": 2e-8 * x}, {"dtype": "float32", "phi_max_abs": 1.0}],
                      "deadband_demo": [{"end_abs_db": [0.01, 0.04 * x], "end_abs_dy_pm": 0.02 * x}]},
            "quant": {"variants": {"int8_full_int8_minmax": {"sqnr_db": {"rho": 25.0 * x}}}},
            "gate": {"summary": {"int8_full_int8_minmax": _summ(0.2, 0.9 + 0.1 * s, 0.3, False),
                                 "int8_head_float_minmax": _summ(0.05 * (s + 1), 0.3 + 0.1 * s * x, 0.15 + 0.1 * s, False),
                                 **({"a16_full_minmax": _summ(0.09, 0.25, 0.11, False)} if s == 0 else {})}}}
    write(root / D.F7B, json.dumps(s7b))
    vs = {"vs_orig": {**_summ(0.056, 0.288 * x, 0.235, False)}, "own": _summ(0.05, 0.3, 0.2, False)}
    rows = [{"pid": 16, "init": "oracle", "vs_orig": {"trend_k": -0.23}}, {"pid": 20, "init": "cold",
                                                                           "vs_orig": {"trend_k": 0.01}}]
    write(root / D.F7C, json.dumps({"tags": {"head_float_learn": {"gate": {"summary": vs, "rows": rows}}}}))
    write(root / D.F17G, json.dumps({"summary": {
        "a16w8": {"1": _summ(0.12, 0.14, 0.06, True), "2": _summ(0.17, 0.281, 0.118, False)},
        "a16w16": {s: _summ(0.001, 0.245 if s == "0" else 0.007, 0.003, True, worst_profile="53/oracle")
                   for s in ("0", "1", "2")}}}))
    write(root / D.F17B, json.dumps({"builds": {"a16w16": {"0": {"bytes": 17031}}}}))
    write(root / D.F17Q, json.dumps({"summary": {"vs_orig": _summ(0.06, 0.35, 0.05, False),
                                                 "own": _summ(0.07, 0.215, 0.05, True)},
                                     "rows": [{"pid": 53, "init": "oracle", "max_abs_diff": 0.35},
                                              {"pid": 20, "init": "cold", "max_abs_diff": 0.1}]}))
    g19 = {str(s): {"worst_d_linf": 0.02, "worst_max_abs_diff": 0.039 * x, "worst_abs_trend_k": 0.022, "pass": True,
                    "n_pass": 14, "n": 14} for s in D.SEEDS}
    write(root / D.F19G, json.dumps({"build": "e6rs", "summary": g19}))
    write(root / D.F19DEV, json.dumps({"seeds": {"0": {"arms": {"full_int8": {"E6": {"summary": {
        "worst_max_abs_diff": 0.21}}}}}}}))
    write(root / D.F19BDEV, json.dumps({"e6rs": {"seeds": {str(s): {"dev": {
        "lo_rounding_error": {"dc_gain_pm_k_per_unit_P": [17.0, -31.0, 20.0]}, "rows": dev_rows()}} for s in D.SEEDS}}}))


def test_collect_on_made_up_result_files(tmp_path):
    made_up_results(tmp_path / "signed")
    made_up_results(tmp_path / "new", scale=2.0)
    (tmp_path / "new" / D.F19G).unlink()                                  # the dithered gate not read on the new side
    res = D.compare(tmp_path / "signed", tmp_path / "new")
    q = {it["id"]: it for it in res["quoted"]}
    assert q["equiv_cell_fp64"]["submitted"] == pytest.approx(3e-16)
    assert q["equiv_cell_fp64"]["new"] == pytest.approx(6e-16)
    assert q["equiv_front_end"]["submitted"] == pytest.approx(2e-8)        # the float64 rows only
    assert q["ptq_full_diff"]["submitted"]["min"] == pytest.approx(0.9)
    assert q["ptq_full_diff"]["submitted"]["max"] == pytest.approx(1.1)
    assert q["ptq_head_float_worst_seed"]["new"]["seed"] == 2
    assert q["dc_gain"]["submitted"] == {"min": 17.0, "max": 31.0, "per_channel": [17.0, 31.0, 20.0]}
    assert q["dc_step"]["submitted"]["max"] == pytest.approx(31.0 / 255)
    assert q["qat_best_trend_sessions"]["submitted"] == {"sessions": [16], "replays": ["16/oracle"]}
    assert q["a16w8_diff"]["submitted"] == pytest.approx(0.281)
    assert q["a16w8_trend_fail_seeds"]["submitted"] == [0, 2]
    assert q["qat16_fail_sessions"]["submitted"] == ["53/oracle"]
    assert q["a16w16_kb"]["submitted"] == pytest.approx(17.031)
    assert q["dither_diff"]["new"] is None and "missing" in q["dither_diff"]["new_missing"]
    assert q["dither_diff"]["submitted"] == pytest.approx(0.039)
    v = {(r["build"], r["seed"]): r for r in res["verdicts"]}
    assert v[("17 a16w16", "0")]["submitted"]["pass"] and v[("17 a16w16", "0")]["submitted"]["agree"]
    assert v[("19b dithered e6rs", "1")]["new"] is None
    assert v[("7b PTQ int8_head_float_minmax", "0")]["submitted"] == {
        "worst_d_linf": 0.05, "worst_max_abs_diff": pytest.approx(0.3), "worst_trend": 0.15, "pass": False,
        "pass_by_limits": False, "agree": True}
    assert res["promotion_e6rs"]["submitted"]["met"]
    md = D.render_md({**res, "manifest": {}})
    assert md.isascii() and "| build | seed |" in md


def test_collect_reproduces_the_submitted_values_on_the_signed_form():
    """Read-only on the tracked signed-form files: every key yields the value the paper quotes."""
    if not (all((REPO / f).is_file() for f in D.RECORD_FILES) and all((REPO / d).is_dir() for d in D.RECORD_TREES)):
        pytest.skip("the records of the submitted article (the files of RECORD_FILES and the export folders of "
                    "RECORD_TREES) are not in this checkout")
    res = D.compare(REPO, REPO)
    q = {it["id"]: it["submitted"] for it in res["quoted"]}
    assert all(it["submitted"] == it["new"] for it in res["quoted"])
    assert not [it["id"] for it in res["quoted"] if "submitted_missing" in it]
    assert f"{q['equiv_cell_fp64']:.1e}" == "7.5e-16"
    assert f"{q['equiv_ort_vs_torch']:.1e}" == "6.3e-07"
    assert f"{q['equiv_replay']:.1e}" == "6.1e-06"
    assert f"{q['equiv_front_end']:.0e}" == "3e-08"
    assert round(q["deadband_state"], 3) == 0.044 and round(q["deadband_rotor"], 2) == 0.02
    assert abs(q["ptq_full_diff"]["min"] - 0.88) < 0.006 and round(q["ptq_full_diff"]["max"], 2) == 1.12
    assert (round(q["ptq_head_float_diff"]["min"], 3), round(q["ptq_head_float_diff"]["max"], 3)) == (0.299, 0.526)
    assert (round(q["ptq_head_float_trend"]["min"], 2), round(q["ptq_head_float_trend"]["max"], 2)) == (0.15, 0.40)
    assert q["ptq_head_float_pass"] == {"0": False, "1": False, "2": False}
    w = q["ptq_head_float_worst_seed"]
    assert (w["seed"], round(w["worst_d_linf"], 3), round(w["worst_max_abs_diff"], 3), round(w["worst_trend_k"], 3)) \
        == (2, 0.195, 0.526, 0.397)
    b = q["qat_best"]
    assert (round(b["worst_d_linf"], 3), round(b["worst_max_abs_diff"], 3), round(b["worst_trend"], 3)) \
        == (0.056, 0.288, 0.235)
    assert q["qat_best_trend_sessions"]["sessions"] == [16]
    assert min(q["qat_tags_diff"], key=q["qat_tags_diff"].get) == "head_float_learn"
    assert (round(q["dc_gain"]["min"]), round(q["dc_gain"]["max"])) == (17, 31)
    assert (round(q["dc_step"]["min"], 2), round(q["dc_step"]["max"], 2)) == (0.07, 0.12)
    assert round(q["sqnr_rho"]) == 25
    assert round(q["dither_diff"], 3) == 0.039 and q["dither_trend"] <= 0.022 and round(q["dither_dlinf"], 3) == 0.022
    assert q["dither_replays"] == {"n_pass": 42, "n": 42}
    assert round(q["dev_full_int8"], 2) == 0.21
    assert round(q["a16w8_diff"], 3) == 0.281 and round(q["a16w8_trend"], 3) == 0.118
    assert q["a16w8_trend_fail_seeds"] == [0, 2]
    assert round(q["qat16_vs_orig"], 3) == 0.350 and round(q["qat16_own"], 3) == 0.215
    assert q["qat16_fail_sessions"] == ["53/oracle"]
    assert q["a16w16_dlinf"] <= 0.001 and round(q["a16w16_diff"], 3) == 0.245 and q["a16w16_trend"] <= 0.003
    assert q["a16w16_pass"] == {"0": True, "1": True, "2": True}
    assert round(q["a16w16_kb"], 1) == 17.0 and round(q["a16w16_seeds12"], 3) == 0.007
    assert q["a16w16_worst_replay_s0"] == "53/oracle"
    assert all(v["submitted"]["agree"] for v in res["verdicts"])
    assert res["promotion_e6rs"]["submitted"]["met"]


def test_collect_stage_writes_and_copies_with_checksums(tmp_path):
    st = _promo_stages()
    q = prepared(tmp_path, st)
    _write_e6rs(q, bad=True)
    D.run_stage(q, "s19b_promotion", stages=st, subs=FAKE_SUBS, env=stub_env())
    made_up_results(q / D.SIGNED_DIR)                                     # the signed results, as JSON
    made_up_results(q, scale=2.0)                                         # the new results at the record paths
    (q / D.F19G).unlink()                                                 # not read: the rule was not met
    write(q / "reports/export/sfan_v3d_s0_fp32.onnx", "new onnx")
    write(q / "models/export/sfan_v3d_s0/quant.json", "{}")              # intermediate: never copied
    rec = D.run_stage(q, "collect", stages=st, subs=FAKE_SUBS, env=stub_env())
    assert rec["status"] == "done"
    res = json.loads((q / D.RESULT_JSON).read_text(encoding="utf-8"))
    assert res["data_unchanged"] and "not read" in res["e6rs_gate"]
    assert (q / D.RESULT_MD).read_text(encoding="utf-8").isascii()
    target = q / D.RPOS_QUANT
    sums = [line.split("  ", 1) for line in (target / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()]
    paths = {p for _, p in sums}
    for h, p in sums:
        assert D.sha256(target / p) == h
    assert {D.F7B, D.RESULT_JSON, D.RESULT_MD, "reports/export/sfan_v3d_s0_fp32.onnx", f"{D.SIGNED_DIR}/MOVED.json",
            f"{D.STATE_DIR}/manifest.json", f"{D.STATE_DIR}/promotion_e6rs.json"} <= paths
    assert not [p for p in paths if p.startswith("models/") or "/logs/" in p
                or (p.startswith(D.SIGNED_DIR) and not p.endswith("MOVED.json"))]
    assert json.loads((target / D.RESULT_JSON).read_text(encoding="utf-8"))["copied"].startswith(str(len(sums)))
    with pytest.raises(D.Refused, match="done"):
        D.run_stage(q, "collect", stages=st, subs=FAKE_SUBS, env=stub_env())
