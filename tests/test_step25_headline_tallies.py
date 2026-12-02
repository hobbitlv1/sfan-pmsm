"""Step 25: ``scripts/25_headline_tallies.py``, the tuned GRU's two 15-cell tallies and the ratio
statements for the headline form. The self-check runs on the tracked record ``reports/step17_baselines.json`` (read
only, submitted values). Every gather and collect runs on made-up run folders and made-up records in a temporary folder;
the baselines record of those worlds is a copy of the tracked one, so the submitted form is real and the new values are
chosen by the test. No real run folder is opened.

Covered: the summary rule against ``pilot.compare``; the class read from SFAN's side; the constants against the
manuscript; the self-check on the tracked record and its failures on doctored copies; gather by path without any
directory listing (values, checksums, identity match / absent / contradiction, a missing field or file, the mac
directory kept out of the record, its argument required and absolute); collect on a consistent world (no change), on a
world with a known changed class and a known new ratio range, refused (nothing written) on each doctored cross-check,
the fold-B' lsq four-target cell left unchecked, ASCII outputs and the run-folder guard."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from thermal.eval import pilot as P  # noqa: E402


def _load():
    name = "step25_headline_tallies_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "25_headline_tallies.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load()
RT = T.R                               # scripts/25_headline_retrained.py, as the tool loaded it
TRACKED = REPO / "reports" / "step17_baselines.json"
RQ = math.sqrt(1.5)
SUBMITTED_COMMIT = "b8b5bc5"
WRITING_COMMIT = "bc46e9d"


def tracked_base() -> dict:
    if not TRACKED.exists():
        pytest.skip("reports/step17_baselines.json is not in this checkout")
    return json.loads(TRACKED.read_text(encoding="utf-8"))


def write_json(path: Path, doc) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return path


def edit_json(path: Path, fn) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    fn(doc)
    write_json(path, doc)


def expand(m: float, s: float) -> list[float]:
    """Three seeds whose mean and population sd are (m, s)."""
    return [m - RQ * s, m, m + RQ * s]


# ------------------------------------------------------------------------------------------------
# made-up worlds
# ------------------------------------------------------------------------------------------------
def default_values(base: dict) -> dict:
    """New SFAN per-seed values equal to the submitted form (rbi_max expanded from the stored summaries)."""
    v = {}
    for fold in T.FOLDS:
        for start in ("f0-rest", "lsq"):
            for f in T.FIELDS:
                v[(start, fold, f)] = (expand(*T.sfan_sub_summary(base, fold, start, f)) if f == "rbi_max"
                                       else T.sfan_sub_values(base, fold, start, f))
        for f in ("pooled_mse", "linf_max"):
            v[("cold", fold, f)] = T.sfan_sub_values(base, fold, "cold", f)
    return v


def metrics_doc(ident: dict, vals: dict) -> dict:
    """A metrics.json whose ``headline_row(splits, "test")`` gives ``vals`` (needs t4_linf_max >= linf_max)."""
    assert vals["t4_linf_max"] >= vals["linf_max"]
    lin = lambda x: {"metrics": {"linf": {"max": x}}}  # noqa: E731
    return {**ident, "splits": {"test": {
        "pm": {"pooled": {"mse": vals["pooled_mse"], "bias": 0.0},
               "metrics": {"linf": {"max": vals["linf_max"]},
                           "linf_robust_after_burn_in": {"max": vals["rbi_max"]}}},
        "stator_winding": lin(vals["t4_linf_max"]), "stator_tooth": lin(0.0), "stator_yoke": lin(0.0),
        "mean4": {"pooled": {"mse": vals["t4_pooled_mse"], "mae": 0.1}}}}}


def h_cell(cid: str, fold: str, start: str, metric: str, vals: list, submitted: str, split: str, folders=None) -> dict:
    src = {"split": split, "field": metric}
    if folders is not None:
        src["folders"] = folders
    return {"id": cid, "table": "tab:rules", "fold": fold, "start": start, "metric": metric, "kind": "mean_sd",
            "submitted": submitted, "status": "ok",
            "values": {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=0)), "per_seed": list(vals)},
            "source": src}


def write_world(tmp_path: Path, base: dict, overrides: dict | None = None, absent_identity: tuple = ()) -> dict:
    """Run folders of both machines, the baselines copy, the headline, fold-B' and size-ladder records, and the
    record of 25_headline_retrained made by its own collect on them."""
    vals = default_values(base)
    vals.update(overrides or {})
    gru = {(fold, f): (expand(*T.gru_summary(base, fold, f)) if f == "rbi_max" else T.gru_values(base, fold, f))
           for fold in T.FOLDS for f in T.FIELDS}
    reports = tmp_path / "reports"
    roots = {"runs-c": tmp_path / "pc" / "runs", "runs-ab": tmp_path / "pc" / "runs_minep800",
             "f0rest-runs": tmp_path / "mac" / "runs"}
    for where in ("pc", "mac"):
        for t in T.targets(where):
            v = {f: (gru[(t.fold, f)] if t.group == "gru" else vals[(t.group, t.fold, f)])[t.seed] for f in T.FIELDS}
            ident = {k: x for k, x in t.expected().items() if k not in absent_identity}
            write_json(roots[t.root] / t.run / "metrics.json", metrics_doc(ident, v))
    w = {"vals": vals, "gru": gru, "reports": reports, "roots": roots,
         "baselines": write_json(reports / "step17_baselines.json", base)}
    w["ladder"] = write_json(reports / "step17_size_ladder.json", {"folds": {fold: {"rungs": {"default": {
        "variant": "v3d-rpos", "per_seed": {"f0-rest": [
            {"seed": s, "run": T.sfan_run(fold, "oracle-f0rest", s),
             **{f: vals[("f0-rest", fold, f)][s] for f in T.STORED_FIELDS}} for s in T.SEEDS]}}}}
        for fold in ("C", "A_prime")}})
    w["bprime"] = write_json(reports / "step25_headline_bprime.json", {
        "fold": "B_prime", "seeds": [0, 1, 2],
        "per_seed": {str(s): {**{T.BP_KEYS[f]: vals[("f0-rest", "B_prime", f)][s] for f in T.STORED_FIELDS},
                              "t4_mse_025hz": 9.9, "t4_linf_025hz": 9.9} for s in T.SEEDS},
        "folders": {str(s): {"run": T.sfan_run("B_prime", "oracle-f0rest", s),
                             "headline": {"test": {f: vals[("f0-rest", "B_prime", f)][s] for f in T.FIELDS}}}
                    for s in T.SEEDS}})
    cells = []
    for fold in T.FOLDS:
        lsq_folders = [T.sfan_run(fold, "oracle", s) for s in T.SEEDS]
        for start in ("f0-rest", "lsq", "cold"):
            for f in ("pooled_mse", "linf_max"):
                m = T.H_METRIC[f]
                cells.append(h_cell(f"rules.{start}.{m}.{fold}", fold, start, m, vals[(start, fold, f)],
                                    RT.submitted_sfan(fold, start, m), "test",
                                    lsq_folders if start == "lsq" else None))
        for f in ("t4_pooled_mse", "t4_linf_max"):
            m = T.H_METRIC[f]
            v, split = ([7.0, 7.1, 7.2], "test@0.25Hz") if fold == "B_prime" else (vals[("lsq", fold, f)], "test")
            cells.append(h_cell(f"rules.lsq.{m}.{fold}", fold, "lsq", m, v, "made-up", split, lsq_folders))
    w["headline"] = write_json(reports / "step25_headline_tables.json", {
        "variant": "v3d-rpos", "seeds": [0, 1, 2], "time": "made-up", "host": "made-up", "command": "collect",
        "cells": cells, "cross_check": {"status": "MATCH"}, "missing": [], "exit_code": 0})
    assert RT.main(["collect", "--baselines-json", str(w["baselines"]), "--headline-json", str(w["headline"]),
                    "--reports-dir", str(reports), "--tex", str(tmp_path / "absent.tex")]) == 0
    w["retrained"] = reports / "step25_headline_retrained.json"
    w["gather_pc"] = reports / "step25_tallies_gather_pc.json"
    w["gather_mac"] = reports / "step25_tallies_gather_mac.json"
    w["out_json"] = reports / f"{T.OUT_STEM}.json"
    w["out_md"] = reports / f"{T.OUT_STEM}.md"
    return w


def gather_pc(w: dict) -> int:
    return T.main(["gather", "--where", "pc", "--runs-c", str(w["roots"]["runs-c"]), "--runs-ab",
                   str(w["roots"]["runs-ab"]), "--reports-dir", str(w["reports"])])


def gather_mac(w: dict) -> int:
    return T.main(["gather", "--where", "mac", "--f0rest-runs", str(w["roots"]["f0rest-runs"]), "--reports-dir",
                   str(w["reports"])])


def collect(w: dict, **over: str) -> int:
    argv = ["collect"]
    for k in T.INPUT_KEYS:
        opt = f"--{k.replace('_', '-')}" + ("-json" if not k.startswith("gather") else "")
        argv += [opt, str(over.get(k, w[k]))]
    return T.main(argv + ["--reports-dir", str(over.get("reports", w["reports"]))])


def world(tmp_path: Path, overrides: dict | None = None) -> dict:
    w = write_world(tmp_path, tracked_base(), overrides)
    assert gather_pc(w) == 0 and gather_mac(w) == 0
    return w


def _entry(doc: dict, group: str, fold: str, seed: int) -> dict:
    return next(e for e in doc["entries"] if (e["group"], e["fold"], e["seed"]) == (group, fold, seed))


def _no_listing(monkeypatch) -> None:
    def boom(*a, **k):
        raise AssertionError("a directory was listed")

    for mod, name in ((os, "listdir"), (os, "scandir"), (os, "walk"), (Path, "iterdir"), (Path, "glob"),
                      (Path, "rglob")):
        monkeypatch.setattr(mod, name, boom)


def _git_show(commit: str) -> str:
    res = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:paper/symmetry/main.tex"], capture_output=True,
                         text=True, encoding="utf-8")
    if res.returncode != 0:
        pytest.skip(f"the manuscript of commit {commit} is not available: {res.stderr.strip()}")
    return res.stdout


# ------------------------------------------------------------------------------------------------
# the rule
# ------------------------------------------------------------------------------------------------
def _pairs():
    rng = np.random.default_rng(7)
    out = [([float(x) for x in rng.normal(m, s, 3)], [float(x) for x in rng.normal(0.0, 1.0, 3)])
           for m in (-2.0, -0.5, 0.0, 0.5, 2.0) for s in (0.0, 0.3, 1.5)]
    out += [([0.0, 2.0], [0.0, 0.0]),                 # difference equal to the threshold: tie
            ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]),       # both sds zero
            ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            ([1.0, math.nan, 2.0], [0.0, 0.0, 0.0]),  # a failed seed
            ([1.0, math.inf, 2.0], [0.0, 0.0, 0.0])]
    return out


@pytest.mark.parametrize("arm,base", _pairs())
def test_summary_rule_agrees_with_pilot_compare(arm, base):
    want = P.compare(arm, base)
    got = T.compare_summary(P.mean_sd(arm), P.mean_sd(base))
    assert got["class"] == want["class"]
    for k in ("arm_mean", "arm_sd", "base_mean", "base_sd", "diff", "threshold"):
        a, b = got[k], want[k]
        assert (math.isnan(a) and math.isnan(b)) or a == b, k


def test_class_read_from_sfans_side():
    assert [T.sfan_side(c) for c in (P.WORSE, P.BETTER, P.SAME, P.NA)] == ["better", "worse", "tie", "n/a"]
    gru_lower = P.compare([1.0, 1.0, 1.0], [2.0, 2.1, 2.2])               # the GRU lower: SFAN worse
    assert gru_lower["class"] == P.BETTER and T.sfan_side(gru_lower["class"]) == "worse"
    assert T.counts_of(["better", "tie", "better"]) == {"better": 2, "tie": 1, "worse": 0}
    assert T.fmt_like(13.97, "14") == "14" and T.fmt_like(2.36, "2.4") == "2.4" and T.fmt_like(4.0, "4.28") == "4.00"


def test_constants_against_the_manuscript():
    """Every sentence, ratio and quote fragment is on the line it names in the manuscript at writing, and in the
    submitted manuscript; every printed ratio and number is inside its fragment."""
    lines = _git_show(WRITING_COMMIT).splitlines()
    submitted = _git_show(SUBMITTED_COMMIT)
    for line, frag in T.TALLY_SENTENCES.values():
        assert frag in lines[line - 1] and frag in submitted
    for r in T.RATIOS:
        assert r.fragment in lines[r.line - 1] and r.fragment in submitted and r.printed in r.fragment, r.rid
    for frag, qs in T.QUOTES:
        assert frag in lines[599] and frag in submitted, frag
        assert all(q.printed in frag for q in qs)
    assert len(T.RATIOS) == 8 and sum(len(qs) for _, qs in T.QUOTES) == 8


# ------------------------------------------------------------------------------------------------
# the self-check
# ------------------------------------------------------------------------------------------------
def test_selfcheck_on_the_tracked_record(capsys):
    base = tracked_base()
    assert T.main(["selfcheck", "--baselines-json", str(TRACKED)]) == 0
    assert "[selfcheck] pass" in capsys.readouterr().out
    sc = T.selfcheck(base)
    assert sc["ok"], sc["failures"]
    assert sc["counts"] == {"tally_f0-rest": "better 10, tie 5, worse 0 of 15",
                            "tally_lsq": "better 9, tie 5, worse 1 of 15", "stored_classes": 24,
                            "ratio_ranges": 8, "quoted_numbers": 8}
    assert {r: sc["ratios"][r.rid]["text"] for r in T.RATIOS} == {r: r.printed for r in T.RATIOS}


def _doctor_class(b):
    b["classes"]["gru"]["folds"]["C"][T.GRU_ROW]["verdicts"]["lsq"]["t4_pooled_mse"]["class"] = "better"


def _doctor_tally(b):
    for r in b["classes"]["gru"]["folds"]["A_prime"][T.GRU_ROW]["per_seed"]["test"]:
        r["t4_linf_max"] *= 0.5


def _doctor_ratio(b):
    for r in b["classes"]["hgb"]["folds"]["C"]["hgb/ref/cold"]["per_seed"]["test"]:
        r["pooled_mse"] *= 0.5


def _doctor_rbi(b):
    b["classes"]["gru"]["folds"]["B_prime"][T.GRU_ROW]["test"]["rbi_max"]["mean"] = 1.0


@pytest.mark.parametrize("doctor,message", [(_doctor_class, "stored class gru/hpobest/oracle C t4_pooled_mse"),
                                            (_doctor_tally, "tally against f0-rest"),
                                            (_doctor_ratio, "ratio stateless_vs_cold_977"),
                                            (_doctor_rbi, "tally against f0-rest")])
def test_selfcheck_fails_on_a_doctored_copy(tmp_path, capsys, doctor, message):
    base = tracked_base()
    doctor(base)
    p = write_json(tmp_path / "reports" / "step17_baselines.json", base)
    assert T.main(["selfcheck", "--baselines-json", str(p)]) == 1
    out = capsys.readouterr().out
    assert "[selfcheck] FAILED" in out and message in out


# ------------------------------------------------------------------------------------------------
# gather
# ------------------------------------------------------------------------------------------------
def test_gather_reads_by_path_with_right_values_and_checksums(tmp_path, monkeypatch):
    w = write_world(tmp_path, tracked_base())
    _no_listing(monkeypatch)
    assert gather_pc(w) == 0 and gather_mac(w) == 0
    monkeypatch.undo()
    for where, n in (("pc", 18), ("mac", 6)):
        doc = json.loads(w[f"gather_{where}"].read_text(encoding="utf-8"))
        assert (doc["plan"], doc["stage"], doc["where"], doc["variant"]) == ("71.27", "gather", where, "v3d-rpos")
        assert len(doc["entries"]) == n
        for t in T.targets(where):
            e = _entry(doc, t.group, t.fold, t.seed)
            want = w["gru"] if t.group == "gru" else None
            for f in T.FIELDS:
                v = (want[(t.fold, f)] if want else w["vals"][(t.group, t.fold, f)])[t.seed]
                assert e["test"][f] == v, (t.run, f)
            path = w["roots"][t.root] / t.run / "metrics.json"
            assert e["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            assert e["path"].endswith(f"/{t.run}/metrics.json") and e["run"] == t.run
            assert {k: x["status"] for k, x in e["identity"].items()} == {k: "match" for k in T.IDENTITY}
            assert e["identity"]["seed"]["value"] == t.seed


def test_gather_mac_keeps_the_directory_out_of_the_record(tmp_path):
    w = world(tmp_path)
    text = w["gather_mac"].read_text(encoding="utf-8")
    d = w["roots"]["f0rest-runs"]
    assert str(d) not in text and d.as_posix() not in text and str(d.resolve()) not in text
    doc = json.loads(text)
    assert doc["roots"] == {"f0rest-runs": "<f0rest-runs>"} and "--f0rest-runs <f0rest-runs>" in doc["command"]
    assert _entry(doc, "f0-rest", "C", 0)["path"] == \
        "<f0rest-runs>/sfan__v3d-rpos__C__oracle-f0rest__dg-slew1__s0/metrics.json"


def test_gather_records_absent_identity_fields(tmp_path):
    w = write_world(tmp_path, tracked_base(), absent_identity=("init", "variant"))
    assert gather_pc(w) == 0
    e = _entry(json.loads(w["gather_pc"].read_text(encoding="utf-8")), "gru", "B_prime", 2)
    assert e["identity"]["init"] == {"status": "absent"} and e["identity"]["variant"] == {"status": "absent"}
    assert e["identity"]["fold"] == {"status": "match", "value": "B_prime"}


def _contradiction(w):
    p = w["roots"]["runs-c"] / T.sfan_run("C", "oracle", 1) / "metrics.json"
    edit_json(p, lambda d: d.update(fold="A_prime"))
    return "fold 'A_prime' contradicts the folder name"


def _seed_contradiction(w):
    p = w["roots"]["runs-c"] / T.gru_run("A_prime", 2) / "metrics.json"
    edit_json(p, lambda d: d.update(seed="2"))
    return "seed '2' contradicts the folder name"


def _missing_rbi(w):
    p = w["roots"]["runs-ab"] / T.sfan_run("B_prime", "oracle", 0) / "metrics.json"
    edit_json(p, lambda d: d["splits"]["test"]["pm"]["metrics"].pop("linf_robust_after_burn_in"))
    return "field rbi_max missing or not finite"


def _null_mse(w):
    p = w["roots"]["runs-c"] / T.gru_run("C", 0) / "metrics.json"
    edit_json(p, lambda d: d["splits"]["test"]["pm"]["pooled"].update(mse=None))
    return "field pooled_mse missing or not finite"


def _missing_mean4(w):
    p = w["roots"]["runs-ab"] / T.sfan_run("A_prime", "oracle", 2) / "metrics.json"
    edit_json(p, lambda d: d["splits"]["test"].pop("mean4"))
    return "headline_row failed"


def _missing_file(w):
    (w["roots"]["runs-c"] / T.gru_run("B_prime", 1) / "metrics.json").unlink()
    return "metrics.json not read"


@pytest.mark.parametrize("doctor", [_contradiction, _seed_contradiction, _missing_rbi, _null_mse, _missing_mean4,
                                    _missing_file])
def test_gather_pc_refuses_and_writes_nothing(tmp_path, capsys, doctor):
    w = write_world(tmp_path, tracked_base())
    message = doctor(w)
    assert gather_pc(w) == 1
    out = capsys.readouterr().out
    assert "REFUSED" in out and message in out
    assert not w["gather_pc"].exists()


def test_gather_mac_refuses_a_contradiction_and_needs_an_absolute_directory(tmp_path, capsys):
    w = write_world(tmp_path, tracked_base())
    p = w["roots"]["f0rest-runs"] / T.sfan_run("A_prime", "oracle-f0rest", 0) / "metrics.json"
    edit_json(p, lambda d: d.update(init="oracle"))
    assert gather_mac(w) == 1
    assert "init 'oracle' contradicts the folder name" in capsys.readouterr().out
    assert T.main(["gather", "--where", "mac", "--reports-dir", str(w["reports"])]) == 1
    assert T.main(["gather", "--where", "mac", "--f0rest-runs", "relative/runs", "--reports-dir",
                   str(w["reports"])]) == 1
    assert T.main(["gather", "--where", "pc", "--f0rest-runs", str(w["roots"]["f0rest-runs"]), "--reports-dir",
                   str(w["reports"])]) == 1
    out = capsys.readouterr().out
    assert "needs --f0rest-runs" in out and "must be an absolute directory" in out and "belongs to --where mac" in out
    assert not w["gather_mac"].exists() and not w["gather_pc"].exists()


# ------------------------------------------------------------------------------------------------
# collect
# ------------------------------------------------------------------------------------------------
def test_collect_on_an_unchanged_world_lists_no_change(tmp_path):
    w = world(tmp_path)
    assert collect(w) == 0
    rec = json.loads(w["out_json"].read_text(encoding="utf-8"))
    assert (rec["plan"], rec["variant"], rec["stage"]) == ("71.27", "v3d-rpos", "collect")
    assert rec["changed"] == []
    assert all(c["status"] == "pass" for c in rec["cross_checks"]) and len(rec["cross_checks"]) == 5
    for s in T.STARTS:
        assert len(rec["tallies"][s]["cells"]) == 15
        assert rec["tallies"][s]["counts"]["new"] == T.SUBMITTED_COUNTS[s] == rec["tallies"][s]["counts"]["printed"]
    assert [r["new"]["text"] for r in rec["ratios"]] == [r.printed for r in T.RATIOS]
    assert all(n["same"] for q in rec["quotes_line_600"] for n in q["numbers"])
    assert "0.25 Hz" in rec["cross_checks"][2]["note"]
    assert rec["retrained_record_check"]["f0-rest"].startswith("6 rotor cells: class, means and sds")
    assert rec["retrained_record_check"]["lsq"].startswith("6 rotor cells: the record stores only the word")


def test_collect_with_a_known_changed_class_and_ratio_range(tmp_path):
    """The declared start on B' at 4.40 +- 0.08 K worst case: the GRU's 3.87 +- 0.45 K is now lower beyond the
    threshold (tie -> worse from SFAN's side). The declared start's rotor MSE at 0.5 K^2 on every fold: the tuned
    GRU's ratio becomes 2.7--3.1 (B' and A'), the cold-start ratios stay."""
    over = {("f0-rest", "B_prime", "linf_max"): [4.3, 4.4, 4.5]}
    over.update({("f0-rest", f, "pooled_mse"): [0.5, 0.5, 0.5] for f in T.FOLDS})
    w = world(tmp_path, over)
    assert collect(w) == 0
    rec = json.loads(w["out_json"].read_text(encoding="utf-8"))
    cells = {(c["fold"], c["field"]): c for c in rec["tallies"]["f0-rest"]["cells"]}
    c = cells[("B_prime", "linf_max")]
    assert (c["class_submitted"], c["class_new"], c["mark"]) == ("tie", "worse", "CHANGED")
    assert c["new"]["class_baseline_side"] == P.BETTER and c["new"]["diff"] < -c["new"]["threshold"]
    assert math.isclose(c["new"]["sfan_mean"], 4.4) and c["sfan_new_per_seed"] == [4.3, 4.4, 4.5]
    assert [k for k, x in cells.items() if x["changed"]] == [("B_prime", "linf_max")]
    counts = rec["tallies"]["f0-rest"]["counts"]
    assert counts["new"] == {"better": 10, "tie": 4, "worse": 1} and not counts["same"]
    assert counts["per_fold"]["B_prime"]["new"] == {"better": 4, "tie": 0, "worse": 1}
    assert rec["tallies"]["lsq"]["counts"]["same"]
    ratios = {r["id"]: r for r in rec["ratios"]}
    g = ratios["gru_tuned_vs_declared_977"]
    assert g["new"]["text"] == "2.7--3.1" and not g["same"]
    assert (g["new"]["min"]["fold"], g["new"]["max"]["fold"]) == ("B_prime", "A_prime")
    assert g["new"]["min"]["row"] == g["new"]["max"]["row"] == T.GRU_ROW
    assert (g["submitted_form"]["min"]["fold"], g["submitted_form"]["max"]["fold"]) == ("A_prime", "C")
    assert ratios["tcn_cold_vs_cold_602"]["same"] and ratios["stateless_vs_cold_977"]["same"]
    q = {n["printed"] + "@" + n["cell"]: n for x in rec["quotes_line_600"] for n in x["numbers"]}
    assert q["4.28@B' | rotor worst case | SFAN v3d f0-rest | mean over seeds"]["new_printed"] == "4.40"
    assert q["4.96@B' | rotor worst case | SFAN v3d lsq | mean over seeds"]["same"]
    assert "tally against f0-rest, B' | rotor worst case | against f0-rest: tie -> worse" in rec["changed"]
    assert "ratio gru_tuned_vs_declared_977 (line 977): 1.5--3.0 -> 2.7--3.1" in rec["changed"]
    md = w["out_md"].read_text(encoding="utf-8")
    assert "| CHANGED |" in md and "2.7--3.1" in md


def _shift(where, group, fold, seed, field, delta, message):
    def f(w):
        edit_json(w[f"gather_{where}"], lambda d: _entry(d, group, fold, seed)["test"].update(
            {field: _entry(d, group, fold, seed)["test"][field] + delta}))
        return message
    return f


def _bp_entry(w):
    edit_json(w["bprime"], lambda d: d["per_seed"]["0"].update(pm_mse_2hz=d["per_seed"]["0"]["pm_mse_2hz"] + 0.01))
    return "fold-B' record seed 0"


def _retrained_word(w):
    name = RT.cell_name(("B_prime", RT.MEASURED, RT.GRU_T, "pm_linf")) + " | against lsq"

    def fn(d):
        c = next(x for x in d["lsq_comparisons"] if x["cell"] == name)
        c["new"] = "tie" if c["new"] != "tie" else "better"
    edit_json(w["retrained"], fn)
    return "against lsq (new)"


def _retrained_mean(w):
    name = RT.cell_name(("C", RT.MEASURED, RT.GRU_T, "pm_mse"))

    def fn(d):
        r = next(x for x in d["verdict_cells"] if x["cell"] == name)["rows"][0]["new"]
        r["sfan_mean"] += 0.01
    edit_json(w["retrained"], fn)
    return "sfan_mean"


def _gather_identity(w):
    edit_json(w["gather_pc"], lambda d: _entry(d, "lsq", "C", 0)["identity"].update(
        fold={"status": "match", "value": "A_prime"}))
    return "identity fold"


def _gather_missing(w):
    edit_json(w["gather_mac"], lambda d: d["entries"].remove(_entry(d, "f0-rest", "A_prime", 2)))
    return "no entry ('f0-rest', 'A_prime', 2)"


def _ladder_variant(w):
    edit_json(w["ladder"], lambda d: d["folds"]["C"]["rungs"]["default"].update(variant="v3d"))
    return "rung default variant 'v3d'"


def _headline_folders(w):
    def fn(d):
        c = next(x for x in d["cells"] if x["id"] == "rules.lsq.pm_mse.A_prime")
        c["source"]["folders"] = list(reversed(c["source"]["folders"]))
    edit_json(w["headline"], fn)
    return "source folders"


DOCTORS = {
    "gru_rbi_summary": _shift("pc", "gru", "C", 0, "rbi_max", 0.5, "GRU C rbi_max: gathered mean / sd"),
    "gru_four_target": _shift("pc", "gru", "A_prime", 1, "t4_pooled_mse", 0.01, "GRU A_prime t4_pooled_mse seed 1"),
    "lsq_rotor_bprime": _shift("pc", "lsq", "B_prime", 2, "linf_max", 0.01,
                               "lsq B_prime linf_max (rules.lsq.pm_linf.B_prime) seed 2"),
    "lsq_four_target_aprime": _shift("pc", "lsq", "A_prime", 0, "t4_linf_max", 0.01,
                                     "lsq A_prime t4_linf_max (rules.lsq.t4_linf.A_prime) seed 0"),
    "declared_vs_ladder": _shift("mac", "f0-rest", "C", 1, "t4_pooled_mse", 0.01,
                                 "f0-rest C t4_pooled_mse (size ladder) seed 1"),
    "bprime_record": _bp_entry,
    "retrained_lsq_word": _retrained_word,
    "retrained_mean": _retrained_mean,
    "gather_identity": _gather_identity,
    "gather_missing_entry": _gather_missing,
    "ladder_variant": _ladder_variant,
    "headline_folders": _headline_folders,
}


@pytest.mark.parametrize("what", sorted(DOCTORS))
def test_collect_refuses_each_doctored_cross_check(tmp_path, capsys, what):
    w = world(tmp_path)
    message = DOCTORS[what](w)
    capsys.readouterr()
    assert collect(w) == 1
    out = capsys.readouterr().out
    assert "[collect] REFUSED" in out and message in out, out
    assert not w["out_json"].exists() and not w["out_md"].exists()


def test_collect_refuses_on_a_failed_selfcheck(tmp_path, capsys):
    w = world(tmp_path)
    edit_json(w["baselines"], _doctor_class)
    assert collect(w) == 1
    assert "the self-check failed" in capsys.readouterr().out
    assert not w["out_json"].exists()


def test_collect_leaves_the_bprime_lsq_four_target_cell_unchecked(tmp_path):
    """On B' the headline record holds the 0.25 Hz value: a gathered 2 Hz value that differs from it is no error."""
    w = world(tmp_path)
    _shift("pc", "lsq", "B_prime", 0, "t4_pooled_mse", 0.5, "")(w)
    assert collect(w) == 0
    rec = json.loads(w["out_json"].read_text(encoding="utf-8"))
    note = rec["cross_checks"][2]["note"]
    assert "rules.lsq.t4_mse.B_prime: not compared (the cell's source split 'test@0.25Hz'" in note
    assert "rules.lsq.t4_linf.B_prime: not compared" in note


def test_outputs_are_ascii_and_no_run_folder_is_accepted(tmp_path, capsys):
    w = world(tmp_path)
    assert collect(w) == 0
    for p in (w["out_json"], w["out_md"], w["gather_pc"], w["gather_mac"]):
        assert p.read_bytes().isascii(), p.name
    assert not list(w["reports"].glob("*.tmp*"))
    assert collect(w, reports=str(w["reports"] / "runs_x")) == 1
    assert T.main(["gather", "--where", "pc", "--runs-c", str(w["roots"]["runs-c"]), "--runs-ab",
                   str(w["roots"]["runs-ab"]), "--reports-dir", str(w["reports"] / "runs")]) == 1
    assert capsys.readouterr().out.count("this tool opens no run folder") == 2
    assert not (w["reports"] / "runs_x").exists() and not (w["reports"] / "runs").exists()
