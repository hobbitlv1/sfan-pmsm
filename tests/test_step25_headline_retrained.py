"""Step 25: ``scripts/25_headline_retrained.py``, tab:retrained for the headline form. Made-up records
only: a made-up baselines record built from the submitted table as printed (three seeds per cell with the printed mean
and population sd, the stored verdicts by ``pilot.compare``) and a made-up headline-tables record, both in a temporary
folder, the tool pointed at them by its path options. Two tests read the manuscript of two commits (``git show``) to
check the constants copied from it; one runs the self-check on the tracked record ``reports/step17_baselines.json``
(read only). No run folder is opened.

Covered: the constants against the submitted manuscript, the self-check on a consistent made-up world and its failure
when one stored value or one stored class changes, collect refused on a failed self-check and on each refusal condition
of the headline-tables record (nothing written), designed better / tie / worse cells with their words and thresholds,
the exact list of changed cells, marks and claims, the counting sentences recomputed with their lines, the claim forms,
ASCII outputs, and that nothing under a made-up ``reports/runs`` folder is opened or accepted."""

from __future__ import annotations

import importlib.util
import json
import math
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
    name = "step25_headline_retrained_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "25_headline_retrained.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load()
R = math.sqrt(1.5)
LABELS = {"f0-rest": "made-up SFAN f0-rest", "lsq": "made-up SFAN lsq", "cold": "made-up SFAN cold"}
SUBMITTED_COMMIT = "b8b5bc5"          # the files of the submission
WRITING_COMMIT = "1871a42"            # the manuscript whose lines the constants SENTENCES name


# ------------------------------------------------------------------------------------------------
# made-up records
# ------------------------------------------------------------------------------------------------
def seeds_of(text: str) -> list[float]:
    """Three seeds whose mean and population sd are the printed 'm +- s'."""
    m, s = (float(x) for x in text.split(" +- "))
    return [m - R * s, m, m + R * s]


def _rows(values: dict[str, list[float]]) -> list[dict]:
    return [{"seed": i, "run": f"made_up__s{i}", **{T.FIELD[m]: v[i] for m, v in values.items()}} for i in range(3)]


def made_up_baselines() -> dict:
    """A baselines record whose per-seed values give every printed cell of the submitted table."""
    sfan = {f: {s: {m: seeds_of(T.submitted_sfan(f, s, m)) for m in T.METRICS} for s in T.STARTS} for f in T.FOLDS}
    rows: dict[tuple[str, str], dict[str, list[float]]] = {}
    for (fold, cls, metric), (_, _, _, cols) in T.SUBMITTED_ROWS.items():
        for col, (value, _) in zip(T.columns_of(cls), cols):
            if " / " in value:
                for key, v in zip(col.value_rows[cls], value.split(" / ")):
                    rows.setdefault((fold, key), {})[metric] = [float(v)] * 3
            else:
                for key in col.verdict_rows[cls]:
                    rows.setdefault((fold, key), {})[metric] = seeds_of(value)
    classes: dict = {}
    for (fold, key), vals in rows.items():
        comps = ("f0-rest", "lsq") if key.endswith("/oracle") else ("cold",)
        verdicts = {c: {T.FIELD[m]: P.compare(vals[m], sfan[fold][c][m]) for m in T.METRICS} for c in comps}
        classes.setdefault(key.split("/")[0], {"folds": {}})["folds"].setdefault(fold, {})[key] = {
            "key": key, "per_seed": {"test": _rows(vals)}, "verdicts": verdicts}
    return {"folds": list(T.FOLDS), "seeds": list(T.SEEDS), "pending": [],
            "sfan": {"labels": dict(LABELS),
                     "folds": {f: {"per_seed": {LABELS[s]: {"test": _rows(sfan[f][s])} for s in T.STARTS}}
                               for f in T.FOLDS}},
            "classes": classes}


def made_up_headline(base: dict, overrides: dict | None = None) -> dict:
    """A headline-tables record: the rotor cells of the start-rule table with the given per-seed values (default: the
    submitted form's), plus one four-target cell that the tool must ignore."""
    overrides = overrides or {}
    cells = []
    for fold in T.FOLDS:
        for start in T.STARTS:
            for metric in T.METRICS:
                k = (fold, start, metric)
                rows = base["sfan"]["folds"][fold]["per_seed"][LABELS[start]]["test"]
                vals = list(overrides.get(k, [r[T.FIELD[metric]] for r in rows]))
                m, s = float(np.mean(vals)), float(np.std(vals, ddof=0))
                cells.append({"id": f"rules.{start}.{metric}.{fold}", "table": "tab:rules", "fold": fold,
                              "start": start, "metric": metric, "kind": "mean_sd", "submitted": T.submitted_sfan(*k),
                              "status": "ok", "values": {"mean": m, "sd": s, "per_seed": vals},
                              "printed": f"{m:.2f} +- {s:.2f}", "source": {"file": "made-up"}})
    cells.append({"id": "rules.f0-rest.t4_mse.C", "fold": "C", "start": "f0-rest", "metric": "t4_mse", "status": "ok",
                  "values": {"mean": 9.0, "sd": 0.0, "per_seed": [9.0, 9.0, 9.0]}})
    return {"variant": "v3d-rpos", "seeds": [0, 1, 2], "time": "made-up", "host": "made-up", "command": "collect",
            "cells": cells, "cross_check": {"status": "MATCH"}, "missing": [], "exit_code": 0}


def write_json(path: Path, doc: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return path


def world(tmp_path: Path, overrides: dict | None = None) -> dict[str, Path]:
    base = made_up_baselines()
    reports = tmp_path / "reports"
    return {"base": write_json(reports / "step17_baselines.json", base),
            "head": write_json(reports / "step25_headline_tables.json", made_up_headline(base, overrides)),
            "reports": reports, "out_json": reports / f"{T.OUT_STEM}.json", "out_md": reports / f"{T.OUT_STEM}.md"}


def collect(w: dict[str, Path], tex: Path | None = None) -> int:
    argv = ["collect", "--baselines-json", str(w["base"]), "--headline-json", str(w["head"]),
            "--reports-dir", str(w["reports"]), "--tex", str(tex if tex is not None else w["reports"] / "no.tex")]
    return T.main(argv)


def _git_show(commit: str) -> str:
    res = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:paper/symmetry/main.tex"], capture_output=True,
                         text=True, encoding="utf-8")
    if res.returncode != 0:
        pytest.skip(f"the manuscript of commit {commit} is not available: {res.stderr.strip()}")
    return res.stdout


# ------------------------------------------------------------------------------------------------
# the constants
# ------------------------------------------------------------------------------------------------
def test_constants_against_the_submitted_manuscript():
    """Every row of tab:retrained (values, words, bold marks) is the text of the submitted main.tex, in order; every
    sentence fragment is in it, and in the manuscript of the writing commit on the line the constant names."""
    tex = _git_show(SUBMITTED_COMMIT)
    block = tex[tex.index("\\label{tab:retrained}"):]
    block = block[:block.index("\\end{tabularx}")]
    got = [ln.strip() for ln in block.splitlines()
           if ln.startswith(("rotor MSE &", "worst case &", "\\quad verdict &"))]

    def L(s: str) -> str:
        return s.replace(" +- ", " $\\pm$ ")

    want = []
    for fold in T.FOLDS:
        for cls in T.CLASSES:
            for metric in T.METRICS:
                sf, bold, lsq, cols = T.SUBMITTED_ROWS[(fold, cls, metric)]
                pad = ["---"] * (len(T.COLUMNS) - len(cols))
                first = f"\\textbf{{{L(sf)}}}" if bold else L(sf)
                want.append(" & ".join([T.METRIC_TEXT[metric], first, L(lsq) if lsq else "---",
                                        *[L(v) for v, _ in cols], *pad]) + " \\\\")
                want.append(" & ".join(["\\quad verdict", "reference", "---", *[w for _, w in cols], *pad]) + " \\\\")
    assert got == want
    header = [c.label for c in T.COLUMNS]
    assert " & ".join(f"\\textbf{{{h}}}" for h in ["SFAN v3d", "SFAN v3d, lsq", *header]) in tex
    lines = _git_show(WRITING_COMMIT).splitlines()
    for s in T.SENTENCES:
        assert s.fragment in tex, s.sid
        assert s.fragment in lines[s.line - 1], s.sid
    assert len(T.SUBMITTED_ROWS) == 12 and sum(len(v[3]) for v in T.SUBMITTED_ROWS.values()) == 78


def test_claim_forms():
    k1 = ("C", T.ZERO, T.RF, "pm_mse")
    k2 = ("A_prime", T.ZERO, T.RF, "pm_linf")
    k3 = ("A_prime", T.ZERO, T.HGB, "pm_linf")
    words = {k1: "worse", k2: "better", k3: "mixed (hgb/ref/cold: better; hgb/tuned/cold: tie)"}
    cells = (k1, k2, k3)
    assert T.claim_text("tally", cells, words) == "worse 1, tie 0, better 1, mixed 1 of 3"
    assert T.claim_text("count:better", cells, words) == "better 1 of 3"
    assert T.claim_text("where:better", cells, words) == f"A' | zero | {T.RF} | worst case"
    assert T.claim_text("where:tie", cells, words) == "none"
    assert T.claim_text("rows:better", cells, words) == "A' | zero | worst case"
    assert T.combine({"a": "tie", "b": "tie"}) == "tie"
    assert T.combine({"a": "tie", "b": "worse"}) == "mixed (a: tie; b: worse)"


# ------------------------------------------------------------------------------------------------
# the self-check
# ------------------------------------------------------------------------------------------------
def test_selfcheck_passes_on_a_consistent_made_up_world(tmp_path, capsys):
    w = world(tmp_path)
    assert T.main(["selfcheck", "--baselines-json", str(w["base"])]) == 0
    assert "[selfcheck] pass" in capsys.readouterr().out
    sc = T.selfcheck(json.loads(w["base"].read_text(encoding="utf-8")))
    assert sc["ok"] and sc["counts"] == {"record_classes": 120, "sfan_cells": 18, "baseline_values": 78,
                                         "verdict_cells": 78, "bold_marks": 12, "rf_fixed_equals_searched": 6,
                                         "sentence_claims": 15}
    assert not list(w["reports"].glob(f"{T.OUT_STEM}*"))                     # the self-check writes nothing


def test_selfcheck_fails_when_one_stored_value_changes(tmp_path, capsys):
    w = world(tmp_path)
    base = json.loads(w["base"].read_text(encoding="utf-8"))
    e = base["classes"]["gru"]["folds"]["C"]["gru/hpobest/cold"]
    e["per_seed"]["test"][2]["linf_max"] += 1.0                  # 29.08 +- 1.44 -> 29.41 +- 1.86: value and word
    write_json(w["base"], base)
    assert T.main(["selfcheck", "--baselines-json", str(w["base"])]) == 1
    out = capsys.readouterr().out
    assert f"value C | zero | {T.GRU_T} | worst case" in out
    assert "record consistency: gru/hpobest/cold C pm_linf against cold" in out


def test_selfcheck_fails_when_one_stored_class_changes(tmp_path, capsys):
    w = world(tmp_path)
    base = json.loads(w["base"].read_text(encoding="utf-8"))
    base["classes"]["lstm"]["folds"]["A_prime"]["lstm/ref/oracle"]["verdicts"]["lsq"]["pooled_mse"]["class"] = "better"
    write_json(w["base"], base)
    assert T.main(["selfcheck", "--baselines-json", str(w["base"])]) == 1
    assert "record consistency: lstm/ref/oracle A' pm_mse against lsq" in capsys.readouterr().out


def test_selfcheck_on_the_tracked_record():
    """The self-check on the stored record of this worktree (read only): every cell and mark reproduced."""
    path = REPO / "reports" / "step17_baselines.json"
    if not path.exists():
        pytest.skip("reports/step17_baselines.json is not in this checkout")
    sc = T.selfcheck(json.loads(path.read_text(encoding="utf-8")))
    assert sc["ok"], sc["failures"]


# ------------------------------------------------------------------------------------------------
# collect: refusals
# ------------------------------------------------------------------------------------------------
def test_collect_refuses_on_a_failed_selfcheck(tmp_path, capsys):
    w = world(tmp_path)
    base = json.loads(w["base"].read_text(encoding="utf-8"))
    base["sfan"]["folds"]["B_prime"]["per_seed"][LABELS["cold"]]["test"][1]["pooled_mse"] += 1.0
    write_json(w["base"], base)
    assert collect(w) == 1
    assert "the self-check failed" in capsys.readouterr().out
    assert not w["out_json"].exists() and not w["out_md"].exists()


def _cell(doc: dict, cid: str) -> dict:
    return next(c for c in doc["cells"] if c["id"] == cid)


REFUSALS = {
    "exit_code": lambda d: d.update(exit_code=3),
    "missing": lambda d: d.update(missing=["sota.B_prime.f0-rest.window"]),
    "cross_check": lambda d: d["cross_check"].update(status="MISMATCH"),
    "cell_status": lambda d: _cell(d, "rules.lsq.pm_linf.A_prime").update(status="missing"),
    "cell_absent": lambda d: d["cells"].remove(_cell(d, "rules.cold.pm_mse.B_prime")),
    "two_seeds": lambda d: _cell(d, "rules.f0-rest.pm_mse.C")["values"].update(per_seed=[0.5, 0.6]),
    "null_seed": lambda d: _cell(d, "rules.f0-rest.pm_mse.C")["values"].update(per_seed=[0.5, None, 0.6]),
    "variant": lambda d: d.update(variant="v3d"),
    "wrong_submitted": lambda d: _cell(d, "rules.f0-rest.pm_linf.B_prime").update(submitted="4.40 +- 0.09"),
    "mean_off": lambda d: _cell(d, "rules.cold.pm_linf.C")["values"].update(mean=31.0),
}


@pytest.mark.parametrize("what", sorted(REFUSALS))
def test_collect_refuses_on_each_condition_of_the_headline_record(tmp_path, capsys, what):
    w = world(tmp_path)
    head = json.loads(w["head"].read_text(encoding="utf-8"))
    REFUSALS[what](head)
    write_json(w["head"], head)
    assert collect(w) == 1
    assert "REFUSED" in capsys.readouterr().out
    assert not w["out_json"].exists() and not w["out_md"].exists()


# ------------------------------------------------------------------------------------------------
# collect: the cells
# ------------------------------------------------------------------------------------------------
NEW_COLD_C = {("C", "cold", "pm_mse"): [5.0, 5.0, 5.0], ("C", "cold", "pm_linf"): [29.0, 29.5, 30.0]}


def _verdict(rec: dict, name: str) -> dict:
    return next(c for c in rec["verdict_cells"] if c["cell"] == name)


def test_collect_designed_cells_words_thresholds_and_changes(tmp_path):
    """New SFAN cold values on fold C: a tie, a worse and a better cell with their thresholds; exactly the cells,
    marks and claims that change are listed."""
    w = world(tmp_path, NEW_COLD_C)
    assert collect(w) == 0
    rec = json.loads(w["out_json"].read_text(encoding="utf-8"))
    sd_new = float(np.std([29.0, 29.5, 30.0]))
    tie = _verdict(rec, f"C | zero | {T.GRU_T} | worst case")                 # 29.08 +- 1.44 against 29.50 +- 0.41
    assert (tie["new"], tie["submitted"], tie["same"]) == ("tie", "better", False)
    r = tie["rows"][0]["new"]
    assert math.isclose(r["threshold"], 1.44, abs_tol=1e-9) and math.isclose(r["diff"], 29.08 - 29.5, abs_tol=1e-9)
    assert math.isclose(r["sfan_sd"], sd_new, abs_tol=1e-12) and r["class"] == P.SAME
    assert tie["rows"][0]["submitted_form"]["class"] == P.BETTER
    worse = _verdict(rec, f"C | zero | {T.GRU_F} | worst case")               # 38.95 +- 2.99
    assert worse["new"] == "worse" and math.isclose(worse["rows"][0]["new"]["threshold"], 2.99, abs_tol=1e-9)
    better = _verdict(rec, f"C | zero | {T.RF} | worst case")                 # 22.93 +- 0.35: SFAN's sd is larger
    assert better["new"] == "better" and [x["row"] for x in better["rows"]] == list(T.RF_ROWS)
    assert all(math.isclose(x["new"]["threshold"], sd_new, abs_tol=1e-12) for x in better["rows"])
    hgb = _verdict(rec, f"C | zero | {T.HGB} | worst case")                   # single models: SFAN's sd alone
    assert hgb["new"] == "better" and all(math.isclose(x["new"]["threshold"], sd_new) for x in hgb["rows"])
    became_worse = _verdict(rec, f"C | zero | {T.LSTM_T} | rotor MSE")        # 10.46 +- 3.26 against 5.00 +- 0.00
    assert (became_worse["new"], became_worse["submitted"]) == ("worse", "tie")
    assert rec["changed"] == [
        "SFAN cell C | zero | SFAN v3d | rotor MSE: 7.88 +- 0.19 -> 5.00 +- 0.00",
        "SFAN cell C | zero | SFAN v3d | worst case: 30.56 +- 0.05 -> 29.50 +- 0.41",
        f"verdict C | zero | {T.LSTM_T} | rotor MSE: tie -> worse",
        f"verdict C | zero | {T.GRU_T} | worst case: better -> tie",
        f"verdict C | zero | {T.EWMA} | worst case: better -> tie",
        "bold C | zero | SFAN v3d | rotor MSE: False -> True",
        "sentence lstm_mse (line 602), tally against class: worse 11, tie 1, better 0 of 12 -> "
        "worse 12, tie 0, better 0 of 12",
        f"sentence lstm_mse (line 602), where:tie against class: C | zero | {T.LSTM_T} | rotor MSE -> none",
        "sentence discussion_five_of_eight (line 977), count:better against class: better 5 of 8 -> better 3 of 8"]
    assert all(c["same"] for c in rec["sfan_cells"] if c["fold"] != "C" or c["class"] != T.ZERO)
    assert rec["selfcheck"]["status"] == "pass"
    assert rec["headline_record"]["cross_check_status"] == "MATCH"


def test_collect_with_unchanged_values_lists_no_change(tmp_path):
    w = world(tmp_path)
    assert collect(w) == 0
    rec = json.loads(w["out_json"].read_text(encoding="utf-8"))
    assert rec["changed"] == []
    assert len(rec["sfan_cells"]) == 18 and len(rec["verdict_cells"]) == 78 and len(rec["bold"]) == 12
    assert sum(len(s["claims"]) for s in rec["sentences"]) == 15
    assert all(c["printed"] == c["submitted_form"] == c["new"] for s in rec["sentences"] for c in s["claims"])


def test_collect_counting_sentence_with_its_line(tmp_path):
    """A counting sentence is recomputed and its line found in the manuscript given by --tex."""
    w = world(tmp_path, {("C", "f0-rest", "pm_mse"): [9.0, 9.0, 9.0]})       # four measured columns now better
    s_lstm = next(s for s in T.SENTENCES if s.sid == "lstm_mse")
    s_none = next(s for s in T.SENTENCES if s.sid == "discussion_none_better")
    tex = tmp_path / "made_up.tex"
    tex.write_text("first line\n\nxx " + s_none.fragment + " yy\n" + s_lstm.fragment + "\n", encoding="utf-8")
    assert collect(w, tex) == 0
    rec = json.loads(w["out_json"].read_text(encoding="utf-8"))
    by = {s["id"]: s for s in rec["sentences"]}
    assert by["discussion_none_better"]["lines_found"] == [3] and by["lstm_mse"]["lines_found"] == [4]
    assert by["tcn"]["lines_found"] == []
    c = by["discussion_none_better"]["claims"][0]
    assert c["printed"] == c["submitted_form"] == "none" and not c["same"]
    # against 9.00 +- 0.00: the GRUs and LSTMs lower beyond their own sds, the TCN (13.79 +- 3.09) worse
    assert c["new"] == "; ".join(f"C | measured | {col} | rotor MSE" for col in (T.GRU_F, T.GRU_T, T.LSTM_F, T.LSTM_T))
    tally = by["lstm_mse"]["claims"][0]
    assert (tally["printed"], tally["new"]) == ("worse 11, tie 1, better 0 of 12", "worse 9, tie 1, better 2 of 12")
    md = w["out_md"].read_text(encoding="utf-8")
    assert "### discussion_none_better (line 977 at writing; found now: 3)" in md
    assert "### tcn (line 602 at writing; found now: not found)" in md


def test_collect_without_a_manuscript_gives_no_lines(tmp_path):
    w = world(tmp_path)
    assert collect(w, tmp_path / "absent.tex") == 0
    rec = json.loads(w["out_json"].read_text(encoding="utf-8"))
    assert all(s["lines_found"] is None for s in rec["sentences"])


def test_outputs_are_ascii(tmp_path):
    w = world(tmp_path, NEW_COLD_C)
    assert collect(w) == 0
    for p in (w["out_json"], w["out_md"]):
        assert p.read_bytes().isascii(), p.name
    assert not list(w["reports"].glob("*.tmp*"))


def test_nothing_under_a_run_folder_is_opened(tmp_path, monkeypatch, capsys):
    w = world(tmp_path, NEW_COLD_C)
    runs = w["reports"] / "runs"
    fake = runs / "sfan__v3d-rpos__C__cold__dg-slew1__s0"
    fake.mkdir(parents=True)
    (fake / "metrics.json").write_text("{}", encoding="utf-8")
    write_json(runs / "step17_baselines.json", json.loads(w["base"].read_text(encoding="utf-8")))
    opened: list[str] = []
    real_open = open

    def recording_open(file, *a, **k):
        opened.append(str(Path(file).resolve()))
        return real_open(file, *a, **k)

    monkeypatch.setattr(T, "open", recording_open, raising=False)
    tex = tmp_path / "made_up.tex"
    tex.write_text("nothing\n", encoding="utf-8")
    runs.chmod(0o000)
    try:
        assert T.main(["selfcheck", "--baselines-json", str(w["base"])]) == 0
        assert collect(w, tex) == 0
        assert T.main(["selfcheck", "--baselines-json", str(runs / "step17_baselines.json")]) == 1
        assert T.main(["collect", "--baselines-json", str(w["base"]), "--headline-json", str(w["head"]),
                       "--reports-dir", str(w["reports"] / "runs_minep800"), "--tex", str(tex)]) == 1
    finally:
        runs.chmod(0o755)
    out = capsys.readouterr().out
    assert out.count("this tool opens no run folder") == 2
    root = str(runs.resolve())
    assert opened and not [p for p in opened if p.startswith(root)]
    assert not (w["reports"] / "runs_minep800").exists()
