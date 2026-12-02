"""Step 25: ``scripts/25_headline_restart.py``, the restart study of ``scripts/15_saved_state.py`` on the
nine checkpoints of the headline form. Made-up checkpoint folders and made-up records only: the wrapped module's
``load_model``, ``cmd_run`` and ``cmd_report`` are replaced by small fakes that record the constants in effect when
they are called; no real checkpoint, no dataset, no session is opened.

Covered: the nine names and the five constants as replaced and as restored (also after an exception), no other
public constant of the wrapped module changed; the checkpoint strings joined by pathlib on both path flavours;
``check`` (pass, and a wrong variant, a residue switched off and an unfinished run refused); ``run`` (the marker
written before ``cmd_run`` is entered, its content, the done file, refusals with nothing written when the marker,
the JSON or a failed check stands in the way, no repetition, no ``--force``, an exception inside the read);
``report`` (refused without the JSON, repeatable); ``compare`` on two made-up records (values, differences, digits,
the machine sentence, a missing key refused with nothing written)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace

import pytest

from thermal.data.load import REPO_ROOT


def _load():
    name = "step25_headline_restart_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "25_headline_restart.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load()
S15 = T.S15
FIVE = ("RUNS", "HEADLINE", "OUT_JSON", "OUT_MD", "FIG_DIR")
EXPECTED_NAMES = {
    "C": [f"runs/sfan__v3d-rpos__C__oracle__dg-slew1__s{s}" for s in (0, 1, 2)],
    "A_prime": [f"runs_minep800/sfan__v3d-rpos__A_prime__oracle__dg-slew1__s{s}" for s in (0, 1, 2)],
    "B_prime": [f"runs_minep800/sfan__v3d-rpos__B_prime__oracle__dg-slew1__s{s}" for s in (0, 1, 2)],
}


def public_constants() -> dict:
    """Every public module-level value of the wrapped module that is not a function, class or module."""
    return {k: v for k, v in vars(S15).items()
            if not k.startswith("_") and not callable(v) and not isinstance(v, types.ModuleType)}


def five() -> dict:
    return {k: getattr(S15, k) for k in FIVE}


def files_under(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


# ------------------------------------------------------------------------------------------------
# the made-up world: nine checkpoint folders and fakes of the wrapped module's three entry points
# ------------------------------------------------------------------------------------------------
@pytest.fixture
def world(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    monkeypatch.setattr(T, "REPORTS", reports)
    monkeypatch.setattr(T, "git_head", lambda: "0123456789abcdef0123456789abcdef01234567")
    for f in S15.FOLDS:
        for name in T.HEADLINE[f]:
            d = reports / name
            d.mkdir(parents=True)
            (d / "model.pt").write_bytes(f"made-up checkpoint {name}".encode())
            (d / "done.json").write_text("{}", encoding="utf-8")
    w = SimpleNamespace(reports=reports, load=[], run=[], report=[], bad={}, raise_in_run=False, summ=[],
                        raise_in_summarize=False, unserializable=False, summary_result={"made_up_summary": [1, 2]})

    def fake_summarize(doc):
        """The real summary body (faked): what it sees when it is entered."""
        p = T.rows_path()
        w.summ.append({"doc": doc, "rows_exists": p.is_file(), "rows_text": p.read_text(encoding="utf-8")
                       if p.is_file() else None, "has_summary": "summary" in doc})
        if w.raise_in_summarize:
            raise ValueError("made-up failure inside the summary")
        return w.summary_result

    monkeypatch.setattr(S15, "summarize", fake_summarize)
    w.real_summarize = fake_summarize

    def fake_load_model(primary):
        w.load.append((primary, five()))
        w.summarize_seen = S15.summarize
        run_dir = S15.RUNS / primary
        if not (run_dir / "done.json").exists():
            raise FileNotFoundError(f"{primary}: not finished")
        fold, seed = primary.split("__")[2], int(primary.rsplit("__s", 1)[1])
        b = w.bad.get(primary, {})
        spec = SimpleNamespace(variant=b.get("variant", "v3d-rpos"), fold=fold, seed=seed)
        model = SimpleNamespace(cfg=SimpleNamespace(copper_residue_nonneg=b.get("nonneg", True)))
        return model, spec

    def fake_cmd_run(args):
        mk = T.marker_path()
        w.run.append({"five": five(), "public": public_constants(), "args": vars(args).copy(),
                      "marker_exists": mk.is_file(), "marker_bytes": mk.read_bytes() if mk.is_file() else None,
                      "done_exists": T.done_path().exists(), "json_exists": S15.OUT_JSON.exists()})
        if w.raise_in_run:
            raise RuntimeError("made-up failure inside the read")
        # the document as the script builds it before its summary (a NaN in a row, as allow_nan=True must keep)
        doc = {"meta": {"made_up": True, "checkpoints": S15.HEADLINE}, "segments": [{"name": "60@5450"}],
               "rows": [{"policy": "cold", "e0": 1.25, "w": {"0-20": [float("nan"), 2.5, None, -0.5, 7]}}]}
        if w.unserializable:
            doc["meta"]["not_json"] = object()
        w.run[-1].update(doc=doc, summarize_in_call=S15.summarize,
                         expected_rows=None if w.unserializable else
                         json.dumps(doc, separators=(",", ":"), allow_nan=True))
        res = S15.summarize(doc)
        w.run[-1]["result"] = res
        doc["summary"] = res
        out = Path(args.out) if args.out else S15.OUT_JSON
        out.write_text(json.dumps(doc, default=str), encoding="utf-8")
        return 0

    def fake_cmd_report(args):
        w.report.append({"five": five(), "public": public_constants(), "summarize": S15.summarize})
        S15.FIG_DIR.mkdir(parents=True, exist_ok=True)
        S15.OUT_MD.write_text("made-up report\n", encoding="utf-8")
        return 0

    monkeypatch.setattr(S15, "load_model", fake_load_model)
    monkeypatch.setattr(S15, "cmd_run", fake_cmd_run)
    monkeypatch.setattr(S15, "cmd_report", fake_cmd_report)
    return w


def expected_five(reports: Path) -> dict:
    return {"RUNS": reports, "HEADLINE": EXPECTED_NAMES, "OUT_JSON": reports / "step25_headline_restart.json",
            "OUT_MD": reports / "step25_headline_restart.md",
            "FIG_DIR": reports / "figures" / "step25_headline_restart"}


# ------------------------------------------------------------------------------------------------
# names, constants, path flavours
# ------------------------------------------------------------------------------------------------
def test_names_and_the_five_constants_as_defined():
    assert T.HEADLINE == EXPECTED_NAMES
    assert T.REPORTS == REPO_ROOT / "reports"
    assert T.REPO.resolve() == Path(S15.REPO_ROOT).resolve()
    assert T.replaced() == expected_five(REPO_ROOT / "reports")
    assert T.marker_path() == REPO_ROOT / "reports" / "step25_headline_restart.read.json"
    assert T.done_path() == REPO_ROOT / "reports" / "step25_headline_restart.done.json"
    assert T.compare_path("json") == REPO_ROOT / "reports" / "step25_headline_restart_compare.json"
    assert T.compare_path("md") == REPO_ROOT / "reports" / "step25_headline_restart_compare.md"
    # the wrapped module itself keeps the submitted record's constants outside a call
    assert S15.RUNS == REPO_ROOT / "reports" / "runs"
    assert S15.OUT_JSON == REPO_ROOT / "reports" / "step15_saved_state.json"
    assert S15.OUT_MD == REPO_ROOT / "reports" / "step15_saved_state.md"
    assert S15.FIG_DIR == REPO_ROOT / "reports" / "figures" / "step15_saved_state"
    assert S15.HEADLINE["C"][0] == "sfan__v3-dense__C__oracle__dg-slew1__s0"
    assert [c[:2] for c in T.checkpoints()] == [(f, s) for f in ("C", "A_prime", "B_prime") for s in (0, 1, 2)]


@pytest.mark.parametrize("flavour, root", [(PureWindowsPath, "C:/thermal/reports"),
                                           (PurePosixPath, "/home/x/thermal/reports")])
def test_checkpoint_strings_join_on_both_path_flavours(flavour, root):
    for fold, names in T.HEADLINE.items():
        run_set = "runs" if fold == "C" else "runs_minep800"
        for s, name in enumerate(names):
            folder = f"sfan__v3d-rpos__{fold}__oracle__dg-slew1__s{s}"
            p = flavour(root) / name
            assert p == flavour(root, run_set, folder)
            assert p.name == folder and p.parent.name == run_set and p.parent.parent == flavour(root)
            assert (p / "model.pt").parts[-3:] == (run_set, folder, "model.pt")
    if flavour is PureWindowsPath:
        assert str(flavour(root) / T.HEADLINE["A_prime"][1]) == \
            "C:\\thermal\\reports\\runs_minep800\\sfan__v3d-rpos__A_prime__oracle__dg-slew1__s1"


def test_constants_replaced_inside_and_restored_after_also_on_an_exception():
    before, before_ids = public_constants(), {k: id(v) for k, v in public_constants().items()}
    with T.headline_form():
        assert five() == expected_five(REPO_ROOT / "reports")
        inside = public_constants()
        assert set(inside) == set(before)
        assert all(inside[k] is before[k] for k in before if k not in FIVE)
        S15.HEADLINE["C"].append("made-up")            # a mutation inside a call does not reach the tool's table
    assert T.HEADLINE == EXPECTED_NAMES
    after = public_constants()
    assert {k: id(v) for k, v in after.items()} == before_ids
    with pytest.raises(RuntimeError, match="made-up"):
        with T.headline_form():
            assert S15.RUNS == REPO_ROOT / "reports"
            raise RuntimeError("made-up")
    assert {k: id(v) for k, v in public_constants().items()} == before_ids
    assert S15.RUNS == REPO_ROOT / "reports" / "runs"


# ------------------------------------------------------------------------------------------------
# check
# ------------------------------------------------------------------------------------------------
def test_check_passes_with_the_constants_replaced_and_writes_nothing(world, capsys):
    before = files_under(world.reports)
    assert T.main(["check"]) == 0
    assert [p for p, _ in world.load] == [n for f in S15.FOLDS for n in EXPECTED_NAMES[f]]
    assert all(c == expected_five(world.reports) for _, c in world.load)
    assert S15.RUNS == REPO_ROOT / "reports" / "runs"
    out = capsys.readouterr().out
    assert out.count("[check] PASS") == 9 and "FAIL" not in out
    assert "read marker" in out and "absent" in out
    assert files_under(world.reports) == before


def test_check_fails_on_a_wrong_variant_a_residue_switched_off_and_an_unfinished_run(world, capsys):
    world.bad[EXPECTED_NAMES["C"][1]] = {"variant": "v3d-v1"}
    world.bad[EXPECTED_NAMES["A_prime"][2]] = {"nonneg": False}
    (world.reports / EXPECTED_NAMES["B_prime"][0] / "done.json").unlink()
    assert T.main(["check"]) == 1
    out = capsys.readouterr().out
    assert out.count("[check] PASS ") == 6 and out.count("[check] FAIL ") == 3 and "[check] FAILED" in out
    assert "spec.variant 'v3d-v1'" in out
    assert "copper_residue_nonneg = False" in out
    assert "not finished" in out


def test_check_requires_the_residue_flag_to_be_the_boolean_true(world):
    world.bad[EXPECTED_NAMES["C"][0]] = {"nonneg": 1}
    assert T.check_lines()[0] is False


# ------------------------------------------------------------------------------------------------
# run
# ------------------------------------------------------------------------------------------------
def test_run_writes_the_marker_before_the_read_and_the_done_file_after(world):
    public_before = public_constants()
    assert T.main(["run"]) == 0
    assert len(world.run) == 1
    call = world.run[0]
    assert call["marker_exists"] and not call["done_exists"] and not call["json_exists"]
    assert call["args"] == {"quick": False, "no_sweeps": False, "out": None}
    assert call["five"] == expected_five(world.reports)
    assert all(call["public"][k] is public_before[k] for k in public_before if k not in FIVE)
    assert set(call["public"]) == set(public_before)
    assert {k: id(v) for k, v in public_constants().items()} == {k: id(v) for k, v in public_before.items()}
    # the marker: written once, never rewritten
    mk_bytes = T.marker_path().read_bytes()
    assert mk_bytes == call["marker_bytes"] and mk_bytes.isascii()
    mk = json.loads(mk_bytes)
    assert mk["plan"] == "71.28" and mk["stage"] == "run" and mk["status"] == "started"
    assert mk["host"] and mk["time"] and mk["command"] == "scripts/25_headline_restart.py run"
    assert mk["git_head"] == "0123456789abcdef0123456789abcdef01234567"
    assert "made once" in mk["read_once"]
    for f in S15.FOLDS:
        assert [c["name"] for c in mk["checkpoints"][f]] == EXPECTED_NAMES[f]
        for c in mk["checkpoints"][f]:
            assert c["model_pt_sha256"] == hashlib.sha256(f"made-up checkpoint {c['name']}".encode()).hexdigest()
    assert mk["wrapped_script_sha256"] == hashlib.sha256((REPO_ROOT / "scripts" / "15_saved_state.py")
                                                         .read_bytes()).hexdigest()
    # the done file
    js = world.reports / "step25_headline_restart.json"
    done = json.loads(T.done_path().read_text(encoding="utf-8"))
    assert done["outcome"] == "finished" and done["returncode"] == 0 and done["error"] is None
    assert done["json_sha256"] == hashlib.sha256(js.read_bytes()).hexdigest()
    assert done["json_bytes"] == js.stat().st_size and done["wall_s"] >= 0
    assert done["marker_time"] == mk["time"]
    assert not [p for p in world.reports.iterdir() if ".tmp" in p.name]


def test_run_cannot_be_repeated_and_offers_no_force(world, capsys):
    assert T.main(["run"]) == 0
    state = files_under(world.reports)
    assert T.main(["run"]) == 2
    assert len(world.run) == 1
    assert files_under(world.reports) == state
    assert "REFUSED" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        T.main(["run", "--force"])
    assert e.value.code == 2
    assert T.main(["check"]) == 0
    out = capsys.readouterr().out
    assert "EXISTS, the read was made or started (finished)" in out


def test_run_refused_when_the_marker_exists(world):
    T.marker_path().write_text('{"made_up": "an earlier marker"}', encoding="utf-8")
    before = files_under(world.reports)
    assert T.main(["run"]) == 2
    assert world.run == [] and files_under(world.reports) == before
    assert not T.done_path().exists() and not T.out_json().exists()


def test_run_refused_when_the_json_exists(world):
    T.out_json().write_text("{}", encoding="utf-8")
    before = files_under(world.reports)
    assert T.main(["run"]) == 2
    assert world.run == [] and files_under(world.reports) == before
    assert not T.marker_path().exists() and not T.done_path().exists()


def test_run_refused_when_the_done_file_exists(world):
    T.done_path().write_text("{}", encoding="utf-8")
    before = files_under(world.reports)
    assert T.main(["run"]) == 2
    assert world.run == [] and files_under(world.reports) == before
    assert not T.marker_path().exists()


@pytest.mark.parametrize("bad", [{"variant": "v3d-v1"}, {"nonneg": False}])
def test_run_refused_when_check_fails(world, bad):
    world.bad[EXPECTED_NAMES["B_prime"][2]] = bad
    before = files_under(world.reports)
    assert T.main(["run"]) == 2
    assert world.run == [] and files_under(world.reports) == before
    assert not T.marker_path().exists() and not T.done_path().exists() and not T.out_json().exists()


def test_an_exception_inside_the_read_keeps_the_marker_and_is_recorded(world, capsys):
    world.raise_in_run = True
    public_before = {k: id(v) for k, v in public_constants().items()}
    assert T.main(["run"]) == 1
    assert len(world.run) == 1 and world.run[0]["marker_exists"]
    assert {k: id(v) for k, v in public_constants().items()} == public_before
    assert T.marker_path().is_file() and not T.out_json().exists()
    done = json.loads(T.done_path().read_text(encoding="utf-8"))
    assert done["outcome"] == "failed" and "made-up failure inside the read" in done["error"]
    assert done["json_sha256"] is None
    capsys.readouterr()
    assert T.main(["run"]) == 2
    assert len(world.run) == 1
    assert "(failed)" in capsys.readouterr().out
    assert S15.summarize is world.real_summarize


# ------------------------------------------------------------------------------------------------
# the summary guard of run: the rows saved before the summary, nothing changed
# ------------------------------------------------------------------------------------------------
def test_run_saves_the_rows_before_the_summary_and_changes_nothing(world):
    assert T.main(["run"]) == 0
    call, summ = world.run[0], world.summ
    assert len(summ) == 1
    assert call["summarize_in_call"] is not world.real_summarize           # the guard during the read
    assert S15.summarize is world.real_summarize                           # the original again after it
    assert summ[0]["rows_exists"] and not summ[0]["has_summary"]
    assert summ[0]["doc"] is call["doc"]                                   # the same document passed on
    assert call["result"] is world.summary_result                          # the result reaches the caller unchanged
    assert summ[0]["rows_text"] == call["expected_rows"]                   # compact, allow_nan, as it stood
    rows = json.loads(summ[0]["rows_text"])
    assert set(rows) == {"meta", "segments", "rows"}
    assert rows["rows"][0]["w"]["0-20"][0] != rows["rows"][0]["w"]["0-20"][0]      # NaN kept
    p = T.rows_path()
    assert p == world.reports / "step25_headline_restart.rows.json"
    assert p.read_text(encoding="utf-8") == call["expected_rows"]
    done = json.loads(T.done_path().read_text(encoding="utf-8"))
    assert done["outcome"] == "finished"
    assert done["rows_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest() and done["rows_bytes"] == p.stat().st_size
    assert not [q for q in world.reports.iterdir() if ".tmp" in q.name]


def test_a_summary_that_raises_keeps_marker_and_rows_and_is_recorded(world):
    world.raise_in_summarize = True
    assert T.main(["run"]) == 1
    assert S15.summarize is world.real_summarize
    p = T.rows_path()
    assert T.marker_path().is_file() and p.is_file() and not T.out_json().exists()
    done = json.loads(T.done_path().read_text(encoding="utf-8"))
    assert done["outcome"] == "failed" and "made-up failure inside the summary" in done["error"]
    assert done["rows_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest() and done["rows_bytes"] == p.stat().st_size
    assert json.loads(p.read_text(encoding="utf-8"))["segments"] == [{"name": "60@5450"}]
    assert T.main(["run"]) == 2


@pytest.mark.parametrize("how", ["unserializable document", "writer raises"])
def test_a_safety_copy_that_cannot_be_written_does_not_stop_the_read(world, monkeypatch, capsys, how):
    if how == "writer raises":
        def broken(doc):
            raise OSError("made-up: the disk refuses the copy")
        monkeypatch.setattr(T, "write_rows_copy", broken)
    else:
        world.unserializable = True
    assert T.main(["run"]) == 0
    assert len(world.summ) == 1 and world.run[0]["result"] is world.summary_result
    assert not world.summ[0]["rows_exists"] and not T.rows_path().exists()
    assert S15.summarize is world.real_summarize
    done = json.loads(T.done_path().read_text(encoding="utf-8"))
    assert done["outcome"] == "finished" and done["rows_sha256"] is None and done["rows_bytes"] is None
    out = capsys.readouterr().out
    assert out.count("could not be written") == 1 and "the summary goes on" in out
    assert not [q for q in world.reports.iterdir() if ".tmp" in q.name]


def test_run_refused_when_the_rows_file_exists(world, capsys):
    T.rows_path().write_text('{"made_up": "earlier rows"}', encoding="utf-8")
    before = files_under(world.reports)
    assert T.main(["run"]) == 2
    assert world.run == [] and files_under(world.reports) == before
    assert not T.marker_path().exists() and not T.done_path().exists()
    assert "the rows file" in capsys.readouterr().out
    assert T.main(["check"]) == 0
    assert "step25_headline_restart.rows.json: exists" in capsys.readouterr().out


def test_check_report_compare_leave_the_summary_untouched(world, tmp_path):
    assert T.main(["check"]) == 0
    assert world.summarize_seen is world.real_summarize and S15.summarize is world.real_summarize
    T.out_json().write_text("{}", encoding="utf-8")
    assert T.main(["report"]) == 0
    assert world.report[0]["summarize"] is world.real_summarize and S15.summarize is world.real_summarize
    _, _, ps, pn = write_records(tmp_path)
    assert T.main(["compare", "--submitted", str(ps), "--new", str(pn)]) == 0
    assert S15.summarize is world.real_summarize
    assert world.summ == [] and not T.rows_path().exists()


def test_create_exclusive_never_replaces_a_file(tmp_path):
    p = tmp_path / "marker.json"
    T.create_exclusive(p, {"a": 1})
    with pytest.raises(T.MarkerExists):
        T.create_exclusive(p, {"a": 2})
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": 1}
    assert [q.name for q in tmp_path.iterdir()] == ["marker.json"]


# ------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------
def test_report_needs_the_json_and_is_repeatable(world):
    assert T.main(["report"]) == 2
    assert world.report == [] and not T.out_md().exists()
    assert T.main(["run"]) == 0
    public_before = public_constants()
    assert T.main(["report"]) == 0
    assert T.main(["report"]) == 0
    assert len(world.report) == 2
    for call in world.report:
        assert call["five"] == expected_five(world.reports)
        assert all(call["public"][k] is public_before[k] for k in public_before if k not in FIVE)
    assert T.out_md().read_text(encoding="utf-8") == "made-up report\n"
    assert S15.OUT_MD == REPO_ROOT / "reports" / "step15_saved_state.md"


# ------------------------------------------------------------------------------------------------
# compare
# ------------------------------------------------------------------------------------------------
def made_up_record(machine: str, torch_v: str, shift: float) -> dict:
    """A record with the keys the comparison reads: every table cell 1 + row index + 0.1 metric index + shift."""
    def stat(m, n_events, n_seg):
        return {"mean": round(m, 4), "sd": 0.05, "seg_min": 0.1, "seg_med": 0.5, "seg_max": round(m + 10.0, 4),
                "n_events": n_events, "n_seg": n_seg}

    table = {}
    for grp, (nk, sk, nw, sw) in (("trainval", (102, 37, 65, 24)), ("test", (9, 9, 7, 7))):
        table[grp] = {p: {w: {m: stat(1.0 + i + 0.1 * j + shift, *((nk, sk) if w == "keyon" else (nw, sw)))
                              for j, m in enumerate(("mae", "max_abs", "max_under", "bias"))}
                          for w in ("keyon", "0-20")}
                      for i, p in enumerate(T.TABLE_ROWS)}
    win = {p: {"max_abs": {"n": 216, "share_all": round(0.9213 + shift / 100.0, 4),
                           "delta_max_min": round(119.8417 + shift, 4)}} for p in ("saved_interp", "saved_keyon")}
    meta = {"created": "(made-up time)", "python": "3.11.9", "torch": torch_v, "machine": machine,
            "threads": 4, "checkpoints": {"C": ["made-up-C-s0"], "A_prime": ["made-up-A-s0"], "B_prime": ["x"]},
            "standstill": {"n_segments": 37, "n_sessions": 24, "n_with_post": 24}}
    return {"meta": meta, "rows": [], "segments": [], "summary": {"table": {"lsq": table}, "win": {"lsq": win}}}


def write_records(tmp_path):
    sub, new = made_up_record("arm64", "2.10.0", 0.0), made_up_record("AMD64", "2.11.0+cpu", 0.3)
    # hand-set cells for the digits: train/val saved (c) [0, 20] max, one sd missing in the new record
    sub["summary"]["table"]["lsq"]["trainval"]["saved_interp"]["0-20"]["max_abs"].update(mean=2.4089, sd=0.0325)
    new["summary"]["table"]["lsq"]["trainval"]["saved_interp"]["0-20"]["max_abs"].update(mean=2.4141, sd=0.0301)
    new["summary"]["table"]["lsq"]["test"]["cold"]["0-20"]["max_abs"]["sd"] = None
    new["meta"]["standstill"]["n_with_post"] = 23
    ps, pn = tmp_path / "submitted.json", tmp_path / "new.json"
    ps.write_text(json.dumps(sub), encoding="utf-8")
    pn.write_text(json.dumps(new), encoding="utf-8")
    return sub, new, ps, pn


def tv(doc, p, w, m, k):
    return doc["summary"]["table"]["lsq"]["trainval"][p][w][m][k]


def test_compare_on_made_up_records(world, tmp_path):
    sub, new, ps, pn = write_records(tmp_path)
    assert T.main(["compare", "--submitted", str(ps), "--new", str(pn)]) == 0
    rec = json.loads(T.compare_path("json").read_text(encoding="utf-8"))
    md = T.compare_path("md").read_text(encoding="utf-8")
    assert md.isascii() and T.compare_path("json").read_bytes().isascii()
    # (1) eleven rows by three columns, full stored values and the difference of the means
    assert len(rec["table"]) == 33
    assert [t["row"] for t in rec["table"][:11]] == list(T.TABLE_ROWS)
    for t in rec["table"]:
        grp, w, m = {"train/val, key-on |e|": ("trainval", "keyon", "mae"),
                     "train/val, [0, 20] min max |e|": ("trainval", "0-20", "max_abs"),
                     "test, [0, 20] min max |e|": ("test", "0-20", "max_abs")}[t["column"]]
        for side, doc in (("submitted", sub), ("new", new)):
            cell = doc["summary"]["table"]["lsq"][grp][t["row"]][w][m]
            assert t[side] == {k: cell[k] for k in ("mean", "sd", "n_events", "n_seg")}
        assert t["diff_mean"] == pytest.approx(t["new"]["mean"] - t["submitted"]["mean"])
    cell = next(t for t in rec["table"] if t["row"] == "saved_interp" and t["column"].startswith("train/val, [0"))
    assert cell["diff_mean"] == pytest.approx(2.4141 - 2.4089)
    cold_test = next(t for t in rec["table"] if t["row"] == "cold" and t["column"].startswith("test"))
    assert cold_test["new"]["sd"] is None and cold_test["diff_sd"] is None
    assert "| saved_interp | 2.41 +- 0.03 | 2.41 +- 0.03 | +0.01 | 65 / 24 | 65 / 24 |" in md
    assert "| cold | 11.10 +- 0.05 | 11.40 | +0.30 | 7 / 7 | 7 / 7 |" in md
    # (2) the counts
    counts = {c["id"]: c for c in rec["counts"]}
    assert (counts["n_segments"]["submitted"], counts["n_sessions"]["new"]) == (37, 24)
    assert counts["n_with_post"]["diff"] == -1 and counts["test_events"]["submitted"] == 7
    assert counts["test_events_keyon"]["new"] == 9
    assert "| standstills with data after key-on | 24 | 23 | -1 |" in md
    # (3) the quoted numbers
    q = {x["id"]: x for x in rec["quoted"]}
    assert q["cold_keyon_mae_mean"]["submitted"]["value"] == tv(sub, "cold", "keyon", "mae", "mean")
    assert q["cold_keyon_mae_seg_max"]["new"]["value"] == tv(new, "cold", "keyon", "mae", "seg_max")
    for qid, pol in (("x0.5_minus_interp", "saved_interp_x0.5"), ("x2_minus_interp", "saved_interp_x2"),
                     ("noise_minus_interp", "corrupt_noise_s")):
        for side, doc in (("submitted", sub), ("new", new)):
            want = tv(doc, pol, "0-20", "max_abs", "mean") - tv(doc, "saved_interp", "0-20", "max_abs", "mean")
            assert q[qid][side]["value"] == pytest.approx(want)
        assert q[qid]["diff"] == pytest.approx(q[qid]["new"]["value"] - q[qid]["submitted"]["value"])
    assert q["interp_share_all"]["submitted"]["value"] == 0.9213
    assert q["interp_share_all"]["new"]["value"] == pytest.approx(0.9243)
    assert q["interp_n"]["diff"] == 0
    assert q["interp_delta_max_min"]["new"]["value"] == pytest.approx(120.1417)
    assert q["keyon_share_all"]["diff"] == pytest.approx(0.003)
    assert q["keyon_max_under"]["new"]["value"] == tv(new, "saved_keyon", "0-20", "max_under", "mean")
    assert q["interp_max_under"]["submitted"]["value"] == tv(sub, "saved_interp", "0-20", "max_under", "mean")
    assert "| 92.1 | 92.4 | +0.3 |" in md
    assert "| min | 119.8 | 120.1 | +0.3 |" in md
    # the head: machines, torch versions, the sentence on the last digit; no verdict words
    assert "machine `arm64`, torch 2.10.0" in md and "machine `AMD64`, torch 2.11.0+cpu" in md
    assert "can come from the machine" in md
    for word in ("better", "worse", "same", "changed", "verdict"):
        assert word not in md.lower()


def test_compare_default_new_is_the_tools_record(world, tmp_path):
    sub, new, ps, pn = write_records(tmp_path)
    T.out_json().parent.mkdir(parents=True, exist_ok=True)
    T.out_json().write_text(pn.read_text(encoding="utf-8"), encoding="utf-8")
    assert T.main(["compare", "--submitted", str(ps)]) == 0
    rec = json.loads(T.compare_path("json").read_text(encoding="utf-8"))
    assert rec["records"]["new"]["sha256"] == hashlib.sha256(T.out_json().read_bytes()).hexdigest()


@pytest.mark.parametrize("side", ["submitted", "new"])
@pytest.mark.parametrize("where", ["table", "win", "meta"])
def test_compare_refuses_a_missing_key_with_nothing_written(world, tmp_path, capsys, side, where):
    sub, new, ps, pn = write_records(tmp_path)
    doc, path = (sub, ps) if side == "submitted" else (new, pn)
    if where == "table":
        del doc["summary"]["table"]["lsq"]["test"]["stale10"]["0-20"]["max_abs"]["n_seg"]
    elif where == "win":
        del doc["summary"]["win"]["lsq"]["saved_keyon"]["max_abs"]["share_all"]
    else:
        del doc["meta"]["torch"]
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert T.main(["compare", "--submitted", str(ps), "--new", str(pn)]) == 2
    assert not T.compare_path("json").exists() and not T.compare_path("md").exists()
    out = capsys.readouterr().out
    assert "REFUSED" in out and f"{side} record" in out


def test_compare_refuses_a_missing_record(world, tmp_path):
    _, _, ps, _ = write_records(tmp_path)
    assert T.main(["compare", "--submitted", str(ps)]) == 2
    assert not T.compare_path("json").exists()
