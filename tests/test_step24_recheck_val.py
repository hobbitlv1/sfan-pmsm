"""Step 24: the tests of ``scripts/24_recheck_val.py`` on made-up caches and made-up run folders
only. No dataset file is opened and no real run folder is read: the caches are written under the pytest temporary
folder in the way of ``tests/test_lptn.py`` (tiny profiles, RWTH cycles 32 / 34 and the Paderborn test sessions of
fold C filled with NaN, so that a leak would poison every number), and the runs are fitted there by the runner's own
``identify`` with a few epochs through ``--settings`` (a smoke run through ``--epochs`` only where a smoke run is the
point).

Requirement -> test:
  fitted runs give the recorded value again (relative difference under 1e-9), exit 0, only the validation ids loaded,
  RWTH and Paderborn runs in one call                    test_fitted_runs_give_the_recorded_value_again
  the record: ASCII, its fields, no other recorded loss  test_record_is_ascii_and_holds_the_fields
  weights changed after the fit: OUTSIDE, exit 1, the record still written
                                                         test_changed_weights_are_outside_and_the_record_is_written
  a name of fold paper: refused, nothing loaded or written
                                                         test_paper_name_refused_before_anything_is_loaded
  unknown, malformed or no name: refused                 test_unknown_malformed_or_no_name_refused
  a name given twice: refused                            test_duplicate_name_refused
  an existing output file: refused and not replaced      test_existing_output_refused_and_kept
  options out of range, a card that is not there         test_option_refusals
  smoke, unfinished, failed, weightless, missing and foreign runs: failed checks, the good run still checked
                                                         test_unusable_runs_are_failed_checks
  paths in the record and the printed text relative to the repository root, no absolute prefix of the checkout
                                                         test_paths_in_record_and_output_are_repository_relative
  the three spellings of a root (Windows and POSIX roots, on any machine)
                                                         test_scrub_spellings_of_a_windows_and_a_posix_root
  the command line under -I -B                           test_command_line_isolated
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

torch.set_num_threads(2)
REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "scripts" / "24_recheck_val.py"
RUNNER = REPO / "scripts" / "24_lptn_ekf.py"


def _load():
    spec = importlib.util.spec_from_file_location("step24_recheck_val_tool", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


rv = _load()
s24 = rv.S24

#: the four runs the specification names (two RWTH, two Paderborn)
NAMED = ("lptn__rw2__cv0__s0", "lptn__rw3__cv0__s0", "lptn__pb4__pb-dev__s0", "lptn__pb4__C__s0")
#: a few epochs, every second one validated (not a smoke run: no --epochs, no smoke.json)
SETTINGS = {"epochs": 4, "compare_epoch": 3, "cont_epochs": 2, "val_every": 2}
TOP_KEYS = {"plan", "time", "tolerance", "rule", "value", "note", "command", "device_record", "chunk", "runs_root",
            "processed", "runner", "runner_sha256", "network_module", "network_module_sha256", "tool", "tool_sha256",
            "git_head", "runs", "summary"}
ROW_KEYS = {"name", "model", "fold", "seed", "dataset", "run_dir", "recorded_best_val_rotor_mse",
            "recorded_best_epoch", "recomputed_val_rotor_mse", "relative_difference", "val_ids", "ids_loaded",
            "n_val_samples", "params_sha256", "run_json_sha256", "outcome", "reason"}
#: recorded losses of run.json that must never be printed or copied
OTHER_LOSSES = ("loss_compare_epoch", "loss_end_main", "loss_end")


# ----------------------------------------------------------------------------------------------
# made-up caches and runs (the way of tests/test_lptn.py, smaller)
# ----------------------------------------------------------------------------------------------
def write_cache(d: Path, profiles: dict[int, np.ndarray], columns, folds: dict[str, dict[str, list[int]]]) -> None:
    from thermal.data.load import save_cache

    save_cache(profiles, d, {"synthetic": True}, tuple(columns))
    ids = sorted(profiles)
    out = {"profile_ids": ids, "folds": {}}
    for name, roles in folds.items():
        held = set(roles.get("test", [])) | set(roles.get("val", [])) | set(roles.get("hpo", []))
        out["folds"][name] = {"train": [p for p in ids if p not in held], "val": sorted(roles.get("val", [])),
                              "hpo": sorted(roles.get("hpo", [])), "test": sorted(roles.get("test", [])),
                              "cv_groups": []}
    (d / "splits.json").write_text(json.dumps(out), encoding="utf-8")


def rwth_cache(d: Path) -> dict[str, dict[str, list[int]]]:
    from thermal.data.external import RWTH_COLUMNS

    rng = np.random.default_rng(31)
    c = {n: j for j, n in enumerate(RWTH_COLUMNS)}
    prof = {}
    for p in range(1, 39):
        T = int(rng.integers(20, 30))
        a = np.zeros((T, len(RWTH_COLUMNS)), dtype=np.float32)
        a[:, c["i"]] = np.abs(rng.normal(150, 80, T))
        a[:, c["motor_speed"]] = np.abs(rng.normal(2500, 1500, T))
        a[:, c["coolant"]] = a[:, c["ambient"]] = 25.0 + rng.normal(0, 0.1)
        a[:, c["rotor"]] = 40.0 + np.cumsum(rng.normal(0, 0.1, T))
        a[:, c["stator"]] = 35.0 + np.cumsum(rng.normal(0, 0.1, T))
        if p in (32, 34):
            a[:] = np.nan
        prof[p] = a
    pool = [p for p in range(1, 39) if p not in (32, 34, 12, 14, 23)]
    groups = [pool[k::5] for k in range(5)]
    folds = {"paper": {"test": [32, 34], "val": [25]}}
    for k, g in enumerate(groups):
        val = next(p for p in pool if p not in g)
        folds[f"cv{k}"] = {"test": g, "val": [val], "hpo": [32, 34]}
    write_cache(d, prof, RWTH_COLUMNS, folds)
    return folds


def pb_cache(d: Path) -> None:
    from thermal.data.load import COLUMNS

    rng = np.random.default_rng(32)
    c = {n: j for j, n in enumerate(COLUMNS)}
    ids = sorted({2, 3, 4, 58, 71} | set(s24.PB_ALL_TEST))
    prof = {}
    for p in ids:
        T = int(rng.integers(20, 30))
        a = np.zeros((T, len(COLUMNS)), dtype=np.float32)
        for k in ("u_d", "u_q"):
            a[:, c[k]] = rng.normal(0, 40, T)
        for k in ("i_d", "i_q"):
            a[:, c[k]] = rng.normal(0, 80, T)
        a[:, c["motor_speed"]] = np.abs(rng.normal(2000, 1000, T))
        a[:, c["coolant"]], a[:, c["ambient"]] = 25.0, 24.0
        for k, base in (("pm", 50.0), ("stator_winding", 60.0), ("stator_tooth", 55.0), ("stator_yoke", 45.0)):
            a[:, c[k]] = base + np.cumsum(rng.normal(0, 0.1, T))
        if p in s24.PB_TEST["C"]:
            a[:] = np.nan                              # never a profile of a pb-dev or fold-C run
        prof[p] = a
    folds = {"C": {"test": [16, 20, 48, 53, 60], "val": [71], "hpo": [58]},
             "A_prime": {"test": [60, 62, 74], "val": [58, 65, 72]}, "B_prime": {"test": [65, 72], "val": [58]}}
    write_cache(d, prof, COLUMNS, folds)


class KeySpy:
    """Records every array read from any .npz (file, key)."""

    def __init__(self, mp):
        from numpy.lib._npyio_impl import NpzFile

        self.seen: list[tuple[str, str]] = []
        orig = NpzFile.__getitem__
        spy = self

        def getitem(self_, key):
            spy.seen.append((str(getattr(self_.zip, "filename", "")), str(key)))
            return orig(self_, key)

        mp.setattr(NpzFile, "__getitem__", getitem)

    def keys(self, cache_dir: Path) -> list[str]:
        npz = (Path(cache_dir) / "profiles.npz").resolve()
        return [k for f, k in self.seen if Path(f).resolve() == npz]


def trap(mp, names=("roles_of", "load_model", "loader_for", "load_session", "setup_torch")) -> list[str]:
    """The runner's loaders (and torch.load) replaced by stubs that record the call and raise."""
    calls: list[str] = []

    def stub(name):
        def f(*a, **k):
            calls.append(name)
            raise AssertionError(f"{name} called")
        return f

    for n in names:
        mp.setattr(s24, n, stub(n))
    mp.setattr(torch, "load", stub("torch.load"))
    return calls


def torch_load_spy(mp) -> list[str]:
    seen: list[str] = []
    orig = torch.load

    def load(f, *a, **k):
        seen.append(str(f))
        return orig(f, *a, **k)

    mp.setattr(torch, "load", load)
    return seen


def tree(*roots: Path) -> list[tuple[str, int]]:
    return sorted((str(p), p.stat().st_mtime_ns) for r in roots for p in Path(r).rglob("*"))


#: a separator as written by as_posix, by str() on Windows, or inside a repr on Windows
SEP = r"(?:/|\\{1,2})"


def strings_of(x) -> list[str]:
    """Every key and string value of a decoded JSON document."""
    if isinstance(x, dict):
        return [s for k, v in x.items() for s in [str(k)] + strings_of(v)]
    if isinstance(x, list):
        return [s for v in x for s in strings_of(v)]
    return [x] if isinstance(x, str) else []


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(pid: int) -> str:
    from thermal.data.load import profile_key

    return profile_key(int(pid))


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """Made-up caches, the four runs fitted by the runner's identify (a few epochs through
    --settings) and one smoke run (--epochs) in a runs root of its own."""
    root = tmp_path_factory.mktemp("recheck")
    rw, pb = root / "rwth", root / "pb"
    rw.mkdir()
    pb.mkdir()
    folds = rwth_cache(rw)
    pb_cache(pb)
    settings = root / "settings.json"
    settings.write_text(json.dumps(SETTINGS), encoding="utf-8")
    data = ["--processed-rwth", str(rw), "--processed-pb", str(pb), "--reports-dir", str(root / "reports")]
    runs, smoke = root / "runs", root / "smoke"
    table = rv.run_table()
    for name in NAMED:
        model, fold, seed = table[name]
        rc = s24.main(["identify", "--model", model, "--fold", fold, "--seed", str(seed), "--settings", str(settings),
                       "--runs-root", str(runs)] + data)
        assert rc == 0, name
        assert not (runs / s24.dataset_of(model) / name / s24.SMOKE_MARKER).exists()
    assert s24.main(["identify", "--model", "rw2", "--fold", "cv1", "--seed", "0", "--epochs", "2",
                     "--runs-root", str(smoke)] + data) == 0
    return {"root": root, "rw": rw, "pb": pb, "runs": runs, "smoke": smoke, "data": data, "folds": folds}


def tool_args(project, runs_root: Path, out: Path, *names: str) -> list[str]:
    a: list[str] = []
    for n in names:
        a += ["--run", n]
    return a + ["--runs-root", str(runs_root), "--out", str(out)] + project["data"]


def run_dir(root: Path, name: str) -> Path:
    return root / s24.dataset_of(rv.run_table()[name][0]) / name


def copy_run(project, name: str, dst_root: Path, as_name: str | None = None) -> Path:
    dst = run_dir(dst_root, as_name or name)
    shutil.copytree(run_dir(project["runs"], name), dst)
    return dst


# ----------------------------------------------------------------------------------------------
# the check
# ----------------------------------------------------------------------------------------------
def test_fitted_runs_give_the_recorded_value_again(project, tmp_path, monkeypatch, capsys):
    """The four runs (RWTH and Paderborn in one call): the recomputed value is the recorded one, exit 0, and the only
    profiles read are the validation sessions of each run's fold, from the cache of its dataset."""
    out = tmp_path / "rec.json"
    spy = KeySpy(monkeypatch)
    loads = torch_load_spy(monkeypatch)
    rc = rv.main(tool_args(project, project["runs"], out, *NAMED))
    printed = capsys.readouterr().out
    assert rc == 0, printed
    rec = json.loads(out.read_text(encoding="ascii"))
    assert rec["summary"] == {"n_runs": 4, "n_within": 4, "n_outside": 0, "n_failed": 0,
                              "all_within_tolerance": True}
    assert [r["name"] for r in rec["runs"]] == list(NAMED)
    paths = s24.paths_of(rv.path_namespace(rv.parser().parse_args(tool_args(project, project["runs"], out))))
    for row in rec["runs"]:
        rj = json.loads((run_dir(project["runs"], row["name"]) / "run.json").read_text(encoding="utf-8"))
        assert row["outcome"] == "within" and row["reason"] is None
        assert row["recorded_best_val_rotor_mse"] == rj["best_val_rotor_mse"]
        assert row["recorded_best_epoch"] == rj["best_epoch"] and row["recorded_best_epoch"] > 0
        assert row["relative_difference"] < 1e-9
        assert math.isclose(row["recomputed_val_rotor_mse"], rj["best_val_rotor_mse"], rel_tol=1e-9, abs_tol=0.0)
        val = list(s24.roles_of(paths, row["model"], row["fold"])["val"])
        assert row["val_ids"] == val == rj["val_ids"] and row["ids_loaded"] == val
        assert row["n_val_samples"] == rj["n_val_samples"]
        assert f"{row['name']}: recorded " in printed
    run_lines = [ln for ln in printed.splitlines() if ln.startswith("lptn__")]
    assert len(run_lines) == 4 and all(ln.endswith(": within the tolerance 0.01") for ln in run_lines)
    assert "[recheck] all within the tolerance: 4 within, 0 OUTSIDE, 0 failed check(s)" in printed
    assert rec["runs"][0]["val_ids"] == project["folds"]["cv0"]["val"]
    # only the validation sessions, in the order of the runs, and nothing else from any .npz
    rw_rows = [r for r in rec["runs"] if r["dataset"] == "rwth"]
    pb_rows = [r for r in rec["runs"] if r["dataset"] == "pb"]
    assert spy.keys(project["rw"]) == [key(p) for r in rw_rows for p in r["val_ids"]]
    assert spy.keys(project["pb"]) == [key(p) for r in pb_rows for p in r["val_ids"]]
    assert len(spy.seen) == sum(len(r["val_ids"]) for r in rec["runs"])
    assert sorted(Path(f).name for f in loads) == ["params.pt"] * 4


def test_record_is_ascii_and_holds_the_fields(project, tmp_path, capsys):
    names = ("lptn__rw3__cv0__s0", "lptn__pb4__C__s0")
    out = tmp_path / "sub" / "rec.json"
    assert rv.main(tool_args(project, project["runs"], out, *names) + ["--tolerance", "0.01"]) == 0
    printed = capsys.readouterr().out
    raw = out.read_bytes()
    assert raw.isascii() and raw.endswith(b"\n")
    rec = json.loads(raw)
    assert set(rec) == TOP_KEYS
    assert rec["plan"] == "70.27 item 7" and rec["tolerance"] == 0.01 and rec["chunk"] == 0
    assert rec["runner"] == "scripts/24_lptn_ekf.py" and rec["runner_sha256"] == sha(RUNNER)
    assert rec["tool"] == "scripts/24_recheck_val.py" and rec["tool_sha256"] == sha(TOOL)
    assert rec["network_module"] == "src/thermal/models/lptn.py"
    assert rec["network_module_sha256"] == sha(REPO / "src" / "thermal" / "models" / "lptn.py")
    assert rec["device_record"]["device"] == "cpu" and rec["device_record"]["threads"] == 2
    assert rec["device_record"]["torch"] == torch.__version__
    assert rec["runs_root"] == rv.rel(project["runs"].resolve())      # outside the repository: as it is
    assert rec["processed"] == {"rwth": rv.rel(project["rw"].resolve()), "pb": rv.rel(project["pb"].resolve())}
    for row, name in zip(rec["runs"], names):
        d = run_dir(project["runs"], name)
        assert set(row) == ROW_KEYS
        model, fold, seed = rv.run_table()[name]
        assert (row["name"], row["model"], row["fold"], row["seed"]) == (name, model, fold, seed)
        assert row["params_sha256"] == sha(d / "params.pt") and row["run_json_sha256"] == sha(d / "run.json")
        assert row["run_dir"] == rv.rel(d.resolve())
        rj = json.loads((d / "run.json").read_text(encoding="utf-8"))
        for k in OTHER_LOSSES:                          # no other recorded loss is printed or copied
            v = rj[k]
            assert isinstance(v, float)
            for text in (repr(v), format(v, ".12g")):
                assert text not in printed and text not in raw.decode("ascii")
    assert "loss" not in raw.decode("ascii").replace("val_rotor_mse", "")
    assert not list(out.parent.glob("*.tmp*"))


def test_changed_weights_are_outside_and_the_record_is_written(project, tmp_path, capsys):
    root = tmp_path / "runs"
    d = copy_run(project, "lptn__rw2__cv0__s0", root)
    copy_run(project, "lptn__pb4__pb-dev__s0", root)
    before = sha(d / "params.pt")
    sd = torch.load(d / "params.pt", map_location="cpu", weights_only=True)
    sd["c"] = sd["c"] - 6.0                            # capacities / 403: the network relaxes within a few steps
    torch.save(sd, d / "params.pt")
    out = tmp_path / "rec.json"
    rc = rv.main(tool_args(project, root, out, "lptn__rw2__cv0__s0", "lptn__pb4__pb-dev__s0"))
    printed = capsys.readouterr().out
    assert rc == 1 and out.is_file()
    rec = json.loads(out.read_text(encoding="ascii"))
    rows = {r["name"]: r for r in rec["runs"]}
    bad = rows["lptn__rw2__cv0__s0"]
    assert bad["outcome"] == "OUTSIDE" and bad["relative_difference"] > 0.01 and bad["reason"] is None
    assert bad["params_sha256"] == sha(d / "params.pt") != before
    assert bad["ids_loaded"] == bad["val_ids"]
    assert rows["lptn__pb4__pb-dev__s0"]["outcome"] == "within"
    assert rec["summary"] == {"n_runs": 2, "n_within": 1, "n_outside": 1, "n_failed": 0,
                              "all_within_tolerance": False}
    line = next(ln for ln in printed.splitlines() if ln.startswith("lptn__rw2__cv0__s0: "))
    assert "OUTSIDE the tolerance 0.01" in line and "relative difference" in line
    assert "NOT all within the tolerance" in printed


# ----------------------------------------------------------------------------------------------
# refusals
# ----------------------------------------------------------------------------------------------
def test_paper_name_refused_before_anything_is_loaded(project, tmp_path, monkeypatch, capsys):
    root = tmp_path / "runs"
    copy_run(project, "lptn__rw2__cv0__s0", root)
    copy_run(project, "lptn__rw2__cv0__s0", root, as_name="lptn__rw2__paper__s0")   # a made-up paper run folder
    out = tmp_path / "rec.json"
    before = tree(tmp_path, project["root"])
    calls = trap(monkeypatch)
    spy = KeySpy(monkeypatch)
    for names in (["lptn__rw2__paper__s0"], ["lptn__rw2__cv0__s0", "lptn__rw3__paper__s2"],
                  ["lptn__rw2__paper__s7"]):
        rc = rv.main(tool_args(project, root, out, *names))
        printed = capsys.readouterr().out
        assert rc == 2, names
        assert "nothing was loaded and nothing was written" in printed
        bad = [n for n in names if "__paper__" in n]
        for n in bad:
            assert f"{n!r} is a run of the RWTH fold paper: plan 70.27 item 7 forbids opening" in printed
        assert printed.count("  - ") == len(bad)
        assert not out.exists()
    assert calls == [] and spy.seen == []
    assert tree(tmp_path, project["root"]) == before


def test_unknown_malformed_or_no_name_refused(project, tmp_path, monkeypatch, capsys):
    out = tmp_path / "rec.json"
    calls = trap(monkeypatch)
    spy = KeySpy(monkeypatch)
    unknown = ["lptn__rw2__cv9__s0", "lptn__rw2__cv0__s3", "lptn__pb4__cv0__s0", "lptn__rw4__cv0__s0",
               "lptn__rw2__cv0__s00", "lptn__pb4__A_prime__s5", "lptn__rw2__C__s0"]
    malformed = ["rw2_cv0_s0", "lptn__rw2__cv0", "", "lptn__rw2__cv0__s0 ", "lptn__rw2__cv0__sx"]
    rc = rv.main(tool_args(project, project["runs"], out, *unknown, *malformed, "lptn__rw2__cv0__s0"))
    printed = capsys.readouterr().out
    assert rc == 2
    for n in unknown:
        assert f"{n!r} is not a run of the runner's run sets" in printed
    for n in malformed:
        assert f"{n!r} does not parse as lptn__<model>__<fold>__s<seed>" in printed
    assert printed.count("  - ") == len(unknown) + len(malformed)
    rc = rv.main(["--runs-root", str(project["runs"]), "--out", str(out)] + project["data"])
    printed = capsys.readouterr().out
    assert rc == 2 and "no --run" in printed
    assert not out.exists() and calls == [] and spy.seen == []


def test_duplicate_name_refused(project, tmp_path, monkeypatch, capsys):
    out = tmp_path / "rec.json"
    calls = trap(monkeypatch)
    rc = rv.main(tool_args(project, project["runs"], out, "lptn__rw2__cv0__s0", "lptn__pb4__C__s0",
                           "lptn__rw2__cv0__s0"))
    printed = capsys.readouterr().out
    assert rc == 2 and "'lptn__rw2__cv0__s0' is named 2 times" in printed
    assert printed.count("  - ") == 1
    assert not out.exists() and calls == []


def test_existing_output_refused_and_kept(project, tmp_path, monkeypatch, capsys):
    out = tmp_path / "rec.json"
    out.write_text("an earlier record\n", encoding="ascii")
    mtime = out.stat().st_mtime_ns
    with monkeypatch.context() as mp:
        calls = trap(mp)
        rc = rv.main(tool_args(project, project["runs"], out, "lptn__rw2__cv0__s0"))
        printed = capsys.readouterr().out
        assert rc == 2 and f"the record {rv.rel(out.resolve())} exists: it is never replaced" in printed
        assert calls == []
    assert out.read_text(encoding="ascii") == "an earlier record\n" and out.stat().st_mtime_ns == mtime
    with pytest.raises(rv.OutExists):                  # the writer itself never replaces a file
        rv.create_exclusive(out, "{}\n")
    assert out.read_text(encoding="ascii") == "an earlier record\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["rec.json"]
    # the default record lies in the reports folder and is refused the same way
    rep = tmp_path / "reports"
    rep.mkdir()
    (rep / "step24_recheck_val.json").write_text("kept\n", encoding="ascii")
    args = ["--run", "lptn__rw2__cv0__s0", "--runs-root", str(project["runs"])] + project["data"][:4] + \
        ["--reports-dir", str(rep)]
    assert rv.main(args) == 2
    assert (rep / "step24_recheck_val.json").read_text(encoding="ascii") == "kept\n"


def test_option_refusals(project, tmp_path, monkeypatch, capsys):
    out = tmp_path / "rec.json"
    spy = KeySpy(monkeypatch)
    loads = torch_load_spy(monkeypatch)
    base = tool_args(project, project["runs"], out, "lptn__rw2__cv0__s0")
    for extra, text in ((["--tolerance", "0"], "--tolerance 0.0"), (["--tolerance", "nan"], "--tolerance nan"),
                        (["--tolerance", "-0.01"], "--tolerance -0.01"), (["--threads", "0"], "--threads 0"),
                        (["--chunk", "-1"], "--chunk -1")):
        assert rv.main(base + extra) == 2, extra
        printed = capsys.readouterr().out
        assert text in printed and "nothing was loaded and nothing was written" in printed
    if not torch.cuda.is_available():
        assert rv.main(base + ["--device", "cuda"]) == 2
        assert "setup_torch" in capsys.readouterr().out
    # a processed cache without splits.json: the roles cannot be read, refused before any profile or weight
    empty = tmp_path / "empty"
    empty.mkdir()
    args = base + ["--processed-rwth", str(empty)]
    assert rv.main(args) == 2
    assert "the roles of fold cv0 cannot be read" in capsys.readouterr().out
    assert not out.exists() and spy.seen == [] and loads == []


# ----------------------------------------------------------------------------------------------
# runs that cannot be checked
# ----------------------------------------------------------------------------------------------
def test_unusable_runs_are_failed_checks(project, tmp_path, monkeypatch, capsys):
    """A smoke run, an unfinished run, a failed run, a run without weights, a missing run and a folder whose run.json
    names another run are failed checks with their reasons; the one good run among them is still checked."""
    root = tmp_path / "runs"
    shutil.copytree(project["smoke"] / "rwth" / "lptn__rw2__cv1__s0", root / "rwth" / "lptn__rw2__cv1__s0")
    assert (root / "rwth" / "lptn__rw2__cv1__s0" / s24.SMOKE_MARKER).is_file()
    (copy_run(project, "lptn__rw3__cv0__s0", root) / "done.json").unlink()
    copy_run(project, "lptn__rw2__cv0__s0", root)
    failed_dir = copy_run(project, "lptn__pb4__pb-dev__s0", root)
    (failed_dir / "done.json").write_text(json.dumps({"status": "failed", "run": failed_dir.name,
                                                      "detail": "made up"}), encoding="utf-8")
    (copy_run(project, "lptn__pb4__C__s0", root) / "params.pt").unlink()
    copy_run(project, "lptn__rw2__cv0__s0", root, as_name="lptn__rw2__cv0__s1")
    names = ["lptn__rw2__cv1__s0", "lptn__rw3__cv0__s0", "lptn__rw2__cv0__s0", "lptn__pb4__pb-dev__s0",
             "lptn__pb4__C__s0", "lptn__rw3__cv2__s1", "lptn__rw2__cv0__s1"]
    reasons = {"lptn__rw2__cv1__s0": "lptn__rw2__cv1__s0: smoke run",
               "lptn__rw3__cv0__s0": "lptn__rw3__cv0__s0: not finished",
               "lptn__pb4__pb-dev__s0": "lptn__pb4__pb-dev__s0: status 'failed'",
               "lptn__pb4__C__s0": "lptn__pb4__C__s0: no params.pt",
               "lptn__rw3__cv2__s1": "lptn__rw3__cv2__s1: missing",
               "lptn__rw2__cv0__s1": "run.json run 'lptn__rw2__cv0__s0' (expected 'lptn__rw2__cv0__s1')"}
    out = tmp_path / "rec.json"
    spy = KeySpy(monkeypatch)
    loads = torch_load_spy(monkeypatch)
    rc = rv.main(tool_args(project, root, out, *names))
    printed = capsys.readouterr().out
    assert rc == 1 and out.is_file()
    rec = json.loads(out.read_text(encoding="ascii"))
    assert [r["name"] for r in rec["runs"]] == names
    rows = {r["name"]: r for r in rec["runs"]}
    for name, why in reasons.items():
        r = rows[name]
        assert r["outcome"] == "failed" and why in r["reason"], (name, r["reason"])
        assert r["ids_loaded"] == [] and r["recomputed_val_rotor_mse"] is None and r["relative_difference"] is None
        assert f"{name}: FAILED CHECK: " in printed
        if name != "lptn__rw2__cv0__s1":
            assert r["recorded_best_val_rotor_mse"] is None and r["params_sha256"] is None
    for name in list(reasons)[:5]:
        assert rows[name]["reason"].startswith("the runner's load_model raised RuntimeError: ")
    good = rows["lptn__rw2__cv0__s0"]
    assert good["outcome"] == "within" and good["relative_difference"] < 1e-9
    assert rec["summary"] == {"n_runs": 7, "n_within": 1, "n_outside": 0, "n_failed": 6,
                              "all_within_tolerance": False}
    assert spy.keys(project["rw"]) == [key(p) for p in good["val_ids"]] and spy.keys(project["pb"]) == []
    assert len(spy.seen) == 1
    assert sorted(Path(f).parent.name for f in loads) == ["lptn__rw2__cv0__s0", "lptn__rw2__cv0__s1"]


# ----------------------------------------------------------------------------------------------
# paths in the record and in the printed text
# ----------------------------------------------------------------------------------------------
def test_paths_in_record_and_output_are_repository_relative(project, tmp_path, monkeypatch, capsys):
    """The tool's REPO set to a made-up checkout under a made-up home folder that holds the runs root, the caches and
    the output; one good run and one failed check whose reason comes from a missing file. Neither the record nor the
    printed text carries the absolute prefix of that folder, and the paths read relative to it. (The three code files
    lie outside the made-up checkout and stay as they are in this test only.)"""
    checkout = tmp_path / "home" / "someone" / "checkout"
    shutil.copytree(project["rw"], checkout / "data" / "rwth")
    shutil.copytree(project["pb"], checkout / "data" / "pb")
    (checkout / "data" / "pb" / "profiles.npz").unlink()            # the Paderborn loader meets a missing file
    copy_run(project, "lptn__rw2__cv0__s0", checkout / "runs")
    copy_run(project, "lptn__pb4__C__s0", checkout / "runs")
    out = checkout / "out" / "rec.json"
    monkeypatch.setattr(rv, "REPO", checkout)
    args = ["--run", "lptn__rw2__cv0__s0", "--run", "lptn__pb4__C__s0", "--runs-root", str(checkout / "runs"),
            "--processed-rwth", str(checkout / "data" / "rwth"), "--processed-pb", str(checkout / "data" / "pb"),
            "--reports-dir", str(checkout / "reports"), "--out", str(out)]
    rc = rv.main(args)
    printed = capsys.readouterr().out
    assert rc == 1 and out.is_file()
    raw = out.read_bytes().decode("ascii")
    rec = json.loads(raw)
    base = {str(checkout), checkout.as_posix(), str(checkout.resolve()), checkout.resolve().as_posix(),
            str(tmp_path), tmp_path.as_posix()}
    prefixes = base | {p.replace("\\", "\\\\") for p in base}        # and as inside a repr on Windows
    values = "\n".join(strings_of(rec))
    for p in prefixes:
        # the bytes hold a backslash JSON-escaped, so the decoded strings are checked as well
        assert p not in raw and json.dumps(p)[1:-1] not in raw and p not in values and p not in printed, p
    assert rec["runs_root"] == "runs"
    assert rec["processed"] == {"rwth": "data/rwth", "pb": "data/pb"}
    rows = {r["name"]: r for r in rec["runs"]}
    assert rows["lptn__rw2__cv0__s0"]["run_dir"] == "runs/rwth/lptn__rw2__cv0__s0"
    assert rows["lptn__pb4__C__s0"]["run_dir"] == "runs/pb/lptn__pb4__C__s0"
    assert rows["lptn__rw2__cv0__s0"]["outcome"] == "within"
    bad = rows["lptn__pb4__C__s0"]
    assert bad["outcome"] == "failed" and "FileNotFoundError" in bad["reason"]
    assert re.search("'data" + SEP + "pb" + SEP + r"profiles\.npz'", bad["reason"]), bad["reason"]
    assert not [p for p in prefixes if p in bad["reason"]]
    assert re.search("--runs-root runs --processed-rwth data" + SEP + "rwth --processed-pb data" + SEP
                     + "pb --reports-dir reports --out out" + SEP + r"rec\.json$", rec["command"]), rec["command"]
    assert "[recheck] 2 run(s) under runs, device cpu" in printed and "; record out/rec.json" in printed
    assert "lptn__pb4__C__s0: FAILED CHECK: the validation sessions cannot be loaded: FileNotFoundError" in printed
    # the refusal of an existing record and the writer's own message
    assert rv.main(args) == 2
    printed = capsys.readouterr().out
    assert "the record out/rec.json exists: it is never replaced" in printed
    with pytest.raises(rv.OutExists, match=r"^out/rec\.json exists$"):
        rv.create_exclusive(out, "{}\n")
    for p in prefixes:
        assert p not in printed, p
    # scrub with the default roots (this REPO): the three spellings, the bare root, a sibling folder that only starts
    # with the root's name
    back = str(checkout).replace("/", "\\")
    dbl = back.replace("\\", "\\\\")
    assert rv.scrub(f"a {checkout}/x/y and {back}\\x\\y and {dbl}\\\\x\\\\y and {checkout}") == \
        "a x/y and x\\y and x\\\\y and ."
    assert rv.scrub(f"'{dbl}'") == "'.'"
    assert rv.scrub(f"{checkout}_old/z") == f"{checkout}_old/z"


def test_scrub_spellings_of_a_windows_and_a_posix_root():
    """The spellings come from a root string, so a Windows root is checked on any machine: single backslashes,
    forward slashes and doubled backslashes (a path inside a repr, as an exception text quotes it), each with a path
    below the root and as the bare root; a sibling folder that only starts with the root's name is left alone."""
    win = "C:\\Users\\someone\\checkout"
    spell = {"C:\\Users\\someone\\checkout", "C:/Users/someone/checkout", "C:\\\\Users\\\\someone\\\\checkout"}
    got = rv.root_spellings([win, win + "\\"])
    assert {sp for sp, _ in got} == spell and got[0][0] == "C:\\\\Users\\\\someone\\\\checkout"
    assert dict(got)["C:\\\\Users\\\\someone\\\\checkout"] == ("\\\\", "/")
    below = {"C:\\Users\\someone\\checkout\\data\\pb": "data\\pb",
             "C:/Users/someone/checkout/data/pb": "data/pb",
             "C:\\\\Users\\\\someone\\\\checkout\\\\data\\\\pb": "data\\\\pb",
             "C:/Users/someone/checkout\\data\\pb": "data\\pb"}
    for text, want in below.items():
        assert rv.scrub(f"x {text} y", roots=[win]) == f"x {want} y", text
    for sp in spell:
        assert rv.scrub(sp, roots=[win]) == "." and rv.scrub(f"'{sp}'", roots=[win]) == "'.'", sp
        assert rv.scrub(f"{sp}_old", roots=[win]) == f"{sp}_old", sp
    # the text of a missing file as Python builds it on Windows (the file name as a repr: backslashes doubled)
    err = FileNotFoundError(2, "No such file or directory", win + "\\data\\pb\\profiles.npz")
    text = rv.scrub(f"FileNotFoundError: {err}", roots=[win])
    assert text == "FileNotFoundError: [Errno 2] No such file or directory: 'data\\\\pb\\\\profiles.npz'"
    assert "someone" not in text
    assert rv.scrub(f"cannot be read: {err}", roots=[win.replace("\\", "/")]) == \
        "cannot be read: [Errno 2] No such file or directory: 'data\\\\pb\\\\profiles.npz'"
    # a POSIX root
    posix = "/home/someone/checkout"
    assert rv.scrub(f"a {posix}/data/pb and {posix}", roots=[posix]) == "a data/pb and ."
    err = FileNotFoundError(2, "No such file or directory", posix + "/data/pb/profiles.npz")
    assert rv.scrub(str(err), roots=[posix]) == "[Errno 2] No such file or directory: 'data/pb/profiles.npz'"
    # the default roots are those of the repository root (repo_roots)
    assert rv.scrub(str(rv.REPO / "scripts" / "x.py")) == str(Path("scripts") / "x.py")
    assert rv.scrub(repr(str(rv.REPO / "scripts" / "x.py"))) == repr(str(Path("scripts") / "x.py"))


# ----------------------------------------------------------------------------------------------
# the command line
# ----------------------------------------------------------------------------------------------
def test_command_line_isolated(project, tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    out = tmp_path / "rec.json"
    cmd = [sys.executable, "-I", "-B", str(TOOL)] + tool_args(project, project["runs"], out, "lptn__pb4__C__s0",
                                                               "lptn__rw2__cv0__s0")
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    rec = json.loads(out.read_text(encoding="ascii"))
    assert rec["summary"]["all_within_tolerance"] is True and rec["summary"]["n_runs"] == 2
    assert all(row["relative_difference"] < 1e-9 for row in rec["runs"])
    out2 = tmp_path / "rec2.json"
    cmd = [sys.executable, "-I", "-B", str(TOOL)] + tool_args(project, project["runs"], out2, "lptn__rw3__paper__s0")
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 2 and "fold paper" in r.stdout and not out2.exists()
