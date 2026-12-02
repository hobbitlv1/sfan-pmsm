"""Step 25: ``scripts/25_headline_bound.py``, the upper bound of the headline form. Made-up run folders
and made-up records only: the record's loaders of the bases (``_load_base``, ``base_spec_of``), the calibration groups
(``cv_groups_of``), the start classes and the launcher of the fits are fakes; ``05_margin_head.py`` is never run. The
fake launcher writes small head folders whose ``upper_preds.npz`` follow the format ``load_upper`` reads, and the REAL
``analyse_head`` of ``05_version_q.py`` and the real ``load_upper`` / ``offset_rows`` / ``summarise_upper`` of
``09_collect_results.py`` run on them under the replaced names.

Covered: the fourteen bases and heads, the two replaced names, ``patched`` restoring also on an exception; ``check``
(pass, and a wrong variant, fold, seed or group, a residue switched off, an unfinished run, a refusing loader, four
groups, an incomplete head folder); ``heads`` (the record's command and log, kept heads, a failing fit, a missing or
false bit-identity check, a wrong parameter count or margin block, refusals with nothing written, the real launcher
on a harmless command); ``read`` (the marker before the first prediction is opened, the two functions replaced during
the call and restored after it, also on an exception, no ``conformal__`` folder, the offsets by hand, the transfer
recomputed, refusals with nothing written, no repetition, a wrong session set failing the read); ``compare`` on
made-up records (values, differences, digits, no verdict words, a missing key refused, a failed check on the
submitted records) and on the record of the made-up read; ``selfcheck`` on the REAL tracked records."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from thermal.data.load import REPO_ROOT


def _load():
    name = "step25_headline_bound_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / "25_headline_bound.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _load()
S05, S09, SR = T.S05, T.S09, T.SR
ORIG_CV_RUN, ORIG_DEPLOYED_RUN = S05.cv_run, S05.deployed_run

EXPECTED_BASES = (
    [("runs", f"sfan__v3d-rpos__C__oracle__dg-slew1__s{s}") for s in (0, 1, 2)]
    + [("runs", f"sfan__v3d-rpos-cv{g}__C__oracle__dg-slew1__s0") for g in range(5)]
    + [("runs_minep800", f"sfan__v3d-rpos__A_prime__oracle__dg-slew1__s{s}") for s in (0, 1, 2)]
    + [("runs_minep800", f"sfan__v3d-rpos__B_prime__oracle__dg-slew1__s{s}") for s in (0, 1, 2)])
EXPECTED_HEADS = (
    [f"sfan__v3d-rpos-q95__C__oracle__dg-slew1__s{s}" for s in (0, 1, 2)]
    + [f"sfan__v3d-rpos-cv{g}-q95__C__oracle__dg-slew1__s0" for g in range(5)]
    + [f"sfan__v3d-rpos-q95__A_prime__oracle__dg-slew1__s{s}" for s in (0, 1, 2)]
    + [f"sfan__v3d-rpos-q95__B_prime__oracle__dg-slew1__s{s}" for s in (0, 1, 2)])

# the made-up world: five calibration groups of fold C (20 sessions; 62 and 72 also test sessions of A' and B')
GROUPS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 72], [17, 18, 19, 62]]
TESTS = {"C": (16, 20, 48, 53, 60), "A_prime": (60, 62, 74), "B_prime": (65, 72)}
SHORT_PID, SHORT_N, N = 13, 2000, 2480            # 13: no valid step after the 20-min burn-in (2400 samples)
ALL_IDS = sorted({p for g in GROUPS for p in g} | {p for v in TESTS.values() for p in v} | {58, 71})
CLASSES = {p: ("warm" if p in (48, 53, 72) else "near_coolant") for p in ALL_IDS}


def files_under(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def parse_name(name: str) -> dict:
    parts = name.split("__")
    var = parts[1]
    return {"variant": var, "fold": parts[2], "seed": int(parts[5][1:]),
            "cv_group": int(var.rsplit("-cv", 1)[1]) if "-cv" in var else None}


def made_up_series(head: str, tag: str, split: str, pid: int) -> dict:
    n = SHORT_N if pid == SHORT_PID else N
    t = np.arange(n, dtype=np.float64)
    r = np.random.default_rng(zlib.crc32(f"{head}/{tag}/{split}/{pid}".encode()))
    y0 = 40.0 + 15.0 * np.sin(2.0 * np.pi * t / 3000.0 + 0.1 * pid)
    y = y0 + (6.0 * np.exp(-((t - 2440.0) / 10.0) ** 2) if (tag == "cold" and pid == 53) else 0.0)
    yhat = y0 + 0.4 * np.sin(t / 97.0 + r.uniform(0.0, 6.0))
    margin = 2.0 + 0.5 * np.cos(t / 300.0 + r.uniform(0.0, 6.0))
    return {"y": y, "yhat": yhat, "margin": margin, "yplus": yhat + margin}


def splits_of(base: str) -> dict:
    p = parse_name(base)
    if p["cv_group"] is not None:
        return {"cal": GROUPS[p["cv_group"]], "test": TESTS["C"]}
    if p["fold"] == "C":
        return {"test": TESTS["C"], "val": (71,)}
    return {"test": TESTS[p["fold"]], "val": (58,)}


def write_head(root: Path, base: str, defect: str | None = None) -> Path:
    """A made-up head folder as ``run_margin_head`` leaves it (small files)."""
    head = SR.MarginSpec(base_run=base, name="q95").run_name
    d = root / head
    d.mkdir(parents=True)
    arrays = {}
    for tag in ("oracle", "cold"):
        for split, pids in splits_of(base).items():
            for pid in pids:
                for k, v in made_up_series(head, tag, split, pid).items():
                    arrays[f"{tag}/{split}/p{pid:03d}/{k}"] = v
    np.savez(d / "upper_preds.npz", **arrays)
    (d / "model.pt").write_bytes(f"made-up head {head}".encode())
    margin = SR.MarginSpec(base_run=base, name="q95").as_dict()
    checks = {"y_bit_identical_oracle": True, "y_bit_identical_cold": True,
              "cached_vs_forward_margin_max_abs_k": 1.2e-7}
    meta = {"run_name": head, "base_run": base, "margin": margin, "checks": checks, "n_params_trained": 11,
            "history": [{"epoch": 0, "loss": 0.75}, {"epoch": 99, "loss": 0.125}], "wall_s": 61.5}
    if defect == "no_cold_check":
        del checks["y_bit_identical_cold"]
    elif defect == "bit_false":
        checks["y_bit_identical_oracle"] = False
    elif defect == "n_params":
        meta["n_params_trained"] = 12
    elif defect == "epochs":
        margin["epochs"] = 50
    elif defect == "base_run":
        meta["base_run"] = "sfan__v3d-v1__C__oracle__dg-slew1__s0"
    (d / "margin_train.json").write_text(json.dumps(meta), encoding="utf-8")
    if defect != "no_done":
        (d / "done.json").write_text(json.dumps({"primary": head, "wall_s": 61.5}), encoding="utf-8")
    return d


@pytest.fixture
def world(tmp_path, monkeypatch):
    reports = tmp_path / "reports"
    monkeypatch.setattr(T, "REPORTS", reports)
    monkeypatch.setattr(T, "git_head", lambda: "0123456789abcdef0123456789abcdef01234567")
    for root, name in EXPECTED_BASES:
        d = reports / root / name
        d.mkdir(parents=True)
        (d / "model.pt").write_bytes(f"made-up base {name}".encode())
        (d / "done.json").write_text("{}", encoding="utf-8")
    w = SimpleNamespace(reports=reports, bad={}, loader_raises=set(), launched=[], fail=set(), defects={},
                        groups=[list(g) for g in GROUPS], sc_calls=0)

    def fake_load_base(run_dir):
        if Path(run_dir).name in w.loader_raises:
            raise ValueError("made-up: the state layout tag does not match")
        if not (Path(run_dir) / "model.pt").is_file():
            raise FileNotFoundError(f"{run_dir}/model.pt")
        b = w.bad.get(Path(run_dir).name, {})
        model = SimpleNamespace(cfg=SimpleNamespace(copper_residue_nonneg=b.get("nonneg", True)))
        return model, {}, {}

    def fake_base_spec_of(run_dir):
        spec = parse_name(Path(run_dir).name)
        spec.update({k: v for k, v in w.bad.get(Path(run_dir).name, {}).items() if k != "nonneg"})
        return SimpleNamespace(**spec)

    def fake_launch(cmd, log_path):
        w.launched.append({"cmd": list(cmd), "log": Path(log_path), "marker": T.marker_path().exists()})
        base, root = cmd[cmd.index("--base-run") + 1], Path(cmd[cmd.index("--runs-root") + 1])
        if base in w.fail:
            return 1
        write_head(root, base, w.defects.get(base))
        return 0

    def fake_start_classes():
        w.sc_calls += 1
        return dict(CLASSES)

    monkeypatch.setattr(SR, "_load_base", fake_load_base)
    monkeypatch.setattr(SR, "base_spec_of", fake_base_spec_of)
    monkeypatch.setattr(SR, "cv_groups_of", lambda fold: [list(g) for g in w.groups])
    monkeypatch.setattr(S05, "start_classes", fake_start_classes)
    monkeypatch.setattr(T, "launch_fit", fake_launch)
    return w


@pytest.fixture
def fitted(world):
    assert T.main(["heads"]) == 0
    world.launched.clear()
    return world


@pytest.fixture
def opened(monkeypatch):
    """Every ``np.load`` with the state of the marker and of the replaced names at that moment."""
    real = np.load
    calls = []

    def spy(path, *a, **k):
        calls.append({"path": Path(path), "marker": T.marker_path().exists(), "cv_run": S05.cv_run(0, "q95"),
                      "deployed_run": S05.deployed_run(1, "q95")})
        return real(path, *a, **k)

    monkeypatch.setattr(np, "load", spy)
    return calls


def head_dir(i: int, reports: Path) -> Path:
    return reports / EXPECTED_BASES[i][0] / EXPECTED_HEADS[i]


# ------------------------------------------------------------------------------------------------
# names, paths, patched
# ------------------------------------------------------------------------------------------------
def test_the_fourteen_bases_their_heads_and_the_replaced_names():
    assert [(b.root, b.name) for b in T.BASES] == EXPECTED_BASES
    assert [b.head for b in T.BASES] == EXPECTED_HEADS
    assert [T.headline_cv_run(g, "q95") for g in range(5)] == EXPECTED_HEADS[3:8]
    assert [T.headline_deployed_run(s, "q95") for s in (0, 1, 2)] == EXPECTED_HEADS[:3]
    assert [T.cross_head(f, s) for f in ("A_prime", "B_prime") for s in (0, 1, 2)] == EXPECTED_HEADS[8:]
    assert [(b.variant, b.fold, b.seed, b.cv_group) for b in T.BASES[3:8]] == \
        [(f"v3d-rpos-cv{g}", "C", 0, g) for g in range(5)]
    assert T.REPORTS == REPO_ROOT / "reports"
    assert T.marker_path() == REPO_ROOT / "reports" / "step25_headline_bound.read.json"
    assert T.done_path() == REPO_ROOT / "reports" / "step25_headline_bound.done.json"
    assert T.record_path() == REPO_ROOT / "reports" / "step25_headline_bound.json"
    assert T.heads_record_path() == REPO_ROOT / "reports" / "step25_headline_bound_heads.json"
    assert T.heads_log("runs") == REPO_ROOT / "reports" / "runs" / "_matrix" / "rev1_bound_heads.log"
    assert T.TEST_SESSIONS == TESTS and S09.TESTS == TESTS
    assert T.SUB_Q95_KEY.isascii() is False and T.SUB_Q95_KEY.endswith("raw + c (q95 head)")
    assert (REPO_ROOT / "scripts" / "25_headline_bound.py").read_bytes().isascii()
    assert Path(__file__).read_bytes().isascii()
    # the wrapped module keeps its own names outside a call
    assert S05.cv_run(2, "q95") == "sfan__v3d-cv2-q95__C__oracle__dg-slew1__s0"
    assert S05.deployed_run(1, "q95") == "sfan__v3-dense-q95__C__oracle__dg-slew1__s1"


def test_patched_replaces_and_restores_also_on_an_exception():
    with T.patched(S05, cv_run=T.headline_cv_run, deployed_run=T.headline_deployed_run):
        assert S05.cv_run(4, "q95") == EXPECTED_HEADS[7] and S05.deployed_run(2, "q95") == EXPECTED_HEADS[2]
    assert S05.cv_run is ORIG_CV_RUN and S05.deployed_run is ORIG_DEPLOYED_RUN
    with pytest.raises(RuntimeError, match="made-up"):
        with T.patched(S05, cv_run=T.headline_cv_run, deployed_run=T.headline_deployed_run):
            raise RuntimeError("made-up")
    assert S05.cv_run is ORIG_CV_RUN and S05.deployed_run is ORIG_DEPLOYED_RUN


def test_create_exclusive_never_replaces_a_file(tmp_path):
    p = tmp_path / "marker.json"
    T.create_exclusive(p, '{"a": 1}\n')
    with pytest.raises(T.MarkerExists):
        T.create_exclusive(p, '{"a": 2}\n')
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": 1}
    assert [q.name for q in tmp_path.iterdir()] == ["marker.json"]


# ------------------------------------------------------------------------------------------------
# check
# ------------------------------------------------------------------------------------------------
def test_check_passes_and_writes_nothing(world, capsys):
    before = files_under(world.reports)
    assert T.main(["check"]) == 0
    out = capsys.readouterr().out
    assert out.count("[check] PASS ") == 14 and "FAIL" not in out
    assert out.count("head sfan__") == 14 and out.count(": absent") >= 14
    assert "5 groups" in out
    assert files_under(world.reports) == before


@pytest.mark.parametrize("i, bad, text", [
    (1, {"variant": "v3d-v1"}, "spec.variant 'v3d-v1'"),
    (4, {"cv_group": None}, "spec.cv_group None (expected 1)"),
    (0, {"cv_group": 0}, "spec.cv_group 0 (expected None)"),
    (9, {"seed": 2}, "spec.seed 2 (expected 1)"),
    (12, {"fold": "A_prime"}, "spec.fold 'A_prime'"),
    (10, {"nonneg": False}, "copper_residue_nonneg = False"),
    (11, {"nonneg": 1}, "copper_residue_nonneg = 1"),
])
def test_check_fails_on_a_wrong_base(world, capsys, i, bad, text):
    world.bad[EXPECTED_BASES[i][1]] = bad
    assert T.main(["check"]) == 1
    out = capsys.readouterr().out
    assert out.count("[check] PASS ") == 13 and out.count("[check] FAIL ") == 1 and text in out
    assert "[check] FAILED" in out


def test_check_fails_on_an_unfinished_run_and_a_refusing_loader(world, capsys):
    (world.reports / EXPECTED_BASES[8][0] / EXPECTED_BASES[8][1] / "done.json").unlink()
    world.loader_raises.add(EXPECTED_BASES[5][1])
    assert T.main(["check"]) == 1
    out = capsys.readouterr().out
    assert out.count("[check] FAIL ") == 2
    assert "no done.json" in out and "_load_base refused it" in out


def test_check_needs_five_calibration_groups(world, capsys):
    world.groups = world.groups[:4]
    assert T.main(["check"]) == 1
    assert "has 4 groups (expected 5)" in capsys.readouterr().out


def test_check_reports_the_head_states(world, capsys):
    write_head(world.reports / "runs", EXPECTED_BASES[0][1])
    assert T.main(["check"]) == 0
    assert "complete (done.json)" in capsys.readouterr().out
    write_head(world.reports / "runs_minep800", EXPECTED_BASES[13][1], "no_done")
    assert T.main(["check"]) == 1
    out = capsys.readouterr().out
    assert out.count("[check] PASS ") == 14 and "PRESENT WITHOUT done.json" in out


# ------------------------------------------------------------------------------------------------
# heads
# ------------------------------------------------------------------------------------------------
def test_heads_fits_the_fourteen_with_the_record_command(world):
    assert T.main(["heads"]) == 0
    assert len(world.launched) == 14
    for (root, base), call in zip(EXPECTED_BASES, world.launched):
        assert call["cmd"] == [sys.executable, "-I", "scripts/05_margin_head.py", "--base-run", base, "--name", "q95",
                               "--runs-root", str(world.reports / root)]
        assert call["log"] == world.reports / root / "_matrix" / "rev1_bound_heads.log"
        assert not call["marker"]
    rec = json.loads(T.heads_record_path().read_text(encoding="utf-8"))
    assert rec["plan"] == "71.31" and rec["stage"] == "heads" and rec["n_heads"] == 14 and rec["host"]
    assert rec["torch"] == SR.torch.__version__ and rec["git_head"].startswith("0123")
    assert [(h["root"], h["base"], h["head"]) for h in rec["heads"]] == \
        [(r, b, h) for (r, b), h in zip(EXPECTED_BASES, EXPECTED_HEADS)]
    for i, h in enumerate(rec["heads"]):
        d = head_dir(i, world.reports)
        assert h["fitted"] == "now" and h["returncode"] == 0 and h["verified"] is True
        assert h["model_pt_sha256"] == sha(d / "model.pt") and h["upper_preds_sha256"] == sha(d / "upper_preds.npz")
        assert h["upper_preds_bytes"] == (d / "upper_preds.npz").stat().st_size
        base_pt = world.reports / EXPECTED_BASES[i][0] / EXPECTED_BASES[i][1] / "model.pt"
        assert h["base_model_pt_sha256"] == sha(base_pt)
        assert h["final_loss"] == 0.125 and h["wall_s"] == 61.5 and h["n_params_trained"] == 11
        assert h["checks"]["y_bit_identical_oracle"] is True and h["checks"]["y_bit_identical_cold"] is True
        assert h["margin"]["tau"] == 0.95 and h["margin"]["epochs"] == 100 and h["margin"]["name"] == "q95"
    assert T.heads_record_path().read_bytes().isascii()
    assert not T.marker_path().exists() and not T.record_path().exists()


def test_heads_keeps_complete_heads_and_a_failed_fit_stops_the_stage(world, capsys):
    world.fail.add(EXPECTED_BASES[5][1])
    assert T.main(["heads"]) == 1
    assert [c["cmd"][4] for c in world.launched] == [b for _, b in EXPECTED_BASES[:6]]
    assert not T.heads_record_path().exists()
    assert "failed with exit code 1" in capsys.readouterr().out
    world.fail.clear()
    world.launched.clear()
    first = {i: sha(head_dir(i, world.reports) / "upper_preds.npz") for i in range(5)}
    assert T.main(["heads"]) == 0
    assert [c["cmd"][4] for c in world.launched] == [b for _, b in EXPECTED_BASES[5:]]
    rec = json.loads(T.heads_record_path().read_text(encoding="utf-8"))
    assert [h["fitted"] for h in rec["heads"]] == ["kept"] * 5 + ["now"] * 9
    assert [h["returncode"] for h in rec["heads"][:5]] == [None] * 5
    assert {i: sha(head_dir(i, world.reports) / "upper_preds.npz") for i in range(5)} == first
    world.launched.clear()
    assert T.main(["heads"]) == 0 and world.launched == []          # nothing missing: nothing fitted


@pytest.mark.parametrize("defect, text", [
    ("no_cold_check", "the check y_bit_identical_cold is missing"),
    ("bit_false", "y_bit_identical_oracle is False"),
    ("n_params", "n_params_trained 12 (expected 11)"),
    ("epochs", "margin.epochs 50 (expected 100)"),
    ("base_run", "base_run 'sfan__v3d-v1__C__oracle__dg-slew1__s0'"),
])
def test_heads_stops_when_a_head_fails_its_checks(world, capsys, defect, text):
    world.defects[EXPECTED_BASES[2][1]] = defect
    assert T.main(["heads"]) == 1
    assert len(world.launched) == 3
    assert not T.heads_record_path().exists()
    out = capsys.readouterr().out
    assert "fails its checks" in out and text in out


def test_heads_checks_a_kept_head_too(world, capsys):
    write_head(world.reports / "runs_minep800", EXPECTED_BASES[12][1], "bit_false")
    assert T.main(["heads"]) == 1
    assert len(world.launched) == 12 and not T.heads_record_path().exists()
    assert "(kept) fails its checks" in capsys.readouterr().out


def test_heads_refused_with_an_incomplete_head_folder(world, capsys):
    write_head(world.reports / "runs", EXPECTED_BASES[6][1], "no_done")
    before = files_under(world.reports)
    assert T.main(["heads"]) == 2
    assert world.launched == [] and files_under(world.reports) == before
    assert "REFUSED" in capsys.readouterr().out


def test_heads_refused_when_check_fails_or_the_read_started(world):
    world.bad[EXPECTED_BASES[0][1]] = {"nonneg": False}
    before = files_under(world.reports)
    assert T.main(["heads"]) == 2
    assert world.launched == [] and files_under(world.reports) == before
    world.bad.clear()
    T.marker_path().write_text("{}", encoding="utf-8")
    before = files_under(world.reports)
    assert T.main(["heads"]) == 2
    assert world.launched == [] and files_under(world.reports) == before


def test_the_real_launcher_appends_the_output_to_the_log(tmp_path):
    log_path = tmp_path / "_matrix" / "rev1_bound_heads.log"
    cmd = [sys.executable, "-I", "-c", "import os, sys; print('made-up fit output', os.getcwd()); "
           "print('to stderr', file=sys.stderr)"]
    assert T.launch_fit(cmd, log_path) == 0
    assert T.launch_fit([sys.executable, "-I", "-c", "import sys; sys.exit(3)"], log_path) == 3
    text = log_path.read_text(encoding="utf-8")
    assert text.count("start: ") == 2 and "exit code 0" in text and "exit code 3" in text
    assert f"made-up fit output {T.REPO}" in text                      # run from the repository root
    assert "to stderr" in text
    assert text.index("made-up fit output") < text.index("exit code 0") < text.index("exit code 3")


# ------------------------------------------------------------------------------------------------
# read
# ------------------------------------------------------------------------------------------------
def by_hand_offsets(reports: Path) -> dict:
    """c, n, k of the session-max score from the made-up cross-validation heads, without the conformal module."""
    out = {}
    for init, burn in (("oracle", 0), ("cold", 2400)):
        scores = []
        for g, ids in enumerate(GROUPS):
            with np.load(reports / "runs" / EXPECTED_HEADS[3 + g] / "upper_preds.npz") as z:
                for p in ids:
                    y, yp = z[f"{init}/cal/p{p:03d}/y"], z[f"{init}/cal/p{p:03d}/yplus"]
                    assert np.abs(np.diff(y)).max() < 2.0                    # no label spike in the made-up world
                    if len(y) > burn:
                        scores.append(float(np.max((y - yp)[burn:])))
        s = sorted(scores)
        for a, alpha in (("0.10", 0.10), ("0.05", 0.05)):
            k = math.ceil((len(s) + 1) * (1.0 - alpha) - 1e-9)
            out[f"{init}@{a}"] = {"c": s[k - 1], "n": len(s), "k": k}
    return out


def test_read_end_to_end(fitted, opened):
    reports = fitted.reports
    assert T.main(["read"]) == 0
    # every prediction opened after the marker, the eight fold-C heads under the replaced names
    assert len(opened) == 14 and all(c["marker"] for c in opened)
    assert {c["path"] for c in opened} == {head_dir(i, reports) / "upper_preds.npz" for i in range(14)}
    assert all(c["cv_run"] == EXPECTED_HEADS[3] and c["deployed_run"] == EXPECTED_HEADS[1] for c in opened[:8])
    assert all(c["cv_run"] == "sfan__v3d-cv0-q95__C__oracle__dg-slew1__s0" for c in opened[8:])
    assert S05.cv_run is ORIG_CV_RUN and S05.deployed_run is ORIG_DEPLOYED_RUN
    assert not [p for root in ("runs", "runs_minep800") for p in (reports / root).iterdir()
                if p.name.startswith("conformal__")]
    assert fitted.sc_calls == 1
    # the marker
    mk = json.loads(T.marker_path().read_text(encoding="utf-8"))
    hrec = json.loads(T.heads_record_path().read_text(encoding="utf-8"))
    assert mk["plan"] == "71.31" and mk["stage"] == "read" and "made once" in mk["read_once"]
    assert mk["git_head"].startswith("0123") and mk["host"] and mk["command"] == "scripts/25_headline_bound.py read"
    assert mk["heads_record"]["sha256"] == sha(T.heads_record_path())
    assert [h["head"] for h in mk["heads"]] == EXPECTED_HEADS
    assert [h["upper_preds_sha256"] for h in mk["heads"]] == [h["upper_preds_sha256"] for h in hrec["heads"]]
    assert mk["wrapped_scripts"] == {f"scripts/{f}": sha(REPO_ROOT / "scripts" / f)
                                     for f in ("05_margin_head.py", "05_version_q.py", "09_collect_results.py")}
    assert mk["tool_sha256"] == sha(REPO_ROOT / "scripts" / "25_headline_bound.py")
    # the record
    rec = json.loads(T.record_path().read_text(encoding="utf-8"))
    assert T.record_path().read_bytes().isascii()
    assert rec["plan"] == "71.31" and rec["variant"] == "v3d-rpos"
    assert rec["heads_record"]["sha256"] == mk["heads_record"]["sha256"]
    fc = rec["fold_c"]
    assert fc["fold"] == "C" and fc["cv_groups"] == GROUPS and fc["alphas"] == [0.1, 0.05]
    assert fc["inits"] == {"oracle": 0.0, "cold": 1200.0}
    assert fc["extra_protocols"] == {"oracle-settle60": ["oracle", 60.0]}
    q = fc["q95"]
    assert q["cv_runs"] == EXPECTED_HEADS[3:8] and q["deployed_runs"] == EXPECTED_HEADS[:3]
    assert set(q["inits"]) == {"oracle", "cold", "oracle-settle60"}
    hand = by_hand_offsets(reports)
    for init in ("oracle", "cold"):
        m = q["inits"][init]["modes"]["max"]
        for a in ("0.10", "0.05"):
            off = m["alphas"][a]["offset"]
            assert off["c_conf"] == pytest.approx(hand[f"{init}@{a}"]["c"], abs=1e-12)
            assert (off["n"], off["k"]) == (hand[f"{init}@{a}"]["n"], hand[f"{init}@{a}"]["k"])
            assert sorted(m["alphas"][a]["seeds"]) == ["0", "1", "2"]
            for sd in m["alphas"][a]["seeds"].values():
                assert sorted({r["profile_id"] for r in sd["rows"]}) == list(TESTS["C"])
    assert [p for p, v in q["inits"]["cold"]["modes"]["max"]["scores"].items() if v is None] == [str(SHORT_PID)]
    assert hand["oracle@0.10"]["n"] == 20 and hand["cold@0.10"]["n"] == 19
    # the transfer: the fold-C offsets, recomputed with the collector's own functions
    tr = rec["transfer"]
    assert tr["heads"] == {"A_prime": EXPECTED_HEADS[8:11], "B_prime": EXPECTED_HEADS[11:]}
    for fold, first in (("A_prime", 8), ("B_prime", 11)):
        ups = {s: S09.load_upper(head_dir(first + s, reports)) for s in (0, 1, 2)}
        for init, burn in (("oracle", 0.0), ("cold", 1200.0)):
            for a in ("0.10", "0.05"):
                ia = f"{init}@{a}"
                c = q["inits"][init]["modes"]["max"]["alphas"][a]["offset"]["c_conf"]
                assert tr["offsets"][ia]["c"] == c
                items = [(s, p, d["y"], d["yhat"], d["yplus"]) for s in (0, 1, 2)
                         for p, d in ups[s][init]["test"].items()]
                rr = S09.offset_rows(items, c, burn, CLASSES)
                want = {"all": S09.summarise_upper(rr)}
                for cls in sorted({r["start_class"] for r in rr}):
                    want[cls] = S09.summarise_upper([r for r in rr if r["start_class"] == cls])
                assert tr["results"][fold][ia] == json.loads(T.json_text(want))
                assert tr["results"][fold][ia]["all"]["n_sessions"] == 3 * len(TESTS[fold])
                assert tr["rows"][fold][ia] == json.loads(T.json_text(rr))
    assert set(tr["results"]["B_prime"]["oracle@0.10"]) == {"all", "near_coolant", "warm"}
    # the cold start of the made-up world violates session 53 (a bump after the burn-in)
    cold_rows = q["inits"]["cold"]["modes"]["max"]["alphas"]["0.10"]["seeds"]["0"]["rows"]
    assert [r["violated"] for r in cold_rows if r["variant"] == "calibrated" and r["profile_id"] == 53] == [1.0]
    # the done file
    done = json.loads(T.done_path().read_text(encoding="utf-8"))
    assert done["outcome"] == "finished" and done["error"] is None and done["marker_time"] == mk["time"]
    assert done["record_sha256"] == sha(T.record_path()) and done["record_bytes"] == T.record_path().stat().st_size
    assert done["failed_file"] is None and done["failed_file_sha256"] is None and done["failed_file_bytes"] is None
    assert not T.failed_path().exists()
    assert not [p for p in reports.iterdir() if ".tmp" in p.name]
    assert not (reports / "step25_headline_bound.md").exists()


def test_read_is_not_repeatable_and_has_no_force(fitted, opened, capsys):
    assert T.main(["read"]) == 0
    state = files_under(fitted.reports)
    n_open = len(opened)
    assert T.main(["read"]) == 2
    assert len(opened) == n_open and files_under(fitted.reports) == state
    assert "REFUSED" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        T.main(["read", "--force"])
    assert e.value.code == 2
    assert T.main(["heads"]) == 2                                      # the read started: no heads record rewrite
    assert files_under(fitted.reports) == state
    assert T.main(["check"]) == 0
    assert "EXISTS, the read was made or started (finished)" in capsys.readouterr().out


@pytest.mark.parametrize("what", ["marker", "done", "record", "failed file", "no heads record", "thirteen heads",
                                  "stale npz", "stale base", "not verified", "check fails"])
def test_read_refusals_write_nothing(fitted, opened, capsys, what):
    reports = fitted.reports
    hp = T.heads_record_path()
    if what == "marker":
        T.marker_path().write_text('{"made_up": "an earlier marker"}', encoding="utf-8")
    elif what == "done":
        T.done_path().write_text("{}", encoding="utf-8")
    elif what == "record":
        T.record_path().write_text("{}", encoding="utf-8")
    elif what == "failed file":
        T.failed_path().write_text("{}", encoding="utf-8")
    elif what == "no heads record":
        hp.unlink()
    elif what == "thirteen heads":
        doc = json.loads(hp.read_text(encoding="utf-8"))
        doc["heads"] = doc["heads"][:13]
        hp.write_text(json.dumps(doc), encoding="utf-8")
    elif what == "stale npz":
        with open(head_dir(9, reports) / "upper_preds.npz", "ab") as fh:
            fh.write(b"\0")
    elif what == "stale base":
        (reports / EXPECTED_BASES[4][0] / EXPECTED_BASES[4][1] / "model.pt").write_bytes(b"another made-up base")
    elif what == "not verified":
        doc = json.loads(hp.read_text(encoding="utf-8"))
        doc["heads"][7]["verified"] = False
        hp.write_text(json.dumps(doc), encoding="utf-8")
    else:
        fitted.bad[EXPECTED_BASES[13][1]] = {"variant": "v3d-v1"}
    before = files_under(reports)
    assert T.main(["read"]) == 2
    assert opened == [] and fitted.sc_calls == 0
    assert files_under(reports) == before
    out = capsys.readouterr().out
    assert "REFUSED" in out
    if what == "stale npz":
        assert "differs from the heads record" in out
    if what in ("marker", "done", "record", "failed file"):
        assert "the read was made or started" in out


def test_an_exception_inside_the_read_keeps_the_marker_and_restores_the_names(fitted, opened, monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("made-up failure inside analyse_head")

    monkeypatch.setattr(S05, "profile_score", boom)
    assert T.main(["read"]) == 1
    assert S05.cv_run is ORIG_CV_RUN and S05.deployed_run is ORIG_DEPLOYED_RUN
    assert opened and all(c["marker"] for c in opened)
    assert T.marker_path().is_file() and not T.record_path().exists()
    done = json.loads(T.done_path().read_text(encoding="utf-8"))
    assert done["outcome"] == "failed" and "made-up failure inside analyse_head" in done["error"]
    assert done["record_sha256"] is None
    # nothing existed yet: no failed file
    assert not T.failed_path().exists()
    assert done["failed_file"] is None and done["failed_file_sha256"] is None and done["failed_file_bytes"] is None
    capsys.readouterr()
    assert T.main(["read"]) == 2
    assert "(failed)" in capsys.readouterr().out


def failed_doc_and_done() -> tuple[dict, dict]:
    """The failed file and the done file of a failed read (the done file must name the failed file)."""
    fp = T.failed_path()
    assert fp.is_file() and fp.read_bytes().isascii()
    done = json.loads(T.done_path().read_text(encoding="utf-8"))
    assert done["outcome"] == "failed"
    assert done["failed_file"] == T.rel(fp) and done["failed_file_sha256"] == sha(fp)
    assert done["failed_file_bytes"] == fp.stat().st_size
    doc = json.loads(fp.read_text(encoding="utf-8"))
    assert doc["plan"] == "71.31" and doc["stage"] == "read" and doc["status"] == "failed" and doc["time"]
    assert "never the record" in doc["note"]
    assert doc["heads_record"] == {"path": T.rel(T.heads_record_path()), "sha256": sha(T.heads_record_path())}
    assert doc["error"] == done["error"]
    assert not T.record_path().exists()
    return doc, done


def assert_fold_c_block(fc: dict, reports: Path) -> None:
    """The fold-C block in the shape of the record, with the offsets by hand."""
    assert fc["fold"] == "C" and fc["cv_groups"] == GROUPS and fc["alphas"] == [0.1, 0.05]
    assert fc["inits"] == {"oracle": 0.0, "cold": 1200.0}
    assert fc["extra_protocols"] == {"oracle-settle60": ["oracle", 60.0]}
    q = fc["q95"]
    assert q["cv_runs"] == EXPECTED_HEADS[3:8] and q["deployed_runs"] == EXPECTED_HEADS[:3]
    hand = by_hand_offsets(reports)
    for init in ("oracle", "cold"):
        for a in ("0.10", "0.05"):
            off = q["inits"][init]["modes"]["max"]["alphas"][a]["offset"]
            assert off["c_conf"] == pytest.approx(hand[f"{init}@{a}"]["c"], abs=1e-12)
            assert (off["n"], off["k"]) == (hand[f"{init}@{a}"]["n"], hand[f"{init}@{a}"]["k"])


def test_a_wrong_session_set_fails_the_read_and_keeps_what_it_computed(fitted, opened, monkeypatch, capsys):
    monkeypatch.setitem(T.TEST_SESSIONS, "A_prime", (60, 62, 75))
    assert T.main(["read"]) == 1
    assert S05.cv_run is ORIG_CV_RUN and not T.record_path().exists()
    doc, done = failed_doc_and_done()
    assert "A_prime seed 0 oracle: test sessions [60, 62, 74]" in done["error"]
    assert_fold_c_block(doc["fold_c"], fitted.reports)
    tr = doc["transfer"]
    q = doc["fold_c"]["q95"]["inits"]
    for init in ("oracle", "cold"):
        for a in ("0.10", "0.05"):
            off = q[init]["modes"]["max"]["alphas"][a]["offset"]
            assert tr["offsets"][f"{init}@{a}"] == {"c": off["c_conf"], "n": off["n"], "k": off["k"]}
    assert tr["results"] == {} and tr["rows"] == {}                     # A' raised before it was finished
    capsys.readouterr()
    assert T.main(["check"]) == 0
    assert "step25_headline_bound.failed.json: exists" in capsys.readouterr().out


def test_a_wrong_fold_c_session_set_fails_the_read_and_keeps_the_fold_c_result(fitted, opened, monkeypatch):
    monkeypatch.setitem(T.TEST_SESSIONS, "C", (16, 20, 48, 53))
    assert T.main(["read"]) == 1
    doc, done = failed_doc_and_done()
    assert "fold C:" in done["error"] and "test sessions" in done["error"]
    assert len(opened) == 8                                              # the transfer was not started
    assert_fold_c_block(doc["fold_c"], fitted.reports)                   # the result that failed its requirement
    rows = doc["fold_c"]["q95"]["inits"]["oracle"]["modes"]["max"]["alphas"]["0.10"]["seeds"]["0"]["rows"]
    assert sorted({r["profile_id"] for r in rows}) == [16, 20, 48, 53, 60]
    assert doc["transfer"] is None


def test_a_record_that_cannot_be_written_keeps_fold_c_and_both_folds(fitted, opened, monkeypatch):
    real = T.create_exclusive

    def refuse_the_record(path, text):
        if Path(path) == T.record_path():
            raise OSError("made-up: the record cannot be written")
        return real(path, text)

    monkeypatch.setattr(T, "create_exclusive", refuse_the_record)
    assert T.main(["read"]) == 1
    doc, done = failed_doc_and_done()
    assert "made-up: the record cannot be written" in done["error"]
    assert_fold_c_block(doc["fold_c"], fitted.reports)
    tr = doc["transfer"]
    assert set(tr["results"]) == {"A_prime", "B_prime"} and set(tr["rows"]) == {"A_prime", "B_prime"}
    assert tr["heads"] == {"A_prime": EXPECTED_HEADS[8:11], "B_prime": EXPECTED_HEADS[11:]}
    for fold, n in (("A_prime", 9), ("B_prime", 6)):
        assert set(tr["results"][fold]) == {"oracle@0.10", "oracle@0.05", "cold@0.10", "cold@0.05"}
        assert tr["results"][fold]["oracle@0.10"]["all"]["n_sessions"] == n
        assert len(tr["rows"][fold]["cold@0.05"]) == n
    assert not [p for p in fitted.reports.iterdir() if ".tmp" in p.name]


def test_a_failed_file_that_cannot_be_written_is_named_in_the_done_error(fitted, opened, monkeypatch):
    real = T.create_exclusive

    def refuse_both(path, text):
        if Path(path) in (T.record_path(), T.failed_path()):
            raise OSError(f"made-up: {Path(path).name} cannot be written")
        return real(path, text)

    monkeypatch.setattr(T, "create_exclusive", refuse_both)
    assert T.main(["read"]) == 1
    assert not T.failed_path().exists() and not T.record_path().exists() and T.marker_path().is_file()
    done = json.loads(T.done_path().read_text(encoding="utf-8"))
    assert done["outcome"] == "failed" and done["failed_file"] is None and done["failed_file_sha256"] is None
    assert "step25_headline_bound.json cannot be written" in done["error"]
    assert "the failed file could not be written" in done["error"]
    assert "step25_headline_bound.failed.json cannot be written" in done["error"]


def test_the_failed_file_is_never_replaced(fitted, opened, monkeypatch, capsys):
    monkeypatch.setitem(T.TEST_SESSIONS, "B_prime", (65, 73))
    assert T.main(["read"]) == 1
    doc, _ = failed_doc_and_done()
    assert set(doc["transfer"]["results"]) == {"A_prime"}               # A' finished, B' raised
    state = files_under(fitted.reports)
    n_open = len(opened)
    monkeypatch.setitem(T.TEST_SESSIONS, "B_prime", (65, 72))
    capsys.readouterr()
    assert T.main(["read"]) == 2
    assert "step25_headline_bound.failed.json exists" in capsys.readouterr().out
    assert T.main(["heads"]) == 2
    assert len(opened) == n_open and files_under(fitted.reports) == state
    assert fitted.launched == []
    # the failed file alone (marker and done file gone) still refuses both stages
    T.marker_path().unlink()
    T.done_path().unlink()
    state = files_under(fitted.reports)
    assert T.main(["read"]) == 2 and T.main(["heads"]) == 2
    assert files_under(fitted.reports) == state and len(opened) == n_open


def test_the_docstring_names_the_failed_file():
    doc = T.__doc__
    assert "reports/step25_headline_bound.failed.json" in doc
    assert "NEVER the record of the read" in doc and "``compare`` never reads the failed file" in doc


# ------------------------------------------------------------------------------------------------
# compare and the check on the submitted records
# ------------------------------------------------------------------------------------------------
def q95_block(c, n, k, null_cold, mm, over_viol, cv_eps, cold_long, cold_cov):
    """A fold-C block with the keys the comparison reads. ``over_viol``: {init: [(seed, pid, episodes, max K)]}."""
    inits = {}
    for init in ("oracle", "cold"):
        alphas = {}
        for a, da in (("0.10", 0.0), ("0.05", 0.6)):
            viol = over_viol[init]
            seeds = {}
            for s in (0, 1, 2):
                rows = []
                for variant in ("raw", "calibrated"):
                    for p in TESTS["C"]:
                        v = next((x for x in viol if x[0] == s and x[1] == p), None) if variant == "calibrated" \
                            else None
                        rows.append({"variant": variant, "profile_id": p, "violated": 1.0 if v else 0.0,
                                     "n_violation_episodes": float(v[2]) if v else 0.0,
                                     "max_violation_k": v[3] if v else 0.0})
                seeds[str(s)] = {"rows": rows, "summary": {}}
            maxv = [max([x[3] for x in viol if x[0] == s] or [0.0]) for s in (0, 1, 2)]
            over = {"coverage": {"mean": cold_cov if init == "cold" else 1.0},
                    "min_profile_coverage": cold_cov - 0.04 if init == "cold" else 1.0,
                    "mean_margin_k": {"mean": mm[init] + da}, "n_profiles_violated_total": len(viol),
                    "n_profile_evaluations": 15, "max_violation_k": {"values": maxv},
                    "longest_violation_s": cold_long if init == "cold" else 0.0}
            eps = cv_eps[init]
            cvp = {"summary": {"pooled": {"n_profiles_violated": sum(1 for p in eps if eps[p])}, "n_profiles": 5},
                   "rows": [{"profile_id": p, "n_violation_episodes": float(eps.get(p, 0))} for p in TESTS["C"]]}
            alphas[a] = {"offset": {"c_conf": c[init] + da, "n": n[init], "k": k[init] + (3 if a == "0.05" else 0)},
                         "seeds": seeds, "over_seeds": {"calibrated": over}, "cv_plus": cvp}
        scores = {str(p): (None if init == "cold" and p in null_cold else 0.5) for p in range(1, 65)}
        inits[init] = {"modes": {"max": {"alphas": alphas, "scores": scores}}}
    return {"cv_runs": [], "deployed_runs": [], "inits": inits}


def transfer_block(spec):
    """{fold: {init@alpha: summary}} from {(fold, init@alpha): (n_violated, mean margin, max K, longest s, pairs)}."""
    out = {}
    for fold, nn in (("A_prime", 9), ("B_prime", 6)):
        for init in ("oracle", "cold"):
            for a in ("0.10", "0.05"):
                nv, mm, mx, lv, pairs = spec.get((fold, f"{init}@{a}"), (0, 5.3, 0.0, 0.0, []))
                out.setdefault(fold, {})[f"{init}@{a}"] = {
                    "n_sessions": nn, "n_violated": nv, "mean_margin_k": mm, "max_violation_k": mx,
                    "longest_violation_s": lv, "violated_sessions": [list(x) for x in pairs], "coverage": 1.0}
    return out


def submitted_records():
    q = q95_block(c={"oracle": 3.804370880126953, "cold": 2.801513671875}, n={"oracle": 64, "cold": 62},
                  k={"oracle": 59, "cold": 57}, null_cold=(46, 47), mm={"oracle": 5.317537443606297, "cold": 4.2767},
                  over_viol={"oracle": [], "cold": [(0, 53, 11, 4.441684722900391), (1, 53, 18, 4.273445129394531),
                                                    (2, 53, 30, 4.540199279785156)]},
                  cv_eps={"oracle": {}, "cold": {53: 29}}, cold_long=789.0, cold_cov=0.9865486968449931)
    sub_q = {"fold": "C", "cv_groups": GROUPS, "alphas": [0.1, 0.05], "q95": q}
    tr = transfer_block({("A_prime", "oracle@0.10"): (0, 5.471449823104105, 0.0, 0.0, []),
                         ("B_prime", "oracle@0.10"): (0, 5.142342501998649, 0.0, 0.0, []),
                         ("B_prime", "cold@0.10"): (3, 4.13, 0.8849563598632812, 59.5, [(0, 72), (1, 72), (2, 72)])})
    sub_t = {"offset_transfer": {"offsets": {}, "results": {
        f: {ia: {T.SUB_Q95_KEY: {"all": v}, "margin-free": {"all": {}}} for ia, v in r.items()}
        for f, r in tr.items()}}}
    return sub_q, sub_t


def new_record():
    q = q95_block(c={"oracle": 3.95, "cold": 2.70}, n={"oracle": 64, "cold": 63}, k={"oracle": 59, "cold": 58},
                  null_cold=(47,), mm={"oracle": 5.40, "cold": 4.30},
                  over_viol={"oracle": [(2, 20, 2, 0.31)], "cold": [(0, 53, 9, 4.61), (2, 48, 1, 0.12)]},
                  cv_eps={"oracle": {}, "cold": {53: 25, 48: 1}}, cold_long=801.0, cold_cov=0.9872)
    tr = transfer_block({("A_prime", "oracle@0.10"): (0, 5.62, 0.0, 0.0, []),
                         ("B_prime", "oracle@0.10"): (0, 5.04, 0.0, 0.0, []),
                         ("B_prime", "cold@0.10"): (1, 4.2, 0.51, 30.0, [(1, 72)])})
    return {"plan": "71.31", "fold_c": {"fold": "C", "cv_groups": GROUPS, "q95": q},
            "transfer": {"offsets": {}, "results": {f: {ia: {"all": v} for ia, v in r.items()} for f, r in tr.items()}}}


def write_compare_inputs(tmp_path, sub_q=None, sub_t=None, new=None):
    sq, st = submitted_records()
    paths = {"q": tmp_path / "sub_q.json", "t": tmp_path / "sub_t.json", "n": tmp_path / "new.json"}
    paths["q"].write_text(json.dumps(sq if sub_q is None else sub_q), encoding="utf-8")
    paths["t"].write_text(json.dumps(st if sub_t is None else sub_t), encoding="utf-8")
    paths["n"].write_text(json.dumps(new_record() if new is None else new), encoding="utf-8")
    return ["compare", "--submitted", str(paths["q"]), "--submitted-transfer", str(paths["t"]),
            "--new", str(paths["n"])]


def test_the_made_up_submitted_records_pass_the_check():
    sq, st = submitted_records()
    assert T.submitted_check(sq, st) == []


def test_compare_on_made_up_records(world, tmp_path):
    assert T.main(write_compare_inputs(tmp_path)) == 0
    rec = json.loads(T.compare_path("json").read_text(encoding="utf-8"))
    md = T.compare_path("md").read_text(encoding="utf-8")
    assert md.isascii() and T.compare_path("json").read_bytes().isascii()
    it = {x["id"]: x for x in rec["items"]}
    assert it["C.oracle.a0.10.c_conf"]["submitted"] == 3.804370880126953 and it["C.oracle.a0.10.c_conf"]["new"] == 3.95
    assert it["C.oracle.a0.10.c_conf"]["diff"] == pytest.approx(3.95 - 3.804370880126953)
    assert it["C.cold.a0.05.k"]["submitted"] == 60 and it["C.cold.a0.05.k"]["new"] == 61
    assert it["C.cold.no_valid_ids"]["submitted"] == [46, 47] and it["C.cold.no_valid_ids"]["new"] == [47]
    assert it["C.cold.no_valid_ids"]["diff"] == {"only_submitted": [46], "only_new": []}
    assert it["C.oracle.violated_pairs"]["new"] == [{"seed": 2, "profile_id": 20, "n_violation_episodes": 2.0,
                                                    "max_violation_k": 0.31}]
    assert it["C.cold.violated_pairs"]["diff"] == {"only_submitted": [[1, 53], [2, 53]], "only_new": [[2, 48]]}
    assert it["C.cold.max_violation_values"]["diff"] == pytest.approx([4.61 - 4.441684722900391,
                                                                      0.0 - 4.273445129394531,
                                                                      0.12 - 4.540199279785156])
    assert it["C.cold.cv_plus_episodes"]["diff"] == {"16": 0.0, "20": 0.0, "48": 1.0, "53": -4.0, "60": 0.0}
    assert it["C.cold.longest_violation_min"]["submitted"] == pytest.approx(13.15)
    assert it["B_prime.cold@0.10.violated_sessions"]["submitted"] == [[0, 72], [1, 72], [2, 72]]
    assert it["sum.n_violated"]["submitted"] == 0 and it["sum.n_violated"]["new"] == 1
    assert it["sum.n_evaluations"]["submitted"] == 30 and it["sum.n_evaluations"]["new"] == 30
    assert it["sum.mean_margin_range"]["submitted"] == "5.1--5.5" and it["sum.mean_margin_range"]["new"] == "5.0--5.6"
    assert rec["pool"] == {"A_prime": {"60": None, "62": 4, "74": None}, "B_prime": {"65": None, "72": 3}}
    # the digits of the paper
    for line in ("| offset c_conf, alpha 0.10 | K | 3.80 | 3.95 | +0.15 |",
                 "| offset c_conf, alpha 0.10 | K | 2.80 | 2.70 | -0.10 |",
                 "| pooled out-of-fold scores n, alpha 0.10 | count | 62 | 63 | +1 |",
                 "| their ids | ids | 46, 47 | 47 | only submitted: 46; only new: none |",
                 "| alpha 0.10: coverage, mean over seeds | % (difference in points) | 98.7 | 98.7 | +0.1 |",
                 "| alpha 0.10: longest violation | min | 13.2 | 13.3 | +0.2 |",
                 "| alpha 0.10: largest violation per seed | K | 4.44, 4.27, 4.54 | 4.61, 0.00, 0.12 | "
                 "+0.17, -4.27, -4.42 |",
                 "| alpha 0.10: violated (seed, session) pairs of the calibrated bound | seed/session | s0/53: 11 "
                 "episodes, 4.44 K; s1/53: 18 episodes, 4.27 K; s2/53: 30 episodes, 4.54 K | s0/53: 9 episodes, "
                 "4.61 K; "
                 "s2/48: 1 episodes, 0.12 K | only submitted: 53/s1, 53/s2; only new: 48/s2 |",
                 "| alpha 0.10: cross-validation-plus, sessions violated | count | 1 | 2 | +1 |",
                 "| violated (seed, session) pairs | session/seed | 72/s0, 72/s1, 72/s2 | 72/s1 | only submitted: "
                 "72/s0, "
                 "72/s2; only new: none |",
                 "| sessions violated over the three folds (paper: 0) | count | 0 | 1 | +1 |",
                 "| smallest of the three folds' mean margins (paper: 5.1) | K | 5.14 | 5.04 | -0.10 |",
                 "| the range printed with one decimal (paper: 5.1--5.5) | K | 5.1--5.5 | 5.0--5.6 | n/a |",
                 "| A' | 62 | 4 |", "| A' | 60 | not in the pool |", "| B' | 72 | 3 |"):
        assert line in md, line
    assert "## fold B', cold start, 20-min burn-in, alpha 0.10 (the fold-C offset)" in md
    for word in ("better", "worse", "same", "changed", "verdict"):
        assert word not in md.lower()


@pytest.mark.parametrize("side, path", [
    ("q", ("q95", "inits", "cold", "modes", "max", "alphas", "0.05", "offset", "k")),
    ("q", ("q95", "inits", "oracle", "modes", "max", "alphas", "0.10", "over_seeds", "calibrated",
           "min_profile_coverage")),
    ("t", ("offset_transfer", "results", "B_prime", "cold@0.05")),
    ("n", ("fold_c", "q95", "inits", "cold", "modes", "max", "scores")),
    ("n", ("transfer", "results", "A_prime", "oracle@0.10", "all", "violated_sessions")),
    ("n", ("fold_c", "cv_groups")),
])
def test_compare_refuses_a_missing_key_with_nothing_written(world, tmp_path, capsys, side, path):
    sq, st = submitted_records()
    docs = {"q": sq, "t": st, "n": new_record()}
    cur = docs[side]
    for k in path[:-1]:
        cur = cur[k]
    del cur[path[-1]]
    argv = write_compare_inputs(tmp_path, docs["q"], docs["t"], docs["n"])
    assert T.main(argv) == 2
    assert not T.compare_path("json").exists() and not T.compare_path("md").exists()
    out = capsys.readouterr().out
    assert "REFUSED" in out and "missing key" in out
    assert ("new record" if side == "n" else "submitted record") in out


def test_compare_refuses_a_missing_row_key(world, tmp_path):
    sq, st = submitted_records()
    del sq["q95"]["inits"]["cold"]["modes"]["max"]["alphas"]["0.10"]["seeds"]["1"]["rows"][3]["max_violation_k"]
    assert T.main(write_compare_inputs(tmp_path, sq, st)) == 2
    assert not T.compare_path("json").exists()


def test_compare_fails_when_the_submitted_records_do_not_reproduce_the_paper(world, tmp_path, capsys):
    sq, st = submitted_records()
    sq["q95"]["inits"]["oracle"]["modes"]["max"]["alphas"]["0.10"]["offset"]["c_conf"] = 3.81
    st["offset_transfer"]["results"]["A_prime"]["oracle@0.10"][T.SUB_Q95_KEY]["all"]["n_violated"] = 1
    assert T.main(write_compare_inputs(tmp_path, sq, st)) == 1
    assert not T.compare_path("json").exists() and not T.compare_path("md").exists()
    out = capsys.readouterr().out
    assert "offset oracle alpha 0.10 printed 3.81 K (paper 3.80 K)" in out
    assert "fold A', known state, alpha 0.10: 1 violated of 9 (paper 0 of 9)" in out
    assert "the three folds, known state, alpha 0.10: 1 violated of 30" in out


def test_compare_refuses_a_missing_record(world, tmp_path):
    argv = write_compare_inputs(tmp_path)
    Path(argv[-1]).unlink()
    assert T.main(argv) == 2
    assert not T.compare_path("json").exists()


def test_compare_on_the_record_of_the_made_up_read(fitted, tmp_path):
    assert T.main(["read"]) == 0
    sq, st = submitted_records()
    (tmp_path / "q.json").write_text(json.dumps(sq), encoding="utf-8")
    (tmp_path / "t.json").write_text(json.dumps(st), encoding="utf-8")
    assert T.main(["compare", "--submitted", str(tmp_path / "q.json"), "--submitted-transfer",
                   str(tmp_path / "t.json")]) == 0
    rec = json.loads(T.compare_path("json").read_text(encoding="utf-8"))
    new = json.loads(T.record_path().read_text(encoding="utf-8"))
    it = {x["id"]: x for x in rec["items"]}
    q = new["fold_c"]["q95"]["inits"]
    assert it["C.oracle.a0.10.c_conf"]["new"] == q["oracle"]["modes"]["max"]["alphas"]["0.10"]["offset"]["c_conf"]
    assert it["C.cold.no_valid_ids"]["new"] == [SHORT_PID]
    assert it["sum.n_evaluations"]["new"] == 15 + 9 + 6
    assert it["B_prime.oracle@0.10.mean_margin_k"]["new"] == \
        new["transfer"]["results"]["B_prime"]["oracle@0.10"]["all"]["mean_margin_k"]
    assert [x["profile_id"] for x in it["C.cold.violated_pairs"]["new"]].count(53) == 3
    assert rec["records"]["new"]["sha256"] == sha(T.record_path())
    assert rec["pool"] == {"A_prime": {"60": None, "62": 4, "74": None}, "B_prime": {"65": None, "72": 3}}


def test_selfcheck_on_the_real_tracked_records(capsys):
    assert T.REPORTS == REPO_ROOT / "reports"
    if not all(Path(p).is_file() for p in (T.default_submitted(), T.default_submitted_transfer())):
        pytest.skip("the records of the submitted article (reports/step5b_q.json, reports/step9a_tables.json) are "
                    "not in this checkout")
    assert T.submitted_check() == []
    assert T.main(["selfcheck"]) == 0
    out = capsys.readouterr().out
    assert "[selfcheck] pass" in out and "FAILED" not in out
    sub = json.loads((REPO_ROOT / "reports" / "step5b_q.json").read_text(encoding="utf-8"))
    tr = json.loads((REPO_ROOT / "reports" / "step9a_tables.json").read_text(encoding="utf-8"))
    vals = {x["id"]: x["value"] for x in T.extract(sub, ("q95",), tr, T.SUB_T_PREFIX, T.SUB_T_SUFFIX, "submitted", [])}
    assert vals["C.cold.no_valid_ids"] == [46, 47]
    assert vals["B_prime.cold@0.10.violated_sessions"] == [[0, 72], [1, 72], [2, 72]]
    assert vals["A_prime.cold@0.10.n_violated"] == 0


def test_selfcheck_fails_on_a_wrong_submitted_record(world, tmp_path, capsys):
    sq, st = submitted_records()
    sq["q95"]["inits"]["cold"]["modes"]["max"]["alphas"]["0.10"]["over_seeds"]["calibrated"][
        "longest_violation_s"] = 780.0
    (tmp_path / "q.json").write_text(json.dumps(sq), encoding="utf-8")
    (tmp_path / "t.json").write_text(json.dumps(st), encoding="utf-8")
    assert T.main(["selfcheck", "--submitted", str(tmp_path / "q.json"), "--submitted-transfer",
                   str(tmp_path / "t.json")]) == 1
    assert "longest violation 13.0 min (paper 13.2 min)" in capsys.readouterr().out
