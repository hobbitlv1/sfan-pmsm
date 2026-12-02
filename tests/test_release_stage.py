"""The staging of the bundled checkpoints (``thermal.release``): where each run goes, that nothing is overwritten, that
a damaged file is refused, and that the tracked manifest maps completely."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from thermal import release

RPOS = "sfan__v3d-rpos__{fold}__oracle__dg-slew1__s0"


def _bundle(repo: Path, runs: list[tuple[str, str, dict[str, bytes]]]) -> None:
    """A made-up checkout: ``checkpoints/<group>/<run>/<file>`` and its manifest."""
    doc = {"runs": []}
    for group, name, files in runs:
        d = repo / "checkpoints" / group / name
        d.mkdir(parents=True)
        entry = {"group": group, "run_name": name, "files": {}}
        for fname, data in files.items():
            (d / fname).write_bytes(data)
            entry["files"][fname] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        doc["runs"].append(entry)
    (repo / "checkpoints" / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")


def test_each_group_and_fold_has_its_path_of_record() -> None:
    f0 = "__dense5-sp-rest"
    want = {("headline_v3d_rpos", "C"): "runs", ("headline_v3d_rpos", "D"): "runs",
            ("headline_v3d_rpos", "A_prime"): "runs_minep800", ("headline_v3d_rpos", "B_prime"): "runs_minep800",
            ("signed_v3d", "C"): "runs", ("signed_v3d", "A_prime"): "runs", ("signed_v3d", "B_prime"): "runs",
            ("crossval_v3d_rpos", "C"): "runs",
            ("f0_start_rules", "C"): "runs/_step11_f0", ("f0_start_rules", "D"): "runs/_step11_f0",
            ("f0_start_rules", "A_prime"): "runs_minep800/_step11_f0",
            ("f0_start_rules", "B_prime"): "runs_minep800/_step11_f0"}
    for (group, fold), root in want.items():
        name = RPOS.format(fold=fold) + (f0 if group == "f0_start_rules" else "")
        assert release.record_root(group, name) == root, (group, fold)
    with pytest.raises(ValueError):
        release.record_root("something_else", RPOS.format(fold="C"))
    with pytest.raises(ValueError):
        release.fold_of("not-a-run-name")


def test_stage_copies_once_and_never_overwrites(tmp_path: Path) -> None:
    c, a = RPOS.format(fold="C"), RPOS.format(fold="A_prime")
    _bundle(tmp_path, [("headline_v3d_rpos", c, {"model.pt": b"weights-c", "config.yaml": b"k: 1\n"}),
                       ("headline_v3d_rpos", a, {"model.pt": b"weights-a"}),
                       ("f0_start_rules", a + "__dense5-sp-rest", {"f0.pt": b"f0-a"})])
    mine = tmp_path / "reports" / "runs" / c                    # a run trained locally under the same name
    mine.mkdir(parents=True)
    (mine / "model.pt").write_bytes(b"my own run")
    seen: list[str] = []
    res = release.stage(tmp_path, log=seen.append)
    assert res["kept"] == [f"reports/runs/{c}"] and res["missing"] == []
    assert sorted(res["copied"]) == [f"reports/runs_minep800/_step11_f0/{a}__dense5-sp-rest", f"reports/runs_minep800/{a}"]
    assert len(seen) == 2
    assert (mine / "model.pt").read_bytes() == b"my own run" and not (mine / "config.yaml").exists()
    assert (tmp_path / "reports" / "runs_minep800" / a / "model.pt").read_bytes() == b"weights-a"
    assert (tmp_path / "reports" / "runs_minep800" / "_step11_f0" / (a + "__dense5-sp-rest") / "f0.pt").read_bytes() == b"f0-a"
    again = release.stage(tmp_path)
    assert again["copied"] == [] and len(again["kept"]) == 3
    assert not list((tmp_path / "reports").rglob("*.staging-*"))


def test_a_file_that_differs_from_the_manifest_is_refused(tmp_path: Path) -> None:
    c = RPOS.format(fold="C")
    _bundle(tmp_path, [("headline_v3d_rpos", c, {"model.pt": b"weights-c"})])
    (tmp_path / "checkpoints" / "headline_v3d_rpos" / c / "model.pt").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="SHA-256"):
        release.stage(tmp_path)
    assert not (tmp_path / "reports" / "runs" / c).exists()
    assert not list((tmp_path / "reports").rglob("*.staging-*"))


def test_a_bundled_folder_that_is_not_in_the_checkout_is_named(tmp_path: Path) -> None:
    c = RPOS.format(fold="C")
    _bundle(tmp_path, [("headline_v3d_rpos", c, {"model.pt": b"weights-c"})])
    (tmp_path / "checkpoints" / "headline_v3d_rpos" / c / "model.pt").unlink()
    (tmp_path / "checkpoints" / "headline_v3d_rpos" / c).rmdir()
    assert release.stage(tmp_path) == {"copied": [], "kept": [], "missing": [f"reports/runs/{c}"]}
    assert release.stage(tmp_path / "no-checkout-here") == {"copied": [], "kept": [], "missing": []}


def test_the_switch_and_a_checkout_without_a_manifest(tmp_path: Path, monkeypatch, capsys) -> None:
    c = RPOS.format(fold="C")
    _bundle(tmp_path, [("headline_v3d_rpos", c, {"model.pt": b"weights-c"})])
    monkeypatch.setattr(release, "REPO_ROOT", tmp_path)
    monkeypatch.setenv(release.ENV_OFF, "1")
    release.ensure_staged()
    assert not (tmp_path / "reports").exists()
    monkeypatch.delenv(release.ENV_OFF)
    release.ensure_staged()
    assert (tmp_path / "reports" / "runs" / c / "model.pt").is_file()
    assert "staged 1 bundled run folders" in capsys.readouterr().err
    release.ensure_staged()                                       # nothing left to do: silent
    assert capsys.readouterr().err == ""


def test_the_tracked_manifest_maps_completely_and_is_staged() -> None:
    """Every bundled run of this checkout has a path of record, no two share one, and (the package was imported by
    this test run) each lies there with the files of the manifest."""
    items = release.plan()
    if not items:
        pytest.skip("no checkpoints/manifest.json beside this package")
    assert len(items) == 44 and len({it["dst"] for it in items}) == 44
    assert sorted(it["run"] for it in items if it["group"] == "crossval_v3d_rpos") == [
        f"sfan__v3d-rpos-cv{g}__C__oracle__dg-slew1__s0" for g in range(5)]
    roots = {it["dst"].parent.relative_to(release.REPO_ROOT / "reports").as_posix() for it in items}
    assert roots == {"runs", "runs_minep800", "runs/_step11_f0", "runs_minep800/_step11_f0"}
    for it in items:
        assert it["dst"].is_dir(), it["dst"]
        assert all((it["dst"] / f).is_file() for f in it["files"]), it["dst"]
