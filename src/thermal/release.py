"""The bundled checkpoints at the paths the scripts read.

The trained models of the article are tracked under ``checkpoints/<group>/<run>``, with the SHA-256 of every file in
``checkpoints/manifest.json``. The scripts do not read that folder: each one reads run folders under ``reports/runs``
or ``reports/runs_minep800``, the folders in which the runs were made (their paths of record):

==================  =====================  ==========================================
group               folds                  path of record
==================  =====================  ==========================================
headline_v3d_rpos   C, D                   reports/runs/<run>
headline_v3d_rpos   A_prime, B_prime       reports/runs_minep800/<run>   (min_epochs 800)
signed_v3d          C, A_prime, B_prime    reports/runs/<run>
crossval_v3d_rpos   C (groups 0 to 4)      reports/runs/<run>
f0_start_rules      C, D                   reports/runs/_step11_f0/<run>
f0_start_rules      A_prime, B_prime       reports/runs_minep800/_step11_f0/<run>
==================  =====================  ==========================================

``stage`` copies every bundled run folder to its path of record when that folder does not exist. A folder that exists
is never written to, so a run trained locally under the same name stays as it is. Every copied file is checked against
the manifest before the folder appears under its final name.

``ensure_staged`` is called when the package is imported (``thermal/__init__.py``), so a script started directly on a
fresh clone finds the bundled runs. ``SFAN_NO_AUTOSTAGE=1`` switches that off. ``python reproduce.py stage`` does the
same step by hand and prints what it did.

Only what is bundled can be staged. A script that also needs runs which are not bundled (the retrained baselines, the
size ladder, the transfer runs, stored predictions) still needs those runs to be made first, and names the folder it
misses.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Callable

#: the repository root of a source checkout (``src/thermal/release.py``); no manifest there means nothing to stage
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
MANIFEST: str = "checkpoints/manifest.json"
ENV_OFF: str = "SFAN_NO_AUTOSTAGE"
#: folds whose headline runs were trained with min_epochs 800, in a runs root of their own
MIN_EPOCHS_800_FOLDS: tuple[str, ...] = ("A_prime", "B_prime")
F0_SUBDIR: str = "_step11_f0"


def fold_of(run_name: str) -> str:
    """The fold in a run folder name ``<model>__<variant>__<fold>__<init>__<deglitch>__s<seed>[__<f0 tag>]``."""
    parts = run_name.split("__")
    if len(parts) < 6:
        raise ValueError(f"not a run folder name: {run_name!r}")
    return parts[2]


def record_root(group: str, run_name: str) -> str:
    """The folder under ``reports`` that holds the run of record (the table of the module docstring)."""
    late = fold_of(run_name) in MIN_EPOCHS_800_FOLDS
    if group == "headline_v3d_rpos":
        return "runs_minep800" if late else "runs"
    if group in ("signed_v3d", "crossval_v3d_rpos"):
        return "runs"
    if group == "f0_start_rules":
        return ("runs_minep800" if late else "runs") + "/" + F0_SUBDIR
    raise ValueError(f"unknown checkpoint group {group!r} (run {run_name!r})")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def plan(repo: Path | None = None) -> list[dict]:
    """One entry per bundled run: ``{"group", "run", "src", "dst", "files": {name: sha256}}`` (absolute paths)."""
    repo = Path(repo) if repo is not None else REPO_ROOT
    man = repo / MANIFEST
    if not man.is_file():
        return []
    doc = json.loads(man.read_text(encoding="utf-8"))
    out = []
    for run in doc.get("runs", []):
        group, name = run["group"], run["run_name"]
        out.append({"group": group, "run": name, "src": repo / "checkpoints" / group / name,
                    "dst": repo / "reports" / record_root(group, name) / name,
                    "files": {f: meta["sha256"] for f, meta in run["files"].items()}})
    return out


def stage(repo: Path | None = None, log: Callable[[str], None] | None = None) -> dict[str, list[str]]:
    """Copy every bundled run folder to its path of record unless that folder exists.

    Returns ``{"copied": [...], "kept": [...], "missing": [...]}`` with paths relative to the repository: copied now,
    already there (left untouched, whatever it holds), and bundled folders that are not in the checkout. A file that
    does not have the SHA-256 of the manifest raises ``RuntimeError`` and nothing of that run is staged.
    """
    repo = Path(repo) if repo is not None else REPO_ROOT
    res: dict[str, list[str]] = {"copied": [], "kept": [], "missing": []}
    for item in plan(repo):
        src, dst = item["src"], item["dst"]
        rel = dst.relative_to(repo).as_posix()
        if dst.exists():
            res["kept"].append(rel)
            continue
        if not src.is_dir():
            res["missing"].append(rel)
            continue
        tmp = dst.with_name(f"{dst.name}.staging-{os.getpid()}")
        try:
            tmp.mkdir(parents=True, exist_ok=False)
            for fname, want in item["files"].items():
                shutil.copyfile(src / fname, tmp / fname)
                got = _sha256(tmp / fname)
                if got != want:
                    raise RuntimeError(f"{(src / fname).relative_to(repo).as_posix()}: SHA-256 {got[:16]}... is not "
                                       f"the {want[:16]}... of {MANIFEST}; the checkout is damaged, nothing staged "
                                       f"for this run")
            try:
                tmp.rename(dst)                          # the folder appears complete or not at all
            except OSError:
                if not dst.exists():                     # not a race with another process: a real failure
                    raise
                res["kept"].append(rel)                  # another process staged it meanwhile
                continue
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
        res["copied"].append(rel)
        if log is not None:
            log(f"staged {rel}")
    return res


def ensure_staged() -> None:
    """``stage`` for the checkout this package is imported from; silent when there is nothing to do.

    Called on import. A checkout that cannot be written to is reported on stderr and left alone: the scripts then name
    the run folder they miss. A damaged checkpoint (``RuntimeError`` of ``stage``) is not caught.
    """
    if os.environ.get(ENV_OFF, "").strip() not in ("", "0"):
        return
    try:
        res = stage()
    except OSError as exc:
        print(f"[thermal] the bundled checkpoints could not be staged under reports/ ({exc}); "
              f"run `python reproduce.py stage`", file=sys.stderr)
        return
    if res["copied"]:
        print(f"[thermal] staged {len(res['copied'])} bundled run folders under reports/ "
              f"(checkpoints/ -> their paths of record; {ENV_OFF}=1 switches this off)", file=sys.stderr)
