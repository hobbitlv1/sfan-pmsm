#!/usr/bin/env python
"""Step 25: the restart study of ``scripts/15_saved_state.py`` on the nine checkpoints of the headline form.

    python -I -B scripts/25_headline_restart.py check
    python -I -B scripts/25_headline_restart.py run
    python -I -B scripts/25_headline_restart.py report
    python -I -B scripts/25_headline_restart.py compare --submitted <submitted json> [--new <json>]

Relative paths of ``compare`` are taken from the repository root. Default ``--new``:
``reports/step25_headline_restart.json``.

1. WHAT IS REPLACED (and nothing else)
======================================

``15_saved_state.py`` is loaded as a module and, for the duration of a call only (``headline_form``, restored on exit,
also on an exception), five of its module constants are replaced:

    RUNS      reports                                   (the common parent of the two run sets of 71.2)
    HEADLINE  C:        runs/sfan__v3d-rpos__C__oracle__dg-slew1__s{0,1,2}
              A_prime:  runs_minep800/sfan__v3d-rpos__A_prime__oracle__dg-slew1__s{0,1,2}
              B_prime:  runs_minep800/sfan__v3d-rpos__B_prime__oracle__dg-slew1__s{0,1,2}
    OUT_JSON  reports/step25_headline_restart.json
    OUT_MD    reports/step25_headline_restart.md
    FIG_DIR   reports/figures/step25_headline_restart

No policy, window, sweep, seed, start rule, de-glitch setting or thread count of the script is changed; this tool sets
no thread variable of its own. The checkpoint names carry their run set in front, written with a forward slash; the
script joins them to ``RUNS`` by pathlib (``RUNS / primary``), which takes the slash as a separator on Windows too.
The script uses a checkpoint name only as a path below ``RUNS`` (``load_model``, the ``model.pt`` test of
``summarize``), as a dictionary key (``timing``, ``ambient_weight``), as a stored value (``meta.checkpoints``,
``meta.sensitivity_run``) and as printed text (log lines, the title of the example figure); no code of the script or
of the loader it calls (``sfan_runner._load_base``, ``base_spec_of``, ``check_state_layout``, ``read_constants``)
splits a checkpoint name or uses it as a file name.

Besides the five constants, during ``run`` only (and restored after it, also on an exception) the script's
``summarize`` is wrapped by a guard (``summary_guard``) that first saves the document it is given (meta, segments,
rows; no summary yet) to ``reports/step25_headline_restart.rows.json`` and then returns the real ``summarize`` of the
same document unchanged: the guard computes nothing and changes no value. A copy that cannot be written is logged in
one line and the summary goes on. ``check``, ``report`` and ``compare`` do not install the guard.

2. STAGES
=========

``check``: under the replaced constants, each of the nine checkpoints through the script's own ``load_model`` (a
finished run, the de-glitch setting and the dataset of the record, no extra inputs), then the variant, fold and seed
of the run's stored ``config.yaml`` spec (``base_spec_of``) and ``copper_residue_nonneg`` on the loaded model's
configuration object (``model.cfg``, built from the configuration stored in ``model.pt``). One line per checkpoint,
then whether the marker, the done file, the rows file and the outputs exist. No dataset and no session is opened.
Exit 0 only when all nine pass (and the script's ``REPO_ROOT`` is this repository), else 1.

``run`` (once): refused with exit 2 and nothing written when the read marker, the done file, the rows file or
``OUT_JSON`` exists or when ``check`` fails. Then the marker ``reports/step25_headline_restart.read.json`` is written first (a temporary
file, then a hard link that cannot replace a file) with the host, the time, the command, the nine checkpoint names
with the sha256 of each ``model.pt``, the git head when available, the sha256 of the wrapped script and of this tool and the sentence that the read is made once. Only then the script's ``cmd_run`` is called in full (no
quick mode, with the sweeps, its default output = the replaced ``OUT_JSON``), with the summary guard of section 1.
Its outcome (finished or failed, the sha256 and size of the JSON and of the rows file, the wall time, the error text)
goes into a second file ``reports/step25_headline_restart.done.json``; the marker is never rewritten. An exception
inside the read leaves the marker in place, is written into the done file as a failed outcome and printed (exit 1).
There is no way to run again. After a failure with the rows file present, the summary can be recomputed from the
stored rows with the wrapped script's own ``summarize`` (arithmetic on the stored rows, no session scored), by hand:
this tool offers no stage for it.

``report`` (repeatable): requires ``OUT_JSON``; the script's ``cmd_report`` under the replaced constants (the stored
rows rendered, three figures, the example figure by loading fold C seed 0 again and opening its session).

``compare`` (repeatable, opens no run): the items the paper takes from the restart study, from the ``summary`` and
``meta`` blocks of the submitted record and of the new one, side by side with their difference (new minus
submitted), into ``reports/step25_headline_restart_compare.json`` (the full stored values) and ``.md`` (the digits
of the paper: kelvin two decimals, percent and minutes one decimal). A key missing in either record refuses the
comparison (exit 2) with nothing written.

3. WHAT THE SCRIPT'S REPORT KEEPS FROM THE SUBMITTED RECORD (``15_saved_state.render``, not changed here)
==========================================================================================================

The Markdown of ``report`` recomputes every number from the new record, but a few texts of ``render`` are fixed in
the script: the source line names ``reports/step15_saved_state.json`` and the setup line names the submitted
checkpoints (``sfan__v3-dense__C__...``, ``sfan__v3d-v1__...``); several sentences state outcomes of the submitted
numbers in words. The paper's numbers are compared by ``compare``, not by those words.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))


def _load_script(name: str, filename: str):
    """A numbered script of this repository as a module (its ``main`` is not run)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S15_FILE = "15_saved_state.py"
S15 = _load_script("step25_headline_restart_s15", S15_FILE)

# ----------------------------------------------------------------------------------------------
# names
# ----------------------------------------------------------------------------------------------
PLAN = "71.28"
VARIANT = "v3d-rpos"
KEY = "copper_residue_nonneg"
STEM = "step25_headline_restart"
#: the reports folder (= the replaced RUNS and the folder of every output of this tool)
REPORTS: Path = S15.REPO_ROOT / "reports"
#: the nine checkpoints of the headline form (71.2), each with its run set in front; list position = seed
HEADLINE: dict[str, list[str]] = {
    "C": ["runs/sfan__v3d-rpos__C__oracle__dg-slew1__s0",
          "runs/sfan__v3d-rpos__C__oracle__dg-slew1__s1",
          "runs/sfan__v3d-rpos__C__oracle__dg-slew1__s2"],
    "A_prime": ["runs_minep800/sfan__v3d-rpos__A_prime__oracle__dg-slew1__s0",
                "runs_minep800/sfan__v3d-rpos__A_prime__oracle__dg-slew1__s1",
                "runs_minep800/sfan__v3d-rpos__A_prime__oracle__dg-slew1__s2"],
    "B_prime": ["runs_minep800/sfan__v3d-rpos__B_prime__oracle__dg-slew1__s0",
                "runs_minep800/sfan__v3d-rpos__B_prime__oracle__dg-slew1__s1",
                "runs_minep800/sfan__v3d-rpos__B_prime__oracle__dg-slew1__s2"],
}
REPLACED_NAMES: tuple[str, ...] = ("RUNS", "HEADLINE", "OUT_JSON", "OUT_MD", "FIG_DIR")
READ_ONCE = ("This read is made once (plan 71.28): nine of its events lie in test sessions of the three folds, so the "
             "marker is written before the first session is opened and the read is never repeated or resumed.")
MACHINE_NOTE = ("A difference in the last printed digit can come from the machine (the two records name their "
                "machines above) and not from the model form.")

if tuple(HEADLINE) != tuple(S15.FOLDS) or any(len(HEADLINE[f]) != len(S15.SEEDS) for f in S15.FOLDS) \
        or tuple(S15.SEEDS) != tuple(range(len(S15.SEEDS))):
    raise RuntimeError("the checkpoint table of this tool does not match FOLDS / SEEDS of 15_saved_state.py")
for _name in REPLACED_NAMES:
    if not hasattr(S15, _name):
        raise RuntimeError(f"15_saved_state.py has no module constant {_name}")


def out_json() -> Path:
    return REPORTS / f"{STEM}.json"


def out_md() -> Path:
    return REPORTS / f"{STEM}.md"


def fig_dir() -> Path:
    return REPORTS / "figures" / STEM


def marker_path() -> Path:
    return REPORTS / f"{STEM}.read.json"


def done_path() -> Path:
    return REPORTS / f"{STEM}.done.json"


def rows_path() -> Path:
    return REPORTS / f"{STEM}.rows.json"


def compare_path(ext: str) -> Path:
    return REPORTS / f"{STEM}_compare.{ext}"


def run_dir(name: str) -> Path:
    """The run folder of a checkpoint name, joined as the script joins it (``RUNS / primary``)."""
    return REPORTS / name


def replaced() -> dict[str, Any]:
    """The five module constants of ``15_saved_state.py`` as this tool sets them (a fresh copy of the table)."""
    return {"RUNS": REPORTS, "HEADLINE": {f: list(v) for f, v in HEADLINE.items()}, "OUT_JSON": out_json(),
            "OUT_MD": out_md(), "FIG_DIR": fig_dir()}


@contextlib.contextmanager
def patched(mod: Any, **attrs: Any) -> Iterator[Any]:
    """Module attributes set for the duration of a block and restored on exit (an unknown name raises)."""
    saved = {k: getattr(mod, k) for k in attrs}
    for k, v in attrs.items():
        setattr(mod, k, v)
    try:
        yield mod
    finally:
        for k, v in saved.items():
            setattr(mod, k, v)


def headline_form() -> contextlib.AbstractContextManager:
    """``15_saved_state.py`` with the five constants of the headline form for the duration of a block."""
    return patched(S15, **replaced())


def checkpoints() -> list[tuple[str, int, str]]:
    """(fold, seed, name) in the script's order (``HEADLINE[fold][seed]``)."""
    return [(f, int(s), HEADLINE[f][int(s)]) for f in S15.FOLDS for s in S15.SEEDS]


# ----------------------------------------------------------------------------------------------
# small helpers: text, files, hashes
# ----------------------------------------------------------------------------------------------
class MarkerExists(RuntimeError):
    """The read marker (or the done file) exists: the read was made (or started) and is never made again."""


def log(msg: str) -> None:
    print(msg, flush=True)


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def to_ascii(s: Any) -> str:
    """``s`` with any non-ASCII character written as ``\\uXXXX``."""
    return "".join(c if ord(c) < 128 else f"\\u{ord(c):04x}" for c in str(s))


def rel(p: Path | str) -> str:
    """``p`` relative to the repository root when it lies inside it (forward slashes)."""
    try:
        return Path(p).resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return Path(p).as_posix()


def _abs(p: Path | str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO / q


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_head() -> str | None:
    """The commit of the working tree (``git rev-parse HEAD``, read only), None when git is not available."""
    try:
        r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    out = r.stdout.strip()
    return out if r.returncode == 0 and out else None


def json_text(doc: Any) -> str:
    text = json.dumps(doc, indent=1, allow_nan=False) + "\n"
    if not text.isascii():
        raise ValueError("a JSON record is not ASCII")
    return text


def _write_tmp(path: Path, text: str) -> Path:
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="ascii", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    return tmp


def atomic_write_text(path: Path, text: str) -> None:
    """Temporary file in the same folder, then rename over ``path`` (ASCII only)."""
    if not text.isascii():
        raise ValueError(f"{path.name}: the text is not ASCII")
    path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(_write_tmp(path, text), path)


def create_exclusive(path: Path, doc: Mapping[str, Any]) -> None:
    """A JSON file that never replaces an existing one: temporary file, then a hard link to ``path`` (fails when it
    exists), then the temporary name removed (``25_transfer_reads.create_marker``)."""
    if path.exists():
        raise MarkerExists(f"{rel(path)} exists: the read is made once")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _write_tmp(path, json_text(doc))
    try:
        os.link(tmp, path)
    except FileExistsError:
        tmp.unlink()
        raise MarkerExists(f"{rel(path)} exists: the read is made once") from None
    except OSError:
        if path.exists():
            tmp.unlink()
            raise MarkerExists(f"{rel(path)} exists: the read is made once") from None
        os.replace(tmp, path)
        return
    tmp.unlink()


def _refuse(stage: str, problems: Sequence[str]) -> None:
    log(f"[{stage}] REFUSED ({len(problems)} problem(s); nothing was written):")
    for p in problems:
        log(f"  - {to_ascii(p)}")


def done_outcome() -> str:
    """The outcome written in the done file, or why there is none."""
    d = done_path()
    if not d.exists():
        return "no done file: UNFINISHED, the read stopped after its marker"
    try:
        return str(json.loads(d.read_text(encoding="utf-8")).get("outcome"))
    except Exception as e:                            # a broken done file is reported, not repaired
        return f"done file unreadable ({e!r})"


# ----------------------------------------------------------------------------------------------
# check
# ----------------------------------------------------------------------------------------------
def check_one(fold: str, seed: int, name: str) -> list[str]:
    """Why one checkpoint cannot be read ([] = it passes); call under ``headline_form``."""
    try:
        model, spec = S15.load_model(name)
    except Exception as e:                            # the record's loader refuses: finished, de-glitch, dataset, S1
        return [f"the loader of 15_saved_state refused it: {to_ascii(repr(e))}"]
    got = {"variant": getattr(spec, "variant", None), "fold": getattr(spec, "fold", None),
           "seed": getattr(spec, "seed", None)}
    want = {"variant": VARIANT, "fold": fold, "seed": seed}
    out = [f"config.yaml spec.{k} {got[k]!r} (expected {want[k]!r})" for k in want if got[k] != want[k]]
    val = getattr(getattr(model, "cfg", None), KEY, None)
    if val is not True:
        out.append(f"the loaded model's configuration has {KEY} = {val!r} (expected True)")
    return out


def check_lines() -> tuple[bool, list[str]]:
    """(all nine pass, one line per checkpoint); opens no dataset and no session."""
    ok, lines = True, []
    if Path(S15.REPO_ROOT).resolve() != REPO.resolve():
        ok = False
        lines.append(f"[check] FAIL: 15_saved_state.REPO_ROOT {Path(S15.REPO_ROOT).as_posix()} is not this "
                     f"repository {REPO.as_posix()}")
    with headline_form():
        for fold, seed, name in checkpoints():
            problems = check_one(fold, seed, name)
            if problems:
                ok = False
                lines.append(f"[check] FAIL {fold} s{seed} {name}: " + "; ".join(problems))
            else:
                lines.append(f"[check] PASS {fold} s{seed} {name}: finished run, de-glitch and dataset of the record, "
                             f"variant {VARIANT}, {KEY} True on the loaded model")
    return ok, lines


def state_lines() -> list[str]:
    mk = marker_path()
    lines = [f"[check] read marker {rel(mk)}: "
             + (f"EXISTS, the read was made or started ({done_outcome()})" if mk.exists() else "absent")]
    for p in (done_path(), rows_path(), out_json(), out_md(), fig_dir(), compare_path("json"), compare_path("md")):
        lines.append(f"[check] {rel(p)}: {'exists' if p.exists() else 'absent'}")
    return lines


def cmd_check(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    ok, lines = check_lines()
    for ln in lines + state_lines():
        log(ln)
    log(f"[check] {'pass: all nine checkpoints' if ok else 'FAILED'}")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------
# run (once)
# ----------------------------------------------------------------------------------------------
def run_refusals() -> list[str]:
    out = []
    if marker_path().exists():
        out.append(f"the read marker {rel(marker_path())} exists: the read was made or started ({done_outcome()}); "
                   "it is made once and never repeated or resumed")
    if done_path().exists():
        out.append(f"the done file {rel(done_path())} exists")
    if rows_path().exists():
        out.append(f"the rows file {rel(rows_path())} exists")
    if out_json().exists():
        out.append(f"{rel(out_json())} exists")
    return out


def marker_doc(argv: Sequence[str] | None) -> dict[str, Any]:
    cks = {f: [{"name": n, "model_pt_sha256": sha256_file(run_dir(n) / "model.pt"),
                "model_pt_bytes": (run_dir(n) / "model.pt").stat().st_size} for n in HEADLINE[f]]
           for f in S15.FOLDS}
    return {"plan": PLAN, "stage": "run", "status": "started", "time": stamp(), "host": socket.gethostname(),
            "machine": platform.machine(), "python": platform.python_version(),
            "torch": str(getattr(getattr(S15, "torch", None), "__version__", None)),
            "command": "scripts/25_headline_restart.py " + " ".join(argv if argv is not None else sys.argv[1:]),
            "git_head": git_head(), "wrapped_script": f"scripts/{S15_FILE}",
            "wrapped_script_sha256": sha256_file(REPO / "scripts" / S15_FILE),
            "tool_sha256": sha256_file(Path(__file__).resolve()),
            "replaced": {"RUNS": rel(REPORTS), "OUT_JSON": rel(out_json()), "OUT_MD": rel(out_md()),
                         "FIG_DIR": rel(fig_dir())},
            "checkpoints": cks, "read_once": READ_ONCE}


def write_rows_copy(doc: Mapping[str, Any]) -> None:
    """The document as it stands, compact, ``allow_nan=True``, UTF-8: a temporary file in the same folder, then a hard
    link to the rows file (fails when it exists, never replaces a file), then the temporary name removed."""
    path = rows_path()
    if path.exists():
        raise FileExistsError(f"{rel(path)} exists")
    text = json.dumps(doc, separators=(",", ":"), allow_nan=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise FileExistsError(f"{rel(path)} exists") from None
        except OSError:
            if path.exists():
                raise FileExistsError(f"{rel(path)} exists") from None
            os.replace(tmp, path)                     # a file system without hard links
    finally:
        if tmp.exists():
            tmp.unlink()


def summary_guard(real: Any) -> Any:
    """``summarize`` of the wrapped script behind a safety copy of its input: the rows are saved first, then the real
    function is called on the same document and its result returned unchanged. A copy that cannot be written is logged
    in one line and never stops the read."""
    def guarded(doc):
        try:
            write_rows_copy(doc)
            log(f"[run] rows saved to {rel(rows_path())} before the summary")
        except Exception as e:                        # the copy is never the reason the read fails
            log(f"[run] the safety copy {rel(rows_path())} could not be written ({to_ascii(repr(e))}); the summary "
                "goes on")
        return real(doc)
    return guarded


def _sha_size(path: Path) -> tuple[str | None, int | None]:
    return (sha256_file(path), path.stat().st_size) if path.is_file() else (None, None)


def write_done(mk: Mapping[str, Any], t0: float, rc: Any, error: str | None) -> int:
    """The outcome in the done file (never over an existing one); 0 only for a finished read."""
    js = out_json()
    wall = round(time.perf_counter() - t0, 1)
    try:
        js_sha, js_bytes = _sha_size(js)
    except OSError as e:
        js_sha, js_bytes = None, None
        error = (error or "") + f"\nthe JSON could not be hashed: {e!r}"
    try:
        rows_sha, rows_bytes = _sha_size(rows_path())
    except OSError as e:                              # recorded, not a reason to call the read failed
        rows_sha, rows_bytes = None, None
        log(f"[run] the rows file could not be hashed: {to_ascii(repr(e))}")
    finished = error is None and rc == 0 and js_sha is not None
    doc = {"plan": PLAN, "stage": "run", "outcome": "finished" if finished else "failed", "time": stamp(),
           "wall_s": wall, "marker": rel(marker_path()), "marker_time": mk["time"],
           "returncode": rc if isinstance(rc, int) else (None if rc is None else repr(rc)), "error": error,
           "json": rel(js), "json_sha256": js_sha, "json_bytes": js_bytes, "rows": rel(rows_path()),
           "rows_sha256": rows_sha, "rows_bytes": rows_bytes, "read_once": READ_ONCE}
    try:
        create_exclusive(done_path(), doc)
    except Exception as e:
        log(f"[run] the done file {rel(done_path())} could not be written: {to_ascii(repr(e))}")
        return 1
    log(f"[run] {doc['outcome']}: {rel(done_path())} written (json sha256 {doc['json_sha256']}, "
        f"{doc['json_bytes']} bytes, {doc['wall_s']} s)")
    return 0 if finished else 1


def cmd_run(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    refusals = run_refusals()
    if refusals:
        _refuse("run", refusals)
        return 2
    ok, lines = check_lines()
    for ln in lines:
        log(ln)
    if not ok:
        _refuse("run", ["check failed (lines above)"])
        return 2
    try:
        mk = marker_doc(argv)
    except Exception as e:                            # still before the marker: nothing written
        _refuse("run", [f"the marker could not be prepared: {e!r}"])
        return 2
    try:
        create_exclusive(marker_path(), mk)
    except MarkerExists as e:
        _refuse("run", [str(e)])
        return 2
    log(f"[run] marker {rel(marker_path())} written ({mk['time']}); the read starts: 15_saved_state cmd_run in full "
        f"(no quick mode, with sweeps), output {rel(out_json())}")
    t0 = time.perf_counter()
    rc: Any = None
    try:
        with headline_form(), patched(S15, summarize=summary_guard(S15.summarize)):
            rc = S15.cmd_run(argparse.Namespace(quick=False, no_sweeps=False, out=None))
    except BaseException as e:                        # the marker stays; the failure is recorded and reported
        error = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        print(error, file=sys.stderr, flush=True)
        log(f"[run] the read raised {to_ascii(repr(e))}; the marker stays and the read is not repeated")
        write_done(mk, t0, rc, error)
        if not isinstance(e, Exception):
            raise
        return 1
    return write_done(mk, t0, rc, None)


# ----------------------------------------------------------------------------------------------
# report (repeatable)
# ----------------------------------------------------------------------------------------------
def cmd_report(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    js = out_json()
    if not js.is_file():
        _refuse("report", [f"{rel(js)} does not exist (the run stage writes it)"])
        return 2
    with headline_form():
        rc = S15.cmd_report(argparse.Namespace(cmd="report"))
    log(f"[report] 15_saved_state cmd_report returned {rc}: {rel(out_md())}, figures in {rel(fig_dir())}")
    return int(rc) if isinstance(rc, int) else 1


# ----------------------------------------------------------------------------------------------
# compare (repeatable)
# ----------------------------------------------------------------------------------------------
#: the eleven rows of the paper's table of the restart policies and its three columns (lsq session start)
TABLE_ROWS: tuple[str, ...] = ("continuous", "saved_interp", "saved_keyon", "saved_keyoff", "saved_interp_x0.5",
                               "saved_interp_x2", "corrupt_noise_s", "stale10", "corrupt_reset_b", "corrupt_zero_s",
                               "cold")
TABLE_COLUMNS: tuple[tuple[str, str, str, str], ...] = (
    ("trainval", "keyon", "mae", "train/val, key-on |e|"),
    ("trainval", "0-20", "max_abs", "train/val, [0, 20] min max |e|"),
    ("test", "0-20", "max_abs", "test, [0, 20] min max |e|"))
STAT_KEYS: tuple[str, ...] = ("mean", "sd", "n_events", "n_seg")
META_KEYS: tuple[str, ...] = ("created", "machine", "torch", "python", "threads", "checkpoints")
_T = ("summary", "table", "lsq")
COUNTS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("n_segments", "standstills", ("meta", "standstill", "n_segments")),
    ("n_sessions", "sessions with a standstill", ("meta", "standstill", "n_sessions")),
    ("n_with_post", "standstills with data after key-on", ("meta", "standstill", "n_with_post")),
    ("test_events", "test events scored in the windows, per seed (the record's 'scorable test events')",
     _T + ("test", "saved_interp", "0-20", "max_abs", "n_events")),
    ("test_events_keyon", "test events scored at key-on, per seed", _T + ("test", "saved_interp", "keyon", "mae",
                                                                          "n_events")))
#: (id, text, unit, stored path or None, policy whose column-2 mean minus that of saved_interp is taken)
QUOTED: tuple[tuple[str, str, str, tuple[str, ...] | None, str | None], ...] = (
    ("cold_keyon_mae_mean", "cold restart, train/val key-on |e|, mean over seeds", "K",
     _T + ("trainval", "cold", "keyon", "mae", "mean"), None),
    ("cold_keyon_mae_seg_max", "cold restart, train/val key-on |e|, largest event (seg_max)", "K",
     _T + ("trainval", "cold", "keyon", "mae", "seg_max"), None),
    ("x0.5_minus_interp", "off-time x0.5 minus saved (c), train/val [0, 20] min max, difference of the table means",
     "K", None, "saved_interp_x0.5"),
    ("x2_minus_interp", "off-time x2 minus saved (c), train/val [0, 20] min max, difference of the table means",
     "K", None, "saved_interp_x2"),
    ("noise_minus_interp", "s x U(0.8, 1.2) (mean of 5) minus saved (c), train/val [0, 20] min max, difference of "
     "the table means", "K", None, "corrupt_noise_s"),
    ("interp_share_all", "saved (c) beats cold, share of all (model, event) pairs ([0, 20] min max)", "%",
     ("summary", "win", "lsq", "saved_interp", "max_abs", "share_all"), None),
    ("interp_n", "saved (c), number of (model, event) pairs", "count",
     ("summary", "win", "lsq", "saved_interp", "max_abs", "n"), None),
    ("interp_delta_max_min", "saved (c), Delta_max (cumulative rule)", "min",
     ("summary", "win", "lsq", "saved_interp", "max_abs", "delta_max_min"), None),
    ("keyon_share_all", "saved (b) key-on values beats cold, share of all (model, event) pairs", "%",
     ("summary", "win", "lsq", "saved_keyon", "max_abs", "share_all"), None),
    ("keyon_max_under", "saved (b), train/val [0, 20] min max under-prediction, mean over seeds", "K",
     _T + ("trainval", "saved_keyon", "0-20", "max_under", "mean"), None),
    ("interp_max_under", "saved (c), train/val [0, 20] min max under-prediction, mean over seeds", "K",
     _T + ("trainval", "saved_interp", "0-20", "max_under", "mean"), None),
)
COL2 = TABLE_COLUMNS[1]
_MISSING = object()


def dig(doc: Any, path: Sequence[str], missing: list[str], label: str) -> Any:
    """The value at ``path`` (the stored value, None included); a missing key is added to ``missing``."""
    cur = doc
    for k in path:
        if isinstance(cur, Mapping) and k in cur:
            cur = cur[k]
        else:
            missing.append(f"{label} record: {'/'.join(path)}")
            return _MISSING
    return cur


def num(x: Any) -> float | None:
    """A stored number as float (None for None, a non-number or a non-finite value)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if math.isfinite(float(x)) else None


def sub_diff(new: Any, old: Any) -> float | None:
    """``new - old`` (None when either is not a finite number)."""
    a, b = num(new), num(old)
    return None if a is None or b is None else a - b


def table_cell(doc: Any, row: str, col: Sequence[str], missing: list[str], label: str) -> dict[str, Any]:
    path = _T + (col[0], row, col[1], col[2])
    return {k: dig(doc, path + (k,), missing, label) for k in STAT_KEYS}


def quoted_value(doc: Any, q: Sequence[Any], missing: list[str], label: str) -> dict[str, Any]:
    """The stored value (or the difference of two column-2 table means, with both parts)."""
    _id, _text, _unit, path, policy = q
    if path is not None:
        return {"value": dig(doc, path, missing, label)}
    a = dig(doc, _T + (COL2[0], policy, COL2[1], COL2[2], "mean"), missing, label)
    b = dig(doc, _T + (COL2[0], "saved_interp", COL2[1], COL2[2], "mean"), missing, label)
    if a is _MISSING or b is _MISSING:
        return {"value": None, "minuend": None, "subtrahend": None}
    return {"value": sub_diff(a, b), "minuend": a, "subtrahend": b}


def build_compare(sub: Mapping[str, Any], new: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """(the comparison record without file names, the missing keys)."""
    missing: list[str] = []
    docs = {"submitted": sub, "new": new}
    meta = {side: {k: dig(d, ("meta", k), missing, side) for k in META_KEYS} for side, d in docs.items()}
    table = []
    for col in TABLE_COLUMNS:
        for row in TABLE_ROWS:
            cells = {side: table_cell(d, row, col, missing, side) for side, d in docs.items()}
            table.append({"row": row, "column": col[3],
                          "path": "/".join(_T + (col[0], row, col[1], col[2])), **cells,
                          "diff_mean": sub_diff(cells["new"]["mean"], cells["submitted"]["mean"]),
                          "diff_sd": sub_diff(cells["new"]["sd"], cells["submitted"]["sd"])})
    counts = []
    for cid, text, path in COUNTS:
        v = {side: dig(d, path, missing, side) for side, d in docs.items()}
        counts.append({"id": cid, "text": text, "path": "/".join(path), **v,
                       "diff": sub_diff(v["new"], v["submitted"])})
    quoted = []
    for q in QUOTED:
        v = {side: quoted_value(d, q, missing, side) for side, d in docs.items()}
        how = ("/".join(q[3]) if q[3] is not None else
               f"table mean {q[4]} minus table mean saved_interp at " + "/".join(_T + (COL2[0], "<policy>", COL2[1],
                                                                                     COL2[2], "mean")))
        quoted.append({"id": q[0], "text": q[1], "unit": q[2], "from": how, **v,
                       "diff": sub_diff(v["new"]["value"], v["submitted"]["value"])})
    if missing:
        return {}, missing
    return {"meta": meta, "table": table, "counts": counts, "quoted": quoted}, []


def _zero(x: float, nd: int) -> float:
    return 0.0 if abs(x) < 0.5 * 10.0 ** (-nd) else x


def fmt(x: Any, unit: str, signed: bool = False) -> str:
    """A value with the digits of the paper (K two decimals, % and min one decimal, counts as integers)."""
    v = num(x)
    if v is None:
        return "n/a"
    if unit == "count":
        return f"{int(round(v)):+d}" if signed else f"{int(round(v))}"
    nd = 2 if unit == "K" else 1
    v = 100.0 * v if unit == "%" else v
    return f"{_zero(v, nd):+.{nd}f}" if signed else f"{v:.{nd}f}"


def fmt_ms(cell: Mapping[str, Any]) -> str:
    m, s = fmt(cell.get("mean"), "K"), fmt(cell.get("sd"), "K")
    return m if s == "n/a" else f"{m} +- {s}"


def fmt_events(cell: Mapping[str, Any]) -> str:
    return f"{fmt(cell.get('n_events'), 'count')} / {fmt(cell.get('n_seg'), 'count')}"


def compare_markdown(rec: Mapping[str, Any]) -> str:
    M = rec["meta"]
    L = ["# Step 25 (plan 71.28): the restart study, submitted record beside the headline-form record", "",
         f"Written {rec['time']} by `scripts/25_headline_restart.py compare` from the `summary` and `meta` blocks of "
         "two records; difference = new minus submitted, computed from the stored values. Values printed with the "
         "digits of the paper (kelvin two decimals, percent and minutes one decimal); the full stored values are in "
         f"`{rec['compare_json']}`.", ""]
    for side in ("submitted", "new"):
        m = M[side]
        L.append(f"- {side} record `{rec['records'][side]['path']}` (sha256 {rec['records'][side]['sha256']}): "
                 f"created {m['created']}, machine `{m['machine']}`, torch {m['torch']}, python {m['python']}, "
                 f"{m['threads']} threads.")
    L += ["", f"Machines named by the records: submitted `{M['submitted']['machine']}` (torch "
          f"{M['submitted']['torch']}), new `{M['new']['machine']}` (torch {M['new']['torch']}). {MACHINE_NOTE}", ""]
    L += ["Checkpoints named by the records (`meta.checkpoints`):", ""]
    for side in ("submitted", "new"):
        ck = M[side]["checkpoints"]
        items = ([f"{f}: " + ", ".join(f"`{n}`" for n in v) for f, v in ck.items()] if isinstance(ck, Mapping)
                 else [str(ck)])
        L.append(f"- {side}: " + "; ".join(items))
    L += ["", "## 1. The table of the restart policies (lsq session start; mean +- sd over seeds, K)", ""]
    for col in TABLE_COLUMNS:
        L += [f"### {col[3]}", "", "| policy | submitted | new | difference of the means | events submitted "
              "(n_events / n_seg) | events new (n_events / n_seg) |", "|---|---|---|---|---|---|"]
        for t in (x for x in rec["table"] if x["column"] == col[3]):
            L.append(f"| {t['row']} | {fmt_ms(t['submitted'])} | {fmt_ms(t['new'])} | "
                     f"{fmt(t['diff_mean'], 'K', True)} | {fmt_events(t['submitted'])} | {fmt_events(t['new'])} |")
        L.append("")
    L += ["## 2. Counts", "", "| count | submitted | new | difference |", "|---|---|---|---|"]
    for c in rec["counts"]:
        L.append(f"| {c['text']} | {fmt(c['submitted'], 'count')} | {fmt(c['new'], 'count')} | "
                 f"{fmt(c['diff'], 'count', True)} |")
    L += ["", "## 3. Numbers quoted in the text", "",
          "| number | unit | submitted | new | difference |", "|---|---|---|---|---|"]
    for q in rec["quoted"]:
        unit = {"%": "% (difference in points)", "count": "count"}.get(q["unit"], q["unit"])
        L.append(f"| {q['text']} | {unit} | {fmt(q['submitted']['value'], q['unit'])} | "
                 f"{fmt(q['new']['value'], q['unit'])} | {fmt(q['diff'], q['unit'], True)} |")
    L.append("")
    return to_ascii("\n".join(L))


def read_record(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_compare(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    sub_p = _abs(args.submitted)
    new_p = _abs(args.new) if args.new else out_json()
    docs, problems = {}, []
    for side, p in (("submitted", sub_p), ("new", new_p)):
        if not p.is_file():
            problems.append(f"the {side} record {rel(p)} does not exist")
            continue
        try:
            docs[side] = read_record(p)
        except Exception as e:
            problems.append(f"the {side} record {rel(p)} cannot be read: {e!r}")
    if problems:
        _refuse("compare", problems)
        return 2
    body, missing = build_compare(docs["submitted"], docs["new"])
    if missing:
        _refuse("compare", [f"missing key: {m}" for m in missing])
        return 2
    rec = {"plan": PLAN, "stage": "compare", "time": stamp(), "compare_json": rel(compare_path("json")),
           "records": {"submitted": {"path": rel(sub_p), "sha256": sha256_file(sub_p)},
                       "new": {"path": rel(new_p), "sha256": sha256_file(new_p)}},
           "machine_note": MACHINE_NOTE, "difference": "new minus submitted, from the stored values", **body}
    md = compare_markdown(rec)
    atomic_write_text(compare_path("json"), json_text(rec))
    atomic_write_text(compare_path("md"), md.rstrip("\n") + "\n")
    log(f"[compare] -> {rel(compare_path('json'))}, {rel(compare_path('md'))}")
    return 0


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="the nine checkpoints through the record's loader (no dataset opened)")
    sub.add_parser("run", help="the read, once: marker first, then 15_saved_state run in full")
    sub.add_parser("report", help="15_saved_state report of the stored rows (repeatable)")
    c = sub.add_parser("compare", help="the paper's items, submitted record beside the new one (repeatable)")
    c.add_argument("--submitted", required=True, help="the submitted record (reports/step15_saved_state.json)")
    c.add_argument("--new", default=None, help="the new record (default reports/step25_headline_restart.json)")
    args = ap.parse_args(argv)
    return {"check": cmd_check, "run": cmd_run, "report": cmd_report, "compare": cmd_compare}[args.cmd](args, argv)


if __name__ == "__main__":
    sys.exit(main())
