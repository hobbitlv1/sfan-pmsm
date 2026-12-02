#!/usr/bin/env python
"""Step 25: the upper bound of the headline form (margin heads, fold-C calibration, offset transfer).

    python -I -B scripts/25_headline_bound.py check
    python -I -B scripts/25_headline_bound.py heads
    python -I -B scripts/25_headline_bound.py read
    python -I -B scripts/25_headline_bound.py compare [--submitted P] [--submitted-transfer P] [--new P]
    python -I -B scripts/25_headline_bound.py selfcheck [--submitted P] [--submitted-transfer P]

Relative paths of ``compare`` and ``selfcheck`` are taken from the repository root. Defaults: ``--submitted``
``reports/step5b_q.json``, ``--submitted-transfer`` ``reports/step9a_tables.json``, ``--new``
``reports/step25_headline_bound.json``.

1. THE FOURTEEN FROZEN BASES AND THEIR HEADS
===========================================

Under ``reports/runs``: ``sfan__v3d-rpos__C__oracle__dg-slew1__s{0,1,2}``, then
``sfan__v3d-rpos-cv{0,1,2,3,4}__C__oracle__dg-slew1__s0``; under ``reports/runs_minep800``:
``sfan__v3d-rpos__A_prime__oracle__dg-slew1__s{0,1,2}``, then ``sfan__v3d-rpos__B_prime__oracle__dg-slew1__s{0,1,2}``.
The head of a base is ``MarginSpec(base_run=<name>, name="q95").run_name`` in the same run set (``<variant>-q95`` in
the second field of the name).

2. STAGES
=========

``check``: per base: ``done.json`` (a finished run), ``sfan_runner._load_base`` loads it, ``base_spec_of`` gives the
variant, fold, seed and ``cv_group`` of the table above, ``copper_residue_nonneg`` is True on the loaded model's
configuration, and the state of its head folder (absent / complete with ``done.json`` / present without
``done.json``). ``cv_groups_of("C")`` must have five groups. No dataset is opened. Exit 0 only when all fourteen pass
and no head folder is present without ``done.json``, else 1.

``heads`` (repeatable for the missing heads): refused (exit 2, nothing written) when ``check`` fails or when the read
has started (its marker, done file, record or failed file exists; the heads record is then the one the read names).
For each base
in the order above: a complete head is kept and never refitted; an absent head is fitted by the record's own command
``[python, -I, scripts/05_margin_head.py, --base-run <name>, --name q95, --runs-root <run set>]`` in a subprocess
from the repository root (no thread or device setting of this tool; the script sets its own two threads), its output
appended to ``<run set>/_matrix/rev1_bound_heads.log``; a head folder without ``done.json`` stops the stage (decided
by hand). After each fit and for each kept head: ``done.json``, ``model.pt``, ``upper_preds.npz`` exist,
``margin_train.json`` names the base, every ``checks`` key that starts with ``y_bit_identical`` is True (and the two
of ``UPPER_EVAL_INITS[:2]`` are present), ``n_params_trained`` is 11, and the stored ``margin`` block equals a fresh
``MarginSpec(base, "q95").as_dict()`` with name q95, loss and tau of ``MARGIN_HEADS["q95"]`` (pinball, 0.95) and 100
epochs. A failed fit or check stops the stage (exit 1) and writes no heads record. When all fourteen are verified:
``reports/step25_headline_bound_heads.json`` (atomic).

``read`` (once): refused (exit 2, nothing written) when the marker ``reports/step25_headline_bound.read.json``, the
done file ``reports/step25_headline_bound.done.json``, the record ``reports/step25_headline_bound.json`` or the failed
file ``reports/step25_headline_bound.failed.json`` exists, when
``check`` fails, or when the heads record is missing, does not list the fourteen heads as verified, or a checksum it
holds (head ``model.pt``, head ``upper_preds.npz``, base ``model.pt``) differs from the file on disk. The checksums are
computed from the bytes before the marker; no prediction is loaded before it. Then the marker FIRST (a temporary file,
then a hard link that cannot replace a file). Only then:

(a) fold C: ``start_classes()`` of ``05_version_q.py`` and ``cv_groups_of("C")``, then that script's
    ``analyse_head("q95", reports/runs, classes, groups, SEEDS, write_runs=False)`` with its module functions
    ``cv_run`` and ``deployed_run`` replaced for the duration of the call (restored afterwards, also on an exception)
    by ``headline_cv_run`` / ``headline_deployed_run`` of this tool; nothing else of the module is changed and no
    ``conformal__`` folder is written. Afterwards: the five cross-validation heads and the three deployed heads were
    read, and every evaluated row lies on the test sessions (16, 20, 48, 53, 60).
(b) folds A' and B': for each fold the three heads ``sfan__v3d-rpos-q95__<fold>__oracle__dg-slew1__s{0,1,2}`` under
    ``reports/runs_minep800`` through ``load_upper`` of ``09_collect_results.py``; the test sessions must be
    (60, 62, 74) on A' and (65, 72) on B' for every seed and both starts. For init, burn in (oracle, 0 s), (cold,
    1200 s) and alpha 0.10, 0.05: c = the fold-C ``offset.c_conf`` of (a) at ``inits.<init>.modes.max.alphas.<alpha>``;
    rows = ``offset_rows(items, c, burn, classes)`` on (seed, pid, y, yhat, yplus) of the head's ``[init]["test"]``;
    ``summarise_upper`` of all sessions and of each start class present (as ``offset_section`` does for its q95 head).

The record ``reports/step25_headline_bound.json`` (through ``thermal.train.logging._jsonable``; NaN and inf are
null): plan, variant, the heads record's checksum, ``fold_c`` = {fold, cv_groups, alphas, inits, extra_protocols,
"q95": the result of (a)} (the shape of ``reports/step5b_q.json``), ``transfer`` = {heads, offsets, results:
{fold: {"<init>@<alpha>": {"all": ..., "<class>": ...}}}, rows: the per-session rows}. Then the done file (outcome,
wall time, checksum and size of the record); the marker is never rewritten. An exception inside the read (a broken
requirement of (a) or (b) included, or a record that cannot be written) leaves the marker, is recorded in the done
file as failed and printed (exit 1). There is no way to run again and no ``--force``. The read writes no Markdown:
``compare`` does.

THE FAILED FILE. A read that raises after ``analyse_head`` has returned does not lose what it computed: before the
done file, ``reports/step25_headline_bound.failed.json`` is written (``create_exclusive``, never over a file, through
``json_text``) with plan, stage "read", status "failed", time, the heads record's path and checksum, ``error`` (the
traceback text), ``fold_c`` in the shape of the record (kept from the moment ``analyse_head`` returns, before its
requirements are judged) and ``transfer`` with what was completed (heads and offsets once they exist, the results and
rows of each finished fold) or null. When the exception came from inside ``analyse_head`` or earlier, nothing existed
and no failed file is written. The failed file is NEVER the record of the read: the record path stays absent, and
``compare`` never reads the failed file. The done file names the failed file with its checksum and size (null when
none was written); a failure to write it is appended to the done file's error and the read still ends with exit 1.

``compare`` (repeatable, opens no run folder): the items the paper takes from the bound, submitted beside new with
the difference (new minus submitted), into ``reports/step25_headline_bound_compare.json`` (the full stored values) and
``.md`` (kelvin two decimals, minutes and percent one decimal). A missing key in either record refuses the comparison
(exit 2), a failed ``submitted_check`` on the submitted records fails it (exit 1); nothing is written in both cases.

``selfcheck``: ``submitted_check`` on the submitted records alone (exit 0 when they reproduce the paper's printed
numbers, else 1 with the list).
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
from typing import Any, Iterator, Mapping, NamedTuple, Sequence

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


HEAD_SCRIPT = "05_margin_head.py"
S05_FILE = "05_version_q.py"
S09_FILE = "09_collect_results.py"
WRAPPED = (HEAD_SCRIPT, S05_FILE, S09_FILE)
S05 = _load_script("step25_headline_bound_s05", S05_FILE)
S09 = _load_script("step25_headline_bound_s09", S09_FILE)

from thermal.train import sfan_runner as SR                      # noqa: E402
from thermal.train.logging import _jsonable, run_status         # noqa: E402

# ----------------------------------------------------------------------------------------------
# names
# ----------------------------------------------------------------------------------------------
PLAN = "71.31"
VARIANT = "v3d-rpos"
KEY = "copper_residue_nonneg"
HEAD = "q95"
HEAD_EPOCHS = 100
HEAD_TAU = 0.95
HEAD_N_PARAMS = 11
STEM = "step25_headline_bound"
DG = "dg-slew1"
RUNS_C = "runs"
RUNS_X = "runs_minep800"
SEEDS: tuple[int, ...] = (0, 1, 2)
CV_GROUPS_N = 5
CROSS: tuple[str, ...] = ("A_prime", "B_prime")
#: the test sessions of the three folds (``09_collect_results.TESTS``)
TEST_SESSIONS: dict[str, tuple[int, ...]] = {"C": (16, 20, 48, 53, 60), "A_prime": (60, 62, 74), "B_prime": (65, 72)}
INITS_BURN: tuple[tuple[str, float], ...] = (("oracle", 0.0), ("cold", 1200.0))
ALPHA_KEYS: tuple[str, ...] = ("0.10", "0.05")
#: the submitted record's key of the q95-head variant of the offset transfer ("y-hat-plus raw + c (q95 head)")
SUB_Q95_KEY = "\u0177\u207araw + c (q95 head)"
#: the reports folder (every run set and every output of this tool lies below it)
REPORTS: Path = REPO / "reports"
READ_ONCE = ("This read is made once (plan 71.31): it scores the test sessions of the three folds, so the marker is "
             "written before the first head's predictions are opened and the read is never repeated or resumed.")


class Base(NamedTuple):
    """One frozen base of the table (module docstring, section 1)."""

    root: str
    fold: str
    seed: int
    cv_group: int | None

    @property
    def variant(self) -> str:
        return VARIANT if self.cv_group is None else f"{VARIANT}-cv{self.cv_group}"

    @property
    def name(self) -> str:
        return f"sfan__{self.variant}__{self.fold}__oracle__{DG}__s{self.seed}"

    @property
    def head(self) -> str:
        return SR.MarginSpec(base_run=self.name, name=HEAD).run_name


BASES: tuple[Base, ...] = (
    Base(RUNS_C, "C", 0, None), Base(RUNS_C, "C", 1, None), Base(RUNS_C, "C", 2, None),
    Base(RUNS_C, "C", 0, 0), Base(RUNS_C, "C", 0, 1), Base(RUNS_C, "C", 0, 2), Base(RUNS_C, "C", 0, 3),
    Base(RUNS_C, "C", 0, 4),
    Base(RUNS_X, "A_prime", 0, None), Base(RUNS_X, "A_prime", 1, None), Base(RUNS_X, "A_prime", 2, None),
    Base(RUNS_X, "B_prime", 0, None), Base(RUNS_X, "B_prime", 1, None), Base(RUNS_X, "B_prime", 2, None),
)


def headline_cv_run(g: int, head: str) -> str:
    """Replaces ``05_version_q.cv_run`` during the read: the cross-validation head of the headline form."""
    return f"sfan__{VARIANT}-cv{g}-{head}__C__oracle__{DG}__s0"


def headline_deployed_run(seed: int, head: str) -> str:
    """Replaces ``05_version_q.deployed_run`` during the read: the fold-C head of the headline form."""
    return f"sfan__{VARIANT}-{head}__C__oracle__{DG}__s{seed}"


def cross_head(fold: str, seed: int) -> str:
    """The head of an A' / B' base (``MarginSpec`` naming)."""
    return Base(RUNS_X, fold, seed, None).head


# consistency of this tool with the wrapped scripts (a mismatch stops the import)
for _mod, _names in ((S05, ("cv_run", "deployed_run", "analyse_head", "start_classes", "SEEDS", "INITS", "ALPHAS",
                            "EXTRA_PROTOCOLS", "FOLD")),
                     (S09, ("load_upper", "offset_rows", "summarise_upper", "TESTS"))):
    for _name in _names:
        if not hasattr(_mod, _name):
            raise RuntimeError(f"{_mod.__name__} has no {_name}")
if S05.FOLD != "C" or tuple(S05.SEEDS) != SEEDS or dict(S05.INITS) != dict(INITS_BURN) \
        or tuple(f"{a:.2f}" for a in S05.ALPHAS) != ALPHA_KEYS:
    raise RuntimeError("FOLD / SEEDS / INITS / ALPHAS of 05_version_q.py do not match this tool")
if {k: tuple(v) for k, v in S09.TESTS.items()} != TEST_SESSIONS:
    raise RuntimeError("the test sessions of 09_collect_results.py do not match this tool")
if [headline_cv_run(g, HEAD) for g in range(CV_GROUPS_N)] != [b.head for b in BASES[3:8]] \
        or [headline_deployed_run(s, HEAD) for s in SEEDS] != [b.head for b in BASES[:3]]:
    raise RuntimeError("the replaced run names do not match the heads of MarginSpec")
if len({b.name for b in BASES}) != 14:
    raise RuntimeError("the base table does not hold fourteen bases")


def base_dir(b: Base) -> Path:
    return REPORTS / b.root / b.name


def head_dir(b: Base) -> Path:
    return REPORTS / b.root / b.head


def heads_log(root: str) -> Path:
    return REPORTS / root / "_matrix" / "rev1_bound_heads.log"


def heads_record_path() -> Path:
    return REPORTS / f"{STEM}_heads.json"


def marker_path() -> Path:
    return REPORTS / f"{STEM}.read.json"


def done_path() -> Path:
    return REPORTS / f"{STEM}.done.json"


def record_path() -> Path:
    return REPORTS / f"{STEM}.json"


def failed_path() -> Path:
    """What a failed read computed (never the record of the read)."""
    return REPORTS / f"{STEM}.failed.json"


def compare_path(ext: str) -> Path:
    return REPORTS / f"{STEM}_compare.{ext}"


def default_submitted() -> Path:
    return REPORTS / "step5b_q.json"


def default_submitted_transfer() -> Path:
    return REPORTS / "step9a_tables.json"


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


# ----------------------------------------------------------------------------------------------
# small helpers: text, files, hashes
# ----------------------------------------------------------------------------------------------
class MarkerExists(RuntimeError):
    """The read marker (or another file that is written once) exists."""


class ReadRequirement(RuntimeError):
    """A requirement of the read (the heads read, the sessions scored) is not met."""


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


def sha_size(path: Path) -> tuple[str | None, int | None]:
    return (sha256_file(path), path.stat().st_size) if path.is_file() else (None, None)


def git_head() -> str | None:
    """The commit of the working tree (``git rev-parse HEAD``, read only), None when git is not available."""
    try:
        r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    out = r.stdout.strip()
    return out if r.returncode == 0 and out else None


def torch_version() -> str:
    return str(getattr(getattr(SR, "torch", None), "__version__", None))


def _np_default(x: Any) -> Any:
    """A numpy scalar left by ``_jsonable`` (a numpy bool) as its Python value."""
    if hasattr(x, "item"):
        return x.item()
    raise TypeError(f"not JSON serialisable: {type(x).__name__}")


def json_text(doc: Any) -> str:
    text = json.dumps(_jsonable(doc), indent=1, allow_nan=False, default=_np_default) + "\n"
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


def create_exclusive(path: Path, text: str) -> None:
    """A file that never replaces an existing one: temporary file, then a hard link to ``path`` (fails when it exists),
    then the temporary name removed."""
    if path.exists():
        raise MarkerExists(f"{rel(path)} exists")
    if not text.isascii():
        raise ValueError(f"{path.name}: the text is not ASCII")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _write_tmp(path, text)
    try:
        os.link(tmp, path)
    except FileExistsError:
        tmp.unlink()
        raise MarkerExists(f"{rel(path)} exists") from None
    except OSError:
        if path.exists():
            tmp.unlink()
            raise MarkerExists(f"{rel(path)} exists") from None
        os.replace(tmp, path)                     # a file system without hard links
        return
    tmp.unlink()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _refuse(stage: str, problems: Sequence[str]) -> None:
    log(f"[{stage}] REFUSED ({len(problems)} problem(s); nothing was written):")
    for p in problems:
        log(f"  - {to_ascii(p)}")


def done_outcome() -> str:
    d = done_path()
    if not d.exists():
        return "no done file: UNFINISHED, the read stopped after its marker"
    try:
        return str(read_json(d).get("outcome"))
    except Exception as e:                            # a broken done file is reported, not repaired
        return f"done file unreadable ({e!r})"


# ----------------------------------------------------------------------------------------------
# check
# ----------------------------------------------------------------------------------------------
_MISSING = object()


def head_state(b: Base) -> str:
    """absent / complete (``done.json``) / incomplete (folder present without ``done.json``)."""
    d = head_dir(b)
    if not d.exists():
        return "absent"
    return "complete" if (d / "done.json").is_file() else "incomplete"


def check_base(b: Base) -> list[str]:
    """Why one base cannot be used ([] = it passes); opens no dataset."""
    out: list[str] = []
    d = base_dir(b)
    if not (d / "done.json").is_file():
        out.append("no done.json (not a finished run)")
    elif run_status(d) != "done":
        out.append("done.json records a failed run")
    model = None
    try:
        model, _, _ = SR._load_base(d)
    except Exception as e:                            # the record's loader refuses it
        out.append(f"_load_base refused it: {to_ascii(repr(e))}")
    try:
        spec = SR.base_spec_of(d)
    except Exception as e:
        out.append(f"base_spec_of refused it: {to_ascii(repr(e))}")
    else:
        want = {"variant": b.variant, "fold": b.fold, "seed": b.seed, "cv_group": b.cv_group}
        for k, v in want.items():
            got = getattr(spec, k, _MISSING)
            if got is _MISSING:
                out.append(f"config.yaml spec has no {k}")
            elif got != v or (v is None) != (got is None) or isinstance(got, bool):
                out.append(f"config.yaml spec.{k} {got!r} (expected {v!r})")
    if model is not None:
        val = getattr(getattr(model, "cfg", None), KEY, None)
        if val is not True:
            out.append(f"the loaded model's configuration has {KEY} = {val!r} (expected True)")
    return out


def check_lines() -> tuple[bool, list[str]]:
    """(all fourteen pass and no head folder is incomplete, one line per base)."""
    ok, lines = True, []
    try:
        groups = SR.cv_groups_of("C")
    except Exception as e:
        ok = False
        lines.append(f"[check] FAIL cv_groups_of('C') raised {to_ascii(repr(e))}")
    else:
        if len(groups) != CV_GROUPS_N:
            ok = False
            lines.append(f"[check] FAIL cv_groups_of('C') has {len(groups)} groups (expected {CV_GROUPS_N})")
        else:
            lines.append(f"[check] cv_groups_of('C'): {CV_GROUPS_N} groups, "
                         f"{sum(len(g) for g in groups)} sessions in the pool")
    for b in BASES:
        problems = check_base(b)
        st = head_state(b)
        head_txt = {"absent": "absent", "complete": "complete (done.json)",
                    "incomplete": "PRESENT WITHOUT done.json (decided by hand)"}[st]
        if problems or st == "incomplete":
            ok = False
        if problems:
            lines.append(f"[check] FAIL {b.root}/{b.name}: " + "; ".join(problems) + f"; head {b.head}: {head_txt}")
        else:
            cv = "" if b.cv_group is None else f", cv_group {b.cv_group}"
            lines.append(f"[check] PASS {b.root}/{b.name}: finished, loads, variant {b.variant}, fold {b.fold}, "
                         f"seed {b.seed}{cv}, {KEY} True; head {b.head}: {head_txt}")
    return ok, lines


def state_lines() -> list[str]:
    lines = [f"[check] heads record {rel(heads_record_path())}: "
             + ("exists" if heads_record_path().exists() else "absent")]
    mk = marker_path()
    lines.append(f"[check] read marker {rel(mk)}: "
                 + (f"EXISTS, the read was made or started ({done_outcome()})" if mk.exists() else "absent"))
    for p in (done_path(), record_path(), failed_path(), compare_path("json"), compare_path("md")):
        lines.append(f"[check] {rel(p)}: {'exists' if p.exists() else 'absent'}")
    return lines


def cmd_check(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    ok, lines = check_lines()
    for ln in lines + state_lines():
        log(ln)
    log(f"[check] {'pass: all fourteen bases, no incomplete head folder' if ok else 'FAILED'}")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------
# heads
# ----------------------------------------------------------------------------------------------
def fit_command(b: Base) -> list[str]:
    """The record's own command for the head of ``b`` (run from the repository root)."""
    return [sys.executable, "-I", f"scripts/{HEAD_SCRIPT}", "--base-run", b.name, "--name", HEAD,
            "--runs-root", str(REPORTS / b.root)]


def launch_fit(cmd: Sequence[str], log_path: Path) -> int:
    """Run ``cmd`` from the repository root, its output (stdout and stderr) appended to ``log_path``; the exit code."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(f"\n# {to_ascii(stamp())} start: {to_ascii(' '.join(cmd))} (cwd {to_ascii(REPO.as_posix())})\n")
        fh.flush()
        r = subprocess.run(list(cmd), cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        fh.write(f"# {to_ascii(stamp())} exit code {r.returncode}\n")
    return int(r.returncode)


def bit_check_keys() -> tuple[str, ...]:
    """The bit-identity checks ``run_margin_head`` writes (``UPPER_EVAL_INITS[:2]``)."""
    return tuple(f"y_bit_identical_{tag}" for tag, _ in SR.UPPER_EVAL_INITS[:2])


def _norm(x: Any) -> Any:
    return json.loads(json.dumps(x))


def verify_head(b: Base) -> tuple[list[str], dict[str, Any]]:
    """(problems, the head's entry of the heads record)."""
    hd = head_dir(b)
    out: list[str] = []
    info: dict[str, Any] = {"root": b.root, "base": b.name, "head": b.head}
    for f in ("done.json", "model.pt", "upper_preds.npz", "margin_train.json"):
        if not (hd / f).is_file():
            out.append(f"{f} missing")
    if (hd / "done.json").is_file() and run_status(hd) != "done":
        out.append("done.json records a failed run")
    try:
        meta = read_json(hd / "margin_train.json")
    except Exception as e:
        out.append(f"margin_train.json unreadable: {to_ascii(repr(e))}")
        return out, info
    if not isinstance(meta, Mapping):
        return out + ["margin_train.json is not an object"], info
    if meta.get("base_run") != b.name:
        out.append(f"margin_train.json base_run {meta.get('base_run')!r} (expected {b.name!r})")
    checks = meta.get("checks")
    if not isinstance(checks, Mapping):
        out.append("margin_train.json has no checks")
        checks = {}
    bits = {k: v for k, v in checks.items() if str(k).startswith("y_bit_identical")}
    for k in bit_check_keys():
        if k not in bits:
            out.append(f"the check {k} is missing")
    for k, v in bits.items():
        if v is not True:
            out.append(f"the check {k} is {v!r} (expected True: the head moved the rotor estimate)")
    npar = meta.get("n_params_trained")
    if isinstance(npar, bool) or npar != HEAD_N_PARAMS:
        out.append(f"n_params_trained {npar!r} (expected {HEAD_N_PARAMS})")
    want = SR.MarginSpec(base_run=b.name, name=HEAD).as_dict()
    reg = SR.MARGIN_HEADS[HEAD]
    if (want["name"], want["tau"], want["epochs"], want["loss"]) != (HEAD, HEAD_TAU, HEAD_EPOCHS, reg["loss"]) \
            or reg["tau"] != HEAD_TAU:
        out.append(f"the registry gives name {want['name']!r}, tau {want['tau']!r}, epochs {want['epochs']!r}, "
                   f"loss {want['loss']!r} (expected {HEAD!r}, {HEAD_TAU}, {HEAD_EPOCHS}, {reg['loss']!r})")
    stored = meta.get("margin")
    if not isinstance(stored, Mapping):
        out.append("margin_train.json has no margin block")
    else:
        for k, v in (("name", HEAD), ("tau", HEAD_TAU), ("epochs", HEAD_EPOCHS), ("loss", reg["loss"])):
            if stored.get(k) != v:
                out.append(f"margin.{k} {stored.get(k)!r} (expected {v!r})")
        ws, ss = _norm(want), _norm(dict(stored))
        diff = sorted(k for k in set(ws) | set(ss) if ws.get(k, _MISSING) != ss.get(k, _MISSING))
        if diff:
            out.append("the stored margin block differs from MarginSpec(base, 'q95') in " + ", ".join(diff))
    hist = meta.get("history")
    final = hist[-1].get("loss") if isinstance(hist, list) and hist and isinstance(hist[-1], Mapping) else None
    shas = {}
    for key, path in (("base_model_pt", base_dir(b) / "model.pt"), ("model_pt", hd / "model.pt"),
                      ("upper_preds", hd / "upper_preds.npz")):
        sha, size = sha_size(path)
        shas[f"{key}_sha256"], shas[f"{key}_bytes"] = sha, size
    info.update({**shas, "checks": dict(checks), "n_params_trained": npar, "margin": stored,
                 "wall_s": meta.get("wall_s"), "final_loss": final, "verified": not out})
    return out, info


def read_started() -> list[str]:
    return [f"{rel(p)} exists: the read was made or started"
            for p in (marker_path(), done_path(), record_path(), failed_path()) if p.exists()]


def cmd_heads(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    refusals = read_started()
    ok, lines = check_lines()
    for ln in lines:
        log(ln)
    if not ok:
        refusals.append("check failed (lines above)")
    if refusals:
        _refuse("heads", refusals)
        return 2
    t0 = time.perf_counter()
    entries = []
    for b in BASES:
        st = head_state(b)
        rc: int | None = None
        if st == "incomplete":
            log(f"[heads] STOP: {b.root}/{b.head} is present without done.json; it is decided by hand, nothing is "
                "fitted over it")
            return 1
        if st == "absent":
            cmd = fit_command(b)
            log(f"[heads] fit {b.root}/{b.head}: {to_ascii(' '.join(cmd))} (log {rel(heads_log(b.root))})")
            try:
                rc = launch_fit(cmd, heads_log(b.root))
            except Exception as e:
                log(f"[heads] STOP: the fit of {b.head} could not be launched: {to_ascii(repr(e))}")
                return 1
            if rc != 0:
                log(f"[heads] STOP: the fit of {b.head} failed with exit code {rc} (log {rel(heads_log(b.root))})")
                return 1
            fitted = "now"
        else:
            fitted = "kept"
        problems, info = verify_head(b)
        if problems:
            log(f"[heads] STOP: {b.root}/{b.head} ({fitted}) fails its checks: " + "; ".join(problems))
            return 1
        entries.append({**info, "fitted": fitted, "returncode": rc})
        log(f"[heads] {b.root}/{b.head}: {'fitted now' if fitted == 'now' else 'kept'}, checks pass, "
            f"final loss {info['final_loss']}, wall {info['wall_s']} s")
    doc = {"plan": PLAN, "stage": "heads", "time": stamp(), "host": socket.gethostname(),
           "machine": platform.machine(), "python": platform.python_version(), "torch": torch_version(),
           "command": "scripts/25_headline_bound.py " + " ".join(argv if argv is not None else sys.argv[1:]),
           "git_head": git_head(), "head_script": f"scripts/{HEAD_SCRIPT}",
           "head_script_sha256": sha256_file(REPO / "scripts" / HEAD_SCRIPT),
           "tool_sha256": sha256_file(Path(__file__)),
           "logs": [rel(heads_log(r)) for r in (RUNS_C, RUNS_X)], "wall_s": round(time.perf_counter() - t0, 1),
           "n_heads": len(entries), "heads": entries}
    atomic_write_text(heads_record_path(), json_text(doc))
    n_now = sum(e["fitted"] == "now" for e in entries)
    log(f"[heads] all {len(entries)} heads verified: {rel(heads_record_path())} written ({n_now} fitted now, "
        f"{len(entries) - n_now} kept)")
    return 0


# ----------------------------------------------------------------------------------------------
# read (once)
# ----------------------------------------------------------------------------------------------
def heads_record_problems() -> tuple[list[str], Any, str | None]:
    """(problems, the heads record, its sha256): the fourteen heads verified, every checksum equal to the disk."""
    p = heads_record_path()
    if not p.is_file():
        return [f"the heads record {rel(p)} does not exist (the stage heads writes it)"], None, None
    try:
        doc = read_json(p)
        sha = sha256_file(p)
    except Exception as e:
        return [f"the heads record {rel(p)} cannot be read: {e!r}"], None, None
    heads = doc.get("heads") if isinstance(doc, Mapping) else None
    if not isinstance(heads, list) or len(heads) != len(BASES):
        return [f"the heads record does not list {len(BASES)} heads"], doc, sha
    out = []
    for b, h in zip(BASES, heads):
        if not isinstance(h, Mapping):
            out.append(f"{b.head}: not an entry")
            continue
        if (h.get("root"), h.get("base"), h.get("head")) != (b.root, b.name, b.head):
            out.append(f"entry {h.get('root')}/{h.get('head')} where {b.root}/{b.head} is expected")
            continue
        if h.get("verified") is not True:
            out.append(f"{b.head}: not verified in the heads record")
        if not (head_dir(b) / "done.json").is_file():
            out.append(f"{b.head}: no done.json")
        for key, path in (("model_pt", head_dir(b) / "model.pt"), ("upper_preds", head_dir(b) / "upper_preds.npz"),
                          ("base_model_pt", base_dir(b) / "model.pt")):
            if not path.is_file():
                out.append(f"{rel(path)} missing")
            elif sha256_file(path) != h.get(f"{key}_sha256"):
                out.append(f"{rel(path)}: the checksum on disk differs from the heads record (stale record)")
    return out, doc, sha


def marker_doc(argv: Sequence[str] | None, hdoc: Mapping[str, Any], hsha: str) -> dict[str, Any]:
    keys = ("root", "base", "head", "model_pt_sha256", "upper_preds_sha256", "base_model_pt_sha256")
    heads = [{k: h[k] for k in keys} for h in hdoc["heads"]]
    return {"plan": PLAN, "stage": "read", "status": "started", "time": stamp(), "host": socket.gethostname(),
            "machine": platform.machine(), "python": platform.python_version(), "torch": torch_version(),
            "command": "scripts/25_headline_bound.py " + " ".join(argv if argv is not None else sys.argv[1:]),
            "git_head": git_head(),
            "wrapped_scripts": {f"scripts/{f}": sha256_file(REPO / "scripts" / f) for f in WRAPPED},
            "tool_sha256": sha256_file(Path(__file__)),
            "heads_record": {"path": rel(heads_record_path()), "sha256": hsha}, "heads": heads,
            "read_once": READ_ONCE}


def fold_c_problems(res: Mapping[str, Any]) -> list[str]:
    """The five cross-validation heads and three deployed heads were read, every row on the fold-C test sessions."""
    out = []
    want_cv = [headline_cv_run(g, HEAD) for g in range(CV_GROUPS_N)]
    want_dep = [headline_deployed_run(s, HEAD) for s in SEEDS]
    if list(res.get("cv_runs", [])) != want_cv:
        out.append(f"cv_runs {res.get('cv_runs')} (expected {want_cv})")
    if list(res.get("deployed_runs", [])) != want_dep:
        out.append(f"deployed_runs {res.get('deployed_runs')} (expected the three seeds {want_dep})")
    want = list(TEST_SESSIONS["C"])
    for name, r in res.get("inits", {}).items():
        for mode, rm in r["modes"].items():
            for a, ra in rm["alphas"].items():
                for s, sd in ra["seeds"].items():
                    got = sorted({int(x["profile_id"]) for x in sd["rows"]})
                    if got != want:
                        out.append(f"{name}/{mode}/{a}/seed {s}: test sessions {got} (expected {want})")
                got = sorted({int(x["profile_id"]) for x in ra["cv_plus"]["rows"]})
                if got != want:
                    out.append(f"{name}/{mode}/{a}/cv_plus: test sessions {got} (expected {want})")
    return out


def read_fold_c(state: dict[str, Any]) -> tuple[dict[str, Any], dict[int, str], list[list[int]]]:
    """(a): the fold-C analysis of ``05_version_q.analyse_head`` under the names of the headline form. The result is
    kept in ``state["fold_c"]`` as soon as ``analyse_head`` returns, before its requirements are judged."""
    sc = S05.start_classes()
    groups = SR.cv_groups_of("C")
    with patched(S05, cv_run=headline_cv_run, deployed_run=headline_deployed_run):
        res = S05.analyse_head(HEAD, REPORTS / RUNS_C, sc, groups, S05.SEEDS, write_runs=False)
    state["fold_c"] = {"fold": S05.FOLD, "cv_groups": groups, "alphas": list(S05.ALPHAS), "inits": S05.INITS,
                       "extra_protocols": S05.EXTRA_PROTOCOLS, HEAD: res}
    problems = fold_c_problems(res)
    if problems:
        raise ReadRequirement("fold C: " + "; ".join(problems))
    return res, sc, groups


def read_transfer(res: Mapping[str, Any], sc: Mapping[int, str], state: dict[str, Any]) -> dict[str, Any]:
    """(b): the fold-C offsets of (a), not refitted, on the heads of folds A' and B'. ``state["transfer"]`` holds the
    offsets from the start and the results and rows of each fold as soon as that fold is finished."""
    heads = {f: [cross_head(f, s) for s in SEEDS] for f in CROSS}
    offsets: dict[str, Any] = {}
    for init, _ in INITS_BURN:
        for a in ALPHA_KEYS:
            o = res["inits"][init]["modes"]["max"]["alphas"][a]["offset"]
            offsets[f"{init}@{a}"] = {"c": float(o["c_conf"]), "n": o["n"], "k": o["k"]}
    out: dict[str, Any] = {"heads": heads, "offsets": offsets, "results": {}, "rows": {}}
    state["transfer"] = out
    for fold in CROSS:
        ups = {s: S09.load_upper(REPORTS / RUNS_X / heads[fold][s]) for s in SEEDS}
        for s, up in ups.items():
            for init, _ in INITS_BURN:
                got = tuple(sorted(int(p) for p in up.get(init, {}).get("test", {})))
                if got != TEST_SESSIONS[fold]:
                    raise ReadRequirement(f"{fold} seed {s} {init}: test sessions {list(got)} "
                                          f"(expected {list(TEST_SESSIONS[fold])})")
        results: dict[str, Any] = {}
        rows: dict[str, Any] = {}
        for init, burn in INITS_BURN:
            for a in ALPHA_KEYS:
                ia = f"{init}@{a}"
                items = [(s, p, d["y"], d["yhat"], d["yplus"]) for s in SEEDS for p, d in ups[s][init]["test"].items()]
                rr = S09.offset_rows(items, offsets[ia]["c"], burn, sc)
                block = {"all": S09.summarise_upper(rr)}
                for cls in sorted({str(r["start_class"]) for r in rr}):
                    block[cls] = S09.summarise_upper([r for r in rr if r["start_class"] == cls])
                results[ia] = block
                rows[ia] = rr
        out["results"][fold] = results                 # the fold is finished: kept for a failed read
        out["rows"][fold] = rows
    return out


def make_record(hsha: str, state: dict[str, Any]) -> dict[str, Any]:
    """The record of the read; ``state`` holds what exists at each moment (for ``write_failed``)."""
    res, sc, groups = read_fold_c(state)
    transfer = read_transfer(res, sc, state)
    return {"plan": PLAN, "stage": "read", "variant": VARIANT, "time": stamp(), "host": socket.gethostname(),
            "machine": platform.machine(), "python": platform.python_version(), "torch": torch_version(),
            "heads_record": {"path": rel(heads_record_path()), "sha256": hsha},
            "fold_c": state["fold_c"], "transfer": transfer}


def write_failed(state: Mapping[str, Any], hsha: str, error: str) -> tuple[str | None, int | None, str]:
    """What a failed read computed, in ``failed_path()`` (never over a file): (sha256, bytes, error). Nothing is
    written when the fold-C result did not exist yet; a failure of this write is appended to the error."""
    if state.get("fold_c") is None:
        return None, None, error
    doc = {"plan": PLAN, "stage": "read", "status": "failed", "time": stamp(),
           "note": "what the failed read computed; never the record of the read",
           "heads_record": {"path": rel(heads_record_path()), "sha256": hsha}, "error": error,
           "fold_c": state.get("fold_c"), "transfer": state.get("transfer")}
    try:
        create_exclusive(failed_path(), json_text(doc))
        sha, size = sha_size(failed_path())
    except Exception as e:
        log(f"[read] the failed file {rel(failed_path())} could not be written: {to_ascii(repr(e))}")
        return None, None, error + f"\nthe failed file could not be written: {e!r}"
    log(f"[read] what the read computed is kept in {rel(failed_path())} (sha256 {sha}, {size} bytes)")
    return sha, size, error


def write_done(mk: Mapping[str, Any], t0: float, error: str | None,
               failed: tuple[str | None, int | None] = (None, None)) -> int:
    """The outcome in the done file (never over an existing one); 0 only for a finished read."""
    rec = record_path()
    try:
        sha, size = sha_size(rec)
    except OSError as e:
        sha, size = None, None
        error = (error or "") + f"\nthe record could not be hashed: {e!r}"
    finished = error is None and sha is not None
    doc = {"plan": PLAN, "stage": "read", "outcome": "finished" if finished else "failed", "time": stamp(),
           "wall_s": round(time.perf_counter() - t0, 1), "marker": rel(marker_path()), "marker_time": mk["time"],
           "error": error, "record": rel(rec), "record_sha256": sha, "record_bytes": size,
           "failed_file": rel(failed_path()) if failed[0] is not None else None, "failed_file_sha256": failed[0],
           "failed_file_bytes": failed[1], "read_once": READ_ONCE}
    try:
        create_exclusive(done_path(), json_text(doc))
    except Exception as e:
        log(f"[read] the done file {rel(done_path())} could not be written: {to_ascii(repr(e))}")
        return 1
    log(f"[read] {doc['outcome']}: {rel(done_path())} written (record sha256 {sha}, {size} bytes, {doc['wall_s']} s)")
    return 0 if finished else 1


def cmd_read(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    refusals = read_started()
    if marker_path().exists():
        refusals.append(f"the read is made once and never repeated or resumed ({done_outcome()})")
    if refusals:
        _refuse("read", refusals)
        return 2
    ok, lines = check_lines()
    for ln in lines:
        log(ln)
    if not ok:
        _refuse("read", ["check failed (lines above)"])
        return 2
    hp, hdoc, hsha = heads_record_problems()
    if hp:
        _refuse("read", hp)
        return 2
    try:
        mk = marker_doc(argv, hdoc, hsha)
        mk_text = json_text(mk)
    except Exception as e:                            # still before the marker: nothing written
        _refuse("read", [f"the marker could not be prepared: {e!r}"])
        return 2
    try:
        create_exclusive(marker_path(), mk_text)
    except MarkerExists as e:
        _refuse("read", [str(e)])
        return 2
    log(f"[read] marker {rel(marker_path())} written ({mk['time']}); the read starts: fold C (05_version_q "
        "analyse_head, headline names), then the offset transfer to A' and B'")
    t0 = time.perf_counter()
    state: dict[str, Any] = {}
    try:
        rec = make_record(hsha, state)
        create_exclusive(record_path(), json_text(rec))
    except BaseException as e:                        # the marker stays; the failure is recorded and reported
        error = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        print(error, file=sys.stderr, flush=True)
        log(f"[read] the read raised {to_ascii(repr(e))}; the marker stays and the read is not repeated")
        f_sha, f_size, error = write_failed(state, hsha, error)
        write_done(mk, t0, error, (f_sha, f_size))
        if not isinstance(e, Exception):
            raise
        return 1
    log(f"[read] record {rel(record_path())} written")
    return write_done(mk, t0, None)


# ----------------------------------------------------------------------------------------------
# compare (repeatable) and the check on the submitted records
# ----------------------------------------------------------------------------------------------
SUB_T_PREFIX: tuple[str, ...] = ("offset_transfer", "results")
SUB_T_SUFFIX: tuple[str, ...] = (SUB_Q95_KEY, "all")
NEW_Q_PREFIX: tuple[str, ...] = ("fold_c", HEAD)
NEW_T_PREFIX: tuple[str, ...] = ("transfer", "results")
NEW_T_SUFFIX: tuple[str, ...] = ("all",)
INIT_TEXT = {"oracle": "known state", "cold": "cold start, 20-min burn-in"}
FOLD_TEXT = {"C": "C", "A_prime": "A'", "B_prime": "B'"}
NUMERIC_UNITS = ("K", "count", "%", "min", "s")


def dig(doc: Any, path: Sequence[str], missing: list[str], label: str) -> Any:
    """The value at ``path`` (the stored value, None included); a missing key is added to ``missing``."""
    cur = doc
    for k in path:
        if isinstance(cur, Mapping) and k in cur:
            cur = cur[k]
        else:
            missing.append(f"{label} record: {'/'.join(to_ascii(x) for x in path)}")
            return _MISSING
    return cur


def num(x: Any) -> float | None:
    """A stored number as float (None for None, a non-number or a non-finite value)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if math.isfinite(float(x)) else None


def _v(x: Any) -> Any:
    return None if x is _MISSING else x


def extract(q: Any, qp: Sequence[str], t: Any, tp: Sequence[str], ts: Sequence[str], label: str,
            missing: list[str]) -> list[dict[str, Any]]:
    """Every compared value of one side, in a fixed order: (id, section, text, unit, value)."""
    out: list[dict[str, Any]] = []

    def add(iid: str, section: str, text: str, unit: str, value: Any) -> None:
        out.append({"id": iid, "section": section, "text": text, "unit": unit, "value": _v(value)})

    def get(path: Sequence[str]) -> Any:
        """A value of the fold-C block (``qp`` in front)."""
        return dig(q, tuple(qp) + tuple(path), missing, label)

    for init, _ in INITS_BURN:
        base = ("inits", init, "modes", "max")
        sec = f"fold C, {INIT_TEXT[init]}"
        for a in ALPHA_KEYS:
            off = base + ("alphas", a, "offset")
            add(f"C.{init}.a{a}.c_conf", sec, f"offset c_conf, alpha {a}", "K", get(off + ("c_conf",)))
            add(f"C.{init}.a{a}.n", sec, f"pooled out-of-fold scores n, alpha {a}", "count", get(off + ("n",)))
            add(f"C.{init}.a{a}.k", sec, f"order statistic k, alpha {a}", "count", get(off + ("k",)))
        scores = get(base + ("scores",))
        ids = sorted(int(p) for p, v in scores.items() if v is None) if isinstance(scores, Mapping) else None
        add(f"C.{init}.no_valid_n", sec, "sessions with no valid score (null in modes.max.scores)", "count",
            None if ids is None else len(ids))
        add(f"C.{init}.no_valid_ids", sec, "their ids", "ids", ids)
        a10 = base + ("alphas", "0.10")
        oc = a10 + ("over_seeds", "calibrated")
        add(f"C.{init}.coverage_mean", sec, "alpha 0.10: coverage, mean over seeds", "%",
            get(oc + ("coverage", "mean")))
        add(f"C.{init}.min_profile_coverage", sec, "alpha 0.10: lowest session coverage", "%",
            get(oc + ("min_profile_coverage",)))
        add(f"C.{init}.mean_margin_k", sec, "alpha 0.10: mean margin, mean over seeds", "K",
            get(oc + ("mean_margin_k", "mean")))
        add(f"C.{init}.n_violated", sec, "alpha 0.10: sessions violated", "count",
            get(oc + ("n_profiles_violated_total",)))
        add(f"C.{init}.n_evaluations", sec, "alpha 0.10: session evaluations", "count",
            get(oc + ("n_profile_evaluations",)))
        add(f"C.{init}.max_violation_values", sec, "alpha 0.10: largest violation per seed", "K list",
            get(oc + ("max_violation_k", "values")))
        lv = get(oc + ("longest_violation_s",))
        add(f"C.{init}.longest_violation_s", sec, "alpha 0.10: longest violation", "s", lv)
        add(f"C.{init}.longest_violation_min", sec, "alpha 0.10: longest violation", "min",
            None if num(_v(lv)) is None else num(lv) / 60.0)
        seeds = get(a10 + ("seeds",))
        pairs: list[dict[str, Any]] | None = [] if isinstance(seeds, Mapping) else None
        if isinstance(seeds, Mapping):
            for s in sorted(seeds, key=lambda x: int(x)):
                rows = dig(seeds, (s, "rows"), missing, label)
                for r in rows if isinstance(rows, list) else []:
                    rv = {k: dig(r, (k,), missing, label) for k in ("variant", "profile_id", "violated",
                                                                    "n_violation_episodes", "max_violation_k")}
                    if rv["profile_id"] is _MISSING:
                        continue
                    if rv["variant"] == "calibrated" and (num(_v(rv["violated"])) or 0.0) > 0.0:
                        pairs.append({"seed": int(s), "profile_id": int(rv["profile_id"]),
                                      "n_violation_episodes": _v(rv["n_violation_episodes"]),
                                      "max_violation_k": _v(rv["max_violation_k"])})
        add(f"C.{init}.violated_pairs", sec, "alpha 0.10: violated (seed, session) pairs of the calibrated bound",
            "pairs", pairs)
        cvp = a10 + ("cv_plus",)
        add(f"C.{init}.cv_plus_n_violated", sec, "alpha 0.10: cross-validation-plus, sessions violated", "count",
            get(cvp + ("summary", "pooled", "n_profiles_violated")))
        add(f"C.{init}.cv_plus_n_profiles", sec, "alpha 0.10: cross-validation-plus, sessions", "count",
            get(cvp + ("summary", "n_profiles")))
        crow = get(cvp + ("rows",))
        eps = None
        if isinstance(crow, list):
            eps = []
            for r in crow:
                p, e = dig(r, ("profile_id",), missing, label), dig(r, ("n_violation_episodes",), missing, label)
                if p is not _MISSING:
                    eps.append({"profile_id": int(p), "n_violation_episodes": _v(e)})
        add(f"C.{init}.cv_plus_episodes", sec, "alpha 0.10: cross-validation-plus, violation episodes per session",
            "episodes", eps)
    for fold in CROSS:
        for init, _ in INITS_BURN:
            for a in ALPHA_KEYS:
                ia = f"{init}@{a}"
                p = tuple(tp) + (fold, ia) + tuple(ts)
                sec = f"fold {FOLD_TEXT[fold]}, {INIT_TEXT[init]}, alpha {a} (the fold-C offset)"
                add(f"{fold}.{ia}.n_violated", sec, "sessions violated", "count", dig(t, p + ("n_violated",), missing,
                                                                                      label))
                add(f"{fold}.{ia}.n_sessions", sec, "session evaluations", "count",
                    dig(t, p + ("n_sessions",), missing, label))
                add(f"{fold}.{ia}.mean_margin_k", sec, "mean margin", "K", dig(t, p + ("mean_margin_k",), missing,
                                                                               label))
                add(f"{fold}.{ia}.max_violation_k", sec, "largest violation", "K",
                    dig(t, p + ("max_violation_k",), missing, label))
                lv = dig(t, p + ("longest_violation_s",), missing, label)
                add(f"{fold}.{ia}.longest_violation_s", sec, "longest violation", "s", lv)
                add(f"{fold}.{ia}.longest_violation_min", sec, "longest violation", "min",
                    None if num(_v(lv)) is None else num(lv) / 60.0)
                vs = dig(t, p + ("violated_sessions",), missing, label)
                add(f"{fold}.{ia}.violated_sessions", sec, "violated (seed, session) pairs", "sessions",
                    [[int(x[0]), int(x[1])] for x in vs] if isinstance(vs, list) else None)
    vals = {it["id"]: it["value"] for it in out}
    sec = "the paper's sums, known state, alpha 0.10, three folds"
    parts_v = [vals["C.oracle.n_violated"], vals["A_prime.oracle@0.10.n_violated"],
               vals["B_prime.oracle@0.10.n_violated"]]
    parts_n = [vals["C.oracle.n_evaluations"], vals["A_prime.oracle@0.10.n_sessions"],
               vals["B_prime.oracle@0.10.n_sessions"]]
    mm = [num(vals["C.oracle.mean_margin_k"]), num(vals["A_prime.oracle@0.10.mean_margin_k"]),
          num(vals["B_prime.oracle@0.10.mean_margin_k"])]
    add("sum.n_violated", sec, "sessions violated over the three folds (paper: 0)", "count",
        None if any(num(x) is None for x in parts_v) else int(sum(num(x) for x in parts_v)))
    add("sum.n_evaluations", sec, "session evaluations over the three folds (paper: 30)", "count",
        None if any(num(x) is None for x in parts_n) else int(sum(num(x) for x in parts_n)))
    add("sum.mean_margin_min", sec, "smallest of the three folds' mean margins (paper: 5.1)", "K",
        None if None in mm else min(mm))
    add("sum.mean_margin_max", sec, "largest of the three folds' mean margins (paper: 5.5)", "K",
        None if None in mm else max(mm))
    add("sum.mean_margin_range", sec, "the range printed with one decimal (paper: 5.1--5.5)", "text",
        None if None in mm else f"{min(mm):.1f}--{max(mm):.1f}")
    return out


def _pair_keys(unit: str, value: Any) -> list[tuple[int, int]] | list[int] | None:
    if value is None:
        return None
    if unit == "pairs":
        return [(int(x["seed"]), int(x["profile_id"])) for x in value]
    if unit == "sessions":
        return [(int(x[0]), int(x[1])) for x in value]
    if unit == "ids":
        return [int(x) for x in value]
    return None


def item_diff(unit: str, sub: Any, new: Any) -> Any:
    """new minus submitted (numbers), per element (a list of kelvin), per session (episodes), or the elements on
    one side only (ids and pairs); None when it cannot be formed."""
    if unit in NUMERIC_UNITS:
        a, b = num(new), num(sub)
        return None if a is None or b is None else a - b
    if unit == "K list":
        if not isinstance(sub, list) or not isinstance(new, list) or len(sub) != len(new):
            return None
        return [None if num(x) is None or num(y) is None else num(y) - num(x) for x, y in zip(sub, new)]
    if unit == "episodes":
        if not isinstance(sub, list) or not isinstance(new, list):
            return None
        s = {x["profile_id"]: x["n_violation_episodes"] for x in sub}
        n = {x["profile_id"]: x["n_violation_episodes"] for x in new}
        return {str(p): (None if num(s[p]) is None or num(n[p]) is None else num(n[p]) - num(s[p]))
                for p in sorted(set(s) & set(n))}
    if unit in ("pairs", "sessions", "ids"):
        ks, kn = _pair_keys(unit, sub), _pair_keys(unit, new)
        if ks is None or kn is None:
            return None
        return {"only_submitted": [list(k) if isinstance(k, tuple) else k for k in ks if k not in kn],
                "only_new": [list(k) if isinstance(k, tuple) else k for k in kn if k not in ks]}
    return None


def pool_membership(groups: Any) -> dict[str, dict[str, int | None]]:
    """For each test session of A' and B': the fold-C calibration group that holds it (None: not in the pool)."""
    gi = {int(p): g for g, ids in enumerate(groups) for p in ids}
    return {fold: {str(p): gi.get(p) for p in TEST_SESSIONS[fold]} for fold in CROSS}


def build_compare(docs: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """(the comparison body, the missing keys)."""
    missing: list[str] = []
    sub = extract(docs["submitted"], ("q95",), docs["submitted_transfer"], SUB_T_PREFIX, SUB_T_SUFFIX, "submitted",
                  missing)
    new = extract(docs["new"], NEW_Q_PREFIX, docs["new"], NEW_T_PREFIX, NEW_T_SUFFIX, "new", missing)
    groups = dig(docs["new"], ("fold_c", "cv_groups"), missing, "new")
    if missing:
        return {}, missing
    items = []
    for s, n in zip(sub, new):
        items.append({"id": s["id"], "section": s["section"], "text": s["text"], "unit": s["unit"],
                      "submitted": s["value"], "new": n["value"], "diff": item_diff(s["unit"], s["value"], n["value"])})
    return {"items": items, "pool": pool_membership(groups)}, []


def _zero(x: float, nd: int) -> float:
    return 0.0 if abs(x) < 0.5 * 10.0 ** (-nd) else x


def fmt(x: Any, unit: str, signed: bool = False) -> str:
    """A value with the digits of the paper (K two decimals, % and min one decimal, s one decimal, counts as
    integers); ``signed`` for a difference."""
    if unit == "text":
        return "n/a" if x is None else str(x)
    v = num(x)
    if v is None:
        return "n/a"
    if unit == "count":
        return f"{int(round(v)):+d}" if signed else f"{int(round(v))}"
    nd = 2 if unit == "K" else 1
    v = 100.0 * v if unit == "%" else v
    return f"{_zero(v, nd):+.{nd}f}" if signed else f"{v:.{nd}f}"


def fmt_value(unit: str, v: Any) -> str:
    if v is None:
        return "n/a"
    if unit == "K list":
        return ", ".join(fmt(x, "K") for x in v)
    if unit == "ids":
        return ", ".join(str(x) for x in v) or "none"
    if unit == "pairs":
        return "; ".join(f"s{x['seed']}/{x['profile_id']}: {fmt(x['n_violation_episodes'], 'count')} episodes, "
                         f"{fmt(x['max_violation_k'], 'K')} K" for x in v) or "none"
    if unit == "sessions":
        return ", ".join(f"{x[1]}/s{x[0]}" for x in v) or "none"
    if unit == "episodes":
        return ", ".join(f"{x['profile_id']}: {fmt(x['n_violation_episodes'], 'count')}" for x in v) or "none"
    return fmt(v, unit)


def fmt_diff(unit: str, d: Any) -> str:
    if d is None:
        return "n/a"
    if unit in NUMERIC_UNITS:
        return fmt(d, unit, signed=True)
    if unit == "K list":
        return ", ".join(fmt(x, "K", signed=True) for x in d)
    if unit == "episodes":
        return ", ".join(f"{p}: {fmt(x, 'count', signed=True)}" for p, x in d.items()) or "n/a"
    if unit in ("pairs", "sessions", "ids"):
        def side(xs):
            return ", ".join(f"{x[1]}/s{x[0]}" if isinstance(x, list) else str(x) for x in xs) or "none"
        return f"only submitted: {side(d['only_submitted'])}; only new: {side(d['only_new'])}"
    return "n/a"


UNIT_TEXT = {"K": "K", "count": "count", "%": "% (difference in points)", "min": "min", "s": "s", "K list": "K",
             "ids": "ids", "pairs": "seed/session", "sessions": "session/seed", "episodes": "session: episodes",
             "text": "K"}


def compare_markdown(rec: Mapping[str, Any]) -> str:
    L = ["# Step 25 (plan 71.31): the upper bound, submitted records beside the headline-form record", "",
         f"Written {rec['time']} by `scripts/25_headline_bound.py compare`; difference = new minus submitted, computed "
         "from the stored values. Values printed with the digits of the paper (kelvin two decimals, percent and "
         f"minutes one decimal); the full stored values are in `{rec['compare_json']}`. The fold-C rows come from "
         "`q95` of the submitted record and `fold_c.q95` of the new one; the A' and B' rows from "
         "`offset_transfer.results.<fold>.<init>@<alpha>.<q95-head variant>.all` and "
         "`transfer.results.<fold>.<init>@<alpha>.all`.", ""]
    for k, r in rec["records"].items():
        L.append(f"- {k} record `{r['path']}` (sha256 {r['sha256']})")
    L += ["", "The check on the submitted records (`submitted_check`): every number it compares with the paper is "
          "reproduced from the two submitted records.", ""]
    section = None
    for it in rec["items"]:
        if it["section"] != section:
            section = it["section"]
            L += ["", f"## {section}", "", "| item | unit | submitted | new | difference |", "|---|---|---|---|---|"]
        L.append(f"| {it['text']} | {UNIT_TEXT.get(it['unit'], it['unit'])} | {fmt_value(it['unit'], it['submitted'])} "
                 f"| {fmt_value(it['unit'], it['new'])} | {fmt_diff(it['unit'], it['diff'])} |")
    L += ["", "## Test sessions of A' and B' in the fold-C calibration pool (`fold_c.cv_groups` of the new record)", "",
          "| fold | session | calibration group |", "|---|---|---|"]
    for fold, m in rec["pool"].items():
        for p, g in m.items():
            L.append(f"| {FOLD_TEXT[fold]} | {p} | {'not in the pool' if g is None else g} |")
    L.append("")
    return to_ascii("\n".join(L))


def submitted_check(q: Any = None, t: Any = None) -> list[str]:
    """What the paper prints, reproduced from the submitted records alone ([] = all reproduced)."""
    fails: list[str] = []
    try:
        q = read_json(default_submitted()) if q is None else q
        t = read_json(default_submitted_transfer()) if t is None else t
    except Exception as e:
        return [f"a submitted record cannot be read: {e!r}"]
    missing: list[str] = []
    vals = {it["id"]: it["value"] for it in extract(q, ("q95",), t, SUB_T_PREFIX, SUB_T_SUFFIX, "submitted", missing)}
    if missing:
        return [f"missing key: {m}" for m in missing]

    def want(cond: bool, msg: str) -> None:
        if not cond:
            fails.append(msg)

    for init, c, n, k in (("oracle", "3.80", 64, 59), ("cold", "2.80", 62, 57)):
        got = fmt(vals[f"C.{init}.a0.10.c_conf"], "K")
        want(got == c, f"offset {init} alpha 0.10 printed {got} K (paper {c} K)")
        want(vals[f"C.{init}.a0.10.n"] == n, f"n {init} alpha 0.10 = {vals[f'C.{init}.a0.10.n']} (paper {n})")
        want(vals[f"C.{init}.a0.10.k"] == k, f"k {init} alpha 0.10 = {vals[f'C.{init}.a0.10.k']} (paper {k})")
    for iid_v, iid_n, nn, what in (("C.oracle.n_violated", "C.oracle.n_evaluations", 15, "fold C"),
                                   ("A_prime.oracle@0.10.n_violated", "A_prime.oracle@0.10.n_sessions", 9, "fold A'"),
                                   ("B_prime.oracle@0.10.n_violated", "B_prime.oracle@0.10.n_sessions", 6, "fold B'"),
                                   ("sum.n_violated", "sum.n_evaluations", 30, "the three folds")):
        want(vals[iid_v] == 0 and vals[iid_n] == nn,
             f"{what}, known state, alpha 0.10: {vals[iid_v]} violated of {vals[iid_n]} (paper 0 of {nn})")
    for iid in ("C.oracle.mean_margin_k", "A_prime.oracle@0.10.mean_margin_k", "B_prime.oracle@0.10.mean_margin_k"):
        v = num(vals[iid])
        want(v is not None and 5.1 <= float(f"{v:.1f}") <= 5.5,
             f"{iid} printed {fmt(v, 'K')} K, not inside 5.1 to 5.5 with one decimal")
    want(vals["sum.mean_margin_range"] == "5.1--5.5", f"mean margins {vals['sum.mean_margin_range']} (paper 5.1--5.5)")
    pairs = sorted((x["seed"], x["profile_id"]) for x in vals["C.cold.violated_pairs"] or [])
    want(pairs == [(0, 53), (1, 53), (2, 53)],
         f"fold C, cold start, alpha 0.10: violated pairs {pairs} (paper: session 53 in all three seeds)")
    mv = [num(x) for x in vals["C.cold.max_violation_values"] or []]
    want(bool(mv) and None not in mv and fmt(max(mv), "K") == "4.54",
         f"fold C, cold start: largest violation {fmt(max(mv), 'K') if mv and None not in mv else 'n/a'} K "
         "(paper 4.54 K)")
    want(fmt(vals["C.cold.longest_violation_min"], "min") == "13.2",
         f"fold C, cold start: longest violation {fmt(vals['C.cold.longest_violation_min'], 'min')} min "
         "(paper 13.2 min)")
    return fails


def _side_paths(args: argparse.Namespace) -> dict[str, Path]:
    return {"submitted": _abs(args.submitted) if args.submitted else default_submitted(),
            "submitted_transfer": _abs(args.submitted_transfer) if args.submitted_transfer
            else default_submitted_transfer()}


def _read_docs(paths: Mapping[str, Path]) -> tuple[dict[str, Any], list[str]]:
    docs, problems = {}, []
    for side, p in paths.items():
        if not p.is_file():
            problems.append(f"the {side} record {rel(p)} does not exist")
            continue
        try:
            docs[side] = read_json(p)
        except Exception as e:
            problems.append(f"the {side} record {rel(p)} cannot be read: {e!r}")
    return docs, problems


def cmd_compare(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    paths = {**_side_paths(args), "new": _abs(args.new) if args.new else record_path()}
    docs, problems = _read_docs(paths)
    if problems:
        _refuse("compare", problems)
        return 2
    body, missing = build_compare(docs)
    if missing:
        _refuse("compare", [f"missing key: {m}" for m in missing])
        return 2
    fails = submitted_check(docs["submitted"], docs["submitted_transfer"])
    if fails:
        log(f"[compare] FAILED: the submitted records do not reproduce the paper ({len(fails)} item(s); nothing was "
            "written):")
        for f in fails:
            log(f"  - {to_ascii(f)}")
        return 1
    rec = {"plan": PLAN, "stage": "compare", "time": stamp(), "compare_json": rel(compare_path("json")),
           "records": {k: {"path": rel(p), "sha256": sha256_file(p)} for k, p in paths.items()},
           "difference": "new minus submitted, from the stored values", "submitted_check": "all reproduced", **body}
    md = compare_markdown(rec)
    atomic_write_text(compare_path("json"), json_text(rec))
    atomic_write_text(compare_path("md"), md.rstrip("\n") + "\n")
    log(f"[compare] -> {rel(compare_path('json'))}, {rel(compare_path('md'))}")
    return 0


def cmd_selfcheck(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    paths = _side_paths(args)
    docs, problems = _read_docs(paths)
    if problems:
        _refuse("selfcheck", problems)
        return 1
    fails = submitted_check(docs["submitted"], docs["submitted_transfer"])
    for k, p in paths.items():
        log(f"[selfcheck] {k}: {rel(p)} (sha256 {sha256_file(p)})")
    if fails:
        log(f"[selfcheck] FAILED ({len(fails)} item(s)):")
        for f in fails:
            log(f"  - {to_ascii(f)}")
        return 1
    log("[selfcheck] pass: offsets 3.80 / 2.80 K (n 64 / 62, k 59 / 57), 0 of 15 + 0 of 9 + 0 of 6 = 0 of 30 with a "
        "known state, mean margins 5.1--5.5 K, cold start: session 53 in all three seeds, largest 4.54 K, longest "
        "13.2 min")
    return 0


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="the fourteen bases and the state of their heads (no dataset opened)")
    sub.add_parser("heads", help="fit the missing heads by the record's command, verify all fourteen (repeatable)")
    sub.add_parser("read", help="the read, once: marker first, then fold C and the offset transfer")
    for name, hlp in (("compare", "the paper's items, submitted records beside the new one (repeatable)"),
                      ("selfcheck", "the submitted records reproduce the paper's printed numbers")):
        c = sub.add_parser(name, help=hlp)
        c.add_argument("--submitted", default=None, help="the submitted fold-C record (reports/step5b_q.json)")
        c.add_argument("--submitted-transfer", default=None,
                       help="the submitted transfer record (reports/step9a_tables.json)")
        if name == "compare":
            c.add_argument("--new", default=None, help="the new record (reports/step25_headline_bound.json)")
    args = ap.parse_args(argv)
    return {"check": cmd_check, "heads": cmd_heads, "read": cmd_read, "compare": cmd_compare,
            "selfcheck": cmd_selfcheck}[args.cmd](args, argv)


if __name__ == "__main__":
    sys.exit(main())
