#!/usr/bin/env python
"""Step 25: the restart windows and the residual analysis of ``scripts/15_residuals.py`` on the fourteen
checkpoints of the headline form, with no session of a published test set opened.

    python -I -B scripts/25_headline_residuals.py check
    python -I -B scripts/25_headline_residuals.py run
    python -I -B scripts/25_headline_residuals.py compare [--new P] [--report P]

Relative paths of ``compare`` are taken from the repository root. Defaults: ``--new``
``reports/step25_headline_residuals.json``, ``--report`` ``reports/step15_residuals.md`` (tracked).

1. WHAT IS REPLACED (for the duration of a call, restored on exit, also on an exception)
=========================================================================================

``15_residuals.py`` is loaded as a private module (its ``main`` is never called; it sets its own four torch threads
at import, this tool sets none). Module constants:

    RUNS          reports                                   (the common parent of the two run sets)
    PREFIX        C:        runs/sfan__v3d-rpos__C
                  A_prime:  runs_minep800/sfan__v3d-rpos__A_prime
                  B_prime:  runs_minep800/sfan__v3d-rpos__B_prime
    CV_RUN        runs/sfan__v3d-rpos-cv{g}__C__oracle__dg-slew1__s0    (the lifted constant; record: sfan__v3d-cv{g}...)
    OUT_JSON      reports/step25_headline_residuals.json   (main is not called; replaced so nothing can reach the record)
    FIG_DIR       reports/figures/step25_headline_residuals
    POOLS         ("nontest",)                              (aggregate_passes and build_tables loop over it)
    READOUT_SETS  {}                                        (build_tables loops over it for the refit tables)

The cross-validation models of the headline form lie under ``reports/runs`` beside fold C, as in
``scripts/25_headline_bound.py`` (``Base(RUNS_C, "C", 0, g)``) and the specification. The names carry their run set in front
(``RUNS / name``; pathlib takes the slash as a separator on Windows too). Under the replaced ``RUNS`` the three folders
that ``analysis3_residues`` reads as the constrained arm (``RUNS / "sfan__v3d-rpos__C__oracle__dg-slew1__s{s}"``,
written inside that function) do not exist, so its ``rpos`` block stays empty: ``check`` verifies the three paths are
absent and ``run`` verifies the block is empty.

During ``analysis1_restarts`` only, ``REPO_ROOT`` is replaced by a stand-in that answers the one read of the function,
``REPO_ROOT / "reports" / "step11_select.json"``, with an empty step-11 record (no restarts, no fixed rules); any other
use raises. The function's reproduction of the step-11 numbers then matches nothing, and the two keys it fills from
the step-11 record (``repro_vs_step11_select``, ``stored_whole_window``) are removed from its result.

2. THE GUARD (active for the whole of ``run``)
=============================================

Every session of the dataset reaches the script through ``thermal.data.load.load_profiles`` (bound also as
``thermal.train.fold_data.load_profiles``, which ``load_fold_data`` calls; ``FoldCtx`` calls ``load_fold_data``). Both
names are replaced by a loader that calls the library's own loader with the cache's list of sessions emptied of the
nine test sessions (C 16 20 48 53 60, A' 60 62 74, B' 65 72), so their arrays are never read from the cache, and
returns a mapping that raises ``TestSessionRefused`` when a test session is asked for. A rebuild of the cache from the
CSV (which parses every session) is refused: ``build_cache`` and ``read_csv_profiles`` raise. ``load_peaks`` (one file
for all sessions, parsed whole) has the entries of the nine sessions removed at once.

Inside the script, ``load_fold_data`` is wrapped (``nontest_fold_data``): it is called with no evaluated split (so
``eval_profiles`` opens no session and ``FoldCtx`` gets an empty test pool), the fold's training list loses the nine
test sessions (the training sets of each fold hold test sessions of the other folds: C 62 65 72 74, A' 16 20 48 53,
B' 16 20 48 53 60 62 74) and the returned sessions are again the guarded mapping. Consequence: the novelty reference
of ``novelty_cache`` (the fold's training sessions) is computed without those sessions; no number the paper quotes
uses it.

3. THE CALL SEQUENCE: ``main()`` of 15_residuals.py beside ``run``
================================================================

    main()                                              run
    FIG_DIR.mkdir                                       made just before the figures
    FoldCtx("C"), FoldCtx(A', nt_ids), FoldCtx(B', ..)  same (load_fold_data wrapped, section 2)
    analysis1_windows_test, window_agg, claim_counts    NOT RUN (stored rule folders on the test pool)
    analysis1_restarts(ctxC)                            same, empty step-11 record (section 1)
    novelty_cache per fold                              same
    session_pass(ctx, seed, pool) for pool in POOLS     same, POOLS = ("nontest",); its readout_stats dropped
    aggregate_passes(ctxs, P)                           same (non-test pool)
    log of A["test"]["repro_max_abs_k"]                 NOT RUN (test pool)
    readout_eval(ctxs, P)                               NOT RUN (refit test of the readout)
    analysis3_residues(ctxs)                            same; rpos block must be empty
    pm_vs_grid per pool                                 same (non-test)
    analysis5_sessions(ctxs)                            NOT RUN (test pool)
    nontest_worst(ctxs, A["nontest"])                   same
    build_tables(ctxs, r1, r1b, A, RO, r3, r5, ntw)     same, r1 / RO / r5 empty; tables of the parts not run removed
    fig_windows, fig_traces                             NOT RUN (3 of 4 panels test pool / test sessions 53, 20)
    fig_op, fig_residues, fig_acf, fig_restarts         same
    OUT_JSON written                                    reports/step25_headline_residuals.json and its tables .md

4. STAGES
=========

``check``: under the replaced constants and with every session loader made to raise: each of the fourteen
checkpoints (fold C, A', B' seeds 0-2 by the script's ``run_dir``, the five cross-validation models by
``RUNS / CV_RUN``) has ``model.pt``, ``config.yaml``, ``done.json`` (a finished run) and, for the nine fold models,
``learned_constants.json`` with the keys ``analysis3_residues`` reads; loads through the script's ``_load_base``;
``base_spec_of`` gives variant, fold, seed, cv_group, dataset and de-glitch tag; ``copper_residue_nonneg`` is True on
the loaded configuration and the effective copper residues are >= 0. Then: the three arm paths absent,
``cv_groups_of("C")`` five groups, the session cache's metadata (no session read), the state of the outputs. Exit 0
only when all pass.

``run``: refused (exit 2, nothing written) when ``OUT_JSON``, its ``.md`` or the figure folder exists, or when
``check`` fails. Then section 3 under sections 1 and 2; the JSON (``jsonable`` of the script) and the tables are
written only at the end, each by exclusive creation, with the commit, the machine, the threads and the times.

``compare``: each number the paper takes from this analysis, the submitted value beside the new one. The submitted
values are typed below with the line of ``reports/step15_residuals.md`` that holds each; every typed value is
verified against the text of that file first (a mismatch refuses, exit 2, nothing written). Outputs
``reports/step25_headline_residuals_compare.{json,md}``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, NamedTuple, Sequence

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

import thermal.data.load as LOAD  # noqa: E402
import thermal.train.fold_data as FOLD_DATA  # noqa: E402
from thermal.train.logging import run_status  # noqa: E402

# ----------------------------------------------------------------------------------------------
# names
# ----------------------------------------------------------------------------------------------
PLAN = "71.37"
STEM = "step25_headline_residuals"
VARIANT = "v3d-rpos"
KEY = "copper_residue_nonneg"
DG_TAG = "dg-slew1"
S15R_FILE = "15_residuals.py"
FOLDS: tuple[str, ...] = ("C", "A_prime", "B_prime")
SEEDS: tuple[int, ...] = (0, 1, 2)
CV_GROUPS: tuple[int, ...] = (0, 1, 2, 3, 4)
RESTART_WINDOW_NAMES: tuple[str, ...] = ("0-1 min", "1-5 min", "5-20 min", "20-30 min")
#: the reports folder (every run set and every output of this tool lies below it)
REPORTS: Path = REPO / "reports"
#: the tracked report of the submitted analysis (the source of the typed submitted values)
SUBMITTED_MD: Path = REPO / "reports" / "step15_residuals.md"
#: the test sessions of the three published folds: none of them is opened
TEST_SESSIONS: dict[str, tuple[int, ...]] = {"C": (16, 20, 48, 53, 60), "A_prime": (60, 62, 74), "B_prime": (65, 72)}
TEST_IDS: frozenset[int] = frozenset(p for v in TEST_SESSIONS.values() for p in v)
#: the record's names, as the module constants of 15_residuals.py stand
RECORD_PREFIX: dict[str, str] = {"C": "sfan__v3-dense__C", "A_prime": "sfan__v3d-v1__A_prime",
                                 "B_prime": "sfan__v3d-v1__B_prime"}
RECORD_CV_RUN = "sfan__v3d-cv{g}__C__oracle__dg-slew1__s0"
#: the headline form (each name with its run set in front; RUNS is replaced by REPORTS)
HEADLINE_PREFIX: dict[str, str] = {"C": "runs/sfan__v3d-rpos__C", "A_prime": "runs_minep800/sfan__v3d-rpos__A_prime",
                                   "B_prime": "runs_minep800/sfan__v3d-rpos__B_prime"}
HEADLINE_CV_RUN = "runs/sfan__v3d-rpos-cv{g}__C__oracle__dg-slew1__s0"
#: the folders analysis3_residues reads as the constrained arm (a literal inside it); absent under REPORTS
ARM_NAMES: tuple[str, ...] = tuple(f"sfan__v3d-rpos__C__oracle__dg-slew1__s{s}" for s in SEEDS)
REPLACED_NAMES: tuple[str, ...] = ("RUNS", "PREFIX", "CV_RUN", "OUT_JSON", "FIG_DIR", "POOLS", "READOUT_SETS")
#: what main() computes and run does not ("What is not repeated")
NOT_REPEATED: tuple[str, ...] = (
    "analysis1_windows_test, window_agg and claim_counts of the test pool (the stored rule folders on the test pool)",
    "session_pass on the test pool (POOLS = ('nontest',)) and the reproduction of the stored test predictions",
    "readout_eval, the refit test of the readout with candidate channels (the readout sufficient statistics that "
    "session_pass computes are dropped unread; no ridge fit is made)",
    "analysis5_sessions (the test sessions under every stored rule)",
    "the comparison with the constrained form as an arm (the rpos block of analysis3_residues, empty)",
    "the reproduction of the step-11 numbers and the copy of its start-rule values (analysis1_restarts reads an empty "
    "step-11 record; repro_vs_step11_select and stored_whole_window removed)",
    "fig_windows (three of its four panels are the test pool) and fig_traces (test sessions 53 and 20)",
)
TABLES_NOT_REPEATED: tuple[str, ...] = (
    "t1_test_windows_mae", "t1_test_windows_maxabs", "t1_test_windows_maxunder", "t1_test_class", "t1_test_claim",
    "t1_test_claim_rows", "t4_nontest_readout", "t4_nontest_readout_lambda", "t4_test_readout", "t5_test_sessions",
    "t5_test_worst")
R1B_NOT_REPEATED: tuple[str, ...] = ("repro_vs_step11_select", "stored_whole_window")
STEP11_PARTS: tuple[str, str] = ("reports", "step11_select.json")
MODULE_NAMES: tuple[str, ...] = (
    "FOLDS", "SEEDS", "POOLS", "RUNS", "PREFIX", "CV_RUN", "OUT_JSON", "FIG_DIR", "READOUT_SETS", "REPO_ROOT",
    "TEST_ALL", "NT_HELD", "TS", "BURN", "WINDOWS", "RESTART_WINDOWS", "SAT_K", "R_MAX", "SPEED_BINS", "CURRENT_BINS",
    "H_RESTART", "PROBE_N", "PROBE_RNG", "CV_N", "CV_RNG", "T0_LO", "FoldCtx", "load_fold_data", "analysis1_restarts",
    "novelty_cache", "session_pass", "aggregate_passes", "analysis3_residues", "pm_vs_grid", "nontest_worst",
    "build_tables", "fig_op", "fig_residues", "fig_acf", "fig_restarts", "jsonable", "log", "run_name", "run_dir",
    "_load_base", "base_spec_of", "cv_groups_of", "torch")
MACHINE_NOTE = ("The submitted record was computed on the Mac (4 threads); a difference in the last printed digit can "
                "come from the machine and not from the model form. Submitted values are as printed in the report "
                "(rounded), so a difference within half a unit of the last digit is rounding.")


def out_json() -> Path:
    return REPORTS / f"{STEM}.json"


def out_md() -> Path:
    return REPORTS / f"{STEM}.md"


def fig_dir() -> Path:
    return REPORTS / "figures" / STEM


def compare_path(ext: str) -> Path:
    return REPORTS / f"{STEM}_compare.{ext}"


def replaced() -> dict[str, Any]:
    """The seven module constants of ``15_residuals.py`` as this tool sets them (fresh copies)."""
    return {"RUNS": REPORTS, "PREFIX": dict(HEADLINE_PREFIX), "CV_RUN": HEADLINE_CV_RUN, "OUT_JSON": out_json(),
            "FIG_DIR": fig_dir(), "POOLS": ("nontest",), "READOUT_SETS": {}}


@contextlib.contextmanager
def patched(mod: Any, **attrs: Any) -> Iterator[Any]:
    """Attributes of ``mod`` set for the duration of a block and restored on exit (an unknown name raises)."""
    unknown = [k for k in attrs if not hasattr(mod, k)]
    if unknown:
        raise AttributeError(f"{getattr(mod, '__name__', mod)} has no {unknown}")
    saved = {k: getattr(mod, k) for k in attrs}
    for k, v in attrs.items():
        setattr(mod, k, v)
    try:
        yield mod
    finally:
        for k, v in saved.items():
            setattr(mod, k, v)


def headline_form(S: Any) -> contextlib.AbstractContextManager:
    """``15_residuals`` with the seven constants of section 1 for the duration of a block."""
    return patched(S, **replaced())


# ----------------------------------------------------------------------------------------------
# the wrapped script
# ----------------------------------------------------------------------------------------------
_S15R: Any = None


def verify_module(S: Any) -> None:
    """The names this tool uses exist and the constants it replaces hold the record's values (outside a call)."""
    missing = [n for n in MODULE_NAMES if not hasattr(S, n)]
    if missing:
        raise RuntimeError(f"15_residuals.py has no {missing}")
    bad = []
    if tuple(S.FOLDS) != FOLDS or tuple(S.SEEDS) != SEEDS:
        bad.append("FOLDS / SEEDS")
    if set(S.TEST_ALL) != set(TEST_IDS):
        bad.append("TEST_ALL")
    if tuple(S.POOLS) != ("nontest", "test"):
        bad.append("POOLS")
    if tuple(w[0] for w in S.RESTART_WINDOWS) != RESTART_WINDOW_NAMES:
        bad.append("RESTART_WINDOWS")
    if dict(S.PREFIX) != RECORD_PREFIX or S.CV_RUN != RECORD_CV_RUN:
        bad.append("PREFIX / CV_RUN")
    if bad:
        raise RuntimeError(f"15_residuals.py does not match this tool: {', '.join(bad)}")


def load_s15r() -> Any:
    """``15_residuals.py`` as a private module (loaded once; its ``main`` is not run)."""
    global _S15R
    if _S15R is None:
        name = "step25_headline_residuals_s15r"
        spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / S15R_FILE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _S15R = mod
    verify_module(_S15R)
    return _S15R


# ----------------------------------------------------------------------------------------------
# the guard
# ----------------------------------------------------------------------------------------------
class TestSessionRefused(RuntimeError):
    """A session of a published test set, or a parse of every session, was asked for: refused before it is read."""

    __test__ = False                                   # not a pytest test class


def refuse_test_session(key: Any) -> Any:
    """``key`` unchanged unless it names a test session (then raise)."""
    try:
        p = int(key)
    except (TypeError, ValueError):
        return key
    if p in TEST_IDS:
        raise TestSessionRefused(f"session {p} belongs to a published test set (C 16 20 48 53 60, A' 60 62 74, "
                                 f"B' 65 72): it is not opened (plan {PLAN})")
    return key


class GuardedSessions(dict):
    """Sessions by id; asking for a test session raises before anything is returned."""

    def __getitem__(self, key: Any) -> Any:
        return dict.__getitem__(self, refuse_test_session(key))

    def get(self, key: Any, default: Any = None) -> Any:
        return dict.get(self, refuse_test_session(key), default)

    def __setitem__(self, key: Any, value: Any) -> None:
        dict.__setitem__(self, refuse_test_session(key), value)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        return dict.setdefault(self, refuse_test_session(key), default)

    def pop(self, key: Any, *default: Any) -> Any:
        return dict.pop(self, refuse_test_session(key), *default)


def guarded_sessions(d: Mapping[Any, Any]) -> GuardedSessions:
    out = GuardedSessions()
    for k, v in d.items():
        out[k] = v                                     # a test session here raises (it is never loaded)
    return out


def _refuse_parse(*args: Any, **kwargs: Any) -> Any:
    raise TestSessionRefused("the session cache is missing or stale, or a parse of the CSV was asked for: that "
                             "parses every session, the test sessions included; refused")


def guarded_loader(load_mod: Any, real: Callable[..., Any], state: dict[str, Any]) -> Callable[..., Any]:
    """``load_profiles`` that reads only the sessions outside the test sets: the library's loader under a cache list
    without them (their arrays are never read), the result as ``GuardedSessions``."""
    def load_profiles(csv_path: Any = None, processed_dir: Any = None, rebuild: bool = False) -> GuardedSessions:
        if rebuild:
            _refuse_parse()
        real_meta = load_mod.read_cache_meta

        def meta_without_test_sessions(d: Any) -> dict[str, Any]:
            meta = dict(real_meta(d))
            ids = [int(p) for p in meta["profile_ids"]]
            meta["profile_ids"] = [p for p in ids if p not in TEST_IDS]
            state["skipped_at_load"].update(set(ids) & TEST_IDS)
            return meta
        with patched(load_mod, read_cache_meta=meta_without_test_sessions):
            profiles = real(csv_path, processed_dir, rebuild=False)
        state["loads"] += 1
        return guarded_sessions(profiles)
    load_profiles.test_session_guard = True
    return load_profiles


def peaks_without_test_sessions(real: Callable[..., Any], state: dict[str, Any]) -> Callable[..., Any]:
    def load_peaks(path: Any) -> dict[str, Any]:
        doc = real(path)
        prof = dict(doc.get("profiles", {}))
        drop = [k for k in prof if _is_test_key(k)]
        for k in drop:
            del prof[k]
        state["peaks_dropped"].update(int(k) for k in drop)
        return {**doc, "profiles": prof}
    load_peaks.test_session_guard = True
    return load_peaks


def _is_test_key(k: Any) -> bool:
    try:
        return int(k) in TEST_IDS
    except (TypeError, ValueError):
        return False


def new_guard_state() -> dict[str, Any]:
    return {"loads": 0, "skipped_at_load": set(), "peaks_dropped": set(), "train_without_test_sessions": {}}


@contextlib.contextmanager
def session_guard(load_mod: Any = LOAD, fold_mod: Any = FOLD_DATA,
                  state: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """Section 2: the session loaders of the package replaced by the guarded ones for the duration of a block."""
    state = new_guard_state() if state is None else state
    loader = guarded_loader(load_mod, load_mod.load_profiles, state)
    with patched(load_mod, load_profiles=loader, build_cache=_refuse_parse, read_csv_profiles=_refuse_parse), \
            patched(fold_mod, load_profiles=loader, load_peaks=peaks_without_test_sessions(fold_mod.load_peaks, state)):
        yield state


def nontest_fold_data(real: Callable[..., Any], state: dict[str, Any]) -> Callable[..., Any]:
    """``load_fold_data`` of the script: no evaluated split, the training list without the test sessions, the
    sessions as ``GuardedSessions`` (section 2)."""
    def load_fold_data(fold_name: str = "C", deglitch: Any = None, splits: Any = None, dataset: str = "measures_v2",
                       targets: Any = None) -> Any:
        if dataset != "measures_v2":
            raise ValueError(f"dataset {dataset!r}: this tool reads measures_v2 only")
        fd = real(fold_name, deglitch, splits=(), dataset=dataset, targets=targets)
        if list(fd.evals):
            raise TestSessionRefused("load_fold_data returned evaluated sessions although no split was asked for")
        train = tuple(int(p) for p in fd.fold.train)
        kept = tuple(p for p in train if p not in TEST_IDS)
        state["train_without_test_sessions"][str(fold_name)] = sorted(set(train) - set(kept))
        return dataclasses.replace(fd, fold=dataclasses.replace(fd.fold, train=kept), raw=guarded_sessions(fd.raw))
    load_fold_data.nontest_inputs = True
    return load_fold_data


@contextlib.contextmanager
def nontest_inputs(S: Any, state: dict[str, Any]) -> Iterator[Any]:
    with patched(S, load_fold_data=nontest_fold_data(S.load_fold_data, state)):
        yield S


class Step11Stub:
    """Stands for ``REPO_ROOT`` inside ``analysis1_restarts``: ``REPO_ROOT / "reports" / "step11_select.json"`` reads as
    an empty step-11 record; any other use raises."""

    TEXT = json.dumps({"A": {"restarts": [], "fixed_rules": None, "subpopulations": None}})

    def __init__(self, parts: tuple[str, ...], reads: list) -> None:
        self.parts, self.reads = parts, reads

    def __truediv__(self, other: Any) -> "Step11Stub":
        return Step11Stub(self.parts + (str(other),), self.reads)

    def read_text(self, *args: Any, **kwargs: Any) -> str:
        if self.parts != STEP11_PARTS:
            raise RuntimeError(f"REPO_ROOT used for {'/'.join(self.parts)} during analysis1_restarts")
        self.reads.append(self.parts)
        return self.TEXT

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"REPO_ROOT.{name} used during analysis1_restarts (only the step-11 record is supplied)")


@contextlib.contextmanager
def empty_step11_record(S: Any) -> Iterator[list]:
    reads: list = []
    with patched(S, REPO_ROOT=Step11Stub((), reads)):
        yield reads


@contextlib.contextmanager
def no_sessions(S: Any, load_mod: Any = LOAD, fold_mod: Any = FOLD_DATA) -> Iterator[None]:
    """For ``check``: every session loader raises."""
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise TestSessionRefused("check opens no session")
    with patched(load_mod, load_profiles=refuse, load_cache=refuse, build_cache=refuse, read_csv_profiles=refuse), \
            patched(fold_mod, load_profiles=refuse), patched(S, load_fold_data=refuse):
        yield


# ----------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------
def log(msg: str) -> None:
    print(msg, flush=True)


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def stage_line(stage: str, what: str) -> None:
    log(f"[{stage}] {what} {stamp()}")


def to_ascii(s: Any) -> str:
    return "".join(c if ord(c) < 128 else f"\\u{ord(c):04x}" for c in str(s))


def rel(p: Path | str) -> str:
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


def git_head(repo: Path = REPO) -> str | None:
    """The commit of the working tree, read from the ``.git`` files with pathlib (no git call); None if unknown."""
    try:
        g = repo / ".git"
        if g.is_file():
            txt = g.read_text(encoding="utf-8").strip()
            if not txt.startswith("gitdir:"):
                return None
            gd = Path(txt[len("gitdir:"):].strip())
            g = gd if gd.is_absolute() else repo / gd
        head = (g / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head or None
        ref = head[len("ref:"):].strip()
        common = g
        if (g / "commondir").is_file():
            c = Path((g / "commondir").read_text(encoding="utf-8").strip())
            common = c if c.is_absolute() else g / c
        for base in (g, common):
            if (base / ref).is_file():
                return (base / ref).read_text(encoding="utf-8").strip() or None
        packed = common / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref and not line.startswith(("#", "^")):
                    return parts[0]
    except (OSError, ValueError):
        return None
    return None


def write_new(path: Path, text: str) -> None:
    """``text`` (UTF-8) into a file that must not exist (exclusive creation)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _refuse(stage: str, problems: Sequence[str]) -> None:
    log(f"[{stage}] REFUSED ({len(problems)} problem(s); nothing was written):")
    for p in problems:
        log(f"  - {to_ascii(p)}")


# ----------------------------------------------------------------------------------------------
# the fourteen checkpoints and check
# ----------------------------------------------------------------------------------------------
class Ckpt(NamedTuple):
    label: str
    path: Path
    want: dict[str, Any]
    constants: bool                                    # learned_constants.json is read by the pass


def checkpoints(S: Any) -> list[Ckpt]:
    """The fourteen run folders as the script joins them; call under ``headline_form``."""
    out = [Ckpt(f"{f} s{s}", Path(S.run_dir(f, "oracle", s)),
                {"variant": VARIANT, "fold": f, "seed": s, "cv_group": None}, True) for f in FOLDS for s in SEEDS]
    out += [Ckpt(f"cv{g}", Path(S.RUNS) / S.CV_RUN.format(g=g),
                 {"variant": f"{VARIANT}-cv{g}", "fold": "C", "seed": 0, "cv_group": g}, False) for g in CV_GROUPS]
    return out


CONSTANT_KEYS: tuple[tuple[str, str], ...] = (("tau_at_speed_s", "speed_0rpm"), ("tau_at_speed_s", "speed_6000rpm"),
                                              ("tau_observed_s", "min"), ("tau_observed_s", "max"),
                                              ("tau_bounds_s", "min"), ("tau_bounds_s", "max"))


def check_one(S: Any, c: Ckpt) -> list[str]:
    """Why one checkpoint cannot be used ([] = it passes)."""
    need = ("model.pt", "config.yaml", "done.json") + (("learned_constants.json",) if c.constants else ())
    out = [f"no {n}" for n in need if not (c.path / n).is_file()]
    if out:
        return out
    if run_status(c.path) != "done":
        out.append("done.json records a failed run")
    model = None
    try:
        model, _, _ = S._load_base(c.path)
    except Exception as e:                             # the script's loader refuses it
        out.append(f"_load_base refused it: {to_ascii(repr(e))}")
    try:
        spec = S.base_spec_of(c.path)
    except Exception as e:
        out.append(f"base_spec_of refused it: {to_ascii(repr(e))}")
    else:
        got = {k: getattr(spec, k, "<absent>") for k in c.want}
        out += [f"config.yaml spec.{k} {got[k]!r} (expected {v!r})" for k, v in c.want.items()
                if got[k] != v or isinstance(got[k], bool)]
        if getattr(spec, "dataset", None) != "measures_v2":
            out.append(f"spec.dataset {getattr(spec, 'dataset', None)!r} (expected 'measures_v2')")
        tag = getattr(getattr(spec, "dg", None), "tag", None)
        if tag != DG_TAG:
            out.append(f"de-glitch tag {tag!r} (expected {DG_TAG!r})")
    if model is not None:
        val = getattr(getattr(model, "cfg", None), KEY, None)
        if val is not True:
            out.append(f"the loaded configuration has {KEY} = {val!r} (expected True)")
        try:
            r_min = float(np.asarray(model.dyn.R.detach())[..., 0].min())
        except Exception as e:
            out.append(f"the copper residues cannot be read: {to_ascii(repr(e))}")
        else:
            if not r_min >= 0.0:
                out.append(f"an effective copper residue is negative ({r_min!r})")
    if c.constants:
        try:
            lc = json.loads((c.path / "learned_constants.json").read_text(encoding="utf-8"))
            for a, b in CONSTANT_KEYS:
                if not isinstance(lc.get(a), Mapping) or b not in lc[a]:
                    out.append(f"learned_constants.json has no {a}.{b}")
        except (OSError, ValueError) as e:
            out.append(f"learned_constants.json unreadable: {to_ascii(repr(e))}")
    return out


def cache_lines() -> tuple[bool, list[str]]:
    """The session cache as the guarded loader will find it (metadata only, no session read)."""
    lines: list[str] = []
    try:
        cfg = LOAD.load_config()
        proc = LOAD.resolve(cfg["paths"]["processed_dir"])
        csv = LOAD.resolve(cfg["paths"]["raw_csv"])
        need = (LOAD.CACHE_NPZ, LOAD.CACHE_META, "splits.json", "peaks.json") + tuple(f"stats_{f}.json" for f in FOLDS)
        missing = [n for n in need if not (proc / n).is_file()]
        if missing:
            return False, [f"[check] FAIL session cache {rel(proc)}: missing {missing}"]
        meta = LOAD.read_cache_meta(proc)
        if meta.get("cache_version") != LOAD.CACHE_VERSION or tuple(meta.get("columns", ())) != tuple(LOAD.COLUMNS):
            return False, [f"[check] FAIL session cache {rel(proc)}: version or column order differs from the code"]
        if csv.exists():
            fp, src = LOAD.source_fingerprint(csv), meta.get("source", {})
            if (fp["size"], fp["mtime_ns"]) != (src.get("size"), src.get("mtime_ns")):
                return False, [f"[check] FAIL session cache {rel(proc)}: stale against {rel(csv)} (the guard refuses "
                               "a rebuild)"]
        ids = [int(p) for p in meta.get("profile_ids", [])]
        lines.append(f"[check] session cache {rel(proc)}: {len(ids)} sessions listed, "
                     f"{len(set(ids) & TEST_IDS)} test sessions that the guard skips")
        return True, lines
    except Exception as e:
        return False, [f"[check] FAIL session cache: {to_ascii(repr(e))}"]


def check_lines(S: Any) -> tuple[bool, list[str]]:
    ok, lines = True, []
    if Path(S.REPO_ROOT).resolve() != REPO.resolve():
        ok = False
        lines.append(f"[check] FAIL 15_residuals.REPO_ROOT {Path(S.REPO_ROOT).as_posix()} is not this repository")
    with no_sessions(S), headline_form(S):
        for c in checkpoints(S):
            problems = check_one(S, c)
            if problems:
                ok = False
                lines.append(f"[check] FAIL {c.label} {rel(c.path)}: " + "; ".join(problems))
            else:
                lines.append(f"[check] PASS {c.label} {rel(c.path)}: finished, loads, variant {c.want['variant']}, "
                             f"{KEY} True, copper residues >= 0" + (", learned constants" if c.constants else ""))
        for n in ARM_NAMES:
            if (Path(S.RUNS) / n / "model.pt").exists():
                ok = False
                lines.append(f"[check] FAIL {rel(Path(S.RUNS) / n)} exists: analysis3_residues would read it as the arm")
        try:
            groups = S.cv_groups_of("C")
        except Exception as e:
            ok = False
            lines.append(f"[check] FAIL cv_groups_of('C') raised {to_ascii(repr(e))}")
        else:
            n_rest = sum(1 for g in groups for p in g if int(p) not in TEST_IDS)
            if len(groups) != len(CV_GROUPS):
                ok = False
                lines.append(f"[check] FAIL cv_groups_of('C') has {len(groups)} groups")
            else:
                lines.append(f"[check] cv_groups_of('C'): {len(groups)} groups, {n_rest} sessions outside the test sets")
    c_ok, c_lines = cache_lines()
    ok = ok and c_ok
    lines += c_lines
    for p in (out_json(), out_md(), fig_dir(), compare_path("json"), compare_path("md")):
        lines.append(f"[check] {rel(p)}: {'exists' if p.exists() else 'absent'}")
    return ok, lines


def cmd_check(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    stage_line("check", "start")
    S = load_s15r()
    ok, lines = check_lines(S)
    for ln in lines:
        log(ln)
    log(f"[check] {'pass: all fourteen checkpoints' if ok else 'FAILED'}")
    stage_line("check", f"end (exit {0 if ok else 1})")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------
def r1_empty() -> dict[str, Any]:
    return {"agg": {}, "claim_counts": {}, "claim": []}


def ro_empty() -> dict[str, Any]:
    return {"agg": {}}


def r5_empty() -> dict[str, Any]:
    return {"table": {}, "worst": []}


def _pop_all(d: dict, keys: Sequence[str], what: str) -> None:
    missing = [k for k in keys if k not in d]
    if missing:
        raise RuntimeError(f"{what}: expected keys {missing} absent")
    for k in keys:
        del d[k]


def run_analysis(S: Any) -> dict[str, Any]:
    """Section 3: the script's functions in the order of its ``main``; the caller installs sections 1 and 2."""
    S.log("loading folds and checkpoints")
    ctxC = S.FoldCtx("C")
    ctxs = {"C": ctxC, **{f: S.FoldCtx(f, ctxC.nt_ids) for f in S.FOLDS[1:]}}
    hours = sum(ctxC.inputs[p].length for p in ctxC.nt_ids) * S.TS / 3600
    S.log(f"non-test pool: {len(ctxC.nt_ids)} sessions, {hours:.1f} h")
    S.log("[not repeated] 1. start-up windows (test pool, stored predictions of every rule)")
    S.log("1b. restart probe (recompute)")
    with empty_step11_record(S) as reads:
        r1b = S.analysis1_restarts(ctxC)
    if reads != [STEP11_PARTS]:
        raise RuntimeError(f"analysis1_restarts read {reads} (expected one read of the step-11 record)")
    _pop_all(r1b, R1B_NOT_REPEATED, "analysis1_restarts")
    S.log(f"   {r1b['n_restarts']} restarts")
    S.log("novelty references")
    nov = {f: S.novelty_cache(ctx) for f, ctx in ctxs.items()}
    S.log("session passes (items 1-nontest, 2, 3, 4, 6), non-test pool")
    P = {}
    for fold, ctx in ctxs.items():
        for s in S.SEEDS:
            for pool in S.POOLS:
                d = S.session_pass(ctx, s, pool, nov[fold])
                d.pop("readout_stats", None)            # the refit test is not repeated
                P[(fold, s, pool)] = d
            S.log(f"   {fold} s{s} done")
    A = S.aggregate_passes(ctxs, P)
    S.log("[not repeated] forward reproduction of the stored test predictions; readout test")
    S.log("3. residues")
    r3 = S.analysis3_residues(ctxs)
    if r3.get("rpos"):
        raise RuntimeError("analysis3_residues returned a constrained-arm block (an arm folder exists under RUNS)")
    for pool in S.POOLS:
        A[pool]["pm_vs_grid"] = S.pm_vs_grid(A[pool]["acf_rows"], r3)
    S.log("[not repeated] 5. test sessions")
    ntw = S.nontest_worst(ctxs, A["nontest"])
    S.log("tables and figures")
    tables = S.build_tables(ctxs, r1_empty(), r1b, A, ro_empty(), r3, r5_empty(), ntw)
    _pop_all(tables, TABLES_NOT_REPEATED, "build_tables")
    fig_dir().mkdir(parents=True, exist_ok=False)
    S.log("[not repeated] fig1 (start-up windows, test panels) and fig2 (traces of test sessions 53 and 20)")
    S.fig_op(ctxs, A)
    S.fig_residues(ctxs, r3)
    S.fig_acf(ctxs, r3)
    S.fig_restarts(r1b)
    nt = ctxC.nt_ids
    return {
        "settings": {"seeds": S.SEEDS, "windows_steps": S.WINDOWS, "restart_windows_steps": S.RESTART_WINDOWS,
                     "burn_in_steps": S.BURN, "ts_s": S.TS, "saturation_k": S.SAT_K, "r_max_k": S.R_MAX,
                     "speed_bins_rpm": S.SPEED_BINS, "current_bins_a": S.CURRENT_BINS,
                     "restart_set": {"h_steps": S.H_RESTART, "probe_n": S.PROBE_N, "probe_rng": S.PROBE_RNG,
                                     "cv_n": S.CV_N, "cv_rng": S.CV_RNG, "t0_lo_steps": S.T0_LO},
                     "run_prefix": dict(S.PREFIX), "cv_run": S.CV_RUN, "pools": list(S.POOLS),
                     "sd": "population sd (ddof 0) over seeds 0-2"},
        "pools": {"nontest": {"sessions": list(nt), "hours": hours,
                              "start_classes": {c: [p for p in nt if ctxC.cls[p] == c]
                                                for c in ("warm", "near_coolant", "hot_coolant")},
                              "not_trained_on": {f: [p for p in nt if p not in ctxs[f].train_ids] for f in ctxs},
                              "source_runs": sorted({S.run_name(f, "oracle", s) for f in ctxs for s in S.SEEDS})}},
        "a1_restarts": r1b, "pool_results": A, "a3_residues": r3, "a5_nontest_worst": ntw, "tables_md": tables}


def run_meta(S: Any, argv: Sequence[str] | None) -> dict[str, Any]:
    with headline_form(S):
        cks = [{"checkpoint": c.label, "path": rel(c.path), "model_pt_sha256": sha256_file(c.path / "model.pt")}
               for c in checkpoints(S)]
    return {"plan": PLAN, "started": stamp(), "host": socket.gethostname(), "machine": platform.machine(),
            "processor": platform.processor(), "platform": platform.platform(), "python": platform.python_version(),
            "torch": str(getattr(S.torch, "__version__", None)), "torch_threads": int(S.torch.get_num_threads()),
            "git_head": git_head(), "command": "scripts/25_headline_residuals.py " +
            " ".join(argv if argv is not None else sys.argv[1:]),
            "wrapped_script": f"scripts/{S15R_FILE}", "wrapped_script_sha256": sha256_file(REPO / "scripts" / S15R_FILE),
            "tool_sha256": sha256_file(Path(__file__).resolve()), "checkpoints": cks}


def tables_markdown(doc: Mapping[str, Any]) -> str:
    m = doc["meta"]
    out = [f"# Step 25 (plan {PLAN}): tables of the residual analysis, headline form ({VARIANT})", "",
           f"Written {m['finished']} by `scripts/25_headline_residuals.py run` (commit {m['git_head']}, machine "
           f"{m['machine']}, torch {m['torch']}, {m['torch_threads']} threads). The tables are `tables_md` of "
           f"`{rel(out_json())}`, built by `build_tables` of `scripts/{S15R_FILE}`. No session of a published test "
           "set was opened. Not repeated:", ""]
    out += [f"- {x}" for x in NOT_REPEATED] + [""]
    for k, t in doc["tables_md"].items():
        out += [f"## {k}", "", t, ""]
    return "\n".join(out)


def cmd_run(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    stage_line("run", "start")
    rc = _run(argv)
    stage_line("run", f"end (exit {rc})")
    return rc


def _run(argv: Sequence[str] | None) -> int:
    refusals = [f"{rel(p)} exists" for p in (out_json(), out_md(), fig_dir()) if p.exists()]
    if refusals:
        _refuse("run", refusals)
        return 2
    S = load_s15r()
    ok, lines = check_lines(S)
    for ln in lines:
        log(ln)
    if not ok:
        _refuse("run", ["check failed (lines above)"])
        return 2
    meta = run_meta(S, argv)
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    state = new_guard_state()
    try:
        with headline_form(S), session_guard(state=state), nontest_inputs(S, state):
            body = run_analysis(S)
    except Exception as e:
        print("".join(traceback.format_exception(type(e), e, e.__traceback__)), file=sys.stderr, flush=True)
        log(f"[run] FAILED: {to_ascii(repr(e))}; no record written"
            + (f"; the figure folder {rel(fig_dir())} exists and must be removed by hand before a new run"
               if fig_dir().exists() else ""))
        return 1
    meta.update(finished=stamp(), wall_s=round(time.perf_counter() - t_wall, 1),
                cpu_s=round(time.process_time() - t_cpu, 1))
    doc = {"step": 25, "plan": PLAN, "what": "15_residuals.py on the headline form, non-test pool only",
           "meta": meta,
           "replaced": {k: (rel(v) if isinstance(v, Path) else v) for k, v in replaced().items()},
           "guard": {"test_sessions": {f: list(v) for f, v in TEST_SESSIONS.items()},
                     "skipped_at_load": sorted(state["skipped_at_load"]), "loads": state["loads"],
                     "peaks_dropped": sorted(state["peaks_dropped"]),
                     "train_without_test_sessions": state["train_without_test_sessions"]},
           "not_repeated": list(NOT_REPEATED), "tables_not_repeated": list(TABLES_NOT_REPEATED), **body,
           "compute": {"wall_s": meta["wall_s"], "cpu_s": meta["cpu_s"], "torch_threads": meta["torch_threads"]}}
    try:
        text = json.dumps(S.jsonable(doc), indent=1) + "\n"
        write_new(out_json(), text)
        write_new(out_md(), tables_markdown(doc).rstrip("\n") + "\n")
    except Exception as e:
        log(f"[run] FAILED while writing: {to_ascii(repr(e))}")
        return 1
    log(f"[run] wrote {rel(out_json())} ({len(text) / 1e6:.1f} MB), {rel(out_md())}, figures in {rel(fig_dir())}; "
        f"{meta['wall_s']} s wall")
    return 0


# ----------------------------------------------------------------------------------------------
# compare: the submitted values, typed with their line of reports/step15_residuals.md
# ----------------------------------------------------------------------------------------------
_NUM = re.compile("(?<![0-9.])[-\u2212]?[0-9]+(?:\\.[0-9]+)?")
PM = "\u00b1"
ND = "\u2013"                                          # en dash of the report's ranges
MINUS = "\u2212"


def numbers(text: str) -> list[str]:
    """The numbers of ``text`` left to right, as written (the typographic minus read as '-')."""
    return [m.group(0).replace(MINUS, "-") for m in _NUM.finditer(text)]


class Sub(NamedTuple):
    """Typed submitted values: ``label`` and ``text`` stand on line ``line`` of the report, and the numbers of
    ``text`` are ``values``."""

    line: int
    label: str
    text: str
    values: tuple[str, ...]


def sub_of(line: int, label: str, text: str) -> Sub:
    return Sub(line, label, text, tuple(numbers(text)))


#: the restart table of the report: (line, class, rule, n, ((MAE, median of the window max, max) per window))
RESTART_ROWS: tuple[tuple[int, str, str, str, tuple[tuple[str, str, str], ...]], ...] = (
    (58, "hot_coolant", "lsq", "103", (("1.76", "2.00", "8.22"), ("1.86", "2.81", "8.02"), ("2.22", "3.62", "9.68"),
                                       ("1.72", "2.86", "8.24"))),
    (59, "hot_coolant", "cold", "103", (("6.49", "6.78", "24.42"), ("5.49", "6.28", "18.70"),
                                        ("3.43", "4.48", "15.02"), ("2.91", "3.53", "9.83"))),
    (60, "hot_coolant", "run-steady", "103", (("0.53", "0.89", "5.35"), ("1.19", "1.93", "7.79"),
                                              ("1.95", "3.27", "8.95"), ("1.89", "2.92", "8.40"))),
    (61, "hot_coolant", "free", "103", (("1.12", "1.20", "8.22"), ("0.97", "1.36", "8.02"), ("0.82", "1.44", "7.44"),
                                        ("0.69", "1.56", "5.48"))),
    (62, "session_starts", "lsq", "66", (("0.93", "1.10", "8.22"), ("0.91", "1.51", "8.02"), ("0.98", "2.03", "7.44"),
                                         ("1.03", "1.72", "5.88"))),
    (63, "session_starts", "cold", "66", (("4.64", "4.81", "30.68"), ("3.94", "4.11", "27.91"),
                                          ("2.56", "3.44", "19.59"), ("1.59", "2.44", "7.83"))),
    (64, "session_starts", "run-steady", "66", (("0.51", "0.82", "4.38"), ("0.84", "1.43", "6.53"),
                                                ("0.95", "2.07", "7.92"), ("0.93", "1.82", "6.05"))),
    (65, "session_starts", "free", "66", (("0.93", "1.10", "8.22"), ("0.91", "1.51", "8.02"),
                                          ("0.98", "2.03", "7.44"), ("1.03", "1.72", "5.88"))),
    (66, "mid_session", "lsq", "810", (("1.98", "2.51", "10.56"), ("2.10", "3.19", "14.46"),
                                       ("2.56", "3.50", "14.73"), ("2.07", "2.72", "13.58"))),
    (67, "mid_session", "cold", "810", (("24.33", "21.85", "92.30"), ("20.14", "20.73", "83.50"),
                                        ("10.29", "14.90", "54.86"), ("4.71", "5.63", "25.70"))),
    (68, "mid_session", "run-steady", "810", (("0.41", "0.68", "5.45"), ("1.02", "1.61", "15.21"),
                                              ("1.54", "2.70", "15.21"), ("1.55", "2.34", "14.74"))),
    (69, "mid_session", "free", "810", (("0.92", "1.06", "6.38"), ("0.89", "1.28", "7.15"), ("0.91", "1.93", "7.15"),
                                        ("0.92", "1.78", "7.15"))),
)
#: share of non-test samples with |g_k| > 0.95, poles 1..8 [%]: (line, fold label, fold, seed, eight values)
GSAT_ROWS: tuple[tuple[int, str, str, int, tuple[str, ...]], ...] = (
    (210, "C", "C", 0, ("0.0", "18.7", "0.0", "0.0", "2.1", "31.8", "12.5", "0.0")),
    (211, "C", "C", 1, ("100.0", "0.0", "0.0", "0.0", "0.0", "31.7", "19.0", "0.0")),
    (212, "C", "C", 2, ("25.3", "3.3", "0.0", "0.0", "0.0", "30.8", "25.0", "0.0")),
    (213, "A'", "A_prime", 0, ("1.8", "43.9", "0.0", "0.0", "3.7", "31.3", "14.3", "0.0")),
    (214, "A'", "A_prime", 1, ("0.0", "31.8", "0.0", "0.0", "2.8", "30.9", "18.0", "0.0")),
    (215, "A'", "A_prime", 2, ("0.0", "6.2", "0.0", "0.0", "1.9", "31.0", "17.8", "0.0")),
    (216, "B'", "B_prime", 0, ("0.0", "54.4", "0.0", "0.0", "0.0", "27.6", "19.2", "0.0")),
    (217, "B'", "B_prime", 1, ("0.0", "37.7", "0.0", "0.0", "4.5", "24.9", "12.7", "0.0")),
    (218, "B'", "B_prime", 2, ("0.0", "67.8", "0.0", "0.0", "2.9", "21.6", "26.4", "0.0")),
)
#: copper -> pm DC gain and step-response minimum [K]: (line, fold label, fold, seed, DC, step minimum)
STEP_ROWS: tuple[tuple[int, str, str, int, str, str], ...] = (
    (183, "C", "C", 0, "2.55", "-3.68"), (184, "C", "C", 1, "-0.20", "-5.22"), (185, "C", "C", 2, "3.48", "-3.40"),
    (186, "A'", "A_prime", 0, "2.51", "-3.72"), (187, "A'", "A_prime", 1, "-1.15", "-6.17"),
    (188, "A'", "A_prime", 2, "3.15", "-3.76"), (189, "B'", "B_prime", 0, "2.47", "-4.24"),
    (190, "B'", "B_prime", 1, "-1.94", "-7.38"), (191, "B'", "B_prime", 2, "1.80", "-4.33"),
)
#: per-session offset share of the pm MSE after the burn-in (fractions, mean and sd over seeds):
#: (line, fold label, fold, lsq mean, lsq sd, cold mean, cold sd)
BIAS_ROWS: tuple[tuple[int, str, str, str, str, str, str], ...] = (
    (279, "C", "C", "0.34", "0.01", "0.43", "0.00"), (280, "A'", "A_prime", "0.33", "0.01", "0.39", "0.01"),
    (281, "B'", "B_prime", "0.31", "0.01", "0.40", "0.00"))


def _restart_text(cls: str, rule: str, n: str, wins: Sequence[Sequence[str]]) -> str:
    return f"| all / {cls} | {rule} | {n} | " + " | ".join(" / ".join(w) for w in wins) + " |"


SUB_RESTART = {(c, r): sub_of(ln, f"| all / {c} | {r} |", _restart_text(c, r, n, w)) for ln, c, r, n, w in RESTART_ROWS}
SUB_WARM = sub_of(74, "| warm |", "| warm | 634 |")
SUB_EXCESS = sub_of(436, "on 810 mid-session restarts", f"by 1.06{ND}1.65 K MAE")
SUB_DECOMP = sub_of(84, "| mid_session | 810 | 5-20 min |", "| -1.45 / 2.87 |")
SUB_GAP = sub_of(106, "| C | lsq | pm | whole |", f"| 0.64 {PM} 0.02 [0.17{ND}1.85] | 2.60 {PM} 0.06 [0.39{ND}6.15] |")
SUB_WORST = sub_of(127, "| C | raw | 174 |", "| 1/174 | 133/174 |")
SUB_GSAT = {(f, s): sub_of(ln, f"| {lab} | {s} |", f"| {lab} | {s} | {' '.join(v)} |") for ln, lab, f, s, v in GSAT_ROWS}
SUB_G231 = sub_of(231, f"Poles 6{ND}7 sit at the g = {MINUS}1 bound", f"in 21.6{ND}31.8 % and 12.5{ND}26.4 %")
SUB_G451 = sub_of(451, f"poles 6{ND}7 sit at the g = {MINUS}1 bound", f"in 12.5{ND}31.8 %")
SUB_BIAS = {f: sub_of(ln, f"| NON-TEST | {lab} | 58 |", f"| NON-TEST | {lab} | 58 | {a} {PM} {asd} | {c} {PM} {csd} |")
            for ln, lab, f, a, asd, c, csd in BIAS_ROWS}
SUB_BIAS292 = sub_of(292, "per-session offset", f"31{ND}34 % of the residual MSE is a per-session offset (39{ND}43 % "
                                                "under cold)")
SUB_CU221 = sub_of(221, "negative on the four fastest poles", "in 9/9 checkpoints")
SUB_DIP222 = sub_of(222, "The step response dips", f"dips {MINUS}3.4 to {MINUS}7.4 K")
SUB_STEP = {(f, s): sub_of(ln, f"| {lab} | {s} |", f"| {dc} | {smin} |") for ln, lab, f, s, dc, smin in STEP_ROWS}
SUBS: tuple[Sub, ...] = (tuple(SUB_RESTART.values()) + (SUB_WARM, SUB_EXCESS, SUB_DECOMP, SUB_GAP, SUB_WORST)
                         + tuple(SUB_GSAT.values()) + (SUB_G231, SUB_G451) + tuple(SUB_BIAS.values())
                         + (SUB_BIAS292, SUB_CU221, SUB_DIP222)
                         + tuple(SUB_STEP.values()))


def verify_submitted(md_text: str) -> list[str]:
    """Every typed value against the text of the report ([] = all found on their lines)."""
    lines = md_text.split("\n")
    out = []
    for s in SUBS:
        if not 1 <= s.line <= len(lines):
            out.append(f"line {s.line}: beyond the end of the report ({len(lines)} lines)")
            continue
        ln = lines[s.line - 1]
        if s.label not in ln:
            out.append(f"line {s.line}: label {to_ascii(s.label)!r} not on the line")
        if s.text not in ln:
            out.append(f"line {s.line}: {to_ascii(s.text)!r} not on the line")
        if tuple(numbers(s.text)) != s.values:
            out.append(f"line {s.line}: typed values {s.values} differ from the text's {tuple(numbers(s.text))}")
    return out


_MISSING = object()


def dig(doc: Any, path: Sequence[Any], missing: list[str]) -> Any:
    cur = doc
    for k in path:
        if isinstance(cur, Mapping) and k in cur:
            cur = cur[k]
        elif isinstance(cur, list) and isinstance(k, int) and 0 <= k < len(cur):
            cur = cur[k]
        else:
            missing.append("/".join(str(x) for x in path))
            return None
    return cur


def num(x: Any) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if math.isfinite(float(x)) else None


class Row(NamedTuple):
    id: str
    section: str
    what: str
    unit: str                                          # K | count | % | fraction
    digits: int
    submitted: str | None                              # as printed in the report (None: not in the report)
    source: str                                        # where the submitted value stands
    new: Callable[[Any, list], float | None]


AGG = ("a1_restarts", "agg")
NT = ("pool_results", "nontest")
CLASSES_FIG = ("session_starts", "mid_session", "warm", "hot_coolant")
RULES4 = ("lsq", "cold", "run-steady", "free")


def _get(*path: Any, scale: float = 1.0) -> Callable[[Any, list], float | None]:
    def f(doc: Any, missing: list) -> float | None:
        v = num(dig(doc, path, missing))
        return None if v is None else v * scale
    return f


def _excess(pick: Callable[[list[float]], float]) -> Callable[[Any, list], float | None]:
    def f(doc: Any, missing: list) -> float | None:
        vals = []
        for w in RESTART_WINDOW_NAMES:
            a = num(dig(doc, AGG + ("all|mid_session|lsq", w, "mae_mean"), missing))
            b = num(dig(doc, AGG + ("all|mid_session|free", w, "mae_mean"), missing))
            if a is None or b is None:
                return None
            vals.append(a - b)
        return pick(vals)
    return f


def _over_models(path_of: Callable[[str, int], tuple], pick: Callable[[list[float]], float],
                 scale: float = 1.0) -> Callable[[Any, list], float | None]:
    def f(doc: Any, missing: list) -> float | None:
        vals = [num(dig(doc, path_of(fo, s), missing)) for fo in FOLDS for s in SEEDS]
        return None if any(v is None for v in vals) else pick(vals) * scale
    return f


def _gsat_path(k: int) -> Callable[[str, int], tuple]:
    return lambda fo, s: NT + ("g_sat", f"{fo}|{s}", "share_abs_gt_0p95", k)


def _bias_range(key: str, pick: Callable[[list[float]], float]) -> Callable[[Any, list], float | None]:
    def f(doc: Any, missing: list) -> float | None:
        vals = [num(dig(doc, NT + ("bias_share", fo, key, 0), missing)) for fo in FOLDS]
        return None if any(v is None for v in vals) else 100.0 * pick(vals)
    return f


def _copper_count(how: str) -> Callable[[Any, list], float | None]:
    def f(doc: Any, missing: list) -> float | None:
        n = 0
        for fo in FOLDS:
            for s in SEEDS:
                r = dig(doc, ("a3_residues", "per_model", f"{fo}|{s}", "pm_copper_residues"), missing)
                if not isinstance(r, list) or len(r) < 4 or any(num(x) is None for x in r):
                    return None
                if how == "total":
                    n += 1
                elif how == "four_fastest" and all(float(x) < 0 for x in r[:4]):
                    n += 1
                elif how == "any" and any(float(x) < 0 for x in r):
                    n += 1
        return float(n)
    return f


def _src(sub: Sub) -> str:
    return f"md line {sub.line}"


def compare_rows() -> list[Row]:
    rows: list[Row] = []
    a = "A. restart windows: the sentences"
    for c, ln_sub in (("session_starts", SUB_RESTART[("session_starts", "lsq")]),
                      ("mid_session", SUB_RESTART[("mid_session", "lsq")]),
                      ("hot_coolant", SUB_RESTART[("hot_coolant", "lsq")]), ("warm", SUB_WARM)):
        rows.append(Row(f"restarts.n.{c}", a, f"restarts, class {c} (n)", "count", 0, ln_sub.values[0],
                        _src(ln_sub) + (" (pair table)" if c == "warm" else ""), _get(*AGG, f"all|{c}|lsq", "n")))
    rows.append(Row("restarts.excess.low", a, "mid-session: lsq MAE minus free-run MAE, smallest of the four windows",
                    "K", 2, SUB_EXCESS.values[0], _src(SUB_EXCESS), _excess(min)))
    rows.append(Row("restarts.excess.high", a, "mid-session: lsq MAE minus free-run MAE, largest of the four windows",
                    "K", 2, SUB_EXCESS.values[1], _src(SUB_EXCESS), _excess(max)))
    for rule in ("lsq", "free"):
        sub = SUB_RESTART[("mid_session", rule)]
        for i, w in enumerate(RESTART_WINDOW_NAMES):
            rows.append(Row(f"restarts.mae.{rule}.{w}", a, f"mid-session, {rule}, MAE in {w}", "K", 2,
                            sub.values[1 + 3 * i], _src(sub), _get(*AGG, f"all|mid_session|{rule}", w, "mae_mean")))
    dec = ("a1_restarts", "decomposition_lsq_vs_free", "mid_session", "5-20 min")
    rows.append(Row("restarts.decomp.spine", a, "mid-session, 5-20 min: signed part of the linear (spine) part", "K",
                    2, SUB_DECOMP.values[0], _src(SUB_DECOMP), _get(*dec, "spine_part_signed")))
    rows.append(Row("restarts.decomp.correction", a, "mid-session, 5-20 min: signed part of the correction", "K", 2,
                    SUB_DECOMP.values[1], _src(SUB_DECOMP), _get(*dec, "cbar_part_signed")))
    b = "B. restart-window figure: median over restarts of the window maximum"
    for c in CLASSES_FIG:
        for rule in RULES4:
            sub = SUB_RESTART.get((c, rule))
            for i, w in enumerate(RESTART_WINDOW_NAMES):
                rows.append(Row(f"fig.{c}.{rule}.{w}", b, f"{c}, {rule}, {w}", "K", 2,
                                None if sub is None else sub.values[2 + 3 * i],
                                "not in the report" if sub is None else _src(sub),
                                _get(*AGG, f"all|{c}|{rule}", w, "maxabs_median")))
    cs = "C. residual analysis (fold models, non-test pool)"
    rows.append(Row("gap.full_mae", cs, "fold-C models, lsq, rotor MAE of the full model", "K", 2,
                    SUB_GAP.values[0], _src(SUB_GAP), _get(*NT, "gap", "C|oracle|pm|all", "full_mae", "fold_mean")))
    rows.append(Row("gap.lin_mae", cs, "fold-C models, lsq, rotor MAE of the linear Foster part", "K", 2,
                    SUB_GAP.values[4], _src(SUB_GAP), _get(*NT, "gap", "C|oracle|pm|all", "lin_mae", "fold_mean")))
    rows.append(Row("worst.same_sign", cs, "fold-C models, worst sample per session: correction kept the sign",
                    "count", 0, SUB_WORST.values[2], _src(SUB_WORST),
                    _get(*NT, "worst_decomposition", "C|raw", "n_same_sign")))
    rows.append(Row("worst.n", cs, "fold-C models, worst samples (session x seed)", "count", 0, SUB_WORST.values[3],
                    _src(SUB_WORST), _get(*NT, "worst_decomposition", "C|raw", "n")))
    for (fo, s), sub in SUB_GSAT.items():
        for k in (5, 6):
            rows.append(Row(f"gsat.{fo}.{s}.pole{k + 1}", cs, f"{fo} s{s}: samples with |g| > 0.95, pole {k + 1}", "%",
                            1, sub.values[1 + k], _src(sub), _get(*NT, "g_sat", f"{fo}|{s}", "share_abs_gt_0p95", k,
                                                                  scale=100.0)))
    for k in range(8):
        col = [float(SUB_GSAT[(fo, s)].values[1 + k]) for fo in FOLDS for s in SEEDS]
        src = f"from md lines {GSAT_ROWS[0][0]}-{GSAT_ROWS[-1][0]}"
        for nm, pick in (("min", min), ("max", max)):
            rows.append(Row(f"gsat.pole{k + 1}.{nm}", cs, f"pole {k + 1}, {nm} over the nine models of the share "
                            "with |g| > 0.95", "%", 1, f"{pick(col):.1f}", src,
                            _over_models(_gsat_path(k), pick, 100.0)))
    for nm, i, k, pick in (("pole6.low", 0, 5, min), ("pole6.high", 1, 5, max), ("pole7.low", 2, 6, min),
                           ("pole7.high", 3, 6, max)):
        rows.append(Row(f"gsat.range.{nm}", cs, f"pole {k + 1}, share with |g| > 0.95 over the nine models, "
                        f"{'lowest' if pick is min else 'highest'}", "%", 1, SUB_G231.values[i], _src(SUB_G231),
                        _over_models(_gsat_path(k), pick, 100.0)))

    def poles67(pick: Callable[[list[float]], float]) -> Callable[[Any, list], float | None]:
        def f(doc: Any, missing: list) -> float | None:
            v = [_over_models(_gsat_path(k), pick, 100.0)(doc, missing) for k in (5, 6)]
            return None if any(x is None for x in v) else pick(v)
        return f
    rows.append(Row("gsat.range.poles67.low", cs, "poles 6-7, share with |g| > 0.95, lowest over the nine models", "%",
                    1, SUB_G451.values[0], _src(SUB_G451), poles67(min)))
    rows.append(Row("gsat.range.poles67.high", cs, "poles 6-7, share with |g| > 0.95, highest over the nine models",
                    "%", 1, SUB_G451.values[1], _src(SUB_G451), poles67(max)))
    for fo in FOLDS:
        rows.append(Row(f"bias.{fo}.lsq", cs, f"{fo} models: per-session offset share of the pm MSE after the burn-in, "
                        "lsq (seed mean)", "fraction", 2, SUB_BIAS[fo].values[1], _src(SUB_BIAS[fo]),
                        _get(*NT, "bias_share", fo, "bias_share_of_mse_after_burn_in", 0)))
        rows.append(Row(f"bias.{fo}.cold", cs, f"{fo} models: the same under cold (seed mean)", "fraction", 2,
                        SUB_BIAS[fo].values[3], _src(SUB_BIAS[fo]),
                        _get(*NT, "bias_share", fo, "bias_share_of_mse_after_burn_in_cold", 0)))
    for nm, i, key, pick in (("lsq.low", 0, "bias_share_of_mse_after_burn_in", min),
                             ("lsq.high", 1, "bias_share_of_mse_after_burn_in", max),
                             ("cold.low", 2, "bias_share_of_mse_after_burn_in_cold", min),
                             ("cold.high", 3, "bias_share_of_mse_after_burn_in_cold", max)):
        rows.append(Row(f"bias.range.{nm}", cs, f"offset share over the three folds, {nm.replace('.', ', ')}", "%", 0,
                        SUB_BIAS292.values[i], _src(SUB_BIAS292), _bias_range(key, pick)))
    d = "D. residue statistics (parameters)"
    rows.append(Row("residues.cu_neg_four_fastest", d, "models with the copper-to-rotor residues negative on the four "
                    "fastest poles", "count", 0, SUB_CU221.values[0], _src(SUB_CU221), _copper_count("four_fastest")))
    rows.append(Row("residues.models", d, "models", "count", 0, SUB_CU221.values[1], _src(SUB_CU221),
                    _copper_count("total")))
    rows.append(Row("residues.cu_any_negative", d, "models with any negative copper-to-rotor residue", "count", 0, None,
                    "not in the report", _copper_count("any")))
    step = lambda fo, s: ("a3_residues", "per_model", f"{fo}|{s}", "pm_copper_step_min_k")  # noqa: E731
    rows.append(Row("residues.dip.least", d, "copper step response of the rotor, minimum, least deep of the nine", "K",
                    1, SUB_DIP222.values[0], _src(SUB_DIP222), _over_models(step, max)))
    rows.append(Row("residues.dip.deepest", d, "copper step response of the rotor, minimum, deepest of the nine", "K",
                    1, SUB_DIP222.values[1], _src(SUB_DIP222), _over_models(step, min)))
    for (fo, s), sub in SUB_STEP.items():
        rows.append(Row(f"residues.step_min.{fo}.{s}", d, f"{fo} s{s}: copper step response of the rotor, minimum",
                        "K", 2, sub.values[1], _src(sub), _get(*step(fo, s))))
    return rows


def fmt(x: float | None, digits: int, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    if digits == 0:
        v = int(round(x))
        return f"{v:+d}" if signed else f"{v}"
    if signed and abs(x) < 0.5 * 10.0 ** (-digits):
        x = 0.0
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def build_compare(doc: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    missing: list[str] = []
    out = []
    for r in compare_rows():
        new = r.new(doc, missing)
        sub = None if r.submitted is None else float(r.submitted)
        diff = None if new is None or sub is None else new - sub
        out.append({"id": r.id, "section": r.section, "what": r.what, "unit": r.unit, "source": r.source,
                    "submitted": r.submitted, "new": new, "new_printed": fmt(new, r.digits), "diff": diff,
                    "diff_printed": fmt(diff, r.digits, True) if diff is not None else "n/a"})
    return out, sorted(set(missing))


def compare_markdown(rec: Mapping[str, Any]) -> str:
    m = rec["new_meta"]
    out = [f"# Step 25 (plan {PLAN}): the residual analysis, submitted beside the headline form", "",
           f"Written {rec['time']} by `scripts/25_headline_residuals.py compare`. Submitted: the values printed in "
           f"`{rec['report']['path']}` (sha256 {rec['report']['sha256']}), each verified on its line before the "
           f"comparison. New: `{rec['new']['path']}` (sha256 {rec['new']['sha256']}), made {m.get('finished')} on "
           f"machine `{m.get('machine')}` ({m.get('platform')}), torch {m.get('torch')}, {m.get('torch_threads')} "
           f"threads, commit {m.get('git_head')}. Difference = new minus submitted. {MACHINE_NOTE}", ""]
    for sec in dict.fromkeys(r["section"] for r in rec["rows"]):
        out += [f"## {sec}", "", "| item | unit | source | submitted | new | difference |", "|---|---|---|---|---|---|"]
        for r in (x for x in rec["rows"] if x["section"] == sec):
            out.append(f"| {r['what']} | {r['unit']} | {r['source']} | {r['submitted'] or 'n/a'} | "
                       f"{r['new_printed']} | {r['diff_printed']} |")
        out.append("")
    return to_ascii("\n".join(out))


def cmd_compare(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    stage_line("compare", "start")
    rc = _compare(args)
    stage_line("compare", f"end (exit {rc})")
    return rc


def _compare(args: argparse.Namespace) -> int:
    md_p = _abs(args.report) if args.report else SUBMITTED_MD
    new_p = _abs(args.new) if args.new else out_json()
    problems: list[str] = []
    try:
        md_text = md_p.read_text(encoding="utf-8")
    except OSError as e:
        _refuse("compare", [f"the report {rel(md_p)} cannot be read: {e!r}"])
        return 2
    problems += [f"typed submitted value: {p}" for p in verify_submitted(md_text)]
    if problems:
        _refuse("compare", problems)
        return 2
    try:
        doc = json.loads(new_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        _refuse("compare", [f"the new record {rel(new_p)} cannot be read: {e!r}"])
        return 2
    if not isinstance(doc, Mapping):
        _refuse("compare", [f"the new record {rel(new_p)} is not a JSON object"])
        return 2
    rows, missing = build_compare(doc)
    if missing:
        _refuse("compare", [f"missing key in the new record: {k}" for k in missing])
        return 2
    rec = {"plan": PLAN, "stage": "compare", "time": stamp(), "machine_note": MACHINE_NOTE,
           "difference": "new minus submitted (submitted as printed in the report)",
           "report": {"path": rel(md_p), "sha256": sha256_file(md_p)},
           "new": {"path": rel(new_p), "sha256": sha256_file(new_p)},
           "new_meta": doc.get("meta", {}) if isinstance(doc.get("meta"), Mapping) else {}, "rows": rows}
    atomic_write_text(compare_path("json"), json.dumps(rec, indent=1) + "\n")
    atomic_write_text(compare_path("md"), compare_markdown(rec).rstrip("\n") + "\n")
    log(f"[compare] {len(rows)} rows -> {rel(compare_path('json'))}, {rel(compare_path('md'))}")
    return 0


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="the fourteen checkpoints through the script's loader (no session opened)")
    sub.add_parser("run", help="the analysis on the non-test pool (refused when an output exists)")
    c = sub.add_parser("compare", help="the paper's numbers, submitted beside new")
    c.add_argument("--new", default=None, help="the new record (default reports/step25_headline_residuals.json)")
    c.add_argument("--report", default=None, help="the submitted report (default reports/step15_residuals.md)")
    args = ap.parse_args(argv)
    return {"check": cmd_check, "run": cmd_run, "compare": cmd_compare}[args.cmd](args, argv)


if __name__ == "__main__":
    sys.exit(main())
