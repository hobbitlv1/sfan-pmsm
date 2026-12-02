#!/usr/bin/env python
"""Step 24: the validation value of a returned identification computed again on this machine.

    python -I -B scripts/24_recheck_val.py --run NAME [--run NAME ...] [--runs-root P] [--reports-dir P]
                                         [--processed-rwth P] [--processed-pb P] [--device {cpu,cuda}]
                                         [--threads N] [--chunk N] [--tolerance 0.01] [--out P]

The identifications of ``scripts/24_lptn_ekf.py`` (the runner, stage ``identify``) are fitted on a remote server and
their run folders are copied to this machine. For each named run this tool computes the validation rotor MSE of the
selected epoch again, from the returned weights (``params.pt``), and compares it with the value the run recorded
(``best_val_rotor_mse`` of ``run.json``). The two must agree within the tolerance (relative, default 1 %). The check
guards the transfer of the weights and the scoring arithmetic. It does not guard the fit.

1. OPTIONS
==========

``--run NAME`` (repeatable, at least one): a run name ``lptn__<model>__<fold>__s<seed>`` of the runner's own run sets
(``matrix_runs("rwth")``, ``matrix_runs("pb-dev")``, ``matrix_runs("pb-folds")``). the specification names
``lptn__rw2__cv0__s0``, ``lptn__rw3__cv0__s0`` and ``lptn__pb4__pb-dev__s0`` after stage A and ``lptn__pb4__C__s0``
after stage C.

``--runs-root``, ``--reports-dir``, ``--processed-rwth``, ``--processed-pb``: as in the runner (its ``paths_of``,
defaults ``reports/runs/step24``, ``reports``, ``data/processed/rwth`` and the ``processed_dir`` of
``configs/data.yaml``). A relative path is taken from the current folder, as the runner takes it.

``--device``, ``--threads``: through the runner's ``setup_torch`` (default cpu, threads as the runner: 2 on cpu, 1 on
cuda). ``--chunk``: validation sessions per forward pass, as ``--chunk`` of the runner's ``identify`` (default 0 = one
batch). It changes the order of the summation only.

``--tolerance``: the relative tolerance, default 0.01. ``--out``: the record, default
``<reports>/step24_recheck_val.json`` (a relative path is taken from the current folder).

2. WHAT IS USED OF THE RUNNER
=============================

The runner is loaded as a module (its ``main`` is not run) and only its own functions are called: ``paths_of`` (the
locations), ``matrix_runs`` and ``run_name`` (the run sets), ``dataset_of``, ``roles_of`` (the roles of the run's fold,
from ``splits.json`` of the processed cache, checked by the runner against the specification), ``load_model`` (it refuses a
missing folder, a smoke run, an unfinished or failed run and a run without ``params.pt``; its reason is reported),
``loader_for("identify", dataset, fold, paths)`` (the profile loader with the guard, one per run),
``load_session``, ``setup_torch`` and ``device_record``. From ``thermal.models.lptn``: ``make_batches`` and
``rotor_sse``. No function of the runner or of the network module is replaced.

3. THE VALUE
============

Exactly as ``lptn.fit`` computes it for a validated epoch (its inner ``val_mse``): the validation sessions of the run's
fold (``roles["val"]``, each session whole, as ``identify`` loads them) are batched by ``make_batches``, and the value
is the pooled open-loop rotor squared error under the measured start, summed over the batches (``rotor_sse``, under
``torch.no_grad``), divided by the number of real validation samples (the sum of the batch masks). The network is
the one of ``params.pt`` (the selected epoch's weights). Only the validation sessions are loaded: never a training
session and nothing else. The ids the loader really read (``cache.accessed``) are recorded and must equal the fold's
validation ids, else the check of that run fails.

The relative difference is ``|recomputed - recorded| / recorded``. A run is ``within`` when it is at most the
tolerance, else ``OUTSIDE`` (a non-finite recomputed value is OUTSIDE). A run that cannot be checked (a refusal of
``load_model``, a ``run.json`` that names another run or another validation set or holds no positive finite
``best_val_rotor_mse``, a load or computation error) is a FAILED CHECK with its reason. It never stops the other runs.
For each run one line is printed: the name, the recorded value, the recomputed value, the relative difference and
``within`` or ``OUTSIDE`` the tolerance (or ``FAILED CHECK`` and the reason). Of the run's record only
``best_val_rotor_mse`` and ``best_epoch`` are printed or copied: no other recorded loss.

4. REFUSALS (exit 2: nothing loaded, nothing written, every reason printed)
===========================================================================

No ``--run``. A name that does not parse as ``lptn__<model>__<fold>__s<seed>`` or that is not in the run sets. Any
name of the fold ``paper``: the specification forbids opening a run of that fold for this check (the retry rule
decides from the cross-validation runs only). A name given twice. An existing ``--out`` (the record is never
replaced). A tolerance that is not a positive finite number, ``--threads`` under 1, ``--chunk`` under 0. These are
judged before anything is read. Then, still before any profile or weight is loaded: the roles of every named run's
fold (``roles_of``, which reads ``splits.json``) and ``setup_torch`` (``--device cuda`` without a card); a failure of
either refuses the same way.

5. THE RECORD AND THE EXIT CODE
===============================

``--out`` (JSON, ASCII, created exclusively: a temporary file, then a hard link that cannot replace a file): plan
"70.27 item 7", the time, the tolerance, the command, the runner's device record, the chunk, the runs root and the two
processed caches, the runner's path and SHA-256, the network module's path and SHA-256, this tool's SHA-256, the git
head when available, and per run: name, model, fold, seed, dataset, run folder, the recorded ``best_val_rotor_mse``
and ``best_epoch``, the recomputed value, the relative difference, the validation ids of the fold, the ids loaded, the
number of validation samples, the SHA-256 of ``params.pt`` and of ``run.json``, the outcome (``within``, ``OUTSIDE``
or ``failed``) and the reason. A summary: the counts and whether every run is within the tolerance. The record is
written in every case after the refusals. Exit 0 only when every named run is within the tolerance, else 1.

Paths in the record and in the printed lines (the runs root, the two processed caches, each run folder, the record
itself) are written relative to the repository root, with forward slashes, when they lie inside it, and as they are
otherwise (``rel``). Texts that can quote a path (the reason of a failed check, which may come from an exception of the
runner's loaders, the reasons of a refusal and the command) have the repository root's absolute prefix removed, in
its three spellings: single backslashes, forward slashes and doubled backslashes (a Windows path inside a repr, as an
exception text quotes it) (``scrub``), so that a path inside the repository reads relative to it (the bare root
reads ``.``).
A record committed from a checkout under a home folder does not carry that folder's name.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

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
    sys.modules[name] = mod                        # the runner's dataclasses resolve their module by name
    spec.loader.exec_module(mod)
    return mod


S24_FILE = "24_lptn_ekf.py"
S24 = _load_script("step24_recheck_val_s24", S24_FILE)
LPTN_FILE = REPO / "src" / "thermal" / "models" / "lptn.py"

# ----------------------------------------------------------------------------------------------
# names
# ----------------------------------------------------------------------------------------------
PLAN = "70.27 item 7"
STEM = "step24_recheck_val"
DEFAULT_TOLERANCE = 0.01
RUN_SETS: tuple[str, ...] = ("rwth", "pb-dev", "pb-folds")
PAPER = "paper"
NAME_RE = re.compile(r"^lptn__([A-Za-z0-9]+)__([A-Za-z0-9_-]+)__s([0-9]+)$")
PAPER_REASON = ("is a run of the RWTH fold paper: plan 70.27 item 7 forbids opening a run of that fold for this check "
                "(the retry rule decides from the cross-validation runs only)")
RULE = "|recomputed - recorded| / recorded <= tolerance (relative)"
VALUE = ("lptn.fit's val_mse: sum over make_batches(validation sessions of the fold, chunk) of rotor_sse(network, "
         "batch, 'measured') under torch.no_grad, divided by the number of real validation samples; network = "
         "params.pt")
OUTCOMES: tuple[str, ...] = ("within", "OUTSIDE", "failed")
NOTE = ("The check guards the transfer of the weights and the scoring arithmetic, not the fit (plan 70.27 items 7 "
        "and 8). Only best_val_rotor_mse and best_epoch are taken from run.json.")


# ----------------------------------------------------------------------------------------------
# small helpers: text, files, hashes
# ----------------------------------------------------------------------------------------------
class OutExists(RuntimeError):
    """The record exists: it is never replaced."""


def log(msg: str) -> None:
    print(msg, flush=True)


def to_ascii(s: Any) -> str:
    """``s`` with any non-ASCII character written as ``\\uXXXX``."""
    return "".join(c if ord(c) < 128 else f"\\u{ord(c):04x}" for c in str(s))


def rel(p: Path | str) -> str:
    """``p`` relative to the repository root when it lies inside it (forward slashes)."""
    try:
        return Path(p).resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return Path(p).as_posix()


def repo_roots() -> tuple[str, ...]:
    """The repository root as strings: as found and resolved, native and with forward slashes."""
    return (str(REPO), str(REPO.resolve()), REPO.as_posix(), REPO.resolve().as_posix())


def root_spellings(roots: Iterable[str]) -> list[tuple[str, tuple[str, ...]]]:
    """(spelling, the separators that may follow it) for each root string, the longest spelling first. Three
    spellings: single backslashes, forward slashes, and every backslash doubled (a Windows path inside a repr, as an
    exception text quotes it: ``'C:\\\\Users\\\\...'``, followed by a doubled backslash). Longer separators first."""
    out: dict[str, set[str]] = {}
    for root in roots:
        r = str(root).rstrip("/\\")
        if not r:
            continue
        back = r.replace("/", "\\")
        for spelling, seps in ((back, ("\\", "/")), (r.replace("\\", "/"), ("/", "\\")),
                               (back.replace("\\", "\\\\"), ("\\\\", "/"))):
            out.setdefault(spelling, set()).update(seps)
    return [(sp, tuple(sorted(seps, key=len, reverse=True)))
            for sp, seps in sorted(out.items(), key=lambda kv: len(kv[0]), reverse=True)]


def scrub(text: Any, roots: Iterable[str] | None = None) -> str:
    """``text`` with the repository root's absolute prefix removed in each of its spellings (``root_spellings`` of
    ``roots``, default ``repo_roots()``), so that a path inside the repository reads relative to it (what remains keeps
    its own separators); the bare root (not followed by a name character) reads ``.``."""
    s = str(text)
    spellings = root_spellings(repo_roots() if roots is None else roots)
    for sp, seps in spellings:
        for sep in seps:
            s = s.replace(sp + sep, "")
    for sp, _seps in spellings:
        s = re.sub(re.escape(sp) + r"(?![A-Za-z0-9_.-])", ".", s)
    return s


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def finite(x: Any) -> float | None:
    """A number as float, None for None, a bool, a non-number or a non-finite value."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if math.isfinite(float(x)) else None


def json_text(doc: Any) -> str:
    text = json.dumps(doc, indent=1, allow_nan=False) + "\n"
    if not text.isascii():
        raise ValueError("the record is not ASCII")
    return text


def _write_tmp(path: Path, text: str) -> Path:
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="ascii", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    return tmp


def create_exclusive(path: Path, text: str) -> None:
    """A file that never replaces an existing one: temporary file, then a hard link to ``path`` (fails when it exists),
    then the temporary name removed."""
    if path.exists():
        raise OutExists(f"{rel(path)} exists")
    if not text.isascii():
        raise ValueError(f"{path.name}: the text is not ASCII")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _write_tmp(path, text)
    try:
        os.link(tmp, path)
    except FileExistsError:
        tmp.unlink()
        raise OutExists(f"{rel(path)} exists") from None
    except OSError:
        if path.exists():
            tmp.unlink()
            raise OutExists(f"{rel(path)} exists") from None
        os.replace(tmp, path)                     # a file system without hard links
        return
    tmp.unlink()


def _refuse(problems: Sequence[str]) -> None:
    log(f"[recheck] REFUSED ({len(problems)} problem(s); nothing was loaded and nothing was written):")
    for p in problems:
        log(f"  - {to_ascii(scrub(p))}")


# ----------------------------------------------------------------------------------------------
# names and refusals
# ----------------------------------------------------------------------------------------------
def run_table() -> dict[str, tuple[str, str, int]]:
    """{run name: (model, fold, seed)} of the runner's run sets."""
    out: dict[str, tuple[str, str, int]] = {}
    for which in RUN_SETS:
        for m, f, s in S24.matrix_runs(which):
            out[S24.run_name(m, f, s)] = (m, f, int(s))
    return out


def name_problems(names: Sequence[str]) -> tuple[list[tuple[str, str, str, int]], list[str]]:
    """((name, model, fold, seed) of the accepted names in the order given, the reasons of the refused ones)."""
    if not names:
        return [], ["no --run: name at least one run (plan 70.27 item 7 names lptn__rw2__cv0__s0, lptn__rw3__cv0__s0, "
                    "lptn__pb4__pb-dev__s0 and lptn__pb4__C__s0)"]
    table = run_table()
    runs: list[tuple[str, str, str, int]] = []
    problems = [f"{n!r} is named {k} times (each run is checked once)" for n, k in Counter(names).items() if k > 1]
    for name in dict.fromkeys(names):
        m = NAME_RE.match(name)
        if m is None:
            problems.append(f"{name!r} does not parse as lptn__<model>__<fold>__s<seed>")
        elif m.group(2) == PAPER:
            problems.append(f"{name!r} {PAPER_REASON}")
        elif name not in table:
            problems.append(f"{name!r} is not a run of the runner's run sets (matrix_runs {', '.join(RUN_SETS)})")
        else:
            runs.append((name, *table[name]))
    return runs, problems


def option_problems(a: argparse.Namespace) -> list[str]:
    out = []
    if finite(a.tolerance) is None or a.tolerance <= 0:
        out.append(f"--tolerance {a.tolerance!r}: a positive finite number is needed")
    if a.threads is not None and a.threads < 1:
        out.append(f"--threads {a.threads}: at least 1")
    if a.chunk < 0:
        out.append(f"--chunk {a.chunk}: 0 (one batch) or more")
    return out


def path_namespace(a: argparse.Namespace) -> argparse.Namespace:
    """The options the runner's ``paths_of`` reads (no SFAN root is used by this tool)."""
    return argparse.Namespace(runs_root=a.runs_root, reports_dir=a.reports_dir, processed_rwth=a.processed_rwth,
                              processed_pb=a.processed_pb, sfan_root=None)


def out_path(a: argparse.Namespace, paths: Any) -> Path:
    return Path(a.out).resolve() if a.out else paths.reports / f"{STEM}.json"


# ----------------------------------------------------------------------------------------------
# one run
# ----------------------------------------------------------------------------------------------
def blank_row(name: str, model: str, fold: str, seed: int, run_dir: Path, val_ids: Sequence[int]) -> dict[str, Any]:
    return {"name": name, "model": model, "fold": fold, "seed": int(seed), "dataset": S24.dataset_of(model),
            "run_dir": rel(run_dir), "recorded_best_val_rotor_mse": None, "recorded_best_epoch": None,
            "recomputed_val_rotor_mse": None, "relative_difference": None, "val_ids": [int(p) for p in val_ids],
            "ids_loaded": [], "n_val_samples": None, "params_sha256": None, "run_json_sha256": None,
            "outcome": "failed", "reason": None}


def failed(row: dict[str, Any], reason: str) -> dict[str, Any]:
    row.update(outcome="failed", reason=to_ascii(scrub(reason)))
    return row


def identity_problems(rj: Any, row: Mapping[str, Any]) -> list[str]:
    """Whether ``run.json`` is the record of this run and of the fold's validation set (names and ids only)."""
    if not isinstance(rj, Mapping):
        return [f"run.json is a {type(rj).__name__}, not an object"]
    want = {"run": row["name"], "model": row["model"], "fold": row["fold"], "seed": row["seed"],
            "val_ids": list(row["val_ids"])}
    return [f"run.json {k} {rj.get(k)!r} (expected {v!r})" for k, v in want.items() if rj.get(k) != v]


def check_run(paths: Any, name: str, model: str, fold: str, seed: int, val_ids: Sequence[int], device, chunk: int,
              tolerance: float) -> dict[str, Any]:
    """The check of one run (never raises an ``Exception``: a run that cannot be checked is a failed row)."""
    import torch

    from thermal.models import lptn

    d = paths.run_dir(model, fold, seed)
    row = blank_row(name, model, fold, seed, d, val_ids)
    if d.name != name:
        return failed(row, f"the runner's run folder {d.name!r} does not carry the name")
    try:
        net = S24.load_model(paths, model, fold, seed, device)
    except Exception as e:
        # the runner's refusal (missing, smoke run, not finished, a failed status, no params.pt) or weights that do
        # not load (a damaged file, the parameters of another network)
        return failed(row, f"the runner's load_model raised {type(e).__name__}: {e}")
    try:
        row["params_sha256"] = sha256_file(d / S24.PARAMS)
        row["run_json_sha256"] = sha256_file(d / "run.json")
        rj = S24.jload(d / "run.json")
    except Exception as e:                        # a missing or unreadable run.json (or params.pt gone since)
        return failed(row, f"run.json or {S24.PARAMS} cannot be read: {type(e).__name__}: {e}")
    bad = identity_problems(rj, row)
    if bad:
        return failed(row, "; ".join(bad))
    rec_val, rec_epoch = rj.get("best_val_rotor_mse"), rj.get("best_epoch")
    row["recorded_best_val_rotor_mse"] = finite(rec_val)
    row["recorded_best_epoch"] = rec_epoch if isinstance(rec_epoch, int) and not isinstance(rec_epoch, bool) else None
    if row["recorded_best_val_rotor_mse"] is None or row["recorded_best_val_rotor_mse"] <= 0:
        return failed(row, f"run.json best_val_rotor_mse {rec_val!r} is not a positive finite number")
    if row["recorded_best_epoch"] is None:
        return failed(row, f"run.json best_epoch {rec_epoch!r} is not an integer")
    cache = None
    try:
        cache = S24.loader_for("identify", row["dataset"], fold, paths)
        sessions = [S24.load_session(cache, p) for p in row["val_ids"]]
    except Exception as e:                        # the guard, a profile not in the cache, a cache of other columns
        row["ids_loaded"] = [int(p) for p in (cache.accessed if cache is not None else [])]
        return failed(row, f"the validation sessions cannot be loaded: {type(e).__name__}: {e}")
    row["ids_loaded"] = [int(p) for p in cache.accessed]
    if row["ids_loaded"] != row["val_ids"]:
        return failed(row, f"the ids loaded {row['ids_loaded']} differ from the fold's validation ids {row['val_ids']}")
    try:
        # lptn.fit, val_mse: sum(float(rotor_sse(model, b)[0]) for b in val) / n_val, n_val = sum of the masks
        vb = lptn.make_batches(sessions, chunk, device=device)
        n_val = sum(float(b.mask.sum()) for b in vb)
        with torch.no_grad():
            value = sum(float(lptn.rotor_sse(net, b)[0]) for b in vb) / n_val
    except Exception as e:                        # an error of the computation (memory of a card, a shape)
        return failed(row, f"the computation raised {type(e).__name__}: {e}")
    row["n_val_samples"] = int(n_val)
    row["recomputed_val_rotor_mse"] = finite(value)
    recorded = row["recorded_best_val_rotor_mse"]
    rd = abs(value - recorded) / recorded if math.isfinite(value) else math.nan
    row["relative_difference"] = finite(rd)
    if math.isfinite(rd) and rd <= tolerance:
        row.update(outcome="within", reason=None)
    else:
        row.update(outcome="OUTSIDE", reason=None if math.isfinite(rd) else f"the recomputed value is {value!r}")
    return row


def run_line(row: Mapping[str, Any], tolerance: float) -> str:
    if row["outcome"] == "failed":
        return f"{row['name']}: FAILED CHECK: {row['reason']}"
    rd = row["relative_difference"]
    new = row["recomputed_val_rotor_mse"]
    return (f"{row['name']}: recorded {row['recorded_best_val_rotor_mse']:.12g} (epoch {row['recorded_best_epoch']}), "
            f"recomputed {'non-finite' if new is None else format(new, '.12g')}, relative difference "
            f"{'n/a' if rd is None else format(rd, '.3e')}: {row['outcome']} the tolerance {tolerance:g}"
            + (f" ({row['reason']})" if row["reason"] else ""))


def summary_of(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = {o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES}
    return {"n_runs": len(rows), "n_within": n["within"], "n_outside": n["OUTSIDE"], "n_failed": n["failed"],
            "all_within_tolerance": bool(rows) and n["within"] == len(rows)}


# ----------------------------------------------------------------------------------------------
# command line
# ----------------------------------------------------------------------------------------------
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", action="append", default=None, metavar="NAME",
                    help="a run name lptn__<model>__<fold>__s<seed> of the runner's run sets (repeatable)")
    ap.add_argument("--runs-root", default=None, help="default reports/runs/step24 (the runner's)")
    ap.add_argument("--reports-dir", default=None, help="default reports")
    ap.add_argument("--processed-rwth", default=None, help="default data/processed/rwth")
    ap.add_argument("--processed-pb", default=None, help="default the processed_dir of configs/data.yaml")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=None, help="default 2 on cpu, 1 on cuda (the runner's)")
    ap.add_argument("--chunk", type=int, default=0, help="validation sessions per forward pass (0 = one batch)")
    ap.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE, help="relative, default 0.01")
    ap.add_argument("--out", default=None, help="default <reports>/step24_recheck_val.json (never replaced)")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = parser().parse_args(argv)
    paths = S24.paths_of(path_namespace(a))
    out = out_path(a, paths)
    runs, problems = name_problems(list(a.run or []))
    problems += option_problems(a)
    if out.exists():
        problems.append(f"the record {rel(out)} exists: it is never replaced (name another --out)")
    if problems:
        _refuse(problems)
        return 2
    roles: dict[str, tuple[int, ...]] = {}
    for name, model, fold, _seed in runs:
        try:
            roles[name] = tuple(int(p) for p in S24.roles_of(paths, model, fold)["val"])
        except Exception as e:                    # splits.json missing or refused by the runner's checks
            problems.append(f"{name}: the roles of fold {fold} cannot be read: {type(e).__name__}: {e}")
    if problems:
        _refuse(problems)
        return 2
    threads = S24.threads_of(a)
    try:
        dev = S24.setup_torch(a.device, threads)
    except SystemExit as e:                       # --device cuda without a card
        _refuse([f"setup_torch: {e}"])
        return 2
    runner_file = Path(S24.__file__).resolve()
    head = {"plan": PLAN, "time": S24.now(), "tolerance": float(a.tolerance), "rule": RULE, "value": VALUE,
            "note": NOTE, "command": to_ascii(scrub("scripts/24_recheck_val.py " + " ".join(
                argv if argv is not None else sys.argv[1:]))),
            "device_record": S24.device_record(a.device, threads), "chunk": int(a.chunk),
            "runs_root": rel(paths.runs_root), "processed": {"rwth": rel(paths.processed_rwth),
                                                             "pb": rel(paths.processed_pb)},
            "runner": rel(runner_file), "runner_sha256": sha256_file(runner_file),
            "network_module": rel(LPTN_FILE), "network_module_sha256": sha256_file(LPTN_FILE),
            "tool": rel(Path(__file__).resolve()), "tool_sha256": sha256_file(Path(__file__).resolve()),
            "git_head": S24.git_head()}
    log(f"[recheck] {len(runs)} run(s) under {rel(paths.runs_root)}, device {a.device}, {threads} thread(s), tolerance "
        f"{a.tolerance:g}")
    rows = []
    for name, model, fold, seed in runs:
        row = check_run(paths, name, model, fold, seed, roles[name], dev, int(a.chunk), float(a.tolerance))
        rows.append(row)
        log(to_ascii(run_line(row, float(a.tolerance))))
    summary = summary_of(rows)
    rec = {**head, "runs": rows, "summary": summary}
    try:
        create_exclusive(out, json_text(rec))
    except OutExists as e:
        log(f"[recheck] the record was NOT written: {to_ascii(scrub(e))} (it is never replaced)")
        return 1
    log(f"[recheck] {'all within the tolerance' if summary['all_within_tolerance'] else 'NOT all within the tolerance'}"
        f": {summary['n_within']} within, {summary['n_outside']} OUTSIDE, {summary['n_failed']} failed check(s); "
        f"record {rel(out)}")
    return 0 if summary["all_within_tolerance"] else 1


if __name__ == "__main__":
    sys.exit(main())
