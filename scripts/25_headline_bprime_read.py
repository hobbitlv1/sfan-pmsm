#!/usr/bin/env python
"""Step 25: the one read of fold B' of the headline form ``v3d-rpos`` (run set
``reports/runs_minep800``, seeds 0-2) under the declared start (f0-rest, folder tag ``oracle-f0rest``).

    python -I -B scripts/25_headline_bprime_read.py plan  [--manifest M]   # names, existence, checksums, numbers
    python -I -B scripts/25_headline_bprime_read.py check --manifest M     # everything before the read (exit 1)
    python -I -B scripts/25_headline_bprime_read.py write --manifest M     # check, then the ladder's own writer
    python -I -B scripts/25_headline_bprime_read.py read  --manifest M     # check, marker, the read (once)

Options of every stage: ``--runs-root`` (default ``reports/runs_minep800``), ``--f0-dir`` (default
``<runs-root>/_step11_f0``, the ladder's layout), ``--reports-dir`` (default ``reports``: the read marker, the
record and the ladder's JSON), ``--plan-file`` (default the study specification),
``--ladder-json`` (default ``<reports-dir>/step17_size_ladder.json``). The manifest is a JSON file written outside
this tool from the other machine's files::

    {"f0_sha256": {"1": "<SHA-256 of f0.pt>", "2": "..."}, "model_md5": {"0": "<MD5 of model.pt>", "1": "...", "2": "..."}}

1. HOW THE SUBMITTED FOLD-B' NUMBERS WERE COMPUTED
==================================================

The submitted f0-rest cells of fold B' (Table ``tab:sota``, block B', and Table ``tab:rules``) belong to the old
headline ``v3d-v1`` (runs ``reports/runs/sfan__v3d-v1__B_prime__oracle__dg-slew1__s{0,1,2}``). They come from the
single gate read ``scripts/15_f0_rest.py test-read`` (``cmd_test_read``), record ``reports/step15_f0_rest_test.json``
(``folds.B_prime.oracle-f0rest`` and ``window``), tables T1 and T5 of ``reports/step15_f0_rest.md``.

(a) Predictions and evaluation folders. ``15_f0_rest.test_folders``: per seed ``11_start_rule.load_run`` (the model
from ``model.pt`` by ``sfan_runner._load_base``, the fold data by ``load_fold_data``), the inputs
``sfan_runner.prepare_with_sensors(data.raw[pid], pid, physical_scaling_stats())`` of every held-out session, the
initializer ``<primary>__dense5-sp-rest/f0.pt`` (``15_f0_rest._load_f0``) and the predictions
``thermal.models.sfan_init.predict_f0(model, f0, inputs)``: the f0 network once at t = 0 of each session, then one
free run over the whole session. Written by ``11_start_rule.write_eval_run(primary, spec, data, "oracle-f0rest",
...)`` -> ``thermal.eval.evaluate.write_run(..., decimate_splits=sfan_runner.FOLD_DECIMATE["B_prime"])``, i.e.
``{"test": 8}`` -> ``evaluate.evaluate_predictions`` -> ``metrics.json["splits"]``.

(b) Decimation to 0.25 Hz. In ``evaluate_predictions`` the split ``test@0.25Hz`` scores, per test session,
``thermal.eval.metrics.decimate_mean(y, 8)`` against ``decimate_mean(yhat, 8)``: non-overlapping 8-sample block
means (block i = 2-Hz samples 8i ... 8i+7, an incomplete last block dropped). Only label and prediction are
averaged; the model runs on its 2-Hz inputs.

(c) Per session and target. ``metrics.multi_target_metrics`` -> ``metrics.profile_metrics``: ``mse`` = mean of e^2,
``linf`` = max |e| on the raw labels (no median filter, no spike mask). ``metrics.mean_over_targets`` gives the row
``mean4`` (per session, the mean over the four targets).

(d) Pooling over the sessions. ``metrics.aggregate`` per split and target: ``pooled.mse`` = sum_p n_p mse_p /
sum_p n_p (n_p = samples of session p at 2 Hz, blocks at 0.25 Hz); ``metrics.linf.max`` = the max over sessions.

(e) The cells. ``15_f0_rest.test_collect`` -> ``11_start_rule.run_row(fold, tag, seed, split)`` ->
``thermal.eval.ensemble.headline_row(metrics["splits"], split)``: rotor MSE ``pooled_mse`` =
``splits[split]["pm"]["pooled"]["mse"]`` and rotor worst case ``linf_max`` = ``splits[split]["pm"]["metrics"]
["linf"]["max"]`` (``eval.report.headline``); four targets by ``ensemble.four_target``: ``t4_pooled_mse`` =
``splits[split]["mean4"]["pooled"]["mse"]`` (every target has the same n, so this is the sum of squared errors over
sessions, samples and the four targets divided by 4 N) and ``t4_linf_max`` = the max over the four targets of
``splits[split][t]["metrics"]["linf"]["max"]``. Every worst case of fold B' is this RAW L-inf, never the robust one.
Seed statistics: ``11_start_rule.ms`` = numpy mean and numpy std with ddof 0 (population form, division by three).
So: ``tab:sota`` B' "MSE" (0.810 +- 0.019) and "worst case" (4.69 +- 0.25) = ``t4_pooled_mse`` and ``t4_linf_max``
of ``test@0.25Hz``; the B' cells of the four-target block of ``tab:rules`` are the same two numbers; the B' cells
of the rotor block of ``tab:rules`` (0.74 +- 0.08 / 4.28 +- 0.17) = ``pooled_mse`` and ``linf_max`` of ``test``
(2 Hz). The submitted paper prints no four-target 2-Hz value of fold B' under f0-rest (the record holds it:
``t4_pooled_mse`` / ``t4_linf_max`` of ``test``); the specification adds it.

(f) The window-protocol row (f0-rest column "0.798 +- 0.045 / 7.12 +- 0.26 (re-initialized in every window by
f0-rest)", lsq column "0.756 +- 0.018 / 4.69 +- 0.25 (free run scored on the windows)"). ``15_f0_rest.test_window``:
per seed ``09_pfndm_protocol.load_run(primary)`` (model and the inputs of the test sessions 65 and 72; that module's
``RUNS`` is ``reports/runs``), the same initializer, ``fns = {"f0rest": lambda phi0, tc0, ta0, y0: f0(model, phi0,
tc0, ta0, y0)}``, and per session ``11_start_rule.window_session(mod, model, inp, fns, 1, 512)``: window starts
``09.pfndm_window_starts`` (pfNDM's ``arr2seq`` + ``loader``: 16 context blocks, 128 scored blocks, stride 1 block;
65: 4868 windows, 72: 1769), labels ``09.decimate_mean(inp.y, 8)``. Row ``free``: ``09.continuous_run``, ONE free
run from the lsq start at t = 0 (``init="oracle-lsq"``) over the whole session, block-averaged and scored on the
window blocks. Row ``f0rest``: for each window with first scored block j the f0 network is evaluated inside the
window, on the 2-Hz inputs of step 8j (phi, coolant, ambient) and y0 = the block mean of the four measured
temperatures of block j - 1; then 1024 steps at 2 Hz (``model.forward_profiles``), block means
(``09.block_means``), errors (``09.errors_from_blocks``). Per seed ``09.pooled_metrics`` over both sessions
(``mse_4t`` = squared errors over windows x 128 horizons x 4 targets / (W x 128 x 4); ``linf_4t`` = max |e| over
windows, horizons and targets, raw block means); seeds ``09.mean_std`` (numpy, ddof 0). The ``free`` row of the
submitted table is the free run from the lsq start, not from f0-rest (the paper: "The free run from the f0-rest
start was not scored on the windows").

(g) Verdict words: the rules of the metrics section and of the caption of ``tab:sota``, written out
(``verdict`` below).

Every number of the submitted B' f0-rest cells was traced to the functions above; none came from code that could
not be found.

2. WHAT THIS TOOL DOES (the same functions, for the headline runs)
==================================================================

``plan`` lists the three runs, initializers and evaluation folders with their status (existence only; the
primaries' ``done.json`` is read), the checksums of the manifest and the fixed list of numbers. Nothing is loaded.

``check`` verifies, with no metric file opened: (a) the plan file holds a line that starts with ``### 71.13
Addendum`` (the authors' two scope decisions are recorded); (b) every primary is finished and holds ``model.pt``,
``config.yaml``, ``metrics.json`` and ``preds.npz`` (existence), every initializer folder holds ``f0.pt``,
``f0_info.json`` and ``log.csv``, and its ``f0_info.json`` passes ``17_f0_rest_ladder.check_f0_record`` for its run;
(c) ``f0.pt`` of seeds 1 and 2 has the manifest's SHA-256 and ``model.pt`` of each primary the manifest's MD5;
(d) no read marker and no record exist; (e) every evaluation folder that exists is complete and its ``config.yaml``
and ``f0_info.json`` pass ``size_ladder.check_folder_spec`` / ``check_f0_info`` and ``check_f0_record``, its
``f0.pt`` and ``f0_info.json`` are byte copies of the initializer folder's, its ``model.pt`` has the manifest's MD5
(an absent evaluation folder is reported, not a failure: the write stage makes it). Exit 1 with the list of what
failed.

``write`` runs ``check``, then ``17_f0_rest_ladder.write_one`` for every evaluation folder that does not exist (an
existing one is never overwritten): the frozen model under the declared start on every held-out session, the lsq
path reproduced on the non-test sessions, the folder written by ``11_start_rule.write_eval_run`` with the run root
set to ``--runs-root``. Prints folder names and the lsq reproduction deltas only.

``read`` runs ``check``, requires the three evaluation folders complete, writes the read marker
``<reports-dir>/step25_headline_bprime.read.json`` (temporary file, then a hard link that cannot replace an existing
file), and only then opens the first ``metrics.json``. It computes the fixed list ``NUMBERS`` per seed and as
mean +- sd over the three seeds, the verdicts, the window protocol, and the cross-check of seeds 1 and 2
against the size ladder's record, writes ``<reports-dir>/step25_headline_bprime.{json,md}`` (temporary file, then
rename) and prints the Markdown. Exit 3 when the cross-check finds a MISMATCH (after the record is written: the read
counts as made), 0 otherwise.

Marker rule: the read is made once. ``check`` (and so ``write`` and ``read``) fails as soon as a marker exists,
whether the read it marks finished (record present) or stopped after the marker (no record: reported as an
unfinished read). An unfinished read is never resumed or repeated by this tool; what follows is the authors'
decision. ``read`` runs every check before it writes its marker, so it never meets its own marker.

Nothing here trains, re-seeds or writes an evaluation folder after a marker exists. Torch threads: 2 (the ladder's).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Mapping, Sequence  # noqa: E402

import torch  # noqa: E402

from thermal.data.load import REPO_ROOT  # noqa: E402
from thermal.eval import size_ladder as SL  # noqa: E402
from thermal.eval.ensemble import headline_row  # noqa: E402
from thermal.eval.report import markdown_table  # noqa: E402
from thermal.models.sfan_init import F0Init  # noqa: E402
from thermal.train.logging import _jsonable  # noqa: E402


def _load_script(name: str, filename: str):
    """A numbered script of this repository as a module (its ``main`` is not run)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


#: ``scripts/17_f0_rest_ladder.py`` (names, record check, status, the writer) and, through it,
#: ``scripts/11_start_rule.py`` (``window_session``, ``ms``, ``load_pfndm_module``).
L17 = _load_script("step17_f0_rest_ladder", "17_f0_rest_ladder.py")
S11 = L17._load_step11()
_PF: list[Any] = []


def pfndm():
    """``scripts/09_pfndm_protocol.py`` as loaded by ``11_start_rule.load_pfndm_module`` (once per process)."""
    if not _PF:
        _PF.append(S11.load_pfndm_module())
    return _PF[0]


# ----------------------------------------------------------------------------------------------
# constants
# ----------------------------------------------------------------------------------------------
FOLD = "B_prime"
SEEDS: tuple[int, ...] = (0, 1, 2)
VARIANT = "v3d-rpos"
RUNG = "default"
TAG = L17.TAG                                         # "oracle-f0rest"
TEST_IDS: tuple[int, ...] = (65, 72)
SPLIT_2HZ, SPLIT_025HZ = "test", "test@0.25Hz"
THREADS = L17.THREADS                                 # 2, as every f0-rest evaluation of the record
WINDOW_STRIDE, WINDOW_BATCH = 1, 512                  # the submitted window read (15_f0_rest.test_window)
DEFAULT_RUNS_ROOT = REPO_ROOT / "reports" / "runs_minep800"
DEFAULT_REPORTS = REPO_ROOT / "reports"
PLAN_FILE = REPO_ROOT / "docs" / "PLAN_rotor_temperature_stm32n6.md"
PLAN_HEADING = "### 71.13 Addendum"
MARKER_NAME = "step25_headline_bprime.read.json"
OUT_STEM = "step25_headline_bprime"
LADDER_JSON_NAME = "step17_size_ladder.json"
PRIMARY_FILES: tuple[str, ...] = ("model.pt", "config.yaml", "metrics.json", "preds.npz")   # the ladder's phase 0
EVAL_FILES: tuple[str, ...] = tuple(L17.OUT_FILES) + ("model.pt",)

#: The fixed list of numbers of the read: (key, source, field, text, decimals printed). Sources: a split of the
#: evaluation folder's metrics.json (fields of ``ensemble.headline_row``) or a row of the window protocol (fields of
#: ``09_pfndm_protocol.pooled_metrics``). Decimals as the submitted tables print them.
NUMBERS: tuple[tuple[str, str, str, str, int], ...] = (
    ("t4_mse_025hz", SPLIT_025HZ, "t4_pooled_mse", "four-target MSE at 0.25 Hz [K^2] (the published metric)", 3),
    ("t4_linf_025hz", SPLIT_025HZ, "t4_linf_max", "four-target worst case at 0.25 Hz [K]", 2),
    ("pm_mse_2hz", SPLIT_2HZ, "pooled_mse", "rotor MSE at 2 Hz [K^2]", 2),
    ("pm_linf_2hz", SPLIT_2HZ, "linf_max", "rotor worst case at 2 Hz [K]", 2),
    ("t4_mse_2hz", SPLIT_2HZ, "t4_pooled_mse", "four-target MSE at 2 Hz [K^2]", 3),
    ("t4_linf_2hz", SPLIT_2HZ, "t4_linf_max", "four-target worst case at 2 Hz [K]", 2),
    ("win_f0rest_mse_4t", "window:f0rest", "mse_4t",
     "window protocol, re-initialized in every window by f0-rest: four-target MSE [K^2]", 3),
    ("win_f0rest_linf_4t", "window:f0rest", "linf_4t",
     "window protocol, re-initialized in every window by f0-rest: four-target worst case [K]", 2),
    ("win_free_mse_4t", "window:free", "mse_4t",
     "window protocol, free run from the lsq start at t = 0 scored on the same windows: four-target MSE [K^2]", 3),
    ("win_free_linf_4t", "window:free", "linf_4t",
     "window protocol, free run from the lsq start at t = 0 scored on the same windows: four-target worst case [K]",
     2),
)
NUMBER_BY_KEY: dict[str, tuple[str, str, str, str, int]] = {n[0]: n for n in NUMBERS}

#: Comparators ("the published model with the lowest value in that row"): P as printed and the spread
#: p the source prints for it.
PFNDM_MSE_K2 = 0.903                  # pfNDM, four-target MSE at 0.25 Hz (five seeds)
PFNDM_MSE_SPREAD_K2 = 0.13
COMPLEXNDM_LINF_K = 5.63              # complexNDM, worst case at 0.25 Hz
COMPLEXNDM_LINF_SPREAD_K = 0.63
PFNDM_WINDOW = (0.903, 6.59)          # pfNDM in its own window protocol (MSE, L-inf): shown, never judged
#: (cell, key of NUMBERS, comparator name, P, p)
VERDICT_CELLS: tuple[tuple[str, str, str, float, float], ...] = (
    ("MSE (four targets, 0.25 Hz)", "t4_mse_025hz", "pfNDM", PFNDM_MSE_K2, PFNDM_MSE_SPREAD_K2),
    ("worst case (four targets, 0.25 Hz)", "t4_linf_025hz", "complexNDM", COMPLEXNDM_LINF_K, COMPLEXNDM_LINF_SPREAD_K),
)
WINDOW_CELL = "window protocol"

#: Cross-check (seeds 1 and 2 are bit-identical runs with byte-identical initializers):
#: (key of NUMBERS, field of the ladder's per-seed rows, decimals the ladder's Markdown prints:
#: ``size_ladder.render_ladder`` prints the 4-target MSE with 3 decimals and the other three with 2).
CROSS_SEEDS: tuple[int, ...] = (1, 2)
CROSS_KEYS: tuple[tuple[str, str, int], ...] = (("pm_mse_2hz", "pooled_mse", 2), ("pm_linf_2hz", "linf_max", 2),
                                               ("t4_mse_2hz", "t4_pooled_mse", 3), ("t4_linf_2hz", "t4_linf_max", 2))
MATCH, MISMATCH, NOT_AVAILABLE = "MATCH", "MISMATCH", "not available"
EXIT_MISMATCH = 3

MANIFEST_SEEDS: dict[str, tuple[str, ...]] = {"f0_sha256": ("1", "2"), "model_md5": ("0", "1", "2")}
MANIFEST_HEX_LEN: dict[str, int] = {"f0_sha256": 64, "model_md5": 32}
_HEX = set("0123456789abcdef")


class MarkerExists(RuntimeError):
    """The read marker exists: the read was made (or started) and is never made again."""


def log(msg: str) -> None:
    print(msg, flush=True)


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def rel(p: Path | str) -> str:
    """``p`` relative to the repository root when it lies inside it (no absolute path in the records)."""
    try:
        return Path(p).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


# ----------------------------------------------------------------------------------------------
# paths, runs, manifest, checksums
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Paths:
    runs_root: Path
    f0_dir: Path
    reports_dir: Path
    plan_file: Path
    ladder_json: Path

    @property
    def marker(self) -> Path:
        return self.reports_dir / MARKER_NAME

    @property
    def out_json(self) -> Path:
        return self.reports_dir / f"{OUT_STEM}.json"

    @property
    def out_md(self) -> Path:
        return self.reports_dir / f"{OUT_STEM}.md"


def paths_of(args: argparse.Namespace) -> Paths:
    runs = Path(args.runs_root)
    reports = Path(args.reports_dir)
    return Paths(runs, Path(args.f0_dir) if args.f0_dir else runs / L17.F0_SUBDIR, reports, Path(args.plan_file),
                 Path(args.ladder_json) if args.ladder_json else reports / LADDER_JSON_NAME)


def expected_names(seed: int) -> dict[str, str]:
    primary = f"sfan__{VARIANT}__{FOLD}__oracle__dg-slew1__s{int(seed)}"
    return {"primary": primary, "f0": f"{primary}__{L17.REST}",
            "out": f"sfan__{VARIANT}__{FOLD}__{TAG}__dg-slew1__s{int(seed)}"}


def run_items() -> list[dict[str, Any]]:
    """The three ladder items (reference rung, fold B', seeds 0-2) of ``17_f0_rest_ladder.ladder_items``, their
    names checked against the names written out here."""
    items = [it for it in L17.ladder_items(folds=(FOLD,), seeds=SEEDS) if it["rung"] == RUNG]
    if [it["seed"] for it in items] != list(SEEDS):
        raise AssertionError(f"ladder items of the {RUNG} rung on {FOLD}: seeds {[it['seed'] for it in items]}")
    for it in items:
        want = expected_names(it["seed"])
        got = {k: it[k] for k in want}
        if got != want or it["variant"] != VARIANT or it["n_f0"] != SL.RUNG_BY_NAME[RUNG].f0_params:
            raise AssertionError(f"ladder item {got} (expected {want}, variant {VARIANT})")
    return items


def file_digest(path: Path | str, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path | str) -> dict[str, dict[int, str]]:
    """{"f0_sha256": {1: hex, 2: hex}, "model_md5": {0: hex, 1: hex, 2: hex}} (lower case). ``ValueError`` naming
    every problem: other top-level keys, other seeds, values that are not hex digests of the right length."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"manifest {path}: cannot be read as JSON ({e})") from None
    bad: list[str] = []
    if not isinstance(doc, dict):
        raise ValueError(f"manifest {path}: not a JSON object")
    if set(doc) != set(MANIFEST_SEEDS):
        bad.append(f"keys {sorted(doc)} (expected {sorted(MANIFEST_SEEDS)})")
    out: dict[str, dict[int, str]] = {}
    for key, seeds in MANIFEST_SEEDS.items():
        entry = doc.get(key)
        if not isinstance(entry, dict) or sorted(entry) != sorted(seeds):
            bad.append(f"{key}: seeds {sorted(entry) if isinstance(entry, dict) else entry!r} (expected {list(seeds)})")
            continue
        out[key] = {}
        for s, v in entry.items():
            h = v.lower() if isinstance(v, str) else ""
            if len(h) != MANIFEST_HEX_LEN[key] or not set(h) <= _HEX:
                bad.append(f"{key}[{s}] {v!r} is not a {MANIFEST_HEX_LEN[key]}-digit hex digest")
            else:
                out[key][int(s)] = h
    if bad:
        raise ValueError(f"manifest {path}: " + "; ".join(bad))
    return out


def plan_heading_present(plan_file: Path | str) -> bool:
    """True when a line of the plan file starts with ``PLAN_HEADING``."""
    text = Path(plan_file).read_text(encoding="utf-8")
    return any(line.startswith(PLAN_HEADING) for line in text.splitlines())


# ----------------------------------------------------------------------------------------------
# check
# ----------------------------------------------------------------------------------------------
def marker_problems(P: Paths) -> list[str]:
    """(d): a marker (finished or unfinished read) or a record without a marker."""
    out = []
    if P.marker.exists():
        state = ("finished: its record exists" if P.out_json.exists() else
                 "UNFINISHED: no record; the read stopped after its marker and is never resumed or repeated")
        out.append(f"(d) the read marker {rel(P.marker)} exists: the read was made ({state})")
    for p in (P.out_json, P.out_md):
        if p.exists() and not P.marker.exists():
            out.append(f"(d) {rel(p)} exists without a read marker")
    return out


def eval_folder_problems(P: Paths, it: Mapping[str, Any], manifest: Mapping[str, Mapping[int, str]] | None
                         ) -> list[str]:
    """(e) of one evaluation folder that exists: complete, spec and initializer records, byte copies, model MD5.
    Opens config.yaml and f0_info.json only."""
    d = P.runs_root / it["out"]
    seed = int(it["seed"])
    missing = [f for f in EVAL_FILES if not (d / f).exists()]
    if missing:
        return [f"(e) {it['out']}: {', '.join(missing)} missing (incomplete)"]
    out = []
    rung = SL.RUNG_BY_NAME[RUNG]
    for fn in (lambda: SL.check_folder_spec(d, rung, FOLD, seed), lambda: SL.check_f0_info(d, rung, FOLD, seed),
               lambda: L17.check_f0_record(json.loads((d / "f0_info.json").read_text(encoding="utf-8")), it)):
        try:
            fn()
        except (AssertionError, OSError, ValueError, KeyError, TypeError) as e:
            out.append(f"(e) {it['out']}: {e}")
    f0d = P.f0_dir / it["f0"]
    for f in ("f0.pt", "f0_info.json"):
        if (f0d / f).exists() and file_digest(d / f, "sha256") != file_digest(f0d / f, "sha256"):
            out.append(f"(e) {it['out']}/{f} is not a byte copy of {it['f0']}/{f}")
    if manifest is not None:
        got = file_digest(d / "model.pt", "md5")
        if got != manifest["model_md5"][seed]:
            out.append(f"(e) {it['out']}/model.pt MD5 {got} (manifest {manifest['model_md5'][seed]})")
    return out


def run_check(P: Paths, manifest: Mapping[str, Mapping[int, str]] | None, manifest_error: str | None = None,
              log_: Callable[[str], None] = log) -> list[str]:
    """(a) to (e) of the module docstring; returns every problem (empty = pass). No metric file is opened."""
    problems: list[str] = []
    if manifest_error:
        problems.append(f"(c) {manifest_error}")
    try:
        ok = plan_heading_present(P.plan_file)
    except OSError as e:
        ok = False
        problems.append(f"(a) plan file {rel(P.plan_file)}: {e}")
    else:
        if not ok:
            problems.append(f"(a) {rel(P.plan_file)} has no line starting with {PLAN_HEADING!r}: the authors' two "
                            "scope decisions are not recorded, the read must not start")
    log_(f"[check] (a) plan heading {PLAN_HEADING!r}: {'present' if ok else 'ABSENT'}")
    items = run_items()
    for it in items:
        seed = int(it["seed"])
        st = L17.status(P.runs_root, P.f0_dir, it)
        log_(f"[check] seed {seed}: run {it['primary']} {st['oracle']}, initializer {it['f0']} {st['f0']}, "
             f"evaluation folder {it['out']} {st['oracle-f0rest']}")
        prim, f0d = P.runs_root / it["primary"], P.f0_dir / it["f0"]
        if st["oracle"] != "done":
            problems.append(f"(b) {it['primary']}: not finished ({st['oracle']}) under {rel(P.runs_root)}")
        problems += [f"(b) {it['primary']}/{f} missing" for f in PRIMARY_FILES if not (prim / f).exists()]
        problems += [f"(b) {it['f0']}/{f} missing" for f in L17.F0_FILES if not (f0d / f).exists()]
        if (f0d / "f0_info.json").exists():
            try:
                L17.check_f0_record(json.loads((f0d / "f0_info.json").read_text(encoding="utf-8")), it)
            except (AssertionError, OSError, ValueError, KeyError, TypeError) as e:
                problems.append(f"(b) {e}")
        if manifest is not None:
            if (prim / "model.pt").exists():
                got = file_digest(prim / "model.pt", "md5")
                if got != manifest["model_md5"][seed]:
                    problems.append(f"(c) {it['primary']}/model.pt MD5 {got} (manifest {manifest['model_md5'][seed]})")
            if seed in manifest["f0_sha256"] and (f0d / "f0.pt").exists():
                got = file_digest(f0d / "f0.pt", "sha256")
                if got != manifest["f0_sha256"][seed]:
                    problems.append(f"(c) {it['f0']}/f0.pt SHA-256 {got} (manifest {manifest['f0_sha256'][seed]})")
        elif not manifest_error:
            problems.append("(c) no manifest given (--manifest)")
        if st["oracle-f0rest"] != "absent":
            problems += eval_folder_problems(P, it, manifest)
    problems += marker_problems(P)
    return list(dict.fromkeys(problems))


def _manifest_of(args: argparse.Namespace) -> tuple[dict[str, dict[int, str]] | None, str | None]:
    if not getattr(args, "manifest", None):
        return None, None
    try:
        return load_manifest(args.manifest), None
    except ValueError as e:
        return None, str(e)


def _report_problems(stage: str, problems: Sequence[str]) -> None:
    log(f"[{stage}] REFUSED, {len(problems)} problem(s):")
    for p in problems:
        log(f"  - {p}")


# ----------------------------------------------------------------------------------------------
# the verdict rule
# ----------------------------------------------------------------------------------------------
def verdict(m: Any, s: Any, P: Any, p: Any = None, window: bool = False) -> dict[str, Any]:
    """The verdict word of one cell against a published number literally:

    "on the unrounded seed mean m and seed standard deviation s of this work (population form, three seeds), against
    the published number P as printed, with margin = P - m (positive: lower error here) and p the spread the source
    prints for P, where it prints one:
    1. The window protocol of B': "none", before any margin is computed and whatever its numbers.
    2. |margin| <= s: "tie". This has precedence over the two rules below, also when the margin lies inside p as well.
    3. margin > s: "point" if p exists and margin <= p (lower as a point estimate inside the published spread, not
       claimed). Otherwise "lower".
    4. margin < -s: "higher", and the text says whether it lies inside p."

    s is this work's seed sd only (71.5 names no other spread for these cells; the larger-sd rule of two seed sds is
    the rule against the retrained baselines). ``window=True`` returns "none" without touching m, s, P or p. A
    non-finite m, s, P or p gives "n/a" (no rule of 71.5 applies). Returns {label, margin, s, P, p,
    inside_published_spread} (the last: |margin| <= p, None without p; for "higher" it is the fact the text states).
    """
    if window:
        return {"label": "none", "margin": None, "s": None, "P": None, "p": None, "inside_published_spread": None}
    vals = [m, s, P] + ([] if p is None else [p])
    if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vals):
        return {"label": "n/a", "margin": None, "s": s, "P": P, "p": p, "inside_published_spread": None}
    margin = float(P) - float(m)
    s = float(s)
    if abs(margin) <= s:
        label = "tie"
    elif margin > s:
        label = "point" if p is not None and margin <= float(p) else "lower"
    else:
        label = "higher"
    inside = None if p is None else bool(abs(margin) <= float(p))
    return {"label": label, "margin": margin, "s": s, "P": float(P), "p": None if p is None else float(p),
            "inside_published_spread": inside}


# ----------------------------------------------------------------------------------------------
# numbers, seed statistics, cross-check
# ----------------------------------------------------------------------------------------------
def load_metrics(path: Path) -> dict[str, Any]:
    """The one function that opens a metrics.json of an evaluation folder (only after the read marker exists)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def folder_numbers(rows: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """The folder keys of ``NUMBERS`` from ``{split: ensemble.headline_row(splits, split)}``."""
    return {k: float(rows[src][field]) for k, src, field, _, _ in NUMBERS if not src.startswith("window")}


def window_numbers(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    """The window keys of ``NUMBERS`` from the rows of one seed ({row: {'pooled': 09.pooled_metrics}})."""
    return {k: float(rows[src.split(":", 1)[1]]["pooled"][field]) for k, src, field, _, _ in NUMBERS
            if src.startswith("window")}


def seed_summary(per_seed: Mapping[int, Mapping[str, float]]) -> dict[str, dict[str, Any]]:
    """{key: {'values', 'mean', 'sd'}} over the seeds (ascending) for every key of ``NUMBERS``: the folder numbers
    by ``11_start_rule.ms`` and the window numbers by ``09_pfndm_protocol.mean_std``, the functions of the submitted
    rows (numpy mean and std, ddof 0)."""
    out = {}
    for key, src, _, _, _ in NUMBERS:
        v = [float(per_seed[s][key]) for s in sorted(per_seed)]
        mean, sd = pfndm().mean_std(v) if src.startswith("window") else S11.ms(v)
        out[key] = {"values": v, "mean": float(mean), "sd": float(sd)}
    return out


def ladder_reference(ladder_json: Path) -> tuple[dict[int, dict[str, Any]] | None, str]:
    """Per-seed f0-rest rows of the reference rung on B' in the ladder's record, or (None, why)."""
    if not Path(ladder_json).exists():
        return None, f"{rel(ladder_json)} absent"
    try:
        doc = json.loads(Path(ladder_json).read_text(encoding="utf-8"))
        rows = doc["folds"][FOLD]["rungs"][RUNG]["per_seed"][SL.TAGS[TAG]]
        return {int(r["seed"]): dict(r) for r in rows}, rel(ladder_json)
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f"{rel(ladder_json)} holds no per-seed f0-rest rows of the {RUNG} rung on {FOLD} ({e!r})"


def cross_check(new: Mapping[int, Mapping[str, float]], ladder: Mapping[int, Mapping[str, Any]] | None,
                source: str = "") -> dict[str, Any]:
    """Seeds 1 and 2 against the ladder's per-seed values: a value matches when |new - ladder| <= half a
    unit of the last decimal the ladder prints for it. Status MATCH, MISMATCH (any row) or 'not available' (no
    ladder record, or a seed missing in it)."""
    if ladder is None or any(s not in ladder for s in CROSS_SEEDS):
        return {"status": NOT_AVAILABLE, "source": source, "rows": []}
    rows = []
    for s in CROSS_SEEDS:
        for key, field, nd in CROSS_KEYS:
            old, got = float(ladder[s][field]), float(new[s][key])
            tol = 0.5 * 10.0 ** (-nd)
            diff = abs(got - old)
            ok = bool(math.isfinite(diff) and diff <= tol)
            rows.append({"seed": s, "key": key, "ladder_field": field, "ladder_run": ladder[s].get("run"),
                         "ladder": old, "new": got, "abs_diff": diff, "decimals": nd, "tolerance": tol,
                         "ladder_printed": f"{old:.{nd}f}", "new_printed": f"{got:.{nd}f}",
                         "result": MATCH if ok else MISMATCH})
    status = MATCH if all(r["result"] == MATCH for r in rows) else MISMATCH
    return {"status": status, "source": source, "rows": rows}


def verdicts_of(summary: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = [{"cell": cell, "key": key, "comparator": name, **verdict(summary[key]["mean"], summary[key]["sd"], P, p)}
           for cell, key, name, P, p in VERDICT_CELLS]
    out.append({"cell": WINDOW_CELL, "key": None, "comparator": "pfNDM (its own window protocol)",
                **verdict(None, None, None, window=True)})
    return out


# ----------------------------------------------------------------------------------------------
# the window protocol (the code path of the submitted row, 15_f0_rest.test_window)
# ----------------------------------------------------------------------------------------------
def window_seed(P: Paths, it: Mapping[str, Any], log_: Callable[[str], None] = log) -> dict[str, Any]:
    """One seed: ``09.load_run`` with that module's run root set to ``--runs-root`` for this call, the initializer of
    the run (checked against its record), ``11_start_rule.window_session`` per test session with the rows ``free``
    (lsq at t = 0, one free run) and ``f0rest`` (f0 inside every window), ``09.pooled_metrics`` per seed and per
    session."""
    mod = pfndm()
    saved = mod.RUNS
    mod.RUNS = Path(P.runs_root)
    try:
        model, spec, inputs = mod.load_run(it["primary"])
    finally:
        mod.RUNS = saved
    L17.check_spec(spec, None, it)
    if sorted(inputs) != sorted(TEST_IDS):
        raise AssertionError(f"{it['primary']}: window sessions {sorted(inputs)} (expected {list(TEST_IDS)})")
    f0d = P.f0_dir / it["f0"]
    info = json.loads((f0d / "f0_info.json").read_text(encoding="utf-8"))
    L17.check_f0_record(info, it)
    f0 = F0Init.load(f0d / "f0.pt", model)
    if f0.cfg.to_dict() != info["f0_config"] or f0.n_params != it["n_f0"]:
        raise AssertionError(f"{it['f0']}: f0.pt ({f0.n_params} params) differs from its f0_info.json")
    fns = {"f0rest": lambda p, tc, ta, y0: f0(model, p, tc, ta, y0)}
    errs: dict[str, dict[int, Any]] = {r: {} for r in ("free", *fns)}
    n_win: dict[str, int] = {}
    t = time.perf_counter()
    for pid, inp in inputs.items():
        res = S11.window_session(mod, model, inp, fns, WINDOW_STRIDE, WINDOW_BATCH)
        n_win[str(pid)] = int(res["n_windows"])
        for r, e in res["errors"].items():
            errs[r][pid] = e
    rows = {r: {"pooled": mod.pooled_metrics(e), "sessions": {str(q): mod.pooled_metrics({q: x})
                                                             for q, x in e.items()}} for r, e in errs.items()}
    log_(f"[read] window protocol, seed {it['seed']}: windows " + ", ".join(f"{k}: {v}" for k, v in n_win.items())
         + f" ({time.perf_counter() - t:.0f} s)")
    return {"run": it["primary"], "seed": int(it["seed"]), "rows": rows, "n_windows": n_win}


# ----------------------------------------------------------------------------------------------
# atomic files
# ----------------------------------------------------------------------------------------------
def _write_tmp(path: Path, text: str) -> Path:
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    return tmp


def atomic_write_text(path: Path, text: str) -> None:
    """Temporary file in the same folder, then rename over ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(_write_tmp(path, text), path)


def create_marker(path: Path, doc: Mapping[str, Any]) -> None:
    """The read marker, atomically and never over an existing one: temporary file, then a hard link to ``path``
    (fails when ``path`` exists), then the temporary name removed. ``MarkerExists`` when a marker exists. Where the
    file system has no hard links: existence check, then rename."""
    if path.exists():
        raise MarkerExists(f"{rel(path)} exists: the read is made once")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _write_tmp(path, json.dumps(_jsonable(doc), indent=1) + "\n")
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


# ----------------------------------------------------------------------------------------------
# the read
# ----------------------------------------------------------------------------------------------
def checksums(P: Paths, items: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, str]]:
    """Per seed: MD5 of the run's model.pt, SHA-256 of the initializer's f0.pt, and the same of the copies in the
    evaluation folder."""
    out = {}
    for it in items:
        d, f0d, e = P.runs_root / it["primary"], P.f0_dir / it["f0"], P.runs_root / it["out"]
        out[str(it["seed"])] = {"model_md5": file_digest(d / "model.pt", "md5"),
                                "f0_sha256": file_digest(f0d / "f0.pt", "sha256"),
                                "eval_model_md5": file_digest(e / "model.pt", "md5"),
                                "eval_f0_sha256": file_digest(e / "f0.pt", "sha256")}
    return out


def read_folders(P: Paths, items: Sequence[Mapping[str, Any]]) -> dict[int, dict[str, Any]]:
    """Per seed: the evaluation folder's metrics.json (``load_metrics``), its metadata and test sessions checked by the
    ladder's read checks (``size_ladder._check_metrics_meta``, ``_check_test_sessions`` on both splits), the full
    ``ensemble.headline_row`` of ``test`` and ``test@0.25Hz`` and the folder numbers of ``NUMBERS``."""
    rung = SL.RUNG_BY_NAME[RUNG]
    out = {}
    for it in items:
        name, seed = it["out"], int(it["seed"])
        m = load_metrics(P.runs_root / name / "metrics.json")
        meta = SL._check_metrics_meta(m, name, rung, FOLD, seed, TAG)
        splits = m.get("splits") or {}
        for sp in (SPLIT_2HZ, SPLIT_025HZ):
            if sp not in splits:
                raise AssertionError(f"{name}: metrics.json has no split {sp!r}")
            SL._check_test_sessions({"test": splits[sp]}, f"{name} ({sp})", TEST_IDS)
        rows = {sp: headline_row(splits, sp) for sp in (SPLIT_2HZ, SPLIT_025HZ)}
        out[seed] = {"run": name, "meta": meta, "headline": rows, "numbers": folder_numbers(rows)}
    return out


def build_record(P: Paths, items: Sequence[Mapping[str, Any]], folders: Mapping[int, Mapping[str, Any]],
                 windows: Mapping[int, Mapping[str, Any]], marker: Mapping[str, Any]) -> dict[str, Any]:
    per_seed = {s: {**folders[s]["numbers"], **window_numbers(windows[s]["rows"])} for s in folders}
    summary = seed_summary(per_seed)
    ladder, source = ladder_reference(P.ladder_json)
    cc = cross_check(per_seed, ladder, source)
    win_summary = {r: {m: pfndm().mean_std([windows[s]["rows"][r]["pooled"][m] for s in sorted(windows)])
                       for m in pfndm().METRICS} for r in windows[min(windows)]["rows"]}
    return {
        "plan": "71.4 and 71.5 (fold B' of the headline form under the declared start, the one read); 71.13",
        "time": stamp(), "host": marker["host"], "command": marker["command"], "marker": rel(P.marker),
        "marker_time": marker["time"], "runs_root": rel(P.runs_root), "f0_dir": rel(P.f0_dir),
        "fold": FOLD, "test_sessions": list(TEST_IDS), "seeds": list(SEEDS),
        "runs": [{"seed": int(it["seed"]), "primary": it["primary"], "initializer": it["f0"],
                  "evaluation_folder": it["out"]} for it in items],
        "checksums": marker["checksums"], "manifest": marker["manifest"],
        "numbers": [{"key": k, "source": src, "field": f, "text": t, "decimals": nd} for k, src, f, t, nd in NUMBERS],
        "per_seed": {str(s): per_seed[s] for s in sorted(per_seed)},
        "summary": summary, "seed_statistics": "mean and sd over the three seeds, numpy, ddof 0 (population form)",
        "verdicts": verdicts_of(summary),
        "cross_check": cc,
        "folders": {str(s): {"run": folders[s]["run"], "meta": folders[s]["meta"], "headline": folders[s]["headline"]}
                    for s in sorted(folders)},
        "window": {"per_seed": {str(s): windows[s] for s in sorted(windows)}, "summary_mean_sd": win_summary,
                   "stride_blocks": WINDOW_STRIDE, "batch": WINDOW_BATCH, "pfndm": list(PFNDM_WINDOW)},
    }


def _f(x: Any, nd: int) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    return "-" if not math.isfinite(v) else f"{v:.{nd}f}"


def render_md(rec: Mapping[str, Any]) -> str:
    """The Markdown of a read record (numbers only from the record)."""
    S, ps = rec["summary"], rec["per_seed"]
    seeds = [str(s) for s in rec["seeds"]]
    L = ["# Step 25 (plan 71.4, 71.5): fold B' of the headline form under the declared start (f0-rest)", "",
         f"Read once, {rec['time']}, on host `{rec['host']}`, by `scripts/25_headline_bprime_read.py read`; the read "
         f"marker `{rec['marker']}` was written ({rec['marker_time']}) before the first metric file was opened. "
         f"Runs `sfan__v3d-rpos__B_prime__oracle__dg-slew1__s{{0,1,2}}` in `{rec['runs_root']}`, initializers "
         f"`<run>__dense5-sp-rest` in `{rec['f0_dir']}`, evaluation folders "
         "`sfan__v3d-rpos__B_prime__oracle-f0rest__dg-slew1__s{0,1,2}`. Test sessions 65 and 72. Mean +- sd over "
         "the three seeds, population form (ddof 0).", "", "## 1. The numbers", ""]
    body = [[t] + [_f(ps[s][k], nd) for s in seeds] + [f"{_f(S[k]['mean'], nd)} +- {_f(S[k]['sd'], nd)}"]
            for k, _, _, t, nd in NUMBERS]
    L += [markdown_table(["number"] + [f"seed {s}" for s in seeds] + ["mean +- sd"], body, "l" + "r" * 4), ""]
    L += ["## 2. Verdicts against the published models (plan 71.5)", ""]
    body = []
    for v in rec["verdicts"]:
        if v["key"] is None:
            f, w = NUMBER_BY_KEY["win_f0rest_mse_4t"], NUMBER_BY_KEY["win_f0rest_linf_4t"]
            mine = (f"{_f(S[f[0]]['mean'], f[4])} +- {_f(S[f[0]]['sd'], f[4])} / "
                    f"{_f(S[w[0]]['mean'], w[4])} +- {_f(S[w[0]]['sd'], w[4])}")
            body.append([v["cell"], mine, f"{v['comparator']} {PFNDM_WINDOW[0]} / {PFNDM_WINDOW[1]}", "-",
                         f"**{v['label']}**"])
            continue
        nd = NUMBER_BY_KEY[v["key"]][4]
        P_, p_ = next((c[3], c[4]) for c in VERDICT_CELLS if c[1] == v["key"])
        body.append([v["cell"], f"{_f(S[v['key']]['mean'], nd)} +- {_f(S[v['key']]['sd'], nd)}",
                     f"{v['comparator']} {P_} (+- {p_})", _f(v["margin"], nd + 1) if v["margin"] is not None else "-",
                     f"**{v['label']}**" + ("" if v["label"] != "higher" else
                                             (" (inside the published spread)" if v["inside_published_spread"]
                                              else " (outside the published spread)"))])
    L += [markdown_table(["cell", "this work, m +- s", "published P (spread p)", "margin P - m", "verdict"], body,
                         "llllr"), "",
          "Rule (plan 71.5), on the unrounded m and s and P as printed, margin = P - m: the window protocol is "
          "\"none\" before any margin is computed; |margin| <= s is \"tie\" (precedence over the rules below); "
          "margin > s is \"point\" if margin <= p, else \"lower\"; margin < -s is \"higher\".", ""]
    cc = rec["cross_check"]
    L += ["## 3. Cross-check: seeds 1 and 2 against the size ladder's reference rung (2 Hz, plan 71.4)", "",
          f"Status: **{cc['status']}** (source: {cc['source'] or '-'}). A value matches when it lies within half a unit "
          "of the last decimal the ladder prints for it.", ""]
    if cc["rows"]:
        body = [[r["seed"], NUMBER_BY_KEY[r["key"]][3], r["ladder_printed"], r["new_printed"], f"{r['abs_diff']:.2e}",
                 f"{r['tolerance']:g}", r["result"]] for r in cc["rows"]]
        L += [markdown_table(["seed", "number", "ladder", "this read", "abs diff", "tolerance", "result"], body,
                             "rllrrrl"), ""]
    L += ["## 4. Definitions and provenance", "",
          "* Numbers from the evaluation folders: `thermal.eval.ensemble.headline_row(metrics.json['splits'], split)` "
          "with split `test` (2 Hz) and `test@0.25Hz` (non-overlapping 8-sample block means of label and prediction, "
          "`thermal.eval.metrics.decimate_mean`); MSE pooled over the sessions (sample-weighted), four-target MSE "
          "pooled over the four targets, worst case = the raw L-inf (max over sessions, and over targets for four "
          "targets). Seed statistics: `11_start_rule.ms` (numpy, ddof 0).",
          "* Window protocol: `11_start_rule.window_session` with the machinery of `scripts/09_pfndm_protocol.py`, "
          "stride 1 block, 16 context blocks, 128 scored blocks, f0-rest evaluated inside every window from the "
          "block mean of the block before the window and the inputs at its first step; the free run is one run from "
          "the lsq start at t = 0 scored on the same windows; `09_pfndm_protocol.pooled_metrics` per seed over both "
          "sessions, `09_pfndm_protocol.mean_std` over the seeds (ddof 0). Windows per session: "
          + ", ".join(f"{k}: {v}" for k, v in rec["window"]["per_seed"][seeds[0]]["n_windows"].items()) + ".", "",
          markdown_table(["seed", "model.pt MD5", "f0.pt SHA-256"],
                         [[s, rec["checksums"][s]["model_md5"], rec["checksums"][s]["f0_sha256"]] for s in seeds],
                         "rll"), ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------------------------
def cmd_plan(args: argparse.Namespace) -> int:
    P = paths_of(args)
    manifest, merr = _manifest_of(args)
    log(f"[plan] fold {FOLD}, variant {VARIANT}, seeds {list(SEEDS)}; runs root {rel(P.runs_root)}, initializers "
        f"{rel(P.f0_dir)}; nothing is loaded")
    body = []
    for it in run_items():
        st = L17.status(P.runs_root, P.f0_dir, it)
        body.append([it["seed"], f"{it['primary']} ({st['oracle']})", f"{it['f0']} ({st['f0']})",
                     f"{it['out']} ({st['oracle-f0rest']})"])
    print(markdown_table(["seed", "run", "initializer", "evaluation folder"], body, "rlll"), flush=True)
    if manifest is not None:
        log("[plan] expected checksums (manifest " + rel(args.manifest) + "):")
        for s in SEEDS:
            log(f"  seed {s}: model.pt MD5 {manifest['model_md5'][s]}; f0.pt SHA-256 "
                f"{manifest['f0_sha256'].get(s, '(not in the manifest: the new initializer, recorded by the read)')}")
    else:
        log(f"[plan] expected checksums: {merr or 'no manifest given (--manifest)'}")
    log(f"[plan] read marker {rel(P.marker)}: {'EXISTS' if P.marker.exists() else 'absent'}; record "
        f"{rel(P.out_json)}: {'exists' if P.out_json.exists() else 'absent'}")
    log("[plan] the numbers of the read, per seed and as mean +- sd over the three seeds (ddof 0):")
    for k, src, f, t, nd in NUMBERS:
        log(f"  {k}: {t} ({src}, {f}, {nd} decimals)")
    for cell, key, name, P_, p_ in VERDICT_CELLS:
        log(f"  verdict {cell}: {key} against {name} {P_} (spread {p_}), plan 71.5")
    log(f"  verdict {WINDOW_CELL}: none (plan 71.5 rule 1)")
    log(f"  cross-check: seeds {list(CROSS_SEEDS)}, " + ", ".join(k for k, _, _ in CROSS_KEYS)
        + f" against {rel(P.ladder_json)} (exit {EXIT_MISMATCH} on a mismatch)")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    P = paths_of(args)
    manifest, merr = _manifest_of(args)
    problems = run_check(P, manifest, merr)
    if problems:
        _report_problems("check", problems)
        return 1
    log("[check] pass: (a) plan heading, (b) runs and initializer records, (c) checksums, (d) no marker, "
        "(e) existing evaluation folders")
    return 0


def cmd_write(args: argparse.Namespace) -> int:
    P = paths_of(args)
    manifest, merr = _manifest_of(args)
    problems = run_check(P, manifest, merr)
    if problems:
        _report_problems("write", problems)
        return 1
    torch.set_num_threads(THREADS)
    cache: dict = {}
    done = []
    for it in run_items():
        st = L17.status(P.runs_root, P.f0_dir, it)["oracle-f0rest"]
        if st != "absent":
            log(f"[write] {it['out']}: exists ({st}), never overwritten")
            continue
        res = L17.write_one(P.runs_root, P.f0_dir, it, cache)
        done.append(res)
    log(f"[write] {len(done)} folder(s) written under {rel(P.runs_root)}:")
    for r in done:
        log(f"  {r['folder']}: lsq reproduced on the non-test sessions to {r['lsq_nontest_max_abs_k']:.1e} K")
    return 0


def cmd_read(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    P = paths_of(args)
    manifest, merr = _manifest_of(args)
    problems = run_check(P, manifest, merr)
    items = run_items()
    for it in items:
        if L17.status(P.runs_root, P.f0_dir, it)["oracle-f0rest"] != "yes" or \
                not (P.runs_root / it["out"] / "model.pt").exists():
            problems.append(f"{it['out']}: not complete (the write stage comes first)")
    if problems:
        _report_problems("read", problems)
        return 1
    marker = {"status": "started", "what": "plan 71.4: the one read of fold B' of the headline form under the "
                                           "declared start", "time": stamp(), "host": socket.gethostname(),
              "command": "scripts/25_headline_bprime_read.py " + " ".join(argv if argv is not None else sys.argv[1:]),
              "runs_root": rel(P.runs_root), "f0_dir": rel(P.f0_dir),
              "evaluation_folders": [it["out"] for it in items], "runs": [it["primary"] for it in items],
              "initializers": [it["f0"] for it in items], "checksums": checksums(P, items),
              "manifest": {k: {str(s): v for s, v in d.items()} for k, d in (manifest or {}).items()}}
    try:
        create_marker(P.marker, marker)
    except MarkerExists as e:
        log(f"[read] REFUSED: {e}")
        return 1
    log(f"[read] marker {rel(P.marker)} written ({marker['time']}); the read starts")
    torch.set_num_threads(THREADS)
    folders = read_folders(P, items)
    windows = {int(it["seed"]): window_seed(P, it) for it in items}
    rec = build_record(P, items, folders, windows, marker)
    atomic_write_text(P.out_json, json.dumps(_jsonable(rec), indent=1) + "\n")
    md = render_md(rec)
    atomic_write_text(P.out_md, md + "\n")
    print(md, flush=True)
    log(f"[read] -> {rel(P.out_json)}, {rel(P.out_md)}")
    if rec["cross_check"]["status"] == MISMATCH:
        log(f"[read] cross-check MISMATCH (seeds {list(CROSS_SEEDS)} against the ladder's record): the record says so; "
            f"exit {EXIT_MISMATCH}; nothing is retried")
        return EXIT_MISMATCH
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("plan", "names, existence, checksums, the numbers (nothing loaded)"),
                       ("check", "everything before the read, no metric opened (exit 1 on a problem)"),
                       ("write", "check, then the ladder's writer for the absent evaluation folders"),
                       ("read", "check, the read marker, the read (once; exit 3 on a cross-check mismatch)")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--manifest", default=None, help="JSON: f0_sha256 (seeds 1, 2), model_md5 (seeds 0, 1, 2)")
        p.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT), help="run folders (default reports/runs_minep800)")
        p.add_argument("--f0-dir", default=None, help=f"initializer folders (default <runs-root>/{L17.F0_SUBDIR})")
        p.add_argument("--reports-dir", default=str(DEFAULT_REPORTS), help="marker, record, ladder JSON (reports)")
        p.add_argument("--plan-file", default=str(PLAN_FILE), help="the plan (docs/PLAN_rotor_temperature_stm32n6.md)")
        p.add_argument("--ladder-json", default=None, help=f"the size ladder's record (<reports-dir>/{LADDER_JSON_NAME})")
    args = ap.parse_args(argv)
    if args.cmd == "read":
        return cmd_read(args, argv)
    return {"plan": cmd_plan, "check": cmd_check, "write": cmd_write}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
