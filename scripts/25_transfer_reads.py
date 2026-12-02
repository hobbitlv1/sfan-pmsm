#!/usr/bin/env python
"""Step 25 (the specification "The later reads"): the reads of the transfer study on the headline-form twins.

    python -I -B scripts/25_transfer_reads.py check    [--runs-root R]
    python -I -B scripts/25_transfer_reads.py dev      [--runs-root R] [--reports-dir D] [--gru-root G]
    python -I -B scripts/25_transfer_reads.py test     [--runs-root R] [--reports-dir D] [--baselines-json B]
                                                       [--step12-json T]
    python -I -B scripts/25_transfer_reads.py verdicts [--reports-dir D] [--baselines-json B] [--step12-json T]
                                                       [--step18-json S]

Defaults: ``--runs-root reports/runs/step25_transfer_rpos`` (the 96 twin runs of 71.14, ``<root>/{rwth,hust}/``),
``--reports-dir reports`` (markers and records), ``--gru-root reports/runs/step20/rwth`` (the 30 stored GRU runs of
step 20), ``--baselines-json <reports-dir>/step17_transfer_baselines.json`` (the stored baseline rows of 37.5),
``--step12-json <reports-dir>/step12_tables.json`` (the stored shipped-LPTN row and the signed-residue verdict words),
``--step18-json <reports-dir>/step18_rwth_anchoring.json`` (the signed-residue verdict words of the innovation row).
Relative paths are taken from the repository root.

1. HOW THE SUBMITTED NUMBERS OF THE TRANSFER STUDY WERE COMPUTED (the signed-residue variants)
==============================================================================================

(a) ``tab:transfer``, RWTH rows "sensor-free" (``v3d-rwth-A``) and "with the winding sensor" (``v3d-rwth-S1``),
rotor MAE and worst case on the test cycles 32 + 34 (fold ``paper``, lsq start = folder tag ``oracle``):
``scripts/12_transfer.py collect`` -> ``transfer_report.collect`` -> ``scan`` -> ``summarize_run`` per folder
(``transfer.load_run``: the arrays of ``preds.npz``; ``transfer.published_rows(run, "test")`` ->
``transfer.concat_metrics`` on the rotor column over the cycles concatenated: MAE = mean |e|, worst case = max |e| on
the raw labels) -> ``group`` -> ``rwth_table(g, pilot, "paper")`` -> ``_mean_std`` (numpy mean and std, ddof 0) ->
``reports/step12_tables.json`` ``rwth_paper.rows`` (and ``step12_tables.md``). The per-cycle offsets of the transfer
paragraph (+1.5 to +1.6 K) are the ``per_cycle`` bias of the same rows.
(b) ``tab:transfer``, HUST row "four outputs" (``v3d-hust4``), rotor MSE and worst case on sessions 6 + 15 (fold
``released``): the same path, ``hust_table`` -> ``hust_released.rows[...].nodes.rotor.{mse,linf}``.
(c) The shipped third-order network (5.95 / 7.32): ``transfer.run_lptn("released")``, folder
``lptn3_shipped__paper__released__oracle__na__s0`` of the step-12 runs root, the same ``hust_table`` row. Not SFAN;
unchanged (71.14); this tool takes the stored row of ``step12_tables.json`` and never opens that folder.
(d) The published rows: constants ``transfer_report.PUBLISHED``, ``transfer_analysis.RWTH_PUB`` / ``HUST_PUB``.
(e) The verdicts against the published numbers (the sentences of the transfer paragraph):
``transfer_analysis.verdict`` (better / worse only when |mean - published| > the seed sd, ddof 0) through
``rwth_verdicts`` / ``hust_verdicts`` (``transfer_analysis.analyses``, called by ``transfer_report.collect``) ->
``step12_tables.json`` ``analyses.verdicts_rwth_paper`` / ``verdicts_hust_released``.
(f) The bold marks of ``tab:transfer`` and ``tab:transferretrained``: no code was found; the marks follow the captions'
rule ("the lowest value of its block / row whose margin over every other value exceeds the larger seed sd of each
pair"). This tool applies that rule (``bold_of``), which reproduces every submitted mark from the submitted cells.
(g) The innovation row (``v3d-rwth-S1S3``: 0.61 +- 0.03 / 2.58 +- 0.01 K, RMSE 0.74, bias +0.00 / +0.31, stator MAE
1.68; cold 0.64 / 3.42) and its verdicts against its base, the GRU rows of 37.5 and the published rows:
``scripts/18_rwth_anchoring.py test --arm v3d-rwth-S1S3`` -> ``test_read`` (``rotor_stator(load_run(d), "test")``
= ``published_rows``; ``mean_sd`` ddof 0; ``larger_sd_verdict``; ``gru_rows`` from ``step17_transfer_baselines.json``;
``transfer_analysis.verdict`` for the published rows) -> ``reports/step18_rwth_anchoring.json``.
(h) The level-anchoring paragraph (cross-validation pool: 2.31 +- 0.47 -> 0.88 +- 0.40 and 0.89 +- 0.31 K^2; A2 2.39
against 2.97, threshold 0.91; the flat setpoint bias; the learned constants 174-229 s and 0.84-0.91) and the selection:
``scripts/18_rwth_anchoring.py dev`` -> ``dev_read`` (per cv fold-seed run ``rotor_stator(load_run(d), "test")``;
``mean_sd`` over the 15 runs; the setpoint bias with ``external.load_meta``; cycle 25 of fold ``paper`` with the test
split dropped; ``learned_constants`` from ``model.pt``) -> ``select`` ->
``reports/step18_rwth_anchoring_dev.json``.
(i) ``tab:transferretrained``, SFAN cells: ``baselines_collect.transfer_sfan`` takes the step-12 rows of (a) and (b)
(lsq = init ``oracle``, cold = init ``cold``) from ``step12_tables.json``; the verdict cells:
``baselines_collect.transfer_read_rows`` -> ``pilot.compare(baseline per-seed values, SFAN per-seed values)`` (the
larger-sd rule; "better" = the baseline lower) on ``TRANSFER_PRIMARY`` -> ``reports/step17_transfer_baselines.json``,
printed with "indistinguishable" as "tie"; the innovation column: the rows and the ``vs_gru`` verdicts of (g).
(j) ``tab:rwthoof`` and its paragraph (1.355 +- 0.002 / 6.05 +- 0.32; the cycle-paired differences, intervals and
counts; the per-cycle spread 1.47 / 1.53 / 1.40 and the correlations 0.40 / 0.36; R^2 at most 0.05):
``scripts/20_rwth_oof.py collect`` -> ``inventory``, ``validate_gru_run``, ``validate_sfan_run``, ``rwth_reference``,
``read_rows`` (``GuardedNpz``, ``read_rotor``, ``cycle_stats``), ``analyse`` (``signal1`` / ``pooled`` / ``mean_sd``,
``verdict``, ``paired_bootstrap``, ``level_stats``, ``loo_r2``, ``outcome``) -> ``reports/step20_rwth_oof.json``.
(k) The ten-output sentence (1.84 against 2.04 K^2, a worse rotor error): the ``hust_table`` row ``v3d-hust10``
(lsq) ``node_mean_mse`` and ``nodes.rotor.mse``, against ``HUST_PUB`` by ``hust_verdicts``.
Not found in tracked code: the after-20-min offsets quoted in the level-anchoring subsection (rotor +1.5
to +1.6 K, stator +1.8 to +2.0 K, +0.05 K over the first 5 min of cycle 32); the bold marks (f).

2. WHAT THIS TOOL DOES (the same functions, the twin names, the twin runs root, outputs and markers of its own)
==============================================================================================================

``check``: names and existence only, no metrics file and no prediction file opened. The 96 runs of
``25_transfer_rpos.TWIN_RUNS`` (folder names from ``RunSpec.run_name``): ``done.json`` present and not a failed run
(``logging.run_status``) and listing the three folders; ``model.pt`` in the primary; ``config.yaml``,
``metrics.json``, ``preds.npz``, ``per_profile.csv`` in every folder; each ``config.yaml`` naming its twin, dataset,
fold, seed and init, and its ``model_config`` equal to the signed variant's resolved model config but for
``copper_residue_nonneg`` (True); the same for the registry (twin against signed variant). Exit 1 with the list.

``dev`` (once; marker ``<reports-dir>/step25_transfer_dev.read.json``): (i) ``18_rwth_anchoring.dev_read`` with the
module constants ``ARMS`` and ``CLASS`` set to the twin names and its ``load_run`` set to ``dev_loader`` for the
duration of the call: a cv-fold run gives its ``test`` split only and fold ``paper`` its ``val`` split only, both
through ``20_rwth_oof.GuardedNpz`` (refuses the role ``hpo`` and cycles 32 / 34 before an array is touched; no
metrics.json is opened); (ii) the selection is the ``select`` inside ``dev_read`` (twin arm against twin
base), written as it comes, the null outcome included; (iii) ``20_rwth_oof.collect`` with its constants
``SFAN_VARIANT`` and ``ROW_LABEL`` set to ``v3d-rpos-rwth-A`` for the duration of the call, the GRU runs root of
step 20 and the twin runs root, writing into a temporary folder inside the reports folder (its JSON and Markdown are
copied into this stage's record and the folder is removed). Every check of ``collect`` that opens no metrics or
prediction file is made before the marker (``inventory``, ``validate_sfan_run``, and the config.yaml / step20.json
parts of ``validate_gru_run``). Outputs ``step25_transfer_dev.{json,md}``.

``test`` (once; marker ``step25_transfer_test.read.json``; refused unless the dev record and marker exist): the rows
of the twins of A and S1 (fold ``paper``) and of hust4 and hust10 (fold ``released``), every start (``oracle``,
``cold``, ``oracle-pm``) and seed, by ``transfer_report.summarize_run`` (its ``load_run`` set to ``test_loader``:
the ``test`` split only, its cycles checked against ``baselines_collect.TRANSFER_TEST``), ``group``, ``rwth_table``,
``hust_table``, and the section-33 verdicts by ``transfer_analysis.rwth_verdicts`` / ``hust_verdicts`` (the stored
shipped-LPTN row of ``step12_tables.json`` added as the ``hust_verdicts`` comparator); the ten-output numbers; then,
for the arms the dev record selected and only for them, ``18_rwth_anchoring.test_read`` (constants ``ARMS``,
``CLASS``, ``GRU_TAG``, ``GRU_JSON`` and ``load_run`` set as above). At a null outcome no arm folder is opened.
Outputs ``step25_transfer_test.{json,md}``.

``verdicts`` (opens no file of a run; no marker; rewrites its outputs from the records): every SFAN cell of
``tab:transfer`` and ``tab:transferretrained`` with the submitted cell beside it, the bold marks, the section-33
verdict words beside the signed-residue record's words, every verdict cell of ``tab:transferretrained`` that involves
an SFAN cell (``pilot.compare`` against the stored baseline rows of 37.5; the innovation column from the test
record's ``vs_gru``), the ten-output sentence, the level-anchoring numbers and the selection, and the cells of
``tab:rwthoof``. Outputs ``step25_transfer_verdicts.{json,md}``.

Marker rule (as ``25_headline_bprime_read.py``): every check before the marker; the marker written by a hard link
that cannot replace a file (``create_marker``, copied from that tool); any existing marker of a stage makes the stage
refuse; a marker without a record is reported as an unfinished read and never resumed. Outputs are ASCII only
(``to_ascii`` on every string; the record's renderers print a few non-ASCII signs) and written as a temporary file
then renamed.

Never opened: any folder under ``reports/runs/step12`` (the signed-residue runs of steps 12 and 18; refused as a runs
root), the training logs under ``<runs-root>/logs`` (never listed), the fold-paper folders of an arm the dev stage did
not select, the role ``hpo`` and cycles 32 / 34 in the dev stage.

Not called: ``transfer_report.collect`` (writes ``reports/step12_tables.{md,json}`` and figures at fixed paths) and
``transfer_report.hust10_nodes_table`` (the variant names ``v3d-hust10`` / ``v3d-hust10b`` are written inside the
function, so it gives no row for a twin; the ten-output sentence rests on ``hust_table`` and ``hust_verdicts``).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Iterator, Mapping, Sequence  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from thermal.data import external  # noqa: E402
from thermal.eval import baselines_collect as BC  # noqa: E402
from thermal.eval import pilot as P  # noqa: E402
from thermal.models.sfan import SFANConfig  # noqa: E402
from thermal.train import transfer_analysis as TA  # noqa: E402
from thermal.train import transfer_report as TREP  # noqa: E402
from thermal.train.logging import _jsonable, run_status  # noqa: E402
from thermal.train.sfan_runner import RPOS_TWIN_OF, TRANSFER_RPOS_VARIANTS, RunSpec, model_config_dict  # noqa: E402


def _load_script(name: str, filename: str):
    """A numbered script of this repository as a module (its ``main`` is not run)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S18 = _load_script("step25_reads_step18", "18_rwth_anchoring.py")
S20 = _load_script("step25_reads_step20", "20_rwth_oof.py")
S25 = _load_script("step25_reads_rpos", "25_transfer_rpos.py")

# ----------------------------------------------------------------------------------------------
# names
# ----------------------------------------------------------------------------------------------
KEY = "copper_residue_nonneg"
TWIN_OF: dict[str, str] = {signed: twin for twin, signed in RPOS_TWIN_OF.items()}      # signed -> twin


def twin_of(variant: str) -> str:
    return TWIN_OF[variant]


#: the step-18 tables of the record with the twin names (twin arm against twin base)
TWIN_ARMS: dict[str, str] = {twin_of(a): twin_of(b) for a, b in S18.ARMS.items()}
TWIN_CLASS: dict[str, str] = {twin_of(a): c for a, c in S18.CLASS.items()}
TWIN_GRU_TAG: dict[str, str] = {twin_of(a): t for a, t in S18.GRU_TAG.items()}
TWIN_A: str = twin_of(S20.SFAN_VARIANT)                                # the SFAN row of step 20
TWIN_S1S3: str = twin_of("v3d-rwth-S1S3")
#: the rows of the step-12 collector read on test (71.14) and their folds
STEP12_ROWS: dict[str, tuple[str, ...]] = {"rwth": (twin_of("v3d-rwth-A"), twin_of("v3d-rwth-S1")),
                                           "hust": (twin_of("v3d-hust4"), twin_of("v3d-hust10"))}
STEP12_FOLD: dict[str, str] = dict(BC.TRANSFER_SETS_FOLD)               # rwth: paper, hust: released
TWIN_HUST10: str = twin_of("v3d-hust10")
INITS: tuple[str, ...] = tuple(t for t, _ in RunSpec.from_variant(TWIN_A).eval_inits)   # oracle, cold, oracle-pm
SEEDS: tuple[int, ...] = tuple(S25.SEEDS)
if any(v not in TRANSFER_RPOS_VARIANTS for v in (*TWIN_ARMS, *TWIN_ARMS.values(), TWIN_A, TWIN_HUST10)):
    raise RuntimeError("a twin name of this tool is not registered in sfan_runner.TRANSFER_RPOS_VARIANTS")

DEFAULT_RUNS_ROOT = S25.DEFAULT_RUNS_ROOT                              # reports/runs/step25_transfer_rpos
DEFAULT_REPORTS = "reports"
DEFAULT_GRU_ROOT = "reports/runs/step20/rwth"                          # = 20_rwth_oof.DEFAULT_RUNS_ROOT
STEP12_RUNS_ROOT = REPO / "reports" / "runs" / "step12"
MARKERS: dict[str, str] = {"dev": "step25_transfer_dev.read.json", "test": "step25_transfer_test.read.json"}
STEMS: dict[str, str] = {"dev": "step25_transfer_dev", "test": "step25_transfer_test",
                         "verdicts": "step25_transfer_verdicts"}
RUN_FILES: tuple[str, ...] = ("config.yaml", "metrics.json", "preds.npz", "per_profile.csv")
PRIMARY_FILES: tuple[str, ...] = ("model.pt",)
RWTH_DATA_FILES: tuple[str, ...] = ("splits.json", "meta.json", "profiles.npz", "columns.json")


class MarkerExists(RuntimeError):
    """The read marker exists: the read was made (or started) and is never made again."""


def log(msg: str) -> None:
    print(msg, flush=True)


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def rel(p: Path | str) -> str:
    """``p`` relative to the repository root when it lies inside it."""
    try:
        return Path(p).resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return Path(p).as_posix()


def _abs(p: Path | str) -> Path:
    # CHOICE: a relative path is taken from the repository root (as 25_transfer_rpos.py does), not from the cwd.
    q = Path(p)
    return q if q.is_absolute() else REPO / q


def folder_name(variant: str, fold: str, init: str, seed: int) -> str:
    """The run folder of (variant, fold, init tag, seed) by ``RunSpec.run_name`` (the trainer's own name)."""
    return RunSpec.from_variant(variant, fold=fold, seed=int(seed)).run_name(init)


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


def step18_twins(**extra: Any) -> contextlib.AbstractContextManager:
    """``18_rwth_anchoring`` with the twin tables (and ``extra``) for the duration of a block."""
    return patched(S18, ARMS=dict(TWIN_ARMS), CLASS=dict(TWIN_CLASS), GRU_TAG=dict(TWIN_GRU_TAG), **extra)


def step20_twin() -> contextlib.AbstractContextManager:
    """``20_rwth_oof`` with the twin of ``v3d-rwth-A`` as its SFAN row (``SFAN_VARIANT`` and the label built from it
    at import time) for the duration of a block."""
    return patched(S20, SFAN_VARIANT=TWIN_A,
                   ROW_LABEL={**S20.ROW_LABEL, S20.SFAN_ROW: f"SFAN {TWIN_A} (stored, lsq)"})


@dataclass(frozen=True)
class Paths:
    runs_root: Path
    reports: Path
    gru_root: Path
    baselines_json: Path
    step12_json: Path
    step18_json: Path

    def marker(self, stage: str) -> Path:
        return self.reports / MARKERS[stage]

    def out(self, stage: str, ext: str) -> Path:
        return self.reports / f"{STEMS[stage]}.{ext}"


def paths_of(args: argparse.Namespace) -> Paths:
    reports = _abs(args.reports_dir)
    return Paths(_abs(args.runs_root), reports, _abs(args.gru_root),
                 _abs(args.baselines_json) if args.baselines_json else reports / "step17_transfer_baselines.json",
                 _abs(args.step12_json) if args.step12_json else reports / "step12_tables.json",
                 _abs(args.step18_json) if args.step18_json else reports / "step18_rwth_anchoring.json")


# ----------------------------------------------------------------------------------------------
# ASCII and files
# ----------------------------------------------------------------------------------------------
ASCII_MAP: dict[str, str] = {
    "\u00b1": "+-", "\u00b2": "^2", "\u221e": "inf", "\u00b0": "deg", "\u00a7": "section ", "\u2014": "-",
    "\u2013": "-", "\u2212": "-", "\u2026": "...", "\u00d7": "x", "\u2192": "->", "\u2190": "<-", "\u2264": "<=",
    "\u2265": ">=", "\u2032": "'", "\u0394": "delta ", "\u03c6": "phi", "\u03c4": "tau", "\u03bc": "mu",
    "\u00b7": "*", "\u2248": "~", "\u2260": "!=", "\u1d43": "a", "\u1d47": "b", "\u2080": "0", "\u00a0": " ",
    "\u2009": " ", "\u202f": " ", "\u2007": " ", "\u2002": " ", "\u2003": " ", "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"'}


def to_ascii(s: str) -> str:
    """``s`` with the signs of ``ASCII_MAP`` replaced and any other non-ASCII character written as ``\\uXXXX``."""
    # CHOICE: an unknown character is escaped, not refused: a refusal here would come after a read marker.
    return "".join(ASCII_MAP.get(c, c if ord(c) < 128 else f"\\u{ord(c):04x}") for c in str(s))


def ascii_tree(x: Any) -> Any:
    """Every string (keys and values) of a JSON-ready tree through ``to_ascii``."""
    if isinstance(x, Mapping):
        return {to_ascii(str(k)): ascii_tree(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [ascii_tree(v) for v in x]
    if isinstance(x, str):
        return to_ascii(x)
    return x


def json_text(doc: Any) -> str:
    text = json.dumps(ascii_tree(_jsonable(doc)), indent=1, allow_nan=False) + "\n"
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


def create_marker(path: Path, doc: Mapping[str, Any]) -> None:
    """The read marker, never over an existing one: temporary file, then a hard link to ``path`` (fails when it
    exists), then the temporary name removed (``25_headline_bprime_read.create_marker``)."""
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


def write_record(P_: Paths, stage: str, rec: Mapping[str, Any], md: str) -> None:
    atomic_write_text(P_.out(stage, "json"), json_text(rec))
    atomic_write_text(P_.out(stage, "md"), to_ascii(md).rstrip("\n") + "\n")


def demote(md: str) -> str:
    """One heading level down (a record's Markdown inside this tool's record)."""
    return "\n".join("#" + ln if ln.startswith("#") else ln for ln in md.splitlines())


def _report(stage: str, problems: Sequence[str]) -> None:
    log(f"[{stage}] REFUSED ({len(problems)} problem(s); nothing was read):")
    for p in problems:
        log(f"  - {to_ascii(p)}")


# ----------------------------------------------------------------------------------------------
# stored arrays (preds.npz) of the twins: the splits a stage may read, nothing else
# ----------------------------------------------------------------------------------------------
class PlainNpz:
    """A lazily loaded .npz with the interface of ``20_rwth_oof.GuardedNpz`` and no key guard (test stage)."""

    def __init__(self, path: Path | str) -> None:
        self._z = np.load(Path(path), allow_pickle=False)

    def __enter__(self) -> "PlainNpz":
        return self

    def __exit__(self, *exc: Any) -> None:
        self._z.close()

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._z.files)

    def __getitem__(self, key: str) -> np.ndarray:
        return np.asarray(self._z[key])


def load_preds(run_dir: Path | str, splits: Sequence[str], guarded: bool) -> dict[str, Any]:
    """``transfer.load_run`` restricted to ``splits``: {"metrics": {"splits": {}}, "preds": {split: {pid: (y, yhat)}}
    (float64), "targets", "dir"}. Only the arrays of ``splits`` are loaded; no metrics.json is opened (no function
    this tool calls with it uses the metrics: ``rotor_stator`` and ``published_rows`` read the predictions, and
    ``summarize_run`` its table-free fields only). ``guarded``: through ``20_rwth_oof.GuardedNpz`` (refuses the role
    hpo and cycles 32 / 34)."""
    # CHOICE: the loader of the stages never opens metrics.json (its "metrics" is an empty stand-in); the record's
    # transfer_run_values cross-check of preds against metrics.json is not made for the twins.
    d = Path(run_dir)
    z = S20.GuardedNpz(d / "preds.npz") if guarded else PlainNpz(d / "preds.npz")
    preds: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    with z:
        names = z.names
        targets = [str(t) for t in z["targets"]]
        for split in splits:
            for pid in S20.split_pids(names, split):
                key = f"{split}/p{int(pid):03d}"
                preds.setdefault(split, {})[int(pid)] = (z[key + "/y"].astype(np.float64),
                                                         z[key + "/yhat"].astype(np.float64))
    return {"metrics": {"splits": {}}, "preds": preds, "targets": targets, "dir": str(d)}


def dev_loader(folds: Mapping[str, Any]) -> Callable[[Path | str], dict[str, Any]]:
    """The ``load_run`` of the dev stage: a cv-fold run gives its ``test`` split (the fold's test cycles), a fold-paper
    run its ``val`` split (cycle 25) only, both guarded; any other fold raises."""

    def load(run_dir: Path | str) -> dict[str, Any]:
        name = Path(run_dir).name
        meta = TREP.parse_name(name) or {}
        fold = meta.get("fold")
        if fold in S18.CV_FOLDS:
            split = "test"
        elif fold == "paper":
            split = "val"
        else:
            raise ValueError(f"{name}: fold {fold!r} is not read by the dev stage")
        run = load_preds(run_dir, (split,), guarded=True)
        got = sorted(run["preds"].get(split, {}))
        want = sorted(int(p) for p in getattr(folds[fold], split))
        if got != want:
            raise ValueError(f"{name}: {split} cycles {got}, the fold's {want}")
        return run

    return load


def test_loader(run_dir: Path | str) -> dict[str, Any]:
    """The ``load_run`` of the test stage: the ``test`` split only; its cycles must be the dataset's test cycles of
    the record (``baselines_collect.TRANSFER_TEST``: RWTH 32, 34; HUST 6, 15)."""
    # CHOICE: the test split only (HUST session 14, role hpo, and the validation cycles are not read: 71.14 names the
    # test cycles 32 / 34 and sessions 6 / 15); the cycles are checked against the record's constant TRANSFER_TEST,
    # not against splits.json (the test stage needs no data folder).
    name = Path(run_dir).name
    meta = TREP.parse_name(name) or {}
    ds = TRANSFER_RPOS_VARIANTS[meta["variant"]]["dataset"]
    if meta.get("fold") != STEP12_FOLD[ds]:
        raise ValueError(f"{name}: fold {meta.get('fold')!r} is not read by the test stage")
    run = load_preds(run_dir, ("test",), guarded=False)
    got = sorted(run["preds"].get("test", {}))
    if got != list(BC.TRANSFER_TEST[ds]):
        raise ValueError(f"{name}: test cycles {got}, expected {list(BC.TRANSFER_TEST[ds])}")
    return run


# ----------------------------------------------------------------------------------------------
# check (stage 1): names and existence only
# ----------------------------------------------------------------------------------------------
def twin_runs() -> list[dict[str, Any]]:
    """The 96 runs of ``25_transfer_rpos.TWIN_RUNS`` with their three folders (primary first)."""
    out = []
    for ds, tw, folds in S25.TWIN_RUNS:
        for fold in folds:
            for seed in SEEDS:
                spec = RunSpec.from_variant(tw, fold=fold, seed=int(seed))
                tags = [t for t, _ in spec.eval_inits]
                out.append({"dataset": ds, "twin": tw, "signed": RPOS_TWIN_OF[tw], "fold": fold, "seed": int(seed),
                            "tags": tags, "folders": [spec.run_name(t) for t in tags]})
    if len(out) != S25.N_RUNS:
        raise AssertionError(f"{len(out)} twin runs, expected {S25.N_RUNS}")
    return out


def _norm(d: Any) -> Any:
    """A tree as config.yaml stores it (``_jsonable``, then a YAML round trip)."""
    return yaml.safe_load(yaml.safe_dump(_jsonable(d), sort_keys=False))


def resolved_model_config(variant: str) -> dict[str, Any]:
    """The resolved model config of a registry variant, as ``run_sfan`` stores it (``model.cfg.to_dict()``)."""
    return _norm(SFANConfig.from_dict(model_config_dict(RunSpec.from_variant(variant))).to_dict())


def twin_config_problems() -> list[str]:
    out = []
    for tw in sorted({tw for _, tw, _ in S25.TWIN_RUNS}):
        a, b = resolved_model_config(tw), resolved_model_config(RPOS_TWIN_OF[tw])
        diff = S20.dict_diff(a, b)
        if diff != [KEY] or a.get(KEY) is not True:
            out.append(f"registry: the resolved model config of {tw} differs from {RPOS_TWIN_OF[tw]} at {diff} "
                       f"({KEY} = {a.get(KEY)!r}); expected only {KEY} = True")
    return out


def run_problems(root: Path, r: Mapping[str, Any], signed_cfg: Mapping[str, Any]) -> list[str]:
    """Why one twin run cannot be read (done.json, file existence, config.yaml names and model config)."""
    d = root / r["dataset"]
    prim = d / r["folders"][0]
    st = run_status(prim)
    if st == "missing":
        return [f"{prim.name}: not finished (no done.json)" if prim.is_dir() else f"{prim.name}: missing"]
    if st == "failed":
        return [f"{prim.name}: FAILED (done.json records a failed run)"]
    out = []
    done = json.loads((prim / "done.json").read_text(encoding="utf-8"))
    if done.get("primary") != prim.name or list(done.get("folders") or []) != list(r["folders"]):
        out.append(f"{prim.name}: done.json primary / folders {done.get('primary')!r} / {done.get('folders')!r}")
    out += [f"{prim.name}: no {f}" for f in PRIMARY_FILES if not (prim / f).is_file()]
    for name, tag in zip(r["folders"], r["tags"]):
        f = d / name
        miss = [x for x in RUN_FILES if not (f / x).is_file()]
        if miss:
            out.append(f"{name}: missing {miss}")
            continue
        cfg = yaml.safe_load((f / "config.yaml").read_text(encoding="utf-8")) or {}
        sp = cfg.get("spec") or {}
        # CHOICE: names (variant, dataset, fold, seed, init) and the model config are checked; the rest of the stored
        # spec (recipe, device, threads) is not compared with the code of today.
        got = {"spec.variant": sp.get("variant"), "spec.dataset": sp.get("dataset"), "spec.fold": sp.get("fold"),
               "spec.seed": sp.get("seed"), "fold": cfg.get("fold"), "seed": cfg.get("seed"),
               "eval_init": cfg.get("eval_init")}
        want = {"spec.variant": r["twin"], "spec.dataset": r["dataset"], "spec.fold": r["fold"],
                "spec.seed": r["seed"], "fold": r["fold"], "seed": r["seed"], "eval_init": tag}
        out += [f"{name}: config.yaml {k} {got[k]!r} (expected {want[k]!r})" for k in want if got[k] != want[k]]
        mc = cfg.get("model_config")
        diff = S20.dict_diff(mc, signed_cfg) if isinstance(mc, Mapping) else ["model_config"]
        if diff != [KEY] or not isinstance(mc, Mapping) or mc.get(KEY) is not True:
            out.append(f"{name}: config.yaml model_config differs from the resolved config of {r['signed']} at "
                       f"{diff} (expected only {KEY} = True)")
    return out


def root_problems(P_: Paths) -> list[str]:
    out = []
    try:
        S25._check_root(str(P_.runs_root))
    except SystemExit as e:
        out.append(str(e))
    s12 = STEP12_RUNS_ROOT.resolve()
    g = P_.gru_root.resolve()
    if g == s12 or s12 in g.parents:
        out.append(f"refused: the GRU runs root {rel(P_.gru_root)} is (inside) the step-12 runs root")
    return out


def check_problems(P_: Paths) -> list[str]:
    """Stage 1: every reason the twins' reads cannot start (no metrics or prediction file opened)."""
    out = root_problems(P_)
    if out:
        return out
    out += twin_config_problems()
    signed = {tw: resolved_model_config(sg) for tw, sg in RPOS_TWIN_OF.items()}
    for r in twin_runs():
        out += run_problems(P_.runs_root, r, signed[r["twin"]])
    return out


def marker_problems(P_: Paths, stage: str) -> list[str]:
    """A marker of ``stage`` (finished or unfinished read) or a record without a marker."""
    out = []
    mk, js, md = P_.marker(stage), P_.out(stage, "json"), P_.out(stage, "md")
    if mk.exists():
        state = ("finished: its record exists" if js.exists() else
                 "UNFINISHED: no record; the read stopped after its marker and is never resumed or repeated")
        out.append(f"the {stage} read marker {rel(mk)} exists: the read was made ({state})")
    for p in (js, md):
        if p.exists() and not mk.exists():
            out.append(f"{rel(p)} exists without a read marker")
    return out


def marker_doc(P_: Paths, stage: str, what: str, argv: Sequence[str] | None, **extra: Any) -> dict[str, Any]:
    return {"status": "started", "stage": stage, "what": what, "time": stamp(), "host": socket.gethostname(),
            "command": "scripts/25_transfer_reads.py " + " ".join(argv if argv is not None else sys.argv[1:]),
            "runs_root": rel(P_.runs_root), **extra}


# ----------------------------------------------------------------------------------------------
# dev (stage 2)
# ----------------------------------------------------------------------------------------------
def data_problems() -> list[str]:
    """The RWTH cache files the dev stage's functions read (``external.load_folds`` / ``load_meta``,
    ``20_rwth_oof.rwth_reference``): existence only."""
    d = external.dataset_spec("rwth").processed_path
    return [f"{rel(d / f)}: missing (the RWTH cache of the record)" for f in RWTH_DATA_FILES if not (d / f).is_file()]


def gru_config_problems(d: Path, recipe: str, fold: str, seed: int) -> list[str]:
    """The config.yaml and step20.json parts of ``20_rwth_oof.validate_gru_run`` (line for line), made before the
    marker: that function also opens the run's metrics.json, which waits for the marker."""
    # CHOICE: these lines of validate_gru_run are repeated here so that a configuration drift of the code since step 20
    # refuses the read before the marker; collect runs the whole validate_gru_run again after it.
    cfg_run = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) or {}
    sp = cfg_run.get("spec", {})
    device, threads = str(sp.get("device")), int(sp.get("threads", -1))
    with S20.cv_transfer_set(fold):
        spec, cfg = S20.build_spec(recipe, fold, seed, device, threads)
        want = S20.resolved_config(spec, cfg, command="")
    out = []
    diff = [k for k in S20.dict_diff(cfg_run, want) if k != "command"]
    if diff:
        out.append(f"config.yaml differs from the recipe config at {diff}")
    rec = json.loads((d / S20.STEP20_RECORD).read_text(encoding="utf-8"))
    if rec.get("smoke") or rec.get("post_check") != "passed":
        out.append(f"step20.json smoke {rec.get('smoke')} post_check {rec.get('post_check')!r}")
    return out


def fold_problems() -> list[str]:
    """The cv folds of ``splits.json`` as ``20_rwth_oof.collect`` requires them (33 distinct test cycles, none of
    them 32 or 34), checked before the marker (``collect`` refuses them only after it)."""
    folds = external.load_folds("rwth")
    test_ids = sorted(int(p) for f in S20.CV_FOLDS for p in folds[f].test)
    if len(test_ids) != S20.N_CYCLES or len(set(test_ids)) != S20.N_CYCLES or set(test_ids) & S20.FORBIDDEN_PIDS:
        return [f"splits.json: the cv test cycles are not {S20.N_CYCLES} distinct cycles outside 32 / 34: {test_ids}"]
    return []


def oof_problems(P_: Paths) -> list[str]:
    """Every check of ``20_rwth_oof.collect`` that opens no metrics or prediction file, with the twin as its SFAN
    row: ``inventory`` (done.json, files), ``validate_sfan_run`` (config.yaml), the GRU config check."""
    out = fold_problems()
    with step20_twin():
        inv = S20.inventory(P_.gru_root, P_.runs_root / "rwth")
        out += [f"step 20: {p}" for p in inv["problems"]]
        for (fold, seed), d in sorted(inv["sfan"].items()):
            out += [f"step 20: {p}" for p in S20.validate_sfan_run(d, fold, seed)]
    for (recipe, fold, seed), d in sorted(inv["gru"].items()):
        try:
            out += [f"step 20: {d.name}: {p}" for p in gru_config_problems(d, recipe, fold, seed)]
        except Exception as e:                       # a broken file refuses the read before the marker
            out.append(f"step 20: {d.name}: the config check failed ({e!r})")
    return out


def dev_problems(P_: Paths) -> list[str]:
    # CHOICE: dev and test each require all 96 runs (71.14: "each read once, after all 96 runs are complete"), not
    # only the runs the stage opens; the data folder is the record's default (data/processed/rwth): the functions of
    # the record take no folder, so the tool has no option for it.
    out = check_problems(P_)
    out += marker_problems(P_, "dev")
    if out:
        return out
    out += data_problems()
    if out:
        return out
    out += oof_problems(P_)
    return out


def select_twins(cv: Mapping[str, Any]) -> dict[str, Any]:
    """The selection rule (``18_rwth_anchoring.select``) on twin rows, twin arm against twin base."""
    with step18_twins():
        return S18.select(cv)


def oof_collect(P_: Paths) -> tuple[dict[str, Any], str]:
    """``20_rwth_oof.collect`` with the twin as its SFAN row, written into a temporary folder inside the reports
    folder; returns its JSON record and its Markdown (the folder is removed)."""
    # CHOICE: the record's own collector is called whole (every check and the record dict as in step 20); its two
    # files go to a temporary folder and their contents into this stage's record.
    P_.reports.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="step25_oof_", dir=str(P_.reports)) as tmp:
        out = Path(tmp) / "oof"
        with step20_twin():
            rc = S20.collect(P_.gru_root, P_.runs_root / "rwth", out)
        if rc != 0:
            raise RuntimeError(f"20_rwth_oof.collect returned {rc}")
        rec = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
        md = out.with_suffix(".md").read_text(encoding="utf-8")
    return rec, md


def dev_markdown(rec: Mapping[str, Any], md18: str, md20: str) -> str:
    sel = rec["selection"]
    L = ["# Step 25 (plan 71.14, 71.20): the RWTH cross-validation pool of the headline-form twins (dev read, once)",
         "",
         f"Read once, {rec['time']}, on host `{rec['host']}`, by `{rec['command']}`; the marker `{rec['marker']}` was "
         f"written ({rec['marker_time']}) before the first prediction file was opened. Twin runs `{rec['runs_root']}`, "
         f"GRU runs of step 20 `{rec['gru_root']}` (unchanged). Cycles 32 and 34 were not read: every stored array went "
         "through `20_rwth_oof.GuardedNpz`, a cv-fold run gave its test split only and a fold-paper run its "
         "validation cycle only; no metrics.json of a twin was opened.", "",
         "## Selection (plan 38.3, twin arm against twin base, as the rule gives it)", "",
         ("**Null outcome: no arm is read on test.**" if sel["null_outcome"] else
          f"**Selected for the single test read (plan 38.4): {', '.join(sel['selected'])}.**"), ""]
    for arm, r in sel["arms"].items():
        L.append(f"- {arm} (base {r['base']}): status **{r['status']}**")
    L += ["", "## The development matrix of step 18 (`18_rwth_anchoring.dev_read` with the twin names)", "",
          demote(md18), "", "## The out-of-fold comparison of step 20 (`20_rwth_oof.collect` with the twin row)", "",
          demote(md20)]
    return "\n".join(L)


def cmd_dev(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    P_ = paths_of(args)
    problems = dev_problems(P_)
    if problems:
        _report("dev", problems)
        return 1
    mk = marker_doc(P_, "dev", "plan 71.14 / 71.20 stage 2: the RWTH cross-validation pool of the twins",
                    argv, gru_root=rel(P_.gru_root), twins=dict(TWIN_ARMS), oof_row=TWIN_A)
    try:
        create_marker(P_.marker("dev"), mk)
    except MarkerExists as e:
        log(f"[dev] REFUSED: {e}")
        return 1
    log(f"[dev] marker {rel(P_.marker('dev'))} written ({mk['time']}); the read starts")
    folds = external.load_folds("rwth")
    with step18_twins(load_run=dev_loader(folds)):
        r18 = S18.dev_read(P_.runs_root / "rwth")
    r18["runs_root"] = rel(P_.runs_root / "rwth")         # CHOICE: the record's absolute path written relative
    md18 = S18.dev_markdown(r18)
    oof, md20 = oof_collect(P_)
    sel = r18["selection"]
    rec = {"plan": "71.14 'The later reads' and 71.20 stage 2 (dev): sections 38.3, 38.6, 44, 44.1 on the twins",
           "stage": "dev", "time": stamp(), "host": mk["host"], "command": mk["command"],
           "marker": rel(P_.marker("dev")), "marker_time": mk["time"], "runs_root": rel(P_.runs_root),
           "gru_root": rel(P_.gru_root), "twin_arms": dict(TWIN_ARMS), "twin_of": dict(RPOS_TWIN_OF),
           "selection": sel, "selected_arms": list(sel["selected"]), "null_outcome": bool(sel["null_outcome"]),
           "step18_dev": r18, "step20_oof": oof}
    md = dev_markdown(rec, md18, md20)
    write_record(P_, "dev", rec, md)
    print(to_ascii(md), flush=True)
    log(f"[dev] -> {rel(P_.out('dev', 'json'))}, {rel(P_.out('dev', 'md'))}")
    return 0


# ----------------------------------------------------------------------------------------------
# test (stage 3)
# ----------------------------------------------------------------------------------------------
def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dev_selection(P_: Paths) -> tuple[list[str], list[str]]:
    """(problems, selected arms) of the dev record."""
    mk, js = P_.marker("dev"), P_.out("dev", "json")
    if not (mk.exists() and js.exists()):
        return [f"the dev record ({rel(js)} with its marker {rel(mk)}) does not exist: the test stage waits for it"], []
    try:
        dev = read_json(js)
        sel = dev["step18_dev"]["selection"]
        selected = [str(a) for a in dev["selected_arms"]]
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [f"{rel(js)}: not a dev record of this tool ({e!r})"], []
    out = []
    if selected != [str(a) for a in sel.get("selected", [])] or bool(dev.get("null_outcome")) != (not selected):
        out.append(f"{rel(js)}: selected_arms {selected} disagree with the selection {sel.get('selected')}")
    out += [f"{rel(js)}: {a} is not a twin arm" for a in selected if a not in TWIN_ARMS]
    for arm in TWIN_ARMS:
        st = (sel.get("arms", {}).get(arm) or {}).get("status")
        if st is None or st == "incomplete":
            # CHOICE: an incomplete development read is no selection; the test stage refuses.
            out.append(f"{rel(js)}: arm {arm} has the selection status {st!r} (an incomplete dev read)")
    return out, selected


def lptn_row(step12_json: Path) -> dict[str, Any]:
    """The stored row of the shipped third-order network on sessions 6 + 15 (``step12_tables.json``
    ``hust_released.rows``; scored once by step 12, never re-read here)."""
    # CHOICE: the comparator of hust_verdicts "vs shipped LPTN" is this stored row (71.14: not SFAN, unchanged; its
    # folder lies in the step-12 runs root, which this tool never opens).
    rows = [r for r in read_json(step12_json)["hust_released"]["rows"] if str(r.get("model", "")).startswith("shipped")]
    if len(rows) != 1:
        raise ValueError(f"{rel(step12_json)}: {len(rows)} rows of the shipped LPTN in hust_released")
    return rows[0]


def test_folders(selected: Sequence[str]) -> dict[str, list[str]]:
    """Every folder the test stage opens: the step-12 rows (every init and seed) and, for each selected arm, the arm
    and its base under lsq and cold (``18_rwth_anchoring.test_read``)."""
    out: dict[str, list[str]] = {"rwth": [], "hust": []}
    for ds, variants in STEP12_ROWS.items():
        for v in variants:
            for init in INITS:
                for seed in SEEDS:
                    out[ds].append(folder_name(v, STEP12_FOLD[ds], init, seed))
    for arm in selected:
        for init in S18.INITS:
            for v in (arm, TWIN_ARMS[arm]):
                for seed in S18.SEEDS:
                    n = folder_name(v, "paper", init, seed)
                    if n not in out["rwth"]:
                        out["rwth"].append(n)
    return out


def test_problems(P_: Paths) -> tuple[list[str], list[str]]:
    out = check_problems(P_)
    out += marker_problems(P_, "test")
    probs, selected = dev_selection(P_)
    out += probs
    for p, what in ((P_.baselines_json, "the stored baseline rows of 37.5"),
                    (P_.step12_json, "the stored shipped-LPTN row of step 12")):
        if not p.is_file():
            out.append(f"{rel(p)}: missing ({what})")
    if out:
        return out, selected
    try:
        lptn_row(P_.step12_json)
    except (OSError, ValueError, KeyError) as e:
        out.append(str(e))
    with step18_twins(GRU_JSON=P_.baselines_json):
        for arm in selected:
            try:
                S18.gru_rows(TWIN_GRU_TAG[arm])
            except (OSError, ValueError, KeyError, TypeError) as e:
                out.append(f"{rel(P_.baselines_json)}: the GRU rows of {TWIN_GRU_TAG[arm]} cannot be read ({e!r})")
    for ds, names in test_folders(selected).items():
        for n in names:
            if not S18.complete(P_.runs_root / ds / n):
                out.append(f"{n}: not complete (metrics.json / preds.npz)")
    return out, selected


def step12_read(P_: Paths) -> dict[str, Any]:
    """The rows of the step-12 collector for the twins (every start and seed) and the section-33 verdicts."""
    rows: dict[str, list[dict[str, Any]]] = {"rwth": [], "hust": []}
    with patched(TREP, load_run=test_loader):
        for ds, variants in STEP12_ROWS.items():
            for v in variants:
                for init in INITS:
                    for seed in SEEDS:
                        rows[ds].append(TREP.summarize_run(P_.runs_root / ds / folder_name(v, STEP12_FOLD[ds], init,
                                                                                           seed)))
    g = {ds: TREP.group(r) for ds, r in rows.items()}
    l1, j1 = TREP.rwth_table(g["rwth"], False, "paper")
    l2, j2 = TREP.hust_table(g["hust"], False)
    lp = lptn_row(P_.step12_json)
    lv1, v1 = TA.rwth_verdicts(j1["rows"], "paper")
    lv2, v2 = TA.hust_verdicts(list(j2["rows"]) + [lp])
    return {"rwth_paper": j1, "hust_released": j2, "verdicts_rwth_paper": v1, "verdicts_hust_released": v2,
            "lptn_row": {"source": rel(P_.step12_json) + " hust_released.rows (stored; not re-read)", "row": lp},
            "md": l1 + l2 + lv1 + lv2}


def ten_output(s12: Mapping[str, Any]) -> dict[str, Any]:
    """The numbers of the ten-output sentence (lsq start): node-mean MSE and rotor MSE of the hust10 twin against the
    published LSTM, with the section-33 words."""
    row = next(r for r in s12["hust_released"]["rows"] if r["variant"] == TWIN_HUST10 and r["init"] == "oracle")
    v = next(x for x in s12["verdicts_hust_released"] if x["variant"] == TWIN_HUST10 and x["init"] == "oracle")
    return {"variant": TWIN_HUST10, "init": "oracle", "n_nodes": row["n_nodes"],
            "node_mean_mse": row["node_mean_mse"], "rotor_mse": row["nodes"]["rotor"]["mse"],
            "published_node_mean_mse": TA.HUST_PUB["node_mean_mse"], "published_rotor_mse": TA.HUST_PUB["rotor/mse"],
            "verdict_node_mean_mse": v["verdicts"]["paper"].get("node_mean_mse"),
            "verdict_rotor_mse": v["verdicts"]["paper"].get("rotor/mse")}


def test_markdown(rec: Mapping[str, Any], md12: Sequence[str], md18: str | None) -> str:
    t = rec["ten_output"]
    L = ["# Step 25 (plan 71.14, 71.20): the test read of the headline-form twins (once)", "",
         f"Read once, {rec['time']}, on host `{rec['host']}`, by `{rec['command']}`; the marker `{rec['marker']}` was "
         f"written ({rec['marker_time']}) before the first prediction file was opened. Twin runs `{rec['runs_root']}`. "
         "RWTH fold `paper` (test cycles 32 + 34), HUST fold `released` (test sessions 6 + 15); seeds 0-2, mean +- "
         "sd (ddof 0). The rows of the twins of v3d-rwth-A, v3d-rwth-S1, v3d-hust4 and v3d-hust10 by the functions "
         "of the step-12 collector, every start; verdicts against the published numbers by the rule of section 33 "
         "(lsq is the comparable start). The shipped third-order network is the stored row of step 12.", "",
         "## The step-12 rows of the twins", ""]
    L += list(md12)
    lp = rec["step12"]["lptn_row"]["row"]["nodes"]["rotor"]
    L += ["", f"Shipped third-order network on 6 + 15 (stored row of step 12, not re-read): rotor MSE "
              f"{lp['mse']['mean']:.2f} K^2, L-inf {lp['linf']['mean']:.2f} K.", "",
          "## The ten-output sentence", "",
          f"- {t['variant']} (lsq): node-mean MSE {_ms_text(t['node_mean_mse'])} K^2 against "
          f"{t['published_node_mean_mse']:.2f} (published LSTM): **{t['verdict_node_mean_mse']}**; rotor MSE "
          f"{_ms_text(t['rotor_mse'])} K^2 against {t['published_rotor_mse']:.2f}: **{t['verdict_rotor_mse']}**.", "",
          "## The arm selected by the dev read (plan 38.4)", ""]
    if md18 is None:
        L.append("Null outcome of the dev read: no arm was read on test, and no fold-paper folder of an arm was opened.")
    else:
        L.append(demote(md18))
    return "\n".join(L)


def _ms_text(d: Mapping[str, Any], nd: int = 2) -> str:
    m = _num(d.get("mean"))
    s = _num(d.get("std", d.get("sd")))
    if not math.isfinite(m):
        return "n/a"
    return f"{m:.{nd}f}" + (f" +- {s:.{nd}f}" if math.isfinite(s) else "")


def cmd_test(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    P_ = paths_of(args)
    problems, selected = test_problems(P_)
    if problems:
        _report("test", problems)
        return 1
    folders = test_folders(selected)
    mk = marker_doc(P_, "test", "plan 71.14 / 71.20 stage 3: the test read of the twins", argv,
                    dev_record=rel(P_.out("dev", "json")), selected_arms=list(selected), folders=folders)
    try:
        create_marker(P_.marker("test"), mk)
    except MarkerExists as e:
        log(f"[test] REFUSED: {e}")
        return 1
    log(f"[test] marker {rel(P_.marker('test'))} written ({mk['time']}); the read starts")
    s12 = step12_read(P_)
    md12 = s12.pop("md")
    r18, md18 = None, None
    if selected:
        with step18_twins(GRU_JSON=P_.baselines_json, load_run=test_loader):
            r18 = S18.test_read(P_.runs_root / "rwth", list(selected))
            r18["runs_root"] = rel(P_.runs_root / "rwth")
            md18 = S18.test_markdown(r18)
    rec = {"plan": "71.14 'The later reads' and 71.20 stage 3 (test): sections 33 and 38.4 on the twins",
           "stage": "test", "time": stamp(), "host": mk["host"], "command": mk["command"],
           "marker": rel(P_.marker("test")), "marker_time": mk["time"], "runs_root": rel(P_.runs_root),
           "dev_record": rel(P_.out("dev", "json")), "selected_arms": list(selected), "folders_read": folders,
           "baselines_json": rel(P_.baselines_json), "step12": s12, "ten_output": ten_output(s12),
           "step18_test": r18}
    md = test_markdown(rec, md12, md18)
    write_record(P_, "test", rec, md)
    print(to_ascii(md), flush=True)
    log(f"[test] -> {rel(P_.out('test', 'json'))}, {rel(P_.out('test', 'md'))}")
    return 0


# ----------------------------------------------------------------------------------------------
# verdicts (stage 4): no file of a run is opened
# ----------------------------------------------------------------------------------------------
#: the words of the submitted retrained-baselines table ("indistinguishable" printed as "tie")
PAPER_WORD: dict[str, str] = {P.BETTER: "better", P.WORSE: "worse", P.SAME: "tie", P.NA: "n/a"}
NOT_SUBMITTED = "not in the submitted paper"

# The submitted cells, copied from paper/symmetry/main.tex (tab:transfer, tab:transferretrained, tab:rwthoof and the
# paragraphs around them). Values as printed: (mean, sd or None, worst, sd or None).
SUBMITTED_TRANSFER: dict[tuple[str, str], tuple[float, float | None, float, float | None]] = {
    ("RWTH", "SFAN v3d, sensor-free"): (1.55, 0.19, 3.50, 0.09),
    ("RWTH", "SFAN v3d, with the winding sensor"): (1.47, 0.33, 3.46, 0.51),
    ("RWTH", "SFAN v3d, winding sensor and innovation correction"): (0.61, 0.03, 2.58, 0.01),
    ("RWTH", "TNN, reads the measured winding temperature (published)"): (1.56, 0.71, 6.18, 1.78),
    ("RWTH", "grey-box network (published)"): (1.22, None, 5.05, None),
    ("HUST", "SFAN v3d, four outputs"): (2.40, 0.27, 3.85, 0.12),
    ("HUST", "shipped third-order network, same sessions"): (5.95, None, 7.32, None),
    ("HUST", "LPTN-informed LSTM, its authors' own test cycle (published)"): (4.04, None, 4.70, None),
}
SUBMITTED_TRANSFER_BOLD: dict[tuple[str, str], str | None] = {
    ("RWTH", "mean_error"): "SFAN v3d, winding sensor and innovation correction",
    ("RWTH", "worst_case"): "SFAN v3d, winding sensor and innovation correction",
    ("HUST", "mean_error"): "SFAN v3d, four outputs", ("HUST", "worst_case"): "SFAN v3d, four outputs"}
SUBMITTED_ARM_LABEL = "SFAN v3d, winding sensor and innovation correction"          # the submitted arm: S1S3
RETRAINED_BLOCKS: tuple[tuple[str, str], ...] = (("rwthA", "rwth"), ("rwthS1", "rwth"), ("hust4", "hust"))
START_CLASSES: tuple[str, ...] = ("oracle", "cold")
#: (column label as printed, the stored rows of its verdict cell, the stored rows of its printed values); a variant
#: None = the start class (the TCN's variant is its start).
# CHOICE: the random-forest column prints one value (the tuned forest is the fixed one): its verdict cell
# combines both stored rows, its value for the bold rule is the fixed row; the gradient-boosting column prints both.
RETRAINED_COLUMNS: tuple[tuple[str, tuple[tuple[str, str | None], ...], tuple[tuple[str, str | None], ...]], ...] = (
    ("GRU, fixed recipe", (("gru", "ref"),), (("gru", "ref"),)),
    ("GRU, Paderborn-tuned", (("gru", "hpobest"),), (("gru", "hpobest"),)),
    ("LSTM, fixed recipe", (("lstm", "ref"),), (("lstm", "ref"),)),
    ("LSTM, Paderborn-tuned (width 55)", (("lstm", "hpobest"),), (("lstm", "hpobest"),)),
    ("raw-input TCN", (("tcn", None),), (("tcn", None),)),
    ("EWMA-TCN", (("ewma_tcn", "tpel"),), (("ewma_tcn", "tpel"),)),
    ("random forest", (("rf", "ref"), ("rf", "tuned")), (("rf", "ref"),)),
    ("gradient boosting, fixed / searched", (("hgb", "ref"), ("hgb", "tuned")), (("hgb", "ref"), ("hgb", "tuned"))),
)
SUBMITTED_RETRAINED_SFAN: dict[tuple[str, str], tuple[float, float, float, float]] = {
    ("rwthA", "oracle"): (1.55, 0.19, 3.50, 0.09), ("rwthA", "cold"): (1.87, 0.03, 4.77, 0.16),
    ("rwthS1", "oracle"): (1.47, 0.33, 3.46, 0.51), ("rwthS1", "cold"): (1.81, 0.23, 3.84, 0.27),
    ("hust4", "oracle"): (2.40, 0.27, 3.85, 0.12), ("hust4", "cold"): (4.23, 0.28, 4.91, 0.13)}
SUBMITTED_RETRAINED_ARM: dict[tuple[str, str], tuple[float, float, float, float]] = {
    ("rwthS1", "oracle"): (0.61, 0.03, 2.58, 0.01), ("rwthS1", "cold"): (0.64, 0.03, 3.42, 0.04)}
SUBMITTED_ARM_VERDICT: dict[tuple[str, str], str] = {("rwthS1", "oracle"): "better / tie",
                                                     ("rwthS1", "cold"): "tie / better"}
_G, _GT, _L, _LT, _T = ("GRU, fixed recipe", "GRU, Paderborn-tuned", "LSTM, fixed recipe",
                        "LSTM, Paderborn-tuned (width 55)", "raw-input TCN")
_E, _R, _H = "EWMA-TCN", "random forest", "gradient boosting, fixed / searched"
SUBMITTED_RETRAINED_VERDICT: dict[tuple[str, str, str], str] = {
    ("rwthA", "oracle", _G): "better / tie", ("rwthA", "oracle", _GT): "better / tie",
    ("rwthA", "oracle", _L): "tie / worse", ("rwthA", "oracle", _LT): "better / worse",
    ("rwthA", "oracle", _T): "better / worse",
    ("rwthA", "cold", _G): "better / worse", ("rwthA", "cold", _GT): "better / worse",
    ("rwthA", "cold", _L): "better / worse", ("rwthA", "cold", _LT): "better / worse",
    ("rwthA", "cold", _T): "better / worse", ("rwthA", "cold", _R): "worse / worse",
    ("rwthA", "cold", _H): "worse / worse",
    ("rwthS1", "oracle", _G): "better / better", ("rwthS1", "oracle", _GT): "better / better",
    ("rwthS1", "oracle", _L): "better / tie", ("rwthS1", "oracle", _LT): "better / worse",
    ("rwthS1", "oracle", _T): "tie / worse",
    ("rwthS1", "cold", _G): "better / worse", ("rwthS1", "cold", _GT): "better / worse",
    ("rwthS1", "cold", _L): "better / worse", ("rwthS1", "cold", _LT): "better / worse",
    ("rwthS1", "cold", _T): "better / worse",
    ("hust4", "oracle", _G): "worse / worse", ("hust4", "oracle", _GT): "worse / worse",
    ("hust4", "oracle", _L): "worse / worse", ("hust4", "oracle", _LT): "tie / worse",
    ("hust4", "oracle", _T): "worse / worse",
    ("hust4", "cold", _G): "worse / worse", ("hust4", "cold", _GT): "worse / worse",
    ("hust4", "cold", _L): "worse / worse", ("hust4", "cold", _LT): "worse / worse",
    ("hust4", "cold", _T): "worse / worse", ("hust4", "cold", _E): "worse / worse",
    ("hust4", "cold", _R): "worse / worse", ("hust4", "cold", _H): "worse / worse"}
SUBMITTED_RETRAINED_BOLD: dict[tuple[str, str, str], str | None] = {
    ("rwthA", "oracle", "mean_error"): None, ("rwthA", "oracle", "worst_case"): None,
    ("rwthA", "cold", "mean_error"): None, ("rwthA", "cold", "worst_case"): "SFAN v3d",
    ("rwthS1", "oracle", "mean_error"): SUBMITTED_ARM_LABEL, ("rwthS1", "oracle", "worst_case"): None,
    ("rwthS1", "cold", "mean_error"): None, ("rwthS1", "cold", "worst_case"): SUBMITTED_ARM_LABEL,
    ("hust4", "oracle", "mean_error"): None, ("hust4", "oracle", "worst_case"): "SFAN v3d",
    ("hust4", "cold", "mean_error"): "SFAN v3d", ("hust4", "cold", "worst_case"): "SFAN v3d"}
#: the level-anchoring paragraph: cv pool rotor MSE (lsq), the selection statuses, the learned constants
SUBMITTED_ANCHORING: dict[str, Any] = {
    "cv_mse": {twin_of("v3d-rwth-S1"): (2.31, 0.47), TWIN_S1S3: (0.88, 0.40), twin_of("v3d-rwth-S3"): (0.89, 0.31),
               twin_of("v3d-rwth-A2"): (2.39, None), twin_of("v3d-rwth-A"): (2.97, None)},
    "a2_mse_threshold": 0.91,
    "status": {TWIN_S1S3: "passes", twin_of("v3d-rwth-S3"): "passes_not_read", twin_of("v3d-rwth-A2"): "not_better"},
    "selected": [TWIN_S1S3],
    "s1s3_tau_s": "174-229", "s1s3_gain_at_phi0": "0.84-0.91"}
#: the innovation row in the level-anchoring paragraph beyond the table cells (lsq): RMSE, bias 32 / 34, stator MAE
SUBMITTED_ARM_TEXT: dict[str, str] = {"rmse": "0.74 +- 0.03", "bias_32": "+0.00", "bias_34": "+0.31",
                                      "stator_mae": "1.68"}
SUBMITTED_TEN_OUTPUT: dict[str, str] = {"node_mean_mse": "1.84", "verdict_node_mean_mse": "better",
                                        "verdict_rotor_mse": "worse"}
SUBMITTED_RWTHOOF: dict[str, dict[str, Any]] = {
    "sfan": {"mae": "1.355 +- 0.002", "worst": "6.05 +- 0.32", "level_sd": "1.47"},
    "gru-ref": {"mae": "1.323 +- 0.061", "worst": "9.57 +- 2.29", "pair": "+0.032 (-0.327 to +0.374)",
                "lower": "17 of 33", "verdict_mae": "indistinguishable", "verdict_worst": "worse", "level_sd": "1.53",
                "r": "0.40"},
    "gru-hpobest": {"mae": "1.294 +- 0.043", "worst": "7.88 +- 0.58", "pair": "-0.038 (-0.396 to +0.293)",
                    "lower": "15 of 33", "verdict_mae": "better", "verdict_worst": "worse", "level_sd": "1.40",
                    "r": "0.36"}}
SUBMITTED_RWTHOOF_OUTCOME = "does not hold"


def _num(x: Any) -> float:
    """A stored value as a float (null in a JSON record = a non-finite value)."""
    try:
        return math.nan if x is None else float(x)
    except (TypeError, ValueError):
        return math.nan


def fmt_ms(mean: Any, sd: Any, nd: int = 2) -> str:
    """'m +- s' with ``nd`` decimals ('m' alone when ``sd`` is None or not finite; 'n/a' when ``mean`` is not)."""
    m, s = _num(mean), _num(sd)
    if not math.isfinite(m):
        return "n/a"
    return f"{m:.{nd}f}" + (f" +- {s:.{nd}f}" if math.isfinite(s) else "")


def cell(name: str, new: str, submitted: str | None, **extra: Any) -> dict[str, Any]:
    sub = NOT_SUBMITTED if submitted is None else submitted
    return {"cell": name, "new": new, "submitted": sub, "same": new == sub, **extra}


def bold_of(items: Sequence[tuple[str, Any, Any]]) -> str | None:
    """The captions' bold rule: the label of the lowest value whose margin over every other value of the block / row
    exceeds the larger sd of each pair; None when no value qualifies."""
    # CHOICE: tab:transfer's "seed spread" is read as tab:transferretrained's "larger seed sd of each pair"; a value
    # printed without a sd counts sd 0; a non-finite value (a failed cell) gives 'n/a'.
    vals = [(lab, _num(m), 0.0 if not math.isfinite(_num(s)) else _num(s)) for lab, m, s in items]
    if not vals or any(not math.isfinite(m) for _, m, _ in vals):
        return "n/a"
    i = min(range(len(vals)), key=lambda k: vals[k][1])
    lab, m, s = vals[i]
    ok = all(vals[j][1] - m > max(s, vals[j][2]) for j in range(len(vals)) if j != i)
    return lab if ok else None


def combine(words: Mapping[str, str]) -> str:
    """One word when every stored row of a column gives it, else 'mixed (row: word; ...)'."""
    u = list(dict.fromkeys(words.values()))
    return u[0] if len(u) == 1 else "mixed (" + "; ".join(f"{k}: {w}" for k, w in words.items()) + ")"


def step12_row(test_rec: Mapping[str, Any], ds: str, variant: str, init: str) -> Mapping[str, Any]:
    key = "rwth_paper" if ds == "rwth" else "hust_released"
    hits = [r for r in test_rec["step12"][key]["rows"]
            if r.get("variant") == variant and r.get("init") == init and str(r.get("model", "")).startswith("SFAN")]
    if len(hits) != 1:
        raise ValueError(f"the test record has {len(hits)} rows of SFAN {variant} / {init} ({key})")
    return hits[0]


def sfan_stats(row: Mapping[str, Any], ds: str) -> dict[str, Mapping[str, Any]]:
    """The SFAN comparison values of a step-12 row in the keys of the stored baseline rows (the ``vals`` of
    ``baselines_collect.transfer_sfan``)."""
    if ds == "rwth":
        r, s = row["rotor"], row["stator"]
        return {"rotor_mae": r["mae"], "rotor_rmse": r["rmse"], "rotor_linf": r["linf"], "rotor_mse": r["mse"],
                "stator_mae": s["mae"], "stator_linf": s["linf"]}
    n = row["nodes"]
    return {"rotor_mse": n["rotor"]["mse"], "rotor_linf": n["rotor"]["linf"], "rotor_mae": n["rotor"]["mae"],
            "node_mean_mse": row["node_mean_mse"], "node_max_linf": row["node_max_linf"]}


def larger_sd(row_values: Sequence[Any], sfan: Mapping[str, Any]) -> dict[str, Any]:
    """``pilot.compare(baseline per-seed values, SFAN per-seed values)``, as ``baselines_collect.transfer_read_rows``."""
    # CHOICE: an SFAN cell with a failed seed or fewer than three values gives 'n/a' (the record's compare would run
    # on the surviving seeds, which the step-12 table refuses to average).
    vals = list(sfan.get("values") or [])
    if int(sfan.get("n_failed") or 0) or len(vals) != len(SEEDS):
        return {"class": P.NA, "note": "the SFAN cell has a failed or missing seed"}
    return P.compare([_num(x) for x in row_values], [_num(x) for x in vals])


def _row_key(tag: str, cls: str, variant: str | None, start: str) -> str:
    return f"{tag}/{cls}/{variant if variant is not None else start}/{start}"


def arm_label(arm: str) -> str:
    return SUBMITTED_ARM_LABEL if arm == TWIN_S1S3 else f"SFAN v3d, arm {arm}"


def transfer_section(test_rec: Mapping[str, Any]) -> dict[str, Any]:
    """tab:transfer: every SFAN cell (new, submitted) and the bold marks of both blocks."""
    pub_r = TREP.PUBLISHED["rwth"]
    tnn = next(v for k, v in pub_r.items() if k.startswith("TNN-VN ("))
    grey = next(v for k, v in pub_r.items() if k.startswith("grey-box"))
    lstm = next(v for k, v in TREP.PUBLISHED["hust"].items() if k.startswith("LPTN-informed LSTM"))
    lp = test_rec["step12"]["lptn_row"]["row"]["nodes"]["rotor"]
    rows: list[tuple[str, str, Any, Any, Any, Any, bool]] = []      # block, label, m, s, w, ws, SFAN
    for label, v in (("SFAN v3d, sensor-free", STEP12_ROWS["rwth"][0]),
                     ("SFAN v3d, with the winding sensor", STEP12_ROWS["rwth"][1])):
        ro = step12_row(test_rec, "rwth", v, "oracle")["rotor"]
        rows.append(("RWTH", label, ro["mae"]["mean"], ro["mae"]["std"], ro["linf"]["mean"], ro["linf"]["std"], True))
    s18 = test_rec.get("step18_test") or {}
    for arm in test_rec.get("selected_arms") or []:
        a = s18["arms"][arm]["rows"][f"{arm}/oracle"]
        rows.append(("RWTH", arm_label(arm), a["mae"]["mean"], a["mae"]["sd"], a["linf"]["mean"], a["linf"]["sd"],
                     True))
    rows += [("RWTH", "TNN, reads the measured winding temperature (published)", tnn["mae"][0], tnn["mae"][1],
              tnn["linf"][0], tnn["linf"][1], False),
             ("RWTH", "grey-box network (published)", grey["mae"][0], grey["mae"][1], grey["linf"][0], grey["linf"][1],
              False)]
    h4 = step12_row(test_rec, "hust", STEP12_ROWS["hust"][0], "oracle")["nodes"]["rotor"]
    rows += [("HUST", "SFAN v3d, four outputs", h4["mse"]["mean"], h4["mse"]["std"], h4["linf"]["mean"],
              h4["linf"]["std"], True),
             ("HUST", "shipped third-order network, same sessions", lp["mse"]["mean"], None, lp["linf"]["mean"], None,
              False),
             ("HUST", "LPTN-informed LSTM, its authors' own test cycle (published)", lstm["rotor"][0], None,
              lstm["rotor"][1], None, False)]
    cells = []
    for block, label, m, s, w, ws, is_sfan in rows:
        if not is_sfan:
            continue
        sub = SUBMITTED_TRANSFER.get((block, label))
        cells.append(cell(f"{block} | {label} | mean error", fmt_ms(m, s), None if sub is None else fmt_ms(sub[0],
                                                                                                          sub[1])))
        cells.append(cell(f"{block} | {label} | worst case", fmt_ms(w, ws), None if sub is None else fmt_ms(sub[2],
                                                                                                           sub[3])))
    bold = {}
    for block in ("RWTH", "HUST"):
        for metric, (im, isd) in (("mean_error", (2, 3)), ("worst_case", (4, 5))):
            items = [(r[1], r[im], r[isd]) for r in rows if r[0] == block]
            new, sub = bold_of(items), SUBMITTED_TRANSFER_BOLD[(block, metric)]
            bold[f"{block} | {metric}"] = {"new": new, "submitted": sub, "same": new == sub}
    return {"cells": cells, "bold": bold,
            "rows": [{"block": r[0], "row": r[1], "mean": r[2], "sd": r[3], "worst": r[4], "worst_sd": r[5],
                      "sfan": r[6]} for r in rows]}


def sec33_section(test_rec: Mapping[str, Any], step12_doc: Mapping[str, Any] | None,
                  step18_doc: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The section-33 verdict words of the twins (from the test record, computed there by ``rwth_verdicts`` /
    ``hust_verdicts`` / ``18_rwth_anchoring.test_read``) beside the signed-residue record's words."""
    an = (step12_doc or {}).get("analyses") or {}
    old_r = {(v["variant"], v["init"]): v["verdicts"] for v in an.get("verdicts_rwth_paper") or []}
    old_h = {(v["variant"], v["init"]): v["verdicts"] for v in an.get("verdicts_hust_released") or []}
    out = []
    for v in test_rec["step12"]["verdicts_rwth_paper"]:
        rec = old_r.get((RPOS_TWIN_OF.get(v["variant"]), v["init"])) or {}
        for name, d in v["verdicts"].items():
            for k, w in d.items():
                out.append({"row": f"{v['variant']} / {v['init']}", "against": name, "metric": k, "new": w,
                            "record_signed": (rec.get(name) or {}).get(k), "same": w == (rec.get(name) or {}).get(k)})
    for v in test_rec["step12"]["verdicts_hust_released"]:
        rec = old_h.get((RPOS_TWIN_OF.get(v["variant"]), v["init"])) or {}
        for src, d in v["verdicts"].items():
            for k, w in d.items():
                out.append({"row": f"{v['variant']} / {v['init']}", "against": src, "metric": k, "new": w,
                            "record_signed": (rec.get(src) or {}).get(k), "same": w == (rec.get(src) or {}).get(k)})
    old18 = (step18_doc or {}).get("arms") or {}
    for arm, a in ((test_rec.get("step18_test") or {}).get("arms") or {}).items():
        rec = ((old18.get(RPOS_TWIN_OF.get(arm)) or {}).get("verdicts") or {}).get("oracle", {}).get("vs_published")
        for name, d in a["verdicts"]["oracle"].get("vs_published", {}).items():
            for k, w in d.items():
                ow = ((rec or {}).get(name) or {}).get(k)
                out.append({"row": f"{arm} / oracle", "against": name, "metric": k, "new": w, "record_signed": ow,
                            "same": w == ow})
    return out


def retrained_section(test_rec: Mapping[str, Any], base_doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    """tab:transferretrained, cell by cell: the SFAN cells, every verdict of a baseline against the twin SFAN cell of
    its start class (larger-sd rule, ``pilot.compare`` on the stored per-seed values of 37.5), the arm column (its
    ``vs_gru`` verdicts of the test record) and the bold marks."""
    flat: dict[str, Any] = {}
    for D in base_doc["datasets"].values():
        for C in D["classes"].values():
            flat.update(C["rows"])
    arms = list(test_rec.get("selected_arms") or [])
    s18 = test_rec.get("step18_test") or {}
    out = []
    for tag, ds in RETRAINED_BLOCKS:
        variant = twin_of(BC.TRANSFER_SFAN_VARIANT[tag])
        primary = BC.TRANSFER_PRIMARY[ds]
        judged = primary + BC.TRANSFER_SECONDARY[ds]
        for start in START_CLASSES:
            init = BC.TRANSFER_SFAN_INITS[BC.TRANSFER_COMPARATOR[start]][0]
            sf = sfan_stats(step12_row(test_rec, ds, variant, init), ds)
            sub = SUBMITTED_RETRAINED_SFAN[(tag, start)]
            blk: dict[str, Any] = {
                "block": tag, "start_class": start, "sfan_variant": variant, "sfan_init": init,
                "sfan_cells": [cell(f"{tag} | {start} | SFAN v3d | mean error",
                                    fmt_ms(sf[primary[0]]["mean"], sf[primary[0]]["std"]), fmt_ms(sub[0], sub[1])),
                               cell(f"{tag} | {start} | SFAN v3d | worst case",
                                    fmt_ms(sf[primary[1]]["mean"], sf[primary[1]]["std"]), fmt_ms(sub[2], sub[3]))],
                "columns": [], "arms": [], "bold": {}}
            items = {k: [("SFAN v3d", sf[k]["mean"], sf[k]["std"])] for k in primary}
            for label, vkeys, bkeys in RETRAINED_COLUMNS:
                keys = [_row_key(tag, c, v, start) for c, v in vkeys]
                if not all(k in flat for k in keys):
                    continue
                per = {k: {m: larger_sd(flat[k]["test"][m]["values"], sf[m]) for m in judged} for k in keys}
                new = " / ".join(combine({k: PAPER_WORD[per[k][m]["class"]] for k in keys}) for m in primary)
                old = " / ".join(combine({k: PAPER_WORD[flat[k]["verdicts"][m]["class"]] for k in keys})
                                 for m in primary)
                blk["columns"].append(cell(f"{tag} | {start} | {label} | verdict (mean / worst)", new,
                                           SUBMITTED_RETRAINED_VERDICT.get((tag, start, label)), rows=keys,
                                           record_signed=old, verdicts=per))
                for c, v in bkeys:
                    e = flat[_row_key(tag, c, v, start)]
                    lab = label if len(bkeys) == 1 else f"{label} [{v}]"
                    for m in primary:
                        items[m].append((lab, e["test"][m]["mean"], e["test"][m]["sd"]))
            for arm in arms:
                if TWIN_GRU_TAG.get(arm) != tag:
                    continue
                a = s18["arms"][arm]
                ar = a["rows"][f"{arm}/{init}"]
                vs = a["verdicts"][init]["vs_gru"]
                # CHOICE: the arm's one verdict cell against "the GRU columns of its start class" is the common word of
                # the two GRU recipes, "mixed (ref: ...; hpobest: ...)" when they differ.
                new = " / ".join(combine({rc: PAPER_WORD.get(vs[rc][k]["class"], vs[rc][k]["class"]) for rc in vs})
                                 for k in ("mae", "linf"))
                own = arm == TWIN_S1S3
                sa = SUBMITTED_RETRAINED_ARM.get((tag, start)) if own else None
                blk["arms"].append({"arm": arm, "cells": [
                    cell(f"{tag} | {start} | {arm_label(arm)} | mean error", fmt_ms(ar["mae"]["mean"], ar["mae"]["sd"]),
                         None if sa is None else fmt_ms(sa[0], sa[1])),
                    cell(f"{tag} | {start} | {arm_label(arm)} | worst case", fmt_ms(ar["linf"]["mean"], ar["linf"]["sd"]),
                         None if sa is None else fmt_ms(sa[2], sa[3])),
                    cell(f"{tag} | {start} | {arm_label(arm)} | verdict against the GRU columns (mean / worst)", new,
                         SUBMITTED_ARM_VERDICT.get((tag, start)) if own else None, vs_gru=vs)]})
                items[primary[0]].append((arm_label(arm), ar["mae"]["mean"], ar["mae"]["sd"]))
                items[primary[1]].append((arm_label(arm), ar["linf"]["mean"], ar["linf"]["sd"]))
            for m, lab in zip(primary, ("mean_error", "worst_case")):
                new_b, sub_b = bold_of(items[m]), SUBMITTED_RETRAINED_BOLD[(tag, start, lab)]
                blk["bold"][lab] = {"new": new_b, "submitted": sub_b, "same": new_b == sub_b}
            out.append(blk)
    return out


def arm_text_section(test_rec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The innovation row of the level-anchoring paragraph beyond the table cells (lsq): RMSE, bias 32 / 34, stator
    MAE (submitted values for v3d-rwth-S1S3 only)."""
    out = []
    for arm, a in ((test_rec.get("step18_test") or {}).get("arms") or {}).items():
        r = a["rows"][f"{arm}/oracle"]
        own = arm == TWIN_S1S3
        out += [cell(f"{arm} | lsq | RMSE", fmt_ms(r["rmse"]["mean"], r["rmse"]["sd"]),
                     SUBMITTED_ARM_TEXT["rmse"] if own else None),
                cell(f"{arm} | lsq | bias 32", f"{_num(r['bias_32']['mean']):+.2f}",
                     SUBMITTED_ARM_TEXT["bias_32"] if own else None),
                cell(f"{arm} | lsq | bias 34", f"{_num(r['bias_34']['mean']):+.2f}",
                     SUBMITTED_ARM_TEXT["bias_34"] if own else None),
                cell(f"{arm} | lsq | stator MAE", f"{_num(r['stator_mae']['mean']):.2f}",
                     SUBMITTED_ARM_TEXT["stator_mae"] if own else None)]
    return out


def anchoring_section(dev: Mapping[str, Any]) -> dict[str, Any]:
    """The level-anchoring paragraph: cv pool rotor MSE (lsq), the selection statuses and arms, the learned
    constants of the innovation arm."""
    cv = dev["step18_dev"]["cv"]
    sel = dev["selection"]
    cells = []
    for v, sub in SUBMITTED_ANCHORING["cv_mse"].items():
        m = (cv.get(v) or {}).get("oracle", {}).get("mse") or {}
        cells.append(cell(f"cv pool | {v} | rotor MSE (lsq)", fmt_ms(m.get("mean"), m.get("sd") if sub[1] is not None
                                                                     else None), fmt_ms(sub[0], sub[1])))
    a2 = (sel["arms"].get(twin_of("v3d-rwth-A2")) or {}).get("mse") or {}
    cells.append(cell("cv pool | A2 against A | MSE threshold", fmt_ms(a2.get("threshold"), None),
                      fmt_ms(SUBMITTED_ANCHORING["a2_mse_threshold"], None)))
    for arm, sub in SUBMITTED_ANCHORING["status"].items():
        st = str((sel["arms"].get(arm) or {}).get("status"))
        cells.append(cell(f"selection | {arm} | status", st.split(" ")[0], sub, full_status=st))
    cells.append(cell("selection | selected arms", ", ".join(sel["selected"]) or "none (null outcome)",
                      ", ".join(SUBMITTED_ANCHORING["selected"])))
    lc = (dev["step18_dev"].get("learned_constants") or {}).get(TWIN_S1S3) or []
    taus = [_num(c.get("tau_inn_s")) for c in lc if "tau_inn_s" in c]
    gains = [_num(c.get("gain_at_phi0")) for c in lc if "gain_at_phi0" in c]
    cells.append(cell(f"learned constants | {TWIN_S1S3} | tau [s]",
                      f"{min(taus):.0f}-{max(taus):.0f}" if taus else "n/a", SUBMITTED_ANCHORING["s1s3_tau_s"]))
    cells.append(cell(f"learned constants | {TWIN_S1S3} | G at phi = 0",
                      f"{min(gains):.2f}-{max(gains):.2f}" if gains else "n/a",
                      SUBMITTED_ANCHORING["s1s3_gain_at_phi0"]))
    return {"cells": cells, "setpoint_bias": dev["step18_dev"].get("setpoint_bias")}


def rwthoof_section(dev: Mapping[str, Any]) -> dict[str, Any]:
    """tab:rwthoof and its paragraph from the dev record's step-20 analysis."""
    a = dev["step20_oof"]["analysis"]
    cells = []
    for row, sub in SUBMITTED_RWTHOOF.items():
        s1 = a["signal1"][row]
        cells.append(cell(f"{row} | rotor MAE", fmt_ms(s1["mae"]["mean"], s1["mae"]["sd"], 3), sub["mae"]))
        cells.append(cell(f"{row} | worst case", fmt_ms(s1["worst"]["mean"], s1["worst"]["sd"], 2), sub["worst"]))
        cells.append(cell(f"{row} | sd of the per-cycle mean residual", f"{_num(a['signal3']['sd'][row]):.2f}",
                          sub["level_sd"]))
        if row == S20.SFAN_ROW:
            continue
        v, b, l3 = a["verdicts"][row], a["signal2"][row], a["signal3"]["vs_sfan"][row]
        cells.append(cell(f"{row} | verdict MAE", str(v["mae"]["class"]), sub["verdict_mae"]))
        cells.append(cell(f"{row} | verdict worst case", str(v["worst"]["class"]), sub["verdict_worst"]))
        cells.append(cell(f"{row} | cycle-paired MAE difference",
                          f"{_num(b['mean']):+.3f} ({_num(b['lo']):+.3f} to {_num(b['hi']):+.3f})", sub["pair"]))
        cells.append(cell(f"{row} | cycles on which the GRU is lower",
                          f"{b['n_gru_lower']} of {b['n_cycles']}", sub["lower"]))
        cells.append(cell(f"{row} | Pearson r with SFAN", f"{_num(l3['pearson_r']):.2f}", sub["r"]))
    cells.append(cell("outcome", str(a["outcome"]["label"]), SUBMITTED_RWTHOOF_OUTCOME))
    r2 = [_num(a["signal4"][row][k]["r2"]) for row in a["signal4"] for k in ("start_offsets", "input_statistics")]
    r2 = [x for x in r2 if math.isfinite(x)]
    return {"cells": cells, "max_loo_r2": max(r2) if r2 else None, "submitted_max_loo_r2": "at most 0.05"}


def ten_output_section(test_rec: Mapping[str, Any]) -> list[dict[str, Any]]:
    t = test_rec["ten_output"]
    return [cell("hust10 | node-mean MSE (lsq)", f"{_num(t['node_mean_mse']['mean']):.2f}",
                 SUBMITTED_TEN_OUTPUT["node_mean_mse"]),
            cell("hust10 | verdict node-mean MSE against the LSTM", str(t["verdict_node_mean_mse"]),
                 SUBMITTED_TEN_OUTPUT["verdict_node_mean_mse"]),
            cell("hust10 | verdict rotor MSE against the LSTM", str(t["verdict_rotor_mse"]),
                 SUBMITTED_TEN_OUTPUT["verdict_rotor_mse"])]


def verdicts_problems(P_: Paths) -> list[str]:
    out = []
    for stage in ("dev", "test"):
        if not (P_.marker(stage).exists() and P_.out(stage, "json").exists()):
            out.append(f"the {stage} record ({rel(P_.out(stage, 'json'))} with its marker) does not exist")
    if not P_.baselines_json.is_file():
        out.append(f"{rel(P_.baselines_json)}: missing (the stored baseline rows of 37.5)")
    return out


def _all_cells(rec: Mapping[str, Any]) -> list[dict[str, Any]]:
    cells = list(rec["tab_transfer"]["cells"])
    for b in rec["tab_transferretrained"]:
        cells += b["sfan_cells"] + b["columns"] + [c for a in b["arms"] for c in a["cells"]]
    cells += rec["innovation_text"] + rec["ten_output"] + rec["level_anchoring"]["cells"] + rec["tab_rwthoof"]["cells"]
    return cells


def _all_bold(rec: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    out = [(f"tab:transfer | {k}", v) for k, v in rec["tab_transfer"]["bold"].items()]
    for b in rec["tab_transferretrained"]:
        out += [(f"tab:transferretrained | {b['block']} | {b['start_class']} | {k}", v) for k, v in b["bold"].items()]
    return out


def verdicts_markdown(rec: Mapping[str, Any]) -> str:
    cells, bold = _all_cells(rec), _all_bold(rec)
    changed = [c for c in cells if not c["same"]] + [{"cell": k} for k, v in bold if not v["same"]]
    L = ["# Step 25 (plan 71.14, 71.20 stage 4): the transfer cells and verdicts of the twins beside the submitted ones",
         "", f"Written {rec['time']} from `{rec['dev_record']}`, `{rec['test_record']}` and the stored baseline rows "
         f"`{rec['baselines_json']}`; no file of a run was opened. Selected arm(s): "
         f"{', '.join(rec['selected_arms']) or 'none (null outcome)'}.", "",
         f"**{len(changed)} cell(s) or mark(s) differ from the submitted paper as printed.**", ""]
    L += [f"- {c['cell']}" for c in changed]

    def esc(s: Any) -> str:                             # a cell name holds ' | ' (JSON); not inside a Markdown table
        return str(s).replace(" | ", "; ").replace("|", "/")

    def table(title: str, cs: Sequence[Mapping[str, Any]]) -> None:
        nonlocal L
        L += ["", f"## {title}", "", "| cell | new | submitted | same |", "| --- | --- | --- | --- |"]
        L += [f"| {esc(c['cell'])} | {esc(c['new'])} | {esc(c['submitted'])} | {'yes' if c['same'] else 'NO'} |"
              for c in cs]

    table("tab:transfer, the SFAN cells", rec["tab_transfer"]["cells"])
    L += ["", "## Bold marks (the captions' rule)", "", "| block | new | submitted | same |", "| --- | --- | --- | --- |"]
    L += [f"| {esc(k)} | {esc(v['new'])} | {esc(v['submitted'])} | {'yes' if v['same'] else 'NO'} |" for k, v in bold]
    for b in rec["tab_transferretrained"]:
        table(f"tab:transferretrained, {b['block']}, {b['start_class']} (SFAN {b['sfan_variant']}, init "
              f"{b['sfan_init']}); verdict of each model against SFAN v3d (record = the signed-residue cell of 37.5)",
              b["sfan_cells"] + b["columns"] + [c for a in b["arms"] for c in a["cells"]])
        L += [f"- {c['cell']}: record (signed-residue form) {c['record_signed']}" for c in b["columns"]]
    table("The innovation row in the level-anchoring paragraph (lsq)", rec["innovation_text"])
    table("The ten-output sentence", rec["ten_output"])
    table("The level-anchoring paragraph and the selection (plan 38.3)", rec["level_anchoring"]["cells"])
    table("tab:rwthoof and its paragraph", rec["tab_rwthoof"]["cells"])
    L += ["", f"Largest leave-one-cycle-out R^2: {_num(rec['tab_rwthoof']['max_loo_r2']):.2f} (submitted: "
              f"{rec['tab_rwthoof']['submitted_max_loo_r2']}).", "",
          "## Section-33 verdicts against the published numbers (twin beside the signed-residue record)", "",
          "| row | against | metric | twin | record (signed) | same |", "| --- | --- | --- | --- | --- | --- |"]
    L += [f"| {v['row']} | {v['against']} | {v['metric']} | {v['new']} | {v['record_signed']} | "
          f"{'yes' if v['same'] else 'NO'} |" for v in rec["section33"]]
    L += ["", "Rules: tab:transfer verdicts and the section-33 words by `transfer_analysis.verdict` (better / worse only "
              "when |mean - published| exceeds the seed sd, ddof 0); tab:transferretrained by `pilot.compare` (the "
              "larger-sd rule; 'better' = the baseline lower than SFAN v3d; 'indistinguishable' printed as 'tie'); the "
              "innovation column against the GRU columns by `18_rwth_anchoring.larger_sd_verdict`; bold by the "
              "captions' rule. The submitted cells are copied from `paper/symmetry/main.tex`."]
    return "\n".join(L)


def cmd_verdicts(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    # CHOICE: no marker (no file of a run is opened; the result is arithmetic on the two records) and the outputs are
    # rewritten on every call; the signed-residue words beside the section-33 verdicts come from step12_tables.json
    # and step18_rwth_anchoring.json when present; tab:rwthoof, the level-anchoring numbers, the selection and the
    # ten-output sentence are compared as well (71.14 lists them among the recomputed numbers).
    P_ = paths_of(args)
    problems = verdicts_problems(P_)
    if problems:
        _report("verdicts", problems)
        return 1
    dev, test_rec = read_json(P_.out("dev", "json")), read_json(P_.out("test", "json"))
    base_doc = read_json(P_.baselines_json)
    step12_doc = read_json(P_.step12_json) if P_.step12_json.is_file() else None
    step18_doc = read_json(P_.step18_json) if P_.step18_json.is_file() else None
    rec = {"plan": "71.14 'The later reads' and 71.20 stage 4 (verdicts)", "stage": "verdicts", "time": stamp(),
           "dev_record": rel(P_.out("dev", "json")), "test_record": rel(P_.out("test", "json")),
           "baselines_json": rel(P_.baselines_json), "selected_arms": list(test_rec.get("selected_arms") or []),
           "tab_transfer": transfer_section(test_rec), "tab_transferretrained": retrained_section(test_rec, base_doc),
           "innovation_text": arm_text_section(test_rec), "ten_output": ten_output_section(test_rec),
           "level_anchoring": anchoring_section(dev), "tab_rwthoof": rwthoof_section(dev),
           "section33": sec33_section(test_rec, step12_doc, step18_doc)}
    rec["changed"] = [c["cell"] for c in _all_cells(rec) if not c["same"]] + [k for k, v in _all_bold(rec)
                                                                              if not v["same"]]
    md = verdicts_markdown(rec)
    write_record(P_, "verdicts", rec, md)
    print(to_ascii(md), flush=True)
    log(f"[verdicts] -> {rel(P_.out('verdicts', 'json'))}, {rel(P_.out('verdicts', 'md'))}")
    return 0


# ----------------------------------------------------------------------------------------------
# check (stage 1) and the command line
# ----------------------------------------------------------------------------------------------
def cmd_check(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    P_ = paths_of(args)
    problems = check_problems(P_)
    for stage in MARKERS:
        mk = P_.marker(stage)
        log(f"[check] {stage} read marker {rel(mk)}: "
            + ("EXISTS" + (" (finished)" if P_.out(stage, "json").exists() else " (UNFINISHED)") if mk.exists()
               else "absent"))
    if problems:
        log(f"[check] FAILED: {len(problems)} problem(s)")
        for p in problems:
            log(f"  - {to_ascii(p)}")
        return 1
    log(f"[check] pass: {S25.N_RUNS} twin runs finished, none failed, {3 * S25.N_RUNS} folders complete, names and "
        f"model configs right (only {KEY} differs from the signed variants)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("check", "names and existence of the 96 twin runs (no metric opened; exit 1 on a problem)"),
                       ("dev", "the RWTH cross-validation pool of the twins (once, marker first)"),
                       ("test", "the test read of the twins (once, marker first; needs the dev record)"),
                       ("verdicts", "the cells and verdicts beside the submitted ones (no run file opened)")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT, help="the twin runs (reports/runs/step25_transfer_rpos)")
        p.add_argument("--reports-dir", default=DEFAULT_REPORTS, help="markers and records (reports)")
        p.add_argument("--gru-root", default=DEFAULT_GRU_ROOT, help="the 30 GRU runs of step 20 (reports/runs/step20/rwth)")
        p.add_argument("--baselines-json", default=None, help="<reports-dir>/step17_transfer_baselines.json")
        p.add_argument("--step12-json", default=None, help="<reports-dir>/step12_tables.json")
        p.add_argument("--step18-json", default=None, help="<reports-dir>/step18_rwth_anchoring.json")
    args = ap.parse_args(argv)
    return {"check": cmd_check, "dev": cmd_dev, "test": cmd_test, "verdicts": cmd_verdicts}[args.cmd](args, argv)


if __name__ == "__main__":
    sys.exit(main())
