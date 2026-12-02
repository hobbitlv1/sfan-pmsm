#!/usr/bin/env python
"""Step 25: the collection of the comparison table (``tab:sota``) and of the rows declared start, lsq and
cold of the start-rule table (``tab:rules``) of the headline form ``v3d-rpos``, folds C, A' and B', seeds 0-2.
Arithmetic on reads already made: no model is evaluated, no test session is read anew, nothing is trained.

    python -I -B scripts/25_headline_tables.py plan     [options]   # names and existence only, nothing is opened
    python -I -B scripts/25_headline_tables.py collect  [options]   # identity checks, cells, verdicts, the record

Options of both stages: ``--runs-root-c`` (default ``reports/runs``: the step-10 runs of fold C), ``--runs-root-ab``
(default ``reports/runs_minep800``: the runs of folds A' and B'), ``--ladder-json`` (default
``reports/step17_size_ladder.json``), ``--bprime-json`` (default ``reports/step25_headline_bprime.json``),
``--round2-json`` (default ``reports/step15_rpos_round2.json``, used by the cross-check only), ``--reports-dir``
(default ``reports``: the record ``step25_headline_tables.{json,md}``).

1. WHERE EVERY SUBMITTED CELL CAME FROM (the trace, for the submitted headline: fold C the step-3 runs
   ``sfan__v3-dense__C__*``, folds A' and B' the runs ``sfan__v3d-v1__<fold>__*`` of ``reports/runs``)
=====================================================================================================================

(a) f0-rest cells (``tab:sota`` column "f0-rest" of C and A', ``tab:rules`` row "f0-rest (declared)" of C and A').
``scripts/15_f0_rest.py test-read`` -> ``15_f0_rest.test_collect`` -> ``11_start_rule.run_row(fold, "oracle-f0rest",
seed, split)`` = ``thermal.eval.ensemble.headline_row(metrics.json["splits"], split)`` of the evaluation folder
``..__oracle-f0rest__..``, seeds by ``11_start_rule.ms`` (numpy mean and std, ddof 0). Record
``reports/step15_f0_rest_test.json`` (``folds.<fold>.oracle-f0rest``), table T1 of ``reports/step15_f0_rest.md``.
Fields: rotor MSE ``pooled_mse``, rotor worst case ``linf_max``, four-target MSE ``t4_pooled_mse``, four-target worst
case ``t4_linf_max`` (``ensemble.four_target``: the max over the four targets of the raw L-inf), split ``test`` (2 Hz).
The B' cells (and the window row of ``tab:sota``) are traced in the docstring of ``scripts/25_headline_bprime_read.py``:
the same functions, splits ``test`` (rotor, 2 Hz) and ``test@0.25Hz`` (four targets), and the window protocol of
``15_f0_rest.test_window``.

(b) lsq value of ``tab:sota`` (the number before the bracket) and (c) its "seed 95% interval" in square brackets.
``scripts/09_collect_results.py`` (``stats_section``, record ``reports/step9a_tables.json`` key ``stats``, printed in
section 8 of ``reports/step9a_tables.md`` with three decimals), read by ``scripts/09_compare_sota.py`` (``ours_for``)
into ``reports/step9a_sota.md``. Per seed: ``ensemble.load_preds(<oracle folder>)["test"]``, per test session
``ensemble.error_stats(_rate(y, rate), _rate(yhat, rate))`` (``09_collect_results._rate``: "2 Hz" unchanged, "0.25 Hz
block" = ``metrics.decimate_mean(x, 8)``) for target "pm" (rotor) or "t4" (all four targets), pooled over the sessions
by ``ensemble.pooled`` (``pooled_mse`` = sum sse / sum n, ``linf`` = max over sessions), and over the seeds by
``ensemble.seed_ci`` (mean, mean -+ t(0.975, 2) s / sqrt(3), s with ddof 1). Rate "2 Hz" for C and A', "0.25 Hz
block" for B'. ``09_compare_sota`` takes the bracket from ``stats`` and the value before it from the seed mean of
``reports/step9a_ensemble.json`` (``09_ensemble.py``: the same predictions re-scored against the dataset's labels);
both are the seed mean of the same pooled numbers (``step9a_tables.md`` section 8 prints the identical value beside
its interval).

(d) Session-bootstrap intervals of note b of ``tab:sota``. The same ``stats_section`` entry: ``ensemble.session_bootstrap
(ensemble.seed_averaged(ps))`` (sessions drawn with replacement from the seed-averaged per-session sse, n and L-inf,
20,000 draws, generator seed 0, the 2.5 and 97.5 percentiles of the pooled MSE). Only the MSE intervals are printed.

(e) lsq and cold rows of ``tab:rules``. ``scripts/11_start_rule.py collect`` (``cmd_collect``): per seed
``run_row(fold, tag, seed, split)`` = ``ensemble.headline_row(metrics.json["splits"], split)`` of the folder with tag
``oracle`` (lsq) or ``cold``, fields ``pooled_mse`` / ``linf_max`` (rotor block, split ``test``) and ``t4_pooled_mse`` /
``t4_linf_max`` (four-target block, split ``test``, for B' ``test@0.25Hz``), seeds by ``11_start_rule.ms``. Records
``reports/step11_tables.json`` / ``.md`` (the lsq row is also in ``reports/step15_f0_rest_test.json``, the same
function).

(f) Window row of ``tab:sota`` (B'): see ``scripts/25_headline_bprime_read.py`` (f). The f0-rest column is the row
``f0rest`` (re-initialized in every window), the lsq column the row ``free`` (one free run from the lsq start, scored on
the windows).

(g) Verdict words and bold marks: the rules of the metrics section and of the caption of ``tab:sota``, written out (``verdict`` of ``scripts/25_headline_bprime_read.py``, imported here).

Every kind of submitted cell of the two tables was traced to the functions above. None came from code that could not
be found.

2. WHAT THIS TOOL DOES (the same functions, on the sources fixed)
==============================================================================

Declared start (f0-rest): folds C and A' from the size ladder's reference rung (``--ladder-json``:
``folds.<fold>.rungs.default.per_seed["f0-rest"]``), fold B' from the read (``--bprime-json``:
``per_seed`` and ``summary``, the window rows ``win_f0rest_*`` and ``win_free_*``). Each record is checked first: the
variant, the fold, the seeds 0-2, the run names, ``epochs_run`` 800 of every f0-rest run, the test sessions (B': the
run root ``runs_minep800``), and its own summary against the mean and sd recomputed here from its per-seed values.

lsq and cold: the stored folders ``sfan__v3d-rpos__<fold>__{oracle,cold}__dg-slew1__s<seed>`` (fold C under
``--runs-root-c``, A' and B' under ``--runs-root-ab``). Before any number of a folder is taken: the folder holds
``config.yaml``, ``metrics.json``, ``per_profile.csv``, ``preds.npz``; its run is finished and lists it
(``confirm.run_set_complete``); ``config.yaml`` passes ``size_ladder.check_folder_spec`` (variant ``v3d-rpos``, fold,
seed, the rpos model) with ``epochs`` 800 and the ``min_epochs`` of its run set (``RUN_SET_MIN_EPOCHS``);
``metrics.json`` passes ``size_ladder._check_metrics_meta`` (variant, fold, seed, init, 1,355 parameters, 73 states)
with ``epochs_run`` 800 (so the B' seed-0 run of ``reports/runs``, stopped at epoch 330, is refused) and
``size_ladder._check_test_sessions`` (the fold's test sessions, on ``test@0.25Hz`` too for B'). The ``preds.npz`` of
the lsq folders (read for the lsq column of ``tab:sota`` and note b only) must hold exactly the fold's test sessions
in its split ``test``. A cell needs all three seeds of its folders.

``plan`` prints the folders with their existence status, the records with their existence, the published comparators,
the expected verdict words and the cells with their submitted values. Nothing is opened.

``collect`` fills every cell (unrounded values, the printed form with the decimals of the submitted cell, the submitted
cell beside it, the source), computes the verdicts for the f0-rest cells of ``tab:sota`` against the
published model with the lowest value in each row (``PUBLISHED``), the bold marks by the caption's rule, prints the
expected verdict words beside the ones it got (a check, never forced), cross-checks the per-seed
lsq and cold numbers against the two records that hold them (``cross_check``), and writes
``<reports-dir>/step25_headline_tables.{json,md}`` (temporary file, then rename, ASCII only). It prints the Markdown.
Exit 2 when a cell is missing (its source absent or refused: the cell is reported with the reason, never filled from
another source), else 3 when the cross-check finds a MISMATCH, else 0. The record is written in every case.

No LaTeX is written and ``paper/symmetry/main.tex`` is not touched. The two post hoc rows of ``tab:rules`` are not
collected: they keep their submitted numbers with the label of the signed-residue form.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import zipfile  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Mapping, Sequence  # noqa: E402

import yaml  # noqa: E402

from thermal.data.load import REPO_ROOT  # noqa: E402
from thermal.eval import confirm as CF  # noqa: E402
from thermal.eval import ensemble as ens  # noqa: E402
from thermal.eval import size_ladder as SL  # noqa: E402
from thermal.eval.report import markdown_table  # noqa: E402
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


#: ``scripts/25_headline_bprime_read.py``: ``verdict`` (the specification literally), ``rel``, ``stamp``,
#: ``atomic_write_text``, and through it ``scripts/11_start_rule.py`` (``ms``) and ``scripts/17_f0_rest_ladder.py``.
B = _load_script("step25_headline_bprime_read", "25_headline_bprime_read.py")
verdict = B.verdict
S11 = B.S11
#: ``scripts/09_collect_results.py``: ``_rate`` (the rate conversion of ``stats_section``).
S09 = _load_script("step09_collect_results", "09_collect_results.py")

# ----------------------------------------------------------------------------------------------
# constants
# ----------------------------------------------------------------------------------------------
VARIANT = SL.DEFAULT_VARIANT                                    # "v3d-rpos"
RUNG = SL.RUNG_BY_NAME[SL.DEFAULT]
FOLDS: tuple[str, ...] = ("C", "A_prime", "B_prime")
FOLD_LABEL: dict[str, str] = {"C": "C", "A_prime": "A'", "B_prime": "B'"}
SEEDS: tuple[int, ...] = (0, 1, 2)
EPOCHS = 800
# CHOICE: "the run set" is checked by the min_epochs of the folder's config.yaml spec: fold C = the
# step-10 recipe (min_epochs 100, recorded in reports/step17_size_knee.json), folds A' and B' = the
# runs_minep800 set (round 2, the recipe: min_epochs 800). The round-1 copies of A' and
# B' in reports/runs have min_epochs 100 and are refused.
RUN_SET_MIN_EPOCHS: dict[str, int] = {"C": 100, "A_prime": 800, "B_prime": 800}
TEST_IDS: dict[str, tuple[int, ...]] = {f: tuple(sorted(SL.TEST_SESSIONS[f])) for f in FOLDS}
START_TAG: dict[str, str] = {"lsq": "oracle", "cold": "cold"}
STARTS: tuple[str, ...] = ("f0-rest", "lsq", "cold")
SPLIT_2HZ, SPLIT_025HZ = "test", "test@0.25Hz"
METRICS: tuple[str, ...] = ("pm_mse", "pm_linf", "t4_mse", "t4_linf")
#: field of ``ensemble.headline_row`` (and of the ladder's per-seed rows)
FIELD: dict[str, str] = {"pm_mse": "pooled_mse", "pm_linf": "linf_max", "t4_mse": "t4_pooled_mse",
                         "t4_linf": "t4_linf_max"}
#: (target, key) of an entry of ``09_collect_results.stats_section``
STATS_OF: dict[str, tuple[str, str]] = {"pm_mse": ("pm", "pooled_mse"), "pm_linf": ("pm", "linf"),
                                        "t4_mse": ("t4", "pooled_mse"), "t4_linf": ("t4", "linf")}
#: key of ``NUMBERS`` of the B' read record
BPRIME_KEY: dict[str, str] = {"pm_mse": "pm_mse_2hz", "pm_linf": "pm_linf_2hz", "t4_mse": "t4_mse_025hz",
                              "t4_linf": "t4_linf_025hz"}
#: window row of tab:sota: column -> (MSE key, L-inf key) of the B' read record
WINDOW_KEYS: dict[str, tuple[str, str]] = {"f0-rest": ("win_f0rest_mse_4t", "win_f0rest_linf_4t"),
                                           "lsq": ("win_free_mse_4t", "win_free_linf_4t")}
METRIC_TEXT: dict[str, str] = {"pm_mse": "rotor MSE [K^2]", "pm_linf": "rotor worst case L-inf [K]",
                               "t4_mse": "four-target MSE [K^2]", "t4_linf": "four-target worst case L-inf [K]",
                               "window": "window protocol, MSE [K^2] / L-inf [K]"}
SHORT_TEXT: dict[str, str] = {"pm_mse": "rotor MSE", "pm_linf": "rotor worst case", "t4_mse": "four-target MSE",
                              "t4_linf": "four-target worst case", "window": "window protocol"}
#: rows of each tab:sota block (B': four targets at 0.25 Hz and the window protocol)
SOTA_ROWS: dict[str, tuple[str, ...]] = {"C": METRICS, "A_prime": METRICS, "B_prime": ("t4_mse", "t4_linf", "window")}


def split_of(fold: str, metric: str) -> str:
    """The metrics.json split of a cell: four targets of B' at 0.25 Hz, everything else at 2 Hz."""
    return SPLIT_025HZ if fold == "B_prime" and metric.startswith("t4") else SPLIT_2HZ


def rate_of(fold: str, metric: str) -> str:
    """The rate of ``09_collect_results.stats_section`` for a cell of the lsq column of tab:sota."""
    return "0.25 Hz block" if fold == "B_prime" and metric.startswith("t4") else "2 Hz"


#: Published comparators of tab:sota (copied from paper/symmetry/main.tex): per verdict cell the published model with
#: the lowest value in that row as printed, P, and the spread p the source prints for it (None: none printed).
PUBLISHED: tuple[tuple[str, str, str, float, float | None], ...] = (
    ("C", "pm_mse", "GRU and TNN (dissertation, both 2.2)", 2.2, None),
    ("C", "pm_linf", "GRU (dissertation)", 4.1, None),
    ("C", "t4_mse", "GRU (dissertation)", 1.15, None),
    ("C", "t4_linf", "GRU (dissertation)", 5.46, None),
    ("A_prime", "pm_mse", "OLTEM (table value, text 3.63)", 3.77, None),
    ("A_prime", "pm_linf", "OLTEM (table value, text 5.83)", 5.7, None),
    ("A_prime", "t4_mse", "OLS, loss features", 2.68, None),
    ("A_prime", "t4_linf", "TNN small", 5.84, None),
    ("B_prime", "t4_mse", "pfNDM", 0.903, 0.13),
    ("B_prime", "t4_linf", "complexNDM", 5.63, 0.63),
)
WINDOW_COMPARATOR = "pfNDM in its own window protocol, 0.903 / 6.59"
#: Expected verdict words: a check of the tool, printed as expected / got, never forced.
EXPECTED: dict[tuple[str, str], str] = {
    ("C", "pm_mse"): "lower", ("C", "pm_linf"): "lower", ("C", "t4_mse"): "lower", ("C", "t4_linf"): "tie",
    ("A_prime", "pm_mse"): "lower", ("A_prime", "pm_linf"): "lower", ("A_prime", "t4_mse"): "lower",
    ("A_prime", "t4_linf"): "lower",
    ("B_prime", "t4_mse"): "point", ("B_prime", "t4_linf"): "lower", ("B_prime", "window"): "none",
}

# Submitted cells, copied from paper/symmetry/main.tex ("$\pm$" written "+-", en dash "--"): (text, bold).
SUBMITTED_SOTA: dict[tuple[str, str, str], tuple[str, bool]] = {
    ("C", "f0-rest", "pm_mse"): ("0.50 +- 0.06", True), ("C", "f0-rest", "pm_linf"): ("3.30 +- 0.11", True),
    ("C", "f0-rest", "t4_mse"): ("0.58 +- 0.05", True), ("C", "f0-rest", "t4_linf"): ("5.02 +- 0.29", True),
    ("C", "lsq", "pm_mse"): ("0.80 [0.66, 0.94]", False), ("C", "lsq", "pm_linf"): ("7.11 [4.12, 10.11]", False),
    ("C", "lsq", "t4_mse"): ("0.69 [0.52, 0.86]", False), ("C", "lsq", "t4_linf"): ("7.14 [4.26, 10.03]", False),
    ("A_prime", "f0-rest", "pm_mse"): ("1.02 +- 0.07", True),
    ("A_prime", "f0-rest", "pm_linf"): ("5.67 +- 0.19", False),
    ("A_prime", "f0-rest", "t4_mse"): ("0.94 +- 0.04", True),
    ("A_prime", "f0-rest", "t4_linf"): ("5.67 +- 0.19", False),
    ("A_prime", "lsq", "pm_mse"): ("0.99 [0.79, 1.19]", False),
    ("A_prime", "lsq", "pm_linf"): ("5.65 [5.07, 6.23]", False),
    ("A_prime", "lsq", "t4_mse"): ("0.95 [0.83, 1.07]", False),
    ("A_prime", "lsq", "t4_linf"): ("5.65 [5.07, 6.23]", False),
    ("B_prime", "f0-rest", "t4_mse"): ("0.810 +- 0.019", False),
    ("B_prime", "f0-rest", "t4_linf"): ("4.69 +- 0.25", True),
    ("B_prime", "f0-rest", "window"): ("0.798 +- 0.045 / 7.12 +- 0.26", False),
    ("B_prime", "lsq", "t4_mse"): ("0.773 [0.733, 0.814]", False),
    ("B_prime", "lsq", "t4_linf"): ("4.69 [3.92, 5.46]", False),
    ("B_prime", "lsq", "window"): ("0.756 +- 0.018 / 4.69 +- 0.25", False),
}
#: note b of tab:sota: session-bootstrap 95 % intervals of the lsq MSE cells
SUBMITTED_NOTE_B: dict[tuple[str, str], str] = {
    ("C", "pm_mse"): "0.46--1.07", ("C", "t4_mse"): "0.58--0.79",
    ("A_prime", "pm_mse"): "0.42--1.82", ("A_prime", "t4_mse"): "0.64--1.35",
    ("B_prime", "t4_mse"): "0.713--0.931",
}
SUBMITTED_VERDICT: dict[str, str] = {
    "C": "lower on all four metrics.",
    "A_prime": "MSE lower (rotor and four-target), worst case tie (both).",
    "B_prime": "MSE point, worst case lower, window protocol none.",
}
#: tab:rules, rows f0-rest (declared), lsq (least-squares fit), cold (no stored state): (start, metric, fold) -> text
SUBMITTED_RULES: dict[tuple[str, str, str], str] = {}
for _start, _metric, _cells in (
        ("f0-rest", "pm_mse", ("0.50 +- 0.06", "1.02 +- 0.07", "0.74 +- 0.08")),
        ("f0-rest", "pm_linf", ("3.30 +- 0.11", "5.67 +- 0.19", "4.28 +- 0.17")),
        ("lsq", "pm_mse", ("0.80 +- 0.05", "0.99 +- 0.07", "0.77 +- 0.06")),
        ("lsq", "pm_linf", ("7.11 +- 0.99", "5.65 +- 0.19", "4.96 +- 0.22")),
        ("cold", "pm_mse", ("7.88 +- 0.19", "1.52 +- 0.09", "3.12 +- 0.13")),
        ("cold", "pm_linf", ("30.56 +- 0.05", "9.61 +- 0.32", "12.08 +- 0.24")),
        ("f0-rest", "t4_mse", ("0.58 +- 0.05", "0.94 +- 0.04", "0.810 +- 0.019")),
        ("f0-rest", "t4_linf", ("5.02 +- 0.29", "5.67 +- 0.19", "4.69 +- 0.25")),
        ("lsq", "t4_mse", ("0.69 +- 0.06", "0.95 +- 0.04", "0.773 +- 0.013")),
        ("lsq", "t4_linf", ("7.14 +- 0.95", "5.65 +- 0.19", "4.69 +- 0.25")),
        ("cold", "t4_mse", ("2.64 +- 0.07", "1.20 +- 0.03", "1.46 +- 0.02")),
        ("cold", "t4_linf", ("30.56 +- 0.05", "12.13 +- 0.15", "10.20 +- 0.24"))):
    for _fold, _text in zip(FOLDS, _cells):
        SUBMITTED_RULES[(_start, _metric, _fold)] = _text
RULES_LABEL: dict[str, str] = {"f0-rest": "f0-rest (declared)", "lsq": "lsq (least-squares fit)",
                               "cold": "cold (no stored state)"}
RULES_BLOCKS: tuple[tuple[str, tuple[str, str]], ...] = (("Rotor (pm), 2 Hz", ("pm_mse", "pm_linf")),
                                                        ("Four targets, B' at 0.25 Hz", ("t4_mse", "t4_linf")))

#: Cross-check of the per-seed lsq and cold numbers against the records that hold them (CHOICE: half a unit of the
#: third decimal, the finest the two tables print; the specification: "reproduce the recorded ones to the printed precision").
CROSS_TOL = 5e-4
ROUND2_LABEL: dict[str, str] = {"pooled_mse": "pooled pm MSE [K2]", "linf_max": "L_inf max [K]"}
MATCH, MISMATCH, NOT_AVAILABLE = "MATCH", "MISMATCH", "not available"
OK, MISSING = "ok", "missing"
EXIT_MISSING, EXIT_MISMATCH = 2, 3
OUT_STEM = "step25_headline_tables"
#: exceptions that mean "this source cannot be used" (anything else is a fault of this tool and propagates)
SOURCE_ERRORS = (AssertionError, OSError, ValueError, KeyError, TypeError, IndexError, yaml.YAMLError)


def log(msg: str) -> None:
    print(msg, flush=True)


def _ascii(text: str) -> str:
    """``text`` with every non-ASCII character replaced by '?' (the record is ASCII only)."""
    return text.encode("ascii", "replace").decode("ascii")


# ----------------------------------------------------------------------------------------------
# paths
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Paths:
    runs_root_c: Path
    runs_root_ab: Path
    ladder_json: Path
    bprime_json: Path
    round2_json: Path
    reports_dir: Path

    def root_of(self, fold: str) -> Path:
        return self.runs_root_c if fold == "C" else self.runs_root_ab

    @property
    def out_json(self) -> Path:
        return self.reports_dir / f"{OUT_STEM}.json"

    @property
    def out_md(self) -> Path:
        return self.reports_dir / f"{OUT_STEM}.md"


def paths_of(args: argparse.Namespace) -> Paths:
    return Paths(Path(args.runs_root_c), Path(args.runs_root_ab), Path(args.ladder_json), Path(args.bprime_json),
                 Path(args.round2_json), Path(args.reports_dir))


def folder_name(fold: str, start: str, seed: int) -> str:
    return SL.run_name(VARIANT, fold, START_TAG[start], seed)


# ----------------------------------------------------------------------------------------------
# the cells
# ----------------------------------------------------------------------------------------------
def cell_specs() -> list[dict[str, Any]]:
    """Every cell the tool fills, with its submitted text. Kinds: ``mean_sd`` (seed mean +- sd), ``mean_ci`` (seed
    mean [seed 95 % interval]), ``bootstrap`` (session-bootstrap interval), ``window`` (MSE +- sd / L-inf +- sd)."""
    out = []
    for fold in FOLDS:
        for metric in SOTA_ROWS[fold]:
            for start in ("f0-rest", "lsq"):
                text, bold = SUBMITTED_SOTA[(fold, start, metric)]
                kind = "window" if metric == "window" else ("mean_sd" if start == "f0-rest" else "mean_ci")
                out.append({"id": f"sota.{fold}.{start}.{metric}", "table": "tab:sota", "fold": fold, "start": start,
                            "metric": metric, "kind": kind, "submitted": text, "submitted_bold": bold})
    for (fold, metric), text in SUBMITTED_NOTE_B.items():
        out.append({"id": f"noteb.{fold}.{metric}", "table": "tab:sota note b", "fold": fold, "start": "lsq",
                    "metric": metric, "kind": "bootstrap", "submitted": text, "submitted_bold": False})
    for start in STARTS:
        for metric in METRICS:
            for fold in FOLDS:
                out.append({"id": f"rules.{start}.{metric}.{fold}", "table": "tab:rules", "fold": fold,
                            "start": start, "metric": metric, "kind": "mean_sd",
                            "submitted": SUBMITTED_RULES[(start, metric, fold)], "submitted_bold": False})
    return out


_NUM = re.compile(r"\d+\.\d+")


def format_like(template: str, values: Sequence[float]) -> str:
    """``values`` written into the layout of a submitted cell: the i-th number of ``template`` is replaced by
    ``values[i]`` with as many decimals as that number has (``"0.50 +- 0.06"`` -> ``"0.49 +- 0.05"``)."""
    nums = _NUM.findall(template)
    if len(nums) != len(values):
        raise ValueError(f"{template!r} holds {len(nums)} numbers, {len(values)} values given")
    it = iter(values)
    return _NUM.sub(lambda mo: f"{float(next(it)):.{len(mo.group(0).split('.')[1])}f}", template)


def _fill(c: dict[str, Any], values: Mapping[str, Any], printed: Sequence[float], source: Mapping[str, Any]) -> None:
    """A cell with its values; a non-finite printed value makes it missing (CHOICE: nothing non-finite is printed)."""
    if not all(math.isfinite(float(v)) for v in printed):
        _miss(c, f"non-finite value in the source ({list(printed)})", source)
        return
    c.update(status=OK, reason=None, values=dict(values), printed=format_like(c["submitted"], printed),
             source=dict(source))


def _miss(c: dict[str, Any], reason: str, source: Mapping[str, Any]) -> None:
    c.update(status=MISSING, reason=reason, values=None, printed=None, source=dict(source))


# ----------------------------------------------------------------------------------------------
# sources of the declared start: the ladder's reference rung (C, A') and the B' read (B')
# ----------------------------------------------------------------------------------------------
def _seed_stats(values: Sequence[float], record_mean: Any, record_sd: Any, what: str) -> dict[str, Any]:
    """{'values', 'mean', 'sd'} by ``11_start_rule.ms`` (numpy, ddof 0), the record's own summary required to agree to
    1e-12 (``AssertionError`` otherwise)."""
    mean, sd = S11.ms(values)
    if not (abs(mean - float(record_mean)) <= 1e-12 and abs(sd - float(record_sd)) <= 1e-12):
        raise AssertionError(f"{what}: the record's summary {record_mean!r} +- {record_sd!r} differs from its per-seed "
                             f"values ({mean!r} +- {sd!r})")
    return {"values": [float(v) for v in values], "mean": float(mean), "sd": float(sd)}


def f0rest_from_ladder(ladder_json: Path, fold: str) -> tuple[dict[str, Any] | None, str]:
    """{metric: {'values', 'mean', 'sd'}} of the declared start on ``fold`` (C or A') from the ladder's reference rung,
    or (None, why). Checked: fold, test sessions, the rung's variant, seeds 0-2 with the run names of the f0-rest
    folders, ``epochs_run`` 800 of each in the record's ``metrics_meta``, the record's summary."""
    try:
        doc = json.loads(Path(ladder_json).read_text(encoding="utf-8"))
        F = doc["folds"][fold]
        rung = F["rungs"][SL.DEFAULT]
        rows = rung["per_seed"][SL.TAGS[SL.F0_TAG]]
        summ = rung["summary"][SL.TAGS[SL.F0_TAG]]
        bad = []
        if F.get("fold") != fold:
            bad.append(f"fold {F.get('fold')!r}")
        if sorted(int(p) for p in F.get("test_sessions") or []) != list(TEST_IDS[fold]):
            bad.append(f"test sessions {F.get('test_sessions')!r} (expected {list(TEST_IDS[fold])})")
        if rung.get("variant") != VARIANT:
            bad.append(f"variant {rung.get('variant')!r} (expected {VARIANT!r})")
        want = [SL.run_name(VARIANT, fold, SL.F0_TAG, s) for s in SEEDS]
        if [int(r["seed"]) for r in rows] != list(SEEDS) or [r.get("run") for r in rows] != want:
            bad.append(f"per-seed rows {[(r.get('seed'), r.get('run')) for r in rows]} (expected {want})")
        for name in want:
            ep = ((F.get("metrics_meta") or {}).get(name) or {}).get("epochs_run")
            if ep != EPOCHS:
                bad.append(f"{name}: epochs_run {ep!r} (expected {EPOCHS})")
        if bad:
            return None, f"{B.rel(ladder_json)}, fold {fold}: " + "; ".join(bad)
        out = {m: _seed_stats([float(r[FIELD[m]]) for r in rows], summ[FIELD[m]]["mean"], summ[FIELD[m]]["sd"],
                              f"{FIELD[m]} of fold {fold}") for m in METRICS}
    except SOURCE_ERRORS as e:
        return None, f"{B.rel(ladder_json)}: no usable f0-rest rows of the {SL.DEFAULT} rung on fold {fold} ({e!r})"
    return out, B.rel(ladder_json)


def f0rest_from_bprime(bprime_json: Path) -> tuple[dict[str, Any] | None, str]:
    """{metric: {...}, 'window': {'f0-rest' | 'lsq': {'mse': {...}, 'linf': {...}}}} of fold B' from the read, or (None, why). Checked: fold, seeds 0-2, test sessions 65 and 72, the run root ``runs_minep800``, the run
    names, ``epochs_run`` 800 of every folder of the read, the record's summary."""
    try:
        doc = json.loads(Path(bprime_json).read_text(encoding="utf-8"))
        bad = []
        if doc.get("fold") != "B_prime":
            bad.append(f"fold {doc.get('fold')!r}")
        if [int(s) for s in doc.get("seeds") or []] != list(SEEDS):
            bad.append(f"seeds {doc.get('seeds')!r}")
        if sorted(int(p) for p in doc.get("test_sessions") or []) != list(TEST_IDS["B_prime"]):
            bad.append(f"test sessions {doc.get('test_sessions')!r}")
        if Path(str(doc.get("runs_root"))).name != "runs_minep800":
            bad.append(f"run root {doc.get('runs_root')!r} (expected the runs_minep800 set)")
        want = [SL.run_name(VARIANT, "B_prime", "oracle", s) for s in SEEDS]
        if [r.get("primary") for r in doc.get("runs") or []] != want:
            bad.append(f"runs {[r.get('primary') for r in doc.get('runs') or []]} (expected {want})")
        for s in SEEDS:
            ep = doc["folders"][str(s)]["meta"].get("epochs_run")
            if ep != EPOCHS:
                bad.append(f"seed {s}: epochs_run {ep!r} (expected {EPOCHS})")
        if bad:
            return None, f"{B.rel(bprime_json)}: " + "; ".join(bad)
        per, summ = doc["per_seed"], doc["summary"]

        def stats(key: str) -> dict[str, Any]:
            return _seed_stats([float(per[str(s)][key]) for s in SEEDS], summ[key]["mean"], summ[key]["sd"], key)

        out: dict[str, Any] = {m: stats(BPRIME_KEY[m]) for m in METRICS}
        out["window"] = {col: {"mse": stats(k_mse), "linf": stats(k_linf)}
                         for col, (k_mse, k_linf) in WINDOW_KEYS.items()}
    except SOURCE_ERRORS as e:
        return None, f"{B.rel(bprime_json)}: not a usable record of the B' read ({e!r})"
    return out, B.rel(bprime_json)


# ----------------------------------------------------------------------------------------------
# sources of lsq and cold: the stored folders
# ----------------------------------------------------------------------------------------------
def folder_identity(root: Path, fold: str, start: str, seed: int) -> tuple[dict[str, Any] | None, list[str]]:
    """The checks of one folder before any of its numbers is taken (module docstring, part 2). Returns
    ({'name', 'splits', 'config', 'meta'}, []) or (None, problems). Opens done.json, config.yaml and metrics.json."""
    tag = START_TAG[start]
    name, prim = folder_name(fold, start, seed), SL.run_name(VARIANT, fold, "oracle", seed)
    d = Path(root) / name
    if not d.is_dir():
        return None, [f"{name}: no folder under {B.rel(root)}"]
    missing = [f for f in SL.FOLDER_FILES if not (d / f).exists()]
    if missing:
        return None, [f"{name}: {', '.join(missing)} missing (incomplete folder)"]
    ok, why = CF.run_set_complete(root, prim, (tag,), warn=False)
    if not ok:
        return None, [f"{name}: its run {prim} is not complete ({why})"]
    try:
        facts = SL.check_folder_spec(d, RUNG, fold, seed)
    except SOURCE_ERRORS as e:
        return None, [f"{name}: config.yaml: {e}"]
    problems = []
    if facts.get("epochs") != EPOCHS:
        problems.append(f"{name}: config.yaml epochs {facts.get('epochs')!r} (expected {EPOCHS})")
    if facts.get("min_epochs") != RUN_SET_MIN_EPOCHS[fold]:
        problems.append(f"{name}: config.yaml min_epochs {facts.get('min_epochs')!r} (expected "
                        f"{RUN_SET_MIN_EPOCHS[fold]}: the run set of plan 71.2)")
    try:
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        meta = SL._check_metrics_meta(m, name, RUNG, fold, seed, tag)
        splits = m["splits"]
        SL._check_test_sessions(splits, name, TEST_IDS[fold])
        if fold == "B_prime":
            if SPLIT_025HZ not in splits:
                raise AssertionError(f"{name}: metrics.json has no split {SPLIT_025HZ!r}")
            SL._check_test_sessions({"test": splits[SPLIT_025HZ]}, f"{name} ({SPLIT_025HZ})", TEST_IDS[fold])
    except SOURCE_ERRORS as e:
        return None, problems + [f"{name}: metrics.json: {e}"]
    if meta.get("epochs_run") != EPOCHS:
        problems.append(f"{name}: epochs_run {meta.get('epochs_run')!r} (expected {EPOCHS}: all epochs, plan 71.2)")
    if problems:
        return None, problems
    return {"name": name, "splits": splits, "config": facts, "meta": meta}, []


def read_start(root: Path, fold: str, start: str) -> tuple[dict[int, dict[str, dict[str, float]]] | None, list[str],
                                                            dict[str, Any]]:
    """Per seed {split: ensemble.headline_row(splits, split)} of the folders of one fold and start (lsq or cold), or
    None with the problems when any of the three folders fails its checks; and the facts of the folders that passed."""
    splits_needed = (SPLIT_2HZ, SPLIT_025HZ) if fold == "B_prime" else (SPLIT_2HZ,)
    rows: dict[int, dict[str, dict[str, float]]] = {}
    problems: list[str] = []
    facts: dict[str, Any] = {}
    for s in SEEDS:
        ident, pr = folder_identity(root, fold, start, s)
        if ident is None:
            problems += pr
            continue
        facts[ident["name"]] = {"config": ident["config"], "meta": ident["meta"]}
        rows[s] = {sp: ens.headline_row(ident["splits"], sp) for sp in splits_needed}
    return (None if problems else rows), problems, facts


def lsq_stats(root: Path, fold: str) -> tuple[dict[tuple[str, str], dict[str, Any]] | None, list[str]]:
    """The body of ``09_collect_results.stats_section`` for one fold and the init ``oracle`` (lsq), on the
    ``preds.npz`` of the three lsq folders: {(rate, target): {'pooled_mse': seed_ci, 'linf': seed_ci, 'bootstrap':
    session_bootstrap, 'per_seed': [pooled]}}, or (None, problems). Call only after the folders passed their checks."""
    preds = {}
    for s in SEEDS:
        d = Path(root) / folder_name(fold, "lsq", s)
        try:
            p = ens.load_preds(d)["test"]
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
            return None, [f"{d.name}/preds.npz: {e!r}"]
        if sorted(p) != list(TEST_IDS[fold]):
            return None, [f"{d.name}/preds.npz: test sessions {sorted(p)} (expected {list(TEST_IDS[fold])})"]
        preds[s] = p
    rates = ("0.25 Hz block",) if fold == "B_prime" else ("2 Hz",)
    out: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        for variant in rates:
            per_seed = {s: {p: ens.error_stats(S09._rate(a["y"], variant), S09._rate(a["yhat"], variant))
                            for p, a in preds[s].items()} for s in SEEDS}
            for tgt in ("pm", "t4"):
                ps = [{p: v[tgt] for p, v in per_seed[s].items()} for s in SEEDS]
                agg = [ens.pooled(list(d.values())) for d in ps]
                out[(variant, tgt)] = {"pooled_mse": ens.seed_ci([a["pooled_mse"] for a in agg]),
                                       "linf": ens.seed_ci([a["linf"] for a in agg]),
                                       "bootstrap": ens.session_bootstrap(ens.seed_averaged(ps)), "per_seed": agg}
    except (KeyError, ValueError) as e:
        return None, [f"{fold}: the lsq predictions cannot be scored ({e!r})"]
    return out, []


# ----------------------------------------------------------------------------------------------
# filling, verdicts, bold marks
# ----------------------------------------------------------------------------------------------
FN_LADDER = ("scripts/17_size_ladder.py read -> thermal.eval.size_ladder.read (ensemble.headline_row, split test); "
             "seeds by 11_start_rule.ms (ddof 0)")
FN_BPRIME = ("scripts/25_headline_bprime_read.py read (ensemble.headline_row, splits test and test@0.25Hz); seeds by "
             "11_start_rule.ms (ddof 0)")
FN_WINDOW = ("scripts/25_headline_bprime_read.py read, window_seed (11_start_rule.window_session, "
             "09_pfndm_protocol.pooled_metrics); seeds by 11_start_rule.ms (ddof 0)")
FN_RULES = ("metrics.json -> ensemble.headline_row(splits, split) -> 11_start_rule.ms (ddof 0): the code of "
            "11_start_rule.cmd_collect")
FN_STATS = ("preds.npz -> ensemble.load_preds, 09_collect_results._rate, ensemble.error_stats, ensemble.pooled, "
            "ensemble.seed_ci: the body of 09_collect_results.stats_section")
FN_BOOT = FN_STATS.replace("ensemble.seed_ci", "ensemble.seed_averaged, ensemble.session_bootstrap (20,000 draws, "
                                               "seed 0)")


def fill_cells(cells: list[dict[str, Any]], f0: Mapping[str, tuple[dict | None, str]],
               starts: Mapping[tuple[str, str], tuple[dict | None, list[str]]],
               stats: Mapping[str, tuple[dict | None, list[str]]], P: Paths) -> None:
    """Every cell from its one source (module docstring, part 2); a cell whose source is absent or refused is missing
    with the reason."""
    for c in cells:
        fold, start, metric, kind = c["fold"], c["start"], c["metric"], c["kind"]
        if kind == "window":                              # both columns of the window row: the B' read record
            out, why = f0["B_prime"]
            src = {"file": B.rel(P.bprime_json), "keys": list(WINDOW_KEYS[start]), "function": FN_WINDOW}
            if out is None:
                _miss(c, why, src)
                continue
            w = out["window"][start]
            _fill(c, {"mse": w["mse"], "linf": w["linf"]},
                  (w["mse"]["mean"], w["mse"]["sd"], w["linf"]["mean"], w["linf"]["sd"]), src)
        elif start == "f0-rest":
            out, why = f0[fold]
            src = ({"file": B.rel(P.bprime_json), "keys": [BPRIME_KEY[metric]], "function": FN_BPRIME}
                   if fold == "B_prime" else
                   {"file": B.rel(P.ladder_json), "keys": [f"folds.{fold}.rungs.default.per_seed[f0-rest]."
                                                           f"{FIELD[metric]}"], "function": FN_LADDER})
            if out is None:
                _miss(c, why, src)
                continue
            e = out[metric]
            _fill(c, {"mean": e["mean"], "sd": e["sd"], "per_seed": e["values"]}, (e["mean"], e["sd"]), src)
        elif kind == "mean_sd":                           # tab:rules, lsq and cold
            rows, problems = starts[(fold, start)]
            root = P.root_of(fold)
            src = {"root": B.rel(root), "folders": [folder_name(fold, start, s) for s in SEEDS],
                   "split": split_of(fold, metric), "field": FIELD[metric], "function": FN_RULES}
            if rows is None:
                _miss(c, "; ".join(problems), src)
                continue
            vals = [float(rows[s][split_of(fold, metric)][FIELD[metric]]) for s in SEEDS]
            mean, sd = S11.ms(vals)
            _fill(c, {"mean": mean, "sd": sd, "per_seed": vals}, (mean, sd), src)
        else:                                             # tab:sota lsq column and note b
            st, problems = stats[fold]
            tgt, key = STATS_OF[metric]
            src = {"root": B.rel(P.root_of(fold)), "folders": [folder_name(fold, "lsq", s) for s in SEEDS],
                   "rate": rate_of(fold, metric), "target": tgt, "key": key,
                   "function": FN_STATS if kind == "mean_ci" else FN_BOOT}
            if st is None:
                _miss(c, "; ".join(problems), src)
                continue
            e = st[(rate_of(fold, metric), tgt)]
            if kind == "mean_ci":
                m, lo, hi = e[key]
                _fill(c, {"mean": m, "lo": lo, "hi": hi, "per_seed": [a[key] for a in e["per_seed"]]},
                      (m, lo, hi), src)
            else:
                lo, hi = e["bootstrap"][key]
                _fill(c, {"lo": lo, "hi": hi, "n_boot": e["bootstrap"]["n_boot"],
                          "n_sessions": e["bootstrap"]["n_sessions"]}, (lo, hi), src)


def bold_of(v: Mapping[str, Any]) -> str | None:
    """The caption's rule ("Bold: the lower value where the difference exceeds the seed spread. Ties and point-estimate
    margins inside a published spread are not marked."): 'f0-rest' for "lower", 'published' for "higher" outside the
    published spread (CHOICE: the submitted table has no such cell), None otherwise."""
    if v["label"] == "lower":
        return "f0-rest"
    if v["label"] == "higher" and v.get("inside_published_spread") is not True:
        return "published"
    return None


def verdict_rows(by_id: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The verdict of every f0-rest cell of tab:sota (``verdict``) with its bold mark, and the window row
    ("none" whatever its numbers). A missing f0-rest cell gets the label 'missing'."""
    out = []
    for fold, metric, name, P_, p_ in PUBLISHED:
        c = by_id[f"sota.{fold}.f0-rest.{metric}"]
        if c["status"] == OK:
            v = verdict(c["values"]["mean"], c["values"]["sd"], P_, p_)
        else:
            v = {"label": "missing", "margin": None, "s": None, "P": P_, "p": p_, "inside_published_spread": None}
        out.append({"fold": fold, "metric": metric, "comparator": name, "published": P_, "published_spread": p_,
                    "m": c["values"]["mean"] if c["status"] == OK else None, **v, "bold": bold_of(v),
                    "expected": EXPECTED[(fold, metric)], "agrees": v["label"] == EXPECTED[(fold, metric)]})
    v = verdict(None, None, None, window=True)
    out.append({"fold": "B_prime", "metric": "window", "comparator": WINDOW_COMPARATOR, "published": None,
                "published_spread": None, "m": None, **v, "bold": None, "expected": EXPECTED[("B_prime", "window")],
                "agrees": v["label"] == EXPECTED[("B_prime", "window")]})
    return out


def verdict_words(verdicts: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per fold: the words got and expected, row by row, and whether they agree."""
    out = {}
    for fold in FOLDS:
        vs = [v for v in verdicts if v["fold"] == fold]
        got = ", ".join(f"{SHORT_TEXT[v['metric']]} {v['label']}" for v in vs)
        exp = ", ".join(f"{SHORT_TEXT[v['metric']]} {v['expected']}" for v in vs)
        out[fold] = {"got": got, "expected": exp, "agrees": all(v["agrees"] for v in vs),
                     "submitted": SUBMITTED_VERDICT[fold]}
    return out


# ----------------------------------------------------------------------------------------------
# cross-check of the lsq and cold numbers against the records that hold them
# ----------------------------------------------------------------------------------------------
def record_values(ladder_json: Path, round2_json: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Per-seed lsq and cold numbers of the two records: the size ladder's reference rung (every fold, the four fields of
    split ``test``, only rows whose run has ``epochs_run`` 800 in the record: the ladder's B' seed 0 is the early-
    stopped run of another run set) and the read (A' and B', rotor MSE and L-inf). Returns the rows and
    notes on what was skipped."""
    rows: list[dict[str, Any]] = []
    notes: list[str] = []
    try:
        L = json.loads(Path(ladder_json).read_text(encoding="utf-8"))
        for fold in FOLDS:
            F = L["folds"][fold]
            for start, tag in START_TAG.items():
                for r in F["rungs"][SL.DEFAULT]["per_seed"][start]:
                    name, seed = r.get("run"), int(r["seed"])
                    ep = ((F.get("metrics_meta") or {}).get(name) or {}).get("epochs_run")
                    if name != folder_name(fold, start, seed) or ep != EPOCHS:
                        notes.append(f"ladder row {name} (seed {seed}, epochs_run {ep!r}): another run, not compared")
                        continue
                    rows += [{"record": B.rel(ladder_json), "fold": fold, "start": start, "seed": seed,
                              "split": SPLIT_2HZ, "field": k, "value": float(r[k])} for k in SL.READ_KEYS]
    except SOURCE_ERRORS as e:
        notes.append(f"{B.rel(ladder_json)}: not compared ({e!r})")
    try:
        R = json.loads(Path(round2_json).read_text(encoding="utf-8"))
        for fold in ("A_prime", "B_prime"):
            for start, tag in START_TAG.items():
                for field, label in ROUND2_LABEL.items():
                    vals = R[f"{fold}/{tag}/{label}"]["rpos"]
                    if len(vals) != len(SEEDS):
                        raise ValueError(f"{fold}/{tag}/{label}: {len(vals)} seeds")
                    rows += [{"record": B.rel(round2_json), "fold": fold, "start": start, "seed": s,
                              "split": SPLIT_2HZ, "field": field, "value": float(v)} for s, v in zip(SEEDS, vals)]
    except SOURCE_ERRORS as e:
        notes.append(f"{B.rel(round2_json)}: not compared ({e!r})")
    return rows, notes


def cross_check(starts: Mapping[tuple[str, str], tuple[dict | None, list[str]]], records: Sequence[Mapping[str, Any]],
                notes: Sequence[str]) -> dict[str, Any]:
    """Every record value against the same number of the folder read here: MATCH when |difference| <= CROSS_TOL.
    Status MISMATCH (any row), MATCH (every compared row), 'not available' (nothing compared)."""
    rows = []
    for r in records:
        got_rows = starts[(r["fold"], r["start"])][0]
        if got_rows is None:
            rows.append({**r, "got": None, "abs_diff": None, "result": NOT_AVAILABLE})
            continue
        got = float(got_rows[r["seed"]][r["split"]][r["field"]])
        diff = abs(got - r["value"])
        rows.append({**r, "got": got, "abs_diff": diff,
                     "result": MATCH if math.isfinite(diff) and diff <= CROSS_TOL else MISMATCH})
    results = {x["result"] for x in rows}
    status = MISMATCH if MISMATCH in results else (MATCH if MATCH in results else NOT_AVAILABLE)
    compared = [x["abs_diff"] for x in rows if x["abs_diff"] is not None]
    return {"status": status, "tolerance": CROSS_TOL, "n_compared": len(compared),
            "max_abs_diff": max(compared) if compared else None, "rows": rows, "notes": list(notes)}


# ----------------------------------------------------------------------------------------------
# collect
# ----------------------------------------------------------------------------------------------
def collect(P: Paths, command: str = "") -> tuple[dict[str, Any], int]:
    """The record of the collection and the exit code (module docstring, part 2)."""
    f0: dict[str, tuple[dict | None, str]] = {fold: f0rest_from_ladder(P.ladder_json, fold) for fold in ("C", "A_prime")}
    f0["B_prime"] = f0rest_from_bprime(P.bprime_json)
    starts: dict[tuple[str, str], tuple[dict | None, list[str]]] = {}
    facts: dict[str, Any] = {}
    for fold in FOLDS:
        for start in START_TAG:
            rows, problems, fx = read_start(P.root_of(fold), fold, start)
            starts[(fold, start)] = (rows, problems)
            facts.update(fx)
    stats: dict[str, tuple[dict | None, list[str]]] = {}
    for fold in FOLDS:
        if starts[(fold, "lsq")][0] is None:
            stats[fold] = (None, ["the lsq folders did not pass their checks: " + "; ".join(starts[(fold, "lsq")][1])])
        else:
            stats[fold] = lsq_stats(P.root_of(fold), fold)
    cells = cell_specs()
    fill_cells(cells, f0, starts, stats, P)
    by_id = {c["id"]: c for c in cells}
    verdicts = verdict_rows(by_id)
    for c in cells:
        c["bold"] = False
    for v in verdicts:
        if v["metric"] != "window":
            by_id[f"sota.{v['fold']}.f0-rest.{v['metric']}"]["bold"] = v["bold"] == "f0-rest"
    records, notes = record_values(P.ladder_json, P.round2_json)
    cc = cross_check(starts, records, notes)
    missing = [c["id"] for c in cells if c["status"] != OK]
    code = EXIT_MISSING if missing else (EXIT_MISMATCH if cc["status"] == MISMATCH else 0)
    rec = {
        "plan": "71.19 (the comparison table and the start-rule table of the headline form), 71.5 (verdicts)",
        "time": B.stamp(), "host": socket.gethostname(), "command": command,
        "inputs": {"runs_root_c": B.rel(P.runs_root_c), "runs_root_ab": B.rel(P.runs_root_ab),
                   "ladder_json": B.rel(P.ladder_json), "bprime_json": B.rel(P.bprime_json),
                   "round2_json": B.rel(P.round2_json)},
        "variant": VARIANT, "seeds": list(SEEDS), "epochs": EPOCHS, "run_set_min_epochs": RUN_SET_MIN_EPOCHS,
        "test_sessions": {f: list(v) for f, v in TEST_IDS.items()},
        "f0_rest_sources": {f: (why if out is None else "ok: " + why) for f, (out, why) in f0.items()},
        "folders": facts,
        "folder_problems": {f"{fold}/{start}": pr for (fold, start), (_, pr) in starts.items() if pr},
        "published": [{"fold": f, "metric": m, "comparator": n, "P": a, "p": b} for f, m, n, a, b in PUBLISHED],
        "cells": cells, "verdicts": verdicts, "verdict_words": verdict_words(verdicts), "cross_check": cc,
        "missing": missing,
        "not_collected": "the two post hoc rows of tab:rules (all states steady, rotor-only fit) keep their submitted "
                         "numbers with the label of the signed-residue form (plan 71.13, 71.19)",
        "exit_code": code,
    }
    return rec, code


def _num(x: Any, nd: int) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    return f"{v:.{nd}f}" if math.isfinite(v) else "-"


def render_md(rec: Mapping[str, Any]) -> str:
    """The Markdown of a record (numbers only from the record)."""
    by_id = {c["id"]: c for c in rec["cells"]}
    vby = {(v["fold"], v["metric"]): v for v in rec["verdicts"]}

    def new(cid: str) -> str:
        c = by_id[cid]
        if c["status"] != OK:
            return "MISSING"
        return f"**{c['printed']}**" if c["bold"] else c["printed"]

    def old(cid: str) -> str:
        c = by_id[cid]
        return f"**{c['submitted']}**" if c["submitted_bold"] else c["submitted"]

    L = ["# Step 25 (plan 71.19): the comparison table and the start-rule table of the headline form (v3d-rpos)", "",
         f"Collected {rec['time']} on host `{rec['host']}` by `scripts/25_headline_tables.py {rec['command']}`. "
         "Arithmetic on reads already made: no model was evaluated, no test session was read anew. Declared start "
         f"(f0-rest): folds C and A' from `{rec['inputs']['ladder_json']}` (reference rung), fold B' from "
         f"`{rec['inputs']['bprime_json']}` (plan 71.18). lsq and cold: the stored folders of the headline runs, fold C "
         f"under `{rec['inputs']['runs_root_c']}`, folds A' and B' under `{rec['inputs']['runs_root_ab']}`. Seed "
         "mean +- sd in the population form (ddof 0). New cells are printed with the decimals of the submitted cell; "
         "the submitted cell (`v3d-v1`, another model form) is shown beside each for orientation only.", ""]
    L += ["## 1. Comparison with published models (tab:sota)", ""]
    for fold in FOLDS:
        body = []
        for metric in SOTA_ROWS[fold]:
            v = vby[(fold, metric)]
            pub = (v["comparator"] if metric == "window" else
                   f"{v['comparator']}: {v['published']}" + ("" if v["published_spread"] is None
                                                             else f" +- {v['published_spread']}"))
            if v.get("bold") == "published":
                pub = f"**{pub}**"
            body.append([METRIC_TEXT[metric], pub, new(f"sota.{fold}.f0-rest.{metric}"),
                         old(f"sota.{fold}.f0-rest.{metric}"), new(f"sota.{fold}.lsq.{metric}"),
                         old(f"sota.{fold}.lsq.{metric}"), f"{v['expected']} / {v['label']}"])
        w = rec["verdict_words"][fold]
        L += [f"### Fold {FOLD_LABEL[fold]}", "",
              markdown_table(["metric", "published (lowest in the row)", "f0-rest, new", "f0-rest, submitted",
                              "lsq, new", "lsq, submitted", "verdict expected / got"], body, "lllllll"), "",
              f"Verdict words got: {w['got']}. Expected (plan 71.5, 71.18): {w['expected']} "
              f"(**{'AGREES' if w['agrees'] else 'DIFFERS'}**). Submitted sentence: \"{w['submitted']}\"", ""]
    body = [[FOLD_LABEL[c["fold"]], METRIC_TEXT[c["metric"]], new(c["id"]), old(c["id"])]
            for c in rec["cells"] if c["table"] == "tab:sota note b"]
    L += ["### Note b: session-bootstrap 95 % intervals of the lsq MSE cells", "",
          markdown_table(["fold", "metric", "new", "submitted"], body, "llll"), "",
          "Bold (caption of tab:sota): the lower value where the difference exceeds the seed spread. Ties and "
          "point-estimate margins inside a published spread are not marked. The lsq column is never marked.", ""]
    L += ["## 2. Verdicts in full (plan 71.5, on the unrounded m and s, P as printed, margin = P - m)", ""]
    body = []
    for v in rec["verdicts"]:
        body.append([FOLD_LABEL[v["fold"]], METRIC_TEXT[v["metric"]], v["comparator"], _num(v["m"], 4),
                     _num(v["s"], 4), "-" if v["published"] is None else v["published"],
                     "-" if v["published_spread"] is None else v["published_spread"], _num(v["margin"], 4),
                     f"**{v['label']}**", "-" if v["inside_published_spread"] is None else
                     ("yes" if v["inside_published_spread"] else "no"), v["bold"] or "-", v["expected"],
                     "yes" if v["agrees"] else "NO"])
    L += [markdown_table(["fold", "metric", "comparator", "m", "s", "P", "p", "margin", "verdict",
                          "inside p", "bold", "expected", "agrees"], body, "lllrrrrrlllll"), "",
          "Rule (plan 71.5): the window protocol is \"none\" before any margin is computed; |margin| <= s is \"tie\" "
          "(precedence over the rules below); margin > s is \"point\" if margin <= p, else \"lower\"; margin < -s is "
          "\"higher\". The expected words are a check, never forced.", ""]
    L += ["## 3. Start-rule table (tab:rules), rows declared start, lsq and cold", ""]
    for title, metrics in RULES_BLOCKS:
        header = ["rule", ""] + [f"{FOLD_LABEL[f]}: {'MSE' if m.endswith('mse') else 'L-inf'}"
                                 for f in FOLDS for m in metrics]
        body = []
        for start in STARTS:
            ids = [f"rules.{start}.{m}.{f}" for f in FOLDS for m in metrics]
            body.append([RULES_LABEL[start], "new"] + [new(i) for i in ids])
            body.append(["", "submitted"] + [old(i) for i in ids])
        L += [f"### {title}", "", markdown_table(header, body, "ll" + "r" * 6), ""]
    L += [f"Not collected: {rec['not_collected']}.", ""]
    cc = rec["cross_check"]
    L += ["## 4. Cross-check: the per-seed lsq and cold numbers read here against the records that hold them", "",
          f"Status: **{cc['status']}** ({cc['n_compared']} values compared, largest difference "
          f"{_num(cc['max_abs_diff'], 9) if cc['max_abs_diff'] is not None else '-'}, tolerance {cc['tolerance']:g}).",
          ""]
    bad = [r for r in cc["rows"] if r["result"] == MISMATCH]
    if bad:
        L += [markdown_table(["record", "fold", "start", "seed", "field", "record value", "got", "abs diff"],
                             [[r["record"], FOLD_LABEL[r["fold"]], r["start"], r["seed"], r["field"],
                               _num(r["value"], 6), _num(r["got"], 6), _num(r["abs_diff"], 6)] for r in bad],
                             "llllllrr"), ""]
    L += [f"* {n}" for n in cc["notes"]] + ([""] if cc["notes"] else [])
    L += ["## 5. Missing cells", ""]
    if rec["missing"]:
        L += [f"* `{by_id[i]['id']}`: {by_id[i]['reason']}" for i in rec["missing"]] + [""]
    else:
        L += ["None.", ""]
    L += ["## 6. Sources", "", markdown_table(
        ["cell", "source", "function"],
        [[c["id"], ", ".join(f"{k}: {v}" for k, v in c["source"].items() if k != "function"), c["source"]["function"]]
         for c in rec["cells"]], "lll"), ""]
    return _ascii("\n".join(L))


def write_record(P: Paths, rec: Mapping[str, Any]) -> str:
    """``<reports-dir>/step25_headline_tables.{json,md}`` (temporary file, then rename; ASCII only). Returns the
    Markdown."""
    md = render_md(rec)
    B.atomic_write_text(P.out_json, json.dumps(_jsonable(rec), indent=1, ensure_ascii=True) + "\n")
    B.atomic_write_text(P.out_md, md + "\n")
    return md


# ----------------------------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------------------------
def _exists(p: Path) -> str:
    return "exists" if Path(p).exists() else "ABSENT"


def cmd_plan(args: argparse.Namespace) -> int:
    """Names and existence only: nothing is opened."""
    P = paths_of(args)
    log(f"[plan] variant {VARIANT}, folds {', '.join(FOLD_LABEL[f] for f in FOLDS)}, seeds {list(SEEDS)}, "
        f"epochs_run {EPOCHS}, run-set min_epochs {RUN_SET_MIN_EPOCHS}; nothing is opened")
    for what, p in (("runs root of fold C", P.runs_root_c), ("runs root of folds A' and B'", P.runs_root_ab),
                    ("ladder record (f0-rest of C and A')", P.ladder_json), ("B' read record", P.bprime_json),
                    ("round-2 record (cross-check)", P.round2_json), ("reports folder", P.reports_dir)):
        log(f"[plan] {what}: {B.rel(p)} ({_exists(p)})")
    body = []
    for fold in FOLDS:
        root = P.root_of(fold)
        for start in START_TAG:
            for s in SEEDS:
                name = folder_name(fold, start, s)
                prim = SL.run_name(VARIANT, fold, "oracle", s)
                body.append([FOLD_LABEL[fold], start, s, name, B.L17._files(root / name, SL.FOLDER_FILES),
                             "present" if (root / prim / "done.json").exists() else "absent"])
    print(markdown_table(["fold", "start", "seed", "folder", "files", "done.json of its run"], body, "llllll"),
          flush=True)
    log("[plan] published comparators (lowest in each row of tab:sota) and the expected verdict words:")
    for fold, metric, name, P_, p_ in PUBLISHED:
        log(f"  {FOLD_LABEL[fold]} {METRIC_TEXT[metric]}: {name} {P_}" + ("" if p_ is None else f" (spread {p_})")
            + f"; expected {EXPECTED[(fold, metric)]}")
    log(f"  B' {METRIC_TEXT['window']}: {WINDOW_COMPARATOR}; expected {EXPECTED[('B_prime', 'window')]}")
    log(f"[plan] {len(cell_specs())} cells:")
    for c in cell_specs():
        log(f"  {c['id']}: {c['kind']}, submitted {c['submitted']}")
    log(f"[plan] record: {B.rel(P.out_json)} ({_exists(P.out_json)}), {B.rel(P.out_md)} ({_exists(P.out_md)})")
    return 0


def cmd_collect(args: argparse.Namespace, argv: Sequence[str] | None = None) -> int:
    P = paths_of(args)
    command = " ".join(argv if argv is not None else sys.argv[1:])
    rec, code = collect(P, command)
    md = write_record(P, rec)
    print(md, flush=True)
    log(f"[collect] -> {B.rel(P.out_json)}, {B.rel(P.out_md)}")
    if rec["missing"]:
        log(f"[collect] {len(rec['missing'])} cell(s) MISSING (listed in section 5); exit {EXIT_MISSING}")
    if rec["cross_check"]["status"] == MISMATCH:
        log(f"[collect] cross-check MISMATCH against the records (section 4)" + ("" if rec["missing"] else
                                                                                f"; exit {EXIT_MISMATCH}"))
    for fold, w in rec["verdict_words"].items():
        log(f"[collect] fold {FOLD_LABEL[fold]} verdict words: expected {w['expected']} / got {w['got']} "
            f"({'agrees' if w['agrees'] else 'DIFFERS'})")
    return code


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rep = REPO_ROOT / "reports"
    for name, text in (("plan", "names and existence only (nothing is opened)"),
                       ("collect", "identity checks, cells, verdicts, the record (exit 2: a cell missing, 3: a "
                                   "cross-check mismatch)")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--runs-root-c", default=str(rep / "runs"), help="fold C run folders (reports/runs)")
        p.add_argument("--runs-root-ab", default=str(rep / "runs_minep800"),
                       help="fold A' and B' run folders (reports/runs_minep800)")
        p.add_argument("--ladder-json", default=str(rep / "step17_size_ladder.json"),
                       help="the size ladder's record (reports/step17_size_ladder.json)")
        p.add_argument("--bprime-json", default=str(rep / "step25_headline_bprime.json"),
                       help="the B' read record (reports/step25_headline_bprime.json)")
        p.add_argument("--round2-json", default=str(rep / "step15_rpos_round2.json"),
                       help="the record of plan 36.12, cross-check only (reports/step15_rpos_round2.json)")
        p.add_argument("--reports-dir", default=str(rep), help="where the record is written (reports)")
    args = ap.parse_args(argv)
    if args.cmd == "collect":
        return cmd_collect(args, argv)
    return cmd_plan(args)


if __name__ == "__main__":
    sys.exit(main())
