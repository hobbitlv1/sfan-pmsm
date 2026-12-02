#!/usr/bin/env python
"""Step 25 (the last paragraph of 71.5): the table of the baselines retrained on the Paderborn folds
(``tab:retrained``) for the headline form ``v3d-rpos``: its SFAN v3d cells, its verdict cells, its bold marks and the
sentences of the manuscript that count its verdict cells, recomputed against the new SFAN columns. Arithmetic on reads
already made: no run folder is opened, no model is evaluated, nothing is trained.

    python -I -B scripts/25_headline_retrained.py selfcheck [--baselines-json B]
    python -I -B scripts/25_headline_retrained.py collect   [--baselines-json B] [--headline-json H] [--tex T]
                                                            [--reports-dir D]

Defaults: ``--baselines-json reports/step17_baselines.json`` (the record the submitted table was built from),
``--headline-json reports/step25_headline_tables.json`` (the cells of the headline form), ``--tex
paper/symmetry/main.tex`` (read only, to give the line of each counting sentence), ``--reports-dir reports`` (the
outputs ``step25_headline_retrained.{json,md}``). Relative paths are taken from the repository root.

1. HOW THE SUBMITTED CELLS OF tab:retrained AND THE SENTENCES THAT COUNT THEM WERE COMPUTED (signed-residue form)
=================================================================================================================

(a) The SFAN v3d cells, rotor MSE and worst case on the test sessions at 2 Hz: column "SFAN v3d" = f0-rest in the
measured-start blocks and cold in the zero-start blocks, column "SFAN v3d, lsq" = lsq.
``scripts/17_baselines_collect.py read`` -> ``baselines_collect.read`` -> ``read_sfan`` ->
``16_gru_collect.read_folder`` on the folders of ``16_gru_collect.SFAN_BASE`` (fold C
``sfan__v3-dense__C__<init>__dg-slew1__s<seed>``, folds A' and B' ``sfan__v3d-v1__<fold>__<init>__dg-slew1__s<seed>``)
with the init tags of ``SFAN_ROWS`` (``oracle-f0rest`` = f0-rest,
``oracle`` = lsq, ``cold``): ``ensemble.headline_row(metrics.json["splits"], "test")``, fields ``pooled_mse`` and
``linf_max``; seeds by ``summarise`` / ``msd`` (mean and population sd). Record ``reports/step17_baselines.json``: per
seed ``sfan.folds.<fold>.per_seed.<label>.test[i].{pooled_mse,linf_max}`` (the label of each start in
``sfan.labels``), summary ``sfan.folds.<fold>.rows.<label>.test``; printed in tables B1-B3 of
``reports/step17_baselines.md``. These per-seed values are the SFAN comparator of every verdict cell (c).
(b) The baseline values: the same record, ``baselines_collect.read_rows`` (``read_folder`` with ``require_init``,
``summarise``): per seed ``classes.<class>.folds.<fold>.<row>.per_seed.test[i]``, summary ``...<row>.test``. The rows
of each column are ``COLUMNS`` below (the TCN's variant is its start; the random forest prints its fixed row, whose
values equal the searched one; gradient boosting prints the means of its fixed and searched rows, single models).
(c) The verdict words: ``baselines_collect.read_rows`` -> ``_verdicts`` -> ``pilot.compare(baseline per-seed values,
SFAN per-seed values)`` (the larger-sd rule: difference of the means against the larger of the two seed sds, ddof 0;
"better" = the baseline lower) with ``baselines_collect.COMPARATORS``: an oracle-class row against f0-rest and against
lsq, a cold-class row against cold. Stored as
``classes.<class>.folds.<fold>.<row>.verdicts.<comparator>.<field>.class``, printed in table B5 of the markdown. The
table prints for the measured-start class the verdict against f0-rest only (the caption: lsq "stands beside it without
a verdict"), for the zero-start class the verdict against cold, with "indistinguishable" printed as "tie". The
random-forest and gradient-boosting columns print one word for their two stored rows (both rows agree in every
submitted cell).
(d) The bold marks: no code was found. This tool applies the caption's rule ("a reference value of SFAN v3d that every
baseline of its class is worse than beyond the seed spread") as: bold when every stored row of the class has the class
"worse" in (c). It reproduces every submitted mark.
(e) The sentences that count or summarize verdict cells of this table (``SENTENCES``; the lines of main.tex at commit
1871a42, the words unchanged since the submission commit b8b5bc5): line 600 the tuned GRU against the declared start
("10 of the 15 cells") and against lsq ("9 better, 5 tied and 1 worse"); line 602 the LSTM on the pooled rotor MSE
("one tie"), the LSTM worst case under the measured start ("one fold per recipe"), the raw-input TCN ("worse ... on
both signals on every fold"), the stateless models on the pooled rotor MSE ("on all three folds") and on the worst case
("The one cell"); line 977 "none of the retrained architectures was better" with "indistinguishable on A'", and "five
of the eight zero-start columns"; line 1008 "none of the retrained architectures (...) was better". No code was found
for any of these counts (the specification says that the tuned GRU's tally was "computed by script from the two JSON files";
no such script is tracked). This tool counts the verdict cells inside each sentence's own scope, with the same
function and words as (c).
Two sentences count beyond this table. The tuned GRU's tallies of line 600 run over five metrics per fold (15 cells);
nine of them are not cells of tab:retrained (four-target MSE and L-inf at 2 Hz and the robust rotor L-inf after burn-in,
``reports/step16_gru_hpobest.json``) and have no new SFAN value in the one source of 71.23, so only the six rotor cells
are recounted. The tally against lsq compares with a column that the table prints without a verdict (the record's
``verdicts.lsq``); it is recounted the same way against the new lsq values.
Not counted (no SFAN cell in them): the tuned against the fixed recipe ("with the worst case tied on C and lower on A'
and B'", "tuned against fixed within the larger seed sd on every fold", "the search moved three of six values beyond
the seed sd"). The ratios in these sentences ("4--28 times the pooled MSE of the declared start" and the like) are
values, not counts of verdict cells, and are not recomputed here.
(f) The parameter rows: not collected (no SFAN per-seed value in them).

2. WHAT THIS TOOL DOES
======================

``selfcheck`` (writes nothing): the SFAN per-seed values of the submitted form from ``--baselines-json`` (a), the stored
per-seed values of the baselines (b), every verdict recomputed by ``pilot.compare`` and compared with the class the
record stored (c); then every printed cell of the table (SFAN values, baseline values, verdict words), every bold mark
(d), the header claim "fixed = searched" of the random forest, and the claims of every counting sentence (e), against
the submitted table as printed (``SUBMITTED_ROWS`` and ``SENTENCES``, copied from paper/symmetry/main.tex). Exit 0
only when everything is reproduced, else 1 with the list.

``collect``: the self-check first (exit 1, nothing written, when it fails). Then the new SFAN per-seed values from
``--headline-json`` only, the cells ``rules.{f0-rest,lsq,cold}.pm_{mse,linf}.{C,A_prime,B_prime}``
(``values.per_seed``), refused (exit 1, nothing written) when the record's ``exit_code`` is not 0, its ``missing`` is
not empty, its ``cross_check.status`` is not MATCH, or a cell is absent, not ``ok``, or not made of three finite seeds
(and the further checks marked CHOICE in ``headline_problems``). Every verdict cell, bold mark and counting claim is
recomputed against the new SFAN column of its start class by the same function. Outputs
``<reports-dir>/step25_headline_retrained.{json,md}`` (ASCII only, a temporary file then a rename): every SFAN cell new
beside submitted, every verdict cell new beside
submitted with both means, both seed sds, the difference and the threshold (for the new and for the submitted form),
the bold marks, every counting sentence with its line in ``--tex`` and its claims (as printed, recomputed on the
submitted form, recomputed on the new form), the list of every cell, mark and claim that changes, and the sources.
No marker: no run folder is opened, the result is arithmetic on reads already made, and the outputs are rewritten on
every call. No path inside a run folder (a folder ``runs*`` under a folder ``reports``) is accepted as an input or an
output.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Mapping, Sequence  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from thermal.eval import pilot as P  # noqa: E402

# ----------------------------------------------------------------------------------------------
# names
# ----------------------------------------------------------------------------------------------
PLAN = "71.23 (tab:retrained for the headline form), 71.5 last paragraph (verdicts by the larger-sd rule)"
DEFAULT_BASELINES = "reports/step17_baselines.json"
DEFAULT_HEADLINE = "reports/step25_headline_tables.json"
DEFAULT_TEX = "paper/symmetry/main.tex"
DEFAULT_REPORTS = "reports"
OUT_STEM = "step25_headline_retrained"
VARIANT = "v3d-rpos"

FOLDS: tuple[str, ...] = ("C", "A_prime", "B_prime")
FOLD_LABEL: dict[str, str] = {"C": "C", "A_prime": "A'", "B_prime": "B'"}
SEEDS: tuple[int, ...] = (0, 1, 2)
METRICS: tuple[str, ...] = ("pm_mse", "pm_linf")
#: field of ``ensemble.headline_row`` in the per-seed rows of the baselines record
FIELD: dict[str, str] = {"pm_mse": "pooled_mse", "pm_linf": "linf_max"}
#: the row labels of the table
METRIC_TEXT: dict[str, str] = {"pm_mse": "rotor MSE", "pm_linf": "worst case"}
MEASURED, ZERO = "measured", "zero"
CLASSES: tuple[str, ...] = (MEASURED, ZERO)
#: the SFAN start each class is judged against (the caption), and the record's start class of its rows
COMPARATOR: dict[str, str] = {MEASURED: "f0-rest", ZERO: "cold"}
RECORD_START_CLASS: dict[str, str] = {MEASURED: "oracle", ZERO: "cold"}
LSQ = "lsq"
STARTS: tuple[str, ...] = ("f0-rest", "lsq", "cold")
#: the SFAN columns of the table: (column label, class, start)
SFAN_COLUMNS: tuple[tuple[str, str, str], ...] = (("SFAN v3d", MEASURED, "f0-rest"), ("SFAN v3d, lsq", MEASURED, "lsq"),
                                                  ("SFAN v3d", ZERO, "cold"))
#: the words of the table ("indistinguishable" printed as "tie")
PAPER_WORD: dict[str, str] = {P.BETTER: "better", P.WORSE: "worse", P.SAME: "tie", P.NA: "n/a"}

GRU_F, GRU_T = "GRU, fixed recipe", "GRU, tuned on validation"
LSTM_F, LSTM_T = "LSTM, fixed recipe (width 71)", "LSTM, tuned on validation (width 55)"
TCN, EWMA = "raw-input TCN", "EWMA-TCN"
RF, HGB = "random forest (fixed = searched)", "gradient boosting, fixed / searched"


@dataclass(frozen=True)
class Column:
    """A baseline column of the table: per class, the stored rows behind its verdict word and behind its value."""

    label: str
    verdict_rows: Mapping[str, tuple[str, ...]]
    value_rows: Mapping[str, tuple[str, ...]]


# CHOICE: the random-forest column prints one value (its fixed row; the header says fixed = searched, checked by the
# self-check) and its verdict word combines both stored rows; the gradient-boosting column prints the means of both rows
# ("a / b", single models) and its one word combines both rows. A column whose rows disagree gets "mixed (...)", as the
# transfer tool does (``combine``).
COLUMNS: tuple[Column, ...] = (
    Column(GRU_F, {MEASURED: ("gru/ref/oracle",), ZERO: ("gru/ref/cold",)},
           {MEASURED: ("gru/ref/oracle",), ZERO: ("gru/ref/cold",)}),
    Column(GRU_T, {MEASURED: ("gru/hpobest/oracle",), ZERO: ("gru/hpobest/cold",)},
           {MEASURED: ("gru/hpobest/oracle",), ZERO: ("gru/hpobest/cold",)}),
    Column(LSTM_F, {MEASURED: ("lstm/ref/oracle",), ZERO: ("lstm/ref/cold",)},
           {MEASURED: ("lstm/ref/oracle",), ZERO: ("lstm/ref/cold",)}),
    Column(LSTM_T, {MEASURED: ("lstm/hpobest/oracle",), ZERO: ("lstm/hpobest/cold",)},
           {MEASURED: ("lstm/hpobest/oracle",), ZERO: ("lstm/hpobest/cold",)}),
    Column(TCN, {MEASURED: ("tcn/oracle/oracle",), ZERO: ("tcn/cold/cold",)},
           {MEASURED: ("tcn/oracle/oracle",), ZERO: ("tcn/cold/cold",)}),
    Column(EWMA, {ZERO: ("ewma_tcn/tpel/cold",)}, {ZERO: ("ewma_tcn/tpel/cold",)}),
    Column(RF, {ZERO: ("rf/ref/cold", "rf/tuned/cold")}, {ZERO: ("rf/ref/cold",)}),
    Column(HGB, {ZERO: ("hgb/ref/cold", "hgb/tuned/cold")}, {ZERO: ("hgb/ref/cold", "hgb/tuned/cold")}),
)
COLUMN_BY_LABEL: dict[str, Column] = {c.label: c for c in COLUMNS}
RF_ROWS: tuple[str, str] = ("rf/ref/cold", "rf/tuned/cold")


def columns_of(cls: str) -> list[Column]:
    """The baseline columns with a model of the class, in the table's order."""
    return [c for c in COLUMNS if cls in c.verdict_rows]


# ----------------------------------------------------------------------------------------------
# the submitted table, copied from paper/symmetry/main.tex (tab:retrained; identical in the submission commit b8b5bc5)
# ----------------------------------------------------------------------------------------------
#: (fold, class, metric) -> (SFAN v3d as printed, bold, SFAN v3d lsq as printed or None, ((value, verdict word) of each
#: baseline column of the class, in the table's order))
SUBMITTED_ROWS: dict[tuple[str, str, str], tuple[str, bool, str | None, tuple[tuple[str, str], ...]]] = {
    ("C", MEASURED, "pm_mse"): ("0.50 +- 0.06", True, "0.80 +- 0.05", (
        ("6.01 +- 1.72", "worse"), ("1.50 +- 0.38", "worse"), ("3.08 +- 0.68", "worse"), ("3.03 +- 1.06", "worse"),
        ("13.79 +- 3.09", "worse"))),
    ("C", MEASURED, "pm_linf"): ("3.30 +- 0.11", True, "7.11 +- 0.99", (
        ("8.73 +- 1.81", "worse"), ("9.46 +- 2.61", "worse"), ("11.01 +- 3.02", "worse"), ("14.75 +- 6.73", "worse"),
        ("16.72 +- 1.57", "worse"))),
    ("C", ZERO, "pm_mse"): ("7.88 +- 0.19", False, None, (
        ("15.09 +- 2.81", "worse"), ("15.87 +- 5.85", "worse"), ("13.55 +- 4.26", "worse"), ("10.46 +- 3.26", "tie"),
        ("15.03 +- 0.70", "worse"), ("23.06 +- 3.86", "worse"), ("27.49 +- 0.26", "worse"),
        ("18.57 / 20.47", "worse"))),
    ("C", ZERO, "pm_linf"): ("30.56 +- 0.05", False, None, (
        ("38.95 +- 2.99", "worse"), ("29.08 +- 1.44", "better"), ("35.29 +- 8.29", "tie"), ("26.32 +- 1.99", "better"),
        ("30.22 +- 0.95", "tie"), ("26.40 +- 3.49", "better"), ("22.93 +- 0.35", "better"),
        ("20.63 / 22.26", "better"))),
    ("A_prime", MEASURED, "pm_mse"): ("1.02 +- 0.07", False, "0.99 +- 0.07", (
        ("4.37 +- 0.84", "worse"), ("1.56 +- 1.16", "tie"), ("2.72 +- 0.59", "worse"), ("3.22 +- 0.71", "worse"),
        ("4.33 +- 0.67", "worse"))),
    ("A_prime", MEASURED, "pm_linf"): ("5.67 +- 0.19", False, "5.65 +- 0.19", (
        ("8.52 +- 1.10", "worse"), ("5.46 +- 0.55", "tie"), ("8.65 +- 2.96", "worse"), ("7.27 +- 2.82", "tie"),
        ("8.03 +- 0.10", "worse"))),
    ("A_prime", ZERO, "pm_mse"): ("1.52 +- 0.09", True, None, (
        ("7.56 +- 1.75", "worse"), ("4.99 +- 1.04", "worse"), ("5.69 +- 1.24", "worse"), ("9.12 +- 2.41", "worse"),
        ("5.77 +- 0.30", "worse"), ("15.15 +- 0.98", "worse"), ("21.18 +- 0.21", "worse"), ("10.41 / 11.94", "worse"))),
    ("A_prime", ZERO, "pm_linf"): ("9.61 +- 0.32", True, None, (
        ("29.46 +- 2.63", "worse"), ("29.58 +- 1.09", "worse"), ("23.81 +- 0.68", "worse"), ("27.54 +- 2.17", "worse"),
        ("22.63 +- 1.56", "worse"), ("18.29 +- 2.84", "worse"), ("17.31 +- 0.37", "worse"),
        ("13.89 / 10.97", "worse"))),
    ("B_prime", MEASURED, "pm_mse"): ("0.74 +- 0.08", True, "0.77 +- 0.06", (
        ("3.99 +- 1.19", "worse"), ("1.34 +- 0.45", "worse"), ("2.46 +- 0.68", "worse"), ("3.89 +- 1.66", "worse"),
        ("6.99 +- 1.49", "worse"))),
    ("B_prime", MEASURED, "pm_linf"): ("4.28 +- 0.17", False, "4.96 +- 0.22", (
        ("5.90 +- 0.64", "worse"), ("3.87 +- 0.45", "tie"), ("6.52 +- 2.61", "tie"), ("6.22 +- 1.26", "worse"),
        ("9.83 +- 0.59", "worse"))),
    ("B_prime", ZERO, "pm_mse"): ("3.12 +- 0.13", True, None, (
        ("6.45 +- 2.06", "worse"), ("5.04 +- 1.63", "worse"), ("11.65 +- 3.98", "worse"), ("12.06 +- 2.88", "worse"),
        ("8.33 +- 1.45", "worse"), ("20.41 +- 1.24", "worse"), ("27.93 +- 0.50", "worse"), ("18.69 / 19.10", "worse"))),
    ("B_prime", ZERO, "pm_linf"): ("12.08 +- 0.24", True, None, (
        ("31.83 +- 1.96", "worse"), ("30.27 +- 0.70", "worse"), ("31.70 +- 2.47", "worse"), ("32.42 +- 4.31", "worse"),
        ("18.48 +- 3.03", "worse"), ("24.32 +- 4.66", "worse"), ("16.74 +- 0.43", "worse"),
        ("15.69 / 16.10", "worse"))),
}


def submitted_sfan(fold: str, start: str, metric: str) -> str:
    """The submitted SFAN cell of a start (f0-rest and lsq in the measured block, cold in the zero block)."""
    cls = ZERO if start == "cold" else MEASURED
    sf, _, lsq, _ = SUBMITTED_ROWS[(fold, cls, metric)]
    return lsq if start == LSQ else sf


def submitted_base(fold: str, cls: str, column: str, metric: str) -> tuple[str, str]:
    """(value, verdict word) of a baseline cell as printed."""
    cols = [c.label for c in columns_of(cls)]
    return SUBMITTED_ROWS[(fold, cls, metric)][3][cols.index(column)]


# ----------------------------------------------------------------------------------------------
# the sentences that count verdict cells of this table (main.tex; lines at commit 1871a42)
# ----------------------------------------------------------------------------------------------
#: a verdict cell: (fold, class, column label, metric)
CellKey = tuple[str, str, str, str]


@dataclass(frozen=True)
class Claim:
    """What a sentence says about a set of verdict cells.

    ``what``: "tally" (worse / tie / better counts), "count:<word>" (how many cells have the word), "where:<word>" (the
    cells with the word), "rows:<word>" (the table rows, fold / class / metric, in which some cell has the word).
    ``against``: "class" (the SFAN column of the cell's class, the verdict printed in the table) or "lsq".
    ``printed``: the claim as the sentence states it, in the form ``claim_text`` gives."""

    what: str
    cells: tuple[CellKey, ...]
    printed: str
    against: str = "class"


@dataclass(frozen=True)
class Sentence:
    sid: str
    line: int                      # line of paper/symmetry/main.tex at commit 1871a42
    fragment: str                  # the words of the sentence, as written in main.tex
    claims: tuple[Claim, ...]
    note: str = ""


def cells_of(columns: Sequence[str], classes: Sequence[str], metrics: Sequence[str],
             folds: Sequence[str] = FOLDS) -> tuple[CellKey, ...]:
    """The verdict cells of the columns, classes, metrics and folds (a column without a model of a class is skipped)."""
    return tuple((f, c, col, m) for f in folds for c in classes for col in columns for m in metrics
                 if c in COLUMN_BY_LABEL[col].verdict_rows)


def cell_name(k: CellKey) -> str:
    f, c, col, m = k
    return f"{FOLD_LABEL[f]} | {c} | {col} | {METRIC_TEXT[m]}"


def row_name(k: CellKey) -> str:
    f, c, _, m = k
    return f"{FOLD_LABEL[f]} | {c} | {METRIC_TEXT[m]}"


ALL_COLUMNS: tuple[str, ...] = tuple(c.label for c in COLUMNS)
STATELESS: tuple[str, ...] = (EWMA, RF, HGB)
_GT_ROTOR = cells_of([GRU_T], [MEASURED], METRICS)
# CHOICE: the printed claims below are the sentences read on the cells of this table only; where a sentence counts
# more cells (the tuned GRU's 15 cells), the claim is the part that falls on the cells of this table, as the sentence's
# per-fold breakdown states it, and the note says so.
SENTENCES: tuple[Sentence, ...] = (
    Sentence("gru_tuned_vs_declared", 600,
             "SFAN v3d was better in 10 of the 15 cells, tied in 5 and worse in none",
             (Claim("tally", _GT_ROTOR, "worse 3, tie 3, better 0 of 6"),
              Claim("where:tie", _GT_ROTOR,
                    f"A' | {MEASURED} | {GRU_T} | rotor MSE; A' | {MEASURED} | {GRU_T} | worst case; "
                    f"B' | {MEASURED} | {GRU_T} | worst case")),
             "The sentence counts 15 cells (five metrics per fold). Recounted: its six rotor cells of tab:retrained "
             "(per its breakdown: C better on all five, B' tie on the rotor L-inf, A' tie on four). The other nine "
             "(four-target MSE and L-inf at 2 Hz, robust rotor L-inf after burn-in) have no new SFAN value in the "
             "source of 71.23 and are not recounted. The next sentence ('better than the tuned GRU on C and B' and "
             "indistinguishable from it on A'') rests on the same 15 cells."),
    Sentence("gru_tuned_vs_lsq", 600,
             "Against the lsq start the tally was 9 better, 5 tied and 1 worse",
             (Claim("where:better", _GT_ROTOR, f"B' | {MEASURED} | {GRU_T} | worst case", against=LSQ),),
             "Comparisons against lsq, which tab:retrained prints without a verdict (the record's verdicts.lsq). "
             "The sentence counts 15 cells, nine outside this table; recounted: the one cell it names among its six "
             "rotor cells (the GRU's B' rotor L-inf lower than that of lsq)."),
    Sentence("lstm_mse", 602,
             "The LSTM was worse than SFAN v3d on the pooled rotor MSE on every fold under both recipes and both "
             "starts, with one tie",
             (Claim("tally", cells_of([LSTM_F, LSTM_T], CLASSES, ["pm_mse"]), "worse 11, tie 1, better 0 of 12"),
              Claim("where:tie", cells_of([LSTM_F, LSTM_T], CLASSES, ["pm_mse"]),
                    f"C | {ZERO} | {LSTM_T} | rotor MSE"))),
    Sentence("lstm_linf_measured", 602,
             "indistinguishable from SFAN v3d on one fold per recipe",
             (Claim("tally", cells_of([LSTM_F], [MEASURED], ["pm_linf"]), "worse 2, tie 1, better 0 of 3"),
              Claim("tally", cells_of([LSTM_T], [MEASURED], ["pm_linf"]), "worse 2, tie 1, better 0 of 3"))),
    Sentence("tcn", 602,
             "The convolutional network was worse than SFAN v3d on both signals on every fold with the $t=0$ "
             "temperatures",
             (Claim("tally", cells_of([TCN], [MEASURED], METRICS), "worse 6, tie 0, better 0 of 6"),
              Claim("tally", cells_of([TCN], [ZERO], ["pm_mse"]), "worse 3, tie 0, better 0 of 3")),
             "Also counts 'and on the pooled MSE without them' (the zero-start TCN)."),
    Sentence("stateless_mse", 602,
             "Every one of them was worse than SFAN v3d on the pooled rotor MSE on all three folds beyond the larger "
             "seed sd",
             (Claim("tally", cells_of(STATELESS, [ZERO], ["pm_mse"]), "worse 9, tie 0, better 0 of 9"),)),
    Sentence("stateless_better_cell", 602,
             "The one cell in which a stateless model read better than SFAN v3d, the fold-C worst case under the cold "
             "start",
             (Claim("rows:better", cells_of(STATELESS, [ZERO], METRICS), f"C | {ZERO} | worst case"),)),
    Sentence("discussion_none_better", 977,
             "none of the retrained architectures was better than SFAN v3d on the pooled error on any Paderborn fold",
             (Claim("where:better", cells_of(ALL_COLUMNS, CLASSES, ["pm_mse"]), "none"),)),
    Sentence("discussion_gru_tuned_closest", 977,
             "the GRU tuned on validation data was the closest (1.5--3.0 times the pooled MSE of the declared start, "
             "indistinguishable on \\Ap{})",
             (Claim("where:tie", cells_of([GRU_T], [MEASURED], ["pm_mse"]), f"A' | {MEASURED} | {GRU_T} | rotor MSE"),),
             "The ratio '1.5--3.0 times' is a value, not recomputed here."),
    Sentence("discussion_five_of_eight", 977,
             "five of the eight zero-start columns of Table~\\ref{tab:retrained} read better there",
             (Claim("count:better", cells_of(ALL_COLUMNS, [ZERO], ["pm_linf"], folds=("C",)), "better 5 of 8"),),
             "'there': the fold-C test set, worst case, zero start."),
    Sentence("conclusions_none_better", 1008,
             "none of the retrained architectures (a GRU tuned on validation data, an LSTM, a raw-input convolutional "
             "network, a moving-average network and two tree ensembles) was better than SFAN v3d on the pooled error "
             "on any Paderborn fold",
             (Claim("where:better", cells_of(ALL_COLUMNS, CLASSES, ["pm_mse"]), "none"),)),
)


# ----------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------
class RecordError(ValueError):
    """A record lacks a key or a value this tool needs."""


def log(msg: str) -> None:
    print(msg, flush=True)


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def _abs(p: Path | str) -> Path:
    # CHOICE: a relative path is taken from the repository root (as the other step-25 tools do), not from the cwd.
    q = Path(p)
    return q if q.is_absolute() else REPO / q


def rel(p: Path | str) -> str:
    try:
        return Path(p).resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return Path(p).as_posix()


def run_folder_problem(p: Path) -> str | None:
    """Why ``p`` may not be opened: it lies inside a run folder (a component ``runs*`` right under ``reports``)."""
    parts = p.resolve().parts
    for a, b in zip(parts, parts[1:]):
        if a == "reports" and b.startswith("runs"):
            return f"{p}: inside a run folder ({a}/{b}); this tool opens no run folder"
    return None


def _guard(p: Path) -> None:
    why = run_folder_problem(p)
    if why is not None:
        raise RecordError(why)


def read_json(p: Path) -> Any:
    _guard(p)
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def read_text(p: Path) -> str:
    _guard(p)
    with open(p, encoding="utf-8") as fh:
        return fh.read()


def _num(x: Any) -> float:
    """A stored value as a float (null in a JSON record = a non-finite value)."""
    try:
        return math.nan if x is None else float(x)
    except (TypeError, ValueError):
        return math.nan


def fmt_ms(mean: float, sd: float, nd: int = 2) -> str:
    if not math.isfinite(mean):
        return "n/a"
    return f"{mean:.{nd}f}" + (f" +- {sd:.{nd}f}" if math.isfinite(sd) else "")


def plain(x: Any) -> Any:
    """A JSON-ready copy: tuples as lists, non-finite floats as null."""
    if isinstance(x, Mapping):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    return x


def combine(words: Mapping[str, str]) -> str:
    """One word when every stored row of a column gives it, else 'mixed (row: word; ...)' (as the transfer tool)."""
    u = list(dict.fromkeys(words.values()))
    return u[0] if len(u) == 1 else "mixed (" + "; ".join(f"{k}: {w}" for k, w in words.items()) + ")"


def _kind(word: str) -> str:
    return "mixed" if word.startswith("mixed") else word


def claim_text(what: str, cells: Sequence[CellKey], words: Mapping[CellKey, str]) -> str:
    """The canonical text of a claim on the words of its cells."""
    ws = [_kind(words[k]) for k in cells]
    if what == "tally":
        main = ("worse", "tie", "better")
        extra = sorted(set(ws) - set(main))
        return ", ".join(f"{w} {ws.count(w)}" for w in (*main, *extra)) + f" of {len(ws)}"
    kind, _, word = what.partition(":")
    if kind == "count":
        return f"{word} {ws.count(word)} of {len(ws)}"
    if kind == "where":
        hit = [cell_name(k) for k, w in zip(cells, ws) if w == word]
        return "; ".join(hit) if hit else "none"
    if kind == "rows":
        hit = list(dict.fromkeys(row_name(k) for k, w in zip(cells, ws) if w == word))
        return "; ".join(hit) if hit else "none"
    raise ValueError(f"unknown claim {what!r}")


# ----------------------------------------------------------------------------------------------
# the records
# ----------------------------------------------------------------------------------------------
def _seed_values(rows: Any, metric: str, where: str) -> list[float]:
    """The values of the seeds 0, 1, 2 (in order) of a stored per-seed list."""
    if not isinstance(rows, list) or [r.get("seed") if isinstance(r, Mapping) else None for r in rows] != list(SEEDS):
        raise RecordError(f"{where}: the per-seed rows are not seeds {list(SEEDS)} in order")
    return [_num(r.get(FIELD[metric])) for r in rows]


def base_entry(base: Mapping[str, Any], key: str, fold: str) -> Mapping[str, Any]:
    try:
        return base["classes"][key.split("/")[0]]["folds"][fold][key]
    except (KeyError, TypeError):
        raise RecordError(f"baselines record: no row {key} on fold {fold}") from None


def base_values(base: Mapping[str, Any], key: str, fold: str, metric: str) -> list[float]:
    e = base_entry(base, key, fold)
    try:
        rows = e["per_seed"]["test"]
    except (KeyError, TypeError):
        raise RecordError(f"baselines record: row {key} on fold {fold} has no per_seed.test") from None
    return _seed_values(rows, metric, f"baselines record {key} {fold}")


def stored_class(base: Mapping[str, Any], key: str, fold: str, comparator: str, metric: str) -> str | None:
    try:
        return base_entry(base, key, fold)["verdicts"][comparator][FIELD[metric]]["class"]
    except (KeyError, TypeError):
        return None


def sfan_submitted(base: Mapping[str, Any]) -> dict[tuple[str, str, str], list[float]]:
    """The SFAN per-seed values of the submitted form: ``sfan.folds.<fold>.per_seed.<label>.test`` of the baselines
    record, the label of each start from ``sfan.labels``."""
    try:
        labels = base["sfan"]["labels"]
        out = {}
        for fold in FOLDS:
            for start in STARTS:
                rows = base["sfan"]["folds"][fold]["per_seed"][labels[start]]["test"]
                for metric in METRICS:
                    out[(fold, start, metric)] = _seed_values(rows, metric, f"baselines record SFAN {start} {fold}")
    except (KeyError, TypeError) as e:
        raise RecordError(f"baselines record: the SFAN per-seed rows are incomplete ({e!r})") from None
    return out


def headline_cell_id(fold: str, start: str, metric: str) -> str:
    return f"rules.{start}.{metric}.{fold}"


def headline_problems(head: Mapping[str, Any]) -> list[str]:
    """Why the headline-tables record cannot give the new SFAN values (empty: it can)."""
    out = []
    if head.get("exit_code") != 0:
        out.append(f"exit_code {head.get('exit_code')!r} (expected 0)")
    if head.get("missing") != []:
        out.append(f"missing {head.get('missing')!r} (expected an empty list)")
    if (head.get("cross_check") or {}).get("status") != "MATCH":
        out.append(f"cross_check.status {(head.get('cross_check') or {}).get('status')!r} (expected 'MATCH')")
    # CHOICE: also refused: another variant than v3d-rpos, other seeds than 0-2.
    if head.get("variant") != VARIANT:
        out.append(f"variant {head.get('variant')!r} (expected {VARIANT!r})")
    if list(head.get("seeds") or []) != list(SEEDS):
        out.append(f"seeds {head.get('seeds')!r} (expected {list(SEEDS)})")
    cells = head.get("cells") if isinstance(head.get("cells"), list) else []
    by_id: dict[str, list[Mapping[str, Any]]] = {}
    for c in cells:
        if isinstance(c, Mapping):
            by_id.setdefault(str(c.get("id")), []).append(c)
    for fold in FOLDS:
        for start in STARTS:
            for metric in METRICS:
                cid = headline_cell_id(fold, start, metric)
                hits = by_id.get(cid, [])
                if len(hits) != 1:
                    out.append(f"cell {cid}: {len(hits)} entries (expected 1)")
                    continue
                c = hits[0]
                if c.get("status") != "ok":
                    out.append(f"cell {cid}: status {c.get('status')!r} (expected 'ok')")
                # CHOICE: the cell must name its own fold, start and metric, and its submitted text must be the
                # submitted cell of tab:retrained (the same quantity in the submitted paper).
                for k, v in (("fold", fold), ("start", start), ("metric", metric)):
                    if c.get(k) != v:
                        out.append(f"cell {cid}: {k} {c.get(k)!r} (expected {v!r})")
                if c.get("submitted") != submitted_sfan(fold, start, metric):
                    out.append(f"cell {cid}: submitted {c.get('submitted')!r}, tab:retrained prints "
                               f"{submitted_sfan(fold, start, metric)!r}")
                vals = (c.get("values") or {}).get("per_seed")
                if not isinstance(vals, list) or len(vals) != len(SEEDS) or \
                        not all(math.isfinite(_num(v)) for v in vals):
                    out.append(f"cell {cid}: values.per_seed {vals!r} (expected three finite values)")
                    continue
                # CHOICE: the record's own mean and sd must be those of its per-seed values (population sd).
                m, s = P.mean_sd([_num(v) for v in vals])
                rm, rs = _num((c.get("values") or {}).get("mean")), _num((c.get("values") or {}).get("sd"))
                if not (math.isclose(m, rm, rel_tol=1e-9, abs_tol=1e-12) and
                        math.isclose(s, rs, rel_tol=1e-9, abs_tol=1e-12)):
                    out.append(f"cell {cid}: values.mean / sd {rm!r} / {rs!r}, the per-seed values give {m!r} / {s!r}")
    return out


def sfan_new(head: Mapping[str, Any]) -> tuple[dict[tuple[str, str, str], list[float]], dict[str, Any]]:
    """The new SFAN per-seed values (call after ``headline_problems`` reports nothing) and each cell's source."""
    by_id = {c["id"]: c for c in head["cells"] if isinstance(c, Mapping) and "id" in c}
    vals, src = {}, {}
    for fold in FOLDS:
        for start in STARTS:
            for metric in METRICS:
                c = by_id[headline_cell_id(fold, start, metric)]
                vals[(fold, start, metric)] = [_num(v) for v in c["values"]["per_seed"]]
                src[headline_cell_id(fold, start, metric)] = c.get("source")
    return vals, src


# ----------------------------------------------------------------------------------------------
# the table on a set of SFAN per-seed values
# ----------------------------------------------------------------------------------------------
def _ms(values: Sequence[float]) -> dict[str, Any]:
    m, s = P.mean_sd(values)
    return {"per_seed": list(values), "mean": m, "sd": s, "printed": fmt_ms(m, s)}


def evaluate(base: Mapping[str, Any], sfan: Mapping[tuple[str, str, str], Sequence[float]]) -> dict[str, Any]:
    """Every SFAN cell, baseline value, verdict cell (against the SFAN column of its class; for the measured class
    also against lsq), bold mark and claim of ``SENTENCES`` on the SFAN per-seed values ``sfan``.

    The verdict of a stored row is ``pilot.compare(row per-seed values, SFAN per-seed values)``: the call of
    ``baselines_collect._verdicts`` that made the record's verdicts."""
    out: dict[str, Any] = {"sfan": {}, "values": {}, "verdicts": {}, "verdicts_lsq": {}, "bold": {}, "claims": {}}
    for (fold, start, metric), v in sfan.items():
        out["sfan"][(fold, start, metric)] = _ms([float(x) for x in v])
    for fold in FOLDS:
        for cls in CLASSES:
            for metric in METRICS:
                ref = [float(x) for x in sfan[(fold, COMPARATOR[cls], metric)]]
                lsq = [float(x) for x in sfan[(fold, LSQ, metric)]] if cls == MEASURED else None
                all_worse = True
                for col in columns_of(cls):
                    k = (fold, cls, col.label, metric)
                    vrows = col.value_rows[cls]
                    vv = [P.mean_sd(base_values(base, r, fold, metric)) for r in vrows]
                    out["values"][k] = fmt_ms(*vv[0]) if len(vv) == 1 else " / ".join(f"{m:.2f}" for m, _ in vv)
                    rows, rows_lsq = [], []
                    for r in col.verdict_rows[cls]:
                        bv = base_values(base, r, fold, metric)
                        cmp_ = P.compare(bv, ref)
                        rows.append({"row": r, "word": PAPER_WORD.get(cmp_["class"], cmp_["class"]), "compare": cmp_})
                        all_worse &= cmp_["class"] == P.WORSE
                        if lsq is not None:
                            cl = P.compare(bv, lsq)
                            rows_lsq.append({"row": r, "word": PAPER_WORD.get(cl["class"], cl["class"]), "compare": cl})
                    out["verdicts"][k] = {"word": combine({x["row"]: x["word"] for x in rows}), "rows": rows}
                    if lsq is not None:
                        out["verdicts_lsq"][k] = {"word": combine({x["row"]: x["word"] for x in rows_lsq}),
                                                  "rows": rows_lsq}
                # CHOICE: the caption's bold rule on the stored rows: every row of the class worse (d).
                out["bold"][(fold, cls, metric)] = all_worse
    words = {k: v["word"] for k, v in out["verdicts"].items()}
    words_lsq = {k: v["word"] for k, v in out["verdicts_lsq"].items()}
    for s in SENTENCES:
        out["claims"][s.sid] = [claim_text(c.what, c.cells, words_lsq if c.against == LSQ else words)
                                for c in s.claims]
    return out


def record_consistency(base: Mapping[str, Any], ev: Mapping[str, Any]) -> tuple[int, list[str]]:
    """The recomputed class of every stored row against the class the record stored (same comparator)."""
    n, bad = 0, []
    for key, comp in (("verdicts", None), ("verdicts_lsq", LSQ)):
        for (fold, cls, col, metric), v in ev[key].items():
            for r in v["rows"]:
                c = comp or COMPARATOR[cls]
                want = stored_class(base, r["row"], fold, c, metric)
                n += 1
                if want != r["compare"]["class"]:
                    bad.append(f"record consistency: {r['row']} {FOLD_LABEL[fold]} {metric} against {c}: recomputed "
                               f"{r['compare']['class']!r}, stored {want!r}")
    return n, bad


# ----------------------------------------------------------------------------------------------
# selfcheck
# ----------------------------------------------------------------------------------------------
def selfcheck(base: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute the submitted table from the baselines record and compare it with the table as printed."""
    fails: list[str] = []
    counts: dict[str, int] = {}
    sub = sfan_submitted(base)
    ev = evaluate(base, sub)
    counts["record_classes"], bad = record_consistency(base, ev)
    fails += bad
    n = 0
    for (fold, start, metric), c in ev["sfan"].items():
        n += 1
        want = submitted_sfan(fold, start, metric)
        if c["printed"] != want:
            fails.append(f"SFAN cell {FOLD_LABEL[fold]} {start} {METRIC_TEXT[metric]}: {c['printed']!r}, printed "
                         f"{want!r}")
    counts["sfan_cells"] = n
    nv = nw = 0
    for k, text in ev["values"].items():
        value, word = submitted_base(*k)
        nv += 1
        nw += 1
        if text != value:
            fails.append(f"value {cell_name(k)}: {text!r}, printed {value!r}")
        got = ev["verdicts"][k]["word"]
        if got != word:
            fails.append(f"verdict {cell_name(k)}: {got!r}, printed {word!r}")
    counts["baseline_values"], counts["verdict_cells"] = nv, nw
    nb = 0
    for (fold, cls, metric), b in ev["bold"].items():
        nb += 1
        want = SUBMITTED_ROWS[(fold, cls, metric)][1]
        if b != want:
            fails.append(f"bold {FOLD_LABEL[fold]} {cls} {METRIC_TEXT[metric]}: {b}, printed {want}")
    counts["bold_marks"] = nb
    nrf = 0
    for fold in FOLDS:
        for metric in METRICS:
            nrf += 1
            a, b = (base_values(base, r, fold, metric) for r in RF_ROWS)
            # CHOICE: "fixed = searched" is checked to a relative 1e-9 (the stored values of the two rows differ in
            # the last bits of a float on fold C).
            if not all(math.isclose(x, y, rel_tol=1e-9, abs_tol=0.0) for x, y in zip(a, b)):
                fails.append(f"random forest fixed = searched: {FOLD_LABEL[fold]} {metric}: {a} against {b}")
    counts["rf_fixed_equals_searched"] = nrf
    nc = 0
    for s in SENTENCES:
        for c, got in zip(s.claims, ev["claims"][s.sid]):
            nc += 1
            if got != c.printed:
                fails.append(f"sentence {s.sid} ({c.what}, against {c.against}): {got!r}, printed {c.printed!r}")
    counts["sentence_claims"] = nc
    return {"ok": not fails, "failures": fails, "counts": counts, "evaluation": ev, "sfan": sub}


# ----------------------------------------------------------------------------------------------
# collect
# ----------------------------------------------------------------------------------------------
def tex_lines(tex: str | None, fragment: str) -> list[int] | None:
    if tex is None:
        return None
    return [i for i, ln in enumerate(tex.splitlines(), 1) if fragment in ln]


def _cmp_view(c: Mapping[str, Any]) -> dict[str, Any]:
    return {"baseline_mean": c["arm_mean"], "baseline_sd": c["arm_sd"], "sfan_mean": c["base_mean"],
            "sfan_sd": c["base_sd"], "diff": c["diff"], "threshold": c["threshold"], "class": c["class"]}


def build_record(base: Mapping[str, Any], head: Mapping[str, Any], sc: Mapping[str, Any], tex: str | None,
                 paths: Mapping[str, str]) -> dict[str, Any]:
    new_vals, new_src = sfan_new(head)
    old = sc["evaluation"]
    new = evaluate(base, new_vals)
    labels = base["sfan"]["labels"]
    sfan_cells = []
    for fold in FOLDS:
        for col, cls, start in SFAN_COLUMNS:
            for metric in METRICS:
                k = (fold, start, metric)
                n_, o_ = new["sfan"][k], old["sfan"][k]
                sfan_cells.append({
                    "cell": f"{FOLD_LABEL[fold]} | {cls} | {col} | {METRIC_TEXT[metric]}", "fold": fold, "class": cls,
                    "column": col, "start": start, "metric": metric, "new": n_["printed"],
                    "submitted": submitted_sfan(*k), "same": n_["printed"] == submitted_sfan(*k),
                    "new_values": n_, "submitted_values": o_,
                    "source_new": {"file": paths["headline"], "cell": headline_cell_id(*k),
                                   "key": "values.per_seed", "its_source": new_src[headline_cell_id(*k)]},
                    "source_submitted": {"file": paths["baselines"],
                                         "key": f"sfan.folds.{fold}.per_seed[{labels[start]}].test[*]."
                                                f"{FIELD[metric]}"}})
    verdict_cells = []
    for k, v in new["verdicts"].items():
        o = old["verdicts"][k]
        value, word = submitted_base(*k)
        verdict_cells.append({
            "cell": cell_name(k), "fold": k[0], "class": k[1], "column": k[2], "metric": k[3],
            "against": COMPARATOR[k[1]], "new": v["word"], "submitted": word, "same": v["word"] == word,
            "baseline_value": value,
            "rows": [{"row": r["row"], "new": _cmp_view(r["compare"]), "submitted_form": _cmp_view(ro["compare"])}
                     for r, ro in zip(v["rows"], o["rows"])]})
    bold = []
    for (fold, cls, metric), b in new["bold"].items():
        want = SUBMITTED_ROWS[(fold, cls, metric)][1]
        bold.append({"cell": f"{FOLD_LABEL[fold]} | {cls} | SFAN v3d | {METRIC_TEXT[metric]}", "new": b,
                     "submitted": want, "same": b == want})
    sentences = []
    for s in SENTENCES:
        claims = []
        for c, got_new, got_old in zip(s.claims, new["claims"][s.sid], old["claims"][s.sid]):
            claims.append({"what": c.what, "against": c.against, "cells": [cell_name(x) for x in c.cells],
                           "printed": c.printed, "submitted_form": got_old, "new": got_new,
                           "same": got_new == c.printed})
        sentences.append({"id": s.sid, "line_at_writing": s.line, "lines_found": tex_lines(tex, s.fragment),
                          "fragment": s.fragment, "note": s.note, "claims": claims,
                          "same": all(c["same"] for c in claims)})
    lsq_cells = [{"cell": cell_name(k) + " | against lsq", "new": v["word"],
                  "submitted_form": old["verdicts_lsq"][k]["word"],
                  "same": v["word"] == old["verdicts_lsq"][k]["word"]} for k, v in new["verdicts_lsq"].items()]
    changed = ([f"SFAN cell {c['cell']}: {c['submitted']} -> {c['new']}" for c in sfan_cells if not c["same"]]
               + [f"verdict {c['cell']}: {c['submitted']} -> {c['new']}" for c in verdict_cells if not c["same"]]
               + [f"bold {b['cell']}: {b['submitted']} -> {b['new']}" for b in bold if not b["same"]]
               + [f"sentence {s['id']} (line {s['line_at_writing']}), {c['what']} against {c['against']}: "
                  f"{c['printed']} -> {c['new']}" for s in sentences for c in s["claims"] if not c["same"]])
    return {
        "plan": PLAN, "stage": "collect", "time": stamp(), "variant": VARIANT,
        "inputs": dict(paths),
        "selfcheck": {"status": "pass", "counts": sc["counts"]},
        "headline_record": {k: head.get(k) for k in ("time", "host", "command", "exit_code", "missing")}
        | {"cross_check_status": (head.get("cross_check") or {}).get("status")},
        "rule": "pilot.compare(baseline per-seed values, SFAN per-seed values): a baseline is 'better' / 'worse' "
                "than SFAN v3d when the difference of the seed means exceeds the larger of the two seed sds (ddof 0), "
                "else 'tie'; measured-start columns against SFAN v3d f0-rest, zero-start columns against SFAN v3d "
                "cold; bold: every stored row of the class worse.",
        "sfan_cells": sfan_cells, "verdict_cells": verdict_cells, "bold": bold, "sentences": sentences,
        "lsq_comparisons": lsq_cells, "changed": changed,
        "sources": {
            "sfan_new": f"{paths['headline']}: cells rules.<start>.pm_<mse|linf>.<fold>, values.per_seed",
            "sfan_submitted": f"{paths['baselines']}: sfan.folds.<fold>.per_seed.<label>.test[*]",
            "baselines": f"{paths['baselines']}: classes.<class>.folds.<fold>.<row>.per_seed.test[*]",
            "verdict_function": "thermal.eval.pilot.compare (the call of thermal.eval.baselines_collect._verdicts)",
            "submitted_cells": "paper/symmetry/main.tex, tab:retrained (constants SUBMITTED_ROWS of this tool; the "
                               "table is the same in the submission commit b8b5bc5)",
            "sentences": f"{paths['tex']} (lines found at run time; constants SENTENCES of this tool)"},
        "not_collected": "the parameter rows (no SFAN per-seed value); the baseline values (unchanged, reproduced by "
                         "the self-check); the nine cells of the tuned GRU's 15-cell tallies outside this table; the "
                         "ratios quoted in the sentences",
    }


def _esc(s: Any) -> str:
    return str(s).replace("|", "\\|")


def _yn(b: bool) -> str:
    return "yes" if b else "NO"


def _cmp_text(c: Mapping[str, Any]) -> str:
    return (f"{fmt_ms(_num(c['baseline_mean']), _num(c['baseline_sd']))} vs "
            f"{fmt_ms(_num(c['sfan_mean']), _num(c['sfan_sd']))}"
            f" (diff {_num(c['diff']):+.2f}, thr {_num(c['threshold']):.2f})")


def markdown(rec: Mapping[str, Any]) -> str:
    L = [f"# Step 25 (plan {rec['plan']}): tab:retrained for the headline form {rec['variant']}", "",
         f"Written {rec['time']} by `scripts/25_headline_retrained.py collect` from `{rec['inputs']['baselines']}` "
         f"(baselines and the submitted SFAN form) and `{rec['inputs']['headline']}` (the new SFAN per-seed values). "
         "No run folder was opened. Self-check on the submitted form: pass (" +
         ", ".join(f"{k} {v}" for k, v in rec["selfcheck"]["counts"].items()) + ").", "",
         f"Rule: {rec['rule']}", "",
         f"## Changes ({len(rec['changed'])})", ""]
    L += [f"- {_esc(c)}" for c in rec["changed"]] or ["- none"]
    L += ["", "## SFAN cells", "", "| cell | new | submitted | same |", "| --- | --- | --- | --- |"]
    L += [f"| {_esc(c['cell'])} | {c['new']} | {c['submitted']} | {_yn(c['same'])} |" for c in rec["sfan_cells"]]
    L += ["", "## Verdict cells (baseline against SFAN v3d of its class)", "",
          "| cell | new | submitted | same | new: baseline vs SFAN (diff, threshold) | submitted form |",
          "| --- | --- | --- | --- | --- | --- |"]
    for c in rec["verdict_cells"]:
        nw = "; ".join(f"{r['row']}: {_cmp_text(r['new'])}" for r in c["rows"])
        ow = "; ".join(f"{r['row']}: {_cmp_text(r['submitted_form'])}" for r in c["rows"])
        L.append(f"| {_esc(c['cell'])} | {_esc(c['new'])} | {c['submitted']} | {_yn(c['same'])} | {_esc(nw)} | "
                 f"{_esc(ow)} |")
    L += ["", "## Bold marks (every baseline of the class worse)", "", "| cell | new | submitted | same |",
          "| --- | --- | --- | --- |"]
    L += [f"| {_esc(b['cell'])} | {b['new']} | {b['submitted']} | {_yn(b['same'])} |" for b in rec["bold"]]
    L += ["", "## Sentences that count verdict cells of tab:retrained", ""]
    for s in rec["sentences"]:
        found = s["lines_found"]
        L += [f"### {s['id']} (line {s['line_at_writing']} at writing; found now: "
              f"{'manuscript not read' if found is None else (', '.join(map(str, found)) or 'not found')})", "",
              f"> {s['fragment']}", ""]
        if s["note"]:
            L += [f"Note: {s['note']}", ""]
        L += ["| claim | against | printed | submitted form | new | same |", "| --- | --- | --- | --- | --- | --- |"]
        L += [f"| {c['what']} | {c['against']} | {_esc(c['printed'])} | {_esc(c['submitted_form'])} | "
              f"{_esc(c['new'])} | {_yn(c['same'])} |" for c in s["claims"]]
        L.append("")
    L += ["## Comparisons against lsq (not printed in the table; used by the lsq tally)", "",
          "| cell | new | submitted form | same |", "| --- | --- | --- | --- |"]
    L += [f"| {_esc(c['cell'])} | {_esc(c['new'])} | {_esc(c['submitted_form'])} | {_yn(c['same'])} |"
          for c in rec["lsq_comparisons"]]
    L += ["", "## Sources", ""] + [f"- {k}: {_esc(v)}" for k, v in rec["sources"].items()]
    L += ["", f"Not collected: {rec['not_collected']}."]
    return "\n".join(L) + "\n"


def atomic_write_text(path: Path, text: str) -> None:
    """Temporary file in the same folder, then a rename over ``path`` (ASCII only)."""
    if not text.isascii():
        raise ValueError(f"{path.name}: the text is not ASCII")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="ascii", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------
# the command line
# ----------------------------------------------------------------------------------------------
def _paths(args: argparse.Namespace) -> dict[str, Path]:
    p = {"baselines": _abs(args.baselines_json)}
    if args.cmd == "collect":
        p.update(headline=_abs(args.headline_json), tex=_abs(args.tex), reports=_abs(args.reports_dir))
    return p


def _refuse(stage: str, problems: Sequence[str]) -> int:
    log(f"[{stage}] REFUSED ({len(problems)} problem(s); nothing written):")
    for x in problems:
        log(f"  - {x}")
    return 1


def _run_selfcheck(base_path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        base = read_json(base_path)
        sc = selfcheck(base)
    except (OSError, ValueError) as e:              # RecordError and json errors are ValueErrors
        return None, [f"{rel(base_path)}: {e}"]
    sc["base"] = base
    return sc, sc["failures"]


def cmd_selfcheck(args: argparse.Namespace) -> int:
    paths = _paths(args)
    sc, fails = _run_selfcheck(paths["baselines"])
    if sc is None or fails:
        log(f"[selfcheck] FAILED ({len(fails)} item(s) not reproduced):")
        for x in fails:
            log(f"  - {x}")
        return 1
    log(f"[selfcheck] pass: every checked item of tab:retrained reproduced from {rel(paths['baselines'])}: "
        + ", ".join(f"{k} {v}" for k, v in sc["counts"].items()))
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    paths = _paths(args)
    bad = [w for w in (run_folder_problem(p) for p in paths.values()) if w]
    if bad:
        return _refuse("collect", bad)
    sc, fails = _run_selfcheck(paths["baselines"])
    if sc is None or fails:
        return _refuse("collect", ["the self-check failed:"] + list(fails))
    try:
        head = read_json(paths["headline"])
    except (OSError, ValueError) as e:
        return _refuse("collect", [f"{rel(paths['headline'])}: {e}"])
    probs = headline_problems(head) if isinstance(head, Mapping) else ["the record is not a JSON object"]
    if probs:
        return _refuse("collect", [f"{rel(paths['headline'])}: {x}" for x in probs])
    # CHOICE: a missing or unreadable manuscript does not refuse: the sentences are then reported without their lines.
    try:
        tex = read_text(paths["tex"])
    except (OSError, ValueError) as e:
        log(f"[collect] note: {rel(paths['tex'])} not read ({e}); the lines of the sentences are not given")
        tex = None
    rec = build_record(sc["base"], head, sc, tex, {k: rel(v) for k, v in paths.items()})
    text = json.dumps(plain(rec), indent=1, allow_nan=False) + "\n"
    md = markdown(rec)
    if not (text.isascii() and md.isascii()):
        return _refuse("collect", ["an output is not ASCII"])
    out_json = paths["reports"] / f"{OUT_STEM}.json"
    out_md = paths["reports"] / f"{OUT_STEM}.md"
    atomic_write_text(out_json, text)
    atomic_write_text(out_md, md)
    print(md, flush=True)
    log(f"[collect] -> {rel(out_json)}, {rel(out_md)} ({len(rec['changed'])} change(s))")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("selfcheck", "reproduce the submitted table from its record (writes nothing)"),
                       ("collect", "the self-check, then the table against the new SFAN values (writes the record)")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--baselines-json", default=DEFAULT_BASELINES, help=DEFAULT_BASELINES)
        if name == "collect":
            p.add_argument("--headline-json", default=DEFAULT_HEADLINE, help=DEFAULT_HEADLINE)
            p.add_argument("--tex", default=DEFAULT_TEX, help=f"{DEFAULT_TEX} (read only)")
            p.add_argument("--reports-dir", default=DEFAULT_REPORTS, help=DEFAULT_REPORTS)
    args = ap.parse_args(argv)
    run: Callable[[argparse.Namespace], int] = {"selfcheck": cmd_selfcheck, "collect": cmd_collect}[args.cmd]
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
