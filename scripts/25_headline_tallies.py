#!/usr/bin/env python
"""Step 25: the two 15-cell tallies of the tuned GRU against SFAN v3d (main.tex line 600) and the eight
ratio statements around the table of the retrained baselines (lines 602 and 977), for the headline form ``v3d-rpos``.

    python -I -B scripts/25_headline_tallies.py selfcheck [--baselines-json B]
    python -I -B scripts/25_headline_tallies.py gather --where pc [--runs-c DIR] [--runs-ab DIR] [--reports-dir D]
    python -I -B scripts/25_headline_tallies.py gather --where mac --f0rest-runs ABSOLUTE_DIR [--reports-dir D]
    python -I -B scripts/25_headline_tallies.py collect [--gather-pc G] [--gather-mac G] [--baselines-json B]
                 [--headline-json H] [--bprime-json BP] [--ladder-json SL] [--retrained-json T] [--reports-dir D]

Relative paths are taken from the repository root. Defaults: ``--runs-c reports/runs``, ``--runs-ab
reports/runs_minep800``, ``--reports-dir reports``, the records named in ``DEFAULTS``.

1. HOW THE SUBMITTED NUMBERS WERE COMPUTED (signed-residue form; the trace)
=======================================================================================

(a) The tallies. Row ``gru/hpobest/oracle`` of ``reports/step17_baselines.json`` against the SFAN v3d start
``f0-rest`` (declared, "10 of the 15 cells") and ``lsq`` ("9 better, 5 tied and 1 worse"); cells = folds C, A', B' by
the fields ``pooled_mse``, ``linf_max``, ``t4_pooled_mse``, ``t4_linf_max``, ``rbi_max`` of
``ensemble.headline_row(metrics.json["splits"], "test")`` (2 Hz); rule ``pilot.compare(baseline, sfan)`` (the
difference of the seed means against the larger of the two population sds), the class then turned to SFAN's side.
Per seed in the record: ``classes.gru.folds.<fold>.gru/hpobest/oracle.per_seed.test[i].<field>`` and
``sfan.folds.<fold>.per_seed.<label>.test[i].<field>`` (label from ``sfan.labels``), for the first four fields only.
``rbi_max`` is stored as mean and population sd only (``...test.rbi_max`` and ``sfan.folds.<fold>.rows.<label>.test
.rbi_max``): ``compare_summary`` applies the same rule to two (mean, sd) pairs. Stored classes:
``...verdicts.<start>.<field>.class`` (first four fields).
(b) The ratios. Baseline mean rotor MSE (``pooled_mse``) divided by the SFAN mean rotor MSE of the same fold, min and
max over the rows and folds of ``RATIOS``, printed with the digits of the submitted string.
(c) The numbers line 600 quotes in brackets: ``QUOTES``.

2. WHAT THIS TOOL DOES
======================

``selfcheck`` (writes nothing): from ``--baselines-json`` alone, reproduces (i) both submitted tallies (counts, the
per-fold breakdown the sentence gives for the declared start, the one worse cell against lsq), (ii) the stored classes
of the row's four stored fields on both starts, (iii) the eight submitted ratio ranges, (iv) the quoted numbers. Exit 0
only when everything is reproduced, else 1 with the list.

``gather --where pc`` (on the PC, from the repository root): opens by path, with no directory listing, the nine lsq run
records ``sfan__v3d-rpos__<fold>__oracle__dg-slew1__s<seed>/metrics.json`` (C under ``--runs-c``, A' and B' under
``--runs-ab``) and the nine GRU run records ``gru__hpobest__<fold>__oracle__dg-slew1__s<seed>/metrics.json`` (under
``--runs-c``). Per file: sha256, the identity fields (``IDENTITY``; a present field that contradicts the folder name is
an error, an absent one is recorded as absent) and the five fields of ``headline_row``. Any missing file or field: exit
1, nothing written. Output ``<reports-dir>/step25_tallies_gather_pc.json``.
``gather --where mac --f0rest-runs DIR``: the same for the six records
``sfan__v3d-rpos__{C,A_prime}__oracle-f0rest__dg-slew1__s{0,1,2}/metrics.json`` under DIR (absolute, required; joined
to the fixed names, never listed). DIR is written as ``<f0rest-runs>`` in the record. Output
``<reports-dir>/step25_tallies_gather_mac.json``.

``collect``: the self-check first, then the cross-checks of ``cross_checks`` (each mismatch: exit 1, nothing written),
then both tallies cell by cell with the submitted class beside the new one, the counts, the quoted numbers and the
ratio ranges old and new. New SFAN values: the declared start from the mac gather record (C, A') and from the fold-B'
record (B', ``BP_KEYS``), the lsq start from the pc gather record; the GRU from the baselines record (four fields) and
the pc gather record (``rbi_max``). New ratio denominators: the means of ``rules.{f0-rest,cold}.pm_mse.<fold>`` of the
headline-tables record. Outputs ``<reports-dir>/step25_headline_tallies.{json,md}`` (ASCII, a temporary file then a
rename). No path inside a run folder (``reports/runs*``) is accepted as an input or output of ``collect``.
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
from thermal.eval.ensemble import headline_row  # noqa: E402


def _load_script(name: str, filename: str):
    """A numbered script of this repository as a module (its ``main`` is not run)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


#: ``scripts/25_headline_retrained.py``: record helpers, guards, the submitted SFAN values, the checks of
#: the headline-tables record, the cell names of its own record.
R = _load_script("step25_headline_retrained", "25_headline_retrained.py")

# ----------------------------------------------------------------------------------------------
# names
# ----------------------------------------------------------------------------------------------
PLAN = "71.27"
VARIANT = R.VARIANT
FOLDS, SEEDS, FOLD_LABEL = R.FOLDS, R.SEEDS, R.FOLD_LABEL
OUT_STEM = "step25_headline_tallies"
GATHER_STEM = "step25_tallies_gather_{where}"
DEFAULTS = {"baselines": "reports/step17_baselines.json", "headline": "reports/step25_headline_tables.json",
            "bprime": "reports/step25_headline_bprime.json", "ladder": "reports/step17_size_ladder.json",
            "retrained": "reports/step25_headline_retrained.json",
            "gather_pc": "reports/step25_tallies_gather_pc.json",
            "gather_mac": "reports/step25_tallies_gather_mac.json",
            "runs_c": "reports/runs", "runs_ab": "reports/runs_minep800", "reports": "reports"}
MAC_DIR_TOKEN = "<f0rest-runs>"

GRU_ROW = "gru/hpobest/oracle"
FIELDS: tuple[str, ...] = ("pooled_mse", "linf_max", "t4_pooled_mse", "t4_linf_max", "rbi_max")
STORED_FIELDS: tuple[str, ...] = FIELDS[:4]
FIELD_TEXT = {"pooled_mse": "rotor MSE", "linf_max": "rotor worst case", "t4_pooled_mse": "four-target MSE",
              "t4_linf_max": "four-target worst case", "rbi_max": "robust rotor worst case after burn-in"}
#: the headline-record metric of a field (rotor cells and four-target cells)
H_METRIC = {"pooled_mse": "pm_mse", "linf_max": "pm_linf", "t4_pooled_mse": "t4_mse", "t4_linf_max": "t4_linf"}
STARTS: tuple[str, ...] = ("f0-rest", "lsq")
#: the class of ``pilot.compare(baseline, sfan)`` read from SFAN's side
SFAN_SIDE = {P.WORSE: "better", P.BETTER: "worse", P.SAME: "tie", P.NA: "n/a"}
#: the fold-B' record's per-seed keys at 2 Hz (rbi_max: ``folders.<seed>.headline.test.rbi_max``)
BP_KEYS = {"pooled_mse": "pm_mse_2hz", "linf_max": "pm_linf_2hz", "t4_pooled_mse": "t4_mse_2hz",
           "t4_linf_max": "t4_linf_2hz"}
IDENTITY: tuple[str, ...] = ("run_name", "variant", "fold", "seed", "init")
REL_TOL = 1e-9


def sfan_side(cls: str) -> str:
    return SFAN_SIDE.get(cls, cls)


def sfan_run(fold: str, init: str, seed: int) -> str:
    return f"sfan__{VARIANT}__{fold}__{init}__dg-slew1__s{seed}"


def gru_run(fold: str, seed: int) -> str:
    return f"gru__hpobest__{fold}__oracle__dg-slew1__s{seed}"


@dataclass(frozen=True)
class Target:
    """One run record a gather stage opens: its group (lsq / gru / f0-rest), the root option it lies under, and the
    identity its folder name gives."""

    group: str
    fold: str
    seed: int
    root: str
    variant: str
    init: str

    @property
    def run(self) -> str:
        return gru_run(self.fold, self.seed) if self.group == "gru" else sfan_run(self.fold, self.init, self.seed)

    def expected(self) -> dict[str, Any]:
        return {"run_name": self.run, "variant": self.variant, "fold": self.fold, "seed": self.seed,
                "init": self.init}


def targets(where: str) -> list[Target]:
    if where == "pc":
        return ([Target("lsq", f, s, "runs-c" if f == "C" else "runs-ab", VARIANT, "oracle") for f in FOLDS
                 for s in SEEDS] + [Target("gru", f, s, "runs-c", "hpobest", "oracle") for f in FOLDS for s in SEEDS])
    if where == "mac":
        return [Target("f0-rest", f, s, "f0rest-runs", VARIANT, "oracle-f0rest") for f in ("C", "A_prime")
                for s in SEEDS]
    raise ValueError(f"unknown machine {where!r}")


# ----------------------------------------------------------------------------------------------
# the submitted statements (paper/symmetry/main.tex; lines at commit bc46e9d, words as in the submission b8b5bc5)
# ----------------------------------------------------------------------------------------------
TALLY_SENTENCES = {"f0-rest": (600, "SFAN v3d was better in 10 of the 15 cells, tied in 5 and worse in none"),
                   "lsq": (600, "Against the lsq start the tally was 9 better, 5 tied and 1 worse")}
SUBMITTED_COUNTS = {"f0-rest": {"better": 10, "tie": 5, "worse": 0}, "lsq": {"better": 9, "tie": 5, "worse": 1}}
#: the per-fold breakdown the declared-start sentence prints ("better on all five on C, better on four on B', with a
#: tie on the rotor L-inf, and on A' tied on four and better on the four-target L-inf")
SUBMITTED_F0_CLASSES = {"C": {f: "better" for f in FIELDS},
                        "A_prime": {**{f: "tie" for f in FIELDS}, "t4_linf_max": "better"},
                        "B_prime": {**{f: "better" for f in FIELDS}, "linf_max": "tie"}}
#: the one worse cell the lsq sentence names ("the GRU's B' rotor L-inf (3.87 K) was lower than that of lsq (4.96 K)")
SUBMITTED_LSQ_WORSE = (("B_prime", "linf_max"),)


@dataclass(frozen=True)
class Ratio:
    rid: str
    line: int
    fragment: str
    printed: str
    rows: tuple[str, ...]
    start: str                     # the SFAN start of the denominator


LSTM_ORACLE = ("lstm/ref/oracle", "lstm/hpobest/oracle")
STATELESS = ("ewma_tcn/tpel/cold", "rf/ref/cold", "rf/tuned/cold", "hgb/ref/cold", "hgb/tuned/cold")
RATIOS: tuple[Ratio, ...] = (
    Ratio("lstm_vs_declared_602", 602, "(2.7--6.2 times)", "2.7--6.2", LSTM_ORACLE, "f0-rest"),
    Ratio("tcn_oracle_vs_declared_602", 602, "4--28 times the pooled MSE of the declared start", "4--28",
          ("tcn/oracle/oracle",), "f0-rest"),
    Ratio("tcn_cold_vs_cold_602", 602, "1.9--3.8 times the cold start of SFAN v3d", "1.9--3.8", ("tcn/cold/cold",),
          "cold"),
    Ratio("gru_tuned_vs_declared_977", 977, "1.5--3.0 times the pooled MSE of the declared start", "1.5--3.0",
          (GRU_ROW,), "f0-rest"),
    Ratio("lstm_vs_declared_977", 977, "the LSTM 2.7--6.2 times under both recipes", "2.7--6.2", LSTM_ORACLE,
          "f0-rest"),
    Ratio("tcn_oracle_vs_declared_977", 977, "the raw-input convolutional network 4--28 times", "4--28",
          ("tcn/oracle/oracle",), "f0-rest"),
    Ratio("stateless_vs_cold_977", 977, "2.4--14 times worse than the cold start of SFAN v3d", "2.4--14", STATELESS,
          "cold"),
    Ratio("stateless_vs_declared_977", 977, "10--55 times worse than its declared start", "10--55", STATELESS,
          "f0-rest"),
)


@dataclass(frozen=True)
class Quoted:
    """A number line 600 quotes: ``who`` sfan (with its start) or gru, the statistic over the three seeds."""

    printed: str
    who: str
    start: str | None
    fold: str
    field: str
    stat: str                      # mean / min / max


QUOTES: tuple[tuple[str, tuple[Quoted, ...]], ...] = (
    ("(4.28 against 3.87~K)", (Quoted("4.28", "sfan", "f0-rest", "B_prime", "linf_max", "mean"),
                               Quoted("3.87", "gru", None, "B_prime", "linf_max", "mean"))),
    ("(5.67 against 6.24~K)", (Quoted("5.67", "sfan", "f0-rest", "A_prime", "t4_linf_max", "mean"),
                               Quoted("6.24", "gru", None, "A_prime", "t4_linf_max", "mean"))),
    ("(rotor MSE 0.56--3.19~\\Ksq{} per seed)", (Quoted("0.56", "gru", None, "A_prime", "pooled_mse", "min"),
                                                  Quoted("3.19", "gru", None, "A_prime", "pooled_mse", "max"))),
    ("(3.87~K)", (Quoted("3.87", "gru", None, "B_prime", "linf_max", "mean"),)),
    ("(4.96~K)", (Quoted("4.96", "sfan", "lsq", "B_prime", "linf_max", "mean"),)),
)


# ----------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------
RecordError = R.RecordError
log, stamp, _num, plain, rel, _abs = R.log, R.stamp, R._num, R.plain, R.rel, R._abs


def same(a: Any, b: Any) -> bool:
    a, b = _num(a), _num(b)
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=REL_TOL)


def _nd(text: str) -> int:
    return len(text.split(".", 1)[1]) if "." in text else 0


def fmt_like(x: float, printed: str) -> str:
    """``x`` with as many decimals as ``printed``."""
    return f"{x:.{_nd(printed)}f}"


def counts_of(classes: Sequence[str]) -> dict[str, int]:
    out = {w: 0 for w in ("better", "tie", "worse")}
    for c in classes:
        out[c] = out.get(c, 0) + 1
    return out


def counts_text(c: Mapping[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in c.items()) + f" of {sum(c.values())}"


def compare_summary(arm: Sequence[float], base: Sequence[float]) -> dict[str, Any]:
    """``pilot.compare`` on two (mean, population sd) pairs: the difference of the means against the larger of the two
    sds, with the class of ``pilot.classify``. ``pilot.compare`` uses only the means and sds of its value lists, so the
    pairs of the values give the same difference, threshold and class."""
    am, asd = (float(x) for x in arm)
    bm, bsd = (float(x) for x in base)
    thr = max(bsd, asd) if (math.isfinite(bsd) and math.isfinite(asd)) else math.nan
    diff = am - bm if (math.isfinite(am) and math.isfinite(bm)) else math.nan
    return {"arm_mean": am, "arm_sd": asd, "arm_n": None, "base_mean": bm, "base_sd": bsd, "base_n": None,
            "diff": diff, "threshold": thr, "class": P.classify(diff, thr)}


def _cmp_view(c: Mapping[str, Any]) -> dict[str, Any]:
    return {"baseline_mean": c["arm_mean"], "baseline_sd": c["arm_sd"], "sfan_mean": c["base_mean"],
            "sfan_sd": c["base_sd"], "diff": c["diff"], "threshold": c["threshold"],
            "class_baseline_side": c["class"], "class": sfan_side(c["class"])}


def read_json_sha(p: Path) -> tuple[Any, str]:
    """A record (refused inside a run folder) and the sha256 of its bytes."""
    R._guard(p)
    with open(p, "rb") as fh:
        data = fh.read()
    return json.loads(data.decode("utf-8")), hashlib.sha256(data).hexdigest()


def _seed_field(rows: Any, field: str, where: str) -> list[float]:
    """The values of the seeds 0, 1, 2 (in order) of a stored per-seed list (as ``R._seed_values``, any field)."""
    if not isinstance(rows, list) or [r.get("seed") if isinstance(r, Mapping) else None for r in rows] != list(SEEDS):
        raise RecordError(f"{where}: the per-seed rows are not seeds {list(SEEDS)} in order")
    return [_num(r.get(field)) for r in rows]


# ----------------------------------------------------------------------------------------------
# the baselines record (submitted form)
# ----------------------------------------------------------------------------------------------
def gru_rows(base: Mapping[str, Any], fold: str) -> list[Mapping[str, Any]]:
    try:
        return R.base_entry(base, GRU_ROW, fold)["per_seed"]["test"]
    except (KeyError, TypeError):
        raise RecordError(f"baselines record: {GRU_ROW} on {fold} has no per_seed.test") from None


def gru_values(base: Mapping[str, Any], fold: str, field: str) -> list[float]:
    return _seed_field(gru_rows(base, fold), field, f"baselines record {GRU_ROW} {fold}")


def gru_summary(base: Mapping[str, Any], fold: str, field: str) -> tuple[float, float]:
    try:
        e = R.base_entry(base, GRU_ROW, fold)["test"][field]
        return _num(e["mean"]), _num(e["sd"])
    except (KeyError, TypeError):
        raise RecordError(f"baselines record: {GRU_ROW} on {fold} has no test.{field}.mean / sd") from None


def _sfan_label(base: Mapping[str, Any], start: str) -> str:
    try:
        return base["sfan"]["labels"][start]
    except (KeyError, TypeError):
        raise RecordError(f"baselines record: no sfan.labels[{start}]") from None


def sfan_sub_values(base: Mapping[str, Any], fold: str, start: str, field: str) -> list[float]:
    try:
        rows = base["sfan"]["folds"][fold]["per_seed"][_sfan_label(base, start)]["test"]
    except (KeyError, TypeError):
        raise RecordError(f"baselines record: no SFAN per-seed rows of {start} on {fold}") from None
    return _seed_field(rows, field, f"baselines record SFAN {start} {fold}")


def sfan_sub_summary(base: Mapping[str, Any], fold: str, start: str, field: str) -> tuple[float, float]:
    try:
        e = base["sfan"]["folds"][fold]["rows"][_sfan_label(base, start)]["test"][field]
        return _num(e["mean"]), _num(e["sd"])
    except (KeyError, TypeError):
        raise RecordError(f"baselines record: no SFAN summary {start} {fold} test.{field}") from None


def stored_class(base: Mapping[str, Any], fold: str, start: str, field: str) -> str | None:
    try:
        return R.base_entry(base, GRU_ROW, fold)["verdicts"][start][field]["class"]
    except (KeyError, TypeError):
        return None


def submitted_cell(base: Mapping[str, Any], fold: str, start: str, field: str) -> dict[str, Any]:
    """One cell of the submitted tally: ``pilot.compare`` on the stored per-seed values, ``compare_summary`` on the
    stored summaries for ``rbi_max``."""
    if field == "rbi_max":
        cmp_ = compare_summary(gru_summary(base, fold, field), sfan_sub_summary(base, fold, start, field))
        kind = "summary (mean, population sd) of the record"
    else:
        cmp_ = P.compare(gru_values(base, fold, field), sfan_sub_values(base, fold, start, field))
        kind = "per-seed values of the record"
    return {"fold": fold, "start": start, "field": field, "compare": cmp_, "class": sfan_side(cmp_["class"]),
            "kind": kind}


def ratio_range(base: Mapping[str, Any], ratio: Ratio, den: Mapping[str, float]) -> dict[str, Any]:
    """Min and max over the rows and folds of the baseline mean rotor MSE over the SFAN mean rotor MSE of the fold."""
    cands = []
    for row in ratio.rows:
        for fold in FOLDS:
            num = P.mean_sd(R.base_values(base, row, fold, "pm_mse"))[0]
            d = _num(den[fold])
            if not (math.isfinite(num) and math.isfinite(d) and d > 0):
                raise RecordError(f"ratio {ratio.rid}: {row} {fold}: numerator {num!r}, denominator {d!r}")
            cands.append({"row": row, "fold": fold, "numerator": num, "denominator": d, "ratio": num / d})
    lo = min(cands, key=lambda c: c["ratio"])
    hi = max(cands, key=lambda c: c["ratio"])
    a, b = ratio.printed.split("--")
    return {"min": lo, "max": hi, "text": f"{fmt_like(lo['ratio'], a)}--{fmt_like(hi['ratio'], b)}"}


def quoted_value(q: Quoted, sfan: Callable[[str, str, str], Sequence[float]],
                 gru: Callable[[str, str], Sequence[float]]) -> float:
    vals = list(sfan(q.start, q.fold, q.field) if q.who == "sfan" else gru(q.fold, q.field))
    return {"mean": P.mean_sd(vals)[0], "min": min(vals), "max": max(vals)}[q.stat]


def quoted_cell(q: Quoted) -> str:
    who = f"SFAN v3d {q.start}" if q.who == "sfan" else "tuned GRU (gru/hpobest/oracle)"
    return f"{FOLD_LABEL[q.fold]} | {FIELD_TEXT[q.field]} | {who} | {q.stat} over seeds"


# ----------------------------------------------------------------------------------------------
# selfcheck
# ----------------------------------------------------------------------------------------------
def selfcheck(base: Mapping[str, Any]) -> dict[str, Any]:
    """Reproduce the submitted tallies, the stored classes, the ratio ranges and the quoted numbers from the
    baselines record alone."""
    fails: list[str] = []
    counts: dict[str, Any] = {}
    tallies: dict[str, list[dict[str, Any]]] = {}
    for start in STARTS:
        cells = [submitted_cell(base, f, start, fld) for f in FOLDS for fld in FIELDS]
        tallies[start] = cells
        got = counts_of([c["class"] for c in cells])
        counts[f"tally_{start}"] = counts_text(got)
        if got != SUBMITTED_COUNTS[start]:
            fails.append(f"tally against {start}: {counts_text(got)}, printed {counts_text(SUBMITTED_COUNTS[start])}")
    for c in tallies["f0-rest"]:
        want = SUBMITTED_F0_CLASSES[c["fold"]][c["field"]]
        if c["class"] != want:
            fails.append(f"tally against f0-rest, {FOLD_LABEL[c['fold']]} {FIELD_TEXT[c['field']]}: {c['class']}, "
                         f"the sentence's breakdown gives {want}")
    worse = tuple((c["fold"], c["field"]) for c in tallies["lsq"] if c["class"] == "worse")
    if worse != SUBMITTED_LSQ_WORSE:
        fails.append(f"tally against lsq: worse cells {worse}, the sentence names {SUBMITTED_LSQ_WORSE}")
    n = 0
    for start in STARTS:
        for c in tallies[start]:
            if c["field"] not in STORED_FIELDS:
                continue
            n += 1
            want = stored_class(base, c["fold"], start, c["field"])
            if want != c["compare"]["class"]:
                fails.append(f"stored class {GRU_ROW} {FOLD_LABEL[c['fold']]} {c['field']} against {start}: "
                             f"recomputed {c['compare']['class']!r}, stored {want!r}")
    counts["stored_classes"] = n
    sub = R.sfan_submitted(base)
    ratios = {}
    for r in RATIOS:
        den = {f: P.mean_sd(sub[(f, r.start, "pm_mse")])[0] for f in FOLDS}
        rr = ratio_range(base, r, den)
        ratios[r.rid] = {**rr, "denominators": den}
        if rr["text"] != r.printed:
            fails.append(f"ratio {r.rid} (line {r.line}): {rr['text']!r}, printed {r.printed!r}")
    counts["ratio_ranges"] = len(RATIOS)
    quotes = {}
    nq = 0
    for frag, qs in QUOTES:
        for q in qs:
            nq += 1
            v = quoted_value(q, lambda s, f, fl: sfan_sub_values(base, f, s, fl), lambda f, fl: gru_values(base, f, fl))
            quotes[(frag, q)] = v
            if fmt_like(v, q.printed) != q.printed:
                fails.append(f"quoted number {q.printed} in {frag!r} ({quoted_cell(q)}): {fmt_like(v, q.printed)}")
    counts["quoted_numbers"] = nq
    return {"ok": not fails, "failures": fails, "counts": counts, "tallies": tallies, "ratios": ratios,
            "quotes": quotes}


# ----------------------------------------------------------------------------------------------
# gather
# ----------------------------------------------------------------------------------------------
def identity_of(m: Mapping[str, Any], t: Target) -> tuple[dict[str, Any], list[str]]:
    out, bad = {}, []
    for k, want in t.expected().items():
        if k not in m:
            out[k] = {"status": "absent"}
            continue
        v = m[k]
        ok = (isinstance(v, int) and not isinstance(v, bool) and v == want) if k == "seed" else \
            (isinstance(v, str) and v == want)
        if ok:
            out[k] = {"status": "match", "value": v}
        else:
            bad.append(f"{t.run}: {k} {v!r} contradicts the folder name ({want!r})")
    return out, bad


def read_run_record(path: Path, t: Target, shown: str) -> tuple[dict[str, Any] | None, list[str]]:
    """One run record by its path: sha256, identity, the five fields of ``headline_row(splits, "test")``."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as e:
        return None, [f"{t.run} (under --{t.root}): metrics.json not read ({e.__class__.__name__})"]
    sha = hashlib.sha256(data).hexdigest()
    try:
        m = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        return None, [f"{t.run}: metrics.json is not JSON ({e.__class__.__name__})"]
    if not isinstance(m, Mapping):
        return None, [f"{t.run}: metrics.json is not a JSON object"]
    ident, bad = identity_of(m, t)
    splits = m.get("splits")
    if not isinstance(splits, Mapping) or not isinstance(splits.get("test"), Mapping):
        return None, bad + [f"{t.run}: no splits.test"]
    try:
        row = headline_row(splits, "test")
    except (KeyError, TypeError, ValueError, IndexError) as e:
        return None, bad + [f"{t.run}: headline_row failed ({e.__class__.__name__}: {e})"]
    vals = {}
    for f in FIELDS:
        v = _num(row.get(f))
        if not math.isfinite(v):
            bad.append(f"{t.run}: field {f} missing or not finite ({row.get(f)!r})")
        vals[f] = v
    if bad:
        return None, bad
    return {"group": t.group, "fold": t.fold, "seed": t.seed, "run": t.run, "root": t.root, "path": shown,
            "sha256": sha, "bytes": len(data), "identity": ident, "test": vals}, []


def gather(where: str, roots: Mapping[str, Path], shown_roots: Mapping[str, str]) -> tuple[list[dict], list[str]]:
    """Open every record of ``targets(where)`` by its joined path (no listing)."""
    entries, problems = [], []
    for t in targets(where):
        path = roots[t.root] / t.run / "metrics.json"
        e, bad = read_run_record(path, t, f"{shown_roots[t.root]}/{t.run}/metrics.json")
        problems += bad
        if e is not None:
            entries.append(e)
    return entries, problems


def cmd_gather(args: argparse.Namespace) -> int:
    where = args.where
    reports = _abs(args.reports_dir)
    bad = [w for w in (R.run_folder_problem(reports),) if w]
    if where == "pc":
        if args.f0rest_runs is not None:
            bad.append("--f0rest-runs belongs to --where mac")
        roots = {"runs-c": _abs(args.runs_c or DEFAULTS["runs_c"]),
                 "runs-ab": _abs(args.runs_ab or DEFAULTS["runs_ab"])}
        shown = {k: rel(v) for k, v in roots.items()}
        command = (f"scripts/25_headline_tallies.py gather --where pc --runs-c {shown['runs-c']} --runs-ab "
                   f"{shown['runs-ab']} --reports-dir {rel(reports)}")
        hidden: list[str] = []
    else:
        if args.runs_c is not None or args.runs_ab is not None:
            bad.append("--runs-c / --runs-ab belong to --where pc")
        if args.f0rest_runs is None:
            bad.append("--where mac needs --f0rest-runs (an absolute directory)")
            return R._refuse("gather", bad)
        d = Path(args.f0rest_runs)
        if not d.is_absolute():
            bad.append("--f0rest-runs must be an absolute directory")
        roots = {"f0rest-runs": d}
        shown = {"f0rest-runs": MAC_DIR_TOKEN}
        command = f"scripts/25_headline_tallies.py gather --where mac --f0rest-runs {MAC_DIR_TOKEN} " \
                  f"--reports-dir {rel(reports)}"
        hidden = sorted({str(d), d.as_posix(), str(d.resolve()), d.resolve().as_posix()}, key=len, reverse=True)
    if bad:
        return R._refuse("gather", bad)
    entries, problems = gather(where, roots, shown)
    if problems:
        return R._refuse("gather", problems)
    rec = {"plan": PLAN, "stage": "gather", "where": where, "variant": VARIANT, "time": stamp(),
           "host": socket.gethostname(), "command": command, "roots": dict(shown),
           "function": "thermal.eval.ensemble.headline_row(metrics.json['splits'], 'test')",
           "fields": list(FIELDS), "identity_fields": list(IDENTITY),
           "identity_rule": "a present field equal to the folder name's value: match; absent: recorded as absent; "
                            "a present field that contradicts it: refused",
           "opened": "each file by its path (root joined to the fixed run name); no directory was listed",
           "entries": entries}
    text = json.dumps(plain(rec), indent=1, allow_nan=False) + "\n"
    leaks = [h for h in hidden if h and h in text]
    if leaks:
        return R._refuse("gather", ["the record would carry the --f0rest-runs directory"])
    if not text.isascii():
        return R._refuse("gather", ["the record is not ASCII"])
    out = reports / f"{GATHER_STEM.format(where=where)}.json"
    R.atomic_write_text(out, text)
    log(f"[gather {where}] {len(entries)} run records read -> {rel(out)}")
    return 0


# ----------------------------------------------------------------------------------------------
# collect: the inputs and their cross-checks
# ----------------------------------------------------------------------------------------------
def gather_entries(doc: Any, where: str, name: str) -> tuple[dict[tuple[str, str, int], dict], list[str]]:
    """The entries of a gather record by (group, fold, seed), with what is wrong with it."""
    bad: list[str] = []
    if not isinstance(doc, Mapping):
        return {}, [f"{name}: not a JSON object"]
    for k, v in (("stage", "gather"), ("where", where), ("variant", VARIANT), ("plan", PLAN)):
        if doc.get(k) != v:
            bad.append(f"{name}: {k} {doc.get(k)!r} (expected {v!r})")
    ents = doc.get("entries") if isinstance(doc.get("entries"), list) else []
    by: dict[tuple[str, str, int], dict] = {}
    for e in ents:
        key = (e.get("group"), e.get("fold"), e.get("seed")) if isinstance(e, Mapping) else None
        if key in by:
            bad.append(f"{name}: entry {key} twice")
        by[key] = e
    want = {(t.group, t.fold, t.seed): t for t in targets(where)}
    for key in sorted(set(by) - set(want), key=str):
        bad.append(f"{name}: unexpected entry {key}")
    for key, t in want.items():
        e = by.get(key)
        if e is None:
            bad.append(f"{name}: no entry {key}")
            continue
        if e.get("run") != t.run:
            bad.append(f"{name}: entry {key} run {e.get('run')!r} (expected {t.run!r})")
        ident = e.get("identity") if isinstance(e.get("identity"), Mapping) else {}
        for k, w in t.expected().items():
            st = ident.get(k) if isinstance(ident.get(k), Mapping) else {}
            if st.get("status") == "absent":
                continue
            if st.get("status") != "match" or st.get("value") != w:
                bad.append(f"{name}: entry {key} identity {k} {st!r} (expected a match with {w!r} or absent)")
        sha = e.get("sha256")
        if not (isinstance(sha, str) and len(sha) == 64 and all(ch in "0123456789abcdef" for ch in sha)):
            bad.append(f"{name}: entry {key} sha256 {sha!r}")
        vals = e.get("test") if isinstance(e.get("test"), Mapping) else {}
        for f in FIELDS:
            if not math.isfinite(_num(vals.get(f))):
                bad.append(f"{name}: entry {key} test.{f} {vals.get(f)!r}")
    return ({k: by[k] for k in want if k in by}, bad)


def _gv(entries: Mapping[tuple[str, str, int], Mapping], group: str, fold: str, field: str) -> list[float]:
    return [_num(entries[(group, fold, s)]["test"][field]) for s in SEEDS]


def _h_cell(head: Mapping[str, Any], cid: str) -> Mapping[str, Any] | None:
    hits = [c for c in head.get("cells") or [] if isinstance(c, Mapping) and c.get("id") == cid]
    return hits[0] if len(hits) == 1 else None


def _h_values(cell: Mapping[str, Any] | None, cid: str, bad: list[str]) -> list[float] | None:
    if cell is None:
        bad.append(f"headline record: cell {cid} absent or not unique")
        return None
    if cell.get("status") != "ok":
        bad.append(f"headline record: cell {cid} status {cell.get('status')!r}")
        return None
    vals = (cell.get("values") or {}).get("per_seed")
    if not (isinstance(vals, list) and len(vals) == len(SEEDS) and all(math.isfinite(_num(v)) for v in vals)):
        bad.append(f"headline record: cell {cid} values.per_seed {vals!r}")
        return None
    return [_num(v) for v in vals]


def _check_list(name: str, got: Sequence[float], want: Sequence[float], bad: list[str]) -> int:
    for s, g, w in zip(SEEDS, got, want):
        if not same(g, w):
            bad.append(f"{name} seed {s}: gathered {g!r}, stored {w!r}")
    return len(SEEDS)


def cross_checks(base: Mapping[str, Any], head: Mapping[str, Any], bp: Mapping[str, Any], sl: Mapping[str, Any],
                 pc: Mapping, mac: Mapping) -> tuple[list[dict[str, Any]], list[str]]:
    """Every check to 3 (and the guards marked CHOICE); returns the summary and the problems."""
    out: list[dict[str, Any]] = []
    bad: list[str] = []

    def done(check: str, n: int, before: int, note: str = "") -> None:
        out.append({"check": check, "compared": n, "status": "pass" if len(bad) == before else "FAIL",
                    **({"note": note} if note else {})})

    # 1. the GRU: rbi_max per fold against the stored mean and population sd; the four other fields per seed
    b0, n = len(bad), 0
    for fold in FOLDS:
        m, s = P.mean_sd(_gv(pc, "gru", fold, "rbi_max"))
        wm, ws = gru_summary(base, fold, "rbi_max")
        n += 2
        if not (same(m, wm) and same(s, ws)):
            bad.append(f"GRU {fold} rbi_max: gathered mean / sd {m!r} / {s!r}, stored {wm!r} / {ws!r}")
    done("GRU rbi_max: mean and population sd of the gathered seeds = the stored summary (step17_baselines)", n, b0)
    b0, n = len(bad), 0
    for fold in FOLDS:
        rows = gru_rows(base, fold)
        runs = [r.get("run") if isinstance(r, Mapping) else None for r in rows]
        if runs != [gru_run(fold, s) for s in SEEDS]:      # CHOICE: the stored rows name the gathered folders
            bad.append(f"GRU {fold}: stored per-seed runs {runs!r}")
        for f in STORED_FIELDS:
            n += _check_list(f"GRU {fold} {f}", _gv(pc, "gru", fold, f), gru_values(base, fold, f), bad)
    done("GRU rotor and four-target fields per seed = the stored per-seed values (step17_baselines)", n, b0)

    # 2. lsq: rotor cells on every fold, four-target cells on C and A' (B': the record holds 0.25 Hz)
    b0, n = len(bad), 0
    notes = []
    for fold in FOLDS:
        for f in FIELDS[:4]:
            cid = f"rules.lsq.{H_METRIC[f]}.{fold}"
            cell = _h_cell(head, cid)
            if f.startswith("t4_") and fold == "B_prime":
                split = ((cell or {}).get("source") or {}).get("split")
                notes.append(f"{cid}: not compared (the cell's source split {split!r}; plan 71.27: on B' this record "
                             "holds the 0.25 Hz value, the tally cell is 2 Hz)")
                continue
            vals = _h_values(cell, cid, bad)
            if vals is None:
                continue
            src = cell.get("source") or {}
            # CHOICE: where the cell names its split and folders, they must be the 2 Hz split and the gathered runs
            if "split" in src and src.get("split") != "test":
                bad.append(f"headline record: cell {cid} source split {src.get('split')!r} (expected 'test')")
            if "folders" in src and list(src.get("folders") or []) != [sfan_run(fold, "oracle", s) for s in SEEDS]:
                bad.append(f"headline record: cell {cid} source folders {src.get('folders')!r}")
            n += _check_list(f"lsq {fold} {f} ({cid})", _gv(pc, "lsq", fold, f), vals, bad)
    done("SFAN lsq per seed = the cells rules.lsq.pm_mse / pm_linf (every fold) and t4_mse / t4_linf (C, A') of "
         "step25_headline_tables", n, b0, "; ".join(notes))

    # 3. the declared start: C and A' against the size ladder; B' from the fold-B' record
    b0, n = len(bad), 0
    for fold in ("C", "A_prime"):
        try:
            rung = sl["folds"][fold]["rungs"]["default"]
            rows = rung["per_seed"]["f0-rest"]
        except (KeyError, TypeError):
            bad.append(f"size-ladder record: no folds.{fold}.rungs.default.per_seed[f0-rest]")
            continue
        if rung.get("variant") != VARIANT:
            bad.append(f"size-ladder record: {fold} rung default variant {rung.get('variant')!r}")
        try:
            runs = [r.get("run") for r in rows]
            for f in STORED_FIELDS:
                n += _check_list(f"f0-rest {fold} {f} (size ladder)", _gv(mac, "f0-rest", fold, f),
                                 _seed_field(rows, f, f"size-ladder record {fold}"), bad)
        except (RecordError, AttributeError, TypeError) as e:
            bad.append(f"size-ladder record {fold}: {e}")
            continue
        if runs != [sfan_run(fold, "oracle-f0rest", s) for s in SEEDS]:
            bad.append(f"size-ladder record: {fold} f0-rest runs {runs!r}")
    done("SFAN declared start C, A' per seed = folds.<fold>.rungs.default.per_seed[f0-rest] of step17_size_ladder "
         "(four stored fields)", n, b0)
    b0, n = len(bad), 0
    if bp.get("fold") != "B_prime" or list(bp.get("seeds") or []) != list(SEEDS):
        bad.append(f"fold-B' record: fold {bp.get('fold')!r}, seeds {bp.get('seeds')!r}")
    for s in SEEDS:
        try:
            ps, fo = bp["per_seed"][str(s)], bp["folders"][str(s)]
            hl = fo["headline"]["test"]
        except (KeyError, TypeError):
            bad.append(f"fold-B' record: no per_seed / folders / headline.test of seed {s}")
            continue
        if fo.get("run") != sfan_run("B_prime", "oracle-f0rest", s):
            bad.append(f"fold-B' record: folders.{s}.run {fo.get('run')!r}")
        for f, k in BP_KEYS.items():         # CHOICE: the 2 Hz keys are the 2 Hz headline row of the same folder
            n += 1
            if not same(ps.get(k), hl.get(f)):
                bad.append(f"fold-B' record seed {s}: per_seed.{k} {ps.get(k)!r}, headline.test.{f} {hl.get(f)!r}")
        if not math.isfinite(_num(hl.get("rbi_max"))):
            bad.append(f"fold-B' record seed {s}: headline.test.rbi_max {hl.get('rbi_max')!r}")
    for f in ("pooled_mse", "linf_max"):     # CHOICE: the rotor cells of the headline record are this record's
        cid = f"rules.f0-rest.{H_METRIC[f]}.B_prime"
        vals = _h_values(_h_cell(head, cid), cid, bad)
        if vals is not None:
            try:
                n += _check_list(f"f0-rest B' {f} ({cid})", [_num(bp["per_seed"][str(s)][BP_KEYS[f]]) for s in SEEDS],
                                 vals, bad)
            except (KeyError, TypeError):
                pass
    done("fold-B' record (declared start on B'): run names, 2 Hz keys = its headline rows, rotor cells = "
         "rules.f0-rest.pm_*.B_prime of step25_headline_tables", n, b0)
    return out, bad


def new_values(base: Mapping[str, Any], bp: Mapping[str, Any], pc: Mapping, mac: Mapping, paths: Mapping[str, str]
               ) -> tuple[dict, dict]:
    """The per-seed values of the new tallies with their sources: SFAN by (start, fold, field), GRU by (fold, field)."""
    sfan, gru = {}, {}
    for fold in FOLDS:
        for f in FIELDS:
            if fold == "B_prime":
                if f == "rbi_max":
                    v = [_num(bp["folders"][str(s)]["headline"]["test"]["rbi_max"]) for s in SEEDS]
                    src = f"{paths['bprime']}: folders.<seed>.headline.test.rbi_max"
                else:
                    v = [_num(bp["per_seed"][str(s)][BP_KEYS[f]]) for s in SEEDS]
                    src = f"{paths['bprime']}: per_seed.<seed>.{BP_KEYS[f]}"
            else:
                v = _gv(mac, "f0-rest", fold, f)
                src = f"{paths['gather_mac']}: entries f0-rest {fold} s0-s2, test.{f}"
            sfan[("f0-rest", fold, f)] = {"per_seed": v, "source": src}
            sfan[("lsq", fold, f)] = {"per_seed": _gv(pc, "lsq", fold, f),
                                      "source": f"{paths['gather_pc']}: entries lsq {fold} s0-s2, test.{f}"}
            if f == "rbi_max":
                gru[(fold, f)] = {"per_seed": _gv(pc, "gru", fold, f),
                                  "source": f"{paths['gather_pc']}: entries gru {fold} s0-s2, test.rbi_max"}
            else:
                gru[(fold, f)] = {"per_seed": gru_values(base, fold, f),
                                  "source": f"{paths['baselines']}: classes.gru.folds.{fold}.{GRU_ROW}.per_seed.test"
                                            f"[*].{f}"}
    return sfan, gru


def sibling_check(retr: Mapping[str, Any], cells: Mapping[str, Sequence[Mapping[str, Any]]]
                  ) -> tuple[dict[str, Any], list[str]]:
    """The six rotor cells of each tally against the record of ``25_headline_retrained``."""
    bad: list[str] = []
    if retr.get("variant") != VARIANT:
        bad.append(f"retrained record: variant {retr.get('variant')!r}")
    by_v = {c.get("cell"): c for c in retr.get("verdict_cells") or [] if isinstance(c, Mapping)}
    lsq_list = retr.get("lsq_comparisons")
    by_l = {c.get("cell"): c for c in lsq_list or [] if isinstance(c, Mapping)}
    n_f0 = n_lsq = 0
    for start in STARTS:
        for c in cells[start]:
            if c["field"] not in ("pooled_mse", "linf_max"):
                continue
            name = R.cell_name((c["fold"], R.MEASURED, R.GRU_T, H_METRIC[c["field"]]))
            if start == "f0-rest":
                v = by_v.get(name)
                rows = [r for r in (v or {}).get("rows") or [] if isinstance(r, Mapping) and r.get("row") == GRU_ROW]
                if v is None or v.get("against") != "f0-rest" or len(rows) != 1:
                    bad.append(f"retrained record: no verdict cell {name!r} against f0-rest with row {GRU_ROW}")
                    continue
                n_f0 += 1
                for form, mine in (("new", c["new"]), ("submitted_form", c["submitted"])):
                    theirs = rows[0].get(form) or {}
                    if theirs.get("class") != mine["class_baseline_side"]:
                        bad.append(f"retrained record {name} ({form}): class {theirs.get('class')!r}, here "
                                   f"{mine['class_baseline_side']!r}")
                    for k in ("baseline_mean", "baseline_sd", "sfan_mean", "sfan_sd"):
                        if not same(theirs.get(k), mine[k]):
                            bad.append(f"retrained record {name} ({form}): {k} {theirs.get(k)!r}, here {mine[k]!r}")
            elif isinstance(lsq_list, list):
                v = by_l.get(name + " | against lsq")
                if v is None:
                    bad.append(f"retrained record: no lsq comparison {name!r}")
                    continue
                n_lsq += 1
                for form, mine in (("new", c["new"]), ("submitted_form", c["submitted"])):
                    want = R.PAPER_WORD.get(mine["class_baseline_side"], mine["class_baseline_side"])
                    if v.get(form) != want:
                        bad.append(f"retrained record {name} against lsq ({form}): {v.get(form)!r}, here {want!r}")
    lsq_note = ("the record stores only the word of each comparison against lsq (lsq_comparisons[].new and "
                ".submitted_form, from the baseline's side): the words were checked, no means"
                if isinstance(lsq_list, list) else "the record stores no comparison against lsq: not checked")
    return {"f0-rest": f"{n_f0} rotor cells: class, means and sds of both forms checked (verdict_cells[].rows[])",
            "lsq": f"{n_lsq} rotor cells: {lsq_note}"}, bad


# ----------------------------------------------------------------------------------------------
# collect: the record
# ----------------------------------------------------------------------------------------------
def tally_cells(base: Mapping[str, Any], sc: Mapping[str, Any], sfan: Mapping, gru: Mapping, paths: Mapping[str, str]
                ) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for start in STARTS:
        rows = []
        for old in sc["tallies"][start]:
            fold, f = old["fold"], old["field"]
            bv, sv = gru[(fold, f)], sfan[(start, fold, f)]
            new = _cmp_view(P.compare(bv["per_seed"], sv["per_seed"]))
            sub = _cmp_view(old["compare"])
            label = _sfan_label(base, start)
            rows.append({
                "cell": f"{FOLD_LABEL[fold]} | {FIELD_TEXT[f]} | against {start}", "fold": fold, "field": f,
                "start": start, "baseline_row": GRU_ROW, "baseline_per_seed": list(bv["per_seed"]),
                "sfan_new_per_seed": list(sv["per_seed"]), "new": new, "submitted": sub,
                "class_new": new["class"], "class_submitted": sub["class"],
                "changed": new["class"] != sub["class"], "mark": "CHANGED" if new["class"] != sub["class"] else "",
                "source_new": {"baseline": bv["source"], "sfan": sv["source"]},
                "source_submitted": (
                    f"{paths['baselines']}: {GRU_ROW} test.rbi_max.{{mean,sd}} and sfan.folds.{fold}.rows"
                    f"[sfan.labels[{start}]].test.rbi_max.{{mean,sd}} (compare_summary)" if f == "rbi_max" else
                    f"{paths['baselines']}: {GRU_ROW} per_seed.test[*].{f} and sfan.folds.{fold}.per_seed"
                    f"[sfan.labels[{start}]].test[*].{f} (pilot.compare)"),
                "label_submitted": label})
        out[start] = rows
    return out


def tally_counts(cells: Sequence[Mapping[str, Any]], start: str) -> dict[str, Any]:
    per_fold = {}
    for fold in FOLDS:
        fc = [c for c in cells if c["fold"] == fold]
        per_fold[fold] = {"new": counts_of([c["class_new"] for c in fc]),
                          "submitted": counts_of([c["class_submitted"] for c in fc])}
    new = counts_of([c["class_new"] for c in cells])
    sub = counts_of([c["class_submitted"] for c in cells])
    line, frag = TALLY_SENTENCES[start]
    return {"sentence": frag, "line_at_writing": line, "printed": dict(SUBMITTED_COUNTS[start]), "submitted_form": sub,
            "new": new, "same": new == SUBMITTED_COUNTS[start], "per_fold": per_fold}


def build_record(base: Mapping[str, Any], head: Mapping[str, Any], sc: Mapping[str, Any], sfan: Mapping, gru: Mapping,
                 cells: Mapping[str, Sequence[Mapping[str, Any]]], sib_summary: Mapping[str, str],
                 gather_docs: Mapping[str, Mapping[str, Any]], checks: Sequence[Mapping[str, Any]],
                 inputs: Mapping[str, Any], paths: Mapping[str, str]) -> dict[str, Any]:
    tallies = {s: {"cells": cells[s], "counts": tally_counts(cells[s], s)} for s in STARTS}
    quotes = []
    for frag, qs in QUOTES:
        nums = []
        for q in qs:
            old = sc["quotes"][(frag, q)]
            new = quoted_value(q, lambda s, f, fl: sfan[(s, f, fl)]["per_seed"], lambda f, fl: gru[(f, fl)]["per_seed"])
            nums.append({"printed": q.printed, "cell": quoted_cell(q), "who": q.who, "start": q.start,
                         "submitted_form": old, "new": new, "new_printed": fmt_like(new, q.printed),
                         "same": fmt_like(new, q.printed) == q.printed,
                         "source_new": (sfan[(q.start, q.fold, q.field)] if q.who == "sfan"
                                        else gru[(q.fold, q.field)])["source"]})
        quotes.append({"quote": frag, "line_at_writing": 600, "numbers": nums})
    new_sfan_pm, _ = R.sfan_new(head)
    ratios = []
    for r in RATIOS:
        den = {f: P.mean_sd(new_sfan_pm[(f, r.start, "pm_mse")])[0] for f in FOLDS}
        rr = ratio_range(base, r, den)
        old = sc["ratios"][r.rid]
        ratios.append({"id": r.rid, "line_at_writing": r.line, "fragment": r.fragment, "printed": r.printed,
                       "rows": list(r.rows), "start": r.start,
                       "submitted_form": old, "new": rr, "same": rr["text"] == r.printed,
                       "denominator_source_new": f"{paths['headline']}: mean of rules.{r.start}.pm_mse.<fold> "
                                                 "values.per_seed",
                       "numerator_source": f"{paths['baselines']}: mean of classes.<class>.folds.<fold>.<row>"
                                           ".per_seed.test[*].pooled_mse"})
    changed = []
    for s in STARTS:
        changed += [f"tally against {s}, {c['cell']}: {c['class_submitted']} -> {c['class_new']}"
                    for c in cells[s] if c["changed"]]
        tc = tallies[s]["counts"]
        if not tc["same"]:
            changed.append(f"tally against {s} (line 600): {counts_text(tc['printed'])} -> {counts_text(tc['new'])}")
    changed += [f"quoted number {n['printed']} in {q['quote']} ({n['cell']}): -> {n['new_printed']}"
                for q in quotes for n in q["numbers"] if not n["same"]]
    changed += [f"ratio {r['id']} (line {r['line_at_writing']}): {r['printed']} -> {r['new']['text']}"
                for r in ratios if not r["same"]]
    return {
        "plan": PLAN, "stage": "collect", "time": stamp(), "variant": VARIANT,
        "inputs": inputs,
        "selfcheck": {"status": "pass", "counts": sc["counts"]},
        "gather_records": {w: {k: d.get(k) for k in ("time", "host", "command", "roots")}
                           | {"n_entries": len(d.get("entries") or [])} for w, d in gather_docs.items()},
        "cross_checks": checks, "retrained_record_check": sib_summary,
        "rule": "pilot.compare(GRU per-seed values, SFAN per-seed values): the difference of the seed means against "
                "the larger of the two population sds; the class read from SFAN's side (the GRU worse = SFAN better). "
                "Submitted rbi_max cells: the same rule on the stored (mean, sd) pairs (compare_summary).",
        "tallies": tallies, "quotes_line_600": quotes, "ratios": ratios, "changed": changed,
        "notes": ["Fold B': the headline record's four-target cells are the 0.25 Hz values; the tally cells are 2 Hz. "
                  "The lsq four-target values on B' come from the pc gather record and are not cross-checked against "
                  "the headline record. The declared start on B' comes from the fold-B' record (2 Hz keys).",
                  "Numerators of the ratios are unchanged (stored baseline means); only the SFAN denominators are "
                  "new."],
    }


def _esc(s: Any) -> str:
    return str(s).replace("|", "\\|")


def _f(x: Any, nd: int = 3) -> str:
    v = _num(x)
    return f"{v:.{nd}f}" if math.isfinite(v) else "n/a"


def markdown(rec: Mapping[str, Any]) -> str:
    L = [f"# Step 25 (plan {rec['plan']}): the tuned GRU's tallies and the ratio statements for {rec['variant']}", "",
         f"Written {rec['time']} by `scripts/25_headline_tallies.py collect`. Self-check on the submitted form: pass ("
         + ", ".join(f"{k} {v}" for k, v in rec["selfcheck"]["counts"].items()) + ").", "",
         f"Rule: {rec['rule']}", "", f"## Changes ({len(rec['changed'])})", ""]
    L += [f"- {_esc(c)}" for c in rec["changed"]] or ["- none"]
    L += ["", "## Cross-checks", "", "| check | compared | status | note |", "| --- | --- | --- | --- |"]
    L += [f"| {_esc(c['check'])} | {c['compared']} | {c['status']} | {_esc(c.get('note', ''))} |"
          for c in rec["cross_checks"]]
    L += ["", "Retrained record (plan 71.26): " + "; ".join(f"{k}: {v}" for k, v in
                                                          rec["retrained_record_check"].items()), ""]
    for s, t in rec["tallies"].items():
        tc = t["counts"]
        L += [f"## Tally against {s} (line {tc['line_at_writing']})", "", f"> {tc['sentence']}", "",
              f"Printed {counts_text(tc['printed'])}; submitted form {counts_text(tc['submitted_form'])}; "
              f"new {counts_text(tc['new'])}.", "",
              "| fold | new | submitted form |", "| --- | --- | --- |"]
        L += [f"| {FOLD_LABEL[f]} | {counts_text(v['new'])} | {counts_text(v['submitted'])} |"
              for f, v in tc["per_fold"].items()]
        L += ["", "| cell | GRU | SFAN new | diff | thr | class new | submitted (GRU vs SFAN, diff, thr) | class "
              "submitted | mark |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for c in t["cells"]:
            n, o = c["new"], c["submitted"]
            L.append(f"| {_esc(c['cell'])} | {_f(n['baseline_mean'])} +- {_f(n['baseline_sd'])} | "
                     f"{_f(n['sfan_mean'])} +- {_f(n['sfan_sd'])} | {_f(n['diff'])} | {_f(n['threshold'])} | "
                     f"{c['class_new']} | {_f(o['baseline_mean'])} +- {_f(o['baseline_sd'])} vs {_f(o['sfan_mean'])} "
                     f"+- {_f(o['sfan_sd'])}, {_f(o['diff'])}, {_f(o['threshold'])} | {c['class_submitted']} | "
                     f"{c['mark']} |")
        L.append("")
    L += ["## Numbers quoted in brackets at line 600", "", "| quote | number | cell | submitted form | new | same |",
          "| --- | --- | --- | --- | --- | --- |"]
    for q in rec["quotes_line_600"]:
        for n in q["numbers"]:
            L.append(f"| {_esc(q['quote'])} | {n['printed']} | {_esc(n['cell'])} | {_f(n['submitted_form'], 4)} | "
                     f"{n['new_printed']} ({_f(n['new'], 4)}) | {R._yn(n['same'])} |")
    L += ["", "## Ratio statements (baseline mean rotor MSE / SFAN mean rotor MSE of the same fold)", "",
          "| id | line | printed | submitted form (min cell; max cell) | new (min cell; max cell) | same |",
          "| --- | --- | --- | --- | --- | --- |"]

    def ends(x: Mapping[str, Any]) -> str:
        return (f"{x['text']} ({x['min']['row']} {FOLD_LABEL[x['min']['fold']]} {_f(x['min']['ratio'], 2)}; "
                f"{x['max']['row']} {FOLD_LABEL[x['max']['fold']]} {_f(x['max']['ratio'], 2)})")

    L += [f"| {r['id']} | {r['line_at_writing']} | {r['printed']} | {_esc(ends(r['submitted_form']))} | "
          f"{_esc(ends(r['new']))} | {R._yn(r['same'])} |" for r in rec["ratios"]]
    L += ["", "## Inputs", ""] + [f"- {k}: `{v['path']}` sha256 {v['sha256']}" for k, v in rec["inputs"].items()]
    L += ["", "## Notes", ""] + [f"- {_esc(n)}" for n in rec["notes"]]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------
# the command line
# ----------------------------------------------------------------------------------------------
def _run_selfcheck(base_path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        base, sha = read_json_sha(base_path)
        sc = selfcheck(base)
    except (OSError, ValueError) as e:              # RecordError and json errors are ValueErrors
        return None, [f"{rel(base_path)}: {e}"]
    sc["base"], sc["sha256"] = base, sha
    return sc, sc["failures"]


def cmd_selfcheck(args: argparse.Namespace) -> int:
    p = _abs(args.baselines_json)
    sc, fails = _run_selfcheck(p)
    if sc is None or fails:
        log(f"[selfcheck] FAILED ({len(fails)} item(s) not reproduced):")
        for x in fails:
            log(f"  - {x}")
        return 1
    log(f"[selfcheck] pass: reproduced from {rel(p)}: " + "; ".join(f"{k} {v}" for k, v in sc["counts"].items()))
    return 0


INPUT_KEYS = ("gather_pc", "gather_mac", "baselines", "headline", "bprime", "ladder", "retrained")


def cmd_collect(args: argparse.Namespace) -> int:
    paths = {k: _abs(getattr(args, k)) for k in INPUT_KEYS} | {"reports": _abs(args.reports_dir)}
    bad = [w for w in (R.run_folder_problem(p) for p in paths.values()) if w]
    if bad:
        return R._refuse("collect", bad)
    sc, fails = _run_selfcheck(paths["baselines"])
    if sc is None or fails:
        return R._refuse("collect", ["the self-check failed:"] + list(fails))
    docs, inputs = {"baselines": sc["base"]}, {"baselines": {"path": rel(paths["baselines"]), "sha256": sc["sha256"]}}
    for k in INPUT_KEYS:
        if k == "baselines":
            continue
        try:
            docs[k], sha = read_json_sha(paths[k])
        except (OSError, ValueError) as e:
            return R._refuse("collect", [f"{rel(paths[k])}: {e}"])
        if not isinstance(docs[k], Mapping):
            return R._refuse("collect", [f"{rel(paths[k])}: not a JSON object"])
        inputs[k] = {"path": rel(paths[k]), "sha256": sha}
    probs = [f"{rel(paths['headline'])}: {x}" for x in R.headline_problems(docs["headline"])]
    pc, bad_pc = gather_entries(docs["gather_pc"], "pc", rel(paths["gather_pc"]))
    mac, bad_mac = gather_entries(docs["gather_mac"], "mac", rel(paths["gather_mac"]))
    probs += bad_pc + bad_mac
    if probs:
        return R._refuse("collect", probs)
    shown = {k: rel(v) for k, v in paths.items()}
    try:
        checks, bad = cross_checks(sc["base"], docs["headline"], docs["bprime"], docs["ladder"], pc, mac)
        if bad:
            return R._refuse("collect", bad)
        sfan, gru = new_values(sc["base"], docs["bprime"], pc, mac, shown)
        cells = tally_cells(sc["base"], sc, sfan, gru, shown)
        sib, bad = sibling_check(docs["retrained"], cells)
        if bad:
            return R._refuse("collect", bad)
        rec = build_record(sc["base"], docs["headline"], sc, sfan, gru, cells, sib,
                           {"pc": docs["gather_pc"], "mac": docs["gather_mac"]}, checks, inputs, shown)
    except (RecordError, KeyError, TypeError) as e:
        return R._refuse("collect", [f"a record lacks a value this tool needs ({e.__class__.__name__}: {e})"])
    text = json.dumps(plain(rec), indent=1, allow_nan=False) + "\n"
    md = markdown(rec)
    if not (text.isascii() and md.isascii()):
        return R._refuse("collect", ["an output is not ASCII"])
    out_json = paths["reports"] / f"{OUT_STEM}.json"
    out_md = paths["reports"] / f"{OUT_STEM}.md"
    R.atomic_write_text(out_json, text)
    R.atomic_write_text(out_md, md)
    log(f"[collect] -> {rel(out_json)}, {rel(out_md)} ({len(rec['changed'])} change(s))")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("selfcheck", help="reproduce the submitted tallies and ratios from the baselines record")
    p.add_argument("--baselines-json", default=DEFAULTS["baselines"], help=DEFAULTS["baselines"])
    p = sub.add_parser("gather", help="read the run records of one machine by path (writes a gather record)")
    p.add_argument("--where", choices=("pc", "mac"), required=True)
    p.add_argument("--runs-c", default=None, help=f"pc only, default {DEFAULTS['runs_c']}")
    p.add_argument("--runs-ab", default=None, help=f"pc only, default {DEFAULTS['runs_ab']}")
    p.add_argument("--f0rest-runs", default=None, help="mac only, required there: an absolute directory")
    p.add_argument("--reports-dir", default=DEFAULTS["reports"], help=DEFAULTS["reports"])
    p = sub.add_parser("collect", help="the self-check, the cross-checks, then the tallies and ratios (writes)")
    for k in INPUT_KEYS:
        p.add_argument(f"--{k.replace('_', '-')}" + ("-json" if not k.startswith("gather") else ""), dest=k,
                       default=DEFAULTS[k], help=DEFAULTS[k])
    p.add_argument("--reports-dir", default=DEFAULTS["reports"], help=DEFAULTS["reports"])
    args = ap.parse_args(argv)
    run: Callable[[argparse.Namespace], int] = {"selfcheck": cmd_selfcheck, "gather": cmd_gather,
                                                "collect": cmd_collect}[args.cmd]
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
