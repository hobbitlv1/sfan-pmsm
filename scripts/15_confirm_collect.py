#!/usr/bin/env python
"""Step 15 confirmation scorer: fold-D confirmation and the out-of-fold (OOF) estimate of the
baseline and the candidates -> ``reports/step15_confirm_tables.md`` (+ ``.json``). Reads finished run folders only
(no model is run, no run folder is written).

    python -I scripts/15_confirm_collect.py                                   # both scorings, every finished run
    python -I scripts/15_confirm_collect.py --which D --seeds 0 1 2
    python -I scripts/15_confirm_collect.py --which oof --arms v3d-rpos s15-beta-ln3 s15-beta-slow-ln3 --seeds 0
    python -I scripts/15_confirm_collect.py --which both --seeds 0 1 2 --base-seeds 1 2 3   # the base's three §31-recipe seeds
    python -I scripts/15_confirm_collect.py --runs-root reports/runs reports/runs_gpu    # several roots, in order

A. Fold D (§36.9): base ``v3d-v1`` and the ``--arms`` (default ``v3d-rpos``, ``s15-beta-ln3``,
``s15-beta-slow-ln3``), run folders ``sfan__<variant>__D__{oracle,cold}__dg-slew1__s<seed>`` under ``--runs-root``
(one or more roots; each run set is taken from the first root that holds it),
split ``test`` (the eight fold-D sessions) only. B. OOF (§36.10): base ``v3d`` = the step-5b CV models
``sfan__v3d-cv{0..4}__C__{oracle,cold}__dg-slew1__s0``, candidates ``sfan__<variant>-cv{g}__C__...__s<seed>``, split
``cal`` (the held-out CV group) only, pooled over the 64 fold-C pool sessions. Unfinished or failed runs are skipped with
a note (``thermal.train.logging.run_complete``). Definitions, the split guard and the decision rules:
``thermal.eval.confirm`` (module docstring). Labels: the cached profiles; predictions: each run's ``preds.npz``.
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
from pathlib import Path  # noqa: E402
from typing import Any, Mapping, Sequence  # noqa: E402

import numpy as np  # noqa: E402

from thermal.data.load import COLUMNS, REPO_ROOT, load_config, load_profiles, resolve  # noqa: E402
from thermal.data.splits import load_splits  # noqa: E402
from thermal.eval import confirm as C  # noqa: E402
from thermal.eval import pilot as P  # noqa: E402
from thermal.eval.metrics import start_class  # noqa: E402
from thermal.eval.report import markdown_table  # noqa: E402
from thermal.train.logging import RUNS_DIR, _jsonable  # noqa: E402

try:
    import torch  # noqa: E402  (imported by thermal.eval.saved_state; no tensor work here)

    torch.set_num_threads(2)
except ImportError:  # pragma: no cover
    pass

OUT_MD = REPO_ROOT / "reports" / "step15_confirm_tables.md"
OUT_JSON = REPO_ROOT / "reports" / "step15_confirm_tables.json"
CLASS_LABEL = {"warm": "warm", "hot_coolant": "hot-coolant", "near_coolant": "near-coolant"}
#: (pooled key, column label) of the main pooled tables.
POOLED_COLS: tuple[tuple[str, str], ...] = (
    ("pooled_mse", "MSE [K²]"), ("pooled_mae", "MAE"), ("pooled_rmse", "RMSE"), ("pooled_bias", "bias"),
    ("linf_max", "max \\|e\\| raw"), ("max_under_max", "max under"), ("rbi_max", "rbi max"),
    ("rbi_median", "rbi median"))
#: (session key, label) of the per-session and spread tables.
SESSION_COLS: tuple[tuple[str, str], ...] = (
    ("mse", "MSE"), ("mae", "MAE"), ("rmse", "RMSE"), ("bias", "bias"), ("linf", "max \\|e\\|"),
    ("max_under", "max under"), ("rbi", "rbi"), ("w0-1_max_abs", "0–1 max"), ("w1-5_max_abs", "1–5 max"),
    ("w5-20_max_abs", "5–20 max"), ("w20-end_max_abs", ">20 max"))
#: Decision keys shown in the verdict tables (every DECISION_KEYS value is in the JSON).
VERDICT_KEYS: tuple[tuple[str, str], ...] = (
    ("pooled_mse", "MSE"), ("pooled_mae", "MAE"), ("pooled_rmse", "RMSE"), ("linf_max", "max \\|e\\|"),
    ("max_under_max", "max under"), ("rbi_max", "rbi max"), ("rbi_median", "rbi median"))
WINDOW_DECISION_KEYS: tuple[str, ...] = tuple(f"w{w}_{m}" for w in C.WINDOWS for m in ("mae", "max_abs", "max_under"))
WLABEL = {"0-1": "[0, 1) min", "1-5": "[1, 5) min", "5-20": "[5, 20) min", "20-end": "≥ 20 min"}
OOF_SENTENCE = ("The OOF estimate is the project's own expected error on an unseen session; it has no published "
                "counterpart (the published models were scored on fixed test splits of 2–5 sessions chosen by their "
                "authors: the dissertation's G with the hottest session and two warm starts, the TNN paper's "
                "{60, 62, 74}, pfNDM's {65, 72} at 0.25 Hz with re-initialisation) and is never set against a "
                "published number: the §28 comparison stays inside each protocol, on the same test sessions as the "
                "published model (plan §36.10).")


def log(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------------------------
# formatting
# ----------------------------------------------------------------------------------------------
def fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return "-"
    x = float(x)
    if math.isnan(x):
        return "-"
    if math.isinf(x):
        return "inf"
    return f"{x:.{nd}f}"


def fms(s: Mapping[str, Any], nd: int = 3) -> str:
    """mean ± sd (the sd only with more than one seed)."""
    if len(s["values"]) > 1:
        return f"{fmt(s['mean'], nd)} ± {fmt(s['sd'], nd)}"
    return fmt(s["mean"], nd)


def fsigned(x: Any, nd: int = 3) -> str:
    return "-" if x is None or not math.isfinite(float(x)) else f"{float(x):+.{nd}f}"


def label(v: str, seeds: Sequence[int], base: str) -> str:
    return f"{'**base** ' if v == base else ''}`{v}` (s{','.join(str(s) for s in seeds)})"


def class_label(c: str, pids: Sequence[int], hours: float, scoring: str) -> str:
    who = ", ".join(str(p) for p in pids) if len(pids) <= 12 else "sessions in the per-session table"
    s = f"{CLASS_LABEL[c]} ({len(pids)}: {who}; {hours:.1f} h)"
    if scoring == "D" and c == "warm":
        s += " — single 0.3-h session, no evidence"
    return s


def load_labels_classes() -> tuple[dict[int, np.ndarray], dict[int, str]]:
    """Rotor labels (raw, float64) and start classes (t = 0, the config threshold) of every cached profile."""
    prof = load_profiles()
    c = {n: i for i, n in enumerate(COLUMNS)}
    thr = float(load_config().get("metrics", {}).get("start_class_threshold_k", 5.0))
    labels = {int(p): a[:, c["pm"]].astype(np.float64) for p, a in prof.items()}
    classes = {int(p): start_class(float(a[0, c["pm"]]), float(a[0, c["coolant"]]), float(a[0, c["ambient"]]), thr)
               for p, a in prof.items()}
    return labels, classes


# ----------------------------------------------------------------------------------------------
# tables shared by both scorings
# ----------------------------------------------------------------------------------------------
def pooled_table(res: Mapping[str, Any], init: str) -> str:
    rows = []
    for v, a in res["arms"].items():
        m = a["inits"][init]
        rows.append([label(v, m["seeds"], res["base"])] + [fms(m["pooled"][k]) for k, _ in POOLED_COLS])
    return markdown_table(["model"] + [lab for _, lab in POOLED_COLS], rows)


def window_table(res: Mapping[str, Any], init: str) -> str:
    rows = []
    for v, a in res["arms"].items():
        m = a["inits"][init]
        r = [label(v, m["seeds"], res["base"])]
        for w in C.WINDOWS:
            r += [fms(m["pooled"][f"w{w}_{k}"], 2) for k in ("mae", "max_abs", "max_under")]
        rows.append(r)
    hdr = ["model"] + [f"{WLABEL[w]} {k}" for w in C.WINDOWS for k in ("MAE", "max \\|e\\|", "max under")]
    return markdown_table(hdr, rows)


def class_table(res: Mapping[str, Any], init: str, scoring: str) -> str:
    rows = []
    for v, a in res["arms"].items():
        m = a["inits"][init]
        for c, d in m["by_class"].items():
            rows.append([label(v, m["seeds"], res["base"]), class_label(c, d["pids"], d["hours"], scoring)] +
                        [fms(d[k]) for k in ("pooled_mse", "pooled_mae", "pooled_bias", "linf_max", "max_under_max",
                                             "rbi_max", "w0-1_max_abs", "w1-5_max_abs", "w5-20_max_abs")])
    return markdown_table(["model", "start class (sessions; hours)", "MSE [K²]", "MAE", "bias", "max \\|e\\|",
                           "max under", "rbi max", "0–1 max", "1–5 max", "5–20 max"], rows, align="ll" + "r" * 9)


def spread_table(res: Mapping[str, Any], init: str) -> str:
    rows = []
    for v, a in res["arms"].items():
        m = a["inits"][init]
        r = [label(v, m["seeds"], res["base"])]
        for k, _ in SESSION_COLS:
            s = m["spread"][k]
            r.append(f"{fmt(s['min'], 2)} ({s['pid_min']}) – {fmt(s['max'], 2)} ({s['pid_max']})"
                     + (f" [n {s['n']}]" if s["n"] != len(m["sessions"]) else ""))
        rows.append(r)
    return markdown_table(["model"] + [lab for _, lab in SESSION_COLS], rows)


def counts_note(res: Mapping[str, Any]) -> str:
    """Sessions entering rbi and the windows (from the base's first init)."""
    a = next(iter(res["arms"].values()))
    p = a["inits"]["oracle"]["per_seed"][a["inits"]["oracle"]["seeds"][0]]["pooled"]
    w = ", ".join(f"{WLABEL[x]} {p[f'w{x}_n_sessions']}" for x in C.WINDOWS)
    return (f"Sessions entering each value: rbi (robust L∞ after the 20-min burn-in) {p['n_rbi']} of "
            f"{p['n_sessions']}; windows: {w} (a session shorter than the window start has no samples there).")


# ----------------------------------------------------------------------------------------------
# A. fold D
# ----------------------------------------------------------------------------------------------
def d_session_table(res: Mapping[str, Any], init: str) -> str:
    rows = []
    pids = None
    for v, a in res["arms"].items():
        pids = list(a["inits"][init]["sessions"])
        break
    for p in pids or []:
        for v, a in res["arms"].items():
            m = a["inits"][init]
            d = m["sessions"][p]
            rows.append([str(p), CLASS_LABEL[d["start_class"]], f"{d['hours']:.2f}", label(v, m["seeds"], res["base"])]
                        + [fms(d[k], 2) for k, _ in SESSION_COLS])
    return markdown_table(["session", "class", "h", "model"] + [lab for _, lab in SESSION_COLS], rows,
                          align="llrl" + "r" * len(SESSION_COLS))


def d_decision_table(res: Mapping[str, Any], init: str) -> str:
    rows = []
    for v, dec in res["decisions"].items():
        d = dec[init]
        r = [f"`{v}`"]
        for k, _ in VERDICT_KEYS:
            c = d[k]
            r.append(f"{fsigned(c['diff'])} (thr {fmt(c['threshold'])}"
                     + (", one seed each" if c.get("degenerate") else "") + f"): {c['class']}")
        wb = sum(d[k]["class"] == P.BETTER for k in WINDOW_DECISION_KEYS)
        ww = sum(d[k]["class"] == P.WORSE for k in WINDOW_DECISION_KEYS)
        r.append(f"better {wb} / worse {ww} of {len(WINDOW_DECISION_KEYS)}")
        rows.append(r)
    return markdown_table(["arm vs base"] + [lab for _, lab in VERDICT_KEYS] + ["startup windows"], rows,
                          align="l" * (len(VERDICT_KEYS) + 2))


def section_d(res: Mapping[str, Any] | None) -> list[str]:
    L = ["## A. Fold D confirmation (plan §36.9)", ""]
    if res is None:
        return L + ["Not run (`--which oof`).", ""]
    L += ["Fold D = {11, 18, 32, 41, 46, 47, 64, 73} (near-coolant 11, 18, 32, 64, 73; hot-coolant 41, 46; warm 47), "
          "the least-touched public sessions (calibration and selection use, in the training pool of every earlier "
          "model): a **least-touched confirmation**, never a fresh dataset. Runs "
          "`sfan__<variant>__D__{oracle,cold}__dg-slew1__s<seed>`, split `test` only (the reader asserts the fold-D "
          "spec and the D session set and never opens a C / A' / B' test row). Base = `v3d-v1`. Seed mean ± sd "
          "(ddof 0) of the pooled values; session spread in the spread and per-session tables. Decision: "
          "better / worse / indistinguishable when |Δ| exceeds the larger of the two seed sds (§34).", ""]
    if not res["arms"]:
        return L + ["**No complete fold-D run** under the runs root(s): nothing to score yet (skipped runs in the notes "
                    "above).", ""]
    if res["base"] not in res["arms"]:
        L += [f"**Base `{res['base']}` has no complete fold-D seed: no decision.**", ""]
    L += [counts_note(res), ""]
    for i, il in C.INITS.items():
        L += [f"### A.1 Pooled over the eight D sessions, {il} [K, K²]", "",
              "n-weighted pooled MSE / MAE / RMSE / bias; max |e| raw, max under-prediction and rbi = max over "
              "sessions (rbi median beside it).", "", pooled_table(res, i), ""]
    for i, il in C.INITS.items():
        L += [f"### A.2 Startup windows (§36.1), {il} [K]", "",
              "MAE pooled over the window samples; max |e| and max under-prediction (robust convention: med5 "
              "reference, spike mask) = max over sessions.", "", window_table(res, i), ""]
    for i, il in C.INITS.items():
        L += [f"### A.3 By start class, {il} [K, K²]", "", class_table(res, i, "D"), ""]
    for i, il in C.INITS.items():
        L += [f"### A.4 Session spread (min (session) – max (session) of the per-session seed means), {il}", "",
              spread_table(res, i), ""]
    for i, il in C.INITS.items():
        L += [f"### A.5 Per session, {il} (seed mean ± sd) [K, K²]", "", d_session_table(res, i), ""]
    if res["decisions"]:
        for i, il in C.INITS.items():
            L += [f"### A.6 Decisions vs `{res['base']}`, {il}: Δ = arm − base (thr = larger seed sd): class", "",
                  d_decision_table(res, i), "",
                  "Startup windows: the 12 window values (MAE, max |e|, max under in four windows) counted by class; "
                  "each is in the JSON.", ""]
    return L


# ----------------------------------------------------------------------------------------------
# B. OOF
# ----------------------------------------------------------------------------------------------
def base_oof_table(res: Mapping[str, Any]) -> str:
    b = res["arms"][res["base"]]
    rows = []
    for i, il in C.INITS.items():
        m = b["inits"][i]
        p = m["pooled"]
        sp = m["spread"]
        rows.append([il, label(res["base"], m["seeds"], res["base"]), fms(p["pooled_mse"]), fms(p["pooled_mae"]),
                     fms(p["pooled_rmse"]), f"{fms(p['linf_max'], 2)} ({sp['linf']['pid_max']})",
                     f"{fms(p['rbi_max'], 2)} ({sp['rbi']['pid_max']})", fms(p["rbi_median"], 2),
                     f"{fms(p['max_under_max'], 2)} ({sp['max_under']['pid_max']})"])
    return markdown_table(["init", "model", "pooled MSE [K²]", "MAE [K]", "RMSE [K]", "worst session max \\|e\\| raw",
                           "worst rbi", "median rbi", "max under"], rows, align="ll" + "r" * 7)


def group_table(res: Mapping[str, Any], init: str) -> str:
    groups = res["groups"]
    rows = []
    for v, a in res["arms"].items():
        m = a["inits"][init]
        rows.append([label(v, m["seeds"], res["base"])] + [fms(g["pooled_mse"]) for g in m["groups"]] +
                    [fms(m["pooled"]["pooled_mse"])])
    first = next(iter(res["arms"].values()))["inits"][init]
    hdr = ["model"] + [f"cv{g} ({len(groups[g])} sessions, {first['groups'][g]['hours']:.1f} h)"
                       for g in range(len(groups))] + [f"pooled ({sum(len(g) for g in groups)})"]
    return markdown_table(hdr, rows)


def oof_session_table(res: Mapping[str, Any], init: str) -> str:
    arms = list(res["arms"].items())
    first = arms[0][1]["inits"][init]["sessions"]
    rows = []
    for p, d0 in first.items():
        r = [str(p), f"cv{d0['group']}", CLASS_LABEL[d0["start_class"]], f"{d0['hours']:.2f}"]
        for v, a in arms:
            d = a["inits"][init]["sessions"][p]
            r += [fms(d["mse"], 2), fms(d["mae"], 2), fms(d["linf"], 2), fms(d["rbi"], 2)]
        rows.append(r)
    hdr = ["session", "group", "class", "h"]
    for v, _ in arms:
        hdr += [f"`{v}` MSE", "MAE", "max \\|e\\|", "rbi"]
    return markdown_table(hdr, rows, align="llll" + "r" * (4 * len(arms)))


def oof_decision_table(res: Mapping[str, Any], init: str) -> str:
    rows = []
    for v, dec in res["decisions"].items():
        for k, lab in VERDICT_KEYS:
            c = dec[init][k]
            ls, f5 = c["larger_sd"], c["four_of_five"]
            rows.append([f"`{v}`", lab, fmt(ls["arm_mean"]), fmt(ls["base_mean"]), fsigned(ls["diff"]),
                         fmt(ls["threshold"]) + (" (one seed: 0)" if ls["degenerate"] else ""), ls["class"],
                         f"{f5['n_better']} / {f5['n_worse']}" if f5["n_better"] is not None else "-", f5["class"],
                         f"{c['governing']}: **{c['class']}**"])
        wb = sum(dec[init][k]["class"] == P.BETTER for k in WINDOW_DECISION_KEYS)
        ww = sum(dec[init][k]["class"] == P.WORSE for k in WINDOW_DECISION_KEYS)
        rows.append([f"`{v}`", "startup windows (12 values)", "", "", "", "", "", "", "",
                     f"governing: better {wb} / worse {ww}"])
    return markdown_table(["arm", "metric", "arm", "base", "Δ", "larger-sd thr", "larger-sd class",
                           "groups lower / higher", "4-of-5 class", "governing → class"], rows,
                          align="ll" + "r" * 4 + "lrll")


def section_oof(res: Mapping[str, Any] | None) -> list[str]:
    L = ["## B. Out-of-fold estimate over the 64 fold-C pool sessions (plan §36.10)", ""]
    if res is None:
        return L + ["Not run (`--which D`).", ""]
    sd = res.get("seeds") or {}
    if sd and sd.get("base") != sd.get("arms"):
        base_txt = (f"base `v3d` = `v3d-cv{{g}}` with seeds s{','.join(map(str, sd['base']))}, the arms with seeds "
                    f"s{','.join(map(str, sd['arms']))} (plan §36.20)")
    else:
        base_txt = "base `v3d` = the step-5b models `v3d-cv{g}`"
    L += ["Five profile-grouped CV models per arm and seed (`sfan__<arm>-cv{g}__C__{oracle,cold}__dg-slew1__s<seed>`; "
          + base_txt + "), each scored on its held-out group (split `cal`; the fold-C "
          "test rows of these runs are never parsed), pooled over the 64 sessions. Decisions (§36.10 item 4): the "
          "larger-sd rule on the pooled value (three seeds) and, at one seed, \"better\" only when lower on at "
          "least 4 of the 5 groups AND on the pooled value (\"worse\" = the mirror rule, not defined by the plan); "
          "both readings are reported, the governing one is the larger-sd rule when both sides have ≥ 2 seeds, "
          "else the 4-of-5 rule.", ""]
    if not res["arms"]:
        return L + ["**No complete OOF run set** under the runs root(s).", ""]
    base = res["base"]
    if base in res["arms"]:
        L += ["### B.0 The baseline's OOF numbers", "", OOF_SENTENCE, "", base_oof_table(res), ""]
    else:
        L += [f"**Base `{base}` has no complete OOF seed: no decision.**", ""]
    L += [counts_note(res), ""]
    for i, il in C.INITS.items():
        L += [f"### B.1 Pooled over the 64 sessions, {il} [K, K²]", "", pooled_table(res, i), ""]
    for i, il in C.INITS.items():
        L += [f"### B.2 Per-group pooled MSE, {il} [K²]", "", group_table(res, i), ""]
    for i, il in C.INITS.items():
        L += [f"### B.3 Startup windows (§36.1), {il} [K]", "", window_table(res, i), ""]
    for i, il in C.INITS.items():
        L += [f"### B.4 By start class, {il} [K, K²]", "", class_table(res, i, "oof"), ""]
    for i, il in C.INITS.items():
        L += [f"### B.5 Session spread (min (session) – max (session) of the per-session seed means), {il}", "",
              spread_table(res, i), ""]
    if res["decisions"]:
        for i, il in C.INITS.items():
            L += [f"### B.6 Decisions vs `{base}`, {il}: both readings", "", oof_decision_table(res, i), ""]
    for i, il in C.INITS.items():
        L += [f"### B.7 Per session, {il} (seed mean ± sd) [K, K²]", "", oof_session_table(res, i), ""]
    return L


# ----------------------------------------------------------------------------------------------
# verdicts and checks
# ----------------------------------------------------------------------------------------------
def verdict_section(d: Mapping[str, Any] | None, o: Mapping[str, Any] | None) -> list[str]:
    rows = []
    for scoring, res in (("fold D", d), ("OOF", o)):
        if not res or not res["decisions"]:
            continue
        for v, dec in res["decisions"].items():
            na = len(res["arms"][v]["inits"]["oracle"]["seeds"])
            nb = len(res["arms"][res["base"]]["inits"]["oracle"]["seeds"])
            for i, il in C.INITS.items():
                cls = [dec[i][k]["class"] for k, _ in VERDICT_KEYS]
                gov = "larger-sd" if scoring == "fold D" else dec[i]["pooled_mse"]["governing"]
                wb = sum(dec[i][k]["class"] == P.BETTER for k in WINDOW_DECISION_KEYS)
                ww = sum(dec[i][k]["class"] == P.WORSE for k in WINDOW_DECISION_KEYS)
                rows.append([scoring, f"`{v}` vs `{res['base']}`", f"{na} / {nb}", il, gov] + cls +
                            [f"{wb} / {ww}"])
    L = ["## Verdicts", ""]
    if not rows:
        return L + ["No arm could be compared with its base yet (missing runs; see the notes).", ""]
    return L + ["Governing class per pooled metric (lower is better; bias is reported, not decided). Seeds = "
                "arm / base. Startup windows: better / worse counts over the 12 window values.", "",
                markdown_table(["scoring", "arm", "seeds", "init", "rule"] + [lab for _, lab in VERDICT_KEYS] +
                               ["windows b / w"], rows, align="l" * (len(VERDICT_KEYS) + 6)), ""]


def checks_section(d: Mapping[str, Any] | None, o: Mapping[str, Any] | None) -> list[str]:
    rows = []
    for scoring, res in (("fold D", d), ("OOF", o)):
        if not res:
            continue
        for v, a in res["arms"].items():
            st = max((r["stored_max_abs_diff"] for r in a["runs"].values()), default=math.nan)
            lb = max((r["label_max_abs_diff"] for r in a["runs"].values()), default=math.nan)
            rows.append([scoring, f"`{v}`", str(len(a["runs"])), f"{st:.2e}", f"{lb:.2e}"])
    L = ["## Reproduction checks", ""]
    if not rows:
        return L + ["No run scored.", ""]
    return L + ["Per-session metrics recomputed from `preds.npz` and the cached labels vs the stored `per_profile.csv` "
                "pm rows (MSE, MAE, RMSE, bias, max |e|, max under, rbi), and the cached label vs the stored y.", "",
                markdown_table(["scoring", "model", "folders", "recomputed vs stored, max \\|Δ\\|",
                                "cache vs stored y, max \\|Δ\\| [K]"], rows), ""]


def print_summary(name: str, res: Mapping[str, Any] | None) -> None:
    if res is None:
        return
    if not res["arms"]:
        log(f"{name}: no complete run")
        return
    for v, a in res["arms"].items():
        for i in C.INITS:
            m = a["inits"][i]
            p = m["pooled"]
            log(f"{name} {v} {i} (s{','.join(map(str, m['seeds']))}): pooled MSE {fms(p['pooled_mse'])} K², "
                f"MAE {fms(p['pooled_mae'])} K, RMSE {fms(p['pooled_rmse'])} K, max |e| {fms(p['linf_max'], 2)} K "
                f"(session {m['spread']['linf']['pid_max']}), rbi max {fms(p['rbi_max'], 2)} / median "
                f"{fms(p['rbi_median'], 2)} K, {len(m['sessions'])} sessions")
            if "groups" in m:
                log(f"    per-group pooled MSE: {', '.join(fms(g['pooled_mse']) for g in m['groups'])}")
    for v, dec in res["decisions"].items():
        for i in C.INITS:
            c = dec[i]["pooled_mse"]
            log(f"{name} {v} vs {res['base']} {i}: pooled MSE {c['class']}"
                + (f" (larger-sd {c['larger_sd']['class']}, 4-of-5 {c['four_of_five']['class']}, governing "
                   f"{c['governing']})" if "governing" in c else f" (Δ {fsigned(c['diff'])}, thr {fmt(c['threshold'])})"))


# ----------------------------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", type=Path, nargs="+", default=[RUNS_DIR],
                    help="one or more runs roots, searched in order per run set (default reports/runs)")
    ap.add_argument("--arms", nargs="*", default=list(C.CANDIDATES),
                    help="candidate variants (the bases v3d-v1 / v3d are always scored)")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--base-seeds", nargs="*", type=int, default=None,
                    help="OOF only: the base's seeds when they differ from --seeds (plan §36.20: base 1 2 3, arms 0 1 2); "
                         "default = --seeds")
    ap.add_argument("--which", choices=("D", "oof", "both"), default="both")
    ap.add_argument("--out-md", type=Path, default=OUT_MD)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    args = ap.parse_args(argv)
    t_start = time.perf_counter()
    root = [Path(r) for r in args.runs_root]
    arms = [a for a in args.arms if a not in (C.D_BASE, C.OOF_BASE)]
    labels, classes = load_labels_classes()
    notes: list[str] = []
    res_d = res_o = None
    if args.which in ("D", "both"):
        res_d = C.collect_d(root, arms, args.seeds, labels, classes, notes)
    if args.which in ("oof", "both"):
        folds, cv = load_splits(resolve(load_config()["paths"]["processed_dir"]) / "splits.json")
        res_o = C.collect_oof(root, arms, args.seeds, labels, classes, cv["C"], folds["C"].pool, notes,
                              base_seeds=args.base_seeds)
    for n in notes:
        log(f"note: {n}")

    stamp = time.strftime("%Y-%m-%d %H:%M %Z")
    def rel(r: Path) -> str:
        try:
            return str(r.resolve().relative_to(REPO_ROOT))
        except ValueError:
            return str(r)

    runs_root_txt = ", ".join(rel(r) for r in root)
    base_seeds_txt = ("" if args.base_seeds is None else
                      f" (OOF base `{C.OOF_BASE}` with seeds {', '.join(map(str, args.base_seeds))}, plan §36.20)")
    md = ["# Step 15 confirmation tables: fold D (§36.9) and the out-of-fold estimate (§36.10)", "",
          f"Generated {stamp} by `scripts/15_confirm_collect.py` (definitions in `src/thermal/eval/confirm.py`); "
          f"runs root(s) `{runs_root_txt}`; arms {', '.join(f'`{a}`' for a in arms)}; seeds "
          f"{', '.join(map(str, args.seeds))}{base_seeds_txt}. Rotor (pm) only, e = ŷ − y in K; rbi = robust L∞ after the 20-min "
          "burn-in (`linf_robust_after_burn_in`); max |e| raw = `linf`; max under = max(y − ŷ). Inits: lsq oracle "
          "(`oracle` folder, track T2) and cold (`cold` folder, track T1). Lower is better on every error value.", ""]
    if notes:
        md += ["**Notes (skipped run sets):**", ""] + [f"* {n}" for n in notes] + [""]
    md += section_d(res_d) + section_oof(res_o) + verdict_section(res_d, res_o) + checks_section(res_d, res_o)
    md += [f"Runtime {time.perf_counter() - t_start:.0f} s.", ""]
    args.out_md.write_text("\n".join(md), encoding="utf-8")

    doc = {"generated": stamp, "command": " ".join(sys.argv), "runs_root": runs_root_txt,
           "settings": {"arms": arms, "seeds": list(args.seeds),
                        "base_seeds": None if args.base_seeds is None else list(args.base_seeds),
                        "which": args.which, "inits": C.INITS,
                        "d_base": C.D_BASE, "oof_base": C.OOF_BASE, "d_test": list(C.D_TEST),
                        "historical_test": {k: list(v) for k, v in C.HISTORICAL_TEST.items()},
                        "windows_min": {w: [C.WINDOWS_MIN[w][0], None if math.isinf(C.WINDOWS_MIN[w][1])
                                            else C.WINDOWS_MIN[w][1]] for w in C.WINDOWS},
                        "burn_in_s": C.BURN_IN_S, "ts_s": C.TS_S, "decision_keys": list(C.DECISION_KEYS),
                        "need_groups": C.NEED_GROUPS, "oof_sentence": OOF_SENTENCE},
           "notes": notes, "D": res_d, "oof": res_o}
    args.out_json.write_text(json.dumps(_jsonable(doc), indent=1) + "\n", encoding="utf-8")
    print_summary("fold D", res_d)
    print_summary("OOF", res_o)
    log(f"wrote {args.out_md} and {args.out_json} ({time.perf_counter() - t_start:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
