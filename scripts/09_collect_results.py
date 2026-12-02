"""Step 9a tables: cross-fold headline numbers, ensembles, re-validation, offset transfer (the specification step 9, §23, §25).

Reads the run folders of ``scripts/09_run_matrix.sh`` (folds A'/B'), the step-3/4b fold-C runs, the ensemble results of
``scripts/09_ensemble.py`` (``reports/step9a_ensemble.json``) and the fold-C conformal offsets of step 5b
(``reports/step5b_q.json``); writes ``reports/step9a_tables.md`` / ``.json`` and ``reports/figures/step9a/``.

    python -I scripts/09_ensemble.py && python -I scripts/09_collect_results.py && python -I scripts/09_compare_sota.py

Definitions (all pm unless "4-target"; errors e = yhat - y in K): oracle = lsq rule, oracle-pm = pm rule, cold =
states at T_b(0); pooled MSE = sample-weighted over the concatenated test profiles; L-inf max = max over test profiles;
robust >20 min = |yhat - med5(y)| after the 20-min burn-in with label-spike steps masked; shares = mean over profiles of
the share of |e| above 2.5 / 5 K (whole profile, and after the burn-in); 4-target = pooled MSE over the four targets and
L-inf max over targets [mean over targets]; seeds = mean ± std (ddof 0) over the seeds; ens3 = mean of the 3 seeds'
outputs; ens2 = mean ± std over the three 2-of-3 ensembles.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from thermal.data.load import COLUMNS, REPO_ROOT, load_profiles
from thermal.eval import ensemble as ens
from thermal.eval.conformal import aggregate_upper, score_mask, upper_metrics
from thermal.eval.metrics import start_class
from thermal.eval.report import fmt, markdown_table
from thermal.train.logging import _jsonable, run_complete, run_status

RUNS = REPO_ROOT / "reports" / "runs"
FIG = REPO_ROOT / "reports" / "figures" / "step9a"
FOLDS = ("C", "A_prime", "B_prime")
CROSS = ("A_prime", "B_prime")
LABEL = {"C": "C", "A_prime": "A'", "B_prime": "B'"}
TESTS = {"C": (16, 20, 48, 53, 60), "A_prime": (60, 62, 74), "B_prime": (65, 72)}
VALS = {"C": (71,), "A_prime": (58, 65, 72), "B_prime": (58,)}
INITS = ("oracle", "oracle-run", "oracle-run-steady", "oracle-pm", "cold")
INIT_LABEL = {"oracle": "oracle (lsq)", "oracle-run": "oracle (running start, s = P(0))",
              "oracle-run-steady": "oracle (running start, all states steady)", "oracle-pm": "oracle (pm rule)",
              "cold": "cold"}
TS = 0.5
_COL = {c: i for i, c in enumerate(COLUMNS)}

#: (fold, arm) -> run-name template ({init}, {seed}); fold C V1 = the step-3 v3-dense runs, dro / strong = step 4b.
ARMS: dict[tuple[str, str], str] = {("C", "v1"): "sfan__v3-dense__C__{init}__dg-slew1__s{seed}",
                                    ("C", "dro"): "sfan__v3d-dro__C__{init}__dg-slew1__s{seed}",
                                    ("C", "strong"): "sfan__v3d-strong__C__{init}__dg-slew1__s{seed}"}
for _f in CROSS:
    ARMS.update({(_f, "v1"): f"sfan__v3d-v1__{_f}__{{init}}__dg-slew1__s{{seed}}",
                 (_f, "gdro"): f"sfan__v3d-gdro__{_f}__{{init}}__dg-slew1__s{{seed}}",
                 (_f, "strong"): f"sfan__v3d-strong__{_f}__{{init}}__dg-slew1__s{{seed}}",
                 (_f, "trainval"): f"sfan__v3d-v1-trainval__{_f}__{{init}}__dg-slew1__s{{seed}}"})
ARM_LABEL = {"v1": "V1", "gdro": "V1 + group-DRO, global norm. (η 0.25 / K)", "dro": "V1 + group-DRO, batch norm. (step 4b)",
             "strong": "V1 strong (λ2 0.5, top-1 %)", "trainval": "V1, train + val (published practice)"}
MARGIN_RUN = "sfan__v3d-v1-q95__{fold}__oracle__dg-slew1__s{seed}"
SEEDS = (0, 1, 2)


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def run_dir(fold: str, arm: str, init: str, seed: int) -> Path:
    return RUNS / ARMS[(fold, arm)].format(init=init, seed=seed)


def is_done(fold: str, arm: str, seed: int) -> bool:
    return run_complete(run_dir(fold, arm, "oracle", seed), warn=True)


def done_seeds(fold: str, arm: str) -> list[int]:
    return [s for s in SEEDS if is_done(fold, arm, s)]


def metrics_of(fold: str, arm: str, init: str, seed: int) -> dict[str, Any]:
    return json.loads((run_dir(fold, arm, init, seed) / "metrics.json").read_text(encoding="utf-8"))


def row_of(fold: str, arm: str, init: str, seed: int, split: str = "test") -> dict[str, float]:
    return ens.headline_row(metrics_of(fold, arm, init, seed)["splits"], split)


def _nan(x: Any) -> Any:
    return math.nan if x is None else x


def p2(v: Any, nd: int = 2) -> str:
    """fmt of a value or a (mean, std) pair; JSON nulls (NaN) -> '-'."""
    if v is None:
        return "-"
    if isinstance(v, (list, tuple)):
        v = tuple(float(_nan(x)) for x in v)
    return fmt(v, nd)


def pct(v: Any, nd: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, (tuple, list)):
        return fmt((100.0 * float(_nan(v[0])), 100.0 * float(_nan(v[1]))), nd)
    return fmt(100.0 * float(v), nd)


def provenance(fold: str, arm: str, seed: int) -> str:
    """sha1 (10 chars) of sfan_runner.py at the job start (runner stdout.txt), '-' if unknown."""
    f = run_dir(fold, arm, "oracle", seed) / "stdout.txt"
    if not f.exists():
        return "-"
    m = re.search(r"#\s+([0-9a-f]{40})\s+src/thermal/train/sfan_runner.py", f.read_text(errors="ignore"))
    return m.group(1)[:10] if m else "-"


def start_info() -> dict[int, dict[str, Any]]:
    prof = load_profiles()
    out = {}
    for f in FOLDS:
        for p in TESTS[f] + VALS[f]:
            a = prof[p]
            pm0, tc0, ta0 = (float(a[0, _COL[c]]) for c in ("pm", "coolant", "ambient"))
            out[p] = {"class": start_class(pm0, tc0, ta0), "pm0_minus_tc0": pm0 - tc0, "pm0_minus_ta0": pm0 - ta0,
                      "hours": a.shape[0] * TS / 3600.0, "pm_max": float(a[:, _COL["pm"]].max())}
    return out


def train_terms_dro(path: Path, last: int = 50) -> dict[str, float] | None:
    """Mean over the last ``last`` epochs of the logged group-DRO weight range (train_terms.csv)."""
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "dro/q_max" not in rows[0]:
        return None
    rows = rows[-last:]
    return {"q_max": float(np.mean([float(r["dro/q_max"]) for r in rows])),
            "q_min": float(np.mean([float(r["dro/q_min"]) for r in rows])), "epochs": f"last {len(rows)}"}


# ----------------------------------------------------------------------------------------------
# §0 runs
# ----------------------------------------------------------------------------------------------
def runs_section(res: dict[str, Any]) -> list[str]:
    rows, js = [], []
    for (fold, arm) in ARMS:
        if fold == "C" and arm != "v1":
            continue
        for s in SEEDS:
            d = run_dir(fold, arm, "oracle", s)
            if not (d / "metrics.json").exists():
                if fold != "C" and not (arm in ("gdro", "strong") and s == 2) and not (arm == "trainval" and s > 0):
                    rows.append([LABEL[fold], ARM_LABEL[arm], f"s{s}", "not finished", "", "", "", "", "", ""])
                    js.append({"fold": fold, "arm": arm, "seed": s, "status": "missing"})
                continue
            m = json.loads((d / "metrics.json").read_text())
            st = run_status(d)                       # a failed run is never reported as done
            if st == "failed":
                run_complete(d, warn=True)
            r = {"fold": fold, "arm": arm, "seed": s, "status": {"done": "done", "failed": "failed"}.get(st, "partial"),
                 "best_epoch": m.get("best_epoch"), "epochs_run": m.get("epochs_run"),
                 "stopped_early": m.get("stopped_early"), "train_min": (m.get("train_time_s") or math.nan) / 60.0,
                 "s_per_epoch": m.get("epoch_time_s_median"), "best_val_score": m.get("best_val_score"),
                 "weights": m.get("weights"), "sfan_runner_sha1": provenance(fold, arm, s)}
            js.append(r)
            note = " (in-sample: val ⊂ train)" if arm == "trainval" else ""
            rows.append([LABEL[fold], ARM_LABEL[arm], f"s{s}", str(r["best_epoch"]), str(r["epochs_run"]),
                         "yes" if r["stopped_early"] else "no", f"{r['train_min']:.0f}",
                         f"{r['s_per_epoch']:.2f}" if r["s_per_epoch"] else "-",
                         f"{r['best_val_score']:.2f}{note}" if r["best_val_score"] is not None else "-",
                         r["sfan_runner_sha1"]])
    res["runs"] = js
    return ["## 0. Runs", "",
            "Fold-C V1 runs = the step-3 `v3-dense` runs (same model config / loss / schedule). Early stopping: score = "
            "mean_p + 0.5 max_p of the cold-init robust L∞ after the 20-min burn-in over the fold's validation set "
            "(C {71}, A' {58, 65, 72}, B' {58}); every 5 epochs, ≥ 100 epochs, patience 20 evaluations; best EMA weights. "
            "`trainval` = train + val profiles, fixed 800 epochs, final EMA weights (its validation score is in-sample).", "",
            markdown_table(["fold", "arm", "seed", "best epoch", "epochs", "stopped early", "train [min]", "s / epoch",
                            "best val score [K]", "sfan_runner sha1"], rows), ""]


# ----------------------------------------------------------------------------------------------
# §1-4 headline, start classes, per profile, ensembles (from step9a_ensemble.json)
# ----------------------------------------------------------------------------------------------
HEAD_COLS: tuple[tuple[str, str, str], ...] = (
    ("pooled MSE [K²]", "pooled_mse", "n"), ("MAE [K]", "mae", "n"), ("L∞ max", "linf_max", "n"),
    ("robust >20 min max", "rbi_max", "n"), ("% >2.5 K (all / >20 min)", "gt2p5|gt2p5_bi", "p"),
    ("% >5 K (all / >20 min)", "gt5|gt5_bi", "p"), ("max under", "under_max", "n"),
    ("4-target pooled MSE", "t4_pooled_mse", "n"), ("4-target L∞ max [mean]", "t4_linf_max|t4_linf_mean", "b"),
)
DEC_COLS: tuple[tuple[str, str, str], ...] = (
    ("pm pooled MSE [K²]", "pooled_mse", "n"), ("pm L∞ max", "linf_max", "n"), ("pm robust >20 min max", "rbi_max", "n"),
    ("4-target pooled MSE", "t4_pooled_mse", "n"), ("4-target L∞ max [mean]", "t4_linf_max|t4_linf_mean", "b"),
)


def cell(row: Mapping[str, Any], key: str, kind: str) -> str:
    def get(k: str):
        v = row.get(k, math.nan)
        return tuple(v) if isinstance(v, list) else v

    if kind == "p":
        a, b = key.split("|")
        return f"{pct(get(a))} / {pct(get(b))}"
    if kind == "b":
        a, b = key.split("|")
        return f"{p2(get(a))} [{p2(get(b))}]"
    return p2(get(key))


def headline_rows(fe: Mapping[str, Any], split: str, cols) -> list[list[str]]:
    rows = []
    for init in INITS:
        if init not in fe["inits"]:
            continue
        r = fe["inits"][init]
        n = len(fe["members"])
        e3 = r["ensembles"].get("m" + "".join(str(s) for s in fe["members"]), {})
        for label, row in ((f"seeds (n = {n})", r["seed_mean_std"].get(split, {})),
                           (f"ensemble {n}-of-{n}", e3.get(split, {})),
                           ("ensembles 2-of-3 (mean ± std of 3)", r.get("ens2_mean_std", {}).get(split, {}))):
            if not row:
                continue
            rows.append([INIT_LABEL[init], label] + [cell(row, k, kind) for _, k, kind in cols])
    return rows


def headline_section(ensj: Mapping[str, Any], res: dict[str, Any]) -> list[str]:
    out = ["## 1. Headline per fold (pm and 4-target; test profiles)", "",
           "Test sets: C = G {16, 20, 48, 53, 60}; A' = {60, 62, 74}; B' = {65, 72}. Seeds = mean ± std over the 3 V1 "
           "seeds; ensemble = mean output of the 3 seeds (each with its own state). The pm rule fits only the rotor "
           "state at t = 0 (the stator states start cold), so its 4-target columns are not an oracle result; use the lsq "
           "rows for 4-target comparisons.", ""]
    res["headline"] = {}
    for fold in FOLDS:
        if fold not in ensj:
            out += [f"### Fold {LABEL[fold]}: no finished runs", ""]
            continue
        fe = ensj[fold]
        out += [f"### Fold {LABEL[fold]} (2 Hz)", "",
                markdown_table(["init", "model"] + [c[0] for c in HEAD_COLS], headline_rows(fe, "test", HEAD_COLS)), ""]
        res["headline"][fold] = {init: {"seeds": fe["inits"][init]["seed_mean_std"],
                                        "ens3": {k: v for k, v in fe["inits"][init]["ensembles"].get(
                                            "m" + "".join(str(s) for s in fe["members"]), {}).items() if k.startswith("test")},
                                        "ens2": fe["inits"][init].get("ens2_mean_std")}
                                 for init in INITS if init in fe["inits"]}
        if fold == "B_prime":
            out += ["### Fold B' at 0.25 Hz (8-sample block means of y and ŷ; the pfNDM / complexNDM rate)", "",
                    markdown_table(["init", "model"] + [c[0] for c in DEC_COLS],
                                   headline_rows(fe, "test@0.25Hz", DEC_COLS)), ""]
    return out


def start_class_section(ensj: Mapping[str, Any], info: Mapping[int, Mapping[str, Any]], res: dict[str, Any]) -> list[str]:
    rows = []
    for f in FOLDS:
        for p in TESTS[f]:
            i = info[p]
            rows.append([LABEL[f], "test", str(p), i["class"], f"{i['pm0_minus_tc0']:+.1f}", f"{i['pm0_minus_ta0']:+.1f}",
                         f"{i['hours']:.2f}", f"{i['pm_max']:.1f}"])
        for p in VALS[f]:
            i = info[p]
            rows.append([LABEL[f], "val", str(p), i["class"], f"{i['pm0_minus_tc0']:+.1f}", f"{i['pm0_minus_ta0']:+.1f}",
                         f"{i['hours']:.2f}", f"{i['pm_max']:.1f}"])
    out = ["## 2. Start classes and per-class errors", "",
           "Class rule (`metrics.start_class`, 5 K): warm = pm(0) > 5 K above coolant(0) and ambient(0); hot-coolant = "
           "coolant(0) > 5 K above pm(0); near-coolant = rest.", "",
           markdown_table(["fold", "split", "profile", "start class", "pm(0) − T_c(0) [K]", "pm(0) − T_a(0) [K]", "hours",
                           "pm max [°C]"], rows), "",
           "**No hot-coolant start exists in any test or validation set of C, A' or B'** (the 11 hot-coolant sessions of "
           "the dataset are all training profiles); the only warm test starts are 48, 53 (C) and 72 (B', +6.4 K).", ""]
    res["start_classes"] = {str(p): v for p, v in info.items()}
    crow = []
    for fold in FOLDS:
        if fold not in ensj:
            continue
        fe = ensj[fold]
        for init in [i for i in INITS if i in fe["inits"]]:
            r = fe["inits"][init]
            e3 = r["ensembles"].get("m" + "".join(str(s) for s in fe["members"]), {}).get("test", {})
            sm = r["seed_mean_std"]["test"]
            for label, row in (("seeds", sm), ("ensemble", e3)):
                crow.append([LABEL[fold], INIT_LABEL[init], label, p2(row.get("near_coolant_linf")),
                             p2(row.get("near_coolant_rbi")), p2(row.get("warm_linf")), p2(row.get("warm_rbi")), "–"])
    out += ["pm L∞ per start class (max over the class's test profiles; robust = after the 20-min burn-in):", "",
            markdown_table(["fold", "init", "model", "near-coolant L∞", "near-coolant robust >20 min", "warm L∞",
                            "warm robust >20 min", "hot-coolant"], crow), ""]
    return out


def per_profile_section(ensj: Mapping[str, Any], res: dict[str, Any]) -> list[str]:
    out = ["## 3. Per-profile pm errors (test; seeds mean ± std, ensemble)", ""]
    res["per_profile"] = {}
    for metric, mlabel in (("linf", "raw L∞"), ("linf_robust_after_burn_in", "robust L∞ after 20 min"), ("mse", "MSE")):
        for fold in FOLDS:
            if fold not in ensj:
                continue
            fe = ensj[fold]
            pids = list(TESTS[fold])
            rows = []
            for init in [i for i in INITS if i in fe["inits"]]:
                r = fe["inits"][init]
                sp = r["seed_per_profile"]
                vals = {p: [sp[str(s)][metric][str(p)] for s in fe["members"]] for p in pids}
                e3 = r["ensembles"]["m" + "".join(str(s) for s in fe["members"])]["per_profile"][metric]
                rows.append([INIT_LABEL[init], "seeds"] + [fmt((float(np.mean(vals[p])), float(np.std(vals[p]))))
                                                           for p in pids])
                rows.append([INIT_LABEL[init], "ensemble"] + [p2(float(e3[str(p)])) for p in pids])
                res["per_profile"].setdefault(fold, {}).setdefault(init, {})[metric] = {
                    "seeds": {str(p): vals[p] for p in pids}, "ens3": {str(p): float(e3[str(p)]) for p in pids}}
            out += [f"**Fold {LABEL[fold]}, pm {mlabel}**", "",
                    markdown_table(["init", "model"] + [str(p) for p in pids], rows), ""]
    return out


def ensemble_section(ensj: Mapping[str, Any], res: dict[str, Any]) -> list[str]:
    rows = []
    trend = {}
    for fold in FOLDS:
        if fold not in ensj:
            continue
        fe = ensj[fold]
        for init in [i for i in ("oracle", "oracle-run-steady", "cold") if i in fe["inits"]]:
            r = fe["inits"][init]
            sm = r["seed_mean_std"]["test"]
            e2 = r["ens2_mean_std"]["test"]
            e3 = r["ensembles"]["m" + "".join(str(s) for s in fe["members"])]["test"]
            for k, key in (("pooled MSE", "pooled_mse"), ("L∞ max", "linf_max"), ("robust >20 min max", "rbi_max"),
                           ("4-target pooled MSE", "t4_pooled_mse"), ("4-target L∞ max", "t4_linf_max")):
                rows.append([LABEL[fold], INIT_LABEL[init], k, p2(tuple(sm[key])), p2(tuple(e2[key])), p2(e3[key]),
                             f"{100.0 * (e3[key] / sm[key][0] - 1.0):+.0f} %"])
                trend.setdefault(fold, {}).setdefault(init, {})[key] = {"1": sm[key], "2": e2[key], "3": e3[key]}
    if "C" in ensj:
        cost = ensj["C"]["mcu_cost"]
    else:
        cost = {str(m): ens.mcu_cost(m) for m in (1, 2, 3)}
    res["ensemble_trend"] = trend
    res["ensemble_cost"] = cost
    c3 = cost["3"]
    return ["## 4. Ensembles: 1 vs 2 vs 3 members (pm unless 4-target)", "",
            markdown_table(["fold", "init", "metric", "1 model (seeds)", "2-of-3 (mean ± std)", "3-of-3", "3-of-3 vs seed mean"],
                           rows), "",
            f"MCU cost of the 3-member ensemble: {c3['params']:,} parameters (3 × 1,355), {c3['state_values']} state values "
            f"(3 × 73, fp64 update), ≈ {c3['macs_per_step_approx']:,} MACs per 0.5-s step (3 × ≈ 3 k) — < 1.5 ms per step "
            "on the M55 at the step-7b fp32 cell timing (0.39 ms per cell); no new state, outputs averaged.", ""]


def worst_events_section(ensj: Mapping[str, Any], res: dict[str, Any]) -> list[str]:
    """Where the worst pm test error occurs: raw L-inf and robust L-inf after the burn-in (profile, time, signed e)."""
    from thermal.eval.metrics import compute_spike_mask, median5

    b = int(round(1200.0 / TS))
    rows, js = [], []
    for fold in FOLDS:
        if fold not in ensj:
            continue
        fe = ensj[fold]
        key3 = "m" + "".join(str(s) for s in fe["members"])
        for init in INITS:
            srcs = [(f"s{s}", run_dir(fold, "v1", init, s)) for s in fe["members"]]
            srcs.append(("ensemble", RUNS / f"ens__{fe['arm']}-{key3}__{fold}__{init}__dg-slew1"))
            for lab, d in srcs:
                if not (d / "preds.npz").exists():
                    continue
                pr = ens.load_preds(d)["test"]
                best_raw, best_rob = (-1.0, None, 0, 0.0), (-1.0, None, 0, 0.0)
                for p, a in pr.items():
                    y, yh = a["y"][:, 0], a["yhat"][:, 0]
                    e = yh - y
                    i = int(np.argmax(np.abs(e)))
                    if abs(e[i]) > best_raw[0]:
                        best_raw = (abs(e[i]), p, i, float(e[i]))
                    er = yh - median5(y)
                    er[compute_spike_mask(y)] = 0.0
                    er[:b] = 0.0
                    j = int(np.argmax(np.abs(er)))
                    if abs(er[j]) > best_rob[0]:
                        best_rob = (abs(er[j]), p, j, float(er[j]))
                ev = {"fold": fold, "init": init, "model": lab,
                      "raw": {"profile": best_raw[1], "t_h": best_raw[2] * TS / 3600.0, "e_k": best_raw[3]},
                      "robust_after_burn_in": {"profile": best_rob[1], "t_h": best_rob[2] * TS / 3600.0, "e_k": best_rob[3]}}
                js.append(ev)
                rows.append([LABEL[fold], INIT_LABEL[init], lab,
                             f"{best_raw[1]} @ {ev['raw']['t_h']:.2f} h: {best_raw[3]:+.2f}",
                             f"{best_rob[1]} @ {ev['robust_after_burn_in']['t_h']:.2f} h: {best_rob[3]:+.2f}"])
    res["worst_events"] = js
    return ["## 4b. Where the worst pm test error occurs (e = ŷ − y; robust = vs med5(y), spikes masked, after 20 min)", "",
            markdown_table(["fold", "init", "model", "raw L∞: profile @ time: e [K]", "robust >20 min: profile @ time: e [K]"],
                           rows), ""]


#: Post-hoc label-event sensitivity (found by inspecting the worst A' event; never the headline): profile 74 at
#: t = 3.02 h, constant load (3891 rpm, 220 A): the pm label falls 6 K within ~10 s (80.7 -> 74.6 degC) and recovers
#: within ~60 s while stator winding (117.6 degC) and coolant stay flat -- implausible for the rotor (minutes-scale
#: time constants), i.e. most likely a telemetry artefact; every step is < 2 K, so the spike rule does not mask it.
#: Window = samples [start, stop) of the profile (-30 s ... +60 s around the dip minimum).
LABEL_EVENTS: dict[int, tuple[int, int]] = {74: (21682, 21862)}


def label_event_section(ensj: Mapping[str, Any], res: dict[str, Any]) -> list[str]:
    """pm L-inf max over the test profiles with the LABEL_EVENTS windows masked (labelled sensitivity)."""
    from thermal.eval.metrics import compute_spike_mask, median5

    b = int(round(1200.0 / TS))
    rows, js = [], []
    for fold in FOLDS:
        if fold not in ensj or not any(p in TESTS[fold] for p in LABEL_EVENTS):
            continue
        fe = ensj[fold]
        key3 = "m" + "".join(str(s) for s in fe["members"])
        for init in ("oracle", "cold"):
            srcs = [(f"s{s}", run_dir(fold, "v1", init, s)) for s in fe["members"]]
            srcs.append(("ensemble", RUNS / f"ens__{fe['arm']}-{key3}__{fold}__{init}__dg-slew1"))
            vals: dict[str, dict[str, float]] = {}
            for lab, d in srcs:
                if not (d / "preds.npz").exists():
                    continue
                pr = ens.load_preds(d)["test"]
                raw, raw_m, rob_m = 0.0, 0.0, 0.0
                for p, a in pr.items():
                    y, yh = a["y"][:, 0], a["yhat"][:, 0]
                    e = np.abs(yh - y)
                    keep = np.ones_like(e, dtype=bool)
                    if p in LABEL_EVENTS:
                        keep[LABEL_EVENTS[p][0]:LABEL_EVENTS[p][1]] = False
                    er = np.abs(yh - median5(y))
                    er[compute_spike_mask(y) | ~keep] = 0.0
                    er[:b] = 0.0
                    raw, raw_m, rob_m = max(raw, e.max()), max(raw_m, e[keep].max()), max(rob_m, er.max())
                vals[lab] = {"linf": float(raw), "linf_masked": float(raw_m), "robust_bi_masked": float(rob_m)}
            seeds = [v for k, v in vals.items() if k != "ensemble"]
            if seeds:
                row = [LABEL[fold], INIT_LABEL[init]]
                for k in ("linf", "linf_masked", "robust_bi_masked"):
                    v = np.array([x[k] for x in seeds])
                    row.append(f"{v.mean():.2f} ± {v.std():.2f}" + (f" / {vals['ensemble'][k]:.2f}" if "ensemble" in vals else ""))
                rows.append(row)
            js.append({"fold": fold, "init": init, "values": vals})
    res["label_event_sensitivity"] = {"events": {str(k): v for k, v in LABEL_EVENTS.items()}, "results": js}
    if not rows:
        return []
    return ["## 4c. Label-event sensitivity (post hoc, never the headline)", "",
            "Profile 74 at t = 3.02 h (A' test): at constant load (3891 rpm, 220 A) the pm label drops 6 K within ≈ 10 s "
            "and recovers within ≈ 60 s while stator winding and coolant stay flat — implausible for the rotor "
            "(minutes-scale time constants), most likely a telemetry artefact; each step is < 2 K, so the spike rule "
            "does not mask it. It owns the A' oracle L∞ of every seed. Columns: pm max over the test profiles, seeds "
            "mean ± std / ensemble; 'masked' = the window −30 s … +60 s around the dip removed.", "",
            markdown_table(["fold", "init", "raw L∞", "raw L∞, dip masked", "robust >20 min, dip masked"], rows), ""]


# ----------------------------------------------------------------------------------------------
# §5 re-validation (paired)
# ----------------------------------------------------------------------------------------------
REVAL_TEST: tuple[tuple[str, str, str, str], ...] = (
    ("oracle pooled MSE [K²]", "oracle", "test", "pooled_mse"),
    ("oracle L∞ max", "oracle", "test", "linf_max"),
    ("oracle robust >20 min max", "oracle", "test", "rbi_max"),
    ("oracle (pm rule) L∞ max", "oracle-pm", "test", "linf_max"),
    ("cold robust >20 min max", "cold", "test", "rbi_max"),
    ("cold pooled MSE", "cold", "test", "pooled_mse"),
    ("oracle 4-target pooled MSE", "oracle", "test", "t4_pooled_mse"),
    ("oracle 4-target L∞ max", "oracle", "test", "t4_linf_max"),
    ("0.25 Hz oracle 4-target pooled MSE", "oracle", "test@0.25Hz", "t4_pooled_mse"),
    ("0.25 Hz oracle 4-target L∞ max", "oracle", "test@0.25Hz", "t4_linf_max"),
)


def val_selectors(fold: str, arm: str, seed: int) -> dict[str, float]:
    """Non-test selectors: the early-stopping score (cold) and the val split robust L-inf (cold / oracle)."""
    mo, mc = metrics_of(fold, arm, "oracle", seed), metrics_of(fold, arm, "cold", seed)
    out = {"val_score": float(mo.get("best_val_score") or math.nan)}
    for tag, m in (("cold", mc), ("oracle", mo)):
        v = m["splits"].get("val", {}).get("pm", {}).get("metrics", {}).get("linf_robust_after_burn_in", {})
        out[f"val_{tag}_rbi_mean"] = float(v.get("mean", math.nan))
        out[f"val_{tag}_rbi_max"] = float(v.get("max", math.nan))
    vo = mo["splits"].get("val", {}).get("pm", {}).get("pooled", {})
    out["val_oracle_pooled_mse"] = float(vo.get("mse", math.nan))
    return out


VAL_KEYS: tuple[tuple[str, str], ...] = (
    ("val early-stopping score (cold) [K]", "val_score"), ("val cold robust >20 min mean", "val_cold_rbi_mean"),
    ("val oracle robust >20 min mean", "val_oracle_rbi_mean"), ("val oracle pooled MSE", "val_oracle_pooled_mse"),
)


def paired(fold: str, arm: str) -> dict[str, Any] | None:
    seeds = [s for s in done_seeds(fold, arm) if is_done(fold, "v1", s)]
    if not seeds:
        return None
    out: dict[str, Any] = {"seeds": seeds, "test": {}, "val": {}}
    for label, init, split, key in REVAL_TEST:
        try:
            a = [row_of(fold, arm, init, s, split)[key] for s in seeds]
            b = [row_of(fold, "v1", init, s, split)[key] for s in seeds]
        except (KeyError, FileNotFoundError):
            continue
        if not all(math.isfinite(x) for x in a + b):
            continue
        d = [x - y for x, y in zip(a, b)]
        out["test"][label] = {"v1": b, "arm": a, "delta": d, "mean_delta": float(np.mean(d)),
                              "n_better": int(sum(x < 0 for x in d))}
    for label, key in VAL_KEYS:
        a = [val_selectors(fold, arm, s)[key] for s in seeds]
        b = [val_selectors(fold, "v1", s)[key] for s in seeds]
        d = [x - y for x, y in zip(a, b)]
        out["val"][label] = {"v1": b, "arm": a, "delta": d, "mean_delta": float(np.mean(d)),
                             "n_better": int(sum(x < 0 for x in d))}
    return out


def reval_section(res: dict[str, Any]) -> list[str]:
    out = ["## 5. Re-validation of the step-4b candidates on A' and B' (paired seeds; plan §23)", "",
           "Δ = candidate − V1 for the same seed (negative = candidate better). **Selection uses the non-test rows only** "
           "(the fold's validation set: A' {58, 65, 72}, B' {58}; the §23 rule {58, 71} does not carry over because 71 is "
           "a training profile of A'/B'); the test rows are reported, not selected on. Fold C = step-4b runs (3 seeds, "
           "batch-normalised DRO) for reference.", ""]
    res["revalidation"] = {}
    for fold, arms in (("C", ("dro", "strong")), ("A_prime", ("gdro", "strong")), ("B_prime", ("gdro", "strong"))):
        for arm in arms:
            pr = paired(fold, arm)
            if pr is None:
                out += [f"*{LABEL[fold]} {ARM_LABEL[arm]}: not run / not finished.*", ""]
                continue
            res["revalidation"].setdefault(fold, {})[arm] = pr
            rows = []
            for part in ("val", "test"):
                for label, d in pr[part].items():
                    rows.append([part, label, " / ".join(f"{x:.2f}" for x in d["v1"]), " / ".join(f"{x:.2f}" for x in d["arm"]),
                                 " / ".join(f"{x:+.2f}" for x in d["delta"]), f"{d['mean_delta']:+.2f}",
                                 f"{d['n_better']}/{len(d['delta'])}"])
            out += [f"**Fold {LABEL[fold]}: {ARM_LABEL[arm]} vs V1, seeds {', '.join('s' + str(s) for s in pr['seeds'])}**",
                    "", markdown_table(["rows", "metric", "V1 per seed", "candidate per seed", "Δ per seed", "mean Δ",
                                        "seeds better"], rows), ""]
    # DRO weight ranges
    q = []
    for fold, arm in (("C", "dro"), ("A_prime", "gdro"), ("B_prime", "gdro")):
        for s in done_seeds(fold, arm):
            t = train_terms_dro(run_dir(fold, arm, "oracle", s) / "train_terms.csv")
            if t:
                q.append([LABEL[fold], ARM_LABEL[arm], f"s{s}", f"{t['q_min']:.2f}", f"{t['q_max']:.2f}", t["epochs"]])
                res.setdefault("dro_weights", []).append({"fold": fold, "arm": arm, "seed": s, **t})
    if q:
        out += ["Group-DRO weight range actually used (per-batch min / max of q, mean over the last 50 epochs; "
                "batch normalisation in step 4b vs the global normalisation of §23 item 3):", "",
                markdown_table(["fold", "arm", "seed", "q min", "q max", "epochs"], q), ""]
    return out


def implied_dro_weights(run: Path, eta: float = 0.25, frac: float = 0.02, lane: int = 8) -> dict[str, Any]:
    """DRO weights implied by a finished model on its clean training profiles (oracle init): S_p = mean of the top
    ``frac`` |e_pm| over the non-spike steps (the loss's statistic, without augmentation / EMA), then q normalised
    globally (exp(eta S) / mean) and within the fixed length-sorted lanes of 8 (|V| softmax, step 4b)."""
    import torch

    from thermal.data.features import physical_scaling_stats
    from thermal.data.packing import make_lanes
    from thermal.eval.metrics import compute_spike_mask
    from thermal.train.fold_data import load_fold_data
    from thermal.train.sfan_runner import _load_base, base_spec_of, predict_batch, prepare_with_sensors

    torch.set_num_threads(1)
    model, _, _ = _load_base(run)
    spec = base_spec_of(run)
    data = load_fold_data(spec.fold, spec.dg)
    stats = physical_scaling_stats()
    inputs = {p: prepare_with_sensors(data.raw[p], p, stats) for p in data.fold.train}
    S: dict[int, float] = {}
    lanes = make_lanes({p: i.length for p, i in inputs.items()}, lane)
    for ids in lanes:
        preds = predict_batch(model, [inputs[p] for p in ids], "oracle-lsq")
        for p, yh in zip(ids, preds):
            y = inputs[p].y[:, 0].astype(np.float64)
            e = np.abs(yh[:, 0] - y)[~compute_spike_mask(y)]
            k = max(1, int(math.ceil(frac * e.size)))
            S[p] = float(np.sort(e)[-k:].mean())
    sv = np.array([S[p] for p in sorted(S)])
    qg = np.exp(eta * sv) / np.exp(eta * sv).mean()
    qb = []
    for ids in lanes:
        z = np.exp(eta * np.array([S[p] for p in ids]))
        qb += list(len(ids) * z / z.sum())
    return {"run": run.name, "n_profiles": len(sv), "S_min_k": float(sv.min()), "S_max_k": float(sv.max()),
            "S_p10_k": float(np.percentile(sv, 10)), "S_p90_k": float(np.percentile(sv, 90)),
            "q_global_min": float(qg.min()), "q_global_max": float(qg.max()),
            "q_batch_min": float(min(qb)), "q_batch_max": float(max(qb)),
            "q_eta1_global_max_over_min": float(np.exp(1.0 * (sv.max() - sv.min())))}


def dro_section(res: dict[str, Any], implied: bool = True) -> list[str]:
    """The DRO weight ranges: logged during training and implied by the finished models (global vs batch norm)."""
    rows = []
    for fold, arm in (("C", "dro"), ("A_prime", "gdro"), ("B_prime", "gdro")):
        if not implied or not is_done(fold, arm, 0):
            continue
        r = implied_dro_weights(run_dir(fold, arm, "oracle", 0))
        res.setdefault("dro_implied", []).append({"fold": fold, "arm": arm, "seed": 0, **r})
        rows.append([LABEL[fold], ARM_LABEL[arm], "s0", f"{r['S_min_k']:.2f} … {r['S_max_k']:.2f}",
                     f"{r['q_global_min']:.2f} … {r['q_global_max']:.2f}", f"{r['q_batch_min']:.2f} … {r['q_batch_max']:.2f}",
                     f"{r['q_eta1_global_max_over_min']:.1f}"])
    if not rows:
        return []
    return ["Weights implied by the finished models (clean training profiles, oracle init; S_p = spike-masked top-2 % "
            "|e_pm|, the loss's statistic without augmentation / EMA): η = 0.25 / K normalised globally vs within the "
            "fixed length-sorted lanes of 8 (step 4b); last column = the max / min weight ratio a 4× larger η "
            "(1 / K) would give:", "",
            markdown_table(["fold", "arm", "seed", "S_p range [K]", "q global min … max", "q within lanes min … max",
                            "η = 1 / K: q max / q min"], rows), ""]


# ----------------------------------------------------------------------------------------------
# §6 offset transfer
# ----------------------------------------------------------------------------------------------
def fold_c_offsets() -> dict[str, Any]:
    """Fold-C offsets of step 5b (q95 head, session-max score) and the fold-C test-G reference numbers."""
    d = json.loads((REPO_ROOT / "reports" / "step5b_q.json").read_text())["q95"]["inits"]
    out: dict[str, Any] = {}
    for init in ("oracle", "cold"):
        for a in ("0.10", "0.05"):
            r = d[init]["modes"]["max"]["alphas"][a]
            out[(init, a)] = {"c": float(r["offset"]["c_conf"]), "c_free": float(r["offset_free"]["c_conf"]),
                              "ref": {v: r["over_seeds"][v] for v in ("calibrated", "free_calibrated")}}
    return out


def load_upper(path: Path) -> dict[str, dict[str, dict[int, dict[str, np.ndarray]]]]:
    out: dict = {}
    with np.load(path / "upper_preds.npz") as z:
        for key in z.files:
            parts = key.split("/")
            if parts[0] == "restart":
                continue
            tag, split, p, k = parts
            out.setdefault(tag, {}).setdefault(split, {}).setdefault(int(p[1:]), {})[k] = z[key].astype(np.float64)
    return out


def offset_rows(items: Sequence[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]], c: float, burn: float,
                classes: Mapping[int, str]) -> list[dict[str, Any]]:
    """upper_metrics rows of (seed, pid, y, yhat, yplus_raw) items with offset c and the score mask of §25."""
    rows = []
    for s, p, y, yh, yp in items:
        m = score_mask(y, TS, burn)
        rows.append({"seed": s, "profile_id": p, "start_class": classes[p], **upper_metrics(y, yp + c, yh, m, TS)})
    return rows


def summarise_upper(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    a = aggregate_upper(rows, by_class=False)
    return {"n_sessions": len(rows), "n_violated": int(sum(r["violated"] for r in rows)),
            "coverage": a["pooled"]["coverage"], "min_session_coverage": a["metrics"]["coverage"]["min"],
            "max_violation_k": a["pooled"]["max_violation_k"], "longest_violation_s": a["metrics"]["longest_violation_s"]["max"],
            "violation_duration_s": a["pooled"]["violation_duration_s"], "mean_margin_k": a["pooled"]["mean_margin_k"],
            "violated_sessions": sorted({(int(r["seed"]), int(r["profile_id"])) for r in rows if r["violated"]})}


def offset_section(info: Mapping[int, Mapping[str, Any]], res: dict[str, Any]) -> list[str]:
    offs = fold_c_offsets()
    classes = {p: v["class"] for p, v in info.items()}
    out = ["## 6. Offset transfer: fold-C conformal offsets on the A'/B' test sessions (plan §25; out-of-fold check)", "",
           "Offsets from the fold-C pool (step 5b, session-max score; not refitted): known state (oracle, every valid step) "
           f"ŷ⁺raw + {offs[('oracle', '0.10')]['c']:.2f} K / margin-free ŷ + {offs[('oracle', '0.10')]['c_free']:.2f} K; "
           f"unknown start (cold, after the 20-min burn-in) ŷ⁺raw + {offs[('cold', '0.10')]['c']:.2f} K / ŷ + "
           f"{offs[('cold', '0.10')]['c_free']:.2f} K (α = 0.10); α = 0.05: {offs[('oracle', '0.05')]['c']:.2f} / "
           f"{offs[('oracle', '0.05')]['c_free']:.2f} K and {offs[('cold', '0.05')]['c']:.2f} / {offs[('cold', '0.05')]['c_free']:.2f} K. "
           "ŷ⁺raw = ŷ + the V3 pinball margin head (q95) trained on each A'/B' base; label-spike steps masked. One session = "
           "one (seed, test profile) pair. This transfers a calibration across folds (different training sets, "
           "different models): an empirical check, not a coverage guarantee.", ""]
    rows: list[list[str]] = []
    jsr: dict[str, Any] = {}
    for fold in CROSS:
        seeds = done_seeds(fold, "v1")
        if not seeds:
            continue
        for init, burn in (("oracle", 0.0), ("cold", 1200.0)):
            for a in ("0.10", "0.05"):
                o = offs[(init, a)]
                free_items, head_items = [], []
                for s in seeds:
                    pr = ens.load_preds(run_dir(fold, "v1", init, s))["test"]
                    for p, d in pr.items():
                        free_items.append((s, p, d["y"][:, 0], d["yhat"][:, 0], d["yhat"][:, 0]))
                    mdir = RUNS / MARGIN_RUN.format(fold=fold, seed=s)
                    if run_complete(mdir, warn=True):
                        up = load_upper(mdir)[init]["test"]
                        for p, d in up.items():
                            head_items.append((s, p, d["y"], d["yhat"], d["yplus"]))
                # ensemble (margin-free, labelled sensitivity: the offset was calibrated for single models)
                ens_items = []
                if len(seeds) >= 2:
                    prs = [ens.load_preds(run_dir(fold, "v1", init, s))["test"] for s in seeds]
                    for p in prs[0]:
                        yh = np.mean([pp[p]["yhat"][:, 0] for pp in prs], axis=0)
                        ens_items.append((-1, p, prs[0][p]["y"][:, 0], yh, yh))
                variants = [("ŷ⁺raw + c (q95 head)", head_items, o["c"]), ("margin-free ŷ + c_free", free_items, o["c_free"]),
                            ("ensemble ŷ + c_free (sensitivity)", ens_items, o["c_free"])]
                for vname, items, c in variants:
                    if not items:
                        continue
                    rr = offset_rows(items, c, burn, classes)
                    for cls in (None, "near_coolant", "warm"):
                        sel = [r for r in rr if cls is None or r["start_class"] == cls]
                        if not sel:
                            continue
                        sm = summarise_upper(sel)
                        jsr.setdefault(fold, {}).setdefault(f"{init}@{a}", {}).setdefault(vname, {})[cls or "all"] = sm
                        if a == "0.05" and cls is not None:
                            continue
                        viol = ", ".join(f"{p}" + (f"/s{s}" if s >= 0 else "/ens") for s, p in sm["violated_sessions"]) or "–"
                        rows.append([LABEL[fold], f"{'known state' if init == 'oracle' else 'cold >20 min'}", a, vname,
                                     cls or "all", f"{c:.2f}", f"{100 * sm['coverage']:.2f} %",
                                     f"{100 * sm['min_session_coverage']:.1f} %", f"{sm['n_violated']}/{sm['n_sessions']}",
                                     f"{sm['max_violation_k']:.2f}", f"{sm['longest_violation_s'] / 60:.1f}",
                                     f"{sm['mean_margin_k']:.2f}", viol])
    # fold-C reference (step 5b)
    ref = []
    for init in ("oracle", "cold"):
        o = offs[(init, "0.10")]
        for v, lab in (("calibrated", "ŷ⁺raw + c (q95 head)"), ("free_calibrated", "margin-free ŷ + c_free")):
            r = o["ref"][v]
            ref.append(["C (in-fold, step 5b)", "known state" if init == "oracle" else "cold >20 min", "0.10", lab, "all",
                        f"{o['c'] if v == 'calibrated' else o['c_free']:.2f}", f"{100 * r['coverage']['mean']:.2f} %",
                        f"{100 * r['min_profile_coverage']:.1f} %", f"{r['n_profiles_violated_total']}/{r['n_profile_evaluations']}",
                        f"{r['max_violation_k']['mean']:.2f} (mean)", f"{r['longest_violation_s'] / 60:.1f}",
                        f"{r['mean_margin_k']['mean']:.2f}", "53 (cold)" if r["n_profiles_violated_total"] else "–"])
    res["offset_transfer"] = {"offsets": {f"{k[0]}@{k[1]}": {"c": v["c"], "c_free": v["c_free"]} for k, v in offs.items()},
                              "results": jsr}
    out += [markdown_table(["fold", "protocol", "α", "bound", "class", "offset [K]", "coverage", "min session cov.",
                            "sessions violated", "max violation [K]", "longest [min]", "mean margin [K]",
                            "violated (profile/seed)"], ref + rows), "",
            "α = 0.05 rows are shown for all classes only (per-class numbers in the JSON).", ""]
    return out


# ----------------------------------------------------------------------------------------------
# §8 statistical strength and metric conventions
# ----------------------------------------------------------------------------------------------
VARIANTS_RATE: dict[str, tuple[str, ...]] = {"C": ("2 Hz",), "A_prime": ("2 Hz",),
                                             "B_prime": ("2 Hz", "0.25 Hz block", "0.25 Hz stride")}


def _rate(x: np.ndarray, variant: str) -> np.ndarray:
    from thermal.eval.metrics import decimate_mean

    if variant == "0.25 Hz block":
        return decimate_mean(x, 8)
    if variant == "0.25 Hz stride":
        return ens.stride(x, 8)
    return x


def stats_section(res: dict[str, Any]) -> list[str]:
    """Seed 95 % CI (t, n = 3) and the session bootstrap (20,000 draws, + leave-one-profile-out) of the V1 headline
    numbers per fold, init rule, rate (B': 2 Hz, 0.25 Hz block means, 0.25 Hz every-8th sample) and target."""
    rows, js = [], {}
    for fold in FOLDS:
        seeds = done_seeds(fold, "v1")
        if len(seeds) < 2:
            continue
        for init in INITS:
            if not all((run_dir(fold, "v1", init, s) / "preds.npz").exists() for s in seeds):
                continue
            preds = {s: ens.load_preds(run_dir(fold, "v1", init, s))["test"] for s in seeds}
            for variant in VARIANTS_RATE[fold]:
                per_seed = {s: {p: ens.error_stats(_rate(a["y"], variant), _rate(a["yhat"], variant))
                                for p, a in preds[s].items()} for s in seeds}
                for tgt in ("pm", "t4"):
                    if tgt == "t4" and init == "oracle-pm":
                        continue                       # the pm rule leaves the stator states cold
                    ps = [{p: v[tgt] for p, v in per_seed[s].items()} for s in seeds]
                    agg = [ens.pooled(list(d.values())) for d in ps]
                    mse = ens.seed_ci([a["pooled_mse"] for a in agg])
                    ppm = ens.seed_ci([a["profile_mean_mse"] for a in agg])
                    lin = ens.seed_ci([a["linf"] for a in agg])
                    bs = ens.session_bootstrap(ens.seed_averaged(ps))
                    entry = {"pooled_mse": mse, "profile_mean_mse": ppm, "linf": lin, "bootstrap": bs,
                             "per_seed": agg}
                    js.setdefault(fold, {}).setdefault(init, {}).setdefault(variant, {})[tgt] = entry
                    loo_m = bs.get("loo_pooled_mse", [math.nan, math.nan])
                    loo_l = bs.get("loo_linf", [math.nan, math.nan])
                    rows.append([LABEL[fold], INIT_LABEL[init], variant, "pm" if tgt == "pm" else "4-target",
                                 f"{mse[0]:.3f} [{mse[1]:.3f}, {mse[2]:.3f}] {{{bs['pooled_mse'][0]:.3f}, "
                                 f"{bs['pooled_mse'][1]:.3f}}} ({loo_m[0]:.3f} … {loo_m[1]:.3f})",
                                 f"{ppm[0]:.3f}",
                                 f"{lin[0]:.2f} [{lin[1]:.2f}, {lin[2]:.2f}] {{{bs['linf'][0]:.2f}, {bs['linf'][1]:.2f}}} "
                                 f"({loo_l[0]:.2f} … {loo_l[1]:.2f})"])
    res["stats"] = js
    if not rows:
        return []
    return ["## 8. Statistical strength and metric conventions (V1, test; plan §26 item 4)", "",
            "Cells: seed mean [seed 95 % CI = mean ± t(0.975, 2) s / √3] {session bootstrap 95 %: test profiles drawn "
            "with replacement from the seed-averaged per-profile statistics, 20,000 draws} (leave-one-profile-out "
            "range). 'per-profile mean' = mean over test profiles of the per-profile MSE (the pooled MSE weights by "
            "length). B': 0.25 Hz block = non-overlapping 8-sample means of y and ŷ (the protocol-D rate), stride = every "
            "8th sample. With 2 test sessions (B') the bootstrap has 3 distinct resamples: its interval is essentially "
            "[one session, the other].", "",
            markdown_table(["fold", "init", "rate", "target", "pooled MSE [K²]", "per-profile-mean MSE",
                            "L∞ max [K]"], rows), ""]


# ----------------------------------------------------------------------------------------------
# §7 published practice
# ----------------------------------------------------------------------------------------------
def trainval_section(res: dict[str, Any]) -> list[str]:
    rows = []
    js: dict[str, Any] = {}
    for fold in CROSS:
        if not is_done(fold, "trainval", 0) or not is_done(fold, "v1", 0):
            continue
        for init in INITS:
            if not all((run_dir(fold, a, init, 0) / "metrics.json").exists() for a in ("trainval", "v1")):
                continue
            for split in ("test", "test@0.25Hz") if fold == "B_prime" else ("test",):
                a, b = row_of(fold, "trainval", init, 0, split), row_of(fold, "v1", init, 0, split)
                js.setdefault(fold, {}).setdefault(init, {})[split] = {"trainval": a, "v1": b}
                rows.append([LABEL[fold], INIT_LABEL[init], split] +
                            [f"{b[k]:.2f} → {a[k]:.2f}" for k in ("pooled_mse", "linf_max", "rbi_max", "t4_pooled_mse",
                                                                  "t4_linf_max")])
    res["trainval"] = js
    if not rows:
        return ["## 7. Published practice (train + val, fixed 800 epochs): not run / not finished", ""]
    return ["## 7. Published practice: train + val, fixed 800 epochs, final weights (seed 0; V1 seed 0 → train+val)", "",
            markdown_table(["fold", "init", "split", "pm pooled MSE", "pm L∞ max", "pm robust >20 min max",
                            "4-target pooled MSE", "4-target L∞ max"], rows), ""]


# ----------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------
def figures(ensj: Mapping[str, Any]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    files = []
    folds = [f for f in CROSS if f in ensj]
    if folds:
        fig, axes = plt.subplots(2, len(folds), figsize=(5.5 * len(folds), 7), squeeze=False)
        for j, fold in enumerate(folds):
            fe = ensj[fold]
            pids = list(TESTS[fold])
            for i, init in enumerate(("oracle", "cold")):
                ax = axes[i, j]
                r = fe["inits"][init]
                x = np.arange(len(pids))
                mem = fe["members"]
                for k, (metric, lab, col) in enumerate((("linf", "raw L∞", "#4c72b0"),
                                                         ("linf_robust_after_burn_in", "robust L∞ >20 min", "#dd8452"))):
                    v = np.array([[r["seed_per_profile"][str(s)][metric][str(p)] for p in pids] for s in mem])
                    e3 = np.array([r["ensembles"]["m" + "".join(str(s) for s in mem)]["per_profile"][metric][str(p)]
                                   for p in pids])
                    ax.bar(x + (k - 0.5) * 0.4 - 0.1, v.mean(0), 0.2, yerr=v.std(0), color=col, alpha=0.85,
                           label=f"{lab}, seeds" if (i, j) == (0, 0) else None, capsize=2)
                    ax.bar(x + (k - 0.5) * 0.4 + 0.1, e3, 0.2, color=col, alpha=0.45, hatch="//",
                           label=f"{lab}, ensemble" if (i, j) == (0, 0) else None)
                ax.set_xticks(x, [f"{p}\n({fe['start_class'][str(p)].replace('_coolant', '')})" for p in pids])
                ax.set_title(f"fold {LABEL[fold]}, pm, {INIT_LABEL[init]}", fontsize=9)
                ax.set_ylabel("K")
                ax.grid(axis="y", alpha=0.3)
        fig.legend(loc="upper center", ncol=4, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        f = FIG / "per_profile_linf_crossfold.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f.relative_to(REPO_ROOT)))
    # ensemble trend
    fl = [f for f in FOLDS if f in ensj]
    if fl:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        for fold in fl:
            fe = ensj[fold]
            r = fe["inits"]["oracle"]
            for ax, key, lab in zip(axes, ("pooled_mse", "linf_max", "rbi_max"),
                                    ("pm pooled MSE [K²]", "pm L∞ max [K]", "pm robust L∞ >20 min max [K]")):
                y = [r["seed_mean_std"]["test"][key][0], r["ens2_mean_std"]["test"][key][0],
                     r["ensembles"]["m" + "".join(str(s) for s in fe["members"])]["test"][key]]
                ax.plot([1, 2, 3], y, "o-", label=f"fold {LABEL[fold]}")
                ax.set_title(lab + ", oracle", fontsize=9)
                ax.set_xticks([1, 2, 3])
                ax.set_xlabel("ensemble members")
                ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        f = FIG / "ensemble_trend.png"
        fig.savefig(f, dpi=110)
        plt.close(fig)
        files.append(str(f.relative_to(REPO_ROOT)))
    return files


# ----------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ensemble-json", default=str(REPO_ROOT / "reports" / "step9a_ensemble.json"))
    ap.add_argument("--out", default=str(REPO_ROOT / "reports" / "step9a_tables"))
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-dro-implied", action="store_true", help="skip the implied DRO weights (loads 3 models)")
    args = ap.parse_args(argv)
    ensj = json.loads(Path(args.ensemble_json).read_text()) if Path(args.ensemble_json).exists() else {}
    info = start_info()
    res: dict[str, Any] = {}
    md = ["# Step 9a — cross-fold headline numbers, ensembles, re-validation, offset transfer: tables", "",
          "Generated by `scripts/09_collect_results.py` (+ `scripts/09_ensemble.py`). Definitions "
          + " ".join(__doc__.split("Definitions")[1].split()),
          ""]
    md += runs_section(res)
    md += headline_section(ensj, res)
    md += start_class_section(ensj, info, res)
    md += per_profile_section(ensj, res)
    md += ensemble_section(ensj, res)
    md += worst_events_section(ensj, res)
    md += label_event_section(ensj, res)
    md += reval_section(res)
    md += dro_section(res, not args.no_dro_implied)
    md += offset_section(info, res)
    md += stats_section(res)
    md += trainval_section(res)
    if not args.no_figures:
        files = figures(ensj)
        res["figures"] = files
        md += ["## 8. Figures", ""] + [f"* `{f}`" for f in files] + [""]
    out = Path(args.out)
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(_jsonable(res), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out.with_suffix('.md')} and .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
