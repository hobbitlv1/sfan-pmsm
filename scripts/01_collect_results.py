"""Step 1: comparison tables from ``reports/runs/`` -> ``reports/step1_tables.md``.

    python -I scripts/01_collect_results.py                  # all tables (needs the step-1 runs)
    python -I scripts/01_collect_results.py --no-alpha-path  # skip the (re-fitting) alpha-path analysis

Tables (pm unless stated; mean ± std over seeds where a group has several seeds; definitions of every
column in ``thermal.eval.report``): fold-C anchors, start classes, cost, per-profile L-inf, Hammerstein
vs Wiener, de-glitch on/off (incl. errors around the coolant/ambient glitch events), TNN on A'/B'
(B' also at 0.25 Hz), the published numbers within the same protocol, the ridge alpha path,
and the device timing benchmark.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from thermal.data.load import COLUMNS, REPO_ROOT, load_profiles
from thermal.eval.report import (
    CLASS_COLUMNS,
    COST_COLUMNS,
    DEFAULT_COLUMNS,
    Run,
    fmt,
    headline,
    load_runs,
    markdown_table,
    per_profile_table,
    seed_summary,
    summary_table,
)
from thermal.train.logging import RUNS_DIR, load_preds

MODEL_NAMES = {"ridge_foster": "Ridge Foster", "ewma_ols": "EWMA-OLS", "ewma_tcn": "EWMA-TCN", "tnn": "TNN"}
VARIANT_NAMES = {"hammerstein": "Hammerstein", "wiener": "Wiener", "f63": "63 feat.", "f108": "108 feat.",
                 "tpel": "stop: robust L∞", "tpel-esmse": "stop: val MSE", "ref": "port"}


def label(group: str) -> str:
    """Readable label of a run group ``model__variant__fold__init__dg``."""
    p = group.split("__")
    model, variant, init, dg = p[0], p[1], p[3], p[4]
    s = f"{MODEL_NAMES.get(model, model)} ({VARIANT_NAMES.get(variant, variant)})"
    if init not in ("na", ""):
        s += f", {init} init"
    if dg != "dg-none":
        s += f", {dg}"
    return s


def pick(runs: Sequence[Run], patterns: Sequence[str]) -> list[Run]:
    """Runs whose group equals one of ``patterns`` (in that order)."""
    out = []
    for pat in patterns:
        out += [r for r in runs if r.group == pat]
    return out


# ----------------------------------------------------------------------------------------------
def glitch_windows(raw: np.ndarray, half: int = 40, thr: float = 2.0) -> np.ndarray:
    """Mask of samples within +-half of a coolant or ambient step > thr K (raw, un-de-glitched data)."""
    n = raw.shape[0]
    m = np.zeros(n, bool)
    for c in ("coolant", "ambient"):
        x = raw[:, COLUMNS.index(c)].astype(np.float64)
        for t in np.flatnonzero(np.abs(np.diff(x)) > thr) + 1:
            m[max(0, t - half): t + half + 1] = True
    return m


def deglitch_table(runs: Sequence[Run], profiles: dict[int, np.ndarray]) -> str:
    """Per closed-form model and de-glitch mode: test pm metrics + errors around the glitch events
    (all held-out profiles of fold C) + max abs(yhat_dg - yhat_off)."""
    rows = []
    for base in ("ridge_foster__hammerstein", "ridge_foster__wiener", "ewma_ols__f63", "ewma_ols__f108"):
        fam = [r for r in runs if r.group.startswith(base + "__C__")]
        off = next((r for r in fam if r.group.endswith("dg-none")), None)
        if off is None:
            continue
        p_off, _ = load_preds(off.path / "preds.npz")
        for r in sorted(fam, key=lambda r: (r.group != off.group, r.group)):
            pr, _ = load_preds(r.path / "preds.npz")
            g_err, d_max, n_ev = 0.0, 0.0, 0
            for key in pr:
                if not key.endswith("/yhat"):
                    continue
                pid = int(key.split("/")[1][1:])
                y = pr[key.replace("/yhat", "/y")][:, 0]
                e = np.abs(pr[key][:, 0] - y)
                gm = glitch_windows(profiles[pid])
                n_ev += int(gm.sum())
                if gm.any():
                    g_err = max(g_err, float(e[gm].max()))
                d_max = max(d_max, float(np.abs(pr[key][:, 0] - p_off[key][:, 0]).max()))
            h = headline(r)
            hv = headline(r, "val")
            hh = headline(r, "hpo")
            rows.append([label(r.group), fmt(h["mse"]), fmt(h["linf_max"]), fmt(h["rob_max"]), fmt(h["rbi_max"]),
                         fmt(hv["linf_max"]), fmt(hh["linf_max"]), fmt(g_err), fmt(d_max)])
    return markdown_table(["model, de-glitch", "test MSE", "test L∞ max", "test robust max", "test robust >20min max",
                           "val 71 L∞", "hpo 58 L∞", "L∞ near glitches (all held-out)",
                           "max abs(ŷ_dg − ŷ_off)"], rows)


DG_MODES = [("median5", 5, 1.0), ("slew", 5, 1.0), ("median5+slew", 5, 1.0), ("median5", 21, 1.0),
            ("median5+slew", 21, 1.0), ("median5+slew", 21, 0.25)]


def deglitch_signal_table(profiles: dict[int, np.ndarray]) -> str:
    """Signal-level effect of each de-glitch mode on coolant/ambient over ALL 69 profiles.

    Events: steps |x_t - x_{t-1}| > 2 K (raw), clustered (a step within 40 samples of the previous one
    belongs to the same event). Base level b = median(x_{t-10..t-1}) before the first step of an event.
    Transient events (raw back within 1 K of b 30 s later): excursion max |y - b| over [t, t + 40) for the
    raw (y = x) and de-glitched signals. Persistent events (level change): |y - x| 30 s after the event
    (tracking error of a real change). Elsewhere (outside +-40 samples of EVERY step > 2 K): max |y - x|
    (change of the signal away from the detected glitches).
    """
    from thermal.data.features import deglitch

    rows = []
    for ch in ("coolant", "ambient"):
        j = COLUMNS.index(ch)
        sigs = {pid: a[:, j].astype(np.float64) for pid, a in profiles.items()}
        events, steps = {}, {}
        for pid, x in sigs.items():
            ev = np.flatnonzero(np.abs(np.diff(x)) > 2.0) + 1
            steps[pid] = ev
            keep, last = [], -10**9
            for t in ev:
                if t - last > 40 and t >= 10 and t + 60 < len(x):
                    keep.append(int(t))
                last = t
            events[pid] = keep
        modes = [("raw", None, None, None)] + [(m, m, w, s) for m, w, s in [(a, b, c) for a, b, c in DG_MODES]]
        for lab, mode, w, mstep in modes:
            tr, pers, clean = [], [], 0.0
            for pid, x in sigs.items():
                y = x if mode is None else deglitch(x, mode, mstep, w)
                mask = np.zeros(len(x), bool)
                for t in steps[pid]:
                    mask[max(0, t - 40):t + 41] = True
                for t in events[pid]:
                    b = float(np.median(x[t - 10:t]))
                    if abs(x[t + 60] - b) <= 1.0:
                        tr.append(float(np.max(np.abs(y[t:t + 40] - b))))
                    else:
                        pers.append(float(abs(y[t + 60] - x[t + 60])))
                if (~mask).any():
                    clean = max(clean, float(np.max(np.abs(y[~mask] - x[~mask]))))
            tag = "raw" if mode is None else f"{mode} (w={w}, m={mstep:g} K/step)"
            tr_a, pe_a = np.array(tr), np.array(pers)
            rows.append([ch, tag, str(len(tr)), f"{np.median(tr_a):.2f} / {np.percentile(tr_a, 90):.2f} / {tr_a.max():.2f}",
                         str(len(pers)), f"{np.median(pe_a):.2f} / {pe_a.max():.2f}" if len(pe_a) else "-",
                         f"{clean:.2f}"])
    return markdown_table(["channel", "signal", "transient events", "excursion median / p90 / max [K]",
                           "level changes", "tracking error 30 s after: median / max [K]",
                           "max abs(y − x) > 20 s away from any step > 2 K [K]"], rows, align="llrrrrr")


def alpha_path_table() -> str:
    """Re-fit the fold-C ridge anchors over the alpha grid: selection score on 58 vs test pm metrics."""
    from thermal.eval.metrics import profile_metrics
    from thermal.models.baselines import ALPHA_GRID, EWMA_INPUTS7, ewma_features, foster_features
    from thermal.models.ridge import StreamingRidge
    from thermal.train.fold_data import load_fold_data

    d = load_fold_data("C")
    pm, tc = COLUMNS.index("pm"), COLUMNS.index("coolant")
    rows = []
    specs = [("Ridge Foster (Hammerstein)", lambda r: foster_features(r, "hammerstein"), True),
             ("Ridge Foster (Wiener)", lambda r: foster_features(r, "wiener"), True),
             ("EWMA-OLS (63 feat.)", lambda r: ewma_features(r, EWMA_INPUTS7), False)]
    for name, fn, rise in specs:
        acc = None
        for p in d.fold.train:
            r = d.raw[p]
            X = fn(r)
            y = r[:, pm:pm + 1].astype(np.float64) - (r[:, tc:tc + 1] if rise else 0.0)
            acc = acc or StreamingRidge(X.shape[1], 1)
            acc.add(X, y)
        cache = {p: fn(d.raw[p]) for p in list(d.fold.test) + [58, 71]}
        for s in acc.solve(ALPHA_GRID)[::2]:
            res = {}
            for p, X in cache.items():
                r = d.raw[p]
                res[p] = profile_metrics(r[:, pm], s.predict(X)[:, 0] + (r[:, tc] if rise else 0.0))
            te = list(d.fold.test)
            rows.append([name, f"{s.alpha:.0e}", fmt(res[58]["linf_robust_after_burn_in"]),
                         fmt(float(np.mean([res[p]["mse"] for p in te]))),
                         fmt(max(res[p]["linf"] for p in te)),
                         fmt(max(res[p]["linf_robust_after_burn_in"] for p in te)),
                         fmt(res[71]["linf_robust_after_burn_in"])])
    return markdown_table(["model", "alpha", "58: robust >20min L∞ (selection)", "test MSE mean", "test L∞ max",
                           "test robust >20min max", "71: robust >20min L∞"], rows)


SOTA = [
    # (fold, our groups, published rows (method, params, MSE, Linf, init), what is compared)
    ("C", "pm: MSE pooled over G, L∞ max over G", [
        ("GRU (dissertation 2024)", "24.7 k", "2.2", "4.1", "oracle (cell init from measured temp.)"),
        ("TNN (dissertation 2024)", "1.8 k", "2.2", "6.7", "oracle"),
        ("stateless TCN (dissertation 2024)", "49 k", "10.4", "24.3", "n/a"),
        ("static MLP / LASSO (dissertation 2024)", "-", "-", "≥ 22", "n/a"),
    ]),
    ("A_prime", "pm and 4-target average (avg): MSE pooled, L∞ max", [
        ("TNN HPO (TNN paper)", "1.5 k", "pm 4.34", "pm 6.02", "oracle"),
        ("OLTEM (TNN paper)", "-", "pm 3.77", "pm 5.7", "oracle"),
        ("TNN small (TNN paper)", "64", "avg 3.18", "avg 5.84", "oracle"),
        ("emotor-virtual-sensor ridge+TNN", "-", "avg 1.50", "avg 5.73", "oracle"),
    ]),
    ("B_prime", "4-target aggregates at 0.25 Hz: MSE pooled (mean over targets), L∞ max over targets", [
        ("pfNDM (Liao et al. 2025)", "15.2 k", "0.91", "6.59", "first n measured outputs"),
        ("complexNDM (Liao et al. 2025)", "8 k", "1.07", "5.63", "first n measured outputs"),
    ]),
]


def sota_table(runs: Sequence[Run]) -> str:
    """Published numbers next to ours, within the same protocol only."""
    lines = []
    for fold, what, pubs in SOTA:
        lines.append(f"**Fold {fold.replace('_prime', chr(39))}** -- {what}\n")
        rows = [[m, p, mse, li, ini, "published"] for m, p, mse, li, ini in pubs]
        groups = [r for r in seed_summary([r for r in runs if f"__{fold}__" in r.group])]
        for g in groups:
            if "dg-none" not in g["group"]:
                continue
            rs = [r for r in runs if r.group == g["group"]]
            split = "test@0.25Hz" if fold == "B_prime" and "test@0.25Hz" in rs[0].metrics.get("splits", {}) else "test"
            hs = [headline(r, split) for r in rs]
            if fold == "B_prime":
                mse = np.array([h["t4_mse"] for h in hs])
                li = np.array([h["t4_linf"] for h in hs])
                ms, ls = fmt((float(mse.mean()), float(mse.std()) if len(hs) > 1 else float("nan"))), \
                    fmt((float(li.mean()), float(li.std()) if len(hs) > 1 else float("nan")))
            elif fold == "A_prime":
                ms = f"pm {fmt(float(np.mean([h['pooled_mse'] for h in hs])))} / avg " \
                     f"{fmt(float(np.mean([h['t4_mse'] for h in hs])))}"
                ls = f"pm {fmt(float(np.mean([h['linf_max'] for h in hs])))} / avg " \
                     f"{fmt(float(np.mean([h['t4_linf'] for h in hs])))}"
            else:
                mse = np.array([h["pooled_mse"] for h in hs])
                li = np.array([h["linf_max"] for h in hs])
                ms = fmt((float(mse.mean()), float(mse.std()) if len(hs) > 1 else float("nan")))
                ls = fmt((float(li.mean()), float(li.std()) if len(hs) > 1 else float("nan")))
            init = rs[0].metrics.get("init", "n/a")
            rows.append([label(g["group"]), f"{int(hs[0]['n_params'])}", ms, ls,
                         "n/a" if str(init).startswith("n") else init, f"ours ({len(rs)} seed{'s' if len(rs) > 1 else ''})"])
        lines.append(markdown_table(["model", "params", "MSE [K²]", "L∞ [K]", "init", "source"], rows))
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(RUNS_DIR))
    ap.add_argument("--out", default=str(REPO_ROOT / "reports" / "step1_tables.md"))
    ap.add_argument("--no-alpha-path", action="store_true")
    args = ap.parse_args()
    runs = load_runs(args.runs)
    main_c = ["ridge_foster__hammerstein__C__na__dg-none", "ridge_foster__wiener__C__na__dg-none",
              "ewma_ols__f63__C__na__dg-none", "ewma_ols__f108__C__na__dg-none",
              "ewma_tcn__tpel__C__na__dg-none", "ewma_tcn__tpel-esmse__C__na__dg-none",
              "tnn__ref__C__oracle__dg-none", "tnn__ref__C__cold__dg-none"]
    rc = pick(runs, main_c)
    out = ["# Step 1 -- anchor tables (generated by `scripts/01_collect_results.py`)", "",
           f"Runs read from `{Path(args.runs).relative_to(REPO_ROOT) if Path(args.runs).is_relative_to(REPO_ROOT) else args.runs}`"
           f" ({len(runs)} run folders). pm in K unless stated; mean ± std over seeds. Column definitions: "
           "`thermal.eval.report` / `thermal.eval.metrics`.", ""]
    out += ["## 1. Fold C, test G = {16, 20, 48, 53, 60}, pm", "", summary_table(rc, "test", "pm", DEFAULT_COLUMNS, label), ""]
    out += ["## 2. Fold C, test, pm -- start classes, start transient, filtered error", "",
            "warm = 48, 53; near-coolant = 16, 20, 60 (no hot-coolant start in G).", "",
            summary_table(rc, "test", "pm", CLASS_COLUMNS, label), ""]
    out += ["## 3. Fold C, test -- 4 targets and cost", "", summary_table(rc, "test", "pm", COST_COLUMNS, label), ""]
    for metric, title in (("linf", "raw L∞"), ("linf_robust_after_burn_in", "robust L∞ after 20 min"),
                          ("linf_first_burn_in", "L∞ in the first 20 min (start transient)"),
                          ("mse", "MSE"), ("max_under", "max under-prediction")):
        out += [f"## 4.{metric} Fold C per profile, pm {title} (test, then val 71 and hpo 58)", "",
                per_profile_table(rc, "test", "pm", metric, label), "",
                per_profile_table(rc, "val", "pm", metric, label), "",
                per_profile_table(rc, "hpo", "pm", metric, label), ""]
    out += ["## 5. 4-target per-target view, fold C test (L∞ max / pooled MSE)", ""]
    rows = []
    for r in seed_summary(rc, "test", "pm"):
        cells = [label(r["group"])]
        rs = [x for x in rc if x.group == r["group"]]
        for t in ("pm", "stator_winding", "stator_tooth", "stator_yoke"):
            hs = [headline(x, "test", t) for x in rs]
            cells.append(f"{np.mean([h['linf_max'] for h in hs]):.2f} / {np.mean([h['pooled_mse'] for h in hs]):.2f}")
        rows.append(cells)
    out += [markdown_table(["run group", "pm", "stator_winding", "stator_tooth", "stator_yoke"], rows), ""]
    # Hammerstein vs Wiener
    hw = []
    for f in ("C", "A_prime", "B_prime"):
        hw += pick(runs, [f"ridge_foster__hammerstein__{f}__na__dg-none", f"ridge_foster__wiener__{f}__na__dg-none"])
    rows = []
    for r in hw:
        h = headline(r)
        rows.append([label(r.group), r.metrics["fold"], fmt(h["mse"]), fmt(h["pooled_mse"]), fmt(h["linf_max"]),
                     fmt(h["rbi_max"]), fmt(h["t4_mse"]), fmt(h["t4_linf"]),
                     fmt(headline(r, "hpo")["rbi_max"] if r.metrics["fold"] == "C" else headline(r, "val")["rbi_max"])])
    out += ["## 6. Hammerstein vs Wiener ordering (ridge Foster spine, same alpha selection on 58)", "",
            markdown_table(["model", "fold", "pm MSE", "pm pooled MSE", "pm L∞ max", "pm robust >20min max",
                            "4-target pooled MSE", "4-target L∞ max", "58: robust >20min"], rows), ""]
    # de-glitch
    profiles = load_profiles()
    out += ["## 7. De-glitch of coolant/ambient on/off (fold C, closed-form anchors)", "",
            "'L∞ near glitches' = max |e| of pm within ±40 samples (±20 s) of any coolant/ambient step > 2 K "
            "in the raw data, over all held-out profiles (test, val 71, hpo 58).", "",
            deglitch_table(runs, profiles), "",
            "Signal level (all 69 profiles, causal filters as in the C contract):", "",
            deglitch_signal_table(profiles), ""]
    rows = []
    for f in ("A_prime", "B_prime"):
        for r in [x for x in runs if f"__{f}__" in x.group and x.metrics["model"] in ("ridge_foster", "ewma_ols")]:
            h = headline(r)
            rows.append([label(r.group), f, fmt(h["mse"]), fmt(h["linf_max"]), fmt(h["rbi_max"])])
    out += ["De-glitch on folds A' and B' (test, pm):", "",
            markdown_table(["model", "fold", "MSE", "L∞ max", "robust >20min max"], rows), ""]
    # TNN all folds
    tn = [r for r in runs if r.metrics.get("model") == "tnn"]
    out += ["## 8. TNN port on folds C, A', B' (test, pm)", "",
            summary_table(sorted(tn, key=lambda r: r.group), "test", "pm", DEFAULT_COLUMNS,
                          lambda g: f"{label(g)} [{g.split('__')[2]}]"), "",
            summary_table(sorted(tn, key=lambda r: r.group), "test", "pm", COST_COLUMNS,
                          lambda g: f"{label(g)} [{g.split('__')[2]}]"), ""]
    tb = [r for r in tn if r.metrics["fold"] == "B_prime"]
    if tb:
        out += ["Fold B' at 0.25 Hz (8-sample block means of y and ŷ), 4 targets:", "",
                summary_table(tb, "test@0.25Hz", "pm", COST_COLUMNS[:2], lambda g: label(g)), ""]
    for f in ("A_prime", "B_prime"):
        rf = [r for r in runs if f"__{f}__" in r.group and "dg-none" in r.group]
        if rf:
            out += [f"Per profile, fold {f}, pm raw L∞:", "", per_profile_table(rf, "test", "pm", "linf",
                                                                                 lambda g: label(g)), ""]
    out += ["## 9. Published numbers (plan §2) vs ours, same protocol only", "", sota_table(runs), ""]
    if not args.no_alpha_path:
        out += ["## 10. Ridge alpha path, fold C (selection on 58 vs test)", "", alpha_path_table(), ""]
    bench = REPO_ROOT / "reports" / "runs" / "bench_device" / "bench.md"
    if bench.exists():
        out += ["## 11. Device timing benchmark (fold C, real data)", "", bench.read_text().strip(), ""]
    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
