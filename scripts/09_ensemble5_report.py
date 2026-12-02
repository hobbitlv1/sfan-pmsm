"""Step 9d: tables and figures of the 5-seed ensembles and the early-stop check (no training).

Inputs (read only): ``reports/step9d_ensemble5.json`` (``scripts/09_ensemble.py --seeds 0 1 2 3 4 --arm v3d-v1``), the
3-seed reference ``reports/step9a_ensemble.json`` and the members' ``log.csv`` / ``metrics.json``
(``reports/runs/sfan__*__oracle__dg-slew1__s<seed>``). Outputs: ``reports/step9d_ensemble5.md``,
``reports/figures/step9d/{gain_curve,early_stop_A_prime_s4,early_stop_B_prime_s3}.png``, and the keys
``step9a_reference`` and ``early_stop`` added to ``reports/step9d_ensemble5.json`` (re-running ``09_ensemble.py``
keeps them: it only replaces the fold keys and ``meta``).

Early-stop check (the specification rule: composite validation score every 5 epochs, patience 20 evaluations, min_epochs
100, best EMA weights restored): ``log.csv`` holds the validation numbers only and the runs keep no intermediate
checkpoints (``best.pt`` = ``model.pt`` = the restored best weights), so test metrics exist at the best epoch only.
The check therefore compares (a) the early-stopped seed's best-epoch test numbers with the other seeds of the fold,
(b) the 5-of-5 ensemble with the 4-of-5 ensemble that leaves the early-stopped seed out, and (c) how much the
validation score of the seeds that kept training improved after the epoch at which the early stopper stopped.

    python -I scripts/09_ensemble.py --seeds 0 1 2 3 4 --arm v3d-v1 && python -I scripts/09_ensemble5_report.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from thermal.data.load import REPO_ROOT
from thermal.eval import ensemble as ens
from thermal.train.early_stop import EarlyStopper
from thermal.train.logging import _jsonable

# a non-UTF-8 console (cp1252 on Windows; -I ignores PYTHONUTF8) must not kill a run: characters the console cannot
# encode are printed as '?' (reports and logs written to files keep theirs)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

RUNS = REPO_ROOT / "reports" / "runs"
FIG = REPO_ROOT / "reports" / "figures" / "step9d"
FOLDS = ("C", "A_prime", "B_prime")
LABEL = {"C": "C", "A_prime": "A'", "B_prime": "B'"}
INITS = ("oracle", "oracle-pm", "cold")
INIT_LABEL = {"oracle": "oracle (lsq)", "oracle-pm": "oracle (pm rule)", "cold": "cold"}
#: member run-name templates (as scripts/09_ensemble.py MEMBERS)
TMPL = {"C": "sfan__v3-dense__C__{init}__dg-slew1__s{seed}",
        "A_prime": "sfan__v3d-v1__A_prime__{init}__dg-slew1__s{seed}",
        "B_prime": "sfan__v3d-v1__B_prime__{init}__dg-slew1__s{seed}"}
#: (fold, early-stopped seed, reference seed that ran to 800 on the same hardware)
EARLY_STOPS: tuple[tuple[str, int, int], ...] = (("A_prime", 4, 3), ("B_prime", 3, 4))
PATIENCE, MIN_EPOCHS, EVAL_EVERY, EPOCHS = 20, 100, 5, 800
#: (split, field, label) rows of the main tables
ROWS: tuple[tuple[str, str, str], ...] = (
    ("test", "pooled_mse", "pm pooled MSE [K²]"),
    ("test", "linf_max", "pm L∞ raw [K]"),
    ("test", "rbi_max", "pm robust L∞ > 20 min [K]"),
    ("test", "t4_pooled_mse", "4-target pooled MSE [K²]"),
    ("test", "t4_linf_max", "4-target L∞ (max over targets) [K]"),
    ("test@0.25Hz", "t4_pooled_mse", "0.25 Hz 4-target pooled MSE [K²]"),
    ("test@0.25Hz", "t4_linf_max", "0.25 Hz 4-target L∞ [K]"),
)
MS_PER_CELL = 0.39          # measured fp32 P1 cell on the M55
# palette (dataviz reference instance, validated light-mode pair) and neutral chrome
C_ES, C_REF, C_CTX, C_INK, C_MUTED, C_GRID = "#eb6834", "#2a78d6", "#b9b8b1", "#0b0b0b", "#898781", "#e1e0d9"


# ----------------------------------------------------------------------------------------------
# formatting
# ----------------------------------------------------------------------------------------------
def f(v: Any, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if isinstance(v, (list, tuple)):
        m, s = v
        if m is None or not math.isfinite(m):
            return "–"
        return f"{m:.{nd}f}" if s is None or not math.isfinite(s) else f"{m:.{nd}f} ± {s:.{nd}f}"
    return f"{float(v):.{nd}f}"


def pct(new: float | None, ref: float | None) -> str:
    if new is None or ref is None or not ref:
        return "–"
    return f"{100.0 * (new - ref) / ref:+.1f} %"


def nd_of(field: str) -> int:
    return 3 if "mse" in field else 2


def first(v: Any) -> float | None:
    return v[0] if isinstance(v, (list, tuple)) else v


# ----------------------------------------------------------------------------------------------
# step-9a reference and the k-subset summaries
# ----------------------------------------------------------------------------------------------
def step9a_reference(e9a: dict[str, Any]) -> dict[str, Any]:
    """The 3-seed numbers of reports/step9a_ensemble.json for the table rows (quoted, not recomputed)."""
    out: dict[str, Any] = {}
    for fold in FOLDS:
        if fold not in e9a:
            continue
        key = ens.subset_key(e9a[fold]["members"])
        out[fold] = {}
        for init in INITS:
            r = e9a[fold]["inits"].get(init)
            if r is None:
                continue
            out[fold][init] = {"members": e9a[fold]["members"], "rows": {}}
            for sp, fld, _ in ROWS:
                if sp not in r["seed_mean_std"]:
                    continue
                out[fold][init]["rows"][f"{sp}:{fld}"] = {
                    "seeds": r["seed_mean_std"][sp][fld], "ens2": r["ens2_mean_std"][sp][fld],
                    "ens3": r["ensembles"][key][sp][fld]}
    return out


def k_summary(r: dict[str, Any], sp: str, fld: str, n: int) -> dict[int, tuple[float, float, float, float]]:
    """{k: (mean, std, min, max)} over the k-subsets (k = 1: the members)."""
    out: dict[int, tuple[float, float, float, float]] = {}
    vals = {1: [row[sp][fld] for row in r["seeds"].values()]}
    for e in r["ensembles"].values():
        vals.setdefault(int(e["k"]), []).append(e[sp][fld])
    for k in range(1, n + 1):
        v = np.array([x for x in vals.get(k, []) if x is not None], dtype=np.float64)
        out[k] = (float(v.mean()), float(v.std()), float(v.min()), float(v.max())) if v.size else (math.nan,) * 4
    return out


# ----------------------------------------------------------------------------------------------
# early stopping
# ----------------------------------------------------------------------------------------------
def load_log(fold: str, seed: int) -> pd.DataFrame:
    return pd.read_csv(RUNS / TMPL[fold].format(init="oracle", seed=seed) / "log.csv")


def replay_stop(log: pd.DataFrame, patience: int = PATIENCE, min_epochs: int = MIN_EPOCHS) -> dict[str, Any]:
    """Replays ``EarlyStopper`` on the logged validation scores: stop epoch (None = ran to the end), best epoch,
    longest run of evaluations without improvement."""
    v = log.dropna(subset=["val_score"])
    st = EarlyStopper(patience)
    stop, longest = None, 0
    for ep, sc in zip(v["epoch"].astype(int), v["val_score"].astype(float)):
        st.update(sc, ep)
        longest = max(longest, st.bad_evals)
        if st.should_stop and ep + 1 >= min_epochs:
            stop = int(ep)
            break
    return {"stop_epoch": stop, "best_epoch": int(st.best_epoch), "best_score": float(st.best_score),
            "longest_bad_run": int(longest)}


def early_stop_analysis(d5: dict[str, Any], fold: str, es_seed: int, ref_seed: int) -> dict[str, Any]:
    fe = d5[fold]
    seeds = [int(s) for s in fe["members"]]
    info = {int(s): v for s, v in fe["member_info"].items()}
    logs = {s: load_log(fold, s) for s in seeds}
    stop_ep = int(logs[es_seed]["epoch"].iloc[-1])
    lr_at = {s: float(logs[s].loc[logs[s]["epoch"] == stop_ep, "lr"].iloc[0]) for s in seeds
             if (logs[s]["epoch"] == stop_ep).any()}
    per_seed: dict[int, Any] = {}
    for s in seeds:
        v = logs[s].dropna(subset=["val_score"])
        rp = replay_stop(logs[s])
        before = v[v["epoch"] <= stop_ep]
        best_before = float(before["val_score"].min())
        best_all = float(v["val_score"].min())
        lg = logs[s]
        last = int(lg["epoch"].iloc[-1])
        tl_stop = float(lg.loc[(lg["epoch"] > stop_ep - 20) & (lg["epoch"] <= stop_ep), "train_loss"].mean())
        tl_end = float(lg.loc[lg["epoch"] > last - 20, "train_loss"].mean())
        per_seed[s] = {"device": info[s]["device"], "epochs_run": last + 1,
                       "best_epoch": int(info[s]["best_epoch"]), "best_val_score": float(info[s]["best_val_score"]),
                       "stopped_early": bool(info[s]["stopped_early"]), "replay": rp,
                       "best_val_score_up_to_stop_epoch": best_before,
                       "val_gain_after_stop_epoch_pct": 100.0 * (best_before - best_all) / best_before,
                       "best_val_mse": float(v["val_mse"].min()),
                       "val_mse_at_best_epoch": float(v.loc[v["epoch"] == int(info[s]["best_epoch"]), "val_mse"].iloc[0]),
                       "val_mse_at_stop_epoch": float(before["val_mse"].iloc[-1]),
                       "val_mse_change_stop_to_best_pct": 100.0 * (float(v.loc[v["epoch"] == int(info[s]["best_epoch"]),
                                                                              "val_mse"].iloc[0])
                                                                   - float(before["val_mse"].iloc[-1]))
                       / float(before["val_mse"].iloc[-1]),
                       "train_loss_20ep_at_stop_epoch": tl_stop, "train_loss_last_20ep": tl_end,
                       "train_loss_drop_after_stop_epoch_pct": 100.0 * (tl_stop - tl_end) / tl_stop}
    full = [s for s in seeds if s != es_seed and per_seed[s]["epochs_run"] == EPOCHS]
    others = [s for s in seeds if s != es_seed]
    tests: dict[str, Any] = {}
    for init in ("oracle", "cold"):
        r = fe["inits"][init]
        for sp, fld, _ in ROWS:
            if sp not in r["seed_mean_std"]:
                continue
            vals = {s: r["seeds"][str(s)][sp][fld] for s in seeds}
            o = np.array([vals[s] for s in others])
            fl = np.array([vals[s] for s in full])
            key_all = ens.subset_key(seeds)
            key_loo = ens.subset_key([s for s in seeds if s != es_seed])
            loo = [e[sp][fld] for e in r["ensembles"].values() if e["k"] == len(seeds) - 1]
            tests[f"{init}:{sp}:{fld}"] = {
                "early_stopped": vals[es_seed], "per_seed": vals,
                "others_mean_std": [float(o.mean()), float(o.std())], "others_min_max": [float(o.min()), float(o.max())],
                "full_800_seeds": full, "full_800_mean": float(fl.mean()) if fl.size else math.nan,
                "rank_of_early_stopped": int(1 + sum(vals[s] < vals[es_seed] for s in seeds)),
                "within_others_range": bool(o.min() <= vals[es_seed] <= o.max()),
                "ens_all": r["ensembles"][key_all][sp][fld], "ens_without_early_stopped": r["ensembles"][key_loo][sp][fld],
                "loo_mean": float(np.mean(loo))}
    later = [s for s in others if per_seed[s]["epochs_run"] > stop_ep + 1]
    gains = [per_seed[s]["val_gain_after_stop_epoch_pct"] for s in later]
    drops = [per_seed[s]["train_loss_drop_after_stop_epoch_pct"] for s in later]
    return {"fold": fold, "early_stopped_seed": es_seed, "reference_seed": ref_seed, "stop_epoch": stop_ep,
            "best_epoch": per_seed[es_seed]["best_epoch"], "lr_at_stop_epoch": lr_at.get(es_seed),
            "min_lr": 1e-4, "per_seed": per_seed, "tests": tests,
            "others_val_gain_after_stop_epoch_pct": [float(min(gains)), float(max(gains))] if gains else None,
            "others_train_loss_drop_after_stop_epoch_pct": [float(min(drops)), float(max(drops))] if drops else None}


# ----------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------
def _style(ax) -> None:
    ax.grid(True, color=C_GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=C_MUTED, labelsize=8)
    ax.yaxis.label.set_color("#52514e")
    ax.xaxis.label.set_color("#52514e")


def fig_early_stop(d5: dict[str, Any], es: dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fold, s_es, s_ref = es["fold"], es["early_stopped_seed"], es["reference_seed"]
    seeds = [int(s) for s in d5[fold]["members"]]
    logs = {s: load_log(fold, s) for s in seeds}
    order = [s for s in seeds if s not in (s_es, s_ref)] + [s_ref, s_es]

    def look(s: int) -> dict[str, Any]:
        if s == s_es:
            return {"color": C_ES, "lw": 2.0, "zorder": 4}
        if s == s_ref:
            return {"color": C_REF, "lw": 2.0, "zorder": 3}
        return {"color": C_CTX, "lw": 1.0, "zorder": 2}

    def name(s: int) -> str:
        p = es["per_seed"][s]
        tag = f"stopped at {p['epochs_run']}" if p["epochs_run"] < EPOCHS else "800 epochs"
        return f"s{s} ({p['device']}, {tag})"

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    fig.patch.set_facecolor("#fcfcfb")
    panels = (("val_score", "validation score [K]: mean + 0.5 max of\npm robust L∞ > 20 min over 3 profiles"),
              ("train_loss", "training loss (20-epoch running mean)"),
              ("val_mse", "validation pm MSE [K²] (mean of 3 profiles)"))
    for ax, (col, lab) in zip(axes[0], panels):
        ys = []
        for s in order:
            lg = logs[s]
            if col == "train_loss":
                v = lg[lg["epoch"] >= MIN_EPOCHS]
                y = lg["train_loss"].rolling(20, min_periods=1).mean()[v.index]
            else:
                v = lg.dropna(subset=["val_score"])
                v = v[v["epoch"] >= MIN_EPOCHS]
                y = v[col]
            ax.plot(v["epoch"], y, label=name(s), **look(s))
            ys.append(y[v["epoch"] >= 300].to_numpy())
            p = es["per_seed"][s]
            if s in (s_es, s_ref) and col != "train_loss":
                yb = v.loc[v["epoch"] == p["best_epoch"], col]
                if len(yb):
                    ax.plot([p["best_epoch"]], [float(yb.iloc[0])], "o", ms=7, color=look(s)["color"], zorder=5,
                            markeredgecolor="#fcfcfb", markeredgewidth=1.2)
            if s not in (s_es, s_ref) and len(y):
                ax.annotate(f"s{s}", (float(v["epoch"].iloc[-1]), float(y.iloc[-1])), textcoords="offset points",
                            xytext=(3, 0), fontsize=7.5, color=C_MUTED, va="center")
        ax.axvline(es["stop_epoch"] + 1, color=C_ES, lw=1.0, ls=":", zorder=1)
        ax.set_xlabel("epoch", fontsize=8)
        ax.set_ylabel(lab, fontsize=8)
        ax.set_xlim(MIN_EPOCHS, EPOCHS + 25)
        allv = np.concatenate(ys)
        ax.set_ylim(float(allv.min()) * 0.97, float(np.percentile(allv, 98)) * 1.03)
        _style(ax)
    axes[0, 0].text(es["stop_epoch"] + 1, axes[0, 0].get_ylim()[1], f"stop at {es['stop_epoch'] + 1} ",
                    color=C_ES, fontsize=8, va="top", ha="right")
    h, lbl = axes[0, 0].get_legend_handles_labels()
    keep = [i for i, t in enumerate(lbl) if t.startswith((f"s{s_es} ", f"s{s_ref} "))]
    ctx = [i for i, t in enumerate(lbl) if i not in keep]
    hh = [h[i] for i in keep] + ([h[ctx[0]]] if ctx else [])
    ll = [lbl[i] for i in keep] + (["other seeds: " + ", ".join(lbl[i] for i in ctx)] if ctx else [])
    fig.legend(hh, ll, loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.935))
    # bottom row: test numbers of the best-epoch weights (oracle = lsq), one strip per metric
    has_q = any(k.startswith("oracle:test@0.25Hz") for k in es["tests"])
    mets = [("oracle:test:pooled_mse", "test pm pooled MSE [K²]"), ("oracle:test:linf_max", "test pm L∞ [K]"),
            ("oracle:test@0.25Hz:t4_pooled_mse", "test 4-target pooled MSE, 0.25 Hz [K²]") if has_q else
            ("oracle:test:t4_pooled_mse", "test 4-target pooled MSE [K²]")]
    for ax, (key, lab) in zip(axes[1], mets):
        t = es["tests"][key]
        nd = nd_of(key)
        xs = np.arange(len(seeds))
        for i, s in enumerate(seeds):
            ax.plot([i], [t["per_seed"][s]], "o", ms=9, color=look(s)["color"], markeredgecolor="#fcfcfb",
                    markeredgewidth=1.2, zorder=3)
            ax.annotate(f"{t['per_seed'][s]:.{nd}f}", (i, t["per_seed"][s]), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=7.5, color="#52514e")
        ax.axhline(t["ens_all"], color=C_INK, lw=1.0, ls="--", zorder=2)
        ax.set_title(f"dashed: 5-of-5 ensemble {t['ens_all']:.{nd}f}", fontsize=8, color="#52514e")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"s{s} {es['per_seed'][s]['device']}\nbest ep {es['per_seed'][s]['best_epoch']}"
                            for s in seeds], fontsize=7.5)
        lo = min(min(t["per_seed"].values()), t["ens_all"])
        hi = max(t["per_seed"].values())
        pad = 0.12 * (hi - lo if hi > lo else 1.0)
        ax.set_ylim(lo - pad, hi + 2 * pad)
        ax.set_xlim(-0.5, len(seeds) - 0.5)
        ax.set_ylabel(lab, fontsize=8)
        _style(ax)
        ax.grid(False, axis="x")
    fig.suptitle(f"Fold {LABEL[fold]}, seed {s_es}: early stop at epoch {es['stop_epoch'] + 1} (best {es['best_epoch']}) "
                 f"vs the seeds that kept training.\nTop: training log from epoch 100. Bottom: test at the restored "
                 f"best-epoch weights (no per-epoch test metrics or checkpoints exist)", fontsize=9, color=C_INK)
    fig.tight_layout(rect=(0, 0, 1, 0.895))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def fig_gain_curve(d5: dict[str, Any], e9a: dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    fig.patch.set_facecolor("#fcfcfb")
    for j, fold in enumerate(FOLDS):
        r = d5[fold]["inits"]["oracle"]
        n = len(d5[fold]["members"])
        r9 = e9a[fold]["inits"]["oracle"]
        n9 = len(e9a[fold]["members"])
        for i, (fld, lab) in enumerate((("pooled_mse", "test pm pooled MSE [K²]"), ("linf_max", "test pm L∞ [K]"))):
            ax = axes[i, j]
            ks = k_summary(r, "test", fld, n)
            x = np.arange(1, n + 1)
            m = np.array([ks[k][0] for k in x])
            lo = np.array([ks[k][2] for k in x])
            hi = np.array([ks[k][3] for k in x])
            ax.fill_between(x, lo, hi, color=C_REF, alpha=0.12, lw=0, label="5 seeds: range over the k-subsets")
            ax.plot(x, m, "o-", color=C_REF, lw=2, ms=6, label="5 seeds: mean over the k-subsets", zorder=3)
            k9 = k_summary(r9, "test", fld, n9)
            ax.plot(np.arange(1, n9 + 1), [k9[k][0] for k in range(1, n9 + 1)], "s--", color=C_MUTED, lw=1.2, ms=5,
                    label="step 9a: 3 seeds (0-2)", zorder=2)
            if fld == "pooled_mse":
                c = r["mse_vs_k"]["test"]["pooled_mse"]["C"]
                ax.axhline(c, color=C_INK, lw=0.9, ls=":")
                ax.text(n, c, "∞-member limit C", fontsize=7.5, color="#52514e", ha="right", va="bottom")
            ax.set_xticks(x)
            ax.set_xlabel("ensemble members k")
            ax.set_ylabel(lab, fontsize=8)
            ax.set_title(f"fold {LABEL[fold]}, oracle (lsq)", fontsize=9, color=C_INK)
            _style(ax)
    axes[0, 0].legend(fontsize=7.5, frameon=False)
    fig.suptitle("Ensemble gain vs number of members (pm, 2 Hz). MSE follows C + (D - C)/k exactly; "
                 "the worst case barely moves on A' and B'", fontsize=9.5, color=C_INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# markdown
# ----------------------------------------------------------------------------------------------
def table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str | None = None) -> list[str]:
    al = align or ("---" + "|---:" * (len(header) - 1))
    return ["| " + " | ".join(header) + " |", "|" + al.replace("|", " |").replace("---", " ---") + " |",
            *("| " + " | ".join(r) + " |" for r in rows)]


def loc(w: dict[str, Any]) -> str:
    if not w:
        return "–"
    tgt = {"pm": "pm", "stator_winding": "sw", "stator_tooth": "st", "stator_yoke": "sy"}[w["target"]]
    t = w["t_s"]
    when = f"{t:.0f} s" if t < 600 else f"{t / 3600:.2f} h"
    return f"{w['pid']} {tgt} @ {when}: {w['err']:+.2f}"


def worst_detail(d5: dict[str, Any], fold: str, init: str, sp: str, tk: str) -> dict[str, Any]:
    """Worst samples of the members and of the M-of-M ensemble: profile of the ensemble's worst, time range of the
    members' worsts [s], member |e| mean and the ensemble |e|."""
    fe = d5[fold]
    w = fe["inits"][init]["worst"]
    mem = [w["seeds"][str(s)][sp][tk] for s in fe["members"]]
    e = w["ensembles"][ens.subset_key(fe["members"])][sp][tk]
    return {"pid": e["pid"], "target": e["target"], "t_lo": min(m["t_s"] for m in mem),
            "t_hi": max(m["t_s"] for m in mem), "member_abs_mean": float(np.mean([m["abs"] for m in mem])),
            "ens_abs": e["abs"], "member_pids": sorted({m["pid"] for m in mem})}


def worst_rows(d5: dict[str, Any]) -> tuple[list[list[str]], dict[str, Any]]:
    rows, summary = [], {}
    for fold in FOLDS:
        fe = d5[fold]
        key = ens.subset_key(fe["members"])
        for init in ("oracle", "cold"):
            w = fe["inits"][init]["worst"]
            jobs = [("test", "pm", "pm 2 Hz")] + ([("test@0.25Hz", "t4", "4-target 0.25 Hz")]
                                                  if "test@0.25Hz" in w["ensembles"][key] else [("test", "t4", "4-target")])
            for sp, tk, lab in jobs:
                mem = [w["seeds"][str(s)][sp][tk] for s in fe["members"]]
                e = w["ensembles"][key][sp][tk]
                same_pid = len({m["pid"] for m in mem} | {e["pid"]}) == 1
                idx = {(m["pid"], m["target"], m["index"]) for m in mem}
                span = max(m["t_s"] for m in mem) - min(m["t_s"] for m in mem)
                if len(idx) == 1 and (e["pid"], e["target"], e["index"]) in idx:
                    verdict = "same sample in every seed and in the ensemble"
                elif same_pid and span <= 600:
                    verdict = f"same event (profile {e['pid']}, members within {span:.0f} s)"
                else:
                    verdict = "moves between profiles/events"
                gain = e["abs"] - float(np.mean([m["abs"] for m in mem]))
                summary[f"{fold}:{init}:{sp}:{tk}"] = {"verdict": verdict, "ens_abs": e["abs"],
                                                       "member_abs_mean": float(np.mean([m["abs"] for m in mem])),
                                                       "member_abs_min": float(min(m["abs"] for m in mem))}
                rows.append([LABEL[fold], INIT_LABEL[init], lab, "; ".join(f"s{s} {loc(m)}"
                                                                           for s, m in zip(fe["members"], mem)),
                             loc(e), f"{gain:+.2f}", verdict])
    return rows, summary


def correction_line(d5: dict[str, Any], es_list: list[dict[str, Any]]) -> str:
    """Every early stop among the members (the brief named two; the specification finding 6 reported a third)."""
    stops = [(fo, int(sd), v) for fo in FOLDS for sd, v in d5[fo]["member_info"].items() if v["stopped_early"]]
    named = {(es["fold"], es["early_stopped_seed"]) for es in es_list}
    extra = [f"{LABEL[fo]} seed {sd} ({v['device']}) at epoch {v['epochs_run']} (best {v['best_epoch']})"
             for fo, sd, v in stops if (fo, sd) not in named]
    n_runs = sum(len(d5[fo]["member_info"]) for fo in FOLDS)
    if not extra:
        return f"Of the {n_runs} headline runs, {len(stops)} stopped early."
    return ("**Correction to the brief:** " + " and ".join(f"{LABEL[f]} s{s}" for f, s in sorted(named))
            + " are the *earliest* stops, not the first: " + "; ".join(extra) + " also stopped early (plan §27 "
            f"finding 6, \"one early stop at 790\"). Of the {n_runs} headline runs, {len(stops)} stopped early.")


def train_hours(d5: dict[str, Any], device: str) -> str:
    """Range of the training wall time of the members that ran 800 epochs on ``device`` (h or min)."""
    t = [v["train_time_s"] for fo in FOLDS for v in d5[fo]["member_info"].values()
         if v["device"] == device and v["epochs_run"] == EPOCHS and v["train_time_s"]]
    if not t:
        return "–"
    lo, hi = min(t), max(t)
    return f"{lo / 3600:.1f}-{hi / 3600:.1f} h" if lo > 3600 else f"{lo / 60:.0f}-{hi / 60:.0f} min"


def render(d5: dict[str, Any], e9a: dict[str, Any], ref: dict[str, Any], es_list: list[dict[str, Any]],
           figs: list[str]) -> str:
    L: list[str] = []
    seeds5 = d5["A_prime"]["members"]
    n = len(seeds5)
    L += ["# Step 9d — 5-seed ensembles of the headline model (seeds 3-4 from the GPU PC) and the two early stops", "",
          "Plan: `docs/PLAN_rotor_temperature_stm32n6.md` §27 (3-seed ensembles), §30 job 2. Generated by "
          "`scripts/09_ensemble.py --seeds 0 1 2 3 4 --arm v3d-v1` (→ `reports/step9d_ensemble5.json`, run folders "
          "`reports/runs/ens__v3d-v1-m01234__<fold>__<init>__dg-slew1`) and `scripts/09_ensemble5_report.py` (this "
          "file, `reports/figures/step9d/`). No training; members re-evaluated from their `preds.npz`.", ""]
    # ---- summary
    def row_of(fold: str, init: str, sp: str, fld: str) -> dict[str, Any]:
        r = d5[fold]["inits"][init]
        key = ens.subset_key(d5[fold]["members"])
        return {"seeds": r["seed_mean_std"][sp][fld], "e3": r["ens3_mean_std"][sp][fld],
                "e4": r["ens4_mean_std"][sp][fld], "e5": r["ensembles"][key][sp][fld]}

    L += ["## 0. Summary", ""]
    bullets = []
    for fold, sp, fld, lab in (("C", "test", "pooled_mse", "C pm"), ("A_prime", "test", "pooled_mse", "A' pm"),
                               ("B_prime", "test", "pooled_mse", "B' pm (2 Hz)"),
                               ("B_prime", "test@0.25Hz", "t4_pooled_mse", "B' 4-target at 0.25 Hz")):
        x = row_of(fold, "oracle", sp, fld)
        r9 = ref[fold]["oracle"]["rows"][f"{sp}:{fld}"]
        bullets.append(f"{lab}: 1 model {f(x['seeds'], 3)} → 3-of-5 {f(x['e3'], 3)} → 4-of-5 {f(x['e4'], 3)} → "
                       f"**5-of-5 {f(x['e5'], 3)}** ({pct(x['e5'], first(x['seeds']))}; step 9a 3-of-3 "
                       f"{f(r9['ens3'], 3)})")
    L += ["* **Pooled MSE, oracle = lsq (K²)**: " + "; ".join(bullets) + "."]
    cur = {fold: d5[fold]["inits"]["oracle"]["mse_vs_k"]["test"]["pooled_mse"] for fold in FOLDS}
    L += ["* **Gain curve**: the mean over the k-subsets follows E_k = C + (D − C)/k exactly (identity for any "
          "quadratic score; observed deviation ≤ "
          f"{max(c['max_abs_dev'] for c in cur.values()):.0e} K²). With 5 seeds the ∞-member limit C is "
          + ", ".join(f"{LABEL[fo]} {c['C']:.3f} K² ({pct(c['C'], c['D'])} vs one model)" for fo, c in cur.items())
          + "; 2 members get 50 % of that gain, 3 get 67 %, 5 get 80 %, so beyond 3 members the increments are "
            "small (4 → 5 members: " + ", ".join(f"{LABEL[fo]} {c['E'][str(n - 1)] - c['E'][str(n)]:.3f} K²"
                                                for fo, c in cur.items()) + ")."]
    lw = {fold: row_of(fold, "oracle", "test", "linf_max") for fold in FOLDS}
    wrows, ws = worst_rows(d5)
    wd = {fold: worst_detail(d5, fold, "oracle", "test", "pm") for fold in FOLDS}
    same_ab = all(ws[f"{fo}:oracle:test:pm"]["verdict"].startswith("same sample") for fo in ("A_prime", "B_prime"))
    L += ["* **Worst case (pm L∞, oracle)**: " + "; ".join(
        f"{LABEL[fo]} 1 model {f(x['seeds'])} → 5-of-5 {f(x['e5'])} ({pct(x['e5'], first(x['seeds']))})"
        for fo, x in lw.items()) + ". "
        + (f"On A' and B' the worst sample is the same in all five seeds and in the ensemble (A': profile "
           f"{wd['A_prime']['pid']} at {wd['A_prime']['t_lo'] / 3600:.2f} h, the label dip of §27; B': profile "
           f"{wd['B_prime']['pid']} at {wd['B_prime']['t_lo']:.0f} s, the warm start), so the ensemble L∞ is the mean "
           f"of the member errors there and §27's \"worst case unchanged on A'/B'\" holds with 5 seeds; "
           if same_ab else "On A' or B' the worst sample moves between seeds (§4); ")
        + f"on C the members' worst errors all sit in profile {wd['C']['pid']}'s start transient "
          f"({wd['C']['t_lo']:.0f}-{wd['C']['t_hi']:.0f} s) at different times, and averaging lowers the worst case "
          f"({pct(lw['C']['e5'], first(lw['C']['seeds']))})."]
    hwc = []
    for fold in FOLDS:
        r = d5[fold]["inits"]["oracle"]["seeds"]
        dev = d5[fold]["member_info"]
        cpu = [r[s]["test"]["pooled_mse"] for s in r if dev[s]["device"] == "cpu"]
        gpu = [r[s]["test"]["pooled_mse"] for s in r if dev[s]["device"] != "cpu"]
        hwc.append(f"{LABEL[fold]} {np.mean(gpu):.3f} vs {np.mean(cpu):.3f}")
    L += ["* **Seeds 3-4 are the GPU-PC runs** (RTX 5060 Ti, CUDA; seeds 0-2 on the M4 CPU; same code and config — "
          "`config_check` in the JSON finds no differing key besides seed/device/threads/command; the keys present "
          "only in the newer configs are options added later and inert for this model (feature flags off, sensor "
          "settings unused without sensor inputs); CPU vs CUDA agreed to 1e-4 K over 55 epochs). Oracle pm pooled "
          "MSE, CUDA vs CPU seed mean: " + ", ".join(hwc) + " K² — no consistent direction with 2 + 3 seeds (§1); "
          "the 5-seed numbers pool both platforms. The `m012` sub-ensemble of the 5-seed run equals step 9a's 3-of-3 "
          "exactly (consistency check)."]
    for es in es_list:
        t = es["tests"]
        fo, s = es["fold"], es["early_stopped_seed"]
        mse, li = t["oracle:test:pooled_mse"], t["oracle:test:linf_max"]
        L += [f"* **Early stop {LABEL[fo]} s{s}** (stopped at epoch {es['stop_epoch'] + 1}, best {es['best_epoch']}): "
              f"test pm {mse['early_stopped']:.3f} K² / {li['early_stopped']:.2f} K vs the other four seeds "
              f"{f(mse['others_mean_std'], 3)} / {f(li['others_mean_std'])} (rank {mse['rank_of_early_stopped']} and "
              f"{li['rank_of_early_stopped']} of 5); 5-of-5 {mse['ens_all']:.3f} vs the 4-of-5 without it "
              f"{mse['ens_without_early_stopped']:.3f} K². " + es["verdict"]]
    L += [f"* **MCU cost** (plan §22 `m55_fp32`): 5 × 1,355 = **6,775 parameters**, 5 × 73 = 365 state values (fp64 "
          f"update), ≈ 15 k MACs per 0.5-s step, ≈ {n * MS_PER_CELL:.2f} ms per step at the measured "
          f"{MS_PER_CELL} ms per fp32 cell ({100 * n * MS_PER_CELL / 500:.1f} % of the step); 4 members 5,420 / 292 "
          f"/ 12 k / {4 * MS_PER_CELL:.2f} ms; 3 members 4,065 / 219 / 9 k / {3 * MS_PER_CELL:.2f} ms. Outputs "
          "averaged, no new state.", ""]
    # ---- 1 members
    L += ["## 1. Members (single models, best-epoch weights)", ""]
    hdr = ["fold", "seed", "device", "epochs run", "best epoch", "best val score [K]", "oracle pm MSE [K²]",
           "oracle pm L∞ [K]", "oracle 4-target MSE [K²]", "cold pm MSE [K²]", "cold pm robust L∞ > 20 min [K]"]
    rows = []
    for fold in FOLDS:
        fe = d5[fold]
        for s in fe["members"]:
            mi = fe["member_info"][str(s)]
            o = fe["inits"]["oracle"]["seeds"][str(s)]["test"]
            c = fe["inits"]["cold"]["seeds"][str(s)]["test"]
            t4 = (fe["inits"]["oracle"]["seeds"][str(s)].get("test@0.25Hz") or o)["t4_pooled_mse"]
            rows.append([LABEL[fold], str(s), mi["device"], str(mi["epochs_run"]) + (" (early stop)" if
                                                                                    mi["stopped_early"] else ""),
                         str(mi["best_epoch"]), f(mi["best_val_score"], 3), f(o["pooled_mse"], 3), f(o["linf_max"]),
                         f(t4, 3) + (" (0.25 Hz)" if fold == "B_prime" else ""), f(c["pooled_mse"], 3),
                         f(c["rbi_max"])])
    L += table(hdr, rows) + [""]
    hw = []
    for fold in FOLDS:
        r = d5[fold]["inits"]["oracle"]
        a = [r["seeds"][str(s)]["test"]["pooled_mse"] for s in (0, 1, 2)]
        b = [r["seeds"][str(s)]["test"]["pooled_mse"] for s in (3, 4)]
        la = [r["seeds"][str(s)]["test"]["linf_max"] for s in (0, 1, 2)]
        lb = [r["seeds"][str(s)]["test"]["linf_max"] for s in (3, 4)]
        hw.append(f"{LABEL[fold]} CPU seeds {np.mean(a):.3f} [{min(a):.3f}, {max(a):.3f}] K² / {np.mean(la):.2f} K vs "
                  f"CUDA seeds {np.mean(b):.3f} [{min(b):.3f}, {max(b):.3f}] K² / {np.mean(lb):.2f} K")
    rb = d5["B_prime"]["inits"]["oracle"]["seeds"]
    s_max = max(rb, key=lambda s: rb[s]["test"]["linf_max"])
    wmax = d5["B_prime"]["inits"]["oracle"]["worst"]["seeds"][s_max]["test"]["pm"]
    L += ["CPU (seeds 0-2) vs CUDA (seeds 3-4), oracle pm pooled MSE / L∞: " + "; ".join(hw) + ". With 3 + 2 seeds "
          "no platform effect can be resolved; the differences are of the size of the seed spread. On B' seed "
          f"{s_max} has the largest pm L∞ of the five ({rb[s_max]['test']['linf_max']:.2f} K, {loc(wmax)}; §4), "
          "which lifts the 5-seed B' L∞ mean "
          f"({f(d5['B_prime']['inits']['oracle']['seed_mean_std']['test']['linf_max'])} K) above step 9a's "
          f"({f(ref['B_prime']['oracle']['rows']['test:linf_max']['seeds'])} K).", ""]
    # ---- 2 main tables
    L += ["## 2. Members vs 2-, 3-, 4- and 5-member ensembles, per fold and init", "",
          "Columns: 1 model = mean ± std (ddof 0) over the 5 seeds; k-of-5 = mean ± std over the C(5, k) sub-ensembles "
          "(2-of-5 and 3-of-5: 10 each; 4-of-5: the 5 leave-one-out ensembles); Δ = 5-of-5 vs 1 model; the last two "
          "columns are step 9a (seeds 0-2: 1 model and 3-of-3) quoted from `reports/step9a_ensemble.json`. pm at "
          "2 Hz; 4-target L∞ = max over targets; B' 0.25 Hz = 8-sample block means.", ""]
    for fold in FOLDS:
        for init in INITS:
            r = d5[fold]["inits"].get(init)
            if r is None:
                continue
            key = ens.subset_key(d5[fold]["members"])
            L += [f"### {LABEL[fold]}, {INIT_LABEL[init]}", ""]
            rows = []
            for sp, fld, lab in ROWS:
                if sp not in r["seed_mean_std"]:
                    continue
                nd = nd_of(fld)
                e5 = r["ensembles"][key][sp][fld]
                r9 = ref.get(fold, {}).get(init, {}).get("rows", {}).get(f"{sp}:{fld}")
                rows.append([lab, f(r["seed_mean_std"][sp][fld], nd), f(r["ens2_mean_std"][sp][fld], nd),
                             f(r["ens3_mean_std"][sp][fld], nd), f(r["ens4_mean_std"][sp][fld], nd),
                             f"**{f(e5, nd)}**", pct(e5, first(r["seed_mean_std"][sp][fld])),
                             f(r9["seeds"], nd) if r9 else "–", f(r9["ens3"], nd) if r9 else "–"])
            L += table(["metric", "1 model (5 seeds)", "2-of-5", "3-of-5", "4-of-5", "5-of-5", "Δ 5-of-5",
                        "9a: 1 model (3)", "9a: 3-of-3"], rows) + [""]
    # ---- 3 gain curve
    L += ["## 3. Gain curve: MSE vs number of members", "",
          "![gain curve](figures/step9d/gain_curve.png)", "",
          "Mean over the k-subsets (k = 1: the 5 seeds). For a quadratic score the subset mean is exactly "
          "E_k = C + (D − C)/k with D = mean member MSE and C = mean pairwise error cross-product (the ∞-member limit "
          "of exchangeable members, `thermal.eval.ensemble.mse_vs_k`); the table lists the observed means (equal to "
          "the formula to < 1e-12), C, and the share of the 1 → ∞ gain reached with 5 members (always 80 %).", ""]
    rows = []
    for fold in FOLDS:
        for init in ("oracle", "cold"):
            r = d5[fold]["inits"][init]
            for sp, fld, lab in (("test", "pooled_mse", "pm"), ("test", "t4_pooled_mse", "4-target"),
                                 ("test@0.25Hz", "t4_pooled_mse", "4-target 0.25 Hz")):
                if sp not in r["mse_vs_k"]:
                    continue
                c = r["mse_vs_k"][sp][fld]
                ob = c["observed"]
                rows.append([LABEL[fold], INIT_LABEL[init], lab, *(f(ob[str(k)], 3) for k in range(1, n + 1)),
                             f(c["C"], 3), pct(ob[str(n)], ob["1"]), pct(c["C"], ob["1"])])
    L += table(["fold", "init", "pooled MSE", *(f"k = {k}" for k in range(1, n + 1)), "∞ (C)", "5 vs 1", "∞ vs 1"],
               rows) + [""]
    rows = []
    for fold in FOLDS:
        r = d5[fold]["inits"]["oracle"]
        for fld, lab in (("linf_max", "pm L∞"), ("rbi_max", "pm robust L∞ > 20 min")):
            ks = k_summary(r, "test", fld, n)
            rows.append([LABEL[fold], lab, *(f"{ks[k][0]:.2f} [{ks[k][2]:.2f}, {ks[k][3]:.2f}]" for k in range(1, n + 1))])
    L += ["Worst case vs k (oracle; mean [min, max] over the k-subsets; no identity — L∞ is not quadratic):", ""]
    L += table(["fold", "metric", *(f"k = {k}" for k in range(1, n + 1))], rows) + [""]
    # ---- 4 worst sample
    L += ["## 4. Does the worst sample move?", "",
          "Location of the largest |ŷ − y| on the test split (profile, target: pm / sw / st / sy, time from the "
          "profile start, signed error ŷ − y in K) for every seed and for the 5-of-5 ensemble; Δ = ensemble worst "
          "minus the mean of the member worsts. \"Same event\" = same profile, member worsts within 10 min.", ""]
    L += table(["fold", "init", "metric", "members", "5-of-5", "Δ max abs error [K]", "verdict"], wrows,
               align="---|---|---|---|---|---:|---") + [""]
    q = worst_detail(d5, "B_prime", "oracle", "test@0.25Hz", "t4")
    reading = []
    for fo in ("A_prime", "B_prime"):
        v = ws[f"{fo}:oracle:test:pm"]["verdict"]
        reading.append(f"{LABEL[fo]} oracle: {v} (profile {wd[fo]['pid']}, ensemble {wd[fo]['ens_abs']:.2f} K vs "
                       f"member mean {wd[fo]['member_abs_mean']:.2f} K)")
    L += ["Reading: " + "; ".join(reading) + " — a systematic error (A': the 74 label dip that §27 flags as likely "
          "telemetry; B': the warm start of 72) that averaging cannot shrink, the ensemble value being the member "
          f"mean. C oracle: {ws['C:oracle:test:pm']['verdict']} — the zero-state lsq start transient of §27 finding 1 "
          f"({wd['C']['t_lo']:.0f}-{wd['C']['t_hi']:.0f} s); the members peak at different times, so the ensemble "
          f"worst ({wd['C']['ens_abs']:.2f} K) is below the member mean ({wd['C']['member_abs_mean']:.2f} K). Cold "
          "init: the start offsets are the same sample in every seed. B' 4-target at 0.25 Hz: the worst is the "
          f"{q['target'].replace('_', ' ')} in profile {q['pid']} (members {q['t_lo'] / 3600:.2f}-"
          f"{q['t_hi'] / 3600:.2f} h; {ws['B_prime:oracle:test@0.25Hz:t4']['verdict']}); there the ensemble gains "
          f"({q['ens_abs']:.2f} vs {q['member_abs_mean']:.2f} K member mean).", ""]
    # ---- 5 per profile
    L += ["## 5. Per profile (test, pm, 2 Hz)", "",
          "Seeds: mean ± std over the 5 seeds; ens: the 5-of-5 ensemble. Per-seed values are in the JSON "
          "(`seed_per_profile`, `ensembles.m01234.per_profile`).", ""]
    rows = []
    for fold in FOLDS:
        fe = d5[fold]
        key = ens.subset_key(fe["members"])
        for init in ("oracle", "cold"):
            r = fe["inits"][init]
            pids = sorted(r["ensembles"][key]["per_profile"]["mse"], key=int)
            for p in pids:
                cells = [LABEL[fold], INIT_LABEL[init], p, fe["start_class"][p]]
                for m, nd in (("mse", 3), ("linf", 2), ("linf_robust_after_burn_in", 2)):
                    v = np.array([r["seed_per_profile"][str(s)][m][p] for s in fe["members"]])
                    cells += [f"{v.mean():.{nd}f} ± {v.std():.{nd}f}", f(r["ensembles"][key]["per_profile"][m][p], nd)]
                rows.append(cells)
    L += table(["fold", "init", "profile", "start class", "MSE seeds", "MSE ens", "L∞ seeds", "L∞ ens",
                "robust L∞ > 20 min seeds", "ens"], rows) + [""]
    # ---- 6 early stops
    L += ["## 6. The early stops", "",
          "Rule (plan §17, §20; `train.loop.fit`): every 5 epochs the EMA weights are scored on the validation "
          "profiles (score = mean + 0.5 max of the pm robust L∞ after the 20-min burn-in), training stops after 20 "
          "evaluations (100 epochs) without improvement but not before epoch 100, and the best EMA weights are "
          "restored. Replaying `EarlyStopper` on the logged scores reproduces every stop.", "",
          correction_line(d5, es_list), ""]
    for es in es_list:
        fo = es["fold"]
        L += [f"### {LABEL[fo]} seed {es['early_stopped_seed']}", "",
              f"![early stop](figures/step9d/early_stop_{fo}_s{es['early_stopped_seed']}.png)", ""]
        rows = []
        for s, p in es["per_seed"].items():
            rows.append([f"s{s}", p["device"], str(p["epochs_run"]), str(p["best_epoch"]), f(p["best_val_score"], 3),
                         f(p["best_val_score_up_to_stop_epoch"], 3),
                         f"{p['val_gain_after_stop_epoch_pct']:.2f} %" if p["epochs_run"] > es["stop_epoch"] + 1
                         else "–", f(p["val_mse_at_stop_epoch"], 3), f(p["val_mse_at_best_epoch"], 3),
                         f"{p['val_mse_change_stop_to_best_pct']:+.1f} %",
                         f"{p['train_loss_drop_after_stop_epoch_pct']:.1f} %" if p["epochs_run"] > es["stop_epoch"] + 1
                         else "–", str(p["replay"]["longest_bad_run"]),
                         str(p["replay"]["stop_epoch"] + 1) if p["replay"]["stop_epoch"] is not None else "–"])
        L += table(["seed", "device", "epochs run", "best epoch", "best val score [K]",
                    f"best val score up to epoch {es['stop_epoch'] + 1}", "val score gain after that epoch",
                    f"val pm MSE at epoch {es['stop_epoch'] + 1}", "val pm MSE at the restored best epoch",
                    "change", "training-loss drop after that epoch",
                    "longest run w/o improvement (evals)", "replayed stop"], rows) + [""]
        rows = []
        for key, lab in (("oracle:test:pooled_mse", "oracle pm pooled MSE [K²]"), ("oracle:test:linf_max",
                                                                                   "oracle pm L∞ [K]"),
                         ("oracle:test:rbi_max", "oracle pm robust L∞ > 20 min [K]"),
                         ("oracle:test:t4_pooled_mse", "oracle 4-target MSE [K²]"),
                         ("oracle:test@0.25Hz:t4_pooled_mse", "oracle 4-target MSE 0.25 Hz [K²]"),
                         ("oracle:test@0.25Hz:t4_linf_max", "oracle 4-target L∞ 0.25 Hz [K]"),
                         ("cold:test:pooled_mse", "cold pm pooled MSE [K²]"), ("cold:test:rbi_max",
                                                                             "cold pm robust L∞ > 20 min [K]")):
            if key not in es["tests"]:
                continue
            t = es["tests"][key]
            nd = nd_of(key)
            rows.append([lab, f"**{f(t['early_stopped'], nd)}**", f(t["others_mean_std"], nd),
                         f"[{t['others_min_max'][0]:.{nd}f}, {t['others_min_max'][1]:.{nd}f}]",
                         f"{t['rank_of_early_stopped']} / {n}", f(t["ens_all"], nd),
                         f(t["ens_without_early_stopped"], nd), f(t["loo_mean"], nd)])
        L += table(["test metric (best-epoch weights)", f"s{es['early_stopped_seed']} (early stop)",
                    "other 4 seeds", "range of the other 4", "rank (1 = best)", "5-of-5",
                    f"4-of-5 without s{es['early_stopped_seed']}", "mean of the 5 LOO 4-of-5"], rows) + [""]
        bo = [p["best_epoch"] for s, p in es["per_seed"].items() if s != es["early_stopped_seed"]]
        L += [f"LR at the stop epoch {es['lr_at_stop_epoch']:.2e} (cosine to {es['min_lr']:.0e} at epoch 800): the "
              f"stop cut the low-LR tail in which the other seeds found their best epochs ({min(bo)}-{max(bo)}). "
              + es["detail"], ""]
    g_all = [x for es in es_list for x in es["others_val_gain_after_stop_epoch_pct"]]
    n_es = sum(bool(v["stopped_early"]) for fo in FOLDS for v in d5[fo]["member_info"].values())
    n_runs = sum(len(d5[fo]["member_info"]) for fo in FOLDS)
    L += ["**Verdict.** " + " ".join(es["verdict"] for es in es_list) + " With patience 20 under a cosine schedule "
          f"that ends at epoch 800, the seeds that kept training gained {min(g_all):.1f}-{max(g_all):.1f} % of "
          f"validation score after the stop epochs; with {n_es} of {n_runs} headline runs stopping early, a rule that "
          "never stops inside the final LR decay (e.g. min_epochs = epochs for the headline recipe, keeping the "
          "best-epoch restore) would remove the asymmetry at no accuracy risk — a proposal, not adopted here. "
          "**The 5-of-5 ensemble stays the reported number**: a 4-of-5 that drops a member because its *test* numbers "
          "are the worst (e.g. B' without s3) would be selection on test; acting on the B' s3 finding needs a "
          "same-seed rerun to 800 epochs or the min_epochs rule applied prospectively.", ""]
    # ---- 7 cost, 8 caveats, 9 reproduce
    L += ["## 7. Ensemble cost on the MCU", "",
          *table(["members", "parameters", "state values (fp64)", "MACs per 0.5-s step", "time per step (fp32 cell)"],
                 [[str(m), f"{m * 1355:,}", str(m * 73), f"≈ {3 * m} k", f"≈ {m * MS_PER_CELL:.2f} ms"]
                  for m in range(1, n + 1)]), "",
          "From `mcu_cost` in the JSON and the measured 0.39 ms per fp32 cell (plan §22); every member keeps its own "
          "state, outputs are averaged, no new state.", ""]
    L += ["## 8. Caveats, deviations, what was not done", "",
          "* **Mixed hardware.** Seeds 0-2 were trained on the M4 CPU, seeds 3-4 on the RTX 5060 Ti with CUDA (same "
          "code; the config check finds no differing setting; CPU vs CUDA agreed to 1e-4 K over 55 epochs on the "
          "step-10 check). Same seed ≠ same floating-point path, so seeds 3-4 are new seeds, not replays.",
          "* **Init rules.** Only oracle (lsq), oracle-pm and cold are evaluated: the running-start rules "
          "(`oracle-run`, `oracle-run-steady`) exist for seeds 0-2 only (`scripts/09_running_start.py` needs the "
          "model; not run for seeds 3-4).",
          "* **Run-folder name.** `ens__v3d-v1-m01234__<fold>__…` on every fold as the brief asks (fold C's members "
          "are the `v3-dense` step-3 runs — the same model as `v3d-v1`; the step-9a fold-C folders are named "
          "`ens__v3-dense-m012__C__…`). The member arm is recorded as `member_arm` in the JSON.",
          "* **Early stops.** No test curve over epochs exists (`log.csv` logs validation only; no per-epoch "
          "checkpoints), so the cost of stopping is judged across seeds, not by a counterfactual of the same seed. A "
          "same-seed rerun to 800 epochs without early stopping (training time of the 800-epoch members: "
          f"{train_hours(d5, 'cpu')} on the M4 CPU, {train_hours(d5, 'cuda')} on the GPU PC) would answer it directly; "
          "not run (CPU-only brief, and it would not reproduce the CUDA trajectory bit for bit).",
          "* The 5 seeds are 5 draws: the std over sub-ensembles is not an independent-sample error bar (the subsets "
          "share members).", ""]
    L += ["## 9. Reproduce", "", "```",
          "python -I scripts/09_ensemble.py --seeds 0 1 2 3 4 --arm v3d-v1   # ≈ 20 s: JSON + 9 ens__ folders",
          "python -I scripts/09_ensemble5_report.py                          # this file + figures",
          "python -I scripts/09_ensemble.py --no-runs --out /tmp/x.json      # default 3-seed path = step 9a JSON",
          "```", "", "Figures: " + ", ".join(f"`{p}`" for p in figs) + ".", ""]
    return "\n".join(L)


#: headline test metrics of the early-stop verdict (oracle = lsq): (key in ``tests``, label)
VERDICT_METRICS: tuple[tuple[str, str], ...] = (
    ("oracle:test:pooled_mse", "pm MSE"), ("oracle:test:linf_max", "pm L∞"),
    ("oracle:test:rbi_max", "pm robust L∞ > 20 min"), ("oracle:test:t4_pooled_mse", "4-target MSE"),
    ("oracle:test@0.25Hz:t4_pooled_mse", "0.25-Hz 4-target MSE"))
#: relative change of the ensemble below which leaving the early-stopped seed out counts as neutral
ENS_TOL = 0.005


def verdict_of(es: dict[str, Any]) -> tuple[str, str]:
    """Verdict + detail from the numbers. Criteria: (1) the early-stopped seed's best-epoch test numbers against the
    range of the other four seeds on the headline metrics (``VERDICT_METRICS``); (2) its excess over the other seeds'
    mean compared with the largest such excess of any seed that kept training (leave-one-out over the others, same
    metrics) - a weak seed is not evidence of an early-stop cost unless it is weaker than seeds that ran to the end
    can be; (3) the ensemble with vs without it (neutral within ``ENS_TOL``)."""
    t = es["tests"]
    s = es["early_stopped_seed"]
    tag = f"{LABEL[es['fold']]} s{s}"
    mets = [(k, lab) for k, lab in VERDICT_METRICS if k in t]
    worse, worse_labs, ranks, excess = [], [], [], {}
    for k, lab in mets:
        x = t[k]
        nd = nd_of(k)
        ranks.append(f"{lab} {x['rank_of_early_stopped']}/5")
        excess[lab] = 100.0 * (x["early_stopped"] - x["others_mean_std"][0]) / x["others_mean_std"][0]
        if x["early_stopped"] > x["others_min_max"][1]:
            worse_labs.append(lab)
            worse.append(f"{lab} {x['early_stopped']:.{nd}f} vs [{x['others_min_max'][0]:.{nd}f}, "
                         f"{x['others_min_max'][1]:.{nd}f}] ({excess[lab]:+.1f} % over their mean)")
    # per metric: the largest excess of a seed that kept training over the remaining ones (early stopper excluded)
    others = [o for o in es["per_seed"] if o != s]
    oth_max: dict[str, tuple[float, int]] = {}
    for k, lab in mets:
        vals = t[k]["per_seed"]
        oth_max[lab] = max((100.0 * (vals[o] - np.mean([vals[r] for r in others if r != o]))
                            / np.mean([vals[r] for r in others if r != o]), o) for o in others)
    ens_parts = []
    for k, lab in mets:
        if "MSE" not in lab:
            continue
        w, wo = t[k]["ens_all"], t[k]["ens_without_early_stopped"]
        rel = (w - wo) / wo
        eff = "neutral" if abs(rel) < ENS_TOL else ("helps" if rel < 0 else "hurts")
        ens_parts.append(f"{lab} {wo:.3f} → {w:.3f} ({eff})")
    g, dr = es["others_val_gain_after_stop_epoch_pct"], es["others_train_loss_drop_after_stop_epoch_pct"]
    later = [o for o in others if es["per_seed"][o]["epochs_run"] > es["stop_epoch"] + 1]
    detail = (f"After epoch {es['stop_epoch'] + 1} the seeds that kept training improved their best validation score "
              f"by {g[0]:.1f}-{g[1]:.1f} % and lowered their training loss (all four targets, 20-epoch means) by "
              f"{dr[0]:.1f}-{dr[1]:.1f} %; at the stop epoch s{s}'s training loss "
              f"({es['per_seed'][s]['train_loss_20ep_at_stop_epoch']:.3f}) was in line with theirs at the same epoch "
              f"({min(es['per_seed'][o]['train_loss_20ep_at_stop_epoch'] for o in others):.3f}-"
              f"{max(es['per_seed'][o]['train_loss_20ep_at_stop_epoch'] for o in others):.3f}). The restored weights "
              f"(best composite score, epoch {es['best_epoch']}) have validation pm MSE "
              f"{es['per_seed'][s]['val_mse_at_best_epoch']:.3f} vs {es['per_seed'][s]['val_mse_at_stop_epoch']:.3f} "
              f"at the stop ({es['per_seed'][s]['val_mse_change_stop_to_best_pct']:+.1f} %"
              + ("): the L∞-based score plateaued while the MSE kept falling"
                 if es['per_seed'][s]['val_mse_change_stop_to_best_pct'] > 0 else ")")
              + f"; the other seeds' validation pm MSE changed by "
              f"{min(es['per_seed'][o]['val_mse_change_stop_to_best_pct'] for o in later):+.1f} … "
              f"{max(es['per_seed'][o]['val_mse_change_stop_to_best_pct'] for o in later):+.1f} % from that epoch to "
              f"their restored best epoch. Its best validation "
              f"score {es['per_seed'][s]['best_val_score']:.3f} K ranks "
              f"{1 + sum(p['best_val_score'] < es['per_seed'][s]['best_val_score'] for p in es['per_seed'].values())}"
              f" of 5. Test ranks (1 = best): {', '.join(ranks)}"
              + (f"; its pm L∞ sample is {loc(es['worst_pm'])} (profile, target, time, signed error)"
                 if es.get("worst_pm") else "") + f". Ensemble without → with s{s}: "
              f"{'; '.join(ens_parts)}.")
    if not worse:
        v = (f"**{tag}: no measurable cost** — inside the other four seeds' range on every headline test metric, "
             f"ensemble effect {'; '.join(ens_parts)}. The tail gain the other seeds made ({g[0]:.1f}-{g[1]:.1f} % "
             f"validation score) is below the seed spread.")
    else:
        cmp = [f"{lab} {excess[lab]:+.1f} % vs {oth_max[lab][0]:+.1f} % (s{oth_max[lab][1]})" for lab in worse_labs]
        beyond = [lab for lab in worse_labs if excess[lab] > oth_max[lab][0]]
        head = (f"probable small cost on {', '.join(beyond)}, not proven" if beyond else
                "possibly a small cost, not separable from seed variation")
        v = (f"**{tag}: {head}** — it is the weakest of the five "
             f"on {'; '.join(worse)}, inside the range on the rest. Compared with the largest excess that a seed "
             f"which kept training shows over the remaining ones on the same metric: {'; '.join(cmp)}"
             + (f" — beyond what the other seeds show on {', '.join(beyond)}. " if beyond else
                " — within what the other seeds show. ")
             + f"The missing low-LR tail plausibly explains part of it (the other seeds' training loss fell "
             f"{dr[0]:.1f}-{dr[1]:.1f} % after this epoch), but without a test curve over epochs or a same-seed rerun "
             f"to 800 epochs the data cannot attribute it to the stop. Ensemble effect: {'; '.join(ens_parts)}.")
    return v, detail


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default=str(REPO_ROOT / "reports" / "step9d_ensemble5.json"))
    ap.add_argument("--ref", default=str(REPO_ROOT / "reports" / "step9a_ensemble.json"))
    ap.add_argument("--md", default=str(REPO_ROOT / "reports" / "step9d_ensemble5.md"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    jp = Path(args.json)
    d5 = json.loads(jp.read_text(encoding="utf-8"))
    e9a = json.loads(Path(args.ref).read_text(encoding="utf-8"))
    ref = step9a_reference(e9a)
    es_list = []
    for fold, s_es, s_ref in EARLY_STOPS:
        es = early_stop_analysis(d5, fold, s_es, s_ref)
        es["worst_pm"] = d5[fold]["inits"]["oracle"]["worst"]["seeds"][str(s_es)]["test"]["pm"]
        es["verdict"], es["detail"] = verdict_of(es)
        es_list.append(es)
    figs: list[str] = []
    if not args.no_figures:
        p = FIG / "gain_curve.png"
        fig_gain_curve(d5, e9a, p)
        figs.append(str(p.relative_to(REPO_ROOT)))
        for es in es_list:
            p = FIG / f"early_stop_{es['fold']}_s{es['early_stopped_seed']}.png"
            fig_early_stop(d5, es, p)
            figs.append(str(p.relative_to(REPO_ROOT)))
    d5["step9a_reference"] = ref
    d5["early_stop"] = {f"{es['fold']}_s{es['early_stopped_seed']}": es for es in es_list}
    _, d5["worst_summary"] = worst_rows(d5)
    jp.write_text(json.dumps(_jsonable(d5), indent=1) + "\n", encoding="utf-8")
    Path(args.md).write_text(render(d5, e9a, ref, es_list, figs), encoding="utf-8")
    print(f"wrote {args.md}, {jp} (+ step9a_reference, early_stop, worst_summary), {len(figs)} figures")
    for es in es_list:
        print(es["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
