"""Step 4b: loss versions on the default model ``sfan_v3d`` (fold C) -> ``reports/step4b_tables.md`` (+ ``.json``)
and the figures in ``reports/figures/step4b/``.

    python -I scripts/04_collect_results.py [--root reports/runs] [--out reports/step4b_tables.md] [--fig-dir DIR]

Runs (``reports/runs/``, ``thermal.train.sfan_runner``): arm V1 = the step-3 ``v3-dense`` runs (same model config,
preset-V1 loss, 800 epochs); every other arm = a ``v3d-*`` variant of ``sfan_runner.STEP4B_LOSSES`` (or a later
``v3d-*`` combination, labelled from its loss config). Each run has three evaluation folders: ``oracle`` (rule lsq),
``oracle-pm`` (rule pm) and ``cold``.

Tables (fold C, test G = {16, 20, 48, 53, 60}, rotor pm; mean ± std over seeds, std with ddof 0):
headline per init protocol (step-1/2b columns: pooled MSE, MAE, L∞ raw / robust / after burn-in, max under-prediction,
|e| at argmax y, mean |e| over the top-5 % of y, shares > 2.5 / 5 K, 5-min filtered L∞), cold per start class,
per profile, the selection rule, the pooled |e| distribution (p99, p99.9, max) and the **paired per-seed comparison
against V1** (same seed -> same initial weights, augmentation draws and lane order; only the loss differs, so the
per-seed difference cancels the seed noise of the initialisation / data order).

Selection rule: mean over {58, 71} of the cold-init pm robust L∞ after the 20-min burn-in, per seed
then averaged; ties (< 0.1 K) broken by the cold pooled pm MSE over {58, 71}.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from thermal.data.load import REPO_ROOT
from thermal.eval.metrics import compute_spike_mask, median5
from thermal.eval.report import Run, headline, load_run, per_profile_table
from thermal.eval.report import markdown_table as _markdown_table
from thermal.train.logging import RUNS_DIR, run_complete

REF = "v3-dense"
#: arm variant -> label (order = table order); unknown v3d-* variants are appended with their loss name.
ARMS: dict[str, str] = {
    "v3-dense": "V1 (λ2 0.1, top-2 %) [step-3 v3-dense]",
    "v3d-mse": "plain MSE",
    "v3d-v4": "V1 + V4 (one-pole error, λ4 0.5)",
    "v3d-v2hot": "V2 hot-region weights (mean head)",
    "v3d-dro": "V1 + group-DRO (η 0.25 / K)",
    "v3d-l005": "V1, λ2 0.05",
    "v3d-l02": "V1, λ2 0.2",
    "v3d-top5": "V1, top-5 %",
    "v3d-lse": "V1, LSE smooth max (β 0.5→4 / K)",
    "v3d-strong": "V1, strong (λ2 0.5, top-1 %)",
    "v3d-v4dro": "V1 + V4 + DRO (combination probe)",
}
MAIN_ARMS: tuple[str, ...] = ("v3-dense", "v3d-mse", "v3d-v4", "v3d-v2hot", "v3d-dro")
INITS: tuple[str, ...] = ("oracle", "oracle-pm", "cold")
INIT_TEXT = {"oracle": "oracle init (rule lsq)", "oracle-pm": "oracle init (rule pm)", "cold": "cold init"}
WARMUP_EPOCHS = 10
BURN_IN_STEPS = 2400

#: (label, headline key, decimals, scale) -- the step-1/2b column set of the brief.
COLUMNS: tuple[tuple[str, str, int, float], ...] = (
    ("pooled MSE [K²]", "pooled_mse", 2, 1.0),
    ("MAE [K]", "mae", 2, 1.0),
    ("L∞ max", "linf_max", 2, 1.0),
    ("L∞ robust max", "rob_max", 2, 1.0),
    ("L∞ >20 min max", "bi_max", 2, 1.0),
    ("robust >20 min max", "rbi_max", 2, 1.0),
    ("robust >20 min mean", "rbi_mean", 2, 1.0),
    ("max under", "under_max", 2, 1.0),
    ("|e| at argmax y (mean)", "argmax_abs", 2, 1.0),
    ("|e| top-5 % y (mean)", "top5_mae", 2, 1.0),
    ("% >2.5 K", "gt2p5", 2, 100.0),
    ("% >5 K", "gt5", 2, 100.0),
    ("5-min filt. L∞", "f5_max", 2, 1.0),
)
CLASS_COLUMNS: tuple[tuple[str, str, int, float], ...] = (
    ("warm L∞ (48, 53)", "warm_linf", 2, 1.0),
    ("warm robust >20 min", "warm_rbi", 2, 1.0),
    ("near-coolant L∞ (16, 20, 60)", "near_coolant_linf", 2, 1.0),
    ("near-coolant robust >20 min", "near_coolant_rbi", 2, 1.0),
    ("first 20 min L∞", "first20_max", 2, 1.0),
)
#: per-seed numbers of the paired comparison: key -> (label, init, source); all lower = better.
PAIRED: dict[str, tuple[str, str, str]] = {
    "rule": ("{58,71} rule [K]", "cold", "rule"),
    "o_mse": ("oracle pooled MSE [K²]", "oracle", "pooled_mse"),
    "o_mae": ("oracle MAE", "oracle", "mae"),
    "o_linf": ("oracle L∞ max", "oracle", "linf_max"),
    "pm_linf": ("oracle (pm rule) L∞ max", "oracle-pm", "linf_max"),
    "o_rbi": ("oracle robust >20 min max", "oracle", "rbi_max"),
    "o_rbi_mean": ("oracle robust >20 min mean", "oracle", "rbi_mean"),
    "o_under": ("oracle max under", "oracle", "under_max"),
    "o_argmax": ("oracle |e| at argmax y", "oracle", "argmax_abs"),
    "o_top5": ("oracle |e| top-5 % y", "oracle", "top5_mae"),
    "o_gt2p5": ("oracle % >2.5 K", "oracle", "gt2p5"),
    "o_gt5": ("oracle % >5 K", "oracle", "gt5"),
    "o_f5": ("oracle 5-min filt. L∞", "oracle", "f5_max"),
    "o_p99": ("oracle |e| p99 (robust >20 min)", "oracle", "p99 of preds.npz"),
    "o_p999": ("oracle |e| p99.9 (robust >20 min)", "oracle", "p99.9 of preds.npz"),
    "o_gt2_bi": ("oracle % >2 K (robust >20 min, pooled)", "oracle", "preds.npz"),
    "o_gt2p5_bi": ("oracle % >2.5 K (robust >20 min, pooled)", "oracle", "preds.npz"),
    "c_mse": ("cold pooled MSE", "cold", "pooled_mse"),
    "c_rbi": ("cold robust >20 min max", "cold", "rbi_max"),
    "c_near_rbi": ("cold near-coolant robust >20 min", "cold", "near_coolant_rbi"),
    # in-sample fit on the 62 training profiles (clean inputs, oracle lsq; scripts/04_train_fit.py -> train_fit.json)
    "tr_mse": ("train pooled MSE [K²]", "oracle", "train_fit: pooled_mse"),
    "tr_rbi_max": ("train robust >20 min max", "oracle", "train_fit: rbi_max"),
    "tr_rbi_p90": ("train robust >20 min p90 over profiles", "oracle", "train_fit: rbi_p90"),
    "tr_rbi_mean": ("train robust >20 min mean", "oracle", "train_fit: rbi_mean"),
    "tr_topk2": ("train top-2 % |e| (mean over profiles)", "oracle", "train_fit: topk2_mean"),
}
TRAIN_FIT_KEYS = {"tr_mse": "pooled_mse", "tr_rbi_max": "rbi_max", "tr_rbi_p90": "rbi_p90", "tr_rbi_mean": "rbi_mean",
                  "tr_topk2": "topk2_mean"}
PAIRED_TRAIN: tuple[str, ...] = tuple(TRAIN_FIT_KEYS)
PAIRED_MAIN: tuple[str, ...] = ("rule", "o_mse", "o_mae", "o_linf", "pm_linf", "o_rbi", "o_rbi_mean", "o_under",
                                "o_argmax", "o_top5", "o_gt2p5", "o_gt5", "o_f5", "o_p99", "o_p999", "o_gt2_bi", "o_gt2p5_bi",
                                "c_mse", "c_rbi",
                                "c_near_rbi")
SCALE = {"o_gt2p5": 100.0, "o_gt5": 100.0, "o_gt2_bi": 100.0, "o_gt2p5_bi": 100.0}
PAIRED_FIG: tuple[str, ...] = ("rule", "o_mse", "o_rbi", "o_p999", "o_under", "o_top5", "o_gt2p5", "o_f5", "c_mse",
                               "c_rbi", "c_near_rbi", "pm_linf")


def markdown_table(header: Sequence[str], rows, align: str | None = None) -> str:
    """``report.markdown_table`` with '|' escaped in the header and cells (labels such as |e| would split cells)."""
    esc = lambda x: str(x).replace("|", "\\|")  # noqa: E731
    return _markdown_table([esc(h) for h in header], [[esc(c) for c in r] for r in rows], align)


# ----------------------------------------------------------------------------------------------
# run discovery
# ----------------------------------------------------------------------------------------------
def parts(name: str) -> tuple[str, str, int]:
    """(variant, evalinit, seed) of a run folder name ``<arch>__<variant>__<fold>__<evalinit>__<dg>__s<seed>``."""
    p = name.split("__")
    return p[1], p[3], int(re.sub(r"\D", "", p[-1]) or 0)


def is_arm(variant: str) -> bool:
    """True for the step-4b arms (V1 reference + every ``v3d-*`` variant)."""
    return variant == REF or variant.startswith("v3d-")


def discover(root: Path) -> dict[str, dict[str, dict[int, Run]]]:
    """{variant: {init: {seed: Run}}} of every finished step-4b arm run under ``root`` (primary done.json present)."""
    out: dict[str, dict[str, dict[int, Run]]] = {}
    for d in sorted(Path(root).glob("sfan__*__C__*__dg-slew1__s*")):
        if not (d / "metrics.json").exists():
            continue
        v, init, seed = parts(d.name)
        if not is_arm(v) or init not in INITS:
            continue
        primary = d.parent / d.name.replace(f"__{init}__", "__oracle__")
        if not run_complete(primary, warn=True):
            continue
        out.setdefault(v, {}).setdefault(init, {})[seed] = load_run(d)
    return out


def arm_order(variants: Sequence[str]) -> list[str]:
    known = [v for v in ARMS if v in variants]
    return known + sorted(v for v in variants if v not in ARMS)


def arm_label(v: str, runs: Mapping[str, Mapping[int, Run]] | None = None) -> str:
    if v in ARMS:
        return ARMS[v]
    if runs:
        for r in next(iter(runs.values()), {}).values():
            name = (r.config.get("loss") or {}).get("name")
            if name:
                return f"{name} [{v}]"
    return v


# ----------------------------------------------------------------------------------------------
# per-run numbers
# ----------------------------------------------------------------------------------------------
def pp(run: Run, split: str, metric: str = "linf_robust_after_burn_in", target: str = "pm",
       pid: int | None = None) -> list[float]:
    df = run.per_profile
    sel = df[(df["split"] == split) & (df["target"] == target)]
    if pid is not None:
        sel = sel[sel["profile_id"] == pid]
    return sel[metric].astype(float).tolist()


def pooled_mse(run: Run, splits: Sequence[str], target: str = "pm") -> float:
    df = run.per_profile
    sel = df[df["split"].isin(splits) & (df["target"] == target)]
    return float((sel["n"] * sel["mse"]).sum() / sel["n"].sum()) if len(sel) else float("nan")


def sel_metric(cold_run: Run) -> float:
    """Selection rule of one seed: mean over {58, 71} of the cold robust L∞ after burn-in."""
    v = pp(cold_run, "hpo") + pp(cold_run, "val")
    return float(np.mean(v)) if v else float("nan")


def abs_err_quantiles(run: Run, split: str = "test", target_idx: int = 0, robust: bool = False,
                      after_burn_in: bool = False) -> dict[str, float]:
    """p99, p99.9 and max of |e| pooled over the profiles of ``split`` (preds.npz of the run), plus the sample count.

    robust: |yhat - med5(y)| with the spike steps masked (the metric of ``linf_robust``); after_burn_in: steps >= 20 min.
    """
    data = np.load(run.path / "preds.npz")
    errs = []
    for k in sorted(data.files):
        if not (k.startswith(f"{split}/") and k.endswith("/y")):
            continue
        y = np.asarray(data[k][:, target_idx], dtype=np.float64)
        yh = np.asarray(data[k[:-1] + "yhat"][:, target_idx], dtype=np.float64)
        e = np.abs(yh - (median5(y) if robust else y))
        keep = ~compute_spike_mask(y) if robust else np.ones(y.size, dtype=bool)
        if after_burn_in:
            keep[:BURN_IN_STEPS] = False
        errs.append(e[keep])
    e = np.concatenate(errs) if errs else np.zeros(0)
    if e.size == 0:
        return {"p99": float("nan"), "p99.9": float("nan"), "max": float("nan"), "gt2": float("nan"),
                "gt2p5": float("nan"), "n": 0}
    return {"p99": float(np.quantile(e, 0.99)), "p99.9": float(np.quantile(e, 0.999)), "max": float(e.max()),
            "gt2": float(np.mean(e > 2.0)), "gt2p5": float(np.mean(e > 2.5)), "n": int(e.size)}


def seed_numbers(by_init: Mapping[str, Run]) -> dict[str, float]:
    """Flat per-seed numbers of one seed of one arm: the keys of ``PAIRED`` (for the inits present) + rule extras."""
    out: dict[str, float] = {}
    hs = {init: headline(r) for init, r in by_init.items()}
    if "cold" in by_init:
        c = by_init["cold"]
        out.update({"rule": sel_metric(c), "rule_mse": pooled_mse(c, ("hpo", "val")),
                    "58": (pp(c, "hpo") or [float("nan")])[0], "71": (pp(c, "val") or [float("nan")])[0]})
    if "oracle" in by_init:
        q = abs_err_quantiles(by_init["oracle"], robust=True, after_burn_in=True)
        out["o_p99"], out["o_p999"] = q["p99"], q["p99.9"]
        out["o_gt2_bi"], out["o_gt2p5_bi"] = q["gt2"], q["gt2p5"]
        tf = train_fit(by_init["oracle"])
        for key, src in TRAIN_FIT_KEYS.items():
            out[key] = float(tf["aggregate"][src]) if tf else float("nan")
    for key, (_, init, src) in PAIRED.items():
        if key not in out and init in hs:
            out[key] = hs[init].get(src, float("nan"))
    return out


def worst_event(run: Run, split: str = "test", after_burn_in: bool = True) -> dict[str, float]:
    """Location of the largest robust |e| over the profiles of ``split``: profile, time [h], signed robust error
    (yhat - med5(y), spike steps masked; > 0 = over-prediction)."""
    data = np.load(run.path / "preds.npz")
    best = {"pid": -1, "t_h": float("nan"), "e": 0.0}
    for k in sorted(data.files):
        if not (k.startswith(f"{split}/") and k.endswith("/y")):
            continue
        y = np.asarray(data[k][:, 0], dtype=np.float64)
        e = np.asarray(data[k[:-1] + "yhat"][:, 0], dtype=np.float64) - median5(y)
        e[compute_spike_mask(y)] = 0.0
        if after_burn_in:
            e[:BURN_IN_STEPS] = 0.0
        i = int(np.argmax(np.abs(e)))
        if abs(e[i]) > abs(best["e"]):
            best = {"pid": int(k.split("/")[1][1:]), "t_h": i * 0.5 / 3600.0, "e": float(e[i])}
    return best


def worst_table(runs, arms: Sequence[str]) -> str:
    rows = []
    for v in arms:
        for init in ("oracle", "cold"):
            ev = [(s, worst_event(r)) for s, r in sorted(runs[v].get(init, {}).items())]
            if ev:
                rows.append([arm_label(v, runs[v]), init, "; ".join(f"s{s}: p{w['pid']} t {w['t_h']:.2f} h e {w['e']:+.2f} K"
                                                                     for s, w in ev)])
    return markdown_table(["arm", "init", "worst robust error after burn-in on test G (profile, time, signed e)"], rows,
                          align="lll")


def train_fit(run: Run) -> dict[str, Any] | None:
    """``train_fit.json`` of a primary run folder (``scripts/04_train_fit.py``) or None."""
    p = run.path / "train_fit.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def paired_diff(arm: Mapping[int, float], ref: Mapping[int, float]) -> dict[str, Any]:
    """Paired per-seed difference arm - ref over the seeds present in both (lower = better for the arm if < 0).

    Returns {seeds, diffs, mean, std (ddof 0), n, n_better (d < 0), n_worse (d > 0)}; NaN mean for no common seed."""
    seeds = sorted(s for s in arm if s in ref and math.isfinite(arm[s]) and math.isfinite(ref[s]))
    d = np.array([arm[s] - ref[s] for s in seeds], dtype=np.float64)
    return {"seeds": seeds, "diffs": d.tolist(), "n": int(d.size),
            "mean": float(d.mean()) if d.size else float("nan"),
            "std": float(d.std()) if d.size > 1 else float("nan"),
            "n_better": int((d < 0).sum()), "n_worse": int((d > 0).sum())}


def fmt_paired(p: Mapping[str, Any], nd: int = 2, scale: float = 1.0) -> str:
    if not p["n"]:
        return "-"
    m = p["mean"] * scale
    s = "" if not math.isfinite(p["std"]) else f" ± {p['std'] * scale:.{nd}f}"
    return f"{m:+.{nd}f}{s} ({p['n_better']}/{p['n']})"


def warmup_identity(run: Run, ref: Run, epochs: int = WARMUP_EPOCHS) -> float:
    """Max |train_loss(run) - train_loss(ref)| over the warm-up epochs (base term only in every arm -> 0 if the
    pairing holds: same init, data, augmentation and code)."""
    import pandas as pd

    a, b = pd.read_csv(run.path / "log.csv"), pd.read_csv(ref.path / "log.csv")
    a, b = a[a["epoch"] < epochs].set_index("epoch"), b[b["epoch"] < epochs].set_index("epoch")
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return float("nan")
    return float(np.max(np.abs(a.loc[common, "train_loss"].to_numpy() - b.loc[common, "train_loss"].to_numpy())))


def provenance(run: Run) -> dict[str, str]:
    """sha1 per source file from the '# provenance' block of the job's stdout.txt (step-4b runner)."""
    p = run.path / "stdout.txt"
    out: dict[str, str] = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines()[:40]:
        m = re.match(r"#\s+([0-9a-f]{40})\s+(\S+)", line)
        if m:
            out[m.group(2)] = m.group(1)
    return out


def read_terms(run: Run):
    import pandas as pd

    p = run.path / "train_terms.csv"
    return pd.read_csv(p) if p.exists() else None


# ----------------------------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------------------------
def _ms(vals: Sequence[float], nd: int = 2, scale: float = 1.0) -> str:
    v = np.asarray([x * scale for x in vals if x is not None and math.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return "-"
    return f"{v.mean():.{nd}f}" if v.size == 1 else f"{v.mean():.{nd}f} ± {v.std():.{nd}f}"


def headline_table(runs, arms: Sequence[str], init: str, columns=COLUMNS) -> str:
    rows = []
    for v in arms:
        rs = runs[v].get(init, {})
        if not rs:
            continue
        hs = [headline(r) for _, r in sorted(rs.items())]
        rows.append([arm_label(v, runs[v]), str(len(hs))] + [_ms([h[k] for h in hs], nd, sc) for _, k, nd, sc in columns])
    return markdown_table(["arm", "seeds"] + [c[0] for c in columns], rows)


def rule_table(runs, arms: Sequence[str]) -> tuple[str, dict[str, Any]]:
    rows, summ = [], {}
    for v in arms:
        rs = runs[v].get("cold", {})
        if not rs:
            continue
        per = {s: seed_numbers({"cold": r}) for s, r in sorted(rs.items())}
        rule = [p["rule"] for p in per.values()]
        rmse = [p["rule_mse"] for p in per.values()]
        summ[v] = {"rule": float(np.mean(rule)), "rule_std": float(np.std(rule)), "rule_mse": float(np.mean(rmse)),
                   "seeds": sorted(per), "per_seed": {s: p["rule"] for s, p in per.items()}}
        rows.append([arm_label(v, runs[v]), str(len(per)), _ms([p["58"] for p in per.values()]),
                     _ms([p["71"] for p in per.values()]), _ms(rule), _ms(rmse),
                     " / ".join(f"s{s} {p['rule']:.2f}" for s, p in per.items())])
    ranked = sorted(summ, key=lambda v: (summ[v]["rule"], summ[v]["rule_mse"]))
    verdict: dict[str, Any] = {"ranking": ranked}

    def pick(cands: list[str]) -> tuple[str | None, list[str]]:
        """Lowest rule; arms within 0.1 K of it are decided by the {58,71} cold pooled MSE."""
        if not cands:
            return None, []
        ties = [v for v in cands[1:] if summ[v]["rule"] - summ[cands[0]]["rule"] < 0.1]
        return (min([cands[0]] + ties, key=lambda v: summ[v]["rule_mse"]) if ties else cands[0],
                [cands[0]] + ties if ties else [])

    if ranked:
        n_max = max(len(summ[v]["seeds"]) for v in ranked)
        # the verdict compares like with like: only the arms with the largest seed count
        verdict["winner"], tb = pick([v for v in ranked if len(summ[v]["seeds"]) == n_max])
        verdict["winner_seeds"] = n_max
        if tb:
            verdict["tie_broken_by_mse"] = tb
        verdict["winner_any_seeds"], tb_any = pick(ranked)
        if tb_any:
            verdict["tie_broken_by_mse_any_seeds"] = tb_any
        verdict["winner_3seed"] = pick([v for v in ranked if len(summ[v]["seeds"]) >= 3])[0]
    for i, v in enumerate(ranked):
        for r in rows:
            if r[0] == arm_label(v, runs[v]):
                r.append(str(i + 1))
    table = markdown_table(["arm", "seeds", "58 cold robust >20 min", "71 cold robust >20 min", "{58,71} rule [K]",
                            "{58,71} cold pooled MSE [K²]", "per seed", "rank"], rows)
    return table, {"summary": summ, **verdict}


def quantile_table(runs, arms: Sequence[str]) -> tuple[str, dict[str, Any]]:
    specs = (("oracle", False, False, "oracle raw"), ("oracle", True, True, "oracle robust >20 min"),
             ("oracle-pm", True, False, "oracle (pm rule) robust"), ("cold", True, True, "cold robust >20 min"))
    rows, out = [], {}
    for v in arms:
        cells = [arm_label(v, runs[v])]
        out[v] = {}
        n = 0
        for init, rob, bi, tag in specs:
            rs = runs[v].get(init, {})
            qs = [abs_err_quantiles(r, robust=rob, after_burn_in=bi) for _, r in sorted(rs.items())]
            n = max(n, len(qs))
            out[v][tag] = {k: [q[k] for q in qs] for k in ("p99", "p99.9", "max")} if qs else {}
            for k in ("p99", "p99.9", "max"):
                cells.append(_ms([q[k] for q in qs]) if qs else "-")
        rows.append(cells[:1] + [str(n)] + cells[1:])
    header = ["arm", "seeds"]
    for _, _, _, tag in specs:
        header += [f"{tag} p99", f"{tag} p99.9", f"{tag} max"]
    return markdown_table(header, rows), out


def paired_table(runs, arms: Sequence[str], keys: Sequence[str] = PAIRED_MAIN) -> tuple[str, dict[str, Any]]:
    by_seed: dict[str, dict[int, dict[str, float]]] = {}
    for v in arms:
        seeds = sorted(set().union(*[set(runs[v].get(i, {})) for i in INITS]))
        by_seed[v] = {s: seed_numbers({i: runs[v][i][s] for i in INITS if s in runs[v].get(i, {})}) for s in seeds}
    out: dict[str, Any] = {"per_seed": by_seed, "diff": {}}
    ref = by_seed.get(REF, {})
    rows = []
    if ref:
        rows.append(["V1 seed spread (std over seeds, ddof 0)", str(len(ref))] +
                    [f"{np.std([ref[s][k] for s in ref]) * SCALE.get(k, 1.0):.2f}" for k in keys])
    for v in arms:
        if v == REF:
            continue
        diffs = {k: paired_diff({s: d[k] for s, d in by_seed[v].items() if k in d},
                                {s: d[k] for s, d in ref.items() if k in d}) for k in keys}
        out["diff"][v] = diffs
        n = max((p["n"] for p in diffs.values()), default=0)
        rows.append([arm_label(v, runs[v]), str(n)] + [fmt_paired(diffs[k], 2, SCALE.get(k, 1.0)) for k in keys])
    header = ["arm − V1 (same seed)", "seeds"] + [PAIRED[k][0] for k in keys]
    return markdown_table(header, rows), out


def status_table(runs, arms: Sequence[str]) -> tuple[str, dict[str, Any]]:
    rows, info = [], {}
    ref = runs.get(REF, {}).get("oracle", {})
    for v in arms:
        rs = runs[v].get("oracle", {})
        for s, r in sorted(rs.items()):
            wid = warmup_identity(r, ref[s]) if (v != REF and s in ref) else float("nan")
            prov = provenance(r)
            sha = prov.get("src/thermal/models/sfan.py", "")[:10] or "-"
            m = r.metrics
            info[f"{v}/s{s}"] = {"best_epoch": m.get("best_epoch"), "epochs_run": m.get("epochs_run"),
                                 "train_time_s": m.get("train_time_s"), "warmup_identity_max_abs": wid,
                                 "sfan_sha1": prov.get("src/thermal/models/sfan.py"), "loss_version": m.get("loss_version")}
            rows.append([arm_label(v, runs[v]), f"s{s}", str(m.get("loss_version")), f"{m.get('best_epoch')}",
                         f"{m.get('epochs_run')}", f"{float(m.get('train_time_s') or float('nan')) / 60:.0f}",
                         f"{float(m.get('epoch_time_s_median') or float('nan')):.2f}",
                         "-" if not math.isfinite(wid) else f"{wid:.3g}", sha])
    return markdown_table(["arm", "seed", "loss version", "best epoch", "epochs run", "train [min]", "s / epoch",
                           "warm-up identity vs V1 (max |Δ loss|, epochs 0-9)", "sfan.py sha1"], rows), info


def train_fit_table(runs, arms: Sequence[str]) -> str:
    rows = []
    for v in arms:
        tfs = [tf for _, r in sorted(runs[v].get("oracle", {}).items()) if (tf := train_fit(r))]
        if not tfs:
            continue
        a = [tf["aggregate"] for tf in tfs]
        worst = ", ".join(str(x["worst_profile"]) for x in a)
        rows.append([arm_label(v, runs[v]), str(len(a))] +
                    [_ms([x[k] for x in a]) for k in ("pooled_mse", "mae_mean", "rbi_max", "rbi_p90", "rbi_mean",
                                                       "linf_robust_max", "max_under", "topk2_mean", "topk2_max")] + [worst])
    return markdown_table(["arm", "seeds", "train pooled MSE [K²]", "MAE (mean over profiles)", "robust >20 min max",
                           "robust >20 min p90", "robust >20 min mean", "robust max (incl. start)", "max under",
                           "top-2 % |e| mean", "top-2 % |e| max", "worst profile per seed"], rows)


def terms_table(runs, arms: Sequence[str], last: int = 50) -> str:
    """Mean of the logged training components over the last ``last`` epochs (seed mean)."""
    keys = [("pm/mse_k2", "pm MSE [K²]"), ("pm/mae_k", "pm MAE [K]"), ("pm/sm_k", "pm SM (arm's own) [K]"),
            ("pm/linf_max_k", "pm batch L∞ max [K]"), ("pm/ebar_ms_k2", "pm mean ē² [K²]"), ("pm/ebar_sm_k", "pm SM(|ē|) [K]"),
            ("dro/q_max", "DRO q max"), ("dro/q_min", "DRO q min"), ("weights/mean", "hot weights mean"),
            ("beta_per_k", "β [1/K]")]
    rows = []
    for v in arms:
        vals: dict[str, list[float]] = {k: [] for k, _ in keys}
        for _, r in sorted(runs[v].get("oracle", {}).items()):
            df = read_terms(r)
            if df is None:
                continue
            tail = df[df["epoch"] >= df["epoch"].max() - last + 1]
            for k, _ in keys:
                if k in tail:
                    vals[k].append(float(tail[k].mean()))
        rows.append([arm_label(v, runs[v])] + [_ms(vals[k]) for k, _ in keys])
    return markdown_table(["arm"] + [lab for _, lab in keys], rows)


# ----------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------
def _smooth(x: np.ndarray, w: int = 10) -> np.ndarray:
    if len(x) < w:
        return x
    k = np.ones(w) / w
    return np.convolve(np.pad(x, (w - 1, 0), mode="edge"), k, mode="valid")


def fig_train_curves(runs, arms: Sequence[str], path: Path) -> None:
    """Overlay of the logged training components (seed 0 of every arm, 10-epoch running mean) + validation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    panels = [("pm/mse_k2", "pm MSE [K²] (train, augmented)", True), ("pm/mae_k", "pm MAE [K]", True),
              ("pm/sm_k", "pm smooth max (arm's own SM) [K]", True), ("pm/linf_max_k", "pm batch L∞ max [K]", True),
              ("val", "val 71 cold robust L∞ >20 min [K]", False), ("aux", "V4 SM(|ē|) [K] / DRO q / hot w", False)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    cmap = plt.get_cmap("tab10")
    for i, v in enumerate(arms):
        rs = runs[v].get("oracle", {})
        if not rs:
            continue
        s0 = min(rs)
        r = rs[s0]
        df = read_terms(r)
        lab = f"{arm_label(v, runs[v])} (s{s0})"
        for ax, (k, title, logy) in zip(axes.flat, panels):
            if k == "val":
                lg = pd.read_csv(r.path / "log.csv")
                ev = lg.dropna(subset=["val_linf_robust_after_burn_in"])
                ax.plot(ev["epoch"], ev["val_linf_robust_after_burn_in"], lw=0.8, color=cmap(i % 10), label=lab)
                ax.set_ylim(0, 12)
            elif k == "aux":
                if df is None:
                    continue
                if "pm/ebar_sm_k" in df:
                    ax.plot(df["epoch"], _smooth(df["pm/ebar_sm_k"].to_numpy()), lw=0.8, color=cmap(i % 10),
                            label=f"{lab}: SM(|ē|)")
                if "dro/q_max" in df:
                    ax.plot(df["epoch"], _smooth(df["dro/q_max"].to_numpy()), lw=0.8, color=cmap(i % 10), ls="--",
                            label=f"{lab}: q max")
                    ax.plot(df["epoch"], _smooth(df["dro/q_min"].to_numpy()), lw=0.8, color=cmap(i % 10), ls=":",
                            label=f"{lab}: q min")
                if "weights/mean" in df:
                    ax.plot(df["epoch"], _smooth(df["weights/mean"].to_numpy()), lw=0.8, color=cmap(i % 10), ls="-.",
                            label=f"{lab}: hot w mean")
                ax.set_yscale("log")
            elif df is not None and k in df:
                y = _smooth(df[k].to_numpy())
                (ax.semilogy if logy else ax.plot)(df["epoch"], y, lw=0.8, color=cmap(i % 10), label=lab)
            ax.set_title(title, fontsize=9)
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.set_xlabel("epoch")
    for ax in (axes[1, 1], axes[1, 2]):
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=6, loc="upper right")
    fig.suptitle("Step 4b: training components per arm (fold C, sfan_v3d, seed 0; 10-epoch running mean)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_arm_terms(runs, v: str, path: Path) -> None:
    """All logged components of one arm (every seed): pm MSE / MAE / SM / L∞ and the arm-specific terms."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = ["pm/mse_k2", "pm/mae_k", "pm/sm_k", "pm/linf_max_k", "pm/ebar_ms_k2", "pm/ebar_sm_k", "dro/q_max", "dro/q_min",
            "weights/mean", "beta_per_k", "ramp", "term/base"]
    rs = runs[v].get("oracle", {})
    dfs = {s: read_terms(r) for s, r in sorted(rs.items())}
    present = [k for k in keys if any(df is not None and k in df for df in dfs.values())]
    if not present:
        return
    n = len(present)
    cols = 4
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(4 * cols, 2.8 * ((n + cols - 1) // cols)), squeeze=False)
    for ax, k in zip(axes.flat, present):
        for s, df in dfs.items():
            if df is not None and k in df:
                y = df[k].to_numpy()
                logy = k.endswith(("_k2", "_k")) and np.nanmin(y) > 0
                (ax.semilogy if logy else ax.plot)(df["epoch"], _smooth(y, 5), lw=0.7, label=f"s{s}")
        ax.set_title(k, fontsize=8)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"{arm_label(v, runs[v])}: logged training components (K / K²; 5-epoch running mean)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_ccdf(runs, arms: Sequence[str], path: Path) -> None:
    """Complementary CDF of the pooled robust |e| over test G (all seeds of an arm pooled): oracle whole profiles,
    oracle after the burn-in, cold after the burn-in."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    for i, v in enumerate(arms):
        for ax, init, bi in ((axes[0], "oracle", False), (axes[1], "oracle", True), (axes[2], "cold", True)):
            es = []
            for _, r in sorted(runs[v].get(init, {}).items()):
                data = np.load(r.path / "preds.npz")
                for k in data.files:
                    if k.startswith("test/") and k.endswith("/y"):
                        y, yh = data[k][:, 0].astype(np.float64), data[k[:-1] + "yhat"][:, 0].astype(np.float64)
                        e = np.abs(yh - median5(y))
                        keep = ~compute_spike_mask(y)
                        if bi:
                            keep[:BURN_IN_STEPS] = False
                        es.append(e[keep])
            if not es:
                continue
            e = np.sort(np.concatenate(es))
            p = 1.0 - np.arange(1, e.size + 1) / e.size
            ls = "-" if v in MAIN_ARMS else "--"
            ax.semilogy(e[:-1], p[:-1], lw=1.0, ls=ls, label=arm_label(v, runs[v]))
    for ax, t in zip(axes, ("oracle (lsq), robust |e|, whole profiles (53 start incl.)",
                            "oracle (lsq), robust |e| after 20 min", "cold, robust |e| after 20 min")):
        ax.set_xlabel("|e| [K]")
        ax.set_ylabel("P(|e| > x)")
        ax.set_title(t, fontsize=9)
        ax.grid(alpha=0.3, which="both")
        ax.set_ylim(1e-6, 1)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_paired(paired: Mapping[str, Any], runs, keys: Sequence[str], path: Path) -> None:
    """Per-seed differences arm - V1 for the main metrics (one panel per metric, one row of dots per arm)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = list(paired.get("diff", {}))
    if not arms:
        return
    cols = 4
    rows_ = (len(keys) + cols - 1) // cols
    fig, axes = plt.subplots(rows_, cols, figsize=(4.2 * cols, 0.35 * len(arms) * rows_ + 1.6 * rows_), squeeze=False)
    for ax, k in zip(axes.flat, keys):
        for j, v in enumerate(arms):
            d = np.asarray(paired["diff"][v][k]["diffs"], dtype=np.float64) * SCALE.get(k, 1.0)
            ax.scatter(d, np.full(d.size, j), s=14, color="C0" if v in MAIN_ARMS else "C1")
            if d.size:
                ax.plot([d.mean()], [j], "k|", ms=10)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels([arm_label(v, runs[v])[:28] for v in arms], fontsize=6)
        ax.set_title(f"Δ {PAIRED[k][0]}", fontsize=8)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    fig.suptitle("Paired per-seed difference arm − V1 (same seed; < 0 = better than V1; | = mean)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------
def build(root: Path, out_md: Path, fig_dir: Path | None) -> dict[str, Any]:
    runs = discover(root)
    arms = arm_order(list(runs))
    if REF not in runs:
        raise SystemExit(f"reference arm {REF} not found under {root}")
    flat: list[Run] = [r for v in arms for i in INITS for r in runs[v].get(i, {}).values()]
    label = lambda g: arm_label(g.split("__")[1], runs.get(g.split("__")[1])) + f" [{g.split('__')[3]}]"  # noqa: E731
    out = ["# Step 4b -- loss versions on sfan_v3d (fold C): tables", "",
           "Generated by `scripts/04_collect_results.py` from `reports/runs/`. Fold C, test G = {16, 20, 48, 53, 60}, "
           "rotor pm, 800 epochs, mean ± std over seeds (ddof 0). oracle = rule lsq; oracle-pm = rule pm; cold = states at "
           "T_b(0). robust = |ŷ − med5(y)| with spike steps masked; '>20 min' = after the 20-min burn-in; shares in % of "
           "samples; |e| at argmax y and top-5 % are means over the 5 test profiles. {58,71} rule = mean over 58 and 71 "
           "of the cold robust L∞ after burn-in (plan §20 item 3). Arm V1 = the step-3 `v3-dense` runs.", ""]
    st, st_info = status_table(runs, arms)
    out += ["## 0. Runs, pairing check and provenance", "",
            "Warm-up identity: during the first 10 epochs every arm trains on the base term only (ramp r = 0), so with "
            "the same seed the training loss must equal V1's exactly if init, data order, augmentation and code are "
            "identical (the pairing of §5).", "", st, ""]
    for k, init in enumerate(INITS):
        out += [f"## 1.{k + 1} Headline, {INIT_TEXT[init]}", "", headline_table(runs, arms, init), ""]
    out += ["## 2. Cold init per start class", "", headline_table(runs, arms, "cold", CLASS_COLUMNS), ""]
    rt, rv = rule_table(runs, arms)
    out += ["## 3. Selection rule {58, 71}", "", rt, "",
            f"Ranking (rule, ties < 0.1 K by the {{58,71}} cold pooled MSE; `winner` = among the arms with the most seeds, "
            f"`winner_any_seeds` mixes seed counts): {json.dumps({k: v for k, v in rv.items() if k != 'summary'})}", ""]
    qt, qv = quantile_table(runs, arms)
    out += ["## 4. Distribution of |e| (pooled over test G per seed; p99 / p99.9 / max) [K]", "", qt, ""]
    out += ["## 4b. Where the worst test error occurs (after burn-in)", "", worst_table(runs, arms), ""]
    pt, pv = paired_table(runs, arms)
    pt_train, pv_train = paired_table(runs, arms, PAIRED_TRAIN)
    for v, d in pv_train["diff"].items():
        pv["diff"].setdefault(v, {}).update(d)
    out += ["## 5. Paired per-seed comparison against V1", "",
            "Cell = mean ± std over seeds of (arm − V1) at the same seed, (number of seeds where the arm is better / "
            "seeds compared); negative = better than V1. Shares in percentage points. First row: the seed-to-seed std of "
            "V1 itself (the noise level a single unpaired seed would carry).", "", pt, ""]
    for j, (metric, init, title, split) in enumerate((
            ("linf", "oracle", "pm raw L∞ per test profile, oracle (lsq)", "test"),
            ("linf", "oracle-pm", "pm raw L∞ per test profile, oracle (pm rule)", "test"),
            ("linf_robust_after_burn_in", "oracle", "pm robust L∞ after burn-in per test profile, oracle", "test"),
            ("linf_robust_after_burn_in", "cold", "pm robust L∞ after burn-in per test profile, cold", "test"),
            ("max_under", "oracle", "pm max under-prediction per test profile, oracle", "test"),
            ("abs_err_at_argmax_y", "oracle", "pm |e| at argmax y per test profile, oracle (hot peak: 20)", "test"),
            ("mean_abs_err_top5pct_y", "oracle", "pm mean |e| over the top-5 % of y per test profile, oracle", "test"),
            ("share_gt_2p5", "oracle", "pm share |e| > 2.5 K per test profile, oracle", "test"),
            ("linf_filtered_5min", "oracle", "pm 5-min filtered L∞ per test profile, oracle", "test"),
            ("linf_robust_after_burn_in", "cold", "58 cold robust L∞ after burn-in", "hpo"),
            ("linf_robust_after_burn_in", "cold", "71 cold robust L∞ after burn-in", "val"))):
        sel = [r for r in flat if parts(r.name)[1] == init]
        out += [f"## 6.{j + 1} {title}" + ("" if split == "test" else f" ({split})"), "",
                per_profile_table(sel, split, "pm", metric, label), ""]
    out += ["## 7. Paired comparison on the training profiles (in-sample fit)", "",
            "Same cells as §5 for the in-sample fit of `scripts/04_train_fit.py` (62 fold-C training profiles, clean "
            "inputs, oracle lsq init): does the loss reduce the worst case where it is optimised?", "",
            pt_train, ""]
    out += ["## 8. In-sample fit per arm (training profiles; mean ± std over seeds)", "", train_fit_table(runs, arms), ""]
    out += ["## 9. Logged training components, mean over the last 50 epochs (training mode: augmented, oracle init)", "",
            terms_table(runs, arms), ""]
    figs: list[str] = []
    if fig_dir is not None:
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig_train_curves(runs, arms, fig_dir / "train_curves.png")
        figs.append("train_curves.png")
        for v in arms:
            fig_arm_terms(runs, v, fig_dir / f"terms_{v}.png")
            figs.append(f"terms_{v}.png")
        fig_ccdf(runs, arms, fig_dir / "abs_err_ccdf.png")
        figs.append("abs_err_ccdf.png")
        fig_paired(pv, runs, PAIRED_FIG, fig_dir / "paired_diff.png")
        figs.append("paired_diff.png")
        try:
            rel = fig_dir.relative_to(out_md.parent)
        except ValueError:
            rel = fig_dir
        out += ["## 10. Figures", ""] + [f"* `{rel}/{f}`" for f in figs] + [""]
    out_md.write_text("\n".join(out) + "\n", encoding="utf-8")
    summary = {"arms": {v: {"label": arm_label(v, runs[v]), "seeds": sorted(runs[v].get("oracle", {}))} for v in arms},
               "headline": {v: {i: [headline(r) for _, r in sorted(runs[v].get(i, {}).items())] for i in INITS} for v in arms},
               "rule": rv, "quantiles": qv, "paired": pv, "status": st_info, "figures": figs}
    out_md.with_suffix(".json").write_text(json.dumps(summary, indent=1, default=_json_default) + "\n", encoding="utf-8")
    return summary


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(RUNS_DIR))
    ap.add_argument("--out", default=str(REPO_ROOT / "reports" / "step4b_tables.md"))
    ap.add_argument("--fig-dir", default=str(REPO_ROOT / "reports" / "figures" / "step4b"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    summ = build(Path(args.root), Path(args.out), None if args.no_figures else Path(args.fig_dir))
    print(f"wrote {args.out}: arms {list(summ['arms'])}")
    print(json.dumps({k: v for k, v in summ["rule"].items() if k != "summary"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

