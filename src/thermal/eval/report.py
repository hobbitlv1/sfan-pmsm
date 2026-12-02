"""Markdown tables from one or many run folders (``reports/runs/<run_name>/``).

Runs that differ only in the seed share a ``group`` (written into ``metrics.json`` by the run scripts;
fallback: the run name with its ``__s<seed>`` part removed). Tables show the mean +- std over the seeds
of a group (std omitted for a single seed). Headline fields (``headline``) are read from the aggregates
of ``metrics.json``:

    mse / mae          mean over profiles of the per-profile value
    pooled_mse         sample-weighted over the concatenated profiles (dissertation convention)
    linf_mean/max      mean / max over profiles of the per-profile L-inf (raw)
    rob_max            max over profiles of linf_robust (median-5 target, spike steps masked)
    bi_max, rbi_*      L-inf after the 20-min burn-in, raw / robust
    under_max          max over profiles of max(y - yhat)
    gt2p5, gt5         mean over profiles of the share of |e| > 2.5 / 5 K
    f5_max             max over profiles of the L-inf of the 5-min one-pole-filtered error
    first20_max        max over profiles of the L-inf within the first 20 min
    <class>_linf       max L-inf over the profiles of one start class (warm / hot_coolant / near_coolant)
    t4_mse, t4_linf    4-target pooled MSE (mean over targets) and max L-inf over all targets/profiles

Numerical failures (``seed_summary``): a seed is failed when its ``metrics.json`` reports failed profiles for the split
(``n_failed_profiles`` of the target or of ``mean4``, ``eval.metrics.aggregate``) or when a prediction-derived field
is non-finite for it while finite for another seed of the group (the seeds evaluate the same profiles with the same
masks, so a legitimately empty field is empty for every seed). With a failed seed every prediction-derived field of
the group is (nan, nan) -- a failed seed is never dropped from a mean -- and the row ends with ``n_failed_seeds``; the
run metadata ``n_params`` / ``train_time_s`` keep the nan-aware mean.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from thermal.train.logging import RUNS_DIR


@dataclass
class Run:
    """A loaded run folder."""

    name: str
    path: Path
    config: dict[str, Any]
    metrics: dict[str, Any]
    per_profile: pd.DataFrame

    @property
    def group(self) -> str:
        """Seed-free identifier of the configuration."""
        return str(self.metrics.get("group") or re.sub(r"__s\d+$", "", self.name))


def load_run(path: Path | str) -> Run:
    """Read config.yaml, metrics.json and per_profile.csv of one run folder."""
    p = Path(path)
    cfg = yaml.safe_load((p / "config.yaml").read_text(encoding="utf-8")) if (p / "config.yaml").exists() else {}
    met = json.loads((p / "metrics.json").read_text(encoding="utf-8"))
    pp = pd.read_csv(p / "per_profile.csv") if (p / "per_profile.csv").exists() else pd.DataFrame()
    return Run(p.name, p, cfg or {}, met, pp)


def load_runs(root: Path | str = RUNS_DIR, pattern: str = "*") -> list[Run]:
    """Every complete run folder (with metrics.json) under ``root`` matching the glob ``pattern``."""
    return [load_run(d) for d in sorted(Path(root).glob(pattern)) if (d / "metrics.json").exists()]


def _get(d: Mapping[str, Any], *keys: str) -> float:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, Mapping) or k not in cur:
            return float("nan")
        cur = cur[k]
    return float("nan") if cur is None else float(cur)


def headline(run: Run, split: str = "test", target: str = "pm") -> dict[str, float]:
    """Flat dict of the headline numbers of one run (definitions in the module docstring)."""
    s = run.metrics.get("splits", {}).get(split, {})
    a = s.get(target, {})
    m = a.get("metrics", {})
    out = {
        "mse": _get(m, "mse", "mean"),
        "pooled_mse": _get(a, "pooled", "mse"),
        "mae": _get(m, "mae", "mean"),
        "linf_mean": _get(m, "linf", "mean"),
        "linf_max": _get(m, "linf", "max"),
        "rob_mean": _get(m, "linf_robust", "mean"),
        "rob_max": _get(m, "linf_robust", "max"),
        "bi_max": _get(m, "linf_after_burn_in", "max"),
        "rbi_mean": _get(m, "linf_robust_after_burn_in", "mean"),
        "rbi_max": _get(m, "linf_robust_after_burn_in", "max"),
        "under_max": _get(m, "max_under", "max"),
        "gt2p5": _get(m, "share_gt_2p5", "mean"),
        "gt5": _get(m, "share_gt_5", "mean"),
        "f5_max": _get(m, "linf_filtered_5min", "max"),
        "first20_max": _get(m, "linf_first_burn_in", "max"),
        "argmax_abs": _get(m, "abs_err_at_argmax_y", "mean"),
        "top5_mae": _get(m, "mean_abs_err_top5pct_y", "mean"),
        "bias": _get(a, "pooled", "bias"),
    }
    for c in ("warm", "hot_coolant", "near_coolant"):
        out[f"{c}_linf"] = _get(a, "by_start_class", c, "metrics", "linf", "max")
        out[f"{c}_rbi"] = _get(a, "by_start_class", c, "metrics", "linf_robust_after_burn_in", "max")
    out["t4_mse"] = _get(s, "mean4", "pooled", "mse")
    t4 = [_get(s, t, "metrics", "linf", "max") for t in run.metrics.get("targets", [])]
    # a target whose L-inf max is NaN while another's is finite failed numerically (``metrics.aggregate``: NaN with a
    # failed profile; the same profiles and masks give every target the same legitimate NaNs): never maxed away
    fin = np.isfinite(t4) if t4 else np.zeros(0, dtype=bool)
    out["t4_linf"] = float(np.nanmax(t4)) if t4 and fin.any() and fin.all() else float("nan")
    out["n_params"] = float(run.metrics.get("n_params", float("nan")) or float("nan"))
    out["train_time_s"] = float(run.metrics.get("train_time_s", float("nan")) or float("nan"))
    return out


#: Headline fields that are run metadata (legitimately missing in some runs), not prediction-derived.
META_FIELDS: tuple[str, ...] = ("n_params", "train_time_s")


def _n_failed_profiles(run: Run, split: str, target: str) -> int:
    """Failed profiles a run's metrics.json reports for ``split`` (the target's or the 4-target aggregate)."""
    s = run.metrics.get("splits", {}).get(split, {})
    return max(int((s.get(t) or {}).get("n_failed_profiles") or 0) for t in (target, "mean4"))


def seed_summary(runs: Sequence[Run], split: str = "test", target: str = "pm") -> list[dict[str, Any]]:
    """Group runs by ``Run.group``; per field mean/std over seeds. Rows keep the first-seen group order. A failed seed
    (module docstring) makes every prediction-derived field (nan, nan); trailing ``n_failed_seeds``."""
    groups: dict[str, list[Run]] = {}
    for r in runs:
        groups.setdefault(r.group, []).append(r)
    rows = []
    for g, rs in groups.items():
        hs = [headline(r, split, target) for r in rs]
        row: dict[str, Any] = {"group": g, "n_seeds": len(rs)}
        failed = {i for i, r in enumerate(rs) if _n_failed_profiles(r, split, target)}
        for k in hs[0]:
            if k in META_FIELDS:
                continue
            fin = np.isfinite(np.array([h[k] for h in hs], dtype=np.float64))
            if 0 < fin.sum() < fin.size:              # non-finite for some seeds only: those seeds failed
                failed |= {i for i in range(fin.size) if not fin[i]}
        for k in hs[0]:
            if failed and k not in META_FIELDS:
                row[k] = (float("nan"), float("nan"))
                continue
            v = np.array([h[k] for h in hs], dtype=np.float64)
            f = v[np.isfinite(v)]
            row[k] = (float(f.mean()) if f.size else float("nan"), float(f.std()) if f.size > 1 else float("nan"))
        row["n_failed_seeds"] = len(failed)
        rows.append(row)
    return rows


def fmt(v: Any, nd: int = 2) -> str:
    """Format a value or a (mean, std) pair as ``m`` or ``m ± s``."""
    if isinstance(v, tuple):
        m, s = v
        if not math.isfinite(m):
            return "-"
        return f"{m:.{nd}f}" if (not math.isfinite(s) or s == 0.0) else f"{m:.{nd}f} ± {s:.{nd}f}"
    if isinstance(v, float):
        return "-" if not math.isfinite(v) else f"{v:.{nd}f}"
    return str(v)


def markdown_table(header: Sequence[str], rows: Iterable[Sequence[Any]], align: str | None = None) -> str:
    """Render a markdown table (numbers right-aligned unless ``align`` gives one char per column)."""
    rows = [list(map(str, r)) for r in rows]
    al = align or ("l" + "r" * (len(header) - 1))
    sep = ["---:" if a == "r" else "---" for a in al]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


#: (column label, headline field, decimals, scale) for the default pm table.
DEFAULT_COLUMNS: tuple[tuple[str, str, int, float], ...] = (
    ("MSE [K²]", "mse", 2, 1.0),
    ("pooled MSE", "pooled_mse", 2, 1.0),
    ("MAE [K]", "mae", 2, 1.0),
    ("L∞ mean", "linf_mean", 2, 1.0),
    ("L∞ max", "linf_max", 2, 1.0),
    ("L∞ robust max", "rob_max", 2, 1.0),
    ("L∞ >20min max", "bi_max", 2, 1.0),
    ("robust >20min mean", "rbi_mean", 2, 1.0),
    ("robust >20min max", "rbi_max", 2, 1.0),
    ("max under", "under_max", 2, 1.0),
    ("% >2.5K", "gt2p5", 1, 100.0),
    ("% >5K", "gt5", 1, 100.0),
)
CLASS_COLUMNS: tuple[tuple[str, str, int, float], ...] = (
    ("warm L∞", "warm_linf", 2, 1.0),
    ("hot-coolant L∞", "hot_coolant_linf", 2, 1.0),
    ("near-coolant L∞", "near_coolant_linf", 2, 1.0),
    ("warm robust >20min", "warm_rbi", 2, 1.0),
    ("near robust >20min", "near_coolant_rbi", 2, 1.0),
    ("first 20 min L∞", "first20_max", 2, 1.0),
    ("5-min filt. L∞", "f5_max", 2, 1.0),
)
COST_COLUMNS: tuple[tuple[str, str, int, float], ...] = (
    ("4-target pooled MSE", "t4_mse", 2, 1.0),
    ("4-target L∞ max", "t4_linf", 2, 1.0),
    ("params", "n_params", 0, 1.0),
    ("train time [s]", "train_time_s", 0, 1.0),
)


def summary_table(
    runs: Sequence[Run],
    split: str = "test",
    target: str = "pm",
    columns: Sequence[tuple[str, str, int, float]] = DEFAULT_COLUMNS,
    label: Callable[[str], str] | None = None,
) -> str:
    """Markdown table: one row per run group (mean ± std over seeds), the given headline columns."""
    rows = []
    for r in seed_summary(runs, split, target):
        cells = [label(r["group"]) if label else r["group"], str(r["n_seeds"])]
        for _, key, nd, sc in columns:
            m, s = r[key]
            cells.append(fmt((m * sc, s * sc), nd))
        rows.append(cells)
    return markdown_table(["run group", "seeds"] + [c[0] for c in columns], rows)


def per_profile_table(
    runs: Sequence[Run], split: str = "test", target: str = "pm", metric: str = "linf",
    label: Callable[[str], str] | None = None, nd: int = 2,
) -> str:
    """Markdown table: rows = run groups, columns = profiles of ``split``; mean ± std over seeds."""
    frames = []
    for r in runs:
        df = r.per_profile
        if df.empty:
            continue
        sel = df[(df["split"] == split) & (df["target"] == target)][["profile_id", metric]].copy()
        sel["group"] = r.group
        frames.append(sel)
    if not frames:
        return "(no runs)"
    all_ = pd.concat(frames)
    pids = sorted(all_["profile_id"].unique())
    groups = list(dict.fromkeys(all_["group"]))
    rows = []
    for g in groups:
        cells = [label(g) if label else g]
        for pid in pids:
            v = all_[(all_["group"] == g) & (all_["profile_id"] == pid)][metric].to_numpy(dtype=np.float64)
            cells.append(fmt((float(np.nanmean(v)), float(np.nanstd(v)) if v.size > 1 else float("nan")), nd)
                         if np.isfinite(v).any() else "-")
        rows.append(cells)
    return markdown_table(["run group"] + [str(p) for p in pids], rows)
