#!/usr/bin/env python3
"""Step 0: prepare the processed data artefacts and audit the dataset.

Usage (from the repo root, venv active)::

    python -I scripts/00_audit_data.py               # prepare (cache if missing/stale) + audit
    python -I scripts/00_audit_data.py --rebuild     # force re-parsing the CSV
    python -I scripts/00_audit_data.py --prepare-only

Prepare writes ``data/processed/{profiles.npz, columns.json, splits.json, stats_<fold>.json, peaks.json}``.
Audit writes ``reports/data_audit.md`` and ``reports/figures/audit/*.png``. Every number shown in a figure
is also written to the markdown. Deterministic: no randomness except the seeded CV assignment; the report
carries no timestamp, so reruns are byte-identical (figures and json too; profiles.npz differs only in zip
member timestamps).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402
from scipy.signal import find_peaks, medfilt  # noqa: E402

from thermal.data.features import ALL_FEATURE_NAMES, ScalingStats, compute_scaling, feature_matrix, save_stats  # noqa: E402
from thermal.data.load import (  # noqa: E402
    COLUMNS, load_cache, load_config, load_profiles, profile_hours, read_cache_meta, resolve,
)
from thermal.data.splits import Fold, build_splits, load_splits, save_splits  # noqa: E402
from thermal.data.targets import build_peaks, peak_mask, save_peaks  # noqa: E402

CI = {n: i for i, n in enumerate(COLUMNS)}
FOLD_LABEL = {"C": "C", "A_prime": "A'", "B_prime": "B'", "D": "D"}

# Figure style (reference palette of the dataviz method; light surface, recessive grid).
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")  # blue, orange, aqua (fixed order)
NEUTRAL = "#b9b8b2"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])


# ==============================================================================================
# generic helpers
# ==============================================================================================


def col(a: np.ndarray, name: str) -> np.ndarray:
    """One column of a cached profile as float64."""
    return a[:, CI[name]].astype(np.float64)


def fmt(x: Any, nd: int = 2) -> str:
    """Format numbers for markdown tables."""
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x):
            return "-"
        return f"{x:.{nd}f}"
    return str(x)


def md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]], nd: int = 2) -> str:
    """Markdown table; numbers right-aligned."""
    rows = [list(r) for r in rows]
    align = ["---:" if rows and isinstance(rows[0][j], (int, float, np.integer, np.floating)) else "---"
             for j in range(len(headers))]
    def cell(v: Any) -> str:
        return fmt(v, nd).replace("|", "\\|")

    lines = ["| " + " | ".join(h.replace("|", "\\|") for h in headers) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def new_axes(w: float = 7.5, h: float = 4.2, ncols: int = 1) -> tuple[plt.Figure, Any]:
    """Figure with the report style."""
    fig, axes = plt.subplots(1, ncols, figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    for ax in np.atleast_1d(axes):
        ax.set_facecolor(SURFACE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK2)
            ax.spines[s].set_linewidth(0.8)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.xaxis.label.set_color(INK)
        ax.yaxis.label.set_color(INK)
        ax.title.set_color(INK)
    return fig, axes


def save_fig(fig: plt.Figure, path: Path) -> None:
    """Save and close (metadata stripped of the date for reproducibility)."""
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)


# ==============================================================================================
# prepare
# ==============================================================================================


@dataclass


class Prepared:
    """Everything the audit needs (all derived from the cache)."""

    profiles: dict[int, np.ndarray]
    hours: dict[int, float]
    folds: dict[str, Fold]
    cv: dict[str, list[list[int]]]
    stats: dict[str, ScalingStats]
    peaks: dict[str, Any]
    meta: dict[str, Any]
    t_first_load_s: float
    t_cache_load_s: float


def prepare(cfg: Mapping[str, Any], rebuild: bool) -> Prepared:
    """Build/load the cache and (re)write splits, per-fold scaling stats and peaks."""
    csv = resolve(cfg["paths"]["raw_csv"])
    out = resolve(cfg["paths"]["processed_dir"])
    ts = float(cfg["sampling"]["ts_s"])
    t0 = time.perf_counter()
    load_profiles(csv, out, rebuild=rebuild)
    t_first = time.perf_counter() - t0
    t0 = time.perf_counter()
    profiles = load_cache(out, csv)
    t_cache = time.perf_counter() - t0
    hours = profile_hours(profiles, ts)
    cvc = cfg["cv"]
    splits = build_splits(cfg["folds"], profiles.keys(), hours, int(cfg["hpo_profile"]),
                          int(cvc["n_splits"]), int(cvc["seed"]))
    save_splits(splits, out / "splits.json")
    folds, cv = load_splits(out / "splits.json")
    stats: dict[str, ScalingStats] = {}
    for name, fold in folds.items():
        st = compute_scaling(profiles, fold.train, name, ALL_FEATURE_NAMES, float(cfg["scaling"]["headroom"]),
                             float(cfg["features"]["omega0_rpm"]))
        save_stats(st, out / f"stats_{name}.json")
        stats[name] = st
    pk = cfg["peaks"]
    peaks = build_peaks(profiles, float(pk["prominence_k"]), float(pk["mask_half_width_s"]), ts, pk["target"])
    save_peaks(peaks, out / "peaks.json")
    return Prepared(profiles, hours, folds, cv, stats, peaks, read_cache_meta(out), t_first, t_cache)


# ==============================================================================================
# audit computations
# ==============================================================================================


def roles_of(pid: int, folds: Mapping[str, Fold], cv: Mapping[str, list[list[int]]]) -> dict[str, str]:
    """Fold role per fold plus the fold-C CV group of a profile."""
    r = {FOLD_LABEL[n]: f.role_of(pid) for n, f in folds.items()}
    grp = [g for g, ids in enumerate(cv["C"]) if pid in ids]
    r["cvC"] = str(grp[0]) if grp else "-"
    return r


def noise_floor(x: np.ndarray, window: int) -> tuple[float, float]:
    """Residual of x vs a centred moving average: (std, 1.4826 * MAD); edges of window/2 dropped."""
    r = x - uniform_filter1d(x, size=window, mode="nearest")
    h = window // 2
    r = r[h:-h] if len(r) > 2 * h + 10 else r
    mad = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    return float(r.std()), mad


def spike_events(pm: np.ndarray, thr: float, k: int = 10) -> list[dict[str, Any]]:
    """Steps with |delta pm| > thr; 'persistent' if the level after (median of k samples) differs from the
    level before by more than half the step, else 'transient' (glitch that reverts)."""
    d = np.diff(pm)
    ev = []
    for i in np.flatnonzero(np.abs(d) > thr):
        before = float(np.median(pm[max(0, i - k + 1): i + 1]))
        after = float(np.median(pm[i + 1: i + 1 + k]))
        ev.append({"idx": int(i), "delta": float(d[i]),
                   "kind": "persistent" if abs(after - before) > 0.5 * abs(d[i]) else "transient"})
    return ev


def inventory(P: Prepared, cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Per-profile inventory, spikes, warm start, noise floor and roles."""
    thr = float(cfg["audit"]["spike_threshold_k"])
    win = int(cfg["audit"]["noise_ma_window"])
    rows = []
    for pid in sorted(P.profiles):
        a = P.profiles[pid]
        pm, cool, amb, sw = col(a, "pm"), col(a, "coolant"), col(a, "ambient"), col(a, "stator_winding")
        dpm = np.abs(np.diff(pm))
        ev = spike_events(pm, thr)
        std, mad = noise_floor(pm, win)
        sw_std, sw_mad = noise_floor(sw, win)
        pk = P.peaks["profiles"][str(pid)]
        rows.append({
            "id": pid, "rows": a.shape[0], "hours": P.hours[pid],
            "pm_min": pm.min(), "pm_max": pm.max(), "pm_mean": pm.mean(), "pm0": pm[0],
            "cool_min": cool.min(), "cool_max": cool.max(), "cool0": cool[0], "amb0": amb[0], "sw0": sw[0],
            "max_dpm": dpm.max(), "n_spikes": len(ev),
            "n_transient": sum(e["kind"] == "transient" for e in ev),
            "spikes": ev,
            "warm": pm[0] - cool[0], "warm_amb": pm[0] - amb[0], "warm_sw": sw[0] - cool[0],
            "warm_both": pm[0] - max(cool[0], amb[0]),
            "noise_std": std, "noise_mad": mad, "sw_noise_std": sw_std, "sw_noise_mad": sw_mad,
            "n_peaks": len(pk["idx"]), "argmax_frac": pk["argmax"] / a.shape[0],
            **roles_of(pid, P.folds, P.cv),
        })
    return rows


def step_stats(P: Prepared, thr: float) -> list[list[Any]]:
    """Per-step |delta| statistics of every temperature channel (glitches beyond pm)."""
    out = []
    for name in ("pm", "stator_winding", "stator_tooth", "stator_yoke", "coolant", "ambient"):
        allv, where, cnt = [], (0, 0, 0.0), 0
        for pid, a in P.profiles.items():
            d = np.abs(np.diff(col(a, name)))
            allv.append(d)
            cnt += int((d > thr).sum())
            i = int(d.argmax())
            if d[i] > where[2]:
                where = (pid, i, float(d[i]))
        v = np.concatenate(allv)
        q = np.quantile(v, [0.5, 0.99, 0.9999])
        out.append([name, q[0], q[1], q[2], where[2], f"{where[0]} @ {where[1]}", cnt])
    return out


def jump_events(x: np.ndarray, thr: float, gap: int = 10, settle: int = 60) -> list[dict[str, Any]]:
    """Cluster steps with |delta x| > thr (closer than ``gap`` samples) into events. An event is
    'transient' when the level ``settle`` samples after it is back within max(1 K, 25 % of the excursion)
    of the level before it."""
    idx = np.flatnonzero(np.abs(np.diff(x)) > thr)
    if idx.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > gap)
    starts, ends = np.r_[idx[0], idx[cuts + 1]], np.r_[idx[cuts], idx[-1]] + 1
    ev = []
    for s, e in zip(starts, ends):
        before = float(np.median(x[max(0, s - 20): s + 1]))
        after_seg = x[min(len(x) - 1, e + settle): e + settle + 20]
        after = float(np.median(after_seg)) if after_seg.size else float(x[-1])
        seg = x[s: e + 1]
        k = int(np.argmax(np.abs(seg - before)))
        exc = float(abs(seg[k] - before))
        ev.append({"start": int(s), "end": int(e), "excursion": exc, "before": before, "extreme": float(seg[k]),
                   "transient": abs(after - before) < max(1.0, 0.25 * exc)})
    return ev


def jump_coincidence(P: Prepared, thr: float) -> tuple[list[list[Any]], dict[str, dict[str, Any]]]:
    """Per channel: jump events, transient share, and share coinciding (+-2 samples) with a jump of another
    temperature channel (table rows), plus the largest event and the split of events by profile id < 40."""
    names = ("pm", "stator_winding", "stator_tooth", "stator_yoke", "coolant", "ambient")
    stats = {n: [0, 0, 0, 0.0, {}] for n in names}  # events, transient, coincident, max excursion, partners
    info: dict[str, dict[str, Any]] = {n: {"largest": None, "n_lt40": 0, "n_ge40": 0, "ids": set()} for n in names}
    for pid, a in sorted(P.profiles.items()):
        jumps = {n: np.flatnonzero(np.abs(np.diff(col(a, n))) > thr) for n in names}
        for n in names:
            for ev in jump_events(col(a, n), thr):
                st = stats[n]
                st[0] += 1
                st[1] += int(ev["transient"])
                if ev["excursion"] > st[3]:
                    info[n]["largest"] = {"id": pid, "start": ev["start"], "before": ev["before"],
                                          "extreme": ev["extreme"], "dur_s": (ev["end"] - ev["start"] + 1) * 0.5}
                st[3] = max(st[3], ev["excursion"])
                info[n]["n_lt40" if pid < 40 else "n_ge40"] += 1
                info[n]["ids"].add(pid)
                partners = [m for m in names if m != n and np.any((jumps[m] >= ev["start"] - 2) & (jumps[m] <= ev["end"] + 2))]
                st[2] += int(bool(partners))
                for m in partners:
                    st[4][m] = st[4].get(m, 0) + 1
    rows = [[n, st[0], st[1], st[2], st[3], ", ".join(f"{m} ({c})" for m, c in sorted(st[4].items())) or "-"]
            for n, st in stats.items()]
    return rows, info


def op_hist(profiles: Mapping[int, np.ndarray], ids: Iterable[int], xb: np.ndarray, yb: np.ndarray) -> np.ndarray:
    """2-D histogram of (motor speed, i_s) over the given profiles."""
    h = np.zeros((len(xb) - 1, len(yb) - 1))
    for pid in ids:
        a = profiles[pid]
        h += np.histogram2d(col(a, "motor_speed"), np.hypot(col(a, "i_d"), col(a, "i_q")), [xb, yb])[0]
    return h


def op_coverage(P: Prepared) -> dict[str, Any]:
    """Global operating-point shares and per-fold test-vs-train coverage of the (n, i_s) plane."""
    xb = np.arange(-500.0, 6600.0, 100.0)
    yb = np.arange(0.0, 325.0, 5.0)
    ids = sorted(P.profiles)
    h_all = op_hist(P.profiles, ids, xb, yb)
    A = np.concatenate([P.profiles[i] for i in ids]).astype(np.float64)
    n, i_s = A[:, CI["motor_speed"]], np.hypot(A[:, CI["i_d"]], A[:, CI["i_q"]])
    p_el = 1.5 * (A[:, CI["u_d"]] * A[:, CI["i_d"]] + A[:, CI["u_q"]] * A[:, CI["i_q"]])
    shares = {
        "standstill (|n| < 10 rpm and i_s < 5 A)": float(((np.abs(n) < 10) & (i_s < 5)).mean()),
        "|n| < 10 rpm (any current)": float((np.abs(n) < 10).mean()),
        "n < -10 rpm (reverse)": float((n < -10).mean()),
        "|n| > 5000 rpm": float((np.abs(n) > 5000).mean()),
        "i_s < 5 A": float((i_s < 5).mean()),
        "i_s > 200 A": float((i_s > 200).mean()),
        "P_el < 0 (generating)": float((p_el < 0).mean()),
    }
    fold_cov = []
    for name, f in P.folds.items():
        h_tr = op_hist(P.profiles, f.train, xb, yb)
        h_te = op_hist(P.profiles, f.test, xb, yb)
        for min_cnt in (1, 20):
            sparse = h_tr < min_cnt
            fold_cov.append([FOLD_LABEL[name], min_cnt, int((h_te > 0).sum()), int(((h_te > 0) & sparse).sum()),
                             float(h_te[sparse].sum() / h_te.sum())])
    return {"xb": xb, "yb": yb, "h_all": h_all, "shares": shares, "fold_cov": fold_cov,
            "n_bins_visited": int((h_all > 0).sum()), "n_bins": int(h_all.size),
            "n_max": float(n.max()), "n_min": float(n.min()), "is_max": float(i_s.max())}


def flat_regions(i_s: np.ndarray, n: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Maximal regions where i_s and |n| stay flat for >= min_len samples (rolling range test on
    5-sample median-filtered signals; tolerances max(5 A, 10 %) and max(50 rpm, 5 %))."""
    i_f, n_f = medfilt(i_s, 5), medfilt(np.abs(n), 5)

    def ok_starts(x: np.ndarray, tol_abs: float, tol_rel: float) -> np.ndarray:
        # forward-looking window [t, t + min_len): origin = -(min_len // 2) in scipy.ndimage
        o = -(min_len // 2)
        rng = maximum_filter1d(x, min_len, origin=o) - minimum_filter1d(x, min_len, origin=o)
        mean = uniform_filter1d(x, min_len, origin=o)
        return rng <= 2.0 * np.maximum(tol_abs, tol_rel * np.abs(mean))

    T = len(i_s)
    ok = ok_starts(i_f, 5.0, 0.10) & ok_starts(n_f, 50.0, 0.05)
    ok[max(0, T - min_len + 1):] = False
    regions: list[tuple[int, int]] = []
    starts = np.flatnonzero(ok)
    if starts.size == 0:
        return regions
    breaks = np.flatnonzero(np.diff(starts) > 1)
    run_s = np.r_[starts[0], starts[breaks + 1]]
    run_e = np.r_[starts[breaks], starts[-1]]
    for s, e in zip(run_s, run_e):
        regions.append((int(s), int(min(T, e + min_len))))
    return regions


def exp_model(t: np.ndarray, y_inf: float, amp: float, tau: float) -> np.ndarray:
    """y(t) = y_inf + amp * exp(-t / tau)."""
    return y_inf + amp * np.exp(-t / tau)


def fit_tau(y: np.ndarray, ts: float) -> tuple[float, float, float]:
    """Single-exponential fit; returns (tau_s, r2, rmse). NaN on failure."""
    t = np.arange(len(y)) * ts
    p0 = (y[-1], y[0] - y[-1], max(60.0, t[-1] / 3))
    try:
        p, _ = curve_fit(exp_model, t, y, p0=p0, bounds=([-50, -200, 5.0], [250, 200, 6.0 * 3600]), maxfev=20000)
    except (RuntimeError, ValueError):
        return float("nan"), float("nan"), float("nan")
    r = y - exp_model(t, *p)
    r2 = 1.0 - float(r.var() / y.var()) if y.var() > 0 else float("nan")
    return float(p[2]), r2, float(np.sqrt(np.mean(r * r)))


def time_constants(P: Prepared, ts: float, min_len_s: float = 1200.0) -> dict[str, Any]:
    """Best-effort apparent time constants of pm (and stator winding) after step-like load changes."""
    min_len = int(min_len_s / ts)
    fits = []
    n_regions = 0
    for pid in sorted(P.profiles):
        a = P.profiles[pid]
        i_s, n = np.hypot(col(a, "i_d"), col(a, "i_q")), col(a, "motor_speed")
        for s, e in flat_regions(i_s, n, min_len):
            e = min(e, s + int(3 * 3600 / ts))  # cap at 3 h
            n_regions += 1
            pm, sw, cool = col(a, "pm")[s:e], col(a, "stator_winding")[s:e], col(a, "coolant")[s:e]
            dpm = pm[-20:].mean() - pm[:20].mean()
            if abs(dpm) < 3.0 or np.ptp(cool) > 3.0:
                continue
            tau, r2, rmse = fit_tau(medfilt(pm, 5), ts)
            tau_sw, r2_sw, _ = fit_tau(medfilt(sw, 5), ts)
            dur = (e - s) * ts
            fits.append({"id": pid, "start_min": s * ts / 60, "dur_min": dur / 60,
                         "speed": float(np.median(np.abs(n[s:e]))), "i_s": float(np.median(i_s[s:e])),
                         "dpm": float(dpm), "tau_pm_min": tau / 60, "r2": r2, "rmse": rmse,
                         "tau_sw_min": tau_sw / 60, "r2_sw": r2_sw,
                         "ok": bool(np.isfinite(tau) and r2 > 0.95 and tau < dur / 2.0)})
    return {"fits": fits, "n_regions": n_regions, "min_len_s": min_len_s}


def voltage_check(P: Prepared) -> dict[str, Any]:
    """Evidence on whether u_d/u_q behave like controller reference voltages or measurements."""
    A = np.concatenate([P.profiles[i] for i in sorted(P.profiles)]).astype(np.float64)
    ud, uq, idd, iq, n = (A[:, CI[c]] for c in ("u_d", "u_q", "i_d", "i_q", "motor_speed"))
    pm, sw = A[:, CI["pm"]], A[:, CI["stator_winding"]]
    us, i_s = np.hypot(ud, uq), np.hypot(idd, iq)
    w = 2 * np.pi * n / 60.0
    res: dict[str, Any] = {}
    # (1) voltage ceiling
    res["us_max"] = float(us.max())
    res["us_q"] = {q: float(np.quantile(us, q)) for q in (0.5, 0.99, 0.999, 0.9999)}
    res["us_top"] = {d: int((us > us.max() - d).sum()) for d in (0.5, 1.0, 2.0)}
    hist, edges = np.histogram(us, bins=np.arange(0.0, 136.0, 0.5))
    res["us_mode_upper"] = float(edges[np.argmax(hist * (edges[:-1] > 100))])
    res["us_band_131"] = float(((us > 129.0) & (us < 133.0)).mean())
    p99 = [float(np.quantile(np.hypot(col(a, "u_d"), col(a, "u_q")), 0.99)) for a in P.profiles.values()
           if np.quantile(np.abs(col(a, "motor_speed")), 0.99) > 3000]
    res["us_p99_profiles"] = (min(p99), float(np.median(p99)), max(p99), len(p99))
    hs = np.abs(n) > 4000
    res["us_hs"] = (float(np.median(us[hs])), float(np.quantile(us[hs], 0.05)), float(np.quantile(us[hs], 0.99)),
                    int(hs.sum()))
    res["id_hs_median"] = float(np.median(idd[hs]))
    # (2) standstill, zero current
    st = (np.abs(n) < 5) & (i_s < 2)
    res["standstill"] = (int(st.sum()), float(np.median(ud[st])), float(np.median(uq[st])),
                         float(np.quantile(us[st], 0.05)), float(np.quantile(us[st], 0.95)))
    # (3) quantisation: spacing of sorted unique values in a dense band
    q = {}
    for name, v, lo, hi in (("u_q", uq, 10, 20), ("u_d", ud, -20, -10), ("i_d", idd, -20, -10), ("pm", pm, 50, 60),
                            ("motor_speed", n, 1000, 1100)):
        u = np.unique(v[(v > lo) & (v < hi)])
        q[name] = (len(np.unique(v)), len(v), float(np.median(np.diff(u))), float(np.quantile(np.diff(u), 0.99)))
    res["quant"] = q
    # (4) steady-state voltage equations (|n| > 500 rpm), mechanical w absorbs the pole-pair number
    m = np.abs(n) > 500
    Xq = np.column_stack([np.ones(m.sum()), iq[m], w[m], w[m] * idd[m]])
    Xd = np.column_stack([np.ones(m.sum()), idd[m], w[m] * iq[m]])
    out = {}
    for name, X, y in (("u_q ~ 1 + i_q + w + w*i_d", Xq, uq[m]), ("u_d ~ 1 + i_d + w*i_q", Xd, ud[m])):
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ beta
        bins = [(0, 10), (10, 50), (50, 150), (150, 400)]
        by_i = [float(r[(i_s[m] >= lo) & (i_s[m] < hi)].std()) for lo, hi in bins]
        out[name] = {"r2": 1 - float(r.var() / y.var()), "res_std": float(r.std()), "by_i": by_i,
                     "beta": [float(b) for b in beta]}
    res["veq"] = out
    # (5) flux-linkage temperature sensitivity at low load: psi = u_q / w vs pm
    low = (np.abs(n) > 1000) & (i_s < 30) & (uq > 5)
    psi = uq[low] / w[low]
    Xp = np.column_stack([np.ones(low.sum()), pm[low] - 60.0])
    bp, *_ = np.linalg.lstsq(Xp, psi, rcond=None)
    rp = psi - Xp @ bp
    Xp2 = np.column_stack([np.ones(low.sum()), pm[low] - 60.0, idd[low], iq[low], np.abs(n[low]) / 1000.0])
    bp2, *_ = np.linalg.lstsq(Xp2, psi, rcond=None)
    res["psi"] = {"n": int(low.sum()), "psi60": float(bp[0]), "slope": float(bp[1]),
                  "pct_per_k": 100 * float(bp[1] / bp[0]), "r2": 1 - float(rp.var() / psi.var()),
                  "pct_per_k_ctrl": 100 * float(bp2[1] / bp2[0]),
                  "corr_pm": float(np.corrcoef(psi, pm[low])[0, 1]),
                  "corr_sw": float(np.corrcoef(psi, sw[low])[0, 1])}
    # (5b) near-zero voltage while spinning: pulses blocked (i ~ 0) vs active short circuit (i large)
    blk = (np.abs(n) > 1500) & (us < 5.0) & (i_s < 10.0)
    asc = (np.abs(n) > 1500) & (us < 5.0) & (i_s > 50.0)
    prof_of = np.concatenate([np.full(P.profiles[i].shape[0], i) for i in sorted(P.profiles)])
    res["blocked"] = {"n": int(blk.sum()), "ids": sorted({int(x) for x in prof_of[blk]}),
                      "speed_med": float(np.median(np.abs(n[blk]))) if blk.any() else float("nan"),
                      "us_med": float(np.median(us[blk])) if blk.any() else float("nan"),
                      "is_p95": float(np.quantile(i_s[blk], 0.95)) if blk.any() else float("nan"),
                      "emf_expected": float(res["psi"]["psi60"] * np.median(np.abs(w[blk]))) if blk.any() else float("nan")}
    res["asc"] = {"n": int(asc.sum()), "ids": sorted({int(x) for x in prof_of[asc]}),
                  "id_med": float(np.median(idd[asc])) if asc.any() else float("nan")}
    # (6) per-step jumps
    dus = np.abs(np.diff(us))
    dis = np.abs(np.diff(i_s))
    dn = np.abs(np.diff(n))
    big = dus > 20
    res["jumps"] = {"dus_q": [float(np.quantile(dus, x)) for x in (0.5, 0.99, 0.9999)], "dus_max": float(dus.max()),
                    "n_big": int(big.sum()),
                    "big_with_current_or_speed": float(((dis[big] > 10) | (dn[big] > 100)).mean()) if big.any() else float("nan")}
    res["_plot"] = (np.abs(n), us)
    return res


def upper_range(P: Prepared) -> dict[str, Any]:
    """Does each fold's test set cover the upper pm range?"""
    allpm = np.concatenate([col(P.profiles[i], "pm") for i in sorted(P.profiles)])
    q95, q99 = float(np.quantile(allpm, 0.95)), float(np.quantile(allpm, 0.99))
    gmax_id = max(P.profiles, key=lambda i: col(P.profiles[i], "pm").max())
    rows = []
    for name, f in P.folds.items():
        def pmv(ids: Sequence[int]) -> np.ndarray:
            return np.concatenate([col(P.profiles[i], "pm") for i in ids]) if ids else np.array([np.nan])
        tr, te, va = pmv(f.train), pmv(f.test), pmv(f.val + f.hpo)
        test_max = {i: float(col(P.profiles[i], "pm").max()) for i in f.test}
        rows.append({
            "fold": FOLD_LABEL[name], "train_max": float(tr.max()), "val_max": float(np.nanmax(va)),
            "test_max": float(te.max()), "test_max_by_id": test_max,
            "share_gt_q95_in_test": float((te > q95).sum() / (allpm > q95).sum()),
            "share_gt_q99_in_test": float((te > q99).sum() / (allpm > q99).sum()),
            "test_hours_share": float(len(te) / len(allpm)),
            "test_frac_gt_q95": float((te > q95).mean()),
            "test_gt_trainmax": int((te > tr.max()).sum()),
            "test_top_rank": int(sorted((col(P.profiles[i], "pm").max() for i in P.profiles), reverse=True)
                                 .index(max(test_max.values())) + 1),
        })
    gmax_roles = {FOLD_LABEL[n]: f.role_of(int(gmax_id)) for n, f in P.folds.items()}
    return {"q95": q95, "q99": q99, "gmax": float(allpm.max()), "gmax_id": int(gmax_id), "gmax_roles": gmax_roles,
            "rows": rows}


def scaling_headroom(P: Prepared) -> tuple[list[str], list[list[Any]]]:
    """max|x| over held-out profiles divided by the training max-abs scale (per fold, per channel)."""
    heads = ["channel"]
    cols = []
    for name, f in P.folds.items():
        st = P.stats[name]
        for role, ids in (("test", f.test), ("val+hpo", f.val + f.hpo)):
            if not ids:
                continue
            mx = np.zeros(len(st.names))
            for i in ids:
                mx = np.maximum(mx, np.abs(feature_matrix(P.profiles[i], st.names, omega0_rpm=st.omega0_rpm)).max(axis=0))
            heads.append(f"{FOLD_LABEL[name]} {role}")
            cols.append(mx / st.scale)
    rows = [[n] + [float(c[j]) for c in cols] for j, n in enumerate(P.stats["C"].names)]
    return heads, rows


# ==============================================================================================
# figures
# ==============================================================================================


def fig_op(cov: Mapping[str, Any], path: Path) -> None:
    """Speed x i_s 2-D histogram (log counts)."""
    fig, ax = new_axes(7.5, 4.6)
    h = np.ma.masked_equal(cov["h_all"].T, 0)
    m = ax.pcolormesh(cov["xb"], cov["yb"], h, cmap=SEQ, norm=LogNorm(vmin=1, vmax=h.max()), shading="flat")
    cb = fig.colorbar(m, ax=ax, pad=0.01)
    cb.set_label("samples per bin (log)", color=INK, fontsize=8)
    cb.ax.tick_params(colors=INK2, labelsize=7)
    cb.outline.set_visible(False)
    ax.set_xlabel("motor speed n [rpm]")
    ax.set_ylabel("current magnitude i_s [A]")
    ax.set_title("Operating-point coverage, all 69 profiles (100 rpm x 5 A bins)", fontsize=9, loc="left")
    save_fig(fig, path)


def fig_dpm(P: Prepared, thr: float, path: Path) -> None:
    """Distribution of per-step |delta pm| (log-log)."""
    d = np.concatenate([np.abs(np.diff(col(a, "pm"))) for a in P.profiles.values()])
    fig, ax = new_axes(7.5, 3.8)
    bins = np.logspace(-6, 1, 71)
    ax.hist(np.clip(d, 1e-6, None), bins=bins, color=SERIES[0], edgecolor=SURFACE, linewidth=0.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(thr, color=INK2, linewidth=1.0, linestyle="--")
    ax.text(thr * 1.1, ax.get_ylim()[1] * 0.3, f"spike threshold {thr:g} K", color=INK2, fontsize=8)
    ax.set_xlabel("|pm(t+1) - pm(t)| per 0.5 s step [K]")
    ax.set_ylabel("steps")
    ax.set_title("Per-step change of pm, all profiles", fontsize=9, loc="left")
    save_fig(fig, path)


def fig_noise(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    """Per-profile pm noise floor (std and MAD sigma of the residual vs a 30-s centred MA)."""
    fig, ax = new_axes(7.5, 3.8)
    ids = [r["id"] for r in rows]
    ax.plot(ids, [r["noise_std"] for r in rows], "o", ms=4, color=SERIES[0], label="residual std")
    ax.plot(ids, [r["noise_mad"] for r in rows], "s", ms=4, color=SERIES[1], label="1.4826 x MAD (robust)")
    ax.set_xlabel("profile id")
    ax.set_ylabel("pm residual vs 30-s centred MA [K]")
    ax.set_title("pm noise floor per profile", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    save_fig(fig, path)


def fig_pm_range(rows: Sequence[Mapping[str, Any]], q95: float, path: Path) -> None:
    """pm min-max per profile coloured by fold-C role."""
    fig, ax = new_axes(9.0, 4.0)
    color = {"train": NEUTRAL, "test": SERIES[0], "val": SERIES[1], "hpo": SERIES[2]}
    label = {"train": "fold C train", "test": "fold C test (G)", "val": "fold C val (71)", "hpo": "HPO profile (58)"}
    seen = set()
    for x, r in enumerate(rows):
        role = r["C"]
        ax.vlines(x, r["pm_min"], r["pm_max"], color=color[role], linewidth=3.0,
                  label=None if role in seen else label[role])
        seen.add(role)
    ax.axhline(q95, color=INK2, linewidth=0.9, linestyle="--")
    ax.text(0, q95 + 1, f"global pm 95th percentile {q95:.1f} C", color=INK2, fontsize=7)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([str(r["id"]) for r in rows], rotation=90, fontsize=6)
    ax.set_xlabel("profile id")
    ax.set_ylabel("pm range [deg C]")
    ax.set_title("pm min-max per profile, coloured by fold-C role", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.18))
    save_fig(fig, path)


def fig_us(v: Mapping[str, Any], path: Path) -> None:
    """|n| x u_s 2-D histogram: voltage limit and field weakening."""
    n_abs, us = v["_plot"]
    fig, ax = new_axes(7.5, 4.2)
    h, xb, yb = np.histogram2d(n_abs, us, bins=[np.arange(0, 6600, 100.0), np.arange(0, 137, 1.0)])
    h = np.ma.masked_equal(h.T, 0)
    m = ax.pcolormesh(xb, yb, h, cmap=SEQ, norm=LogNorm(vmin=1, vmax=h.max()), shading="flat")
    cb = fig.colorbar(m, ax=ax, pad=0.01)
    cb.set_label("samples per bin (log)", color=INK, fontsize=8)
    cb.ax.tick_params(colors=INK2, labelsize=7)
    cb.outline.set_visible(False)
    ax.set_xlabel("|n| [rpm]")
    ax.set_ylabel("u_s = sqrt(u_d^2 + u_q^2) [V]")
    ax.set_title("Voltage magnitude vs speed (linear back-EMF region, then the ~131 V limit)", fontsize=9, loc="left")
    save_fig(fig, path)


def fig_tau(tc: Mapping[str, Any], path: Path) -> None:
    """Apparent time constants of pm and stator winding vs segment speed (well-identified pm fits)."""
    ok = [f for f in tc["fits"] if f["ok"]]
    fig, ax = new_axes(7.5, 3.8)
    if ok:
        ax.plot([f["speed"] for f in ok], [f["tau_pm_min"] for f in ok], "o", ms=5, color=SERIES[0], label="pm")
        sw = [f for f in ok if np.isfinite(f["tau_sw_min"]) and f["r2_sw"] > 0.95]
        ax.plot([f["speed"] for f in sw], [f["tau_sw_min"] for f in sw], "s", ms=5, color=SERIES[1],
                label="stator winding (same segments)")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    ax.set_xlabel("median |n| of the constant-load segment [rpm]")
    ax.set_ylabel("apparent time constant [min]")
    ax.set_title("Single-exponential fits after step-like load changes (R^2 > 0.95, tau < duration/2)",
                 fontsize=9, loc="left")
    save_fig(fig, path)


def fig_spikes(P: Prepared, cases: Sequence[tuple[int, int]], path: Path) -> None:
    """Context of a few pm spikes (+-60 s)."""
    fig, axes = new_axes(9.0, 3.2, ncols=len(cases))
    for ax, (pid, i) in zip(np.atleast_1d(axes), cases):
        pm = col(P.profiles[pid], "pm")
        s, e = max(0, i - 120), min(len(pm), i + 120)
        t = (np.arange(s, e) - i) * 0.5
        ax.plot(t, pm[s:e], color=SERIES[0], linewidth=1.2)
        ax.set_title(f"profile {pid}, step {i}", fontsize=8, loc="left")
        ax.set_xlabel("time from spike [s]")
    np.atleast_1d(axes)[0].set_ylabel("pm [deg C]")
    save_fig(fig, path)


# ==============================================================================================
# report
# ==============================================================================================


@dataclass


class Audit:
    """Every number of the audit; the section writers below only format these."""

    cfg: Mapping[str, Any]
    ts: float
    thr: float
    warm_thr: float
    rows: list[dict[str, Any]]
    by_id: dict[int, dict[str, Any]]
    cov: dict[str, Any]
    tc: dict[str, Any]
    vchk: dict[str, Any]
    up: dict[str, Any]
    sh_heads: list[str]
    sh_rows: list[list[Any]]
    exceed: list[str]
    steps: list[list[Any]]
    jumps_co: list[list[Any]]
    jumps_info: dict[str, dict[str, Any]]
    peak_jitter: dict[str, Any]
    ids: list[int]
    missing: list[int]
    hours: np.ndarray
    total_rows: int
    allpm_d: np.ndarray
    dq: np.ndarray
    n_spk: int
    n_tr: int
    spk_prof: list[int]
    spike_cases: list[tuple[int, int]]
    warm: list[dict[str, Any]]
    hotc: list[dict[str, Any]]
    cold_bad: list[dict[str, Any]]
    noise_std: np.ndarray
    noise_mad: np.ndarray
    sw_std: np.ndarray
    sw_mad: np.ndarray
    early: list[float]
    late: list[float]
    h58: dict[str, Any]
    rank58: int
    noise_rank58: int
    spikes_rank58: int
    n_peaks: int
    no_peak: list[int]
    mask_share: float
    end_max: list[int]
    start_max: list[int]
    ok_fits: list[dict[str, Any]]


def peak_jitter(P: Prepared, prominence_k: float, half_width: int) -> dict[str, Any]:
    """Distance (samples) from each raw-pm peak to the nearest peak of the 5-sample median-filtered pm:
    median and p90 over matched peaks, and the number of raw peaks without a filtered peak within
    +-half_width."""
    d: list[int] = []
    for a in P.profiles.values():
        pm = col(a, "pm")
        raw, _ = find_peaks(pm, prominence=prominence_k)
        filt, _ = find_peaks(medfilt(pm, 5), prominence=prominence_k)
        d += [int(np.min(np.abs(filt - i))) if filt.size else 10**9 for i in raw]
    arr = np.array(d)
    ok = arr <= half_width
    return {"n": int(arr.size), "median": float(np.median(arr[ok])) if ok.any() else float("nan"),
            "p90": float(np.quantile(arr[ok], 0.9)) if ok.any() else float("nan"), "unmatched": int((~ok).sum())}


def compute_audit(P: Prepared, cfg: Mapping[str, Any]) -> Audit:
    """Run every audit computation once."""
    ts = float(cfg["sampling"]["ts_s"])
    thr = float(cfg["audit"]["spike_threshold_k"])
    warm_thr = float(cfg["audit"]["warm_start_threshold_k"])
    rows = inventory(P, cfg)
    by_id = {r["id"]: r for r in rows}
    sh_heads, sh_rows = scaling_headroom(P)
    ids = sorted(P.profiles)
    allpm_d = np.concatenate([np.abs(np.diff(col(P.profiles[i], "pm"))) for i in ids])
    noise_mad = np.array([r["noise_mad"] for r in rows])
    h58 = by_id[int(cfg["hpo_profile"])]
    pk = P.peaks["profiles"]
    total_rows = sum(r["rows"] for r in rows)
    tc = time_constants(P, ts)
    by_size = sorted(((r["id"], e["idx"], abs(e["delta"])) for r in rows for e in r["spikes"]), key=lambda x: -x[2])
    jumps_co, jumps_info = jump_coincidence(P, thr)
    cases: list[tuple[int, int]] = []
    for pid, i, _ in by_size:
        if pid not in [c[0] for c in cases] and len(cases) < 3:
            cases.append((pid, i))
    return Audit(
        cfg=cfg, ts=ts, thr=thr, warm_thr=warm_thr, rows=rows, by_id=by_id,
        cov=op_coverage(P), tc=tc, vchk=voltage_check(P), up=upper_range(P),
        sh_heads=sh_heads, sh_rows=sh_rows,
        exceed=sorted({r[0] for r in sh_rows for c in r[1:] if c > 1.0 + 1e-9}),
        steps=step_stats(P, thr), jumps_co=jumps_co, jumps_info=jumps_info,
        peak_jitter=peak_jitter(P, float(cfg["peaks"]["prominence_k"]),
                                int(round(float(cfg["peaks"]["mask_half_width_s"]) / ts))),
        ids=ids, missing=sorted(set(range(min(ids), max(ids) + 1)) - set(ids)),
        hours=np.array([P.hours[i] for i in ids]), total_rows=total_rows,
        allpm_d=allpm_d, dq=np.quantile(allpm_d, [0.5, 0.9, 0.99, 0.999, 0.9999]),
        n_spk=sum(r["n_spikes"] for r in rows), n_tr=sum(r["n_transient"] for r in rows),
        spk_prof=[r["id"] for r in rows if r["n_spikes"]], spike_cases=cases,
        warm=[r for r in rows if r["warm_both"] > warm_thr],
        hotc=[r for r in rows if -r["warm"] > warm_thr],
        cold_bad=[r for r in rows if abs(r["warm"]) > warm_thr],
        noise_std=np.array([r["noise_std"] for r in rows]), noise_mad=noise_mad,
        sw_std=np.array([r["sw_noise_std"] for r in rows]), sw_mad=np.array([r["sw_noise_mad"] for r in rows]),
        early=[r["noise_mad"] for r in rows if r["id"] < 40], late=[r["noise_mad"] for r in rows if r["id"] >= 40],
        h58=h58,
        rank58=sorted((r["pm_max"] for r in rows), reverse=True).index(h58["pm_max"]) + 1,
        noise_rank58=sorted(noise_mad.tolist(), reverse=True).index(h58["noise_mad"]) + 1,
        spikes_rank58=sorted((r["n_spikes"] for r in rows), reverse=True).index(h58["n_spikes"]) + 1,
        n_peaks=sum(len(v["idx"]) for v in pk.values()),
        no_peak=[int(k) for k, v in pk.items() if not v["idx"]],
        mask_share=sum(peak_mask(v["n_samples"], v["mask_intervals"]).sum() for v in pk.values()) / total_rows,
        end_max=[r["id"] for r in rows if r["argmax_frac"] > 0.99],
        start_max=[r["id"] for r in rows if r["argmax_frac"] < 0.01],
        ok_fits=[f for f in tc["fits"] if f["ok"]],
    )


def make_figures(P: Prepared, A: Audit, fig_dir: Path) -> None:
    """Write every audit figure."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_op(A.cov, fig_dir / "op_coverage_speed_is.png")
    fig_dpm(P, A.thr, fig_dir / "pm_step_distribution.png")
    fig_noise(A.rows, fig_dir / "pm_noise_floor.png")
    fig_pm_range(A.rows, A.up["q95"], fig_dir / "pm_range_by_profile.png")
    fig_us(A.vchk, fig_dir / "us_vs_speed.png")
    fig_tau(A.tc, fig_dir / "time_constants.png")
    if A.spike_cases:
        fig_spikes(P, A.spike_cases, fig_dir / "pm_spike_examples.png")


def rel(name: str) -> Path:
    """Figure path relative to reports/."""
    return Path("figures/audit") / name


def sec_summary(A: Audit, P: Prepared) -> list[str]:
    """Title and section 1 (inventory summary)."""
    L: list[str] = []
    add = L.append
    ts, rows, ids, hours, missing, total_rows = A.ts, A.rows, A.ids, A.hours, A.missing, A.total_rows
    src = P.meta["source"]
    add("# Data audit -- measures_v2.csv (step 0)\n")
    add(f"Generated by `scripts/00_audit_data.py` from the cache `data/processed/profiles.npz` "
        f"(source `{src['path']}`, {src['size']:,} bytes, sha256 `{src.get('sha256', '?')}`). "
        f"Configuration: `configs/data.yaml`. Ts = {ts} s. All numbers below are recomputed on every run.\n")

    add("## 1. Inventory summary\n")
    add(md_table(["quantity", "value"], [
        ["rows", total_rows], ["profiles", len(ids)], ["total hours", float(hours.sum())],
        ["profile ids", f"{min(ids)}-{max(ids)}"], ["missing ids in that range", ", ".join(map(str, missing))],
        ["profile length min / median / max [h]", f"{hours.min():.2f} / {np.median(hours):.2f} / {hours.max():.2f}"],
        ["longest profile", f"{ids[int(hours.argmax())]} ({hours.max():.2f} h)"],
        ["shortest profile", f"{ids[int(hours.argmin())]} ({hours.min():.2f} h)"],
        ["profiles < 1 h", sum(h < 1 for h in hours)],
        ["pm min / max [deg C]", f"{min(r['pm_min'] for r in rows):.2f} / {max(r['pm_max'] for r in rows):.2f}"],
        ["coolant min / max [deg C]", f"{min(r['cool_min'] for r in rows):.2f} / {max(r['cool_max'] for r in rows):.2f}"],
        ["contiguity", "every profile_id is one contiguous block (asserted at load); file order is not sorted"],
        ["non-finite values", "none (asserted at load)"],
    ]))
    add("\nThere are no timestamps in the CSV, so time gaps inside a profile cannot be detected directly; "
        "large simultaneous jumps in the temperature channels would indicate concatenated recordings "
        "(see section 3).\n")
    return L


def sec_inventory(A: Audit) -> list[str]:
    """Section 2: per-profile inventory table."""
    L: list[str] = []
    add = L.append
    thr, rows = A.thr, A.rows
    add("## 2. Profile inventory\n")
    add("Columns: rows, hours; pm min/max/mean; coolant min/max; max |delta pm| per 0.5-s step; spikes = "
        f"steps with |delta pm| > {thr:g} K (transient = reverts within 5 s, the rest are persistent level "
        "jumps); pm0-c0 = pm(0) - coolant(0); sw0-c0 = stator_winding(0) - coolant(0); "
        "fold roles for C / A' / B' / D and the fold-C CV group (`-` = test profile, not in the CV pool).\n")
    add(md_table(
        ["id", "rows", "h", "pm min", "pm max", "pm mean", "cool min", "cool max", "max dpm", "spikes",
         "transient", "pm0-c0", "sw0-c0", "C", "A'", "B'", "D", "cv C"],
        [[r["id"], r["rows"], r["hours"], r["pm_min"], r["pm_max"], r["pm_mean"], r["cool_min"], r["cool_max"],
          r["max_dpm"], r["n_spikes"], r["n_transient"], r["warm"], r["warm_sw"], r["C"], r["A'"], r["B'"],
          r["D"], r["cvC"]] for r in rows]))
    add(f"\n![pm range per profile]({rel('pm_range_by_profile.png')})\n")
    return L


def sec_spikes(A: Audit) -> list[str]:
    """Section 3: pm spikes, glitches of the other temperature channels."""
    L: list[str] = []
    add = L.append
    thr, ts, rows, by_id, dq, allpm_d = A.thr, A.ts, A.rows, A.by_id, A.dq, A.allpm_d
    n_spk, n_tr, spk_prof, steps, jumps_co = A.n_spk, A.n_tr, A.spk_prof, A.steps, A.jumps_co
    cases = A.spike_cases
    add("## 3. Spikes, glitches and step statistics\n")
    add(f"- Steps with |delta pm| > {thr:g} K: **{n_spk}** in {len(spk_prof)} profiles "
        f"({n_tr} transient, {n_spk - n_tr} persistent level jumps). Profiles: "
        + ", ".join(f"{r['id']} ({r['n_spikes']})" for r in rows if r["n_spikes"]) + ".")
    add(f"- {sum(1 for i in spk_prof if i >= 40)} of the {len(spk_prof)} affected profiles have id >= 40; "
        f"profiles with id < 40 contain {sum(r['n_spikes'] for r in rows if r['id'] < 40)} spikes.")
    pos = [e["idx"] / by_id[pid]["rows"] for pid in spk_prof for e in by_id[pid]["spikes"]]
    add(f"- Position within the profile: {sum(p < 0.01 for p in pos)} spikes in the first 1 % of a profile, "
        f"{sum(p > 0.99 for p in pos)} in the last 1 %, the rest spread through the sessions.")
    add(f"- |delta pm| per step, all profiles: median {dq[0]:.4f} K, p90 {dq[1]:.4f} K, p99 {dq[2]:.3f} K, "
        f"p99.9 {dq[3]:.3f} K, p99.99 {dq[4]:.3f} K, max {allpm_d.max():.3f} K.\n")
    add("Every pm spike:\n")
    add(md_table(["profile", "step index", "time [min]", "delta pm [K]", "kind"],
                 [[pid, e["idx"], e["idx"] * ts / 60, e["delta"], e["kind"]] for pid in spk_prof
                  for e in by_id[pid]["spikes"]]))
    add("\nPer-step |delta| of every temperature channel (where the maximum occurs: `profile @ step`):\n")
    add(md_table(["channel", "median", "p99", "p99.99", "max", "max at", f"steps > {thr:g} K"], steps, nd=3))
    add(f"\nJump events (steps > {thr:g} K closer than 5 s merged; transient = level back within "
        "max(1 K, 25 % of the excursion) 30 s later; coincident = another temperature channel jumps within "
        "+-1 s):\n")
    add(md_table(["channel", "events", "transient", "coincident", "max excursion [K]", "coincident with (events)"],
                 jumps_co))
    ji = A.jumps_info
    lc, la = ji["coolant"]["largest"], ji["ambient"]["largest"]
    add("\nThe coolant and ambient events are short dips that mostly coincide with each other (largest: "
        f"coolant {lc['before']:.1f} -> {lc['extreme']:.1f} deg C in profile {lc['id']} at step {lc['start']}; "
        f"ambient {la['before']:.1f} -> {la['extreme']:.1f} deg C in profile {la['id']} at step {la['start']}). "
        "A drop of ambient air temperature of this size for a few seconds is physically impossible, so they "
        "are a common-mode artefact of the thermocouple acquisition, not coolant-loop events. Events in "
        f"profiles with id < 40 / >= 40: coolant {ji['coolant']['n_lt40']} / {ji['coolant']['n_ge40']}, ambient "
        f"{ji['ambient']['n_lt40']} / {ji['ambient']['n_ge40']}. pm spikes come through the rotor telemetry and "
        f"never coincide with them. stator_winding and stator_tooth never jump by more than {thr:g} K per "
        "step, so there is no sign of concatenated recordings inside a profile.\n")
    add(f"![per-step delta pm]({rel('pm_step_distribution.png')})\n")
    if cases:
        add(f"![largest pm spikes]({rel('pm_spike_examples.png')})\n")
    return L


def sec_starts(A: Audit, P: Prepared) -> list[str]:
    """Section 4: start conditions (warm / hot-coolant starts)."""
    L: list[str] = []
    add = L.append
    warm_thr, rows, warm, hotc, cold_bad = A.warm_thr, A.rows, A.warm, A.hotc, A.cold_bad
    add("## 4. Start conditions (warm starts)\n")
    head4 = ["id", "pm(0)", "coolant(0)", "ambient(0)", "pm(0)-coolant(0)", "pm(0)-ambient(0)",
             "sw(0)-coolant(0)", "C", "A'", "B'", "D"]

    def r4(r: Mapping[str, Any]) -> list[Any]:
        return [r["id"], r["pm0"], r["cool0"], r["amb0"], r["warm"], r["warm_amb"], r["warm_sw"], r["C"], r["A'"], r["B'"],
                r["D"]]

    wv = np.array([r["warm"] for r in rows])
    av = np.array([r["warm_amb"] for r in rows])
    room = [r for r in rows if abs(r["warm_amb"]) <= warm_thr and r["warm"] > 0]
    gap = np.array([r["amb0"] - r["cool0"] for r in room]) if room else np.array([np.nan])
    add(f"{len(room)} profiles start with the rotor within +-{warm_thr:g} K of the ambient but above the coolant "
        f"(coolant {np.nanquantile(gap, 0.1):.1f}-{np.nanquantile(gap, 0.9):.1f} K below ambient, p10-p90), so "
        "pm(0) - coolant(0) alone over-counts warm starts. Two kinds of start condition break a "
        "boundary-temperature (cold) initialisation:\n")
    add(f"**Warm starts** -- rotor more than {warm_thr:g} K above both coolant and ambient, i.e. heat left "
        f"from previous operation ({len(warm)} profiles):\n")
    add(md_table(head4, [r4(r) for r in sorted(warm, key=lambda r: -r["warm_both"])]))
    add(f"\n**Hot-coolant starts** -- coolant more than {warm_thr:g} K above pm(0), i.e. the coolant loop is "
        f"pre-heated above the rotor temperature ({len(hotc)} profiles; in "
        + (", ".join(str(r["id"]) for r in hotc if r["warm_amb"] > 20.0) or "none")
        + " the rotor itself is already > 20 K above ambient):\n")
    add(md_table(head4, [r4(r) for r in sorted(hotc, key=lambda r: r["warm"])]))
    add(f"\nAll profiles: pm(0) - coolant(0) median {np.median(wv):.2f} K, min {wv.min():.2f} K, max {wv.max():.2f} K; "
        f"pm(0) - ambient(0) median {np.median(av):.2f} K, min {av.min():.2f} K, max {av.max():.2f} K. "
        f"|pm(0) - coolant(0)| > {warm_thr:g} K in {len(cold_bad)} profiles (cold init at the coolant "
        f"starts > {warm_thr:g} K off there); |pm(0) - ambient(0)| > {warm_thr:g} K in "
        f"{int((np.abs(av) > warm_thr).sum())} profiles; {int((np.abs(wv) <= 2).sum())} profiles start "
        "within +-2 K of the coolant. Test profiles with |pm(0) - coolant(0)| > "
        f"{warm_thr:g} K: " + "; ".join(
            f"{FOLD_LABEL[n]}: " + (", ".join(f"{r['id']} ({r['warm']:+.1f} K)" for r in cold_bad if r['id'] in f.test) or "none")
            for n, f in P.folds.items()) + ".\n")
    return L


def sec_coverage(A: Audit) -> list[str]:
    """Section 5: operating-point coverage."""
    L: list[str] = []
    add = L.append
    cov = A.cov
    add("## 5. Operating-point coverage\n")
    add(f"Speed range {cov['n_min']:.1f} .. {cov['n_max']:.1f} rpm, i_s max {cov['is_max']:.1f} A "
        f"(torque excluded). {cov['n_bins_visited']} of {cov['n_bins']} bins (100 rpm x 5 A) are visited.\n")
    add(md_table(["share of all samples", "value"], [[k, f"{100 * v:.2f} %"] for k, v in cov["shares"].items()]))
    add("\nFold test sets vs training coverage of the (n, i_s) plane: bins visited by the test profiles whose "
        "training count is below a minimum, and the share of test samples falling in such bins:\n")
    add(md_table(["fold", "min train count", "test bins", "test bins below min", "test samples there"],
                 [[a, b, c, d, f"{100 * e:.2f} %"] for a, b, c, d, e in cov["fold_cov"]]))
    add(f"\n![operating points]({rel('op_coverage_speed_is.png')})\n")
    return L


def sec_noise(A: Audit) -> list[str]:
    """Section 6: pm noise floor."""
    L: list[str] = []
    add = L.append
    cfg, rows = A.cfg, A.rows
    noise_std, noise_mad, sw_std, sw_mad = A.noise_std, A.noise_mad, A.sw_std, A.sw_mad
    early, late = A.early, A.late
    add("## 6. pm noise floor\n")
    add(f"Residual of pm against a centred moving average of {int(cfg['audit']['noise_ma_window'])} samples "
        "(30 s), edges dropped. The std is inflated by spikes; 1.4826 x MAD is the robust estimate.\n")
    add(md_table(["statistic over profiles", "pm std [K]", "pm robust [K]", "stator_winding std [K]",
                  "stator_winding robust [K]"],
                 [["median", float(np.median(noise_std)), float(np.median(noise_mad)), float(np.median(sw_std)),
                   float(np.median(sw_mad))],
                  ["min", float(noise_std.min()), float(noise_mad.min()), float(sw_std.min()), float(sw_mad.min())],
                  ["max", float(noise_std.max()), float(noise_mad.max()), float(sw_std.max()), float(sw_mad.max())]],
                 nd=4))
    add(f"\nRobust pm noise: profiles with id < 40 median {np.median(early):.4f} K, id >= 40 median "
        f"{np.median(late):.4f} K (the later sessions use a noisier rotor telemetry). "
        f"Noisiest profiles (robust): " + ", ".join(
            f"{r['id']} ({r['noise_mad']:.3f} K)" for r in sorted(rows, key=lambda r: -r["noise_mad"])[:5]) + ".\n")
    add("Per profile:\n")
    add(md_table(["id", "pm std", "pm robust", "sw std", "sw robust", "peaks (prom >= 5 K)"],
                 [[r["id"], r["noise_std"], r["noise_mad"], r["sw_noise_std"], r["sw_noise_mad"], r["n_peaks"]]
                  for r in rows], nd=4))
    add(f"\n![noise floor]({rel('pm_noise_floor.png')})\n")
    return L


def sec_tau(A: Audit) -> list[str]:
    """Section 7: apparent rotor time constants."""
    L: list[str] = []
    add = L.append
    tc, ok_fits = A.tc, A.ok_fits
    add("## 7. Dominant rotor time constants (best effort)\n")
    add(f"Constant-load segments: i_s within max(5 A, 10 %) and |n| within max(50 rpm, 5 %) for >= "
        f"{tc['min_len_s'] / 60:.0f} min (5-sample median filter). {tc['n_regions']} segments found; "
        f"{len(tc['fits'])} show a pm transient >= 3 K with coolant range <= 3 K and were fitted with "
        "pm(t) = y_inf + A exp(-t/tau); a fit counts as identified when R^2 > 0.95 and tau < duration/2. "
        "The segment starts with the stator not in equilibrium, so tau is an *apparent* dominant time "
        "constant, not a modal one.\n")
    if ok_fits:
        tp = np.array([f["tau_pm_min"] for f in ok_fits])
        tsw = np.array([f["tau_sw_min"] for f in ok_fits if np.isfinite(f["tau_sw_min"]) and f["r2_sw"] > 0.95])
        add(f"Identified pm fits: {len(ok_fits)}; tau_pm median {np.median(tp):.1f} min, IQR "
            f"{np.quantile(tp, 0.25):.1f}-{np.quantile(tp, 0.75):.1f} min, range {tp.min():.1f}-{tp.max():.1f} min. "
            + (f"Stator winding on the same segments: median {np.median(tsw):.1f} min "
               f"(n = {len(tsw)})." if len(tsw) else "") + "\n")
        sp = np.array([f["speed"] for f in ok_fits])
        bands = [(0, 1500), (1500, 3500), (3500, 7000)]
        add(md_table(["|n| band [rpm]", "fits", "median tau_pm [min]"],
                     [[f"{lo}-{hi}", int(((sp >= lo) & (sp < hi)).sum()),
                       float(np.median(tp[(sp >= lo) & (sp < hi)])) if ((sp >= lo) & (sp < hi)).any() else float("nan")]
                      for lo, hi in bands], nd=1))
    else:
        add("No segment passed the identification criteria.\n")
    add("\nAll fitted segments:\n")
    add(md_table(["id", "start [min]", "dur [min]", "|n| [rpm]", "i_s [A]", "delta pm [K]", "tau_pm [min]", "R^2",
                  "RMSE [K]", "tau_sw [min]", "R^2 sw", "identified"],
                 [[f["id"], f["start_min"], f["dur_min"], f["speed"], f["i_s"], f["dpm"], f["tau_pm_min"], f["r2"],
                   f["rmse"], f["tau_sw_min"], f["r2_sw"], f["ok"]] for f in tc["fits"]], nd=2))
    add(f"\n![time constants]({rel('time_constants.png')})\n")
    return L


def sec_voltage(A: Audit) -> list[str]:
    """Section 8: reference-or-measured voltage check."""
    L: list[str] = []
    add = L.append
    add("## 8. Are u_d / u_q controller references or measurements?\n")
    v = A.vchk
    add("The local papers do not say how the voltages are obtained (TPEL 2021: Table II 'measured input and "
        "target parameters'; signals recorded by dSPACE ADCs synchronised with the control task). Evidence "
        "from the data:\n")
    add(md_table(["check", "result"], [
        ["max u_s", f"{v['us_max']:.2f} V"],
        ["u_s quantiles p50 / p99 / p99.9 / p99.99", " / ".join(f"{x:.2f}" for x in v["us_q"].values()) + " V"],
        ["samples within 0.5 / 1 / 2 V of the max", " / ".join(str(x) for x in v["us_top"].values())],
        ["mode of u_s above 100 V", f"{v['us_mode_upper']:.1f} V"],
        ["share of all samples with 129 < u_s < 133 V", f"{100 * v['us_band_131']:.2f} %"],
        ["per-profile p99 of u_s (profiles reaching > 3000 rpm): min / median / max (n)",
         "{:.2f} / {:.2f} / {:.2f} V ({})".format(*v["us_p99_profiles"])],
        ["u_s at |n| > 4000 rpm: median / p5 / p99 (n)", "{:.2f} / {:.2f} / {:.2f} V ({})".format(*v["us_hs"])],
        ["median i_d at |n| > 4000 rpm (field weakening)", f"{v['id_hs_median']:.1f} A"],
        ["standstill, i_s < 2 A: n, median u_d, median u_q, u_s p5-p95",
         "{} samples, {:.3f} V, {:.3f} V, {:.3f}-{:.3f} V".format(*v["standstill"])],
        ["|n| > 1500 rpm with u_s < 5 V and i_s < 10 A (pulses blocked): samples, profiles, median |n|, median u_s, "
         "i_s p95, back-EMF expected there from psi",
         "{} samples, profiles {}, {:.0f} rpm, {:.3f} V, {:.2f} A, ~{:.0f} V".format(
             v["blocked"]["n"], ", ".join(map(str, v["blocked"]["ids"])) or "-", v["blocked"]["speed_med"],
             v["blocked"]["us_med"], v["blocked"]["is_p95"], v["blocked"]["emf_expected"])],
        ["|n| > 1500 rpm with u_s < 5 V and i_s > 50 A (active-short-circuit-like): samples, profiles, median i_d",
         "{} samples, profiles {}, {:.1f} A".format(v["asc"]["n"], ", ".join(map(str, v["asc"]["ids"])) or "-",
                                                     v["asc"]["id_med"])],
        ["per-step |delta u_s| p50 / p99 / p99.99 / max", " / ".join(f"{x:.2f}" for x in v["jumps"]["dus_q"])
         + f" / {v['jumps']['dus_max']:.2f} V"],
        ["steps with |delta u_s| > 20 V; share with a simultaneous |delta i_s| > 10 A or |delta n| > 100 rpm",
         f"{v['jumps']['n_big']}; {100 * v['jumps']['big_with_current_or_speed']:.1f} %"],
    ]))
    add("\nQuantisation (unique values overall; median and p99 spacing of the sorted unique values inside a "
        "dense band):\n")
    add(md_table(["signal", "unique", "samples", "median spacing", "p99 spacing"],
                 [[k, a, b, f"{c:.3g}", f"{d:.3g}"] for k, (a, b, c, d) in v["quant"].items()]))
    add("\nSteady-state dq voltage equations fitted by least squares on |n| > 500 rpm (w = mechanical rad/s, "
        "so inductances absorb the pole-pair number); residual std by current band:\n")
    add(md_table(["model", "R^2", "residual std [V]", "i_s 0-10 A", "10-50 A", "50-150 A", "150-400 A"],
                 [[k, d["r2"], d["res_std"], *d["by_i"]] for k, d in v["veq"].items()], nd=3))
    ps = v["psi"]
    add(f"\nFlux-linkage proxy at low load (|n| > 1000 rpm, i_s < 30 A, u_q > 5 V; n = {ps['n']}): "
        f"psi = u_q / w = {ps['psi60']:.5f} V s/rad at pm = 60 deg C, slope {ps['slope']:.3e} V s/rad/K "
        f"= **{ps['pct_per_k']:.3f} %/K** (R^2 {ps['r2']:.3f}); controlling for i_d, i_q and |n|: "
        f"{ps['pct_per_k_ctrl']:.3f} %/K. Correlation of psi with pm {ps['corr_pm']:.3f}, with stator winding "
        f"{ps['corr_sw']:.3f}. NdFeB remanence drifts about -0.1 %/K.\n")
    add(f"![u_s vs speed]({rel('us_vs_speed.png')})\n")
    add("Reading: (0) the strongest evidence is the pulses-blocked episodes: the machine spins at "
        f"~{v['blocked']['speed_med']:.0f} rpm with zero current, so its terminals carry the back-EMF "
        f"(~{v['blocked']['emf_expected']:.0f} V from the flux proxy below), yet the logged u_s is "
        f"{v['blocked']['us_med']:.2f} V -- a terminal-voltage measurement cannot read ~0 V there, a controller "
        "reference (zeroed while the modulator is disabled) does; (i) there is no hard clamp at a single value -- "
        f"{100 * v['us_band_131']:.0f} % of all samples sit in the 129-133 V band (mode {v['us_mode_upper']:.1f} V) "
        f"at high speed (field weakening, median i_d {v['id_hs_median']:.0f} A above 4000 rpm), with a soft tail "
        f"to the maximum {v['us_max']:.1f} V; (ii) at standstill with zero current u_q sits at "
        f"{v['standstill'][2]:+.2f} V instead of 0 V, an offset typical of a controller output "
        "(dead-time / offset compensation) or of an uncompensated sensor offset; (iii) no ADC quantisation "
        "grid is visible at 2 Hz (the logged values are presumably averaged or filtered); (iv) the "
        "steady-state dq equations explain " + " / ".join(f"{100 * d['r2']:.1f} %" for d in v["veq"].values())
        + " of the variance of u_q / u_d, the u_q residual is largest at "
        "i_s < 10 A, where the unmodelled magnet-temperature dependence of the back-EMF dominates, and the "
        "u_d residual at low current is small (no strong dead-time signature). Verdict: u_d/u_q are almost "
        "certainly controller reference voltages (averaged/filtered to 2 Hz), not measurements; the source is "
        "not documented in the local papers, so this stays an inference. Either way the "
        "product ECU only has reference voltages, so the models must not rely on inverter-nonlinearity-free "
        "voltages. The temperature sensitivity of the flux proxy (above) is what makes psi_q a useful input "
        "regardless of the voltage source.\n")
    return L


def sec_folds(A: Audit, P: Prepared) -> list[str]:
    """Section 9: folds, upper-range coverage, scaling headroom, CV groups."""
    L: list[str] = []
    add = L.append
    cfg, up, sh_heads, sh_rows, exceed = A.cfg, A.up, A.sh_heads, A.sh_rows, A.exceed
    add("## 9. Folds\n")
    fold_rows = []
    for name, f in P.folds.items():
        fold_rows.append([FOLD_LABEL[name], len(f.train), sum(P.hours[i] for i in f.train),
                          ", ".join(map(str, f.val)), ", ".join(map(str, f.hpo)) or "-",
                          ", ".join(map(str, f.test)), sum(P.hours[i] for i in f.test)])
    add(md_table(["fold", "train profiles", "train h", "val", "hpo", "test", "test h"], fold_rows))
    add("\nAll ids exist and the roles of each fold are disjoint and cover all 69 profiles (asserted in "
        "`thermal.data.splits`).\n")
    add("### 9.1 Upper pm range covered by the test sets?\n")
    add(f"Global pm: 95th percentile {up['q95']:.2f} deg C, 99th percentile {up['q99']:.2f} deg C, max "
        f"{up['gmax']:.2f} deg C (profile {up['gmax_id']}).\n")
    add(md_table(["fold", "train max", "val/hpo max", "test max", "test profile maxima", "rank of hottest test profile",
                  "test share of hours", "share of samples > p95 in test", "share of samples > p99 in test",
                  "test samples > train max"],
                 [[r["fold"], r["train_max"], r["val_max"], r["test_max"],
                   ", ".join(f"{k}: {v:.1f}" for k, v in r["test_max_by_id"].items()), r["test_top_rank"],
                   f"{100 * r['test_hours_share']:.1f} %", f"{100 * r['share_gt_q95_in_test']:.1f} %",
                   f"{100 * r['share_gt_q99_in_test']:.1f} %", r["test_gt_trainmax"]] for r in up["rows"]]))
    add("\n### 9.2 Max-abs scaling headroom\n")
    add("max |x| over the held-out profiles divided by the training max-abs scale of that fold (> 1 means the "
        "held-out data leave [-1, 1]); scale constants are in `data/processed/stats_<fold>.json`.\n")
    add(md_table(sh_heads, sh_rows, nd=3))
    add(f"\nChannels exceeding 1 in at least one held-out set: {', '.join(exceed) if exceed else 'none'}.\n")
    add("### 9.3 5-fold profile-grouped CV (conformal calibration)\n")
    add(f"Per fold, over its non-test pool, seed {cfg['cv']['seed']}, balanced by hours (LPT greedy):\n")
    cv_rows = []
    for name in P.folds:
        for g, grp in enumerate(P.cv[name]):
            cv_rows.append([FOLD_LABEL[name], g, len(grp), sum(P.hours[i] for i in grp), ", ".join(map(str, grp))])
    add(md_table(["fold", "group", "profiles", "hours", "ids"], cv_rows))
    return L


def sec_hpo(A: Audit, P: Prepared) -> list[str]:
    """Section 10: model-selection / HPO profile."""
    L: list[str] = []
    add = L.append
    rows, warm_thr, h58 = A.rows, A.warm_thr, A.h58
    rank58, noise_rank58, spikes_rank58 = A.rank58, A.noise_rank58, A.spikes_rank58
    add("\n## 10. Model-selection / HPO profile 58\n")
    add(md_table(["check", "value"], [
        ["hours", f"{h58['hours']:.2f} h"],
        ["pm max", f"{h58['pm_max']:.2f} deg C (rank {rank58} of {len(rows)} profiles)"],
        ["pm(0) - coolant(0) / pm(0) - ambient(0)",
         f"{h58['warm']:.2f} K / {h58['warm_amb']:.2f} K "
         f"({'warm' if h58['warm_both'] > warm_thr else ('hot-coolant' if -h58['warm'] > warm_thr else 'near-coolant')} start)"],
        ["roles", f"C: {h58['C']}, A': {h58[chr(65) + chr(39)]}, B': {h58[chr(66) + chr(39)]}"],
        ["in any test set", "no" if all(58 not in f.test for f in P.folds.values()) else "YES"],
        ["pm spikes (> 2 K/step)", f"{h58['n_spikes']} ({h58['n_transient']} transient) -- rank {spikes_rank58} of {len(rows)}"],
        ["robust pm noise", f"{h58['noise_mad']:.4f} K (rank {noise_rank58} of {len(rows)}, 1 = noisiest)"],
        ["prominence-5 K peaks", h58["n_peaks"]],
    ]))
    return L


def sec_peaks(A: Audit) -> list[str]:
    """Section 11: peak labels."""
    L: list[str] = []
    add = L.append
    cfg, n_peaks, no_peak, mask_share = A.cfg, A.n_peaks, A.no_peak, A.mask_share
    end_max, start_max = A.end_max, A.start_max
    add("\n## 11. Peak labels (`data/processed/peaks.json`)\n")
    add(f"find_peaks on raw pm, prominence >= {cfg['peaks']['prominence_k']} K, mask +-{cfg['peaks']['mask_half_width_s'] / 60:.0f} min: "
        f"{n_peaks} peaks; {len(no_peak)} profiles without any peak ({', '.join(map(str, sorted(no_peak)))}); "
        f"masked share of all samples {100 * mask_share:.1f} %. Profiles whose pm maximum lies in the last 1 % "
        f"(no peak at the maximum, `argmax` stored separately): {', '.join(map(str, end_max)) or 'none'}; in the first 1 %: "
        f"{', '.join(map(str, start_max)) or 'none'}. Sensitivity to telemetry noise: compared with peaks of the "
        f"5-sample median-filtered pm, {A.peak_jitter['n'] - A.peak_jitter['unmatched']} of {A.peak_jitter['n']} "
        f"raw peaks have a filtered peak within the +-{cfg['peaks']['mask_half_width_s'] / 60:.0f} min window "
        f"(distance median {A.peak_jitter['median']:.0f}, p90 {A.peak_jitter['p90']:.0f} samples: flat noisy "
        f"tops), {A.peak_jitter['unmatched']} do not (their prominence depends on noise).\n")
    return L


def key_numbers(A: Audit) -> dict[str, Any]:
    """Key numbers for implications() and the console summary."""
    return {
        "rows": A.total_rows, "hours": float(A.hours.sum()), "missing": A.missing, "n_spikes": A.n_spk,
        "n_transient": A.n_tr, "spike_profiles": A.spk_prof,
        "warm": [(r["id"], r["warm"], r["warm_both"]) for r in sorted(A.warm, key=lambda r: -r["warm_both"])],
        "hotc": [(r["id"], r["warm"]) for r in sorted(A.hotc, key=lambda r: r["warm"])],
        "cold_bad": [r["id"] for r in A.cold_bad], "jumps_co": A.jumps_co,
        "noise_med_mad": float(np.median(A.noise_mad)), "noise_med_std": float(np.median(A.noise_std)),
        "noise_early": float(np.median(A.early)), "noise_late": float(np.median(A.late)),
        "h58": A.h58, "rank58": A.rank58, "noise_rank58": A.noise_rank58, "spikes_rank58": A.spikes_rank58,
        "up": A.up, "exceed": A.exceed, "tau_ok": len(A.ok_fits),
        "tau_med": float(np.median([f["tau_pm_min"] for f in A.ok_fits])) if A.ok_fits else float("nan"),
        "psi": A.vchk["psi"], "cov": A.cov, "dq": A.dq.tolist(), "n_peaks": A.n_peaks, "no_peak": A.no_peak,
        "end_max": A.end_max, "steps": A.steps, "dpm_max": float(A.allpm_d.max()), "thr": A.thr,
        "hotc_warm_rotor": [(r["id"], r["pm0"], r["warm_amb"]) for r in A.hotc if r["warm_amb"] > 20.0],
        "standstill_uq": A.vchk["standstill"][2], "blocked": A.vchk["blocked"],
    }


def write_report(P: Prepared, cfg: Mapping[str, Any], out_md: Path, fig_dir: Path) -> dict[str, Any]:
    """Run every audit, write the figures and the markdown; returns the key numbers."""
    A = compute_audit(P, cfg)
    make_figures(P, A, fig_dir)
    L = sec_summary(A, P) + sec_inventory(A) + sec_spikes(A) + sec_starts(A, P) + sec_coverage(A) + \
        sec_noise(A) + sec_tau(A) + sec_voltage(A) + sec_folds(A, P) + sec_hpo(A, P) + sec_peaks(A)
    key = key_numbers(A)
    L.append(implications(key, cfg))
    out_md.write_text("\n".join(L) + "\n", encoding="utf-8")
    return key


def implications(k: Mapping[str, Any], cfg: Mapping[str, Any]) -> str:
    """Short implications section, driven by the computed numbers."""
    up = {r["fold"]: r for r in k["up"]["rows"]}
    c = up["C"]
    lines = ["## 12. Implications\n"]
    lines.append(
        f"1. **Accuracy floor.** The robust pm noise floor is {k['noise_med_mad']:.3f} K (median over profiles; "
        f"{k['noise_early']:.3f} K for ids < 40, {k['noise_late']:.3f} K for ids >= 40) and the thermocouples are "
        f"class 1 (+-1.5 K). pm glitches of {k['thr']:g}-{k['dpm_max']:.1f} K per step exist; any raw L-inf on pm "
        "therefore includes "
        f"label noise. Report L-inf also on the 5-sample median-filtered target (or with the {k['n_spikes']} "
        "spike steps masked) next to the raw L-inf; the 0.1 K goal is ~1-2 orders of magnitude below what the "
        "labels support.")
    lines.append(
        f"2. **Start conditions.** Warm starts (rotor > {cfg['audit']['warm_start_threshold_k']:g} K above "
        "coolant and ambient): " + ", ".join(f"{i} ({w:+.1f} K vs coolant)" for i, w, _ in k["warm"])
        + ". Hot-coolant starts (coolant pre-heated above the rotor): "
        + ", ".join(f"{i} ({w:+.1f} K)" for i, w in k["hotc"])
        + f". In total {len(k['cold_bad'])} profiles have |pm(0) - coolant(0)| > "
        f"{cfg['audit']['warm_start_threshold_k']:g} K, and no boundary-temperature initialisation fits all of "
        "them (a warm rotor is above coolant and ambient; in the hot-coolant starts "
        + ", ".join(f"{i} (pm(0) {t:.0f} deg C, {d:+.0f} K vs ambient)" for i, t, d in k["hotc_warm_rotor"])
        + " the ambient is far off too). Under cold init, report L-inf per start class, select models on the "
        "20-min-burn-in L-inf, keep the oracle protocol, and treat the NVM state hand-over as the product "
        "answer. The fold-C test profiles 53 (+32 K) and 48 (+10 K) will dominate cold-init L-inf on G.")
    lines.append(
        f"3. **HPO profile 58** is confirmed as a valid choice ({k['h58']['hours']:.2f} h, pm max "
        f"{k['h58']['pm_max']:.1f} deg C, pm(0) only {k['h58']['warm']:.1f} K above the coolant, in no test set), "
        f"but it carries {k['h58']['n_spikes']} pm "
        f"spikes (rank {k['spikes_rank58']}) and its noise ranks {k['noise_rank58']} of 69: selecting on raw "
        "L-inf of 58 would partly select on telemetry glitches. Select on the median-filtered / spike-masked L-inf.")
    lines.append(
        f"4. **Upper range.** Fold C test reaches {c['test_max']:.1f} deg C vs a training max of "
        f"{c['train_max']:.1f} deg C; {100 * c['share_gt_q95_in_test']:.1f} % of all samples above the global "
        f"p95 ({k['up']['q95']:.1f} deg C) are in G (G holds {100 * c['test_hours_share']:.1f} % of the hours). "
        + "; ".join(f"{f}: test max {r['test_max']:.1f}, {100 * r['share_gt_q95_in_test']:.1f} % of > p95"
                    for f, r in up.items() if f != "C")
        + ". The hottest profile overall is "
        f"{k['up']['gmax_id']} ({k['up']['gmax']:.1f} deg C; role "
        + ", ".join(f"{f}: {r}" for f, r in k["up"]["gmax_roles"].items()) + "). "
        + ", ".join(f for f, r in up.items() if r["share_gt_q99_in_test"] == 0.0)
        + " test sets contain no sample above the global p99 "
        f"({k['up']['q99']:.1f} deg C): hot-spot / peak-error claims must rest on fold C.")
    lines.append(
        "5. **Scaling.** Exact training max-abs leaves held-out data outside [-1, 1] for: "
        + (", ".join(k["exceed"]) if k["exceed"] else "no channel")
        + ". Before int8 export, replace them by fixed physical limits above every observed value (e.g. "
        "|u_d|, |u_q|, u_s 135 V; |i_d|, |i_q| 320 A; i_s 370 A; |n| 6500 rpm; T_c 120 deg C; T_a 50 deg C; "
        "derived channels as products of these) so the NPU input range is fold-independent and "
        "saturation-free; keep per-fold max-abs only for float experiments.")
    lines.append(
        f"6. **Flux proxy.** psi_q = u_q/w at low load drifts {k['psi']['pct_per_k']:.3f} %/K with pm "
        f"({k['psi']['pct_per_k_ctrl']:.3f} %/K controlling for currents and speed): the voltages carry "
        "magnet-temperature information, which supports keeping psi_q (and the drift-correction ablation). "
        f"The voltages are almost certainly controller references (u_s {k['blocked']['us_med']:.2f} V at "
        f"~{k['blocked']['speed_med']:.0f} rpm with pulses blocked, where a measurement would show "
        f"~{k['blocked']['emf_expected']:.0f} V back-EMF; {k['standstill_uq']:+.2f} V u_q offset at standstill), which is "
        "also what a product ECU provides -- good for transfer, but inverter non-linearity is not in them.")
    lines.append(
        f"7. **Time constants.** {k['tau_ok']} constant-load segments give identified apparent pm time constants "
        + (f"with median {k['tau_med']:.1f} min" if k["tau_ok"] else "")
        + "; tau_pm shrinks with speed (convection), supporting speed-scheduled poles, and the planned "
        "pole grid (15 s ... 100 min) brackets the apparent values. Standstill with zero current "
        f"(cool-down phases) is {100 * k['cov']['shares']['standstill (|n| < 10 rpm and i_s < 5 A)']:.1f} % "
        "of samples, always with coolant flowing; standstill without coolant flow is absent.")
    jc = {r[0]: r for r in k["jumps_co"]}
    lines.append(
        f"8. **Input glitches.** coolant ({jc['coolant'][1]} jump events, {jc['coolant'][2]} transient, max "
        f"excursion {jc['coolant'][4]:.1f} K) and ambient ({jc['ambient'][1]} events, {jc['ambient'][3]} "
        "coincident with another channel) carry common-mode dips of several seconds. They are model INPUTS "
        "and feed the boundary states directly, so the feature contract should get a cheap de-glitch stage "
        "for T_c and T_a (e.g. 5-sample median or a rate limiter of ~1 K/step, identical in numpy and C) -- "
        "to be decided with the step-1 anchors. stator_yoke has "
        f"{jc['stator_yoke'][1]} jump event(s) (profile 70), a target-side glitch to mask in metrics.")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(resolve("configs/data.yaml")))
    ap.add_argument("--rebuild", action="store_true", help="re-parse the CSV even if the cache is valid")
    ap.add_argument("--prepare-only", action="store_true", help="write data/processed/* and stop")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    t0 = time.perf_counter()
    P = prepare(cfg, args.rebuild)
    print(f"prepare: {len(P.profiles)} profiles, first load {P.t_first_load_s:.2f} s, "
          f"cache load {P.t_cache_load_s:.3f} s, total {time.perf_counter() - t0:.2f} s")
    if args.prepare_only:
        return 0
    t1 = time.perf_counter()
    key = write_report(P, cfg, resolve(cfg["paths"]["report_md"]), resolve(cfg["paths"]["figures_dir"]))
    print(f"audit: {resolve(cfg['paths']['report_md'])} written in {time.perf_counter() - t1:.1f} s "
          f"(spikes {key['n_spikes']}, warm starts {len(key['warm'])}, robust noise {key['noise_med_mad']:.4f} K)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
