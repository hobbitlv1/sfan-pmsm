"""Step 12 part 2 analyses on the returned matrix (``transfer_report.collect`` calls ``analyses``).

* **Decision rule of the pre-registration** (``reports/step12_transfer.md`` §0.3, verbatim): our number is called
  better / worse than a published number only when our 3-seed mean differs from it by more than our seed std
  (population std, ddof 0); otherwise "indistinguishable". Published "best run" rows are information only.
* **Start-class pools** of the cross-validation folds: per-profile metrics of every (fold, seed, test profile),
  grouped by start class (warm / near_coolant / hot_coolant), mean ± std and max.
* **Out-of-fold extras**: the held-out headline test profiles (RWTH 32 / 34, HUST 6 / 15) predicted by the cv-fold
  models, pooled over folds and seeds.
* **HUST cv sessions**: per-session rotor metrics (warm starts 10 / 12, ultra-low-speed 0 / 14, low-speed 1 / 7).
* **Device comparison**: the four M4 pilot cells (``reports/runs/step12/_pilot_m4``) vs the same seed-0 cells of the
  GPU matrix (the specification style: differences of the test metrics).
* **Worst events**: per test profile, where the rotor's |e| peaks and what the motor was doing (start transient,
  idle / cool-down, label blip, dynamic, steady load), per seed, for the lsq and cold inits.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from thermal.data import external
from thermal.eval.metrics import compute_spike_mask, median5
from thermal.train.transfer import RUNS_ROOT, load_run

RWTH_PUB: dict[str, dict[str, float]] = {
    "TNN-VN mean": {"mae": 1.56, "rmse": 1.89, "linf": 6.18},
    "grey-box LPTN": {"mae": 1.22, "rmse": 1.48, "linf": 5.05},
}
RWTH_INFO: dict[str, dict[str, float]] = {"TNN-VN best run (information only)": {"mae": 0.76, "rmse": 0.87, "linf": 3.75}}
HUST_PUB: dict[str, float] = {"rotor/mse": 4.04, "rotor/linf": 4.70, "active_wind/mse": 2.47, "active_wind/linf": 4.00,
                              "stator/mse": 1.02, "stator/linf": 3.00, "node_mean_mse": 2.04, "node_max_linf": 4.70}
HUST_SESSION_NOTE: dict[int, str] = {0: "ultra-low speed (≤ 56 rpm)", 14: "ultra-low speed (≤ 31 rpm)",
                                     1: "low speed (≤ 506 rpm)", 7: "low speed (≤ 327 rpm)", 10: "warm start +18.5 K",
                                     12: "warm start +18.0 K", 2: "3.7 h, rotor 69 °C", 4: "hottest, rotor 78 °C",
                                     5: "rotor 74 °C, 60-min stop"}


def verdict(mean: float, std: float, pub: float) -> str:
    """§0.3: better / worse only if |mean - pub| > std (population std of our seeds)."""
    if not (math.isfinite(mean) and math.isfinite(pub)):
        return "–"
    s = std if math.isfinite(std) else 0.0
    d = mean - pub
    if abs(d) <= s:
        return "indistinguishable"
    return "better" if d < 0 else "worse"


def _ms(v: Mapping[str, Any], nd: int = 2) -> str:
    m, s = v.get("mean", math.nan), v.get("std", math.nan)
    if not math.isfinite(m):
        return "–"
    return f"{m:.{nd}f}" + (f" ± {s:.{nd}f}" if math.isfinite(s) else "")


def _stats(vals: Sequence[float]) -> dict[str, Any]:
    v = np.asarray([x for x in vals if x is not None and math.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return {"mean": math.nan, "std": math.nan, "max": math.nan, "n": 0}
    return {"mean": float(v.mean()), "std": float(v.std()), "max": float(v.max()), "min": float(v.min()), "n": int(v.size)}


# ----------------------------------------------------------------------------------------------
# decision rule
# ----------------------------------------------------------------------------------------------
def rwth_verdicts(rows: Sequence[Mapping[str, Any]], fold: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Verdict of every SFAN row (all inits) against TNN-VN mean and the grey-box LPTN, per metric; best run info."""
    lines = [f"### RWTH `{fold}`: §0.3 decision rule (rotor over 32 + 34; our 3-seed mean vs published; better / worse "
             "only if the difference exceeds our seed std)", "",
             "| SFAN | init | MAE | RMSE | L∞ | vs TNN-VN mean (1.56 / 1.89 / 6.18) | vs grey-box LPTN (1.22 / 1.48 / 5.05) | "
             "vs TNN-VN best run (0.76 / 0.87 / 3.75; info only) |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    out = []
    for r in rows:
        if not r["model"].startswith("SFAN"):
            continue
        ro = r["rotor"]
        v = {name: {k: verdict(ro[k]["mean"], ro[k]["std"], pub[k]) for k in ("mae", "rmse", "linf")}
             for name, pub in {**RWTH_PUB, **RWTH_INFO}.items()}
        out.append({"variant": r["variant"], "init": r["init"], "seeds": r["seeds"],
                    "rotor": {k: ro[k] for k in ("mae", "rmse", "linf", "bias")}, "verdicts": v})
        f = lambda name: " / ".join(v[name][k] for k in ("mae", "rmse", "linf"))  # noqa: E731
        lines.append(f"| {r['variant']} | {r['init']} | {_ms(ro['mae'])} | {_ms(ro['rmse'])} | {_ms(ro['linf'])} | "
                     f"{f('TNN-VN mean')} | {f('grey-box LPTN')} | {f('TNN-VN best run (information only)')} |")
    lines.append("")
    return lines, out


def hust_verdicts(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    """Verdicts of every SFAN row against the paper's LSTM (rotor / winding / stator / node mean & max where the
    variant has them) and against the shipped LPTN scored on 6 + 15 (rotor / winding / stator)."""
    lptn = next((r for r in rows if r["model"].startswith("shipped")), None)
    lines = ["### HUST `released`: §0.3 decision rule (6 + 15 concatenated; our 3-seed mean vs the reference; better / "
             "worse only if the difference exceeds our seed std)", "",
             "| SFAN | init | vs paper LSTM: rotor MSE / L∞ | winding MSE / L∞ | stator MSE / L∞ | node-mean MSE / max L∞ "
             "(10 nodes) | vs shipped LPTN: rotor MSE / L∞ | winding MSE / L∞ | stator MSE / L∞ |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    out = []
    for r in rows:
        if not r["model"].startswith("SFAN"):
            continue
        nodes = r["nodes"]
        v: dict[str, Any] = {"paper": {}, "lptn": {}}
        for n in ("rotor", "active_wind", "stator"):
            for k in ("mse", "linf"):
                if n in nodes:
                    v["paper"][f"{n}/{k}"] = verdict(nodes[n][k]["mean"], nodes[n][k]["std"], HUST_PUB[f"{n}/{k}"])
                    if lptn is not None and n in lptn["nodes"]:
                        v["lptn"][f"{n}/{k}"] = verdict(nodes[n][k]["mean"], nodes[n][k]["std"],
                                                        lptn["nodes"][n][k]["mean"])
        if r["n_nodes"] == 10:
            v["paper"]["node_mean_mse"] = verdict(r["node_mean_mse"]["mean"], r["node_mean_mse"]["std"],
                                                  HUST_PUB["node_mean_mse"])
            v["paper"]["node_max_linf"] = verdict(r["node_max_linf"]["mean"], r["node_max_linf"]["std"],
                                                  HUST_PUB["node_max_linf"])
        out.append({"variant": r["variant"], "init": r["init"], "verdicts": v})
        g = lambda src, n: (f"{v[src].get(n + '/mse', '–')} / {v[src].get(n + '/linf', '–')}")  # noqa: E731
        nm = (f"{v['paper']['node_mean_mse']} / {v['paper']['node_max_linf']}" if "node_mean_mse" in v["paper"]
              else "– (4 nodes)")
        lines.append(f"| {r['variant']} | {r['init']} | {g('paper', 'rotor')} | {g('paper', 'active_wind')} | "
                     f"{g('paper', 'stator')} | {nm} | {g('lptn', 'rotor')} | {g('lptn', 'active_wind')} | "
                     f"{g('lptn', 'stator')} |")
    lines.append("")
    return lines, out


# ----------------------------------------------------------------------------------------------
# cross-validation pools
# ----------------------------------------------------------------------------------------------
PROFILE_KEYS: tuple[str, ...] = ("mse", "mae", "linf", "linf_robust", "linf_after_burn_in", "linf_robust_after_burn_in",
                                 "bias")


def _profiles_of(run: Mapping[str, Any], split: str, target: str = "rotor") -> list[dict[str, Any]]:
    """Per-profile published metrics of one run summary with the profile's start class."""
    s = run.get(split)
    if not s or target not in s["published"]["targets"]:
        return []
    cls = {}
    for c, v in s["ours"].get(target, {}).get("by_start_class", {}).items():
        for p in v["profiles"]:
            cls[int(p)] = c
    pp = s["published"]["targets"][target]["per_profile"]
    return [{"pid": int(p), "start_class": cls.get(int(p), "?"), **{k: m[k] for k in PROFILE_KEYS}}
            for p, m in pp.items()]


def cv_start_classes(rows: Sequence[Mapping[str, Any]], dataset: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Per (variant, init): per-profile rotor metrics over the cv test profiles (fold x seed x profile), by class."""
    acc: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] = {}
    for r in rows:
        if r.get("model") != "sfan" or not str(r.get("fold", "")).startswith("cv"):
            continue
        for p in _profiles_of(r, "test"):
            key = (r["variant"], r["init"], p["start_class"])
            acc.setdefault(key, {}).setdefault("all", []).append(p)
    lines = [f"### {dataset.upper()} cross-validation, rotor per start class (per-profile metrics over fold × seed × "
             "test profile: mean ± std, max)", "",
             "| variant | init | class | n | MSE [K²] | MAE [K] | bias [K] | L∞ [K] (max) | robust L∞ >20 min [K] (max) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    out = []
    order = {"oracle": 0, "cold": 1, "oracle-run-steady": 2, "oracle-pm": 3}
    for (v, init, c) in sorted(acc, key=lambda k: (k[0], order.get(k[1], 9), k[2])):
        ps = acc[(v, init, c)]["all"]
        st = {k: _stats([p[k] for p in ps]) for k in PROFILE_KEYS}
        out.append({"variant": v, "init": init, "start_class": c, "n": len(ps),
                    "profiles": sorted({p["pid"] for p in ps}), **st})
        lines.append(f"| {v} | {init} | {c} | {len(ps)} | {_ms(st['mse'])} | {_ms(st['mae'])} | {_ms(st['bias'])} | "
                     f"{_ms(st['linf'])} ({st['linf']['max']:.2f}) | {_ms(st['linf_robust_after_burn_in'])} "
                     f"({st['linf_robust_after_burn_in']['max']:.2f}) |")
    lines.append("")
    return lines, out


def cv_extras(rows: Sequence[Mapping[str, Any]], dataset: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Out-of-fold predictions of the headline test profiles by the cv models (split ``hpo``), pooled over folds and
    seeds: concatenated rotor metrics per run, then mean ± std."""
    acc: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for r in rows:
        if r.get("model") != "sfan" or not str(r.get("fold", "")).startswith("cv") or not r.get("hpo"):
            continue
        acc.setdefault((r["variant"], r["init"]), []).append(r)
    lines = [f"### {dataset.upper()} out-of-fold extras: headline test profiles predicted by the cv-fold models "
             "(concatenated per run; mean ± std over fold × seed)", "",
             "| variant | init | runs | profiles | MSE [K²] | MAE [K] | RMSE [K] | L∞ [K] | bias [K] |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    out = []
    order = {"oracle": 0, "cold": 1, "oracle-run-steady": 2, "oracle-pm": 3}
    for (v, init) in sorted(acc, key=lambda k: (k[0], order.get(k[1], 9))):
        runs = acc[(v, init)]
        c = {k: _stats([r["hpo"]["published"]["targets"]["rotor"]["concat"][k] for r in runs])
             for k in ("mse", "mae", "rmse", "linf", "bias")}
        prof = runs[0]["hpo"]["published"]["profiles"]
        out.append({"variant": v, "init": init, "n_runs": len(runs), "profiles": prof, **c})
        lines.append(f"| {v} | {init} | {len(runs)} | {','.join(map(str, prof))} | {_ms(c['mse'])} | {_ms(c['mae'])} | "
                     f"{_ms(c['rmse'])} | {_ms(c['linf'])} | {_ms(c['bias'])} |")
    lines.append("")
    return lines, out


def rwth_setpoint_bias(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    """RWTH rotor bias per coolant setpoint over the cv test profiles and the out-of-fold 32 / 34 (fold x seed x
    profile; lsq and cold): is the 35-degC over-prediction a setpoint effect or specific to cycles 32 / 34?"""
    meta = {int(k): v for k, v in external.load_meta("rwth")["profiles"].items()}
    acc: dict[tuple[str, str, int], list[float]] = {}
    for r in rows:
        if r.get("model") != "sfan" or not str(r.get("fold", "")).startswith("cv") or r["init"] not in ("oracle", "cold"):
            continue
        for split in ("test", "hpo"):
            for p in _profiles_of(r, split):
                sp = meta[p["pid"]]["setpoint_c"]
                key = (r["variant"], r["init"], sp if split == "test" else -1)
                acc.setdefault(key, []).append(p["bias"])
                if p["pid"] == 25:
                    acc.setdefault((r["variant"], r["init"], 25000), []).append(p["bias"])
    lines = ["### RWTH rotor bias per coolant setpoint (cv test profiles; '32+34 oof' = the headline cycles predicted by "
             "the cv models; '25' = cycle 25 as a cv1 test cycle; mean ± std over fold × seed × profile)", "",
             "| variant | init | 20 °C | 25 °C | 30 °C | 35 °C (= 25) | 40 °C | 32+34 oof (35 °C) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    out = []
    for v in sorted({k[0] for k in acc}):
        for init in ("oracle", "cold"):
            st = {sp: _stats(acc.get((v, init, sp), [])) for sp in (20, 25, 30, 35, 40, -1)}
            out.append({"variant": v, "init": init, "by_setpoint": {str(k): x for k, x in st.items() if k != -1},
                        "oof_32_34": st[-1], "n": {str(k): x["n"] for k, x in st.items()}})
            lines.append(f"| {v} | {init} | " + " | ".join(f"{_ms(st[sp])} (n {st[sp]['n']})" for sp in (20, 25, 30, 35, 40, -1))
                         + " |")
    lines.append("")
    return lines, out


def hust_cv_sessions(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    """Per HUST cv test session: rotor MSE / L∞ / robust L∞ after burn-in / bias (mean ± std over seeds), lsq and cold."""
    acc: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("model") != "sfan" or not str(r.get("fold", "")).startswith("cv") or r["init"] not in ("oracle", "cold"):
            continue
        for p in _profiles_of(r, "test"):
            acc.setdefault((r["variant"], r["init"], p["pid"]), []).append({**p, "fold": r["fold"]})
    lines = ["### HUST cross-validation per session (rotor; mean ± std over seeds)", "",
             "| session | note | fold | class | variant | init | MSE [K²] | L∞ [K] | robust L∞ >20 min [K] | bias [K] |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    out = []
    for (v, init, pid) in sorted(acc, key=lambda k: (k[2], k[0], k[1] != "oracle")):
        ps = acc[(v, init, pid)]
        st = {k: _stats([p[k] for p in ps]) for k in ("mse", "linf", "linf_robust_after_burn_in", "bias")}
        out.append({"session": pid, "variant": v, "init": init, "fold": ps[0]["fold"],
                    "start_class": ps[0]["start_class"], "note": HUST_SESSION_NOTE.get(pid, ""), **st})
        lines.append(f"| {pid} | {HUST_SESSION_NOTE.get(pid, '')} | {ps[0]['fold']} | {ps[0]['start_class']} | {v} | "
                     f"{init} | {_ms(st['mse'])} | {_ms(st['linf'])} | {_ms(st['linf_robust_after_burn_in'])} | "
                     f"{_ms(st['bias'])} |")
    lines.append("")
    return lines, out


# ----------------------------------------------------------------------------------------------
# device comparison
# ----------------------------------------------------------------------------------------------
def device_comparison(root: Path | str | None, summarize) -> tuple[list[str], list[dict[str, Any]]]:
    """M4 pilot (``_pilot_m4``) vs GPU seed-0 cells: test-metric differences (GPU - M4) per init."""
    base = Path(root) if root is not None else RUNS_ROOT
    cells = [("rwth", "v3d-rwth-A", "paper"), ("rwth", "v3d-rwth-S1", "paper"), ("hust", "v3d-hust4", "released"),
             ("hust", "v3d-hust10", "released")]
    lines = ["### Device comparison: M4 CPU pilot vs GPU (CUDA) matrix, same seed 0 (test split, rotor; Δ = GPU − M4)", "",
             "| cell | init | M4 MSE / MAE / L∞ | GPU MSE / MAE / L∞ | Δ MSE [K²] | Δ MAE [K] | Δ L∞ [K] | best epoch M4 / GPU |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    out = []
    for ds, v, fold in cells:
        for init in ("oracle", "cold", "oracle-run-steady", "oracle-pm"):
            name = f"sfan__{v}__{fold}__{init}__dg-slew2__s0"
            dm, dg = base / "_pilot_m4" / ds / name, base / ds / name
            if not ((dm / "metrics.json").exists() and (dg / "metrics.json").exists()):
                continue
            a, b = summarize(dm), summarize(dg)
            ca = a["test"]["published"]["targets"]["rotor"]["concat"]
            cb = b["test"]["published"]["targets"]["rotor"]["concat"]
            d = {k: cb[k] - ca[k] for k in ("mse", "mae", "linf", "rmse", "bias")}
            extra = {}
            if ds == "hust":
                extra = {"node_mean_mse_m4": a["test"]["published"]["node_mean_mse"],
                         "node_mean_mse_gpu": b["test"]["published"]["node_mean_mse"]}
            out.append({"dataset": ds, "variant": v, "fold": fold, "init": init, "m4": ca, "gpu": cb, "delta": d,
                        "best_epoch": [a.get("best_epoch"), b.get("best_epoch")], **extra})
            lines.append(f"| {ds} {v} {fold} | {init} | {ca['mse']:.2f} / {ca['mae']:.2f} / {ca['linf']:.2f} | "
                         f"{cb['mse']:.2f} / {cb['mae']:.2f} / {cb['linf']:.2f} | {d['mse']:+.2f} | {d['mae']:+.2f} | "
                         f"{d['linf']:+.2f} | {a.get('best_epoch')} / {b.get('best_epoch')} |")
    lines.append("")
    return lines, out


# ----------------------------------------------------------------------------------------------
# worst events
# ----------------------------------------------------------------------------------------------
def classify_event(raw: np.ndarray, ds: external.DatasetSpec, y: np.ndarray, yhat: np.ndarray, t: int) -> str:
    """What the motor did at the rotor's worst sample t (1-s samples): start transient (t < 20 min), label blip (the
    robust error at t is > 1 K smaller than the raw one or t is in the spike mask), idle / cool-down (|n| < 50 rpm and
    low current over the preceding 5 min), dynamic (speed range > 1,000 rpm in the preceding 5 min), else steady load."""
    if t < 1200:
        return "start transient"
    e_raw = abs(yhat[t] - y[t])
    e_rob = abs(yhat[t] - median5(y)[t])
    if compute_spike_mask(y)[t] or e_raw - e_rob > 1.0:
        return "label blip"
    lo = max(0, t - 300)
    n = np.abs(raw[lo:t + 1, ds.col("motor_speed")])
    if ds.name == "rwth":
        cur = raw[lo:t + 1, ds.col("i")]
    else:
        cur = np.hypot(raw[lo:t + 1, ds.col("i_d")], raw[lo:t + 1, ds.col("i_q")])
    if n.mean() < 50.0 and np.median(cur) < 60.0:
        return "idle / cool-down"
    if n.max() - n.min() > 1000.0:
        return "dynamic"
    return "steady load"


def worst_events(root: Path | str | None, rows_by_ds: Mapping[str, Sequence[Mapping[str, Any]]]
                 ) -> tuple[list[str], list[dict[str, Any]]]:
    """Per test profile (headline folds and cv folds), per SFAN variant, lsq and cold init: where |e_rotor| peaks, per
    seed; aggregated: mean L-inf over seeds, the time of the peak (seed 0), the error sign and the event class."""
    base = Path(root) if root is not None else RUNS_ROOT
    out: list[dict[str, Any]] = []
    for ds_name, rows in rows_by_ds.items():
        ds = external.dataset_spec(ds_name)
        prof = external.load_profiles(ds_name)
        for r in rows:
            if r.get("model") != "sfan" or r["init"] not in ("oracle", "cold") or not r.get("test"):
                continue
            run = load_run(base / ds_name / r["name"])
            j = run["targets"].index("rotor")
            for pid, (y, yh) in run["preds"].get("test", {}).items():
                e = yh[:, j] - y[:, j]
                t = int(np.argmax(np.abs(e)))
                out.append({"dataset": ds_name, "variant": r["variant"], "fold": r["fold"], "init": r["init"],
                            "seed": r["seed"], "pid": int(pid), "linf": float(abs(e[t])), "sign": "over" if e[t] > 0 else "under",
                            "t_h": t / 3600.0, "n_h": y.shape[0] / 3600.0,
                            "event": classify_event(prof[int(pid)], ds, y[:, j], yh[:, j], t),
                            "start_offset_k": float(prof[int(pid)][0, ds.col("rotor")] - prof[int(pid)][0, ds.col("coolant")])})
    # aggregate per (dataset, variant, fold, init, pid)
    agg: dict[tuple, list[dict[str, Any]]] = {}
    for e in out:
        agg.setdefault((e["dataset"], e["variant"], e["fold"], e["init"], e["pid"]), []).append(e)
    rows_out = []
    for k, es in agg.items():
        es = sorted(es, key=lambda e: e["seed"])
        ev = [e["event"] for e in es]
        rows_out.append({"dataset": k[0], "variant": k[1], "fold": k[2], "init": k[3], "pid": k[4],
                         "linf": _stats([e["linf"] for e in es]), "t_h_seed0": es[0]["t_h"], "n_h": es[0]["n_h"],
                         "sign_seed0": es[0]["sign"], "events": ev, "event": max(set(ev), key=ev.count),
                         "start_offset_k": es[0]["start_offset_k"]})
    lines = ["### Worst events per test profile (rotor, lsq init; |e| peak per seed, mean over seeds; event = most "
             "frequent class over seeds; every headline-fold profile + the 12 worst cv-fold profiles per dataset, by mean L∞)", "",
             "| dataset | variant | fold | profile | start offset [K] | L∞ mean (max) [K] | sign | peak at [h] / length [h] | event |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    lsq = [r for r in rows_out if r["init"] == "oracle"]
    head = sorted([r for r in lsq if not r["fold"].startswith("cv")], key=lambda r: (r["dataset"], r["fold"], r["variant"], r["pid"]))
    cv = [r for d in ("rwth", "hust") for r in sorted([r for r in lsq if r["fold"].startswith("cv") and r["dataset"] == d],
                                                         key=lambda r: -r["linf"]["mean"])[:12]]
    for r in head + cv:
        lines.append(f"| {r['dataset']} | {r['variant']} | {r['fold']} | {r['pid']} | {r['start_offset_k']:+.1f} | "
                     f"{r['linf']['mean']:.2f} ({r['linf']['max']:.2f}) | {r['sign_seed0']} | {r['t_h_seed0']:.2f} / "
                     f"{r['n_h']:.2f} | {r['event']} |")
    lines.append("")
    counts: dict[tuple[str, str, str], dict[str, int]] = {}
    for e in out:
        c = counts.setdefault((e["dataset"], "cv" if e["fold"].startswith("cv") else "headline", e["init"]), {})
        c[e["event"]] = c.get(e["event"], 0) + 1
    lines += ["### Event classes of the rotor's worst sample (count of run × profile)", "",
              "| dataset | folds | init | " + " | ".join(("start transient", "idle / cool-down", "dynamic", "steady load",
                                                          "label blip")) + " |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k in sorted(counts):
        c = counts[k]
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | " + " | ".join(str(c.get(n, 0)) for n in (
            "start transient", "idle / cool-down", "dynamic", "steady load", "label blip")) + " |")
    lines.append("")
    return lines, {"per_profile": rows_out, "counts": {"|".join(k): v for k, v in counts.items()}}


def analyses(root: Path | str | None, rows_by_ds: Mapping[str, Sequence[Mapping[str, Any]]],
             tables: Mapping[str, Any], summarize) -> tuple[list[str], dict[str, Any]]:
    """Every part-2 analysis: markdown lines and a JSON-ready dict."""
    md: list[str] = ["## Part 2 analyses (matrix)", ""]
    js: dict[str, Any] = {}
    for key, fold in (("rwth_paper", "paper"), ("rwth_paper_b", "paper-b")):
        lines, v = rwth_verdicts(tables[key]["rows"], fold)
        md += lines
        js[f"verdicts_{key}"] = v
    lines, v = hust_verdicts(tables["hust_released"]["rows"])
    md += lines
    js["verdicts_hust_released"] = v
    for ds in ("rwth", "hust"):
        lines, v = cv_start_classes(rows_by_ds[ds], ds)
        md += lines
        js[f"{ds}_cv_start_class"] = v
        lines, v = cv_extras(rows_by_ds[ds], ds)
        md += lines
        js[f"{ds}_cv_extras"] = v
    lines, v = rwth_setpoint_bias(rows_by_ds["rwth"])
    md += lines
    js["rwth_setpoint_bias"] = v
    lines, v = hust_cv_sessions(rows_by_ds["hust"])
    md += lines
    js["hust_cv_sessions"] = v
    lines, v = device_comparison(root, summarize)
    md += lines
    js["device_comparison"] = v
    lines, v = worst_events(root, rows_by_ds)
    md += lines
    js["worst_events"] = v
    return md, js
