"""Step 12 tables and figures (``scripts/12_transfer.py collect``): ``reports/step12_tables.{md,json}``,
``reports/figures/step12/``.

Reads every run folder under ``reports/runs/step12/<dataset>/`` (local or returned from the GPU PC; names
``<model>__<variant>__<fold>__<init>__<dg>__s<seed>``), computes the published-style metrics of
``transfer.published_rows`` on the test split (and the held-out ``hpo`` split), groups SFAN runs by (variant, fold,
init) with mean / population std (ddof 0) over seeds, and writes the comparison tables of the pre-registration
(``reports/step12_transfer.md`` §0.3-0.4). Numbers in the report are quoted from ``step12_tables.json`` only.
A seed value that is non-finite while another seed's is finite is a numerical failure: the cell reads
``failed (k/n seeds)`` and the JSON entry has NaN mean / std and ``n_failed`` = k (never the mean over the surviving
seeds); finite cells are unchanged apart from the trailing ``n_failed`` = 0.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from thermal.data.load import REPO_ROOT
from thermal.train.transfer import RUNS_ROOT, load_run, published_rows

TABLES_MD: Path = REPO_ROOT / "reports" / "step12_tables.md"
TABLES_JSON: Path = REPO_ROOT / "reports" / "step12_tables.json"
FIG_DIR: Path = REPO_ROOT / "reports" / "figures" / "step12"

#: Published bars (pre-registration §0.3).
PUBLISHED: dict[str, Any] = {
    "rwth": {
        "TNN-VN (Ramones 2025, Table 5, mean ± std of 5 runs)": {"mae": (1.56, 0.71), "rmse": (1.89, 0.81),
                                                                  "linf": (6.18, 1.78)},
        "TNN-VN best run (selected on the validation cycles)": {"mae": (0.76, None), "rmse": (0.87, None),
                                                               "linf": (3.75, None)},
        "grey-box LPTN (Ramones 2025, Table 5)": {"mae": (1.22, None), "rmse": (1.48, None), "linf": (5.05, None)},
    },
    "hust": {
        "LPTN-informed LSTM (Liu 2024, Table V / Fig. 10)": {"node_mean_mse": 2.04, "node_max_linf": 4.70,
                                                             "rotor": (4.04, 4.70), "active_wind": (2.47, 4.00),
                                                             "stator": (1.02, 3.00)},
        "third-order LPTN (Liu 2024, Table V)": {"node_mean_mse": 10.60, "node_max_linf": 8.79},
    },
}
INIT_ORDER: tuple[str, ...] = ("oracle", "cold", "oracle-run-steady", "oracle-pm")
INIT_LABEL: dict[str, str] = {"oracle": "lsq t=0", "cold": "cold", "oracle-run-steady": "all-steady",
                              "oracle-pm": "rotor rule"}


def tnn_label(variant: str) -> str:
    """Table label of a TNN-port row: 'ref*' = verbatim notebook protocol (100 epochs, unconverged here, §3.4);
    'ref-um*' = the update-matched schedule declared in §0.10."""
    if variant.startswith("ref-um"):
        return f"TNN port {variant} (update-matched, §0.10)"
    return f"TNN port {variant} (notebook protocol, unconverged)"


def init_label(model: str, init: str) -> str:
    """Init label of a table row: SFAN rules by name; the TNN port / shipped LPTN 'oracle' = measured nodes at t = 0."""
    if model in ("tnn", "lptn3_shipped") and init == "oracle":
        return "measured t=0"
    return INIT_LABEL.get(init, init)


def parse_name(name: str) -> dict[str, Any] | None:
    parts = name.split("__")
    if len(parts) != 6 or not parts[5].startswith("s"):
        return None
    return {"model": parts[0], "variant": parts[1], "fold": parts[2], "init": parts[3], "dg": parts[4],
            "seed": int(parts[5][1:])}


def _f(x: Any, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}"


def _n_failed_seeds(vals: Sequence[float]) -> int:
    """Seeds whose value is non-finite (None / NaN / inf) while another seed's is finite: numerical failures (the
    seeds evaluate the same cycles with the same masks, so a legitimately empty value is empty for every seed)."""
    fin = [x is not None and math.isfinite(x) for x in vals]
    return len(fin) - sum(fin) if 0 < sum(fin) < len(fin) else 0


def _ms(vals: Sequence[float], nd: int = 2) -> str:
    n_failed = _n_failed_seeds(vals)
    if n_failed:                                     # a failed seed is never dropped from the mean
        return f"failed ({n_failed}/{len(vals)} seeds)"
    v = np.asarray([x for x in vals if x is not None and math.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return "–"
    if v.size == 1:
        return f"{v[0]:.{nd}f}"
    return f"{v.mean():.{nd}f} ± {v.std():.{nd}f}"


def _mean_std(vals: Sequence[float]) -> dict[str, float]:
    """Mean / std (ddof 0) / n / finite values over seeds, trailing ``n_failed`` (``_n_failed_seeds``); with a failed
    seed mean and std are NaN instead of the mean over the surviving seeds."""
    v = np.asarray([x for x in vals if x is not None and math.isfinite(x)], dtype=np.float64)
    n_failed = _n_failed_seeds(vals)
    if n_failed:
        return {"mean": math.nan, "std": math.nan, "n": int(v.size), "values": v.tolist(), "n_failed": n_failed}
    return {"mean": float(v.mean()) if v.size else math.nan, "std": float(v.std()) if v.size > 1 else math.nan,
            "n": int(v.size), "values": v.tolist(), "n_failed": 0}


def summarize_run(d: Path) -> dict[str, Any]:
    """Published-style metrics (test and hpo) + our metrics.json headline numbers of one run folder."""
    run = load_run(d)
    m = run["metrics"]
    out: dict[str, Any] = {"name": d.name, **(parse_name(d.name) or {}), "targets": run["targets"],
                           "n_params": m.get("n_params"), "train_time_s": m.get("train_time_s"),
                           "epoch_time_s_median": m.get("epoch_time_s_median"), "best_epoch": m.get("best_epoch"),
                           "epochs_run": m.get("epochs_run")}
    for split in ("test", "hpo", "val", "all"):
        pr = published_rows(run, split)
        if not pr:
            continue
        ours = {}
        for t in run["targets"]:
            agg = m["splits"].get(split, {}).get(t)
            if agg is None:
                continue
            mm = agg["metrics"]
            ours[t] = {"pooled_mse": agg["pooled"]["mse"], "pooled_mae": agg["pooled"]["mae"],
                       "linf_max": mm["linf"]["max"], "linf_robust_max": mm["linf_robust"]["max"],
                       "linf_after_burn_in_max": mm["linf_after_burn_in"]["max"],
                       "linf_robust_after_burn_in_max": mm["linf_robust_after_burn_in"]["max"],
                       "by_start_class": {c: {"profiles": v["profiles"],
                                              "linf_max": v["metrics"]["linf"]["max"],
                                              "linf_robust_after_burn_in_max": v["metrics"]["linf_robust_after_burn_in"]["max"],
                                              "mse_mean": v["metrics"]["mse"]["mean"]}
                                          for c, v in agg.get("by_start_class", {}).items()}}
        out[split] = {"published": pr, "ours": ours}
    return out


def scan(root: Path | str | None = None) -> dict[str, list[dict[str, Any]]]:
    """{dataset: [run summaries]} for every complete run folder (metrics.json + preds.npz)."""
    base = Path(root) if root is not None else RUNS_ROOT
    out: dict[str, list[dict[str, Any]]] = {}
    for ds in ("rwth", "hust"):
        rows = []
        for d in sorted((base / ds).glob("*__*")) if (base / ds).exists() else []:
            if (d / "metrics.json").exists() and (d / "preds.npz").exists() and parse_name(d.name):
                rows.append(summarize_run(d))
        out[ds] = rows
    return out


def group(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, str, str], list[Mapping[str, Any]]]:
    g: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = {}
    for r in rows:
        g.setdefault((r["model"], r["variant"], r["fold"], r["init"]), []).append(r)
    for v in g.values():
        v.sort(key=lambda r: r["seed"])
    return g


def _cell(runs: Sequence[Mapping[str, Any]], split: str, target: str, key: str, src: str = "concat") -> list[float]:
    vals = []
    for r in runs:
        s = r.get(split)
        if not s or target not in s["published"]["targets"]:
            continue
        vals.append(s["published"]["targets"][target][src][key])
    return vals


def _ours(runs, split, target, key) -> list[float]:
    return [r[split]["ours"][target][key] for r in runs if r.get(split) and target in r[split]["ours"]]


def rwth_table(g, pilot: bool, fold: str = "paper") -> tuple[list[str], dict[str, Any]]:
    """RWTH fold `paper` (or `paper-b`): rotor MAE / RMSE / L-inf over {32, 34} concatenated + per cycle + ours."""
    title = ("§0.3 comparison" if fold == "paper" else
             "post-pilot fold (§0.10): val 20, 25 in training; reported beside `paper`")
    lines = [f"### RWTH, fold `{fold}` (test 32 + 34 concatenated, rotor) — {title}", "",
             "| model | init | seeds | MAE [K] | RMSE [K] | L∞ [K] | MAE 32 / 34 | L∞ 32 / 34 | bias 32 / 34 [K] | robust L∞ >20 min | pooled MSE [K²] | stator MAE / L∞ |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    js: dict[str, Any] = {"published": PUBLISHED["rwth"], "rows": []}
    for name, p in PUBLISHED["rwth"].items():
        f = lambda k: (f"{p[k][0]:.2f}" + (f" ± {p[k][1]:.2f}" if p[k][1] is not None else ""))  # noqa: E731
        lines.append(f"| {name} | measured (presumed) | 5 | {f('mae')} | {f('rmse')} | {f('linf')} | – | – | – | – | – | – |")
    keys = [k for k in g if k[2] == fold]
    order = sorted(keys, key=lambda k: ({"ridge_foster": 0, "tnn": 1}.get(k[0], 2), k[1],
                                        INIT_ORDER.index(k[3]) if k[3] in INIT_ORDER else 9))
    for k in order:
        runs = g[k]
        if not any(r.get("test") for r in runs):
            continue
        model = {"ridge_foster": "ridge Foster (in protocol)", "tnn": tnn_label(k[1])}.get(k[0], f"SFAN {k[1]}")
        seeds = ",".join(str(r["seed"]) for r in runs) + (" (pilot)" if pilot and k[0] == "sfan" and len(runs) == 1 else "")
        c = lambda key, src="concat", t="rotor": _cell(runs, "test", t, key, src)  # noqa: E731
        pc = lambda key, pid: [r["test"]["published"]["targets"]["rotor"]["per_profile"][pid][key] for r in runs]  # noqa: E731
        row = {"model": model, "variant": k[1], "init": k[3], "seeds": [r["seed"] for r in runs],
               "rotor": {key: _mean_std(c(key)) for key in ("mae", "rmse", "linf", "mse", "linf_robust",
                                                              "linf_robust_after_burn_in", "bias")},
               "per_cycle": {pid: {key: _mean_std(pc(key, pid)) for key in ("mae", "rmse", "linf", "bias")}
                             for pid in ("32", "34")},
               "stator": {key: _mean_std(c(key, t="stator")) for key in ("mae", "rmse", "linf")}}
        js["rows"].append(row)
        lines.append(
            f"| {model} | {init_label(k[0], k[3])} | {seeds} | {_ms(c('mae'))} | {_ms(c('rmse'))} | {_ms(c('linf'))} | "
            f"{_ms(pc('mae', '32'))} / {_ms(pc('mae', '34'))} | {_ms(pc('linf', '32'))} / {_ms(pc('linf', '34'))} | "
            f"{_ms(pc('bias', '32'))} / {_ms(pc('bias', '34'))} | {_ms(c('linf_robust_after_burn_in'))} | {_ms(c('mse'))} | {_ms(c('mae', t='stator'))} / {_ms(c('linf', t='stator'))} |")
    lines.append("")
    return lines, js


HUST_NODES_SHOW: tuple[str, ...] = ("rotor", "active_wind", "stator")


def hust_table(g, pilot: bool) -> tuple[list[str], dict[str, Any]]:
    """HUST fold `released`: per-node MSE / L-inf over {6, 15} concatenated, node mean / max (Table V style)."""
    lines = ["### HUST, fold `released` (test 6 + 15 concatenated) — §0.3 comparison", "",
             "| model | init | seeds | rotor MSE / L∞ | active winding MSE / L∞ | stator MSE / L∞ | node-mean MSE / max L∞ (nodes) | rotor robust L∞ >20 min |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    js: dict[str, Any] = {"published": PUBLISHED["hust"], "rows": []}
    for name, p in PUBLISHED["hust"].items():
        nodes = " | ".join(f"{p[t][0]:.2f} / {p[t][1]:.2f}" if t in p else "–" for t in HUST_NODES_SHOW)
        lines.append(f"| {name} | measured (oracle LPTN) | – | {nodes} | {p['node_mean_mse']:.2f} / {p['node_max_linf']:.2f} (10) | – |")
    keys = [k for k in g if k[2] == "released"]
    order = sorted(keys, key=lambda k: ({"lptn3_shipped": 0, "ridge_foster": 1, "tnn": 2}.get(k[0], 3), k[1],
                                        INIT_ORDER.index(k[3]) if k[3] in INIT_ORDER else 9))
    for k in order:
        runs = g[k]
        if not any(r.get("test") for r in runs):
            continue
        tg = runs[0]["targets"]
        model = {"lptn3_shipped": "shipped 3rd-order LPTN (scored here)", "ridge_foster": "ridge Foster (in protocol)",
                 "tnn": tnn_label(k[1])}.get(k[0], f"SFAN {k[1]}")
        seeds = ",".join(str(r["seed"]) for r in runs) + (" (pilot)" if pilot and k[0] == "sfan" and len(runs) == 1 else "")
        cells = []
        for t in HUST_NODES_SHOW:
            if t in tg:
                cells.append(f"{_ms(_cell(runs, 'test', t, 'mse'))} / {_ms(_cell(runs, 'test', t, 'linf'))}")
            else:
                cells.append("–")
        nm = [r["test"]["published"]["node_mean_mse"] for r in runs]
        nx = [r["test"]["published"]["node_max_linf"] for r in runs]
        row = {"model": model, "variant": k[1], "init": k[3], "seeds": [r["seed"] for r in runs], "targets": tg,
               "nodes": {t: {key: _mean_std(_cell(runs, "test", t, key)) for key in ("mse", "mae", "linf", "linf_robust",
                                                                                      "linf_robust_after_burn_in")}
                         for t in tg},
               "node_mean_mse": _mean_std(nm), "node_max_linf": _mean_std(nx), "n_nodes": len(tg)}
        js["rows"].append(row)
        lines.append(f"| {model} | {init_label(k[0], k[3])} | {seeds} | {' | '.join(cells)} | {_ms(nm)} / {_ms(nx)} ({len(tg)}) | "
                     f"{_ms(_cell(runs, 'test', 'rotor', 'linf_robust_after_burn_in'))} |")
    lines.append("")
    return lines, js


def hust10_nodes_table(g, pilot: bool) -> tuple[list[str], dict[str, Any]]:
    """Every node of hust10 (paper order) on {6, 15} for the lsq init, + the shipped LPTN where it has the node."""
    from thermal.data.external import HUST10_PAPER_ORDER

    lines = ["### HUST, fold `released`, every node (MSE [K²] / L∞ [K] over 6 + 15 concatenated, paper order)", "",
             "| model | init | " + " | ".join(HUST10_PAPER_ORDER) + " |", "| --- | --- | " + " | ".join("---" for _ in HUST10_PAPER_ORDER) + " |"]
    js = {"rows": []}
    for k in sorted(g):
        if k[2] != "released" or k[0] not in ("sfan", "ridge_foster", "lptn3_shipped", "tnn"):
            continue
        if (k[0] == "sfan" and k[1] not in ("v3d-hust10", "v3d-hust10b")) or (
                k[0] == "tnn" and k[1] not in ("ref-hust10", "ref-um-hust10")):
            continue
        runs = g[k]
        if not any(r.get("test") for r in runs):
            continue
        tg = runs[0]["targets"]
        cells = [f"{_ms(_cell(runs, 'test', t, 'mse'))} / {_ms(_cell(runs, 'test', t, 'linf'))}" if t in tg else "–"
                 for t in HUST10_PAPER_ORDER]
        lines.append(f"| {k[0]} {k[1]} | {init_label(k[0], k[3])} | " + " | ".join(cells) + " |")
        js["rows"].append({"model": k[0], "variant": k[1], "init": k[3],
                           "nodes": {t: {"mse": _mean_std(_cell(runs, "test", t, "mse")),
                                         "linf": _mean_std(_cell(runs, "test", t, "linf"))} for t in tg}})
    lines.append("")
    return lines, js


def extra_split_table(g, dataset: str, pilot: bool) -> tuple[list[str], dict[str, Any]]:
    """The held-out ``hpo`` sessions (HUST 14 in `released`; RWTH / HUST cv folds: the headline test cycles)."""
    lines = [f"### {dataset.upper()} held-out extra split (`hpo`), rotor", "",
             "| model | fold | init | seeds | profiles | MSE [K²] | MAE [K] | L∞ [K] | robust L∞ >20 min |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    js = {"rows": []}
    for k in sorted(g):
        runs = [r for r in g[k] if r.get("hpo")]
        if not runs or "rotor" not in runs[0]["targets"]:
            continue
        if k[0] == "lptn3_shipped" and k[2] != "released":           # untrained: its cv-fold hpo rows repeat 6 + 15
            continue
        c = lambda key: _cell(runs, "hpo", "rotor", key)  # noqa: E731
        prof = runs[0]["hpo"]["published"]["profiles"]
        lines.append(f"| {k[0]} {k[1]} | {k[2]} | {init_label(k[0], k[3])} | {','.join(str(r['seed']) for r in runs)} | "
                     f"{','.join(str(p) for p in prof)} | {_ms(c('mse'))} | {_ms(c('mae'))} | {_ms(c('linf'))} | "
                     f"{_ms(c('linf_robust_after_burn_in'))} |")
        js["rows"].append({"model": k[0], "variant": k[1], "fold": k[2], "init": k[3], "profiles": prof,
                           **{key: _mean_std(c(key)) for key in ("mse", "mae", "linf", "linf_robust_after_burn_in")}})
    lines.append("")
    return lines, js


def cv_table(g, dataset: str) -> tuple[list[str], dict[str, Any]]:
    """CV pool (variance / calibration): per (model, variant, init) mean ± std over folds x seeds of the rotor test
    metrics, and per start class the max robust L-inf after burn-in."""
    lines = [f"### {dataset.upper()} cross-validation pool (rotor, test cycles of cv folds; mean ± std over fold × seed)", "",
             "| model | init | runs | pooled MSE [K²] | MAE [K] | L∞ [K] | robust L∞ >20 min | warm: robust L∞ >20 min (max) | near-coolant: robust L∞ >20 min (max) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    js = {"rows": []}
    agg: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for k, runs in g.items():
        if not k[2].startswith("cv"):
            continue
        agg.setdefault((k[0], k[1], k[3]), []).extend(r for r in runs if r.get("test"))
    for k in sorted(agg, key=lambda k: (k[0], k[1], INIT_ORDER.index(k[2]) if k[2] in INIT_ORDER else 9)):
        runs = agg[k]
        if not runs:
            continue
        c = lambda key: _cell(runs, "test", "rotor", key)  # noqa: E731
        cls = {}
        for cname in ("warm", "near_coolant", "hot_coolant"):
            v = [r["test"]["ours"]["rotor"]["by_start_class"][cname]["linf_robust_after_burn_in_max"]
                 for r in runs if cname in r["test"]["ours"]["rotor"].get("by_start_class", {})]
            cls[cname] = v
        lines.append(f"| {k[0]} {k[1]} | {init_label(k[0], k[2])} | {len(runs)} | {_ms(c('mse'))} | {_ms(c('mae'))} | "
                     f"{_ms(c('linf'))} | {_ms(c('linf_robust_after_burn_in'))} | "
                     f"{_f(max(cls['warm'])) if cls['warm'] else '–'} | {_f(max(cls['near_coolant'])) if cls['near_coolant'] else '–'} |")
        js["rows"].append({"model": k[0], "variant": k[1], "init": k[2], "n_runs": len(runs),
                           "folds": sorted({r["fold"] for r in runs}), "seeds": sorted({r["seed"] for r in runs}),
                           **{key: _mean_std(c(key)) for key in ("mse", "mae", "linf", "linf_robust_after_burn_in")},
                           "by_start_class_max_robust_after_burn_in": {kk: (max(v) if v else None) for kk, v in cls.items()}})
    lines.append("")
    return lines, js


def timing_table(scan_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> tuple[list[str], dict[str, Any]]:
    lines = ["### Training time (primary folders)", "",
             "| run | params | epochs run | best epoch | median epoch [s] | train time [min] |", "| --- | --- | --- | --- | --- | --- |"]
    js = {"rows": []}
    for ds, rows in scan_rows.items():
        for r in rows:
            if r.get("model") != "sfan" or r.get("init") != "oracle":
                continue
            lines.append(f"| {r['name']} | {r['n_params']} | {r['epochs_run']} | {r['best_epoch']} | "
                         f"{_f(r['epoch_time_s_median'], 3)} | {_f((r['train_time_s'] or math.nan) / 60.0, 1)} |")
            js["rows"].append({k: r[k] for k in ("name", "n_params", "epochs_run", "best_epoch", "epoch_time_s_median",
                                                 "train_time_s")})
    lines.append("")
    return lines, js


def make_figures(root: Path | str | None, scan_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[str]:
    """Rotor traces of the test cycles: measured vs SFAN (lsq / cold / all-steady, seed 0) (+ shipped LPTN, HUST)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    base = Path(root) if root is not None else RUNS_ROOT
    written = []
    jobs = [("rwth", "paper", ["v3d-rwth-A", "v3d-rwth-S1"]), ("rwth", "paper-b", ["v3d-rwth-A", "v3d-rwth-S1"]),
            ("hust", "released", ["v3d-hust4", "v3d-hust10", "v3d-hust10b"])]
    for ds, fold, variants in jobs:
        for v in variants:
            runs = {}
            for init in ("oracle", "cold", "oracle-run-steady"):
                d = base / ds / f"sfan__{v}__{fold}__{init}__dg-slew2__s0"
                if (d / "preds.npz").exists():
                    runs[init] = load_run(d)
            if "oracle" not in runs:
                continue
            lp = None
            if ds == "hust":
                d = base / ds / f"lptn3_shipped__paper__{fold}__oracle__na__s0"
                lp = load_run(d) if (d / "preds.npz").exists() else None
            pids = sorted(runs["oracle"]["preds"].get("test", {}))
            fig, ax = plt.subplots(2, len(pids), figsize=(6.5 * len(pids), 6), squeeze=False, sharex="col")
            for j, pid in enumerate(pids):
                y, _ = runs["oracle"]["preds"]["test"][pid]
                t = np.arange(y.shape[0]) / 3600.0
                ax[0, j].plot(t, y[:, 0], "k", lw=1.0, label="measured rotor")
                for init, r in runs.items():
                    yh = r["preds"]["test"][pid][1][:, 0]
                    ax[0, j].plot(t, yh, lw=0.9, label=f"SFAN {INIT_LABEL[init]}")
                    ax[1, j].plot(t, yh - y[:, 0], lw=0.9, label=f"SFAN {INIT_LABEL[init]}")
                if lp is not None and pid in lp["preds"].get("test", {}):
                    yl = lp["preds"]["test"][pid][1][:, 0]
                    ax[0, j].plot(t, yl, "--", color="grey", lw=0.9, label="shipped LPTN")
                    ax[1, j].plot(t, yl - y[:, 0], "--", color="grey", lw=0.9, label="shipped LPTN")
                ax[0, j].set_title(f"{ds} {v} {fold} {'cycle' if ds == 'rwth' else 'session'} {pid} (seed 0)", fontsize=9)
                ax[0, j].set_ylabel("rotor [°C]")
                ax[1, j].set_ylabel("error [K]")
                ax[1, j].set_xlabel("time [h]")
                ax[1, j].axhline(0, color="k", lw=0.5)
                for a in ax[:, j]:
                    a.grid(alpha=0.3)
            ax[0, 0].legend(fontsize=7)
            fig.tight_layout()
            p = FIG_DIR / f"{ds}_{v}_{fold}_test_rotor_s0.png"
            fig.savefig(p, dpi=110)
            plt.close(fig)
            written.append(str(p.relative_to(REPO_ROOT)))
    return written


def collect(root: Path | str | None = None, pilot: bool = False, figures: bool = True) -> dict[str, Any]:
    """Write ``reports/step12_tables.{md,json}`` (+ figures); returns a short summary."""
    rows = scan(root)
    out: dict[str, Any] = {"pilot": pilot, "runs_root": str(Path(root) if root is not None else RUNS_ROOT),
                           "n_runs": {k: len(v) for k, v in rows.items()},
                           "n_sfan_runs": {k: sum(1 for r in v if r.get("model") == "sfan") for k, v in rows.items()},
                           "n_sfan_primary": {k: sum(1 for r in v if r.get("model") == "sfan" and r.get("init") == "oracle")
                                              for k, v in rows.items()}}
    md = ["# Step 12 tables (generated by `scripts/12_transfer.py collect`; do not edit)", "",
          ("**Pilot: SFAN rows are seed 0 only (M4, 4 threads); the 3-seed matrix fills this file later.**" if pilot
           else "SFAN rows: mean ± population std over the listed seeds."), "",
          "Concatenated metrics over the fold's test cycles; L∞ = max |e| over the concatenation; robust L∞ >20 min = "
          "spike-robust L∞ after the 20-min burn-in (max over cycles). Inits: lsq t=0 = measured temperatures at t = 0; "
          "cold = boundary temperature; all-steady = running start with every state at the t = 0 steady state; rotor "
          "rule = 'pm' rule on row 0.", ""]
    gr = {ds: group(r) for ds, r in rows.items()}
    l1, j1 = rwth_table(gr["rwth"], pilot)
    l1b, j1b = rwth_table(gr["rwth"], pilot, "paper-b")
    l1 = l1 + l1b
    l2, j2 = hust_table(gr["hust"], pilot)
    l3, j3 = hust10_nodes_table(gr["hust"], pilot)
    l4, j4 = extra_split_table(gr["hust"], "hust", pilot)
    l5, j5 = extra_split_table(gr["rwth"], "rwth", pilot)
    l6, j6 = cv_table(gr["rwth"], "rwth")
    l7, j7 = cv_table(gr["hust"], "hust")
    l8, j8 = timing_table(rows)
    md += l1 + l2 + l3 + l4 + l5 + l6 + l7 + l8
    lp_all = [r for r in rows["hust"] if r.get("model") == "lptn3_shipped" and r.get("fold") == "all"]
    if lp_all and lp_all[0].get("all"):
        pr = lp_all[0]["all"]["published"]
        md += ["### Shipped HUST LPTN on all 16 sessions (pooled, concatenated)", "",
               "| node | MSE [K²] | MAE [K] | L∞ [K] |", "| --- | --- | --- | --- |"]
        for t, v in pr["targets"].items():
            md.append(f"| {t} | {v['concat']['mse']:.2f} | {v['concat']['mae']:.2f} | {v['concat']['linf']:.2f} |")
        md.append("")
        out["lptn_all_sessions"] = {t: v["concat"] for t, v in pr["targets"].items()}
    out.update({"rwth_paper": j1, "rwth_paper_b": j1b, "hust_released": j2, "hust10_nodes": j3, "hust_extra": j4, "rwth_extra": j5,
                "rwth_cv": j6, "hust_cv": j7, "timing": j8})
    try:
        from thermal.train.transfer_analysis import analyses

        a_md, a_js = analyses(root, rows, {"rwth_paper": j1, "rwth_paper_b": j1b, "hust_released": j2}, summarize_run)
        md += a_md
        out["analyses"] = a_js
    except Exception as exc:  # pragma: no cover - the base tables must still be written
        out["analyses_error"] = repr(exc)
    if figures:
        try:
            out["figures"] = make_figures(root, rows)
        except Exception as exc:  # pragma: no cover - plotting must never kill the tables
            out["figures_error"] = repr(exc)
    TABLES_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    TABLES_JSON.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    return {"md": str(TABLES_MD), "json": str(TABLES_JSON), "n_runs": out["n_runs"], "figures": out.get("figures")}
