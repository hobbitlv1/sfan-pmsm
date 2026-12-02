"""Step 16 (E1): the single read of the 18 GRU baseline runs beside SFAN's rows, through the same
metric code (``thermal.eval.ensemble.headline_row`` on each run's metrics.json, per-session rotor L∞ from preds.npz).

    python -I scripts/16_gru_collect.py --sfan-only      # the SFAN comparison rows only (a check against known tables)
    python -I scripts/16_gru_collect.py                  # the GRU rows (once) + SFAN rows -> reports/step16_gru_baseline.{md,json}

GRU runs: ``gru__ref__<fold>__{oracle,cold}__dg-slew1__s<seed>`` (one trained model per start B implementation
note); the run set of a GRU folder is itself (``run_set_complete(..., inits=(init,))``). SFAN rows: the headline checkpoints
under lsq (``oracle``), the rest-trained start (``oracle-f0rest``, the declared comparable rule since the specification) and cold.
Nothing is decided here (the specification B: a comparison row, nothing to adopt); the dissertation's borrowed GRU row is quoted beside the retrain.

the specification (the LSTM sibling): ``--arch lstm --gru-variant {ref,hpobest}`` reads ``lstm__<variant>__<fold>__{oracle,cold}
__dg-slew1__s<seed>`` (the same run-folder contract and metric code) and writes ``reports/step17_lstm_<variant>.{md,json}``
by default; the SFAN comparison rows beside it as for the GRU. The borrowed row is the dissertation's GRU, so it is not
printed beside the LSTM (no published LSTM row exists for this protocol; the specification: no retrained row beside the published
numbers).

    python -I scripts/16_gru_collect.py --arch lstm --gru-variant ref       # -> reports/step17_lstm_ref.{md,json}
    python -I scripts/16_gru_collect.py --arch lstm --gru-variant hpobest   # -> reports/step17_lstm_hpobest.{md,json}

the specification (the raw-input TCN): ``--arch tcn`` reads BOTH variants in one read (the plan: one read per model class,
after all its folders exist), ``tcn__oracle__<fold>__oracle__dg-slew1__s<seed>`` (the t = 0 temperatures as four
constant input channels: the lsq information class, compared with SFAN f0-rest and lsq) and ``tcn__cold__<fold>__cold__
dg-slew1__s<seed>`` (zero padding before t = 0: the cold class, compared with SFAN cold); a TCN run's variant is its init,
so ``--gru-variant`` is not used (a value other than its default is refused). Writes ``reports/step17_tcn.{md,json}``
with the SFAN rows beside, the parameter count and the fold's training samples per parameter of each TCN row (from
``reports/step17_samples_per_param.json``); no borrowed row (no retrained row beside the published
numbers).

    python -I scripts/16_gru_collect.py --arch tcn                          # -> reports/step17_tcn.{md,json}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from thermal.eval.confirm import run_set_complete  # noqa: E402
from thermal.eval.ensemble import headline_row  # noqa: E402
from thermal.train.logging import run_complete  # noqa: E402

RUNS = REPO / "reports" / "runs"
OUT_MD = REPO / "reports" / "step16_gru_baseline.md"
OUT_JSON = REPO / "reports" / "step16_gru_baseline.json"
FOLDS = ("C", "A_prime", "B_prime")
FOLD_LABEL = {"C": "C (16, 20, 48, 53, 60)", "A_prime": "A' (60, 62, 74)", "B_prime": "B' (65, 72)"}
TESTS = {"C": (16, 20, 48, 53, 60), "A_prime": (60, 62, 74), "B_prime": (65, 72)}
SEEDS = (0, 1, 2)
FIELDS = ("pooled_mse", "linf_max", "rbi_max", "rbi_mean", "t4_pooled_mse", "t4_linf_max")
SFAN_BASE = {"C": "sfan__v3-dense__C__{init}__dg-slew1__s{seed}",
             "A_prime": "sfan__v3d-v1__A_prime__{init}__dg-slew1__s{seed}",
             "B_prime": "sfan__v3d-v1__B_prime__{init}__dg-slew1__s{seed}"}
SFAN_ROWS = (("SFAN v3d, f0-rest (declared comparable, §36.15)", "oracle-f0rest"),
             ("SFAN v3d, lsq (previous declared rule)", "oracle"),
             ("SFAN v3d, cold", "cold"))
GRU_ROWS = (("GRU (our retrain, matched protocol), oracle start", "oracle"),
            ("GRU (our retrain, matched protocol), cold start (h0 = 0, own training)", "cold"))
GRU_ROWS_TUNED = (("GRU (our retrain, tuned on validation, §36.18), oracle start", "oracle"),
                  ("GRU (our retrain, tuned on validation, §36.18), cold start (h0 = 0, own training)", "cold"))
LSTM_ROWS = (("LSTM (our retrain, matched protocol, §37.2 A), oracle start", "oracle"),
             ("LSTM (our retrain, matched protocol, §37.2 A), cold start (h0 = c0 = 0, own training)", "cold"))
LSTM_ROWS_TUNED = (("LSTM (our retrain, tuned on validation, §37.2 A), oracle start", "oracle"),
                   ("LSTM (our retrain, tuned on validation, §37.2 A), cold start (h0 = c0 = 0, own training)", "cold"))
#: the two TCN variants (a run's variant is its init), each labelled with its information class
TCN_ROWS = (("TCN (raw input, our training, §37.2 B), tcn-oracle: t = 0 temperatures as four constant inputs "
             "(lsq information class)", "oracle"),
            ("TCN (raw input, our training, §37.2 B), tcn-cold: zero padding before t = 0 (cold class)", "cold"))
#: label prefixes of the retrained model's rows (every other row is an SFAN comparison row)
MODEL_PREFIXES = ("GRU", "LSTM", "TCN")
#: the dissertation's single run (fold C only): pm MSE / L∞, 4-target MSE / L∞
BORROWED = {"C": {"pooled_mse": 2.2, "linf_max": 4.1, "t4_pooled_mse": 1.15, "t4_linf_max": 5.46}}
#: the recipe each GRU variant was trained with (its header line is rendered from this file) and the identifier of its read
CONFIG_BY_VARIANT = {"ref": REPO / "configs" / "model" / "gru_ref.yaml", "hpobest": REPO / "configs" / "model" / "gru_hpo_best.yaml"}
PLAN_BY_VARIANT = {"ref": "§36.14 B (E1)", "hpobest": "§36.18 A (search on validation; read recorded in §36.19)"}
#: the same for the LSTM sibling
LSTM_CONFIG_BY_VARIANT = {"ref": REPO / "configs" / "model" / "lstm_ref.yaml", "hpobest": REPO / "configs" / "model" / "lstm_hpo_best.yaml"}
LSTM_PLAN_BY_VARIANT = {"ref": "§37.2 A (LSTM, the fixed recipe of §36.14 B)",
                        "hpobest": "§37.2 A (LSTM, tuned on validation: the §36.18 grid with widths 55 / 71 / 110)"}
#: the same for the raw-input TCN: one file per variant, read together
TCN_CONFIG_BY_VARIANT = {"cold": REPO / "configs" / "model" / "tcn_cold.yaml",
                         "oracle": REPO / "configs" / "model" / "tcn_oracle.yaml"}
TCN_PLAN = "§37.2 B (a raw-input causal TCN at the GRU budget)"
#: training rows per fold and samples per parameter (``scripts/17_samples_per_param.py``, deterministic)
SAMPLES_JSON = REPO / "reports" / "step17_samples_per_param.json"
TCN_SAMPLES_KEY = {"cold": "tcn-raw-cold", "oracle": "tcn-raw-oracle"}


def log(msg: str) -> None:
    print(msg, flush=True)


GRU_VARIANT = "ref"                       # set by --gru-variant ("hpobest" for the tuned retrain)
ARCH = "gru"                              # set by --arch ("lstm")


def gru_name(fold: str, init: str, seed: int) -> str:
    if ARCH == "tcn":                                      # the variant of a TCN run is its init
        return f"tcn__{init}__{fold}__{init}__dg-slew1__s{seed}"
    return f"{ARCH}__{GRU_VARIANT}__{fold}__{init}__dg-slew1__s{seed}"


def config_by_variant() -> dict[str, Path]:
    """The recipe file of each variant of the current ``ARCH``."""
    if ARCH == "tcn":
        return TCN_CONFIG_BY_VARIANT
    return CONFIG_BY_VARIANT if ARCH == "gru" else LSTM_CONFIG_BY_VARIANT


def plan_of_variant(variant: str) -> str:
    """The section label of the read of ``variant`` for the current ``ARCH``."""
    if ARCH == "tcn":
        return TCN_PLAN
    return (PLAN_BY_VARIANT if ARCH == "gru" else LSTM_PLAN_BY_VARIANT).get(variant, f"variant {variant}")


def model_rows() -> tuple[tuple[str, str], ...]:
    """The retrained model's (label, init) rows for the current ``ARCH`` and ``GRU_VARIANT``."""
    if ARCH == "gru":
        return GRU_ROWS if GRU_VARIANT == "ref" else GRU_ROWS_TUNED
    if ARCH == "tcn":
        return TCN_ROWS
    return LSTM_ROWS if GRU_VARIANT == "ref" else LSTM_ROWS_TUNED


def output_stem(arch: str, variant: str) -> str:
    """Default report stem: ``step16_gru_baseline`` / ``step16_gru_<variant>`` (GRU), ``step17_lstm_<variant>``,
    ``step17_tcn`` (both TCN variants in one read)."""
    if arch == "gru":
        return "step16_gru_baseline" if variant == "ref" else f"step16_gru_{variant}"
    if arch == "tcn":
        return "step17_tcn"
    return f"step17_{arch}_{variant}"


def tcn_samples_per_param() -> dict[str, Any]:
    """Per TCN variant (``variants``): its parameter count and, per fold, the training rows and samples per parameter
    of ``reports/step17_samples_per_param.json`` (the counts are checked against the configs'), with the
    file's two caveats (``caveats``)."""
    sp = json.loads(SAMPLES_JSON.read_text(encoding="utf-8"))
    models = {m["key"]: m for m in sp["models"]}
    out: dict[str, dict[str, Any]] = {}
    for v, key in TCN_SAMPLES_KEY.items():
        m = models[key]
        n = yaml.safe_load(TCN_CONFIG_BY_VARIANT[v].read_text(encoding="utf-8"))["n_params"]
        if int(m["params"]) != int(n):
            raise ValueError(f"{SAMPLES_JSON.name}: {key} has {m['params']} parameters, {TCN_CONFIG_BY_VARIANT[v].name} {n}")
        out[v] = {"params": int(n), "train_rows": {f: int(sp["folds"][f]["train_rows"]) for f in FOLDS},
                  "n_train_sessions": {f: int(sp["folds"][f]["n_train_sessions"]) for f in FOLDS},
                  "samples_per_param": {f: float(m["samples_per_param"][f]) for f in FOLDS}}
    return {"source": str(SAMPLES_JSON.relative_to(REPO)), "variants": out, "caveats": list(sp.get("caveats", []))}


def read_folder(name: str, fold: str, require_init: str | None = None) -> dict[str, Any]:
    """Headline fields of ``test`` (and ``test@0.25Hz`` on B'), per-session rotor L∞, and the training facts."""
    d = RUNS / name
    if require_init is not None:                           # a GRU run: its own done.json and run set
        if not run_complete(d):
            raise FileNotFoundError(f"{name}: no complete done.json")
        ok, why = run_set_complete(RUNS, name, inits=(require_init,))
        if not ok:
            raise RuntimeError(f"{name}: {why}")
    elif not ((d / "metrics.json").exists() and (d / "preds.npz").exists()):   # SFAN evaluation folders (cold,
        raise FileNotFoundError(f"{name}: no metrics.json / preds.npz")        # oracle-f0rest) carry no done.json
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {"run": name, "test": headline_row(m["splits"], "test")}
    if "test@0.25Hz" in m["splits"]:
        out["test@0.25Hz"] = headline_row(m["splits"], "test@0.25Hz")
    linf: dict[int, float] = {}
    with np.load(d / "preds.npz") as z:
        for pid in TESTS[fold]:
            y, yh = z[f"test/p{pid:03d}/y"][:, 0], z[f"test/p{pid:03d}/yhat"][:, 0]
            linf[pid] = float(np.abs(yh - y).max())
    out["per_session_linf"] = linf
    keep = ("best_epoch", "epochs_run", "stopped_early", "n_params", "n_params_h0_map", "train_time_s", "device",
            "best_val_score", "val_ids", "init")
    if ARCH == "tcn" and require_init is not None:         # the stateless model's own facts
        keep += ("n_state", "receptive_field_steps", "chunks_per_epoch")
    out["facts"] = {k: m.get(k) for k in keep if k in m}
    return out


def msd(xs: list[float]) -> tuple[float, float]:
    return (float(mean(xs)), float(pstdev(xs))) if xs else (float("nan"), float("nan"))


def summarise(rows: list[dict[str, Any]], split: str = "test") -> dict[str, Any]:
    vals = {f: msd([float(r[split][f]) for r in rows if split in r]) for f in FIELDS}
    return {"n_seeds": sum(split in r for r in rows), **{f: {"mean": v[0], "sd": v[1]} for f, v in vals.items()}}


def fmt(v: dict[str, float], nd: int = 2) -> str:
    return f"{v['mean']:.{nd}f} ± {v['sd']:.{nd}f}"


def collect(sfan_only: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    res: dict[str, Any] = {"time": time.strftime("%Y-%m-%d %H:%M CET"), "plan": plan_of_variant(GRU_VARIANT), "folds": {}}
    # the specification "Common": parameters and samples per parameter of the TCN rows, checked before any run folder is opened
    samples = tcn_samples_per_param() if (ARCH == "tcn" and not sfan_only) else None
    for fold in FOLDS:
        F: dict[str, Any] = {"rows": {}, "per_session": {}, "facts": {}}
        gru_rows = model_rows()
        tables = list(SFAN_ROWS) + ([] if sfan_only else list(gru_rows))
        for label, init in tables:
            if label.startswith(MODEL_PREFIXES):
                names = [gru_name(fold, init, s) for s in SEEDS]
                rows = [read_folder(n, fold, require_init=init) for n in names]
            else:
                names = [SFAN_BASE[fold].format(init=init, seed=s) for s in SEEDS]
                rows = [read_folder(n, fold) for n in names]
            F["rows"][label] = {"init": init, "runs": names, "test": summarise(rows, "test")}
            if any("test@0.25Hz" in r for r in rows):
                F["rows"][label]["test@0.25Hz"] = summarise(rows, "test@0.25Hz")
            F["per_session"][label] = {str(pid): msd([r["per_session_linf"][pid] for r in rows]) for pid in TESTS[fold]}
            F["facts"][label] = [r["facts"] for r in rows]
            s = F["rows"][label]["test"]
            log(f"{fold:8s} {label:70s} pm {s['pooled_mse']['mean']:.3f} ± {s['pooled_mse']['sd']:.3f} K² / "
                f"{s['linf_max']['mean']:.2f} ± {s['linf_max']['sd']:.2f} K; 4-target {s['t4_pooled_mse']['mean']:.3f} / "
                f"{s['t4_linf_max']['mean']:.2f} K ({s['n_seeds']} seeds)")
        res["folds"][fold] = F
    res["borrowed"] = BORROWED if ARCH == "gru" else {}   # the dissertation's row is a GRU (none beside the LSTM)
    if samples is not None:
        res["samples_per_param"] = samples
    res["runtime_s"] = time.perf_counter() - t0
    return res


def _count(v: Any) -> str:
    """A parameter count with thousands separators (any other value as is)."""
    return f"{v:,}" if isinstance(v, int) else str(v)


def render(res: dict[str, Any]) -> str:
    cbv = config_by_variant()
    cfg = yaml.safe_load(cbv[GRU_VARIANT].read_text(encoding="utf-8")) if GRU_VARIANT in cbv else {}
    tr = cfg.get("train", {})
    hidden = cfg.get("hidden")
    # oracle start map: Linear(4 + 14 -> state width) = 19 x (H for the GRU, 2 H for the LSTM's [h0; c0])
    start_map = "1,577" if ARCH == "gru" else (f"{19 * 2 * hidden:,}" if isinstance(hidden, int) else "?")
    recipe = "" if ARCH == "tcn" else (    # the TCN's recipe paragraph is tcn_head's
              f"hidden {cfg.get('hidden', '?')}, linear 4-output head, {_count(cfg.get('n_params', '?'))} parameters (+ {start_map} for the oracle "
              f"start map), our 14 φ inputs at 2 Hz, plain MSE on the four standardised targets, Adam {tr.get('lr', '?'):g}"
              + (f", weight decay {tr['weight_decay']:g}" if tr.get("weight_decay") else ", no weight decay")
              + f", TBPTT {cfg.get('tbptt', '?')}, early stopping on the fold's validation sessions (patience "
              f"{tr.get('patience', '?')} evaluations of {tr.get('eval_every', '?')} epochs, cap {tr.get('epochs', '?')})")
    if ARCH == "gru":
        tuned = "" if GRU_VARIANT == "ref" else (f", tuned on validation (variant {GRU_VARIANT}: the winner of the 22-configuration search "
                                                 "of plan §36.18 A, selected by the fold-C validation score alone and applied unchanged here)")
        head = [f"# Step 16, plan {res['plan']}: the GRU retrained under our protocol{tuned}, beside SFAN's rows", "",
                f"Read once on {res['time']} (`scripts/16_gru_collect.py`); seed mean ± sd (ddof 0) over seeds 0–2; the SFAN metric "
                f"code (`thermal.eval.ensemble.headline_row` on each run's metrics.json). GRU: one-layer GRU, {recipe}, two "
                f"starts as two trainings (oracle: h₀ from the t = 0 temperatures and φ(0); cold: h₀ = 0). Nothing to adopt (plan {res['plan']}): "
                "a comparison row. The dissertation's borrowed fold-C GRU row (plan §2): pm 2.2 K² / 4.1 K, 4-target 1.15 K² / 5.46 K "
                "(24.7 k parameters, a single run selected for the lowest test worst case among its top five, start from the first "
                "measured sample).", ""]
    elif ARCH == "tcn":                                    # both variants in one read
        head = tcn_head(res)
    else:                                                  # the LSTM sibling
        tuned = "" if GRU_VARIANT == "ref" else (f", tuned on validation (variant {GRU_VARIANT}: the winner of the 22-configuration search "
                                                 "of plan §37.2 A, the §36.18 grid with the budget-matched widths 55 / 71 / 110, selected by "
                                                 "the fold-C validation score alone and applied unchanged here)")
        head = [f"# Step 17, plan {res['plan']}: the LSTM retrained under our protocol{tuned}, beside SFAN's rows", "",
                f"Read once on {res['time']} (`scripts/16_gru_collect.py --arch lstm`); seed mean ± sd (ddof 0) over seeds 0–2; the SFAN "
                f"metric code (`thermal.eval.ensemble.headline_row` on each run's metrics.json). LSTM: one-layer LSTM, {recipe}, two "
                f"starts as two trainings (oracle: [h₀; c₀] from the t = 0 temperatures and φ(0); cold: h₀ = c₀ = 0). Nothing to adopt "
                f"(plan {res['plan']}): a comparison row. No published LSTM row exists for this protocol; the retrained GRU rows are in "
                "`reports/step16_gru_baseline.md` and `reports/step16_gru_hpobest.md` (plan §36.17, §36.19); no row of this read is "
                "placed beside the published numbers (plan §37).", ""]
    L = head + [
         "**Table G1. Test sessions, pooled** (pm MSE / raw L∞; robust L∞ after the 20-min burn-in, max / mean; 4-target MSE / L∞)", "",
         "| fold | model | pm MSE [K²] | pm L∞ [K] | pm robust >20 min max / mean [K] | 4-target MSE [K²] | 4-target L∞ [K] |",
         "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for fold in FOLDS:
        F = res["folds"][fold]
        first = True
        for label, row in F["rows"].items():
            s = row["test"]
            L.append(f"| {FOLD_LABEL[fold] if first else ''} | {label} | {fmt(s['pooled_mse'])} | {fmt(s['linf_max'])} | "
                     f"{fmt(s['rbi_max'])} / {fmt(s['rbi_mean'])} | {fmt(s['t4_pooled_mse'], 3)} | {fmt(s['t4_linf_max'])} |")
            first = False
        if fold in res["borrowed"]:
            b = res["borrowed"][fold]
            L.append(f"|  | GRU (dissertation, borrowed; single run) | {b['pooled_mse']} | {b['linf_max']} | – | "
                     f"{b['t4_pooled_mse']} | {b['t4_linf_max']} |")
    b_rows = res["folds"]["B_prime"]["rows"]
    if any("test@0.25Hz" in r for r in b_rows.values()):
        L += ["", "**Table G1b. B' at 0.25 Hz** (the pfNDM / complexNDM rate; 4-target MSE / L∞; pfNDM 0.903 / 6.59, complexNDM 1.07 / 5.63)", "",
              "| model | 4-target MSE [K²] | 4-target L∞ [K] | pm MSE [K²] | pm L∞ [K] |", "| --- | ---: | ---: | ---: | ---: |"]
        for label, row in b_rows.items():
            if "test@0.25Hz" in row:
                s = row["test@0.25Hz"]
                L.append(f"| {label} | {fmt(s['t4_pooled_mse'], 3)} | {fmt(s['t4_linf_max'])} | {fmt(s['pooled_mse'], 3)} | {fmt(s['linf_max'])} |")
    L += ["", "**Table G2. pm raw L∞ per test session [K]** (seed mean ± sd)", ""]
    for fold in FOLDS:
        F = res["folds"][fold]
        pids = [str(p) for p in TESTS[fold]]
        L += [f"| {FOLD_LABEL[fold]}: model | " + " | ".join(pids) + " |", "| --- |" + " ---: |" * len(pids)]
        for label, per in F["per_session"].items():
            L.append(f"| {label} | " + " | ".join(f"{per[p][0]:.2f} ± {per[p][1]:.2f}" for p in pids) + " |")
        L.append("")
    if ARCH == "tcn":
        return "\n".join(L + tcn_facts_table(res)) + "\n"
    L += [f"**Table G3. {ARCH.upper()} training facts per run** (best epoch / epochs run; validation score = pooled MSE of the four "
          "standardised targets on the fold's validation sessions; device)", "",
          "| fold | start | seed | best epoch / epochs run | best val score | parameters (+ start map) | train time [s] | device |",
          "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for fold in FOLDS:
        for label, facts in res["folds"][fold]["facts"].items():
            if not label.startswith(MODEL_PREFIXES):
                continue
            for s, f in zip(SEEDS, facts):
                L.append(f"| {fold} | {res['folds'][fold]['rows'][label]['init']} | {s} | {f.get('best_epoch')} / {f.get('epochs_run')} | "
                         f"{f.get('best_val_score', float('nan')):.6f} | {f.get('n_params')} (+ {f.get('n_params_h0_map')}) | "
                         f"{f.get('train_time_s', float('nan')):.0f} | {f.get('device')} |")
    L.append("")
    return "\n".join(L) + "\n"


def tcn_head(res: dict[str, Any]) -> list[str]:
    """Title, recipe paragraph (from ``configs/model/tcn_{cold,oracle}.yaml``) and Table G0 (parameters and training
    samples per parameter of each TCN row "Common" and §37.3) of the TCN read."""
    cfg = {v: yaml.safe_load(p.read_text(encoding="utf-8")) for v, p in TCN_CONFIG_BY_VARIANT.items()}
    c, tr = cfg["cold"], cfg["cold"].get("train", {})
    head = [f"# Step 17, plan {res['plan']}: the TCN trained under our protocol, beside SFAN's rows", "",
            f"Read once on {res['time']} (`scripts/16_gru_collect.py --arch tcn`); seed mean ± sd (ddof 0) over seeds 0–2; the SFAN "
            "metric code (`thermal.eval.ensemble.headline_row` on each run's metrics.json). TCN: causal dilated one-dimensional "
            f"convolutions on our 14 φ inputs at 2 Hz, {c.get('levels', '?')} levels, kernel {c.get('kernel', '?')}, dilations 1, 2, 4, …, "
            f"2048, {c.get('channels', '?')} channels, ReLU, an identity residual from the second level on, no normalisation, no dropout, "
            f"linear 4-output head; receptive field {_count(c.get('receptive_field', '?'))} steps (68.3 min). Two variants as two "
            f"trainings: tcn-oracle ({_count(cfg['oracle'].get('n_params', '?'))} parameters; the four standardised measured "
            "temperatures at t = 0 as four constant input channels: the lsq information class) and tcn-cold "
            f"({_count(c.get('n_params', '?'))} parameters; zero padding before t = 0: the cold class). Whole sessions, "
            f"{c.get('batch_sessions', '?')} per batch (padded steps masked out of the loss), plain MSE on the four standardised "
            f"targets, Adam {tr.get('lr', '?'):g}"
            + (f", weight decay {tr['weight_decay']:g}" if tr.get("weight_decay") else ", no weight decay")
            + f", gradient clipping {tr.get('grad_clip', '?')}, early stopping on the fold's validation sessions (patience "
            f"{tr.get('patience', '?')} evaluations of {tr.get('eval_every', '?')} epochs, cap {tr.get('epochs', '?')}); prediction by one "
            "full-session forward pass. Comparison classes (plan §37.2, verdicts by §34 in the step-17 baselines read): tcn-oracle "
            "against SFAN f0-rest and lsq, tcn-cold against SFAN cold. Nothing to adopt: a comparison row; no row of this read is "
            "placed beside the published numbers (plan §37), and the dissertation's TCN (49 k parameters, its own input set) is not "
            "printed here.", ""]
    sp = res.get("samples_per_param")
    if sp:
        head += ["**Table G0. TCN parameters and training samples per parameter** (training rows of the fold / effective "
                 f"parameters; `{sp['source']}`, plan §37.3)", "",
                 "| fold | variant | parameters | training rows (sessions) | samples per parameter |", "| --- | --- | ---: | ---: | ---: |"]
        for fold in FOLDS:
            for v in ("oracle", "cold"):
                d = sp["variants"][v]
                head.append(f"| {fold} | tcn-{v} | {d['params']:,} | {d['train_rows'][fold]:,} ({d['n_train_sessions'][fold]}) | "
                            f"{d['samples_per_param'][fold]:.1f} |")
        head += [""] + [f"Caveat: {cv}" for cv in sp.get("caveats", [])] + [""]
    return head


def tcn_facts_table(res: dict[str, Any]) -> list[str]:
    """Table G3 of the TCN read: training facts per run (stateless: no start map; the receptive field beside)."""
    L = ["**Table G3. TCN training facts per run** (best epoch / epochs run; validation score = pooled MSE of the four "
         "standardised targets on the fold's validation sessions; optimiser steps per epoch = whole-session batches; device)", "",
         "| fold | variant | seed | best epoch / epochs run | best val score | parameters | receptive field [steps] | "
         "steps / epoch | train time [s] | device |",
         "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for fold in FOLDS:
        for label, facts in res["folds"][fold]["facts"].items():
            if not label.startswith(MODEL_PREFIXES):
                continue
            for s, f in zip(SEEDS, facts):
                L.append(f"| {fold} | tcn-{res['folds'][fold]['rows'][label]['init']} | {s} | {f.get('best_epoch')} / "
                         f"{f.get('epochs_run')} | {f.get('best_val_score', float('nan')):.6f} | {_count(f.get('n_params'))} | "
                         f"{_count(f.get('receptive_field_steps'))} | {f.get('chunks_per_epoch')} | "
                         f"{f.get('train_time_s', float('nan')):.0f} | {f.get('device')} |")
    L.append("")
    return L


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sfan-only", action="store_true", help="the SFAN comparison rows only; writes nothing")
    ap.add_argument("--gru-variant", default="ref", help="GRU run variant: ref (plan 36.14 B) or hpobest (plan 36.18); "
                    "the same names for the LSTM (plan 37.2 A)")
    ap.add_argument("--arch", default="gru", choices=["gru", "lstm", "tcn"],
                    help="retrained model family: gru (default; reports/step16_gru_*), lstm (plan §37.2 A; reports/step17_lstm_*) "
                         "or tcn (plan §37.2 B; both variants, cold and oracle, in one read; reports/step17_tcn.*)")
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--render-only", action="store_true",
                    help="re-render the markdown from the existing JSON of a read that is done (no run folder is opened; the read's "
                         "time stamp is kept; the JSON's plan field is set from the variant)")
    a = ap.parse_args(argv)
    global GRU_VARIANT, ARCH
    GRU_VARIANT = a.gru_variant
    ARCH = a.arch
    if ARCH == "tcn" and GRU_VARIANT != "ref":
        raise SystemExit("--gru-variant is not used with --arch tcn: a TCN run's variant is its init and the read covers both "
                         "(cold and oracle, plan §37.2 B)")
    stem = output_stem(ARCH, GRU_VARIANT)
    a.out_md = a.out_md or (REPO / "reports" / f"{stem}.md")
    a.out_json = a.out_json or (REPO / "reports" / f"{stem}.json")
    if a.render_only:
        res = json.loads(a.out_json.read_text(encoding="utf-8"))
        res["plan"] = plan_of_variant(GRU_VARIANT)
        a.out_json.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        a.out_md.write_text(render(res), encoding="utf-8")
        log(f"re-rendered {a.out_md} from {a.out_json} (read of {res['time']}, numbers untouched)")
        return 0
    if not a.sfan_only and a.out_json.exists():
        raise SystemExit(f"{a.out_json} exists: the {ARCH.upper()} read is done once (--render-only re-renders the markdown from its JSON)")
    res = collect(a.sfan_only)
    if a.sfan_only:
        return 0
    md = render(res)                                     # before writing: a render error must not leave a spent JSON
    a.out_json.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    a.out_md.write_text(md, encoding="utf-8")
    log(f"wrote {a.out_md} and {a.out_json} ({res['runtime_s']:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
