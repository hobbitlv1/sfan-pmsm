"""Step 9a: our cross-fold numbers beside the published ones, each within its protocol.

Inputs: ``reports/step9a_ensemble.json`` (V1 seeds and ensembles per fold; ``scripts/09_ensemble.py``), the step-1 TNN
anchors (``reports/runs/tnn__ref__<fold>__oracle__dg-none__s*``) and the published-practice runs
(``sfan__v3d-v1-trainval__<fold>__*``). Rendering and footnotes: ``thermal.eval.compare_sota``. Outputs:
``reports/step9a_sota.md``, ``reports/step9a_sota.json`` and ``reports/figures/step9a/sota_bars.png``.

    python -I scripts/09_compare_sota.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from thermal.data.load import REPO_ROOT
from thermal.eval import compare_sota as cs
from thermal.eval import ensemble as ens
from thermal.train.logging import _jsonable, run_complete

RUNS = REPO_ROOT / "reports" / "runs"
FIG = REPO_ROOT / "reports" / "figures" / "step9a"
NAN2 = (math.nan, math.nan)

def pair(v: Any) -> tuple[float, float]:
    if isinstance(v, (list, tuple)):
        return float(v[0]), float(v[1])
    return float(v), math.nan


def tnn_anchor(fold: str) -> dict[str, Any] | None:
    """Step-1 TNN port, oracle init: per-seed headline rows (test, and test@0.25Hz on B')."""
    runs = sorted(RUNS.glob(f"tnn__ref__{fold}__oracle__dg-none__s*"))
    rows = []
    for r in runs:
        m = json.loads((r / "metrics.json").read_text())
        rows.append({sp: ens.headline_row(m["splits"], sp) for sp in m["splits"] if sp.startswith("test")})
    if not rows:
        return None
    return {sp: ens.mean_std([r[sp] for r in rows]) for sp in rows[0]} | {"n": len(rows)}


def trainval(fold: str) -> dict[str, Any] | None:
    d = RUNS / f"sfan__v3d-v1-trainval__{fold}__oracle__dg-slew1__s0"
    if not run_complete(d, warn=True):
        return None
    m = json.loads((d / "metrics.json").read_text())
    return {sp: ens.headline_row(m["splits"], sp) for sp in m["splits"] if sp.startswith("test")}


INITS = ("oracle", "oracle-run", "oracle-run-steady", "oracle-pm", "cold")
INIT_ARG = {"oracle": "oracle-lsq", "oracle-run": "oracle-run", "oracle-run-steady": "oracle-run-steady",
            "oracle-pm": "oracle-pm", "cold": "cold"}


def ours_for(fold: str, fe: Mapping[str, Any] | None, stats: Mapping[str, Any] | None = None) -> list[cs.Ours]:
    """Our entries of one fold: V1 seeds (+ seed CI / session bootstrap from ``stats`` = step9a_tables.json 'stats')
    and the 3-seed ensemble under every init rule, the TNN anchor and train + val."""
    out: list[cs.Ours] = []
    split = "test@0.25Hz" if fold == "B_prime" else "test"
    variant = "0.25 Hz block" if fold == "B_prime" else "2 Hz"
    targets = {"C": ("pm", "agg4"), "A_prime": ("pm", "agg4"), "B_prime": ("agg4",)}[fold]
    st = (stats or {}).get(fold, {})
    if fe is not None:
        n = len(fe["members"])
        key3 = "m" + "".join(str(s) for s in fe["members"])
        for init in INITS:
            if init not in fe["inits"]:
                continue
            r = fe["inits"][init]
            for tgt in targets:
                if tgt == "agg4" and init == "oracle-pm":
                    continue                       # the pm rule leaves the stator states cold: not an oracle 4-target
                sx = st.get(init, {}).get(variant, {}).get("pm" if tgt == "pm" else "t4")
                ci = {}
                if sx:
                    ci = {"mse_ci": tuple(sx["pooled_mse"][1:3]), "mse_boot": tuple(sx["bootstrap"]["pooled_mse"]),
                          "linf_ci": tuple(sx["linf"][1:3]), "linf_boot": tuple(sx["bootstrap"]["linf"])}
                for kind, row in (("seeds", r["seed_mean_std"][split]), ("ensemble", r["ensembles"][key3][split])):
                    if tgt == "pm":
                        mse, linf, lm = pair(row["pooled_mse"]), pair(row["linf_max"]), None
                    else:
                        mse, linf, lm = pair(row["t4_pooled_mse"]), pair(row["t4_linf_max"]), pair(row["t4_linf_mean"])
                    out.append(cs.Ours("SFAN v3d, V1" + (" — ensemble" if kind == "ensemble" else ""), fold, tgt, mse,
                                       linf, INIT_ARG[init], 0.25 if split.endswith("0.25Hz") else 2.0,
                                       params="4,065" if kind == "ensemble" else "1,355", linf_mean_targets=lm,
                                       n_seeds=n, kind=kind, **(ci if kind == "seeds" else {})))
        if fold == "B_prime" and "oracle" in fe["inits"]:  # 2-Hz reference row (not comparable with protocol D)
            row = fe["inits"]["oracle"]["seed_mean_std"]["test"]
            out.append(cs.Ours("SFAN v3d, V1 (2 Hz reference)", fold, "agg4", pair(row["t4_pooled_mse"]),
                               pair(row["t4_linf_max"]), "oracle-lsq", 2.0, linf_mean_targets=pair(row["t4_linf_mean"]),
                               n_seeds=fe and len(fe["members"]) or 3, kind="seeds"))
    tv = trainval(fold)
    if tv is not None:
        for tgt in targets:
            row = tv[split]
            if tgt == "pm":
                out.append(cs.Ours("SFAN v3d, V1, train + val", fold, "pm", pair(row["pooled_mse"]), pair(row["linf_max"]),
                                   "oracle-lsq", 2.0, n_seeds=1, kind="train_val"))
            else:
                out.append(cs.Ours("SFAN v3d, V1, train + val", fold, "agg4", pair(row["t4_pooled_mse"]),
                                   pair(row["t4_linf_max"]), "oracle-lsq", 0.25 if fold == "B_prime" else 2.0,
                                   linf_mean_targets=pair(row["t4_linf_mean"]), n_seeds=1, kind="train_val"))
    an = tnn_anchor(fold)
    if an is not None:
        for tgt in targets:
            row = an[split]
            if tgt == "pm":
                e = cs.Ours("TNN port (step-1 anchor)", fold, "pm", tuple(row["pooled_mse"]), tuple(row["linf_max"]),
                            "oracle", 2.0, params="506", n_seeds=an["n"], kind="anchor")
            else:
                e = cs.Ours("TNN port (step-1 anchor)", fold, "agg4", tuple(row["t4_pooled_mse"]),
                            tuple(row["t4_linf_max"]), "oracle", 0.25 if fold == "B_prime" else 2.0, params="506",
                            linf_mean_targets=tuple(row["t4_linf_mean"]), n_seeds=an["n"], kind="anchor")
            out.append(e)
    return out


def figure(ours: Mapping[str, list[cs.Ours]], path: Path) -> None:
    """Per fold: bars of MSE and L-inf, published (grey) vs ours (seeds with std, ensemble hatched, anchors)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folds = [f for f in ("C", "A_prime", "B_prime") if f in ours]
    fig, axes = plt.subplots(2, len(folds), figsize=(5.8 * len(folds), 7.5), squeeze=False)
    for j, fold in enumerate(folds):
        proto = cs.protocol_of(fold)
        pubs = [p for p in cs.published_for(proto) if p.mse is not None or p.linf is not None]
        mine = [o for o in ours[fold] if o.init in ("oracle-lsq", "oracle") and not o.method.endswith("(2 Hz reference)")]
        mine += [o for o in ours[fold] if o.init == "oracle-run-steady" and o.kind == "seeds"]
        labels, mse, mse_e, linf, linf_e, colors, hatches = [], [], [], [], [], [], []
        for p in pubs:
            labels.append(f"{p.method}\n[{p.target}]")
            mse.append(p.mse if p.mse is not None else np.nan)
            linf.append(p.linf if p.linf is not None else np.nan)
            mse_e.append(0.0)
            linf_e.append(0.0)
            colors.append("#9a9a9a")
            hatches.append("")
        for o in mine:
            tag = {"oracle-run-steady": ", run-steady"}.get(o.init, "")
            labels.append(f"{o.method.replace('SFAN v3d, ', '')}{tag}\n[{o.target}, ours]")
            mse.append(o.mse[0])
            mse_e.append(0.0 if not math.isfinite(o.mse[1]) else o.mse[1])
            linf.append(o.linf[0])
            linf_e.append(0.0 if not math.isfinite(o.linf[1]) else o.linf[1])
            colors.append({"seeds": "#4c72b0", "ensemble": "#4c72b0", "anchor": "#dd8452", "train_val": "#55a868"}[o.kind])
            hatches.append("//" if o.kind == "ensemble" else "")
        x = np.arange(len(labels))
        for i, (vals, errs, lab) in enumerate(((mse, mse_e, "MSE [K²]"), (linf, linf_e, "L∞ [K]"))):
            ax = axes[i, j]
            bars = ax.bar(x, vals, yerr=errs, color=colors, capsize=2)
            for b, h in zip(bars, hatches):
                b.set_hatch(h)
            ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=6.5)
            ax.set_ylabel(lab)
            ax.grid(axis="y", alpha=0.3)
            ax.set_title(f"protocol {proto} = fold {cs.FOLD_LABEL[fold]}" + (", 0.25 Hz" if fold == "B_prime" else "")
                         + " (oracle init)", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ensemble-json", default=str(REPO_ROOT / "reports" / "step9a_ensemble.json"))
    ap.add_argument("--tables-json", default=str(REPO_ROOT / "reports" / "step9a_tables.json"),
                    help="seed CIs / session bootstrap ('stats', scripts/09_collect_results.py)")
    ap.add_argument("--out", default=str(REPO_ROOT / "reports" / "step9a_sota"))
    args = ap.parse_args(argv)
    ensj = json.loads(Path(args.ensemble_json).read_text()) if Path(args.ensemble_json).exists() else {}
    tj = Path(args.tables_json)
    stats = json.loads(tj.read_text()).get("stats", {}) if tj.exists() else {}
    ours = {f: ours_for(f, ensj.get(f), stats) for f in ("C", "A_prime", "B_prime")}
    ours = {f: v for f, v in ours.items() if v}
    md = ["# Step 9a — published results vs ours, within each protocol only", "",
          "Generated by `scripts/09_compare_sota.py` from `thermal.eval.compare_sota.PUBLISHED` (plan §2) and the step-9a "
          "results, with the provenance corrections of the step-9a audit (`reports/audit/sota_claim_audit.md`, plan §26) "
          "and its addendum (pfNDM primary source and code; protocol-matched evaluation in "
          "`reports/step9c_pfndm_protocol.md`, plan §28). "
          "Our rows: pooled MSE and raw L∞ max over the test profiles (pm, or 4-target as marked), mean ± std over "
          "seeds, [seed 95 % CI] {session bootstrap 95 %}. One init rule per row set, applied to every fold: oracle-lsq "
          "(declared comparable, plan §14), oracle-run / oracle-run-steady (running start, plan §26), oracle-pm "
          "(rotor-only), cold (no published counterpart). Every number carries its caveats as numbered notes; every "
          "caveat that can move a comparison states its direction.", "",
          cs.render_all(ours)]
    out = Path(args.out)
    out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(_jsonable({
        "published": [p.__dict__ for p in cs.PUBLISHED], "ours": {f: [o.__dict__ for o in v] for f, v in ours.items()},
        "footnotes": cs.FOOTNOTES}), indent=1) + "\n", encoding="utf-8")
    figure(ours, FIG / "sota_bars.png")
    print(f"wrote {out.with_suffix('.md')}, .json and {FIG / 'sota_bars.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
