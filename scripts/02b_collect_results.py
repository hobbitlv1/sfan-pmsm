"""Step 2b: comparison tables of the SFAN runs -> ``reports/step2b_tables.md`` (step-1 table format).

    python -I scripts/02b_collect_results.py            # all tables from reports/runs/

Run folders (``thermal.train.sfan_runner``): ``<arch>__<variant>__C__<evalinit>__dg-slew1__s<seed>`` with
evalinit = oracle (rule lsq; SPEN: measured y(0)), cold, oracle-pm. Anchors from step 1: TNN port (oracle /
cold), ridge Foster (Hammerstein). Column definitions: ``thermal.eval.report``. Selection rule:
profile 58 (split ``hpo``), cold init, pm ``linf_robust_after_burn_in``, ties by the pm pooled MSE on 58.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from thermal.data.load import REPO_ROOT
from thermal.eval.report import (
    CLASS_COLUMNS,
    COST_COLUMNS,
    DEFAULT_COLUMNS,
    Run,
    headline,
    load_runs,
    markdown_table,
    per_profile_table,
    summary_table,
)
from thermal.train.logging import RUNS_DIR

ANCHORS = {
    "tnn__ref__C__oracle__dg-none": "TNN port, oracle init (step 1)",
    "tnn__ref__C__cold__dg-none": "TNN port, cold init (step 1)",
    "ridge_foster__hammerstein__C__na__dg-none": "Ridge Foster Hammerstein (step 1)",
}
VARIANT_ORDER = ["default", "default-e800", "mse", "zoh", "nocorr", "dense", "lti", "wiener", "k1", "k2", "k4", "j2", "j6",
                 "unanchored", "beta-ln3", "ridge-ws", "coldtrain-bi", "coldtrain"]
VARIANT_TEXT = {
    "default": "default (V1, delayed, attention, K 8, J 4, ln 2, oracle-trained)",
    "default-e800": "default, 800 epochs (extra)",
    "mse": "plain MSE loss", "zoh": "ZOH injection (delayed off)", "nocorr": "no corrections (Foster spine)",
    "dense": "dense readout (no attention)", "lti": "constant poles (LTI)", "wiener": "Wiener ordering",
    "k1": "K = 1", "k2": "K = 2", "k4": "K = 4", "j2": "J = 2", "j6": "J = 6", "unanchored": "unanchored copper",
    "beta-ln3": "β = ln 3", "ridge-ws": "ridge warm start of the spine", "coldtrain-bi": "cold-init training + 20-min mask",
    "coldtrain": "cold-init training",
}
INIT_TEXT = {"oracle": "oracle (lsq)", "cold": "cold", "oracle-pm": "oracle (pm rule)"}
GATE = {"oracle_linf": 10.1, "cold_rbi": 9.9, "pooled_mse": 9.9}


def parts(group: str) -> tuple[str, str, str]:
    """(arch, variant, evalinit) of a step-2b group name."""
    p = group.split("__")
    return p[0], p[1], p[3]


def label(group: str) -> str:
    """Readable label of a run group (step-2b and step-1 anchors)."""
    if group in ANCHORS:
        return ANCHORS[group]
    arch, variant, init = parts(group)
    if arch == "spen":
        return f"SPEN, {INIT_TEXT.get(init, init).replace(' (lsq)', ' (y0)')}"
    return f"SFAN {variant}, {INIT_TEXT.get(init, init)}"


def groups_of(runs: Sequence[Run], arch: str | None = None, init: str | None = None,
              variants: Sequence[str] | None = None) -> list[Run]:
    out = []
    for r in runs:
        if r.group in ANCHORS:
            continue
        a, v, i = parts(r.group)
        if (arch is None or a == arch) and (init is None or i == init) and (variants is None or v in variants):
            out.append(r)
    return out


def ordered(runs: Sequence[Run]) -> list[Run]:
    """SFAN runs in VARIANT_ORDER (then other variants), SPEN last; seeds ascending."""
    def key(r: Run):
        a, v, i = parts(r.group)
        vi = VARIANT_ORDER.index(v) if v in VARIANT_ORDER else len(VARIANT_ORDER)
        return (a == "spen", vi, v, ["oracle", "cold", "oracle-pm"].index(i) if i in ("oracle", "cold", "oracle-pm") else 9,
                int(r.metrics.get("seed", 0)))
    return sorted(runs, key=key)


def _ms(vals: Sequence[float], nd: int = 2) -> str:
    v = np.asarray([x for x in vals if x is not None and math.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return "-"
    return f"{v.mean():.{nd}f}" if v.size == 1 else f"{v.mean():.{nd}f} ± {v.std():.{nd}f}"


def _get(run: Run, *keys, default=float("nan")):
    cur = run.metrics
    for k in keys:
        if not isinstance(cur, dict) or k not in cur or cur[k] is None:
            return default
        cur = cur[k]
    return cur


def selection_table(runs: Sequence[Run]) -> tuple[str, list[tuple[str, float, float]]]:
    """Selection on profile 58 (cold init): robust L-inf after burn-in, ties (0.1 K) by pooled MSE on 58.

    Ranked on seed 0 of every configuration (equal footing: most variants have one seed); the mean over all
    available seeds is shown beside it. The extra 800-epoch rows are listed but not ranked (the matrix is
    compared at 400 epochs)."""
    rows, rank = [], []
    by_group: dict[str, list[Run]] = {}
    for r in groups_of(runs, init="cold"):
        by_group.setdefault(r.group, []).append(r)
    sel58 = lambda r: _get(r, "splits", "hpo", "pm", "metrics", "linf_robust_after_burn_in", "max")  # noqa: E731
    mse58 = lambda r: _get(r, "splits", "hpo", "pm", "pooled", "mse")  # noqa: E731
    for g, rs in by_group.items():
        r0 = [r for r in rs if int(r.metrics.get("seed", 0)) == 0]
        if not r0:
            continue
        extra = parts(g)[1].endswith("-e800")
        oracle = [rr for rr in runs if rr.group == g.replace("__cold__", "__oracle__")]
        rows.append((g, rs, sel58(r0[0]), mse58(r0[0]), [sel58(r) for r in rs], [mse58(r) for r in rs],
                     [sel58(r) for r in oracle], extra))
        if not extra:
            rank.append((g, sel58(r0[0]), mse58(r0[0])))
    rank.sort(key=lambda x: (round(x[1], 1), x[2]))
    order = {g: i for i, (g, _, _) in enumerate(rank)}
    rows.sort(key=lambda x: (x[7], order.get(x[0], 99)))
    table = markdown_table(
        ["rank", "configuration (58, cold init)", "seed 0: robust L∞ >20 min [K]", "seed 0: pooled MSE [K²]",
         "seeds", "all seeds: robust L∞ >20 min", "all seeds: pooled MSE", "oracle robust L∞ >20 min"],
        [[str(order[g] + 1) if g in order else "extra", label(g).replace(", cold", ""), f"{s0:.2f}", f"{m0:.2f}",
          str(len(rs)), _ms(sel), _ms(mse), _ms(so)]
         for g, rs, s0, m0, sel, mse, so, _ in rows])
    return table, rank


def gate_table(runs: Sequence[Run], variants: Sequence[str] = ("default",)) -> tuple[str, dict]:
    """Gate per SFAN variant (mean ± std over seeds; per-seed pass count)."""
    tables, verdicts = [], {}
    for v in variants:
        t, verdict = _gate_one(runs, v)
        if verdict:
            tables.append(t)
            verdicts[v] = verdict
    return "\n\n".join(tables), verdicts


def _gate_one(runs: Sequence[Run], variant: str) -> tuple[str, dict]:
    o = [r for r in runs if r.group == f"sfan__{variant}__C__oracle__dg-slew1"]
    c = [r for r in runs if r.group == f"sfan__{variant}__C__cold__dg-slew1"]
    vals = {
        "oracle_linf": [headline(r)["linf_max"] for r in o],
        "cold_rbi": [headline(r)["rbi_max"] for r in c],
        "pooled_mse_oracle": [headline(r)["pooled_mse"] for r in o],
        "pooled_mse_cold": [headline(r)["pooled_mse"] for r in c],
    }
    thr = {"oracle_linf": GATE["oracle_linf"], "cold_rbi": GATE["cold_rbi"], "pooled_mse_oracle": GATE["pooled_mse"],
           "pooled_mse_cold": GATE["pooled_mse"]}
    text = {"oracle_linf": "pm L∞ max over G, oracle (lsq) init", "cold_rbi": "pm robust L∞ after 20-min burn-in, cold init",
            "pooled_mse_oracle": "pm pooled MSE over G, oracle (lsq) init",
            "pooled_mse_cold": "pm pooled MSE over G, cold init"}
    rows, verdict = [], {}
    if not o and not c:
        return "", {}
    for k, v in vals.items():
        ok = [x < thr[k] for x in v if math.isfinite(x)]
        mean = float(np.nanmean(v)) if v else float("nan")
        verdict[k] = {"mean": mean, "values": v, "threshold": thr[k], "pass_mean": bool(mean < thr[k]) if v else None,
                      "seeds_pass": f"{sum(ok)}/{len(ok)}"}
        rows.append([text[k], f"< {thr[k]}", _ms(v), f"{sum(ok)}/{len(ok)}",
                     "PASS" if v and mean < thr[k] else "FAIL" if v else "-"])
    return markdown_table(["criterion (fold C, test G)", "gate", f"SFAN {variant}", "seeds passing", "verdict (mean)"],
                          rows), verdict


def best_variant(runs: Sequence[Run]) -> str:
    """Variant ranked first on 58 by the selection rule, seed 0 of every variant (equal footing; the extra
    800-epoch runs are excluded: the matrix is compared at 400 epochs)."""
    best = None
    for r in groups_of(runs, arch="sfan", init="cold"):
        v = parts(r.group)[1]
        if v.endswith("-e800") or int(r.metrics.get("seed", 0)) != 0:
            continue
        key = (round(_get(r, "splits", "hpo", "pm", "metrics", "linf_robust_after_burn_in", "max"), 1),
               _get(r, "splits", "hpo", "pm", "pooled", "mse"))
        if best is None or key < best[0]:
            best = (key, v)
    return best[1] if best else "default"


def ablation_table(runs: Sequence[Run]) -> str:
    """One row per variant (seed 0 unless several seeds): params, test cold/oracle headline, 58 selection."""
    rows = []
    variants = []
    for r in ordered(groups_of(runs)):
        a, v, _ = parts(r.group)
        if (a, v) not in variants:
            variants.append((a, v))
    for a, v in variants:
        o = [r for r in runs if r.group == f"{a}__{v}__C__oracle__dg-slew1"]
        c = [r for r in runs if r.group == f"{a}__{v}__C__cold__dg-slew1"]
        if not o and not c:
            continue
        ref = (o or c)[0]
        ho = [headline(r) for r in o]
        hc = [headline(r) for r in c]
        name = "SPEN (one pole per output)" if a == "spen" else VARIANT_TEXT.get(v, v)
        rows.append([
            name, str(len(o or c)), f"{ref.metrics.get('n_params', float('nan')):.0f}",
            _ms([h["pooled_mse"] for h in ho]), _ms([h["linf_max"] for h in ho]), _ms([h["rbi_max"] for h in ho]),
            _ms([h["pooled_mse"] for h in hc]), _ms([h["linf_max"] for h in hc]), _ms([h["rbi_max"] for h in hc]),
            _ms([_get(r, "splits", "hpo", "pm", "metrics", "linf_robust_after_burn_in", "max") for r in c]),
            _ms([_get(r, "splits", "val", "pm", "metrics", "linf_robust_after_burn_in", "max") for r in c]),
            _ms([float(r.metrics.get("best_epoch", float("nan"))) for r in (o or c)], 0),
            _ms([float(r.metrics.get("train_time_s", float("nan"))) / 60.0 for r in (o or c)], 0),
        ])
    return markdown_table(
        ["variant", "seeds", "params", "oracle pooled MSE", "oracle L∞ max", "oracle robust >20 min",
         "cold pooled MSE", "cold L∞ max", "cold robust >20 min", "58 cold robust >20 min", "71 cold robust >20 min",
         "best epoch", "train [min]"], rows)


def hot_table(runs: Sequence[Run]) -> str:
    """Hot-region errors (pm): |e| at argmax y, MAE over the top 5 % of y, peak-mask L-inf / under-prediction."""
    rows = []
    for g in dict.fromkeys(r.group for r in runs):
        rs = [r for r in runs if r.group == g]
        m = lambda key, stat="max": [_get(r, "splits", "test", "pm", "metrics", key, stat) for r in rs]  # noqa: E731
        rows.append([label(g), str(len(rs)), _ms(m("abs_err_at_argmax_y", "mean")), _ms(m("abs_err_at_argmax_y")),
                     _ms(m("mean_abs_err_top5pct_y", "mean")), _ms(m("linf_peaks")), _ms(m("max_under_peaks")),
                     _ms(m("max_under")), _ms([_get(r, "splits", "test", "pm", "pooled", "bias") for r in rs])])
    return markdown_table(["run group", "seeds", "|e| at argmax y (mean)", "|e| at argmax y (max)", "top-5 % y MAE (mean)",
                           "peak-mask L∞ max", "peak-mask max under", "max under", "pooled bias"], rows)


def constants_table(runs: Sequence[Run]) -> str:
    """Learned time constants (primary oracle folders): tau0 per pole and the speed-scheduled range."""
    rows = []
    for r in ordered(groups_of(runs, init="oracle")):
        lc_path = r.path / "learned_constants.json"
        if not lc_path.exists():
            continue
        lc = json.loads(lc_path.read_text())
        a, v, _ = parts(r.group)
        tau0 = lc["tau0_s"]
        t0 = lc["tau_at_speed_s"]["speed_0rpm"]
        t6 = lc["tau_at_speed_s"]["speed_6000rpm"]
        obs = lc.get("tau_observed_s", {})
        f = lambda xs: " / ".join(_tfmt(x) for x in xs)  # noqa: E731
        rows.append([f"{'SPEN' if a == 'spen' else v} s{r.metrics.get('seed', 0)}", f(tau0), f(t0), f(t6),
                     f(obs.get("p5", [])), f(obs.get("p95", [])), f"{lc.get('sigmoid_eta', float('nan')):.3f}"])
    return markdown_table(["run", "τ0 per pole", "τ at 0 rpm (T_c 40 °C)", "τ at 6000 rpm (T_c 40 °C)",
                           "τ p5 on G", "τ p95 on G", "σ(η)"], rows, align="l" + "l" * 6)


def _tfmt(x: float) -> str:
    return f"{x:.0f}s" if x < 120 else f"{x / 60:.1f}m"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(RUNS_DIR))
    ap.add_argument("--out", default=str(REPO_ROOT / "reports" / "step2b_tables.md"))
    args = ap.parse_args(argv)
    allr = load_runs(args.root)
    anchors = [r for r in allr if r.group in ANCHORS]
    runs = [r for r in allr if r.group not in ANCHORS and r.name.split("__")[0] in ("sfan", "spen")
            and r.name.split("__")[2] == "C"]
    runs = ordered(runs)
    out: list[str] = ["# Step 2b -- SFAN on fold C: tables", "",
                      "Generated by `scripts/02b_collect_results.py` from `reports/runs/`. pm unless stated; mean ± std "
                      "over seeds; definitions of every column in `thermal.eval.report`; oracle = rule lsq (SPEN: "
                      "measured y(0)); every SFAN run is trained with oracle init unless the variant says cold.", ""]
    sel_variants = ("default", "default-e800", best_variant(runs))
    default = [r for r in runs if parts(r.group)[1] in sel_variants and parts(r.group)[0] == "sfan"]
    head = anchors + default + [r for r in runs if parts(r.group)[0] == "spen"]
    head = [r for r in head if r.group in ANCHORS] + ordered([r for r in head if r.group not in ANCHORS])
    out += ["## 1. Headline: SFAN default vs anchors (fold C, test G)", "",
            summary_table(head, "test", "pm", DEFAULT_COLUMNS, label), "",
            summary_table(head, "test", "pm", CLASS_COLUMNS, label), "",
            summary_table(head, "test", "pm", COST_COLUMNS, label), ""]
    gt, verdict = gate_table(runs, list(dict.fromkeys(sel_variants)))
    out += ["## 2. Gate (plan §17)", "", gt, ""]
    out += ["## 3. Ablations (fold C, test G; selection columns on 58 / 71)", "", ablation_table(runs), ""]
    st, rank = selection_table(runs)
    out += ["## 4. Selection on profile 58 (cold init, robust L∞ after burn-in on seed 0, ties within 0.1 K by pooled MSE)", "",
            st, ""]
    for split, metric, title in (("test", "linf", "pm raw L∞ per test profile"),
                                 ("test", "linf_robust_after_burn_in", "pm robust L∞ after the 20-min burn-in per test profile"),
                                 ("test", "linf_first_burn_in", "pm L∞ in the first 20 min"),
                                 ("test", "max_under", "pm max under-prediction per test profile"),
                                 ("val", "linf", "pm raw L∞ on 71"), ("hpo", "linf", "pm raw L∞ on 58")):
        out += [f"## {title}", "", per_profile_table(anchors + runs, split, "pm", metric, label), ""]
    out += ["## Hot-region errors (pm, test G)", "", hot_table(anchors + runs), ""]
    for t in ("stator_winding", "stator_tooth", "stator_yoke", "mean4"):
        cols = (("pooled MSE", "pooled_mse", 2, 1.0), ("L∞ max", "linf_max", 2, 1.0), ("robust >20min max", "rbi_max", 2, 1.0))
        out += [f"## Target {t} (test G)", "", summary_table(anchors + runs, "test", t, cols, label), ""]
    out += ["## Learned time constants", "", constants_table(runs), ""]
    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    (Path(args.out).with_suffix(".json")).write_text(json.dumps({"gate": verdict, "selection_rank": rank}, indent=1),
                                                     encoding="utf-8")
    print(f"wrote {args.out} ({len(runs)} step-2b run folders, {len(anchors)} anchor folders)")
    print(json.dumps({"gate": {v: {k: (round(x["mean"], 3), x["seeds_pass"]) for k, x in d.items()}
                               for v, d in verdict.items()},
                      "top3_selection": rank[:3]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
