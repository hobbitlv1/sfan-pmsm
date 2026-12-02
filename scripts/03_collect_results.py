"""Step 3: tables of the readout decision, the drift-state ablation and the stator-sensor versions
-> ``reports/step3_tables.md`` (+ ``.json``).

    python -I scripts/03_collect_results.py

Runs (``reports/runs/``, see ``thermal.train.sfan_runner``): the step-2b reference ``default-e800`` and every step-3
variant ``v3*`` (``v3`` = candidate default with attention readout, ``v3-dense``, ``v3-s1``, stage-2 fine-tunes
``v3-drift<tau>[m]`` / ``v3-s2``, joint ``v3-coldtrain-bi-drift10``). Columns: ``thermal.eval.report`` for the test-G
headline numbers; ``probe.json`` (``scripts/03_probe.py``) for recovery times, restart probes and drift statistics.

Selection rule: mean over the profiles {58, 71} of the cold-init pm robust L-inf after the 20-min
burn-in, computed per seed and averaged over seeds; ties (0.1 K) broken by the pooled cold-init pm MSE over {58, 71}.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from thermal.data.load import REPO_ROOT
from thermal.eval.report import Run, headline, load_runs, markdown_table, per_profile_table
from thermal.train.logging import RUNS_DIR

GATE = {"oracle_linf": 10.1, "cold_rbi": 9.9, "pooled_mse": 9.9}
EXTERNAL = {"pooled_mse": 2.0, "linf_lo": 4.0, "linf_hi": 7.0}
TEXT = {
    "default-e800": "step-2b default (J 4, r_max 6 K, grid 15 s-100 min), 800 ep.",
    "v3": "v3 candidate, attention readout",
    "v3-dense": "v3, same-size dense readout",
    "v3-s1": "v3 + S1 (measured T_sw as phi input)",
    "v3-s2": "v3 + S2 observer (stage 2)",
    "v3-drift30": "v3 + drift, tau_obs,min 30 min (stage 2)",
    "v3-drift10": "v3 + drift, tau_obs,min 10 min (stage 2)",
    "v3-drift5": "v3 + drift, tau_obs,min 5 min (stage 2)",
    "v3-drift10m": "v3 + drift residual z(phi, m), 10 min (stage 2)",
    "v3-drift5m": "v3 + drift residual z(phi, m), 5 min (stage 2)",
    "v3-drift10-r0": "v3 + drift 10 min, stage 2 without restarts",
    "v3-drift5u": "v3 + drift 'init' schedule, 5 min (stage 2)",
    "v3-drift5u-r0": "v3 + drift 'init' schedule, 5 min, without restarts",
    "v3-drift5u-nopsi": "v3 + drift 'init' 5 min, z without ψ_q, ψ_d",
    "v3-coldtrain-bi-drift10": "v3 + drift 10 min, joint, cold-init training + mask",
    "v3-coldtrain-bi-drift5u": "v3 + drift 'init' 5 min, joint, cold-init training + mask",
    "v3-dense-drift5u": "v3-dense + drift 'init' schedule, 5 min (stage 2)",
    "v3-dense-drift5u-r0": "v3-dense + drift 'init' 5 min, without restarts",
    "v3-dense-s2": "v3-dense + S2 observer (stage 2)",
    "v3-wiener": "v3, Wiener ordering",
    "default-e800-drift10": "dev: step-2b default + drift 10 min (plan form)",
    "default-e800-drift10-r0": "dev: step-2b default + drift 10 min, no restarts",
    "default-e800-drift10m": "dev: step-2b default + drift residual z(phi, m), 10 min",
    "default-e800-drift5u": "dev: step-2b default + drift 'init', 5 min",
    "default-e800-drift5u-r0": "dev: step-2b default + drift 'init', 5 min, no restarts",
    "default-e800-drift5um": "dev: step-2b default + drift 'init' residual, 5 min",
    "default-e800-s2": "dev: step-2b default + S2 (first recipe: no unperturbed windows)",
}
ORDER = list(TEXT)


def parts(name: str) -> tuple[str, str, int]:
    """(variant, evalinit, seed) of a run folder name."""
    p = name.split("__")
    return p[1], p[3], int(re.sub(r"\D", "", p[-1]) or 0)


def _ms(vals: Sequence[float], nd: int = 2) -> str:
    v = np.asarray([x for x in vals if x is not None and math.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return "-"
    return f"{v.mean():.{nd}f}" if v.size == 1 else f"{v.mean():.{nd}f} ± {v.std():.{nd}f}"


def _min(vals: Sequence[float]) -> str:
    return _ms([v / 60.0 if math.isfinite(v) else float("inf") for v in vals], 1) if vals else "-"


def pp(run: Run, split: str, pid: int | None = None, metric: str = "linf_robust_after_burn_in",
       target: str = "pm") -> list[float]:
    df = run.per_profile
    sel = df[(df["split"] == split) & (df["target"] == target)]
    if pid is not None:
        sel = sel[sel["profile_id"] == pid]
    return sel[metric].astype(float).tolist()


def pooled(run: Run, splits: Sequence[str], target: str = "pm") -> float:
    df = run.per_profile
    sel = df[df["split"].isin(splits) & (df["target"] == target)]
    return float((sel["n"] * sel["mse"]).sum() / sel["n"].sum()) if len(sel) else float("nan")


def sel_metric(run: Run) -> float:
    """Mean over {58, 71} of the cold robust L-inf after burn-in (call with a cold-init run)."""
    v = pp(run, "hpo") + pp(run, "val")
    return float(np.mean(v)) if v else float("nan")


def probe_of(runs_root: Path, variant: str, seed: int) -> dict:
    p = runs_root / f"sfan__{variant}__C__oracle__dg-slew1__s{seed}" / "probe.json"
    return json.loads(p.read_text()) if p.exists() else {}


class Table:
    def __init__(self, runs: Sequence[Run], root: Path) -> None:
        self.root = root
        self.by: dict[tuple[str, str], list[Run]] = {}
        for r in runs:
            v, init, _ = parts(r.name)
            self.by.setdefault((v, init), []).append(r)
        for k in self.by:
            self.by[k].sort(key=lambda r: parts(r.name)[2])

    def variants(self) -> list[str]:
        vs = sorted({v for v, _ in self.by}, key=lambda v: (ORDER.index(v) if v in ORDER else 99, v))
        return [v for v in vs if (v, "oracle") in self.by or (v, "cold") in self.by]

    def get(self, v: str, init: str) -> list[Run]:
        return self.by.get((v, init), [])

    def seeds(self, v: str) -> list[int]:
        return [parts(r.name)[2] for r in self.get(v, "oracle")]


def headline_table(t: Table) -> str:
    rows = []
    for v in t.variants():
        o, c = t.get(v, "oracle"), t.get(v, "cold")
        ho, hc = [headline(r) for r in o], [headline(r) for r in c]
        n_par = (o or c)[0].metrics.get("n_params", float("nan"))
        rows.append([TEXT.get(v, v), str(len(o or c)), f"{n_par:.0f}",
                     _ms([h["pooled_mse"] for h in ho]), _ms([h["linf_max"] for h in ho]), _ms([h["rbi_max"] for h in ho]),
                     _ms([h["mae"] for h in ho]),
                     _ms([h["pooled_mse"] for h in hc]), _ms([h["linf_max"] for h in hc]), _ms([h["rbi_max"] for h in hc]),
                     _ms([h["near_coolant_rbi"] for h in hc]), _ms([sel_metric(r) for r in c]),
                     _ms([float(r.metrics.get("train_time_s", float("nan"))) / 60 for r in o], 0)])
    return markdown_table(["configuration", "seeds", "params", "oracle pooled MSE [K²]", "oracle L∞ max [K]",
                           "oracle robust >20 min", "oracle MAE", "cold pooled MSE", "cold L∞ max", "cold robust >20 min",
                           "cold near-coolant robust >20 min", "{58,71} rule [K]", "train [min]"], rows)


def readout_table(t: Table) -> tuple[str, dict]:
    rows, summ = [], {}
    for v in ("v3", "v3-dense"):
        o, c, opm = t.get(v, "oracle"), t.get(v, "cold"), t.get(v, "oracle-pm")
        if not o or not c:
            continue
        per = []
        for ro, rc, rp in zip(o, c, opm or o):
            ho, hc, hp = headline(ro), headline(rc), headline(rp)
            rec = {"seed": parts(ro.name)[2], "rule": sel_metric(rc), "rule_mse": pooled(rc, ("hpo", "val")),
                   "o_mse": ho["pooled_mse"], "o_linf": ho["linf_max"], "o_pm_linf": hp["linf_max"], "o_rbi": ho["rbi_max"],
                   "c_mse": hc["pooled_mse"], "c_linf": hc["linf_max"], "c_rbi": hc["rbi_max"],
                   "c_near_rbi": hc["near_coolant_rbi"], "58": pp(rc, "hpo")[0], "71": pp(rc, "val")[0]}
            per.append(rec)
            rows.append([f"{TEXT[v]} s{rec['seed']}", f"{rec['58']:.2f}", f"{rec['71']:.2f}", f"{rec['rule']:.2f}",
                         f"{rec['rule_mse']:.2f}", f"{rec['o_mse']:.2f}", f"{rec['o_linf']:.2f}", f"{rec['o_pm_linf']:.2f}",
                         f"{rec['o_rbi']:.2f}",
                         f"{rec['c_mse']:.2f}", f"{rec['c_linf']:.2f}", f"{rec['c_rbi']:.2f}", f"{rec['c_near_rbi']:.2f}"])
        keys = ["58", "71", "rule", "rule_mse", "o_mse", "o_linf", "o_pm_linf", "o_rbi", "c_mse", "c_linf", "c_rbi",
                "c_near_rbi"]
        rows.append([f"**{TEXT[v]}, mean ± std**"] + [_ms([p[k] for p in per]) for k in keys])
        summ[v] = {k: (float(np.mean([p[k] for p in per])), float(np.std([p[k] for p in per]))) for k in keys}
        summ[v]["seeds"] = len(per)
    verdict: dict[str, Any] = {}
    if len(summ) == 2:
        a, d = summ["v3"], summ["v3-dense"]
        if abs(a["rule"][0] - d["rule"][0]) < 0.1:
            verdict["rule_winner"] = "v3" if a["rule_mse"][0] <= d["rule_mse"][0] else "v3-dense"
            verdict["rule_tie_broken_by_mse"] = True
        else:
            verdict["rule_winner"] = "v3" if a["rule"][0] < d["rule"][0] else "v3-dense"
        verdict["test"] = {k: ("v3" if a[k][0] <= d[k][0] else "v3-dense") for k in ("o_mse", "o_linf", "o_pm_linf", "o_rbi",
                                                                                   "c_mse", "c_rbi", "c_near_rbi")}
        verdict["summary"] = summ
    table = markdown_table(["run", "58 cold robust >20 min", "71 cold robust >20 min", "{58,71} rule", "{58,71} cold pooled MSE",
                            "test oracle pooled MSE", "test oracle L∞ max", "test oracle (pm rule) L∞ max",
                            "test oracle robust >20 min",
                            "test cold pooled MSE", "test cold L∞ max", "test cold robust >20 min",
                            "test cold near-coolant robust >20 min"], rows)
    return table, verdict


def class_table(t: Table, variants: Sequence[str]) -> str:
    """Cold-init numbers per start class + recovery, restart probe, oracle preservation, drift statistics."""
    rows = []
    for v in variants:
        o, c = t.get(v, "oracle"), t.get(v, "cold")
        if not c:
            continue
        hc, ho = [headline(r) for r in c], [headline(r) for r in o]
        prs = [probe_of(t.root, v, s) for s in t.seeds(v)]
        rec = lambda pid, key: [p.get("recovery", {}).get("cold", {}).get(str(pid), {}).get(key, float("nan"))  # noqa: E731
                                for p in prs if p]
        rst = [np.mean([r["linf_robust_after_burn_in"] for r in p["restart"]]) for p in prs if p.get("restart")]
        rst_rec = [np.mean([min(r["recovery_5k_s"], 7200.0) for r in p["restart"]]) for p in prs if p.get("restart")]
        kap = [np.mean([d["kappa_frac"]["mean"] for pid, d in p["drift"].items() if pid in ("16", "20", "48", "53", "60")])
               for p in prs if p.get("drift")]
        blend = [np.mean([d["blend_f"]["mean"] for pid, d in p["drift"].items() if pid in ("16", "20", "48", "53", "60")])
                 for p in prs if p.get("drift")]
        zr = [max(d["z_linf_robust_after_burn_in"] for pid, d in p["drift"].items() if pid in ("16", "20", "48", "53", "60"))
              for p in prs if p.get("drift")]
        k30 = [np.mean([d["kappa_frac_first30"]["mean"] for pid, d in p["drift"].items() if pid in ("16", "20", "48", "53", "60")])
               for p in prs if p.get("drift") and "kappa_frac_first30" in next(iter(p["drift"].values()))]
        rows.append([TEXT.get(v, v), str(len(c)),
                     _ms([h["warm_linf"] for h in hc]), _ms([h["warm_rbi"] for h in hc]),
                     _ms(sum([pp(r, "test", 53) for r in c], [])), _ms(sum([pp(r, "test", 48) for r in c], [])),
                     _ms([h["near_coolant_linf"] for h in hc]), _ms([h["near_coolant_rbi"] for h in hc]),
                     _ms([sel_metric(r) for r in c]),
                     _min(rec(53, "recovery_5k_s")), _min(rec(53, "recovery_2p5k_s")), _min(rec(48, "recovery_2p5k_s")),
                     _ms(rst), _ms([x / 60 for x in rst_rec], 1),
                     _ms([h["pooled_mse"] for h in ho]), _ms([h["linf_max"] for h in ho]),
                     _ms(kap, 3), _ms(k30, 3), _ms(blend, 2), _ms(zr, 1),
                     _ms([float(r.metrics.get("best_epoch", float("nan"))) for r in c], 0)])
    return markdown_table(["configuration", "seeds", "warm L∞ (48, 53)", "warm robust >20 min", "53 robust >20 min",
                           "48 robust >20 min", "near-coolant L∞ (16, 20, 60)", "near robust >20 min", "{58,71} rule",
                           "53 recovery <5 K [min]", "53 recovery <2.5 K [min]", "48 recovery <2.5 K [min]",
                           "restart probe 58/71 robust >20 min", "restart recovery <5 K [min]",
                           "oracle pooled MSE", "oracle L∞ max", "mean κ_eff/κ_max (G)", "mean κ_eff/κ_max first 30 min (G)",
                           "mean blend f (G)", "z alone robust L∞ >20 min (G max)", "best epoch"], rows)


def gate_table(t: Table, variants: Sequence[str]) -> tuple[str, dict]:
    rows, out = [], {}
    for v in variants:
        o, c = t.get(v, "oracle"), t.get(v, "cold")
        if not o or not c:
            continue
        ho, hc = [headline(r) for r in o], [headline(r) for r in c]
        crit = {
            "oracle L∞ max < 10.1": [h["linf_max"] for h in ho],
            "cold robust >20 min < 9.9 (all G)": [h["rbi_max"] for h in hc],
            "cold robust >20 min < 9.9 (warm 48, 53)": [h["warm_rbi"] for h in hc],
            "cold robust >20 min < 9.9 (near-coolant)": [h["near_coolant_rbi"] for h in hc],
            "oracle pooled MSE < 9.9": [h["pooled_mse"] for h in ho],
            "cold pooled MSE < 9.9": [h["pooled_mse"] for h in hc],
        }
        thr = [10.1, 9.9, 9.9, 9.9, 9.9, 9.9]
        res = {}
        for (k, vals), th in zip(crit.items(), thr):
            npass = sum(x < th for x in vals)
            res[k] = {"mean": float(np.mean(vals)), "pass": bool(np.mean(vals) < th), "seeds_pass": f"{npass}/{len(vals)}"}
            rows.append([TEXT.get(v, v), k, _ms(vals), f"{npass}/{len(vals)}", "PASS" if np.mean(vals) < th else "FAIL"])
        ext_o = np.mean([h["pooled_mse"] for h in ho]) <= EXTERNAL["pooled_mse"] + 0.3 and \
            np.mean([h["linf_max"] for h in ho]) <= EXTERNAL["linf_hi"]
        ext_c = np.mean([h["pooled_mse"] for h in hc]) <= EXTERNAL["pooled_mse"] + 0.3 and \
            np.mean([h["rbi_max"] for h in hc]) <= EXTERNAL["linf_hi"]
        rows.append([TEXT.get(v, v), "external ≈ 2 K² / 4-7 K, oracle", f"{np.mean([h['pooled_mse'] for h in ho]):.2f} K² / "
                     f"{np.mean([h['linf_max'] for h in ho]):.2f} K", "-", "inside" if ext_o else "outside"])
        opm = [headline(r) for r in t.get(v, "oracle-pm")]
        if opm:
            ext_p = np.mean([h["pooled_mse"] for h in opm]) <= EXTERNAL["pooled_mse"] + 0.3 and \
                np.mean([h["linf_max"] for h in opm]) <= EXTERNAL["linf_hi"]
            rows.append([TEXT.get(v, v), "external ≈ 2 K² / 4-7 K, oracle (pm rule)",
                         f"{np.mean([h['pooled_mse'] for h in opm]):.2f} K² / {np.mean([h['linf_max'] for h in opm]):.2f} K",
                         "-", "inside" if ext_p else "outside"])
            res["external_oracle_pm_inside"] = bool(ext_p)
        rows.append([TEXT.get(v, v), "external ≈ 2 K² / 4-7 K, cold (robust >20 min)",
                     f"{np.mean([h['pooled_mse'] for h in hc]):.2f} K² / {np.mean([h['rbi_max'] for h in hc]):.2f} K", "-",
                     "inside" if ext_c else "outside"])
        res["external_oracle_inside"], res["external_cold_inside"] = bool(ext_o), bool(ext_c)
        out[v] = res
    return markdown_table(["configuration", "criterion (fold C, test G, pm)", "value", "seeds passing", "verdict"],
                          rows), out


def constants_rows(t: Table, variants: Sequence[str]) -> str:
    rows = []
    for v in variants:
        for r in t.get(v, "oracle"):
            p = r.path / "learned_constants.json"
            if not p.exists():
                continue
            lc = json.loads(p.read_text())
            f = lambda xs: " / ".join((f"{x:.0f}s" if x < 120 else f"{x / 60:.1f}m") for x in xs)  # noqa: E731
            rows.append([f"{v} s{parts(r.name)[2]}", f(lc["tau0_s"]), f(lc["tau_at_speed_s"]["speed_0rpm"]),
                         f(lc["tau_at_speed_s"]["speed_6000rpm"]), f"{lc.get('sigmoid_eta', float('nan')):.3f}"])
    return markdown_table(["run", "τ0 per pole", "τ at 0 rpm (T_c 40 °C)", "τ at 6000 rpm", "σ(η)"], rows, align="lllll")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(RUNS_DIR))
    ap.add_argument("--out", default=str(REPO_ROOT / "reports" / "step3_tables.md"))
    args = ap.parse_args(argv)
    root = Path(args.root)
    runs = [r for r in load_runs(root, "sfan__*__C__*__dg-slew1__s*")
            if parts(r.name)[0] in TEXT and parts(r.name)[1] in ("oracle", "cold", "oracle-pm")]
    t = Table(runs, root)
    vs = t.variants()
    out = ["# Step 3 -- readout decision, drift-correction state, stator-sensor versions: tables", "",
           "Generated by `scripts/03_collect_results.py` from `reports/runs/` (+ `probe.json` of `scripts/03_probe.py`). "
           "Fold C, test G = {16, 20, 48, 53, 60}, rotor pm, mean ± std over seeds; oracle = rule lsq; cold = states at "
           "T_b(0); robust = |ŷ − med5(y)| with spike steps masked; '>20 min' = after the 20-min burn-in. "
           "{58,71} rule = mean over 58 and 71 of the cold robust L∞ after burn-in (plan §20 item 3). Fold C has no "
           "hot-coolant profile in G, 58 or 71 (all near-coolant except the warm 48, 53).", ""]
    out += ["## 1. Headline", "", headline_table(t), ""]
    rt, verdict = readout_table(t)
    out += ["## 2. Readout decision: attention vs same-size dense (v3, 800 epochs)", "", rt, "",
            f"Verdict: {json.dumps({k: v for k, v in verdict.items() if k != 'summary'})}", ""]
    drift_vs = [v for v in vs if v.startswith(("v3-drift", "v3-coldtrain", "v3-dense-drift")) or v in ("v3", "v3-dense")]
    out += ["## 3. Drift-correction state: cold init per start class, recovery, restart probe, oracle preservation",
            "", class_table(t, drift_vs), ""]
    dev_vs = [v for v in vs if v.startswith("default-e800")]
    out += ["## 3b. Development runs on the step-2b default base (seed 0; recipe choices of the stage-2 fine-tunes)", "",
            class_table(t, dev_vs), ""]
    sens_vs = [v for v in vs if v in ("v3", "v3-dense", "v3-s1", "v3-s2", "v3-dense-s2")]
    out += ["## 4. Stator-sensor versions (practical variant, not sensor-free)", "", class_table(t, sens_vs), ""]
    gt, gv = gate_table(t, [v for v in vs if not v.startswith("default-e800-")])
    out += ["## 5. Gate (plan §17) and external target", "", gt, ""]
    main_runs = [r for r in runs if parts(r.name)[0] in vs]
    for split, metric, init, title in (("test", "linf", "oracle", "pm raw L∞ per test profile, oracle"),
                                       ("test", "linf", "cold", "pm raw L∞ per test profile, cold"),
                                       ("test", "linf_robust_after_burn_in", "cold", "pm robust L∞ after burn-in, cold"),
                                       ("test", "linf_robust_after_burn_in", "oracle", "pm robust L∞ after burn-in, oracle"),
                                       ("hpo", "linf_robust_after_burn_in", "cold", "58 cold robust L∞ after burn-in"),
                                       ("val", "linf_robust_after_burn_in", "cold", "71 cold robust L∞ after burn-in")):
        sel = [r for r in main_runs if parts(r.name)[1] == init]
        out += [f"## {title}", "", per_profile_table(sel, split, "pm", metric, lambda g: TEXT.get(g.split("__")[1], g)), ""]
    out += ["## Learned time constants (v3 family)", "", constants_rows(t, [v for v in vs if v.startswith("v3")]), ""]
    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(json.dumps({"readout": verdict, "gate": gv}, indent=1, default=float),
                                                   encoding="utf-8")
    print(f"wrote {args.out}: {len(runs)} run folders, variants {vs}")
    print(json.dumps({k: v for k, v in verdict.items() if k != "summary"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
