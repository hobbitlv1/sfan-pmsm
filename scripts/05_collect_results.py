"""Step 5b: tables of versions Q and F -> ``reports/step5b_tables.md`` (+ ``.json``).

    python -I scripts/05_collect_results.py

Reads ``reports/step5b_q.json`` (``scripts/05_version_q.py``) and ``reports/step5b_f.json``
(``scripts/05_version_f.py``). Seeds: deployed default sfan_v3d seeds 0-2 (mean +- std over seeds, totals over seeds
for counts); CV+ uses the 5 seed-0 fold models (one evaluation).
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
from thermal.eval.report import fmt, markdown_table

HL = {"30.0": "+30 s", "120.0": "+2 min", "300.0": "+5 min", "900.0": "+15 min"}


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def ms(d: Mapping[str, Any], k: str, scale: float = 1.0, nd: int = 2) -> str:
    """'mean ± std' of an over-seeds entry."""
    v = d[k]
    if v["std"] == 0 or len(v["values"]) == 1:
        return fmt(v["mean"] * scale, nd)
    return f"{fmt(v['mean'] * scale, nd)} ± {fmt(v['std'] * scale, nd)}"


def q_tables(q: Mapping[str, Any]) -> tuple[list[str], dict[str, Any]]:
    out, js = [], {}
    h = q["q95"]
    # --- offsets ------------------------------------------------------------------------------------------------
    rows = []
    for tag in [t for t in ("oracle", "oracle-settle60", "cold") if t in h["inits"]]:
        r_tag = h["inits"][tag]
        for mode in (("max",) if tag == "oracle-settle60" else ("max", "quantile")):
            r = r_tag["modes"][mode]
            arg = r.get("score_argmax_t_s") or {}
            early = (f"{sum(1 for v in arg.values() if v is not None and v < 60)}/{sum(1 for v in arg.values() if v is not None)}"
                     if arg else "-")
            for a in ("0.10", "0.05"):
                o, of = r["alphas"][a]["offset"], r["alphas"][a]["offset_free"]
                loo = [g["offset_loo"] for g in o["groups"]]
                cov = [g["coverage_loo"] for g in o["groups"]]
                dropped = sorted(int(p) for p in r["scores"] if r["scores"][p] is None or
                                 (isinstance(r["scores"][p], float) and math.isnan(r["scores"][p])))
                rows.append([tag, mode if mode == "max" else "q 0.99", a, str(o["n"]), f"{o['k']} ({ordinal(o['n'] - o['k'] + 1)} largest)",
                             fmt(o["c_conf"], 2), f"{fmt(min(loo), 2)} … {fmt(max(loo), 2)}",
                             f"{fmt(100 * min(cov), 0)} / {fmt(100 * float(np.mean(cov)), 0)}", fmt(of["c_conf"], 2),
                             early if a == "0.10" else "", ",".join(map(str, dropped)) or "-"])
                js.setdefault("offsets", {}).setdefault(tag, {}).setdefault(mode, {})[a] = {
                    "n": o["n"], "k": o["k"], "c_conf": o["c_conf"], "c_free": of["c_conf"], "loo": loo, "coverage_loo": cov,
                    "coverage_exact": o["coverage_exact"]}
    out += ["### Q1. Cross-conformal offsets (pooled out-of-fold scores of the 5 fold models, 64-profile pool)", "",
            markdown_table(["init", "score", "α", "n", "rank k", "c_conf [K]", "LOO offsets [K]",
                            "LOO coverage min / mean [%]", "c margin-free [K]", "argmax < 60 s", "no valid step"], rows), ""]
    # --- headline ---------------------------------------------------------------------------------------------
    for a in ("0.10", "0.05"):
        rows = []
        for tag in ("oracle", "cold"):
            r = h["inits"][tag]["modes"]["max"]["alphas"][a]
            o = r["over_seeds"]
            for key, lab in (("raw", "raw y⁺ (pinball head, no offset)"), ("calibrated", "y⁺ + c_conf (pooled)"),
                             ("free_raw", "margin-free y_hat"), ("free_calibrated", "margin-free y_hat + c_free")):
                d = o[key]
                rows.append([tag, lab, ms(d, "coverage", 100, 2), fmt(100 * d["min_profile_coverage"], 2),
                             f"{d['n_profiles_violated_total']}/{d['n_profile_evaluations']}",
                             ms(d, "violation_duration_s", 1 / 60, 1), ms(d, "n_violation_episodes", 1, 1),
                             fmt(d["longest_violation_s"] / 60, 1), fmt(max(d["max_violation_k"]["values"]), 2),
                             ms(d, "mean_margin_k"), ms(d, "mean_excess_k")])
            for key, lab in (("cv_plus", "CV+ (5 fold models)"), ("free_cv_plus", "CV+ margin-free")):
                s = r[key]["summary"]
                p, m = s["pooled"], s["metrics"]
                rows.append([tag, lab, fmt(100 * p["coverage"], 2), fmt(100 * m["coverage"]["min"], 2),
                             f"{p['n_profiles_violated']}/{s['n_profiles']}", fmt(p["violation_duration_s"] / 60, 1),
                             str(p["n_violation_episodes"]), fmt(m["longest_violation_s"]["max"] / 60, 1),
                             fmt(p["max_violation_k"], 2), fmt(p["mean_margin_k"], 2), fmt(p["mean_excess_k"], 2)])
            js.setdefault("headline", {}).setdefault(a, {})[tag] = {
                **{k: r["over_seeds"][k] for k in ("raw", "calibrated", "free_raw", "free_calibrated")},
                "cv_plus": r["cv_plus"]["summary"]["pooled"], "free_cv_plus": r["free_cv_plus"]["summary"]["pooled"]}
        out += [f"### Q2{'a' if a == '0.10' else 'b'}. Test G, α = {a}, score = max (deployed seeds 0-2: mean ± std; "
                f"violated = total over 3 seeds × 5 profiles; CV+ = one evaluation)", "",
                markdown_table(["init", "bound", "coverage [%]", "min profile cov. [%]", "profiles violated",
                                "violation [min]", "episodes", "longest [min]", "max violation [K]", "mean margin [K]",
                                "mean excess [K]"], rows), ""]
    # --- quantile mode ----------------------------------------------------------------------------------------
    rows = []
    for tag in ("oracle", "cold"):
        r = h["inits"][tag]["modes"]["quantile"]["alphas"]["0.10"]
        d = r["over_seeds"]["calibrated"]
        cvp = r["cv_plus"]["summary"]
        rows.append([tag, fmt(r["offset"]["c_conf"], 2), ms(d, "coverage", 100, 2), fmt(100 * d["min_profile_coverage"], 2),
                     f"{d['n_profiles_violated_total']}/{d['n_profile_evaluations']}", fmt(max(d["max_violation_k"]["values"]), 2),
                     ms(d, "mean_margin_k"), fmt(100 * cvp["pooled"]["coverage"], 2), fmt(100 * cvp["metrics"]["coverage"]["min"], 2)])
    out += ["### Q3. Variant: within-profile quantile score (q = 0.99), α = 0.10 — guarantees ≥ 99 % of a session's steps, "
            "not the whole session", "", markdown_table(["init", "c_conf [K]", "coverage [%]", "min profile cov. [%]",
                                                          "profiles violated", "max violation [K]", "mean margin [K]",
                                                          "CV+ coverage [%]", "CV+ min profile cov. [%]"], rows), ""]
    # --- per profile ------------------------------------------------------------------------------------------
    rows = []
    for tag in ("oracle", "cold"):
        r = h["inits"][tag]["modes"]["max"]["alphas"]["0.10"]
        pids = sorted({int(x["profile_id"]) for x in r["cv_plus"]["rows"]})
        for v, lab in (("raw", "raw y⁺"), ("calibrated", "y⁺ + c"), ("free_calibrated", "y_hat + c_free")):
            cells = []
            for p in pids:
                xs = [x for s in r["seeds"].values() for x in s["rows"] if x["variant"] == v and int(x["profile_id"]) == p]
                cells.append(f"{fmt(100 * np.mean([x['coverage'] for x in xs]), 2)} ({int(sum(x['violated'] for x in xs))}, "
                             f"{fmt(max(x['max_violation_k'] for x in xs), 2)})")
            rows.append([tag, lab] + cells)
        cv = {int(x["profile_id"]): x for x in r["cv_plus"]["rows"]}
        rows.append([tag, "CV+"] + [f"{fmt(100 * cv[p]['coverage'], 2)} ({int(cv[p]['violated'])}, "
                                    f"{fmt(cv[p]['max_violation_k'], 2)})" for p in pids])
        sc = {int(x["profile_id"]): x["start_class"] for x in r["cv_plus"]["rows"]}
    out += ["### Q4. Per test profile, α = 0.10, max score: coverage % (seeds violated of 3, max violation K)", "",
            markdown_table(["init", "bound"] + [f"{p} ({sc[p].replace('_coolant', '')})" for p in pids], rows), ""]
    # --- start class ------------------------------------------------------------------------------------------
    rows = []
    for tag in ("oracle", "cold"):
        r = h["inits"][tag]["modes"]["max"]["alphas"]["0.10"]
        for cls in ("near_coolant", "warm"):
            for v in ("raw", "calibrated"):
                xs = [x for s in r["seeds"].values() for x in s["rows"] if x["variant"] == v and x["start_class"] == cls]
                if not xs:
                    continue
                rows.append([tag, cls, v, str(len(xs)), fmt(100 * np.mean([x["coverage"] for x in xs]), 2),
                             f"{int(sum(x['violated'] for x in xs))}/{len(xs)}", fmt(max(x["max_violation_k"] for x in xs), 2),
                             fmt(float(np.mean([x["mean_margin_k"] for x in xs])), 2)])
    out += ["### Q5. Per start class (test G: near-coolant 16, 20, 60; warm 48, 53), α = 0.10, max score", "",
            markdown_table(["init", "start class", "bound", "profile evals", "mean coverage [%]", "violated",
                            "max violation [K]", "mean margin [K]"], rows), ""]
    # --- V2 ablation ------------------------------------------------------------------------------------------
    if "v2asym" in q:
        rows = []
        for head in ("q95", "v2asym"):
            for tag in ("oracle", "cold"):
                r = q[head]["inits"][tag]["modes"]["max"]["alphas"]["0.10"]
                s0 = r["seeds"]["0"] if "0" in r["seeds"] else r["seeds"][0]
                for v in ("raw", "calibrated"):
                    a = s0["summary"][v]["test"]
                    rows.append([head, tag, v, fmt(r["offset"]["c_conf"], 2) if v == "calibrated" else "0",
                                 fmt(100 * a["pooled"]["coverage"], 2), f"{a['pooled']['n_profiles_violated']}/5",
                                 fmt(a["pooled"]["max_violation_k"], 2), fmt(a["pooled"]["mean_margin_k"], 2),
                                 fmt(q[head]["inits"][tag]["oof_pinball_coverage"] * 100, 1)])
                cvp = r["cv_plus"]["summary"]["pooled"]
                rows.append([head, tag, "CV+", "-", fmt(100 * cvp["coverage"], 2), f"{cvp['n_profiles_violated']}/5",
                             fmt(cvp["max_violation_k"], 2), fmt(cvp["mean_margin_k"], 2), ""])
        out += ["### Q6. Upper-head loss ablation (seed 0, α = 0.10, max score): V3 pinball τ 0.95 vs V2 asymmetric "
                "(squared, ρ 4) on the same frozen bases", "",
                markdown_table(["head", "init", "bound", "c_conf [K]", "coverage [%]", "violated", "max violation [K]",
                                "mean margin [K]", "OOF raw coverage [%]"], rows), ""]
    # --- restart probe ----------------------------------------------------------------------------------------
    rows = []
    for a in ("0.10", "0.05"):
        r = h["inits"]["cold"]["modes"]["max"]["alphas"][a].get("restart")
        if not r:
            continue
        for v in ("raw", "calibrated", "free_calibrated"):
            s = r["summary"].get(v)
            if not s:
                continue
            p, m = s["pooled"], s["metrics"]
            rows.append([a, v, str(s["n_profiles"]), fmt(100 * p["coverage"], 2), fmt(100 * m["coverage"]["min"], 2),
                         f"{p['n_profiles_violated']}/{s['n_profiles']}", fmt(p["max_violation_k"], 2),
                         fmt(p["mean_margin_k"], 2)])
    if rows:
        out += ["### Q7. Restart probe (non-test synthetic warm starts: cold re-start of the deployed models inside 58 and "
                "71 at t0 = 30/60/90/120 min, 20-min burn-in; 3 seeds), cold offset", "",
                markdown_table(["α", "bound", "restarts", "coverage [%]", "min cov. [%]", "violated",
                                "max violation [K]", "mean margin [K]"], rows), ""]
    # --- sensitivity ------------------------------------------------------------------------------------------
    rows = []
    for tag in ("oracle", "cold"):
        o = h["inits"][tag]["modes"]["max"]["alphas"]["0.10"]["offset"]
        for g in o["groups"]:
            rows.append([tag, str(g["group"]), str(g["n"]), fmt(g["max_score"], 2), fmt(g["offset_within"], 2),
                         fmt(g["offset_loo"], 2), fmt(100 * g["coverage_loo"], 0)])
    out += ["### Q8. Offset sensitivity per CV group (α = 0.10, max score): within-group offset (n 12-13 → the group "
            "maximum), leave-one-group-out offset and the share of the group's own scores it covers", "",
            markdown_table(["init", "group", "n", "max score [K]", "offset within [K]", "offset LOO [K]",
                            "LOO coverage [%]"], rows), ""]
    # top scores
    rows = []
    for tag in ("oracle", "cold"):
        r = h["inits"][tag]["modes"]["max"]
        sc = sorted(((v, int(p)) for p, v in r["scores"].items() if v is not None), reverse=True)[:6]
        arg = r.get("score_argmax_t_s") or {}
        rows.append([tag] + [f"{p}: {fmt(v, 2)} K @ {fmt((arg.get(str(p)) or float('nan')) / 60, 1)} min" for v, p in sc])
    out += ["### Q9. Largest out-of-fold scores max(y − y⁺raw) (the offset is the 6th largest at α = 0.10 for n = 64, "
            "the 3rd at α = 0.05)", "", markdown_table(["init", "1st", "2nd", "3rd", "4th", "5th", "6th"], rows), ""]
    return out, js


def f_tables(f: Mapping[str, Any]) -> tuple[list[str], dict[str, Any]]:
    out, js = [], {}

    def agg(cfg: str, subset: str, method: str, key: str) -> dict[str, Any]:
        res = {}
        for hz in ("60", "240", "600", "1800"):
            v = np.array([s["summary"]["horizons"][hz]["subsets"][subset]["methods"][method][key]
                          for s in f["configs"][cfg]["seeds"].values()], dtype=float)
            res[hz] = (float(np.nanmean(v)), float(np.nanstd(v)))
        return res

    def skill(cfg: str, subset: str) -> dict[str, Any]:
        return {hz: (float(np.mean([s["summary"]["horizons"][hz]["subsets"][subset]["skill_mae_vs_persistence"]
                                    for s in f["configs"][cfg]["seeds"].values()])), 0.0)
                for hz in ("60", "240", "600", "1800")}

    def n_of(cfg: str, subset: str) -> dict[str, int]:
        s0 = next(iter(f["configs"][cfg]["seeds"].values()))
        return {hz: s0["summary"]["horizons"][hz]["subsets"][subset]["n"] for hz in ("60", "240", "600", "1800")}

    def share(cfg: str, subset: str) -> dict[str, float]:
        s0 = next(iter(f["configs"][cfg]["seeds"].values()))
        return {hz: s0["summary"]["horizons"][hz]["subsets"][subset]["share_of_all"] for hz in ("60", "240", "600", "1800")}

    def pm(t):
        return fmt(t[0], 2) if t[1] < 0.005 else f"{fmt(t[0], 2)} ± {fmt(t[1], 2)}"

    for cfg, subsets, title in (("oracle", ("held", "all"), "F1. Hold forecast vs persistence and nowcast-fed, oracle init"),
                                ("cold", ("held_after_burn_in", "all_after_burn_in"), "F2. Cold init, origins after the 20-min burn-in")):
        rows = []
        for sub in subsets:
            mae = {m: agg(cfg, sub, m, "mae") for m in ("hold", "persistence", "nowcast", "hold_gap", "measured_persistence")}
            linf = {m: agg(cfg, sub, m, "linf") for m in ("hold", "persistence", "nowcast")}
            mu = agg(cfg, sub, "hold", "max_under")
            sk, n, sh = skill(cfg, sub), n_of(cfg, sub), share(cfg, sub)
            for hz in ("60", "240", "600", "1800"):
                rows.append([sub, HL[str(float(int(hz) * 0.5))], str(n[hz]), fmt(sh[hz], 2), pm(mae["hold"][hz]),
                             pm(mae["persistence"][hz]), pm(mae["nowcast"][hz]), pm(mae["hold_gap"][hz]),
                             pm(linf["hold"][hz]), pm(linf["persistence"][hz]), pm(mu[hz]), fmt(sk[hz][0], 2),
                             pm(mae["measured_persistence"][hz])])
            js.setdefault("forecast", {}).setdefault(cfg, {})[sub] = {"mae": mae, "linf": linf, "max_under_hold": mu,
                                                                       "skill": sk, "n": n, "share": sh}
        out += [f"### {title} (seeds 0-2 mean ± std; MAE / L∞ in K; e = prediction − measured)", "",
                markdown_table(["subset", "horizon", "n", "share", "MAE hold", "MAE persist.", "MAE nowcast",
                                "MAE gap", "L∞ hold", "L∞ persist.", "max under hold", "skill (MAE)", "Δpm measured (MAE)"],
                               rows), ""]
    # coolant tolerance + correction ablation
    rows = []
    for cfg, lab in (("oracle", "frozen (once at t)"), ("oracle-refresh30s", "re-frozen every 30 s (chained sub-holds)"),
                     ("oracle-current", "current (c̄ held)"), ("oracle-none", "none"),
                     ("oracle-cool1", "frozen, held incl. |ΔT_c| < 1 K")):
        if cfg not in f["configs"]:
            continue
        for sub in ("held", "all"):
            mae = agg(cfg, sub, "hold", "mae")
            linf = agg(cfg, sub, "hold", "linf")
            sk, sh = skill(cfg, sub), share(cfg, sub)
            rows.append([lab, sub] + [f"{pm(mae[h])} / {pm(linf[h])} ({fmt(sk[h][0], 2)}; {fmt(sh[h], 2)})"
                                      for h in ("60", "240", "600", "1800")])
    out += ["### F3. Correction mode during the hold and the coolant-tolerance variant (oracle): MAE / L∞ of the hold "
            "forecast [K] (skill vs persistence; share of origins)", "",
            markdown_table(["corrections", "subset", "+30 s", "+2 min", "+5 min", "+15 min"], rows), ""]
    # headroom
    rows = []
    for cfg in ("oracle", "cold"):
        seeds = f["configs"][cfg]["seeds"]
        s_keys = sorted(seeds)
        for i, e0 in enumerate(next(iter(seeds.values()))["headroom"]["entries"]):
            es = [seeds[s]["headroom"]["entries"][i] for s in s_keys]
            tp = sum(e["exceedance"]["tp"] for e in es)
            fp = sum(e["exceedance"]["fp"] for e in es)
            fn = sum(e["exceedance"]["fn"] for e in es)
            tn = sum(e["exceedance"]["tn"] for e in es)
            idm = max(e["identity_max_abs_err_k"] for e in es)
            rows.append([cfg, fmt(e0["t_lim"], 0), HL[str(float(e0["horizon_s"]))], f"{idm:.1e}",
                         fmt(float(np.mean([e["share_feasible"] for e in es])), 3),
                         f"{tp}/{fp}/{fn}/{tn}", fmt(tp / (tp + fp), 2) if tp + fp else "-",
                         fmt(tp / (tp + fn), 2) if tp + fn else "-"])
            js.setdefault("headroom", {}).setdefault(cfg, []).append(
                {"t_lim": e0["t_lim"], "horizon_s": e0["horizon_s"], "identity_max": idm, "tp": tp, "fp": fp, "fn": fn,
                 "tn": tn, "closed_form_share_feasible": [e["share_feasible"] for e in es]})
    out += ["### F4a. Exceedance warning ŷ_hold(t+N) > T_lim vs measured pm(t+N) > T_lim (TP/FP/FN/TN summed over "
            "seeds 0-2) and the plan's copper-channel closed form (identity |ŷ_hold(P_1 ρ²) − T_lim| max over origins; "
            "feasible = G_1(N) > 0 and P_1,allowed ≥ 0 -- 0 because G_1(N) < 0 for every seed, see F4c)", "",
            markdown_table(["init", "T_lim [°C]", "horizon", "closed-form identity max err [K]", "closed form feasible",
                            "TP/FP/FN/TN", "precision", "recall"], rows), ""]
    hc = f.get("headroom_current")
    if hc:
        rows = []
        for init in ("oracle", "cold"):
            per = {s: d[init]["summary"] for s, d in hc["seeds"].items()}
            s0 = per[sorted(per)[0]]
            for i, e0 in enumerate(s0):
                es = [per[s][i] for s in sorted(per)]
                mean = lambda k: fmt(float(np.mean([e[k] for e in es])), 3)  # noqa: E731
                q, im = e0["rho_q"], e0["i_margin_q"]
                rows.append([init, fmt(e0["t_lim"], 0), HL[str(float(e0["horizon_s"]))], str(e0["n_current"]),
                             mean("share_infeasible"), mean("share_capped"), mean("share_derate"),
                             f"{fmt(q['p05'], 2)} / {fmt(q['p50'], 2)} / {fmt(q['p95'], 2)}",
                             f"{fmt(im['p05'], 0)} / {fmt(im['p50'], 0)} / {fmt(im['p95'], 0)}",
                             mean("share_nonmonotone"),
                             f"{max([e['identity_resid_max_k'] for e in es if e['identity_resid_max_k'] is not None] or [float('nan')]):.1e}",
                             mean("derate_equals_warning")])
                js.setdefault("headroom_current", {}).setdefault(init, []).append(
                    {"t_lim": e0["t_lim"], "horizon_s": e0["horizon_s"], **{k: [e[k] for e in es] for k in (
                        "share_infeasible", "share_capped", "share_derate", "share_nonmonotone", "identity_resid_max_k")},
                     "rho_q_seed0": q, "i_margin_q_seed0": im})
        out += ["### F4b. Current-scaling headroom (step-5b replacement): ρ* = largest scale of the present currents "
                "(voltages held) with ŷ_hold(t+N) ≤ T_lim, bisection on the full model in [0, 2]; origins with "
                "i_s ≥ 5 A (cold: after the 20-min burn-in); shares = mean over seeds 0-2, quantiles of seed 0", "",
                markdown_table(["init", "T_lim [°C]", "horizon", "origins", "infeasible (ρ=0 exceeds)", "capped (ρ=2 ok)",
                                "derate (ρ*<1)", "ρ* p05 / p50 / p95", "i_allowed − i_actual p05 / p50 / p95 [A]",
                                "non-monotone ŷ(ρ)", "identity max [K]", "derate ⇔ warning"], rows), ""]
        rows = []
        for s, d in sorted(hc["seeds"].items()):
            g = d["copper_gains"]
            rows.append([s, " / ".join(fmt(g["G_nominal"][n][0], 2) for n in ("60", "240", "600", "1800")),
                         fmt(g["dc_gain"][0], 2), " / ".join(fmt(sum(g["G_nominal"][n][1:]), 1) for n in ("60", "240", "600", "1800")),
                         " ".join(fmt(x, 2) for x in g["R_pm_copper_per_pole"])])
        out += ["### F4c. Why the closed form fails: pm step gains of the anchored copper channel G_1(N) = Σ_k R_pm,k,1 "
                "(1 − a_k^N) at the nominal poles [K per unit P_1] vs the learned channels", "",
                markdown_table(["seed", "G_1 at 30 s / 2 / 5 / 15 min", "G_1 DC", "Σ_{j≥2} G_j at 30 s / 2 / 5 / 15 min",
                                "R_pm,k,1 per pole (fast → slow)"], rows), ""]
    # scenario
    rows = []
    for s, d in sorted(f["scenario"].items()):
        p = d["pooled"]
        for k, lab in (("hold_end", "end of 5-min hold"), ("scenario_end", "end of 10-min idle")):
            x = p[k]
            rows.append([s, lab, str(p["n_origins"]), f"{fmt(x['cf_vs_rollout_mae'], 3)} / {fmt(x['cf_vs_rollout_p95'], 2)} / "
                         f"{fmt(x['cf_vs_rollout_max'], 2)}", fmt(x["cf_vs_rollout_bias"], 3),
                         f"{fmt(x['refresh30s_vs_rollout_mae'], 4)} / {fmt(x['refresh30s_vs_rollout_max'], 3)}"])
        js.setdefault("scenario", {})[s] = p
    out += ["### F5. What-if scenario family 'hold the present load 5 min, then idle 10 min' (oracle init, every 30 s): "
            "chained closed form vs the exact step roll-out of the same inputs [K]", "",
            markdown_table(["seed", "read-out", "origins", "closed form MAE / p95 / max", "bias",
                            "re-frozen every 30 s: MAE / max"], rows), ""]
    rows = []
    for s, d in sorted(f["scenario"].items()):
        p = d["pooled"]
        b = p["benefit_hold15_minus_scenario_k"]
        rows.append([s, fmt(b["p50"], 2), fmt(b["p95"], 2), fmt(b["max"], 2), str(p["n_match"])])
    out += ["Derating value of the scenario: ŷ(t+15 min | hold 15 min) − ŷ(t+15 min | hold 5 min + idle 10 min) [K]; "
            "origins whose log followed the scenario:", "",
            markdown_table(["seed", "p50", "p95", "max", "matched origins"], rows), ""]
    rows = []
    for s, d in sorted(f["scenario"].items()):
        for m in d["pooled"]["matched"]:
            pid = next((p for p, v in d["per_profile"].items() if v.get("n") == m["n"] and v.get("hold_end") == m["hold_end"]), "?")
            for k, lab in (("hold_end", "+5 min (end of hold)"), ("scenario_end", "+15 min (end of idle)")):
                x = m[k].get("matched_vs_measured")
                if x:
                    rows.append([s, pid, lab, str(m[k]["n_match"]), f"{fmt(x['mae_closed_form'], 2)} / {fmt(x['max_closed_form'], 2)}",
                                 f"{fmt(x['mae_rollout'], 2)} / {fmt(x['max_rollout'], 2)}"])
    if rows:
        out += ["Origins whose log followed the scenario (load held 5 min, then |n| < 100 rpm and i_s < 10 A for 10 min): "
                "error vs measured pm, MAE / max [K]", "",
                markdown_table(["seed", "profile", "read-out", "origins", "closed form (frozen)", "step roll-out"], rows), ""]
    return out, js


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--q", default=str(REPO_ROOT / "reports" / "step5b_q.json"))
    ap.add_argument("--f", default=str(REPO_ROOT / "reports" / "step5b_f.json"))
    ap.add_argument("--out", default=str(REPO_ROOT / "reports" / "step5b_tables.md"))
    args = ap.parse_args(argv)
    lines = ["# Step 5b tables: versions Q (calibrated upper bound) and F (forecasts, headroom), fold C", "",
             "Generated by `python -I scripts/05_collect_results.py` from `reports/step5b_q.json` and "
             "`reports/step5b_f.json`. Model: sfan_v3d (deployed seeds 0-2; CV fold models seed 0). Temperatures in "
             "degC, errors in K.", ""]
    js: dict[str, Any] = {}
    if Path(args.q).exists():
        lq, jq = q_tables(json.loads(Path(args.q).read_text()))
        lines += ["## Version Q", ""] + lq
        js["q"] = jq
    if Path(args.f).exists():
        lf, jf = f_tables(json.loads(Path(args.f).read_text()))
        lines += ["## Version F", ""] + lf
        js["f"] = jf
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(json.dumps(js, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
