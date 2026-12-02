"""Step 5b, version Q: cross-conformal calibration of the upper bound on fold C and its evaluation on test G
(§5 V3, §19, §23; recipe of ``reports/step5a_eval_infra.md`` §8).

    python -I scripts/05_version_q.py                    # -> reports/step5b_q.json, figures/step5b/q_*.png

Inputs (``reports/runs/``; ``scripts/05_run_matrix.sh`` + ``scripts/05_margin_head.py``):

* CV fold models ``sfan__v3d-cv<g>-<head>__C__oracle__dg-slew1__s0`` (g = 0..4: sfan_v3d base trained on the fold-C
  pool minus CV group g, margin head on the frozen base): out-of-fold (split ``cal``) and test-G predictions.
* Deployed models ``sfan__v3-dense-<head>__C__oracle__dg-slew1__s<seed>`` (seeds 0-2): test G, restart probe.

Per head (``q95`` = V3 pinball; ``v2asym`` = V2 asymmetric term, ablation), init protocol (oracle = lsq, no burn-in;
cold, 20-min burn-in) and score mode (``max``; ``quantile`` q = 0.99): OOF profile scores, pooled cross-conformal
offsets at alpha = 0.10 / 0.05 with per-group / leave-one-group-out sensitivity, test-G metrics of the raw bound,
the pooled-offset bound, the CV+ bound (5 fold models) and the margin-free fallback (y+raw = y_hat), per start class,
and the restart-probe coverage. Conformal run folders ``reports/runs/conformal__<head>__C__<init>__<mode>__s<seed>``.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from thermal.data.load import COLUMNS, REPO_ROOT, load_profiles
from thermal.eval.conformal import (
    UpperProfile, aggregate_upper, cross_conformal_offset, cv_plus_upper, evaluate_upper, profile_score, score_mask,
    upper_metrics, write_conformal_run,
)
from thermal.eval.metrics import start_class
from thermal.train.logging import RunDir, _jsonable, run_complete

FOLD = "C"
SEEDS = (0, 1, 2)
HEADS = ("q95", "v2asym")
INITS = {"oracle": 0.0, "cold": 1200.0}            # tag -> burn-in of the score mask (s)
#: Extra score protocols (name -> (init tag of the predictions, burn-in s)): oracle scores without the first 60 s
#: (the margin low-pass starts at 0 and the lsq init leaves start transients; a labelled sensitivity, not the headline).
EXTRA_PROTOCOLS = {"oracle-settle60": ("oracle", 60.0)}


def protocols() -> dict[str, tuple[str, float]]:
    return {**{n: (n, b) for n, b in INITS.items()}, **EXTRA_PROTOCOLS}
MODES = (("max", 0.99), ("quantile", 0.99))
ALPHAS = (0.10, 0.05)
TS = 0.5
_COL = {c: i for i, c in enumerate(COLUMNS)}


def cv_run(g: int, head: str) -> str:
    return f"sfan__v3d-cv{g}-{head}__{FOLD}__oracle__dg-slew1__s0"


def deployed_run(seed: int, head: str) -> str:
    return f"sfan__v3-dense-{head}__{FOLD}__oracle__dg-slew1__s{seed}"


def load_upper(run_dir: Path) -> dict[str, dict[str, dict[int, dict[str, np.ndarray]]]]:
    """{tag: {split: {pid: {y, yhat, margin, yplus}}}} from ``upper_preds.npz`` (restart items: tag 'restart', split
    '<pid>_t<t0>' with pid key 0)."""
    out: dict = {}
    with np.load(run_dir / "upper_preds.npz") as z:
        for key in z.files:
            parts = key.split("/")
            if parts[0] == "restart":
                out.setdefault("restart", {}).setdefault(parts[1], {}).setdefault(0, {})[parts[2]] = z[key]
            else:
                tag, split, p, k = parts
                out.setdefault(tag, {}).setdefault(split, {}).setdefault(int(p[1:]), {})[k] = z[key]
    return out


def start_classes() -> dict[int, str]:
    prof = load_profiles()
    return {int(p): start_class(float(a[0, _COL["pm"]]), float(a[0, _COL["coolant"]]), float(a[0, _COL["ambient"]]))
            for p, a in prof.items()}


def pooled_over_seeds(per_seed: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """Mean / std over seeds of the pooled upper-bound metrics + totals (profiles violated over seeds)."""
    keys = ("coverage", "share_profiles_violated", "violation_duration_s", "n_violation_episodes", "max_violation_k",
            "mean_margin_k", "mean_excess_k")
    out: dict[str, Any] = {}
    for k in keys:
        v = np.array([float(a["pooled"][k]) for a in per_seed.values()])
        out[k] = {"mean": float(v.mean()), "std": float(v.std()), "values": v.tolist()}
    out["n_profiles_violated_total"] = int(sum(a["pooled"]["n_profiles_violated"] for a in per_seed.values()))
    out["n_profile_evaluations"] = int(sum(a["n_profiles"] for a in per_seed.values()))
    out["min_profile_coverage"] = float(min(a["metrics"]["coverage"]["min"] for a in per_seed.values()))
    out["longest_violation_s"] = float(max(a["metrics"]["longest_violation_s"]["max"] for a in per_seed.values()))
    return out


def analyse_head(head: str, runs_root: Path, sc: Mapping[int, str], cv_groups, seeds=SEEDS,
                 write_runs: bool = True) -> dict[str, Any]:
    """Every version-Q number of one head (module docstring)."""
    cv = {g: load_upper(runs_root / cv_run(g, head)) for g in range(len(cv_groups))}
    dep = {s: load_upper(runs_root / deployed_run(s, head)) for s in seeds
           if run_complete(runs_root / deployed_run(s, head), warn=True)}
    if not dep:
        raise FileNotFoundError(f"no deployed {head} run")
    res: dict[str, Any] = {"cv_runs": [cv_run(g, head) for g in cv], "deployed_runs": [deployed_run(s, head) for s in dep],
                           "inits": {}}
    for name, (tag, burn) in protocols().items():
        oof = {}
        for g, d in cv.items():
            for pid, a in d[tag]["cal"].items():
                if pid not in cv_groups[g]:
                    raise RuntimeError(f"profile {pid} evaluated as 'cal' by fold model {g} but not in its group")
                oof[pid] = a
        masks = {pid: score_mask(a["y"], TS, burn) for pid, a in oof.items()}
        test_pids = sorted(next(iter(dep.values()))[tag]["test"])
        r_tag: dict[str, Any] = {"n_oof": len(oof), "modes": {}}
        for mode, q in MODES:
            scores = {p: profile_score(a["y"], a["yplus"], masks[p], mode, q) for p, a in oof.items()}
            scores_free = {p: profile_score(a["y"], a["yhat"], masks[p], mode, q) for p, a in oof.items()}
            r_mode: dict[str, Any] = {"alphas": {}}
            for alpha in ALPHAS:
                off = cross_conformal_offset(scores, cv_groups, alpha, mode=mode)
                off_free = cross_conformal_offset(scores_free, cv_groups, alpha, mode=mode)
                r_a: dict[str, Any] = {"offset": off.to_dict(), "offset_free": off_free.to_dict(), "seeds": {}}
                per_seed_raw, per_seed_cal, per_seed_free_raw, per_seed_free_cal = {}, {}, {}, {}
                for s, d in dep.items():
                    profs = [UpperProfile(p, d[tag]["test"][p]["y"], d[tag]["test"][p]["yhat"], d[tag]["test"][p]["yplus"],
                                          score_mask(d[tag]["test"][p]["y"], TS, burn), "test", sc[p]) for p in test_pids]
                    rows, summ = evaluate_upper(profs, off.c_conf, TS)
                    free = [UpperProfile(p.pid, p.y, p.yhat, p.yhat, p.mask, "test", p.start_class) for p in profs]
                    rows_f, summ_f = evaluate_upper(free, off_free.c_conf, TS)
                    for r in rows_f:
                        r["variant"] = "free_" + r["variant"]
                    r_a["seeds"][s] = {"rows": rows + rows_f, "summary": {**summ, **{"free_" + k: v for k, v in summ_f.items()}}}
                    per_seed_raw[s], per_seed_cal[s] = summ["raw"]["test"], summ["calibrated"]["test"]
                    per_seed_free_raw[s], per_seed_free_cal[s] = summ_f["raw"]["test"], summ_f["calibrated"]["test"]
                    if write_runs and mode == "max":
                        rname = f"conformal__{head}__{FOLD}__{name}__a{int(round(alpha * 100)):02d}__s{s}"
                        write_conformal_run(RunDir(rname, runs_root), off, rows + rows_f,
                                            {"raw": summ["raw"], "calibrated": summ["calibrated"],
                                             "free_raw": summ_f["raw"], "free_calibrated": summ_f["calibrated"]},
                                            {"head": head, "init": tag, "protocol": name, "alpha": alpha, "mode": mode, "seed": s,
                                             "deployed_run": deployed_run(s, head), "cv_runs": res["cv_runs"],
                                             "burn_in_s": burn})
                # CV+ (the 5 fold models on each test profile); margin metric relative to the deployed seed-0 y_hat
                ref = dep[min(dep)]
                cv_rows, cv_rows_f = [], []
                for p in test_pids:
                    y = ref[tag]["test"][p]["y"]
                    m = score_mask(y, TS, burn)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        up = cv_plus_upper({g: cv[g][tag]["test"][p]["yplus"] for g in cv}, scores, cv_groups, alpha)
                        upf = cv_plus_upper({g: cv[g][tag]["test"][p]["yhat"] for g in cv}, scores_free, cv_groups, alpha)
                    cv_rows.append({"variant": "cv_plus", "split": "test", "profile_id": p, "start_class": sc[p],
                                    **upper_metrics(y, up, ref[tag]["test"][p]["yhat"], m, TS)})
                    cv_rows_f.append({"variant": "free_cv_plus", "split": "test", "profile_id": p, "start_class": sc[p],
                                      **upper_metrics(y, upf, ref[tag]["test"][p]["yhat"], m, TS)})
                    r_a.setdefault("cv_plus_offset_equiv", {})[p] = float(np.mean(up - ref[tag]["test"][p]["yplus"]))
                r_a["cv_plus"] = {"rows": cv_rows, "summary": aggregate_upper(cv_rows)}
                r_a["free_cv_plus"] = {"rows": cv_rows_f, "summary": aggregate_upper(cv_rows_f)}
                r_a["over_seeds"] = {"raw": pooled_over_seeds(per_seed_raw), "calibrated": pooled_over_seeds(per_seed_cal),
                                     "free_raw": pooled_over_seeds(per_seed_free_raw),
                                     "free_calibrated": pooled_over_seeds(per_seed_free_cal)}
                # restart probe (cold re-starts inside 58 / 71, non-test): cold offset, burn-in mask
                if name == "cold":
                    rr = []
                    for s, d in dep.items():
                        for key, a in sorted(d.get("restart", {}).items()):
                            a = a[0]
                            m = score_mask(a["y"], TS, burn)
                            for variant, yp in (("raw", a["yplus"]), ("calibrated", a["yplus"] + off.c_conf),
                                                ("free_calibrated", a["yhat"] + off_free.c_conf)):
                                rr.append({"seed": s, "item": key, "variant": variant, **upper_metrics(a["y"], yp, a["yhat"], m, TS)})
                    r_a["restart"] = {"rows": rr, "summary": {v: aggregate_upper([r for r in rr if r["variant"] == v], by_class=False)
                                                               for v in ("raw", "calibrated", "free_calibrated") if rr}}
                r_mode["alphas"][f"{alpha:.2f}"] = r_a
            r_mode["scores"] = {str(p): s for p, s in scores.items()}
            r_mode["scores_free"] = {str(p): s for p, s in scores_free.items()}
            r_mode["score_argmax_t_s"] = {str(p): (float(np.argmax(np.where(masks[p], oof[p]["y"] - oof[p]["yplus"], -np.inf)) * TS)
                                                   if masks[p].any() else None) for p in oof} if mode == "max" else None
            r_tag["modes"][mode] = r_mode
        r_tag["oof_mean_margin_k"] = float(np.mean(np.concatenate([(a["yplus"] - a["yhat"])[masks[p]] for p, a in oof.items()])))
        r_tag["oof_pinball_coverage"] = float(np.mean(np.concatenate([(a["y"] <= a["yplus"])[masks[p]] for p, a in oof.items()])))
        res["inits"][name] = r_tag
    return res


def figures(res: Mapping[str, Any], runs_root: Path, out_dir: Path, head: str = "q95") -> list[str]:
    """Coverage per test profile and the violation episodes on the worst test profile (headline: alpha 0.10, max)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    r = res[head]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    variants = (("raw", "raw y+", "#9aa5b1"), ("calibrated", "pooled offset", "#1f6fb2"), ("cv_plus", "CV+", "#d9822b"),
                ("free_calibrated", "margin-free + offset", "#6a9f58"))
    for ax, tag in zip(axes, ("oracle", "cold")):
        ra = r["inits"][tag]["modes"]["max"]["alphas"]["0.10"]
        pids = sorted({int(x["profile_id"]) for x in ra["cv_plus"]["rows"]})
        w = 0.2
        for i, (v, lab, col) in enumerate(variants):
            if v == "cv_plus":
                vals = {int(x["profile_id"]): [x["coverage"]] for x in ra["cv_plus"]["rows"]}
            else:
                vals = {p: [x["coverage"] for s in ra["seeds"] for x in ra["seeds"][s]["rows"]
                            if x["variant"] == v and int(x["profile_id"]) == p] for p in pids}
            xs = np.arange(len(pids)) + (i - 1.5) * w
            ax.bar(xs, [100 * np.mean(vals[p]) for p in pids], w, color=col, label=lab)
            for x, p in zip(xs, pids):
                ax.plot([x] * len(vals[p]), [100 * c for c in vals[p]], "k.", ms=3)
        ax.set_xticks(np.arange(len(pids)))
        ax.set_xticklabels([str(p) for p in pids])
        ax.set_ylim(80, 100.5)
        ax.set_title(f"{tag} init: per-sample coverage of y+ (alpha 0.10, max score)")
        ax.set_xlabel("test profile")
        ax.set_ylabel("coverage [%]")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    f = out_dir / "q_coverage_per_profile.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(str(f))

    # worst test profile (cold, seed 0): largest calibrated max violation, else the closest call
    tag = "cold"
    ra = r["inits"][tag]["modes"]["max"]["alphas"]["0.10"]
    s0 = sorted(ra["seeds"])[0]
    rows = [x for x in ra["seeds"][s0]["rows"] if x["variant"] == "calibrated"]
    worst = max(rows, key=lambda x: x["score_max"])
    pid = int(worst["profile_id"])
    d = load_upper(runs_root / deployed_run(int(s0), head))[tag]["test"][pid]
    c = ra["offset"]["c_conf"]
    cvp_rows = {int(x["profile_id"]): x for x in ra["cv_plus"]["rows"]}
    t = np.arange(len(d["y"])) * TS / 3600.0
    yplus = d["yplus"] + c
    m = score_mask(d["y"], TS, INITS[tag])
    viol = (d["y"] > yplus) & m
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax[0].plot(t, d["y"], "k", lw=1, label="measured pm")
    ax[0].plot(t, d["yhat"], color="#1f6fb2", lw=1, label="y_hat (nowcast)")
    ax[0].plot(t, d["yplus"], color="#9aa5b1", lw=1, label="raw y+")
    ax[0].plot(t, yplus, color="#c23b22", lw=1, label=f"y+ calibrated (c = {c:.2f} K)")
    ax[0].fill_between(t, d["y"].min(), d["y"].max(), where=viol, color="#c23b22", alpha=0.15, label="violation")
    ax[0].axvspan(0, INITS[tag] / 3600.0, color="0.85", alpha=0.6, label="burn-in (not scored)")
    ax[0].set_ylabel("degC")
    ax[0].legend(fontsize=8, ncol=3)
    ax[0].set_title(f"profile {pid}, {tag} init, deployed seed {s0}: {int(worst['n_violation_episodes'])} violation "
                    f"episodes, max violation {worst['max_violation_k']:.2f} K (CV+: "
                    f"{int(cvp_rows[pid]['n_violation_episodes'])} episodes)")
    ax[1].plot(t, yplus - d["y"], color="#c23b22", lw=0.8, label="y+ - y")
    ax[1].plot(t, d["yhat"] - d["y"], color="#1f6fb2", lw=0.8, label="y_hat - y")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_ylabel("K")
    ax[1].set_xlabel("time [h]")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    f = out_dir / "q_worst_profile_episodes.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(str(f))
    return files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=str(REPO_ROOT / "reports" / "runs"))
    ap.add_argument("--out", default=str(REPO_ROOT / "reports" / "step5b_q.json"))
    ap.add_argument("--fig-dir", default=str(REPO_ROOT / "reports" / "figures" / "step5b"))
    ap.add_argument("--heads", default=",".join(HEADS))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    from thermal.train.sfan_runner import cv_groups_of

    runs_root = Path(args.runs_root)
    groups = cv_groups_of(FOLD)
    sc = start_classes()
    res: dict[str, Any] = {"fold": FOLD, "cv_groups": groups, "alphas": list(ALPHAS), "inits": INITS,
                           "extra_protocols": EXTRA_PROTOCOLS}
    for head in [h for h in args.heads.split(",") if h]:
        seeds = SEEDS if head == "q95" else (0,)
        res[head] = analyse_head(head, runs_root, sc, groups, seeds)
        h = res[head]["inits"]
        for tag in INITS:
            o = h[tag]["modes"]["max"]["alphas"]["0.10"]
            print(f"[{head} {tag}] c(0.10) = {o['offset']['c_conf']:.2f} K (n {o['offset']['n']}, k {o['offset']['k']}); "
                  f"calibrated coverage {o['over_seeds']['calibrated']['coverage']['mean']:.4f}, profiles violated "
                  f"{o['over_seeds']['calibrated']['n_profiles_violated_total']}/"
                  f"{o['over_seeds']['calibrated']['n_profile_evaluations']}; CV+ violated "
                  f"{o['cv_plus']['summary']['pooled']['n_profiles_violated']}/{o['cv_plus']['summary']['n_profiles']}",
                  flush=True)
    if not args.no_figures and "q95" in res:
        res["figures"] = figures(res, runs_root, Path(args.fig_dir))
    Path(args.out).write_text(json.dumps(_jsonable(res), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
