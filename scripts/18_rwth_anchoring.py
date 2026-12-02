"""Step 18: SFAN on the RWTH cycles, level anchoring -- the development read and the one-time test read.

    python -I scripts/18_rwth_anchoring.py dev  [--runs-root DIR] [--out reports/step18_rwth_anchoring_dev]
    python -I scripts/18_rwth_anchoring.py test --arm VARIANT [--arm VARIANT] [--runs-root DIR] [--out reports/step18_rwth_anchoring]

``dev`` reads the cv0-cv4 runs of the three arms (v3d-rwth-A2, v3d-rwth-S3, v3d-rwth-S1S3) and of their
class bases (v3d-rwth-A, v3d-rwth-S1) under the lsq ('oracle' folder) and cold inits: rotor pooled MSE / MAE / L-inf and
the stator MAE over the test cycles of each cv fold (seed mean ± sd, ddof 0, over the 15 fold x seed runs), the rotor
bias per coolant setpoint, the fold-paper validation cycle 25 (rotor MAE / L-inf / bias, stator bias) and the learned
constants (T_a, G at phi = 0, |w|, tau); then the selection rule of §38.3 per class. The fold-paper runs' test split is
never loaded by ``dev`` (dropped before any metric is computed).

``test`` is the single test read of the selected arm(s): fold paper, seeds 0-2, lsq and cold -- rotor MAE /
RMSE / L-inf / MSE over 32 + 34 concatenated, the bias per cycle, the stator MAE -- against the arm's SFAN base (same
init), the §37.5 GRU rows (oracle rows against the arm's lsq rows, cold against cold; from reports/step17_transfer_baselines.json)
by the §34 larger-sd rule, and the published TNN-VN mean and grey-box LPTN by the step-12 §0.3 rule. A marker file
(``<out>.read.json``) refuses a second read.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from thermal.data import external                                   # noqa: E402
from thermal.train.transfer import load_run, published_rows, runs_root   # noqa: E402
from thermal.train.transfer_analysis import RWTH_PUB, verdict as pub_verdict   # noqa: E402

ARMS: dict[str, str] = {"v3d-rwth-A2": "v3d-rwth-A", "v3d-rwth-S3": "v3d-rwth-S1", "v3d-rwth-S1S3": "v3d-rwth-S1"}
CLASS: dict[str, str] = {"v3d-rwth-A2": "A", "v3d-rwth-S3": "S", "v3d-rwth-S1S3": "S"}
GRU_TAG: dict[str, str] = {"v3d-rwth-A2": "rwthA", "v3d-rwth-S3": "rwthS1", "v3d-rwth-S1S3": "rwthS1"}
CV_FOLDS = tuple(f"cv{k}" for k in range(5))
INITS = ("oracle", "cold")                      # folder tags: 'oracle' = the lsq t=0 rule of step 12
SEEDS = (0, 1, 2)
GRU_JSON = REPO / "reports" / "step17_transfer_baselines.json"


# ----------------------------------------------------------------------------------------------
# statistics and the §34 rule
# ----------------------------------------------------------------------------------------------
def mean_sd(vals: Sequence[float]) -> dict[str, Any]:
    """Seed mean ± sd (ddof 0) over finite values; a non-finite value makes the row 'failed' (mean NaN)."""
    v = [float(x) for x in vals]
    fin = [x for x in v if math.isfinite(x)]
    if len(fin) != len(v) or not v:
        return {"mean": math.nan, "sd": math.nan, "n": len(v), "n_failed": len(v) - len(fin), "values": v}
    a = np.asarray(fin)
    return {"mean": float(a.mean()), "sd": float(a.std()) if a.size > 1 else 0.0, "n": int(a.size), "n_failed": 0,
            "values": v}


def larger_sd_verdict(arm: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    """§34: better / worse only beyond the larger of the two seed sds; lower error = better."""
    if not (math.isfinite(arm["mean"]) and math.isfinite(base["mean"])):
        return {"class": "n/a", "diff": math.nan, "threshold": math.nan}
    thr = max(arm["sd"], base["sd"])
    d = arm["mean"] - base["mean"]
    cls = "indistinguishable" if abs(d) <= thr else ("better" if d < 0 else "worse")
    return {"class": cls, "diff": d, "threshold": thr}


def select(cv: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    """The selection rule on the cv rows ``cv[variant][init][metric]`` (lsq rows decide).

    (i) stability: every run finite and the arm's cv L-inf not worse than its base's beyond the larger sd;
    (ii) selected when the arm's cv pooled rotor MSE is lower than its base's beyond the larger sd;
    (iii) S arms: the cv stator MAE not worse than the base's beyond the larger sd;
    (iv) two passing S arms: the lower cv MSE is read on test, the other is not; ties -> the base.
    Missing rows -> 'incomplete' (no selection)."""
    out: dict[str, Any] = {"arms": {}, "selected": []}
    for arm, base in ARMS.items():
        a, b = cv.get(arm, {}).get("oracle"), cv.get(base, {}).get("oracle")
        rec: dict[str, Any] = {"base": base, "class": CLASS[arm]}
        if not a or not b or a["mse"]["n"] < 15 or b["mse"]["n"] < 15:
            rec.update(status="incomplete", n_arm=(a or {}).get("mse", {}).get("n", 0), n_base=(b or {}).get("mse", {}).get("n", 0))
            out["arms"][arm] = rec
            continue
        finite = a["mse"]["n_failed"] == 0 and a["linf"]["n_failed"] == 0
        v_linf, v_mse = larger_sd_verdict(a["linf"], b["linf"]), larger_sd_verdict(a["mse"], b["mse"])
        rec.update(finite=finite, linf=v_linf, mse=v_mse)
        gate = finite and v_linf["class"] != "worse"
        ok = gate and v_mse["class"] == "better"
        if CLASS[arm] == "S":
            v_st = larger_sd_verdict(a["stator_mae"], b["stator_mae"])
            rec["stator_mae"] = v_st
            ok = ok and v_st["class"] != "worse"
        rec["status"] = "passes" if ok else ("fails_gate" if not gate else "not_better")
        out["arms"][arm] = rec
    passing = [v for v, r in out["arms"].items() if r.get("status") == "passes"]
    s_pass = [v for v in passing if CLASS[v] == "S"]
    if len(s_pass) > 1:                                    # (iv): the lower cv MSE only
        best = min(s_pass, key=lambda v: cv[v]["oracle"]["mse"]["mean"])
        for v in s_pass:
            if v != best:
                out["arms"][v]["status"] = "passes_not_read (the other S arm has the lower cv MSE)"
        passing = [v for v in passing if CLASS[v] != "S"] + [best]
    out["selected"] = sorted(passing)
    out["null_outcome"] = not passing
    return out


# ----------------------------------------------------------------------------------------------
# runs
# ----------------------------------------------------------------------------------------------
def run_dir(root: Path, variant: str, fold: str, init: str, seed: int) -> Path:
    return root / f"sfan__{variant}__{fold}__{init}__dg-slew2__s{seed}"


def complete(d: Path) -> bool:
    return (d / "metrics.json").exists() and (d / "preds.npz").exists()


def rotor_stator(run: Mapping[str, Any], split: str) -> dict[str, Any] | None:
    pr = published_rows(run, split)
    if not pr:
        return None
    r, s = pr["targets"]["rotor"], pr["targets"]["stator"]
    return {"mse": r["concat"]["mse"], "mae": r["concat"]["mae"], "rmse": r["concat"]["rmse"], "linf": r["concat"]["linf"],
            "bias": r["concat"]["bias"], "stator_mae": s["concat"]["mae"], "stator_bias": s["concat"]["bias"],
            "per_profile": {p: {"bias": m["bias"], "mae": m["mae"], "linf": m["linf"]} for p, m in r["per_profile"].items()},
            "profiles": pr["profiles"], "n_failed_profiles": r["concat"].get("n_failed_profiles", 0)}


def learned_constants(d: Path) -> dict[str, Any]:
    """T_a (A2), tau / G at phi = 0 / |w| (S3) from the run's final weights (model.pt)."""
    import torch
    from thermal.models.sfan import SFANConfig

    ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    sd, cfg = ck["state_dict"], SFANConfig.from_dict(ck["config"])
    out: dict[str, Any] = {}
    if "dyn.t_amb" in sd:
        out["t_amb_c"] = float(sd["dyn.t_amb"])
        out["sigmoid_eta"] = float(torch.sigmoid(sd["dyn.eta"]))
    if "inn.tau_nu" in sd:
        lo, hi = math.log(cfg.innovation_tau_min_s), math.log(cfg.innovation_tau_max_s)
        out["tau_inn_s"] = float(math.exp(lo + (hi - lo) * float(torch.sigmoid(sd["inn.tau_nu"]))))
        out["gain_at_phi0"] = float(cfg.innovation_gain_max * torch.sigmoid(sd["inn.gate.bias"])[0])
        out["gain_w_norm"] = float(sd["inn.gate.weight"].norm())
    return out


def dev_read(root: Path) -> dict[str, Any]:
    meta = {int(k): v for k, v in external.load_meta("rwth")["profiles"].items()}
    variants = list(ARMS) + sorted(set(ARMS.values()))
    cv: dict[str, dict[str, dict[str, Any]]] = {}
    per_run: list[dict[str, Any]] = []
    setpoint: dict[str, dict[str, dict[int, list[float]]]] = {}
    missing: list[str] = []
    for v in variants:
        for init in INITS:
            rows = []
            for fold in CV_FOLDS:
                for seed in SEEDS:
                    d = run_dir(root, v, fold, init, seed)
                    if not complete(d):
                        missing.append(d.name)
                        continue
                    m = rotor_stator(load_run(d), "test")
                    rows.append(m)
                    per_run.append({"variant": v, "init": init, "fold": fold, "seed": seed,
                                    **{k: m[k] for k in ("mse", "mae", "linf", "bias", "stator_mae", "stator_bias")}})
                    for p, pm in m["per_profile"].items():
                        sp = int(meta[int(p)]["setpoint_c"])
                        setpoint.setdefault(v, {}).setdefault(init, {}).setdefault(sp, []).append(pm["bias"])
            if rows:
                cv.setdefault(v, {})[init] = {k: mean_sd([r[k] for r in rows]) for k in
                                              ("mse", "mae", "linf", "bias", "stator_mae", "stator_bias")}
                cv[v][init]["n_failed_profiles"] = int(sum(r["n_failed_profiles"] for r in rows))
    # fold paper: the validation cycle 25 only (the test split is dropped before any metric is computed)
    val25: dict[str, dict[str, dict[str, Any]]] = {}
    consts: dict[str, list[dict[str, Any]]] = {}
    for v in variants:
        for init in INITS:
            rows = []
            for seed in SEEDS:
                d = run_dir(root, v, "paper", init, seed)
                if not complete(d):
                    missing.append(d.name)
                    continue
                run = load_run(d)
                run["preds"].pop("test", None)
                m = rotor_stator(run, "val")
                if m is not None:
                    rows.append(m)
                if init == "oracle" and v in ARMS:
                    consts.setdefault(v, []).append({"seed": seed, **learned_constants(d)})
            if rows:
                val25.setdefault(v, {})[init] = {k: mean_sd([r[k] for r in rows]) for k in ("mae", "linf", "bias", "stator_bias")}
    sp_table = {v: {init: {str(sp): mean_sd(x) for sp, x in sorted(by.items())} for init, by in d.items()}
                for v, d in setpoint.items()}
    sel = select(cv)
    return {"plan": "§38.3 development read", "read_at": datetime.now().astimezone().isoformat(timespec="minutes"),
            "runs_root": str(root), "folds": list(CV_FOLDS), "seeds": list(SEEDS), "arms": ARMS, "cv": cv,
            "setpoint_bias": sp_table, "val25": val25, "learned_constants": consts, "selection": sel,
            "missing_runs": missing, "per_run": per_run}


def fmt(ms: Mapping[str, Any], nd: int = 2) -> str:
    if not math.isfinite(ms["mean"]):
        return f"failed ({ms.get('n_failed', '?')} of {ms['n']})"
    return f"{ms['mean']:.{nd}f} ± {ms['sd']:.{nd}f}"


def dev_markdown(r: Mapping[str, Any]) -> str:
    L = [f"# Step 18 development read (plan §38.3) — {r['read_at']}", "",
         f"Runs root `{r['runs_root']}`; cv folds {', '.join(r['folds'])} × seeds {r['seeds']} (15 runs per row); lsq = the "
         "'oracle' folder of step 12. The fold-paper runs contribute their validation cycle 25 only; their test split was "
         "not loaded.", "", "## cv pool (rotor over the test cycles of each fold; seed mean ± sd, ddof 0)", "",
         "| variant | init | n | pooled MSE [K²] | MAE [K] | L∞ [K] | bias [K] | stator MAE [K] | stator bias [K] |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for v, byinit in r["cv"].items():
        for init, m in byinit.items():
            L.append(f"| {v} | {'lsq' if init == 'oracle' else init} | {m['mse']['n']} | {fmt(m['mse'])} | {fmt(m['mae'])} | "
                     f"{fmt(m['linf'])} | {fmt(m['bias'])} | {fmt(m['stator_mae'])} | {fmt(m['stator_bias'])} |")
    L += ["", "## Rotor bias per coolant setpoint (cv test cycles; mean ± sd over fold × seed × cycle)", "",
          "| variant | init | " + " | ".join(f"{sp} °C" for sp in (20, 25, 30, 35, 40)) + " |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for v, byinit in r["setpoint_bias"].items():
        for init, by in byinit.items():
            L.append(f"| {v} | {'lsq' if init == 'oracle' else init} | " +
                     " | ".join(f"{fmt(by[str(sp)])} (n {by[str(sp)]['n']})" if str(sp) in by else "–" for sp in (20, 25, 30, 35, 40)) + " |")
    L += ["", "## Fold paper, validation cycle 25 (35 °C; the only 35-°C cycle outside the test set)", "",
          "| variant | init | rotor MAE [K] | rotor L∞ [K] | rotor bias [K] | stator bias [K] |", "| --- | --- | --- | --- | --- | --- |"]
    for v, byinit in r["val25"].items():
        for init, m in byinit.items():
            L.append(f"| {v} | {'lsq' if init == 'oracle' else init} | {fmt(m['mae'])} | {fmt(m['linf'])} | {fmt(m['bias'])} | {fmt(m['stator_bias'])} |")
    L += ["", "## Learned constants (fold paper, lsq-trained runs, per seed)", ""]
    for v, rows in r["learned_constants"].items():
        L.append(f"- {v}: " + "; ".join(f"seed {c['seed']}: " + ", ".join(f"{k} {x:.3f}" for k, x in c.items() if k != "seed") for c in rows))
    s = r["selection"]
    L += ["", "## Selection (plan §38.3)", ""]
    for arm, rec in s["arms"].items():
        parts = [f"status **{rec['status']}**", f"base {rec['base']}"]
        for k in ("mse", "linf", "stator_mae"):
            if k in rec and isinstance(rec[k], dict) and "class" in rec[k]:
                parts.append(f"{k}: {rec[k]['class']} (diff {rec[k]['diff']:+.3f}, threshold {rec[k]['threshold']:.3f})")
        if "finite" in rec:
            parts.append(f"finite {rec['finite']}")
        L.append(f"- {arm}: " + "; ".join(parts))
    L.append("")
    L.append("**Null outcome: no test read.**" if s["null_outcome"] else
             f"**Selected for the single test read (§38.4): {', '.join(s['selected'])}.**")
    if r["missing_runs"]:
        L += ["", f"Missing or incomplete runs ({len(r['missing_runs'])}): " + ", ".join(r["missing_runs"][:12]) + (" …" if len(r["missing_runs"]) > 12 else "")]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------
# the test read
# ----------------------------------------------------------------------------------------------
def gru_rows(tag: str) -> dict[str, dict[str, dict[str, Any]]]:
    """{init: {recipe: {metric: mean_sd}}} of the §37.5 GRU rows for 'rwthA' / 'rwthS1' (not re-read: the stored JSON)."""
    d = json.loads(GRU_JSON.read_text(encoding="utf-8"))
    rows = d["datasets"]["rwth"]["classes"]["gru"]["rows"]
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for recipe in ("ref", "hpobest"):
        for init in INITS:
            row = rows[f"{tag}/gru/{recipe}/{init}"]
            t = row["test"]
            def ms(key):
                v = t[key]
                vals = v["values"] if isinstance(v, dict) and "values" in v else v
                return mean_sd(vals)
            out.setdefault(init, {})[recipe] = {"mae": ms("rotor_mae"), "rmse": ms("rotor_rmse"), "linf": ms("rotor_linf"),
                                                "mse": ms("rotor_mse"), "stator_mae": ms("stator_mae"),
                                                "label": row.get("label", f"GRU {recipe}"), "params": row.get("params", {}).get("effective")}
    return out


def test_read(root: Path, arms: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"plan": "§38.4 test read (once)", "read_at": datetime.now().astimezone().isoformat(timespec="minutes"),
                           "runs_root": str(root), "fold": "paper", "seeds": list(SEEDS), "arms": {}}
    for arm in arms:
        base = ARMS[arm]
        rec: dict[str, Any] = {"base": base, "class": CLASS[arm], "rows": {}, "verdicts": {}}
        gru = gru_rows(GRU_TAG[arm])
        for init in INITS:
            for v in (arm, base):
                rows = []
                for seed in SEEDS:
                    d = run_dir(root, v, "paper", init, seed)
                    if not complete(d):
                        raise SystemExit(f"missing run {d}")
                    rows.append(rotor_stator(load_run(d), "test"))
                agg = {k: mean_sd([r[k] for r in rows]) for k in ("mae", "rmse", "linf", "mse", "bias", "stator_mae")}
                agg["bias_32"] = mean_sd([r["per_profile"]["32"]["bias"] for r in rows])
                agg["bias_34"] = mean_sd([r["per_profile"]["34"]["bias"] for r in rows])
                agg["n_failed_profiles"] = int(sum(r["n_failed_profiles"] for r in rows))
                rec["rows"][f"{v}/{init}"] = agg
            a, b = rec["rows"][f"{arm}/{init}"], rec["rows"][f"{base}/{init}"]
            vd: dict[str, Any] = {"vs_base": {k: larger_sd_verdict(a[k], b[k]) for k in ("mae", "rmse", "linf", "mse", "stator_mae")}}
            vd["vs_gru"] = {recipe: {k: larger_sd_verdict(a[k], g[k]) for k in ("mae", "rmse", "linf", "mse")}
                            for recipe, g in gru[init].items()}
            if init == "oracle":                      # the step-12 §0.3 rule against the published numbers (lsq rows)
                vd["vs_published"] = {name: {k: pub_verdict(a[k]["mean"], a[k]["sd"], pub[k]) for k in ("mae", "rmse", "linf")}
                                      for name, pub in RWTH_PUB.items()}
            rec["verdicts"][init] = vd
        rec["gru_rows"] = gru
        out["arms"][arm] = rec
    return out


def test_markdown(r: Mapping[str, Any]) -> str:
    L = [f"# Step 18 test read (plan §38.4; once) — {r['read_at']}", "",
         "Fold paper, test cycles 32 + 34 concatenated, seeds 0–2 (mean ± sd, ddof 0). Verdicts: §34 larger-sd rule against "
         "the SFAN base and the §37.5 GRU rows (oracle rows against the arm's lsq rows, cold against cold); the step-12 §0.3 "
         "rule (beyond our seed sd) against the published numbers. The test cycles were not blind for this step (plan §38, "
         "disclosure): every number below carries fold C's status.", ""]
    for arm, rec in r["arms"].items():
        L += [f"## {arm} (class {rec['class']}, base {rec['base']})", "",
              "| row | init | MAE [K] | RMSE [K] | L∞ [K] | MSE [K²] | bias 32 / 34 [K] | stator MAE [K] |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for key, a in rec["rows"].items():
            v, init = key.split("/")
            L.append(f"| {v} | {'lsq' if init == 'oracle' else init} | {fmt(a['mae'])} | {fmt(a['rmse'])} | {fmt(a['linf'])} | "
                     f"{fmt(a['mse'])} | {a['bias_32']['mean']:+.2f} / {a['bias_34']['mean']:+.2f} | {fmt(a['stator_mae'])} |")
        for init in INITS:
            g = rec["gru_rows"][init]
            for recipe, gg in g.items():
                L.append(f"| GRU {recipe} ({GRU_TAG[arm]}, §37.5) | {'oracle' if init == 'oracle' else 'cold'} | {fmt(gg['mae'])} | "
                         f"{fmt(gg['rmse'])} | {fmt(gg['linf'])} | {fmt(gg['mse'])} | – | {fmt(gg['stator_mae'])} |")
        L.append("")
        for init, vd in rec["verdicts"].items():
            lab = "lsq" if init == "oracle" else "cold"
            L.append(f"- **{lab} vs the SFAN base {rec['base']}:** " + ", ".join(f"{k} {x['class']} ({x['diff']:+.2f}; thr {x['threshold']:.2f})" for k, x in vd["vs_base"].items()))
            for recipe, x in vd["vs_gru"].items():
                L.append(f"- **{lab} vs GRU {recipe} ({'oracle start' if init == 'oracle' else 'cold'}):** " + ", ".join(f"{k} {y['class']} ({y['diff']:+.2f}; thr {y['threshold']:.2f})" for k, y in x.items()))
            if "vs_published" in vd:
                for name, x in vd["vs_published"].items():
                    L.append(f"- **lsq vs {name} (step-12 §0.3 rule):** " + ", ".join(f"{k} {c}" for k, c in x.items()))
        L.append("")
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dev")
    p.add_argument("--runs-root", default=None)
    p.add_argument("--out", default="reports/step18_rwth_anchoring_dev")
    p = sub.add_parser("test")
    p.add_argument("--arm", action="append", required=True, choices=sorted(ARMS))
    p.add_argument("--runs-root", default=None)
    p.add_argument("--out", default="reports/step18_rwth_anchoring")
    a = ap.parse_args(argv)
    root = runs_root("rwth", a.runs_root)
    out = Path(a.out) if Path(a.out).is_absolute() else REPO / a.out
    if a.cmd == "dev":
        r = dev_read(root)
        out.with_suffix(".json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        md = dev_markdown(r)
        out.with_suffix(".md").write_text(md, encoding="utf-8")
        print(md)
        return 0
    marker = out.with_suffix(".read.json")
    if marker.exists():
        raise SystemExit(f"the test read was already made ({marker}); plan §38.4: once per selected arm")
    r = test_read(root, a.arm)
    marker.write_text(json.dumps({"read_at": r["read_at"], "arms": list(a.arm)}, indent=1), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    md = test_markdown(r)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
