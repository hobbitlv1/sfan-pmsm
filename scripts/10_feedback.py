"""Step 10: version A-fb -- temperature-dependent losses on sfan_v3d, fold C pilot (seed 0).

    python -I scripts/10_feedback.py train --arm fb-copper --seed 0 --threads 4     # one run (run folders, step-1 layout)
    python -I scripts/10_feedback.py train --arm rpos --print-name                   # primary run folder name only
    python -I scripts/10_feedback.py diagnose --arm fb-copper --seed 0              # -> <primary run>/feedback_diag.json
    python -I scripts/10_feedback.py collect --seeds 0                              # -> reports/step10_tables.json (+ .md)

Arms (``thermal.train.sfan_runner.STEP10_VARIANTS``; base = the step-3 ``v3-dense`` runs, not re-run):

    rpos       v3d + non-negative copper residues (configs/model/sfan_v3d_rpos.yaml)            variant v3d-rpos
    fb-copper  rpos + copper temperature coefficient on the fed-back T^_sw (sfan_v3d_fb_copper)   variant v3d-fb-copper
    fb-all     fb-copper + delayed T^_sw, T^_pm as loss-net inputs (sfan_v3d_fb_all)              variant v3d-fb-all

``diagnose`` (any arm, also ``base``): learned constants (DC gains per channel, alpha, feedback weights), the {58, 71}
selection rule and the restart probe (cold re-starts at 30/60/90/120 min inside 58 / 71), the two-init convergence test
(sequential step loop from the lsq and cold states on test profiles 20 and 53); feedback arms in addition: the step-loop
match over every fold-C test profile under both inits (step loop with true self-feedback vs the final training pass =
3 fixed-point passes from the teacher signal, and vs the converged closed-loop scan), the empirical loop gain over the
62 training and 7 evaluation profiles, and the closed-loop test metrics of the teacher-forced phase-1 model.

``collect``: the pre-registered metrics of ``reports/step10_feedback_pilot.md`` §0 from every arm's ``preds.npz`` (oracle
= rule lsq, and cold), paired differences arm − base per seed, the base seed-to-seed std (seeds 0-2), the profile-20
event, timing, and the diagnostics -> ``reports/step10_tables.json`` and ``reports/step10_tables.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from thermal.data.load import REPO_ROOT
from thermal.train.logging import run_failed

# a non-UTF-8 console (cp1252 on Windows; -I ignores PYTHONUTF8) must not kill a run: characters the console cannot
# encode are printed as '?' (reports and logs written to files keep theirs)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

ARMS: dict[str, str] = {"base": "v3-dense", "rpos": "v3d-rpos", "fb-copper": "v3d-fb-copper",
                        "fb-copper-fixed": "v3d-fb-copper-fixed", "fb-all": "v3d-fb-all"}
RUNS = REPO_ROOT / "reports" / "runs"
SOURCES = ("src/thermal/models/sfan.py", "src/thermal/models/scan.py", "src/thermal/train/sfan_runner.py",
           "src/thermal/train/loop.py", "src/thermal/losses/composite.py")
TEST_IDS = (16, 20, 48, 53, 60)
INITS = (("oracle", "oracle-lsq"), ("cold", "cold"))
TS = 0.5
PEAK_WIN = int(600 / TS)            # +-10 min around argmax y
BURN = int(1200 / TS)
P20 = 20
EVENT_SW_BEFORE, EVENT_SW_AFTER = int(1200 / TS), int(300 / TS)     # sw local max in [t* - 20 min, t* + 5 min]
EVENT_COOL = int(1800 / TS)                                          # cool-down window [t*, t* + 30 min]
TWO_INIT_IDS = (20, 53)


def provenance() -> str:
    """sha1 of the sources that define a run (they may be edited concurrently while the job runs)."""
    lines = []
    for f in SOURCES:
        h = hashlib.sha1((REPO_ROOT / f).read_bytes()).hexdigest()
        lines.append(f"# {h}  {f}")
    return "\n".join(lines)


def spec_of(arm: str, seed: int, threads: int | None = None, **kw):
    from thermal.train.sfan_runner import RunSpec

    ov = dict(kw)
    ov["seed"] = seed
    if threads is not None:
        ov["threads"] = threads
    return RunSpec.from_variant(ARMS[arm], **ov)


def run_dir(arm: str, seed: int, tag: str = "oracle") -> Path:
    return RUNS / f"sfan__{ARMS[arm]}__C__{tag}__dg-slew1__s{seed}"


def jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else (None if math.isnan(v) else ("inf" if v > 0 else "-inf"))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ----------------------------------------------------------------------------------------------
# train
# ----------------------------------------------------------------------------------------------
def cmd_train(args: argparse.Namespace) -> int:
    from thermal.train.sfan_runner import run_sfan

    spec = spec_of(args.arm, args.seed, args.threads, device=args.device)
    if args.print_name:
        print(spec.primary_name)
        return 0
    print(f"# step 10 train {args.arm} seed {args.seed} threads {spec.threads} device {spec.device} pid {os.getpid()}")
    print(provenance(), flush=True)
    res = run_sfan(spec, RUNS)
    print("done", res["_done"], flush=True)
    return 0


# ----------------------------------------------------------------------------------------------
# diagnose
# ----------------------------------------------------------------------------------------------
def load_model(path: Path):
    import torch

    from thermal.models.sfan import SFAN, SFANConfig

    ck = torch.load(path, weights_only=False)
    m = SFAN(SFANConfig.from_dict(ck["config"]))
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def feedback_off(model):
    """Copy of a feedback model with the temperature dependence removed (alpha = 0.006 sigmoid(-60) ~ 0, W_fb = 0)."""
    import copy

    import torch

    off = copy.deepcopy(model)
    with torch.no_grad():
        if off.cfg.copper_temp_coeff:
            off.dyn.cu_alpha_logit.fill_(-60.0)
        if off.cfg.feedback_inputs:
            off.net.loss.fb_v.zero_()
    return off.eval()


def _maxdev(a: dict[int, np.ndarray], b: dict[int, np.ndarray]) -> dict[str, Any]:
    per = {p: float(np.abs(a[p] - b[p]).max()) for p in a}
    per_out = {p: np.abs(a[p] - b[p]).max(0).tolist() for p in a}
    return {"max_k": max(per.values()), "per_profile_k": per, "per_profile_output_k": per_out}


def cmd_diagnose(args: argparse.Namespace) -> int:
    import torch

    from thermal.data.features import physical_scaling_stats
    from thermal.train.fold_data import DeglitchSpec, load_fold_data
    from thermal.train.sfan_runner import (RESTART_T0_S, loop_gain, predict_closed_loop, predict_step_loop,
                                           predict_training_pass, prepare_with_sensors, restart_probe,
                                           step10_constants, two_init_convergence)

    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    rd = run_dir(args.arm, args.seed)
    model = load_model(rd / "model.pt")
    data = load_fold_data("C", DeglitchSpec("slew", 5, 1.0))
    stats = physical_scaling_stats()
    prep = lambda p: prepare_with_sensors(data.raw[p], p, stats)  # noqa: E731
    test = [prep(p) for p in TEST_IDS]
    out: dict[str, Any] = {"run": rd.name, "arm": args.arm, "seed": args.seed, "feedback": model.cfg.feedback_on,
                           "constants": step10_constants(model), "timing_s": {}}
    # selection-side signals (non-test): restart probe on 58 / 71
    t = time.perf_counter()
    rs = []
    for p in (58, 71):
        rs += restart_probe(model, prep(p), RESTART_T0_S)
    out["restart_probe"] = {"restarts": rs, "mean_linf_robust_after_burn_in": float(np.mean(
        [r["linf_robust_after_burn_in"] for r in rs])), "max_linf_robust_after_burn_in": float(np.max(
            [r["linf_robust_after_burn_in"] for r in rs]))}
    out["timing_s"]["restart_probe"] = time.perf_counter() - t
    # two-init convergence (sequential step loop)
    t = time.perf_counter()
    out["two_init"] = {str(p): two_init_convergence(model, prep(p)) for p in TWO_INIT_IDS}
    if model.cfg.feedback_on:     # the same trained model with the feedback switched off (alpha -> 0, W_fb = 0): the
        off = feedback_off(model)  # feedback-induced slowing separated from the arms' different learned poles
        out["two_init_feedback_off"] = {str(p): two_init_convergence(off, prep(p)) for p in TWO_INIT_IDS}
    out["timing_s"]["two_init"] = time.perf_counter() - t
    if model.cfg.feedback_on:
        # step-loop match over every test profile, both inits
        t = time.perf_counter()
        sm: dict[str, Any] = {}
        for tag, init in INITS:
            loop = predict_step_loop(model, test, init)
            train_pass = predict_training_pass(model, test, init, passes=3)
            closed = predict_closed_loop(model, test, init)
            tight = predict_closed_loop(model, test, init, tol_k=1e-5, max_passes=200)
            sm[tag] = {"vs_training_pass_3": _maxdev(loop, train_pass), "vs_closed_loop_tol1e-3": _maxdev(loop, closed),
                       "vs_closed_loop_tol1e-5": _maxdev(loop, tight)}
        out["step_loop_match"] = sm
        out["timing_s"]["step_loop_match"] = time.perf_counter() - t
        # empirical loop gain
        t = time.perf_counter()
        train_inp = [prep(p) for p in data.fold.train]
        evals = [prep(p) for p in (16, 20, 48, 53, 60, 71, 58)]
        lg_train = loop_gain(model, train_inp, init="oracle-lsq")
        lg_eval = {tag: loop_gain(model, evals, init=init) for tag, init in INITS}
        out["loop_gain"] = {"train_oracle": lg_train, "eval": lg_eval,
                            "max_rho_all": max([lg_train["max"]["rho"]] + [v["max"]["rho"] for v in lg_eval.values()]),
                            "max_norm_inf_abs_all": max([lg_train["max"]["norm_inf_abs"]]
                                                        + [v["max"]["norm_inf_abs"] for v in lg_eval.values()])}
        out["timing_s"]["loop_gain"] = time.perf_counter() - t
        # phase-1 (teacher-forced) model in closed loop: test metrics
        tp = rd / "model_teacher.pt"
        if tp.exists():
            teacher = load_model(tp)
            out["teacher_model"] = {"constants": step10_constants(teacher)}
            for tag, init in INITS:
                pr = predict_closed_loop(teacher, test, init)
                out["teacher_model"][tag] = profile_set_metrics({p.pid: (p.y.astype(np.float64), pr[p.pid])
                                                                 for p in test})
            out["teacher_model"]["loop_gain_train_oracle"] = loop_gain(teacher, train_inp, init="oracle-lsq")["max"]
    out["timing_s"]["total"] = time.perf_counter() - t0
    (rd / "feedback_diag.json").write_text(json.dumps(jsonable(out), indent=1) + "\n", encoding="utf-8")
    print(json.dumps(jsonable({k: v for k, v in out.items() if k in ("run", "timing_s")}), indent=1))
    return 0


# ----------------------------------------------------------------------------------------------
# metrics (pre-registered, reports/step10_feedback_pilot.md §0)
# ----------------------------------------------------------------------------------------------
def robust_err(y: np.ndarray, yh: np.ndarray) -> np.ndarray:
    from thermal.train.sfan_runner import robust_error

    return robust_error(y, yh)


def peak_window_under(y: np.ndarray, yh: np.ndarray) -> float:
    """max over t in [t* - 10 min, t* + 10 min] of (y - yhat), t* = argmax y."""
    i = int(np.argmax(y))
    sl = slice(max(0, i - PEAK_WIN), i + PEAK_WIN + 1)
    return float(np.max(y[sl] - yh[sl]))


def profile_set_metrics(pairs: dict[int, tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Primary / secondary metrics over a set of profiles {pid: (y [T, 4], yhat [T, 4])} (pm = 0, sw = 1)."""
    from thermal.eval.metrics import profile_metrics

    per: dict[int, dict[str, float]] = {}
    for p, (y, yh) in pairs.items():
        mp, ms = profile_metrics(y[:, 0], yh[:, 0]), profile_metrics(y[:, 1], yh[:, 1])
        per[p] = {"argmax_abs_pm": mp["abs_err_at_argmax_y"], "argmax_err_pm": mp["err_at_argmax_y"],
                  "top5_mae_pm": mp["mean_abs_err_top5pct_y"], "peakwin_under_pm": peak_window_under(y[:, 0], yh[:, 0]),
                  "mse_pm": mp["mse"], "mse_sw": ms["mse"], "n": mp["n"], "linf_pm": mp["linf"],
                  "rbi_pm": mp["linf_robust_after_burn_in"], "argmax_abs_sw": ms["abs_err_at_argmax_y"],
                  "top5_mae_sw": ms["mean_abs_err_top5pct_y"], "peakwin_under_sw": peak_window_under(y[:, 1], yh[:, 1]),
                  "linf_sw": ms["linf"], "max_under_pm": mp["max_under"]}
    n = np.array([per[p]["n"] for p in per])
    agg = {
        "P1_argmax_abs_pm_mean": float(np.mean([v["argmax_abs_pm"] for v in per.values()])),
        "P2_top5_mae_pm_mean": float(np.mean([v["top5_mae_pm"] for v in per.values()])),
        "P3_peakwin_under_pm_mean": float(np.mean([v["peakwin_under_pm"] for v in per.values()])),
        "P3_peakwin_under_pm_max": float(np.max([v["peakwin_under_pm"] for v in per.values()])),
        "P4_pooled_mse_sw": float(np.sum(n * np.array([v["mse_sw"] for v in per.values()])) / n.sum()),
        "pooled_mse_pm": float(np.sum(n * np.array([v["mse_pm"] for v in per.values()])) / n.sum()),
        "linf_pm_max": float(np.max([v["linf_pm"] for v in per.values()])),
        "rbi_pm_max": float(np.nanmax([v["rbi_pm"] for v in per.values()])),
        "argmax_abs_sw_mean": float(np.mean([v["argmax_abs_sw"] for v in per.values()])),
        "top5_mae_sw_mean": float(np.mean([v["top5_mae_sw"] for v in per.values()])),
        "peakwin_under_sw_mean": float(np.mean([v["peakwin_under_sw"] for v in per.values()])),
        "linf_sw_max": float(np.max([v["linf_sw"] for v in per.values()])),
        "max_under_pm_max": float(np.max([v["max_under_pm"] for v in per.values()])),
    }
    return {"aggregate": agg, "per_profile": per}


def p20_event(y: np.ndarray, yh: np.ndarray) -> dict[str, float]:
    """Profile-20 event: peak shortfall (pm at argmax y_pm; sw at its local max near it) and the cool-down error."""
    i = int(np.argmax(y[:, 0]))
    sl = slice(max(0, i - EVENT_SW_BEFORE), i + EVENT_SW_AFTER + 1)
    j = sl.start + int(np.argmax(y[sl, 1]))
    e = robust_err(y[:, 0], yh[:, 0])
    cw = e[i:i + EVENT_COOL + 1]
    k = int(np.argmin(cw))
    return {"t_peak_h": i * TS / 3600.0, "y_peak_pm_c": float(y[i, 0]), "shortfall_pm_k": float(y[i, 0] - yh[i, 0]),
            "t_peak_sw_h": j * TS / 3600.0, "y_peak_sw_c": float(y[j, 1]), "shortfall_sw_k": float(y[j, 1] - yh[j, 1]),
            "peakwin_under_pm_k": peak_window_under(y[:, 0], yh[:, 0]),
            "cooldown_min_err_k": float(cw[k]), "cooldown_min_t_h": (i + k) * TS / 3600.0,
            "cooldown_mean_err_k": float(np.mean(cw))}


def run_numbers(arm: str, seed: int) -> dict[str, Any] | None:
    """Every pre-registered number of one arm / seed from its preds.npz (oracle-lsq and cold) + the {58, 71} rule."""
    from thermal.eval.metrics import profile_metrics

    out: dict[str, Any] = {}
    if run_failed(run_dir(arm, seed), warn=True):     # done.json status failed: stale or no artefacts
        return None
    for tag, _ in INITS:
        f = run_dir(arm, seed, tag) / "preds.npz"
        if not f.exists():
            return None
        d = np.load(f)
        pairs = {p: (np.asarray(d[f"test/p{p:03d}/y"], np.float64), np.asarray(d[f"test/p{p:03d}/yhat"], np.float64))
                 for p in TEST_IDS}
        out[tag] = profile_set_metrics(pairs)
        out[tag]["p20_event"] = p20_event(*pairs[P20])
        if tag == "cold":
            r = {}
            for p, split in ((58, "hpo"), (71, "val")):
                r[p] = profile_metrics(d[f"{split}/p{p:03d}/y"][:, 0], d[f"{split}/p{p:03d}/yhat"][:, 0])[
                    "linf_robust_after_burn_in"]
            out["rule_58_71"] = {"value": float(np.mean(list(r.values()))), "per_profile": r}
    m = json.loads((run_dir(arm, seed) / "metrics.json").read_text())
    done = json.loads((run_dir(arm, seed) / "done.json").read_text()) if (run_dir(arm, seed) / "done.json").exists() \
        else {}
    out["timing"] = {"train_time_s": m.get("train_time_s"), "wall_s": done.get("wall_s"),
                     "epoch_time_s_median": m.get("epoch_time_s_median"), "best_epoch": m.get("best_epoch"),
                     "epochs_run": m.get("epochs_run"), "threads": None, "feedback": m.get("feedback")}
    try:
        import yaml

        out["timing"]["threads"] = yaml.safe_load((run_dir(arm, seed) / "config.yaml").read_text())["spec"]["threads"]
    except Exception:  # pragma: no cover
        pass
    out["n_params"] = m.get("n_params")
    out["n_state"] = m.get("n_state")
    diag = run_dir(arm, seed) / "feedback_diag.json"
    if diag.exists():
        out["diag"] = json.loads(diag.read_text())
    return out


#: (key, label) of the paired table; all lower = better except the signed event errors (reported, not ranked).
PAIRED_KEYS: tuple[tuple[str, str], ...] = (
    ("P1_argmax_abs_pm_mean", "P1 |e| at argmax y (pm, mean)"),
    ("P2_top5_mae_pm_mean", "P2 |e| top-5 % y (pm, mean)"),
    ("P3_peakwin_under_pm_mean", "P3 peak-window under-pred. (pm, mean)"),
    ("P4_pooled_mse_sw", "P4 winding pooled MSE [K²]"),
    ("P3_peakwin_under_pm_max", "P3 peak-window under-pred. (pm, max)"),
    ("pooled_mse_pm", "pm pooled MSE [K²]"),
    ("linf_pm_max", "pm raw L∞"),
    ("rbi_pm_max", "pm robust L∞ >20 min"),
    ("argmax_abs_sw_mean", "sw |e| at argmax y (mean)"),
    ("top5_mae_sw_mean", "sw |e| top-5 % y (mean)"),
    ("peakwin_under_sw_mean", "sw peak-window under-pred. (mean)"),
)
EVENT_KEYS: tuple[tuple[str, str], ...] = (
    ("shortfall_pm_k", "p20 pm peak shortfall y − ŷ"),
    ("shortfall_sw_k", "p20 sw peak shortfall y − ŷ"),
    ("peakwin_under_pm_k", "p20 pm peak-window under-pred."),
    ("cooldown_min_err_k", "p20 cool-down min robust error ŷ − y"),
    ("cooldown_mean_err_k", "p20 cool-down mean robust error"),
)


def cmd_collect(args: argparse.Namespace) -> int:
    seeds = [int(s) for s in args.seeds.split(",")]
    tables: dict[str, Any] = {"seeds": seeds, "test_ids": list(TEST_IDS), "arms": {}, "notes": {
        "oracle": "init rule lsq (declared comparable)", "cold": "states at the boundary temperature",
        "paired": "arm − base, same seed (negative = better for P1-P4 / pooled MSE / L∞)",
        "pre_registration": "reports/step10_feedback_pilot.md §0"}}
    for arm in ARMS:
        tables["arms"][arm] = {}
        for s in sorted(set(seeds) | ({0, 1, 2} if arm == "base" else set())):
            r = run_numbers(arm, s)
            if r is not None:
                tables["arms"][arm][str(s)] = r
    # base seed-to-seed std (noise level of an unpaired comparison), seeds available
    base = tables["arms"]["base"]
    noise: dict[str, Any] = {}
    for tag, _ in INITS:
        noise[tag] = {k: float(np.std([base[s][tag]["aggregate"][k] for s in base])) for k, _ in PAIRED_KEYS}
        noise[tag].update({k: float(np.std([base[s][tag]["p20_event"][k] for s in base])) for k, _ in EVENT_KEYS})
    noise["rule_58_71"] = float(np.std([base[s]["rule_58_71"]["value"] for s in base]))
    rp = [base[s]["diag"]["restart_probe"]["mean_linf_robust_after_burn_in"] for s in base if "diag" in base[s]]
    noise["restart_probe_mean"] = float(np.std(rp)) if len(rp) > 1 else None
    noise["restart_probe_seeds"] = len(rp)
    noise["seeds"] = sorted(base)
    tables["base_seed_std"] = noise
    # paired differences
    paired: dict[str, Any] = {}
    for arm in [a for a in ARMS if a != "base"]:
        paired[arm] = {}
        for s, r in tables["arms"][arm].items():
            if s not in base:
                continue
            b = base[s]
            row: dict[str, Any] = {}
            for tag, _ in INITS:
                row[tag] = {k: r[tag]["aggregate"][k] - b[tag]["aggregate"][k] for k, _ in PAIRED_KEYS}
                row[tag].update({k: r[tag]["p20_event"][k] - b[tag]["p20_event"][k] for k, _ in EVENT_KEYS})
                prim = [row[tag][k] for k, _ in PAIRED_KEYS[:4]]
                row[tag]["primary_improved"] = int(sum(v < 0 for v in prim))
                row[tag]["primary_worse_than_noise"] = [k for (k, _), v in zip(PAIRED_KEYS[:4], prim)
                                                        if v > noise[tag][k]]
            row["rule_58_71"] = r["rule_58_71"]["value"] - b["rule_58_71"]["value"]
            rp_a = r.get("diag", {}).get("restart_probe", {}).get("mean_linf_robust_after_burn_in")
            rp_b = b.get("diag", {}).get("restart_probe", {}).get("mean_linf_robust_after_burn_in")
            row["restart_probe_mean"] = (rp_a - rp_b) if (rp_a is not None and rp_b is not None) else None
            paired[arm][s] = row
    tables["paired"] = paired
    out = REPO_ROOT / "reports" / "step10_tables.json"
    out.write_text(json.dumps(jsonable(tables), indent=1) + "\n", encoding="utf-8")
    md = render_md(tables)
    (REPO_ROOT / "reports" / "step10_tables.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def _f(v: Any, nd: int = 2, sign: bool = False) -> str:
    if v is None:
        return "–"
    if isinstance(v, str):
        return v
    if not math.isfinite(float(v)):
        return "inf" if float(v) > 0 else "nan"
    return f"{float(v):+.{nd}f}" if sign else f"{float(v):.{nd}f}"


def _esc(s: str) -> str:
    return s.replace("|", "\\|")


def render_md(t: dict[str, Any]) -> str:
    """Markdown tables of ``step10_tables.json``: every seed present (base seeds 0-2 for the noise level), the paired
    differences per seed, and the gate count (seeds improved per primary metric and init)."""
    L: list[str] = ["# Step 10 tables (generated by `scripts/10_feedback.py collect`)", ""]
    arms = [a for a in ARMS if t["arms"].get(a)]
    seeds_of = {a: sorted(t["arms"][a], key=int) for a in arms}
    for tag, _ in INITS:
        L += [f"## Per seed, {tag} ({t['notes'][tag]})", ""]
        hdr = ["arm", "seed"] + [_esc(lab) for _, lab in PAIRED_KEYS] + [_esc(lab) for _, lab in EVENT_KEYS] + \
              ["{58,71} rule"]
        L.append("| " + " | ".join(hdr) + " |")
        L.append("|" + "---|" * len(hdr))
        for a in arms:
            for s in seeds_of[a]:
                r = t["arms"][a][s]
                cells = [_f(r[tag]["aggregate"][k]) for k, _ in PAIRED_KEYS] + \
                        [_f(r[tag]["p20_event"][k], sign=True) for k, _ in EVENT_KEYS] + [_f(r["rule_58_71"]["value"])]
                L.append(f"| {a} | {s} | " + " | ".join(cells) + " |")
        nz = t["base_seed_std"][tag]
        L.append(f"| base seed std | {len(t['base_seed_std']['seeds'])} seeds | " + " | ".join(
            [_f(nz[k]) for k, _ in PAIRED_KEYS] + [_f(nz[k]) for k, _ in EVENT_KEYS] +
            [_f(t["base_seed_std"]["rule_58_71"])]) + " |")
        L.append("")
        L += [f"Paired arm − base, same seed ({tag}; negative = better; * = worse than the base seed std):", ""]
        L.append("| arm | seed | " + " | ".join(_esc(lab) for _, lab in PAIRED_KEYS + EVENT_KEYS)
                 + " | primary improved (of 4) |")
        L.append("|" + "---|" * (len(PAIRED_KEYS) + len(EVENT_KEYS) + 3))
        for a in arms:
            if a == "base":
                continue
            for s in sorted(t["paired"].get(a, {}), key=int):
                p = t["paired"][a][s]
                cells = []
                for k, _ in PAIRED_KEYS + EVENT_KEYS:
                    star = "*" if k in p[tag].get("primary_worse_than_noise", []) else ""
                    cells.append(_f(p[tag][k], sign=True) + star)
                L.append(f"| {a} | {s} | " + " | ".join(cells) + f" | {p[tag]['primary_improved']} |")
        L.append("")
    L += ["## Gate: seeds improved per primary metric (pre-registration: reports/step10_feedback_pilot.md §0)", "",
          "| arm | init | " + " | ".join(_esc(lab) for _, lab in PAIRED_KEYS[:4]) + " | all 4 on every seed |",
          "|" + "---|" * 7]
    for a in arms:
        if a == "base":
            continue
        for tag, _ in INITS:
            rows = [t["paired"][a][s] for s in sorted(t["paired"].get(a, {}), key=int)]
            if not rows:
                continue
            n = len(rows)
            counts = [sum(1 for r in rows if r[tag][k] < 0) for k, _ in PAIRED_KEYS[:4]]
            L.append(f"| {a} | {tag} | " + " | ".join(f"{c}/{n}" for c in counts)
                     + f" | {'yes' if all(c == n for c in counts) else 'no'} |")
    L.append("")
    L += ["## Selection-side signals (every seed)", "", "| arm | seed | {58,71} rule | Δ vs base | restart probe mean | "
          "Δ vs base | restart probe max |", "|---|---|---|---|---|---|---|"]
    for a in arms:
        for s in seeds_of[a]:
            r = t["arms"][a][s]
            rp = r.get("diag", {}).get("restart_probe", {})
            p = t["paired"].get(a, {}).get(s, {})
            L.append(f"| {a} | {s} | {_f(r['rule_58_71']['value'])} | {_f(p.get('rule_58_71'), sign=True)} | "
                     f"{_f(rp.get('mean_linf_robust_after_burn_in'))} | {_f(p.get('restart_probe_mean'), sign=True)} | "
                     f"{_f(rp.get('max_linf_robust_after_burn_in'))} |")
    L.append("")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train + evaluate one arm (run folders under reports/runs/)")
    t.add_argument("--arm", required=True, choices=[a for a in ARMS if a != "base"])
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="training device (gpu-runs branch)")
    t.add_argument("--print-name", action="store_true")
    d = sub.add_parser("diagnose", help="stability / step-loop / probe diagnostics of a finished run")
    d.add_argument("--arm", required=True, choices=list(ARMS))
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--threads", type=int, default=4)
    c = sub.add_parser("collect", help="tables -> reports/step10_tables.{json,md}")
    c.add_argument("--seeds", default="0")
    args = ap.parse_args(argv)
    return {"train": cmd_train, "diagnose": cmd_diagnose, "collect": cmd_collect}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
