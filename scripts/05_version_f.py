"""Step 5b, version F: closed-form hold forecasts, what-if scenarios and thermal headroom of the deployed default
(sfan_v3d, seeds 0-2) on fold C test G (§4.2, §19; recipe of ``reports/step5a_eval_infra.md`` §8).

    python -I scripts/05_version_f.py                    # -> reports/step5b_f.json, figures/step5b/f_*.png

Per seed (``reports/runs/sfan__v3-dense__C__oracle__dg-slew1__s<seed>/model.pt``), with ``thermal.eval.forecast``
(float64 replay, origins every 30 s, horizons +30 s / +2 / +5 / +15 min):

* ``oracle`` / ``cold``: corrections frozen, headroom at T_lim in {70, 80, 90, 100} degC (identity check, derating
  statistics, exceedance warning TP/FP/FN/TN);
* ``oracle-current`` / ``oracle-none``: correction-mode ablation;
* ``oracle-cool1``: the "held" subset also requires |Delta T_c| < 1 K;
* what-if scenario family "hold the present load for 5 min, then idle (n = 0, i = 0) for 10 min" at every origin:
  chained closed form (``sfan_runner.whatif_chain``; corrections frozen per segment, and re-frozen every 30 s) vs the
  exact step roll-out of the same inputs, vs the 15-min hold, and vs the measured pm where the log followed the
  scenario (load held 5 min within 100 rpm / 10 A, then |n| < 100 rpm and i_s < 10 A for 10 min).

* current-scaling headroom (``sfan_runner.current_headroom``): the largest scale rho of the present currents with
  y_hold(t+N) <= T_lim by bisection on the full closed-form hold forecast (all loss channels, corrections, voltages
  held) -- the step-5b replacement of the copper-channel closed form, whose step gain G_1(N) is negative for every
  trained seed at N <= 15 min (report §6.4).

Run folders ``reports/runs/forecast__v3-dense__C__<config>__dg-slew1__s<seed>`` (forecast_metrics.json,
forecast_per_horizon.csv, headroom_summary.json). ``--sections`` runs a subset (forecast, scenario, headroom) and merges
it into an existing output JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from thermal.data.features import physical_scaling_stats
from thermal.data.load import COLUMNS, REPO_ROOT
from thermal.data.packing import prepare_profile
from thermal.eval.forecast import (
    ForecastConfig, evaluate_forecast, forecast_inputs_from_raw, max_abs_deviation, prepare_model, replay,
    write_forecast_run,
)
from thermal.train.logging import RunDir, _jsonable

FOLD = "C"
SEEDS = (0, 1, 2)
T_LIMS = (70.0, 80.0, 90.0, 100.0)
CONFIGS: dict[str, dict[str, Any]] = {
    "oracle": {"init": "oracle", "correction": "frozen", "t_lims": T_LIMS},
    "cold": {"init": "cold", "correction": "frozen", "t_lims": T_LIMS},
    "oracle-current": {"init": "oracle", "correction": "current", "t_lims": ()},
    "oracle-none": {"init": "oracle", "correction": "none", "t_lims": ()},
    "oracle-cool1": {"init": "oracle", "correction": "frozen", "t_lims": (), "tol_coolant_k": 1.0},
    # corrections re-frozen every 30 s along the hold (chained closed-form sub-holds, sfan_runner.whatif_chain)
    "oracle-refresh30s": {"init": "oracle", "correction": "frozen", "t_lims": (), "refresh": 60},
}


class RefreshedHold(torch.nn.Module):
    """SFAN with ``forecast_hold`` replaced by chained sub-holds of <= ``refresh`` steps (corrections re-frozen)."""

    def __init__(self, model, refresh: int) -> None:
        super().__init__()
        self.m, self.refresh = model, int(refresh)

    def init_state(self, *a, **k):
        return self.m.init_state(*a, **k)

    def step(self, *a, **k):
        return self.m.step(*a, **k)

    def forecast_hold(self, state, phi, coolant, ambient, n_steps, correction="frozen", p1_scale=None):
        from thermal.train.sfan_runner import whatif_chain

        if p1_scale is not None:
            raise ValueError("p1_scale is not supported by the refreshed hold")
        return whatif_chain(self.m, state, [(phi, coolant, ambient, n_steps)], correction, self.refresh)[0][0]
HOLD_N, IDLE_N, REFRESH_N = 600, 1200, 60          # scenario: 5 min hold, 10 min idle; corrections re-frozen / 30 s
_COL = {c: i for i, c in enumerate(COLUMNS)}


def base_run(seed: int) -> str:
    return f"sfan__v3-dense__{FOLD}__oracle__dg-slew1__s{seed}"


def scenario_family(model64, inp, raw: np.ndarray, stats, init: str = "oracle", every: int = 60) -> dict[str, Any]:
    """'hold 5 min, then idle 10 min' at every origin: closed form vs roll-out vs 15-min hold vs measured."""
    from thermal.eval.forecast import _cat_states
    from thermal.train.sfan_runner import whatif_chain

    T = inp.length
    total = HOLD_N + IDLE_N
    origins = np.arange(0, T - total, every, dtype=np.int64)
    if origins.size == 0:
        return {"n": 0}
    dt = torch.float64
    _, states = replay(model64, inp, origins, init, dt)
    st = _cat_states(states)
    f = lambda a: torch.as_tensor(np.asarray(a), dtype=dt)  # noqa: E731
    phi, tc, ta = f(inp.phi[origins]), f(inp.coolant[origins]), f(inp.ambient[origins])
    r = np.array(raw[origins], dtype=np.float64, copy=True)
    for c in ("u_d", "u_q", "i_d", "i_q", "motor_speed"):
        r[:, _COL[c]] = 0.0
    phi_idle = f(prepare_profile(r, 0, stats).phi)
    segs = [(phi, tc, ta, HOLD_N), (phi_idle, tc, ta, IDLE_N)]
    t0 = time.perf_counter()
    with torch.no_grad():
        cf, _ = whatif_chain(model64, st, segs, "frozen")
        t_cf = time.perf_counter() - t0
        rf, _ = whatif_chain(model64, st, segs, "frozen", REFRESH_N)
        hold15 = model64.forecast_hold(st, phi, tc, ta, total).y[:, 0].numpy()
        # exact step roll-out of the same piecewise-constant inputs (all origins as one batch)
        s = st
        y_roll = []
        for p_seg, n in ((phi, HOLD_N), (phi_idle, IDLE_N)):
            for _ in range(n):
                o, s = model64.step(p_seg, tc, ta, s)
            y_roll.append(o.y[:, 0].numpy())
    y_cf = [o.y[:, 0].numpy() for o in cf]
    y_rf = [o.y[:, 0].numpy() for o in rf]
    y = np.asarray(inp.y, dtype=np.float64)[:, 0]
    held = (max_abs_deviation(inp.speed_rpm, origins, HOLD_N) < 100.0) & (max_abs_deviation(inp.i_s_a, origins, HOLD_N) < 10.0)
    idle = np.array([(np.abs(inp.speed_rpm[o + HOLD_N:o + total + 1]).max() < 100.0) and
                     (inp.i_s_a[o + HOLD_N:o + total + 1].max() < 10.0) for o in origins])
    match = held & idle
    out: dict[str, Any] = {"n": int(origins.size), "closed_form_time_s": t_cf}
    for k, (a, b) in {"hold_end": (0, HOLD_N), "scenario_end": (1, total)}.items():
        d_cf = y_cf[a] - y_roll[a]
        d_rf = y_rf[a] - y_roll[a]
        out[k] = {"cf_vs_rollout": {"mae": float(np.mean(np.abs(d_cf))), "max": float(np.max(np.abs(d_cf))),
                                    "bias": float(np.mean(d_cf))},
                  "refresh30s_vs_rollout": {"mae": float(np.mean(np.abs(d_rf))), "max": float(np.max(np.abs(d_rf)))},
                  "n_match": int(match.sum())}
        if match.any():
            e = y_cf[a][match] - y[origins[match] + b]
            er = y_roll[a][match] - y[origins[match] + b]
            out[k]["matched_vs_measured"] = {"mae_closed_form": float(np.mean(np.abs(e))), "max_closed_form": float(np.max(np.abs(e))),
                                             "mae_rollout": float(np.mean(np.abs(er))), "max_rollout": float(np.max(np.abs(er)))}
    benefit = hold15 - y_roll[1]
    out["benefit_hold15_minus_scenario_k"] = {"p50": float(np.median(benefit)), "p95": float(np.quantile(benefit, 0.95)),
                                              "max": float(np.max(benefit))}
    out["peak_after_idle_k"] = float(np.mean(y_roll[1] - y_roll[0]))
    out["arrays"] = {"origins": origins, "cf": y_cf, "rollout": y_roll, "refresh": y_rf, "hold15": hold15, "match": match}
    return out


def pooled_scenario(per_profile: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool the scenario arrays over profiles."""
    ps = [p for p in per_profile if p.get("n", 0)]
    cat = lambda f: np.concatenate([f(p["arrays"]) for p in ps])  # noqa: E731
    out: dict[str, Any] = {"n_origins": int(sum(p["n"] for p in ps)),
                           "closed_form_time_s": float(sum(p["closed_form_time_s"] for p in ps))}
    for k, i in (("hold_end", 0), ("scenario_end", 1)):
        d_cf = cat(lambda a: a["cf"][i] - a["rollout"][i])
        d_rf = cat(lambda a: a["refresh"][i] - a["rollout"][i])
        out[k] = {"cf_vs_rollout_mae": float(np.mean(np.abs(d_cf))), "cf_vs_rollout_p95": float(np.quantile(np.abs(d_cf), 0.95)),
                  "cf_vs_rollout_max": float(np.max(np.abs(d_cf))), "cf_vs_rollout_bias": float(np.mean(d_cf)),
                  "refresh30s_vs_rollout_mae": float(np.mean(np.abs(d_rf))),
                  "refresh30s_vs_rollout_max": float(np.max(np.abs(d_rf)))}
    m = cat(lambda a: a["match"]).astype(bool)
    out["n_match"] = int(m.sum())
    benefit = cat(lambda a: a["hold15"] - a["rollout"][1])
    out["benefit_hold15_minus_scenario_k"] = {"p50": float(np.median(benefit)), "p95": float(np.quantile(benefit, 0.95)),
                                              "max": float(np.max(benefit))}
    out["matched"] = [{k: v for k, v in p.items() if k != "arrays"} for p in ps if p["hold_end"].get("n_match")]
    return out


CURRENT_BINS = (5.0, 50.0, 100.0, 150.0, 200.0, 250.0, float("inf"))
I_MIN_A = 5.0                                       # origins below this current: no current to scale


def copper_gains(model) -> dict[str, Any]:
    """G_j(N) of the pm output at the nominal poles (g = 0) -- the gains of the plan's closed-form headroom."""
    with torch.no_grad():
        R = model.dyn.R[0].double()
        out = {}
        for n in (60, 240, 600, 1800):
            a = torch.exp(model.dyn.log_a(None).double() * n)
            out[str(n)] = ((1 - a)[:, None] * R).sum(0).numpy().tolist()
        return {"G_nominal": out, "dc_gain": R.sum(0).numpy().tolist(), "R_pm_copper_per_pole": R[:, 0].numpy().tolist()}


def headroom_current_profile(model64, inp, raw: np.ndarray, stats, init: str, every: int = 60) -> list[dict[str, Any]]:
    """Current-scaling headroom at every origin of one profile for every (N, T_lim)."""
    from thermal.eval.forecast import _cat_states
    from thermal.eval.metrics import compute_spike_mask
    from thermal.train.sfan_runner import current_headroom

    T = inp.length
    origins = np.arange(0, T, every, dtype=np.int64)
    _, states = replay(model64, inp, origins, init, torch.float64)
    st = _cat_states(states)
    f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)  # noqa: E731
    tc, ta = f(inp.coolant[origins]), f(inp.ambient[origins])
    y = np.asarray(inp.y, dtype=np.float64)[:, 0]
    spike = compute_spike_mask(y)
    out = []
    for n in (60, 240, 600, 1800):
        tgt = origins + n
        ok = tgt <= T - 1
        y_true = np.full(origins.size, np.nan)
        ok2 = ok.copy()
        ok2[ok] &= ~spike[tgt[ok]]
        y_true[ok2] = y[tgt[ok2]]
        for t_lim in T_LIMS:
            hr = current_headroom(model64, st, raw[origins], tc, ta, n, t_lim, stats)
            out.append({"pid": inp.pid, "horizon": n, "t_lim": t_lim, "origins": origins, "i_s": inp.i_s_a[origins],
                        "y_true": y_true, **hr})
    return out


def headroom_current_summary(entries: list[dict[str, Any]], burn_in_steps: int = 0) -> list[dict[str, Any]]:
    """Pooled statistics per (N, T_lim) over origins with i_s >= I_MIN_A (and t >= burn-in)."""
    res = []
    keys = sorted({(e["horizon"], e["t_lim"]) for e in entries})
    for n, t_lim in keys:
        es = [e for e in entries if e["horizon"] == n and e["t_lim"] == t_lim]
        cat = lambda k: np.concatenate([np.asarray(e[k]) for e in es])  # noqa: E731
        o, i_s, rho = cat("origins"), cat("i_s"), cat("rho")
        inf, cap, nm = cat("infeasible").astype(bool), cat("capped").astype(bool), cat("nonmonotone").astype(bool)
        y1, y0, yt, resid = cat("y_rho1"), cat("y_rho0"), cat("y_true"), cat("identity_resid")
        keep = o >= burn_in_steps
        cur = keep & (i_s >= I_MIN_A)
        i_alw = rho * i_s
        warn = y1 > t_lim
        okt = keep & np.isfinite(yt)
        tp, fp = int(np.sum(warn[okt] & (yt[okt] > t_lim))), int(np.sum(warn[okt] & ~(yt[okt] > t_lim)))
        fn, tn = int(np.sum(~warn[okt] & (yt[okt] > t_lim))), int(np.sum(~warn[okt] & ~(yt[okt] > t_lim)))
        q = lambda x: {f"p{int(100 * v):02d}": float(np.quantile(x, v)) if x.size else float("nan")  # noqa: E731
                       for v in (0.05, 0.25, 0.5, 0.75, 0.95)}
        bins = []
        for lo, hi in zip(CURRENT_BINS[:-1], CURRENT_BINS[1:]):
            sel = cur & (i_s >= lo) & (i_s < hi)
            bins.append({"i_lo_a": lo, "i_hi_a": hi if np.isfinite(hi) else None, "n": int(sel.sum()),
                         "rho_median": float(np.median(rho[sel])) if sel.any() else float("nan"),
                         "share_derate": float(np.mean(rho[sel] < 1.0)) if sel.any() else float("nan")})
        res.append({"horizon": int(n), "horizon_s": n * 0.5, "t_lim": float(t_lim), "n_origins": int(keep.sum()),
                    "n_current": int(cur.sum()), "share_infeasible": float(np.mean(inf[cur])) if cur.any() else float("nan"),
                    "share_capped": float(np.mean(cap[cur])) if cur.any() else float("nan"),
                    "share_derate": float(np.mean(rho[cur] < 1.0)) if cur.any() else float("nan"),
                    "share_nonmonotone": float(np.mean(nm[cur])) if cur.any() else float("nan"),
                    "derate_equals_warning": float(np.mean((rho[cur] < 1.0) == warn[cur])) if cur.any() else float("nan"),
                    "identity_resid_max_k": float(np.nanmax(resid[cur])) if np.isfinite(resid[cur]).any() else float("nan"),
                    "rho_q": q(rho[cur & ~inf & ~cap]), "i_margin_q": q((i_alw - i_s)[cur]),
                    "share_infeasible_all": float(np.mean(inf[keep])) if keep.any() else float("nan"),
                    "y_zero_current_minus_hold_q": q((y0 - y1)[cur]),
                    "by_current_bin": bins,
                    "exceedance": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                                   "precision": tp / (tp + fp) if tp + fp else float("nan"),
                                   "recall": tp / (tp + fn) if tp + fn else float("nan")}})
    return res


def figures(summaries: dict[str, Any], ev_oracle0, out_dir: Path, hc_entries=None) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    cols = {"hold": "#1f6fb2", "persistence": "#9aa5b1", "nowcast": "#6a9f58", "hold_gap": "#d9822b"}
    for ax, (cfg, subset, title) in zip(axes, (("oracle", "held", "oracle init, hold held (model error)"),
                                                ("oracle", "all", "oracle init, all origins (operational)"),
                                                ("cold", "all_after_burn_in", "cold init, all origins after 20 min"))):
        hs = sorted(int(h) for h in next(iter(summaries[cfg]["seeds"].values()))["summary"]["horizons"])
        for m, c in cols.items():
            v = np.array([[s["summary"]["horizons"][str(h)]["subsets"][subset]["methods"][m]["mae"]
                           for h in hs] for s in summaries[cfg]["seeds"].values()])
            x = np.array(hs) * 0.5 / 60.0
            ax.errorbar(x, v.mean(0), yerr=v.std(0), color=c, marker="o", ms=4, capsize=3,
                        label={"hold_gap": "hold gap (load uncertainty)"}.get(m, m))
        ax.set_xscale("log")
        ax.set_xticks([0.5, 2, 5, 15])
        ax.set_xticklabels(["0.5", "2", "5", "15"])
        ax.set_xlabel("horizon [min]")
        ax.set_ylabel("MAE [K]")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    f = out_dir / "f_error_vs_horizon.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(str(f))

    # headroom vs actual current (seed 0, oracle, N = 5 min), T_lim 80 / 90 degC: current-scaling headroom
    if not hc_entries:
        return files
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, t_lim in zip(axes, (80.0, 90.0)):
        for e in hc_entries:
            if e["horizon"] != 600 or e["t_lim"] != t_lim:
                continue
            cur = e["i_s"] >= I_MIN_A
            alw = np.where(e["infeasible"], 0.0, e["rho"] * e["i_s"])
            ax.scatter(e["i_s"][cur], alw[cur], s=4, alpha=0.5, label=f"profile {e['pid']}")
        ax.plot([0, 300], [0, 300], "k--", lw=0.8, label="allowed = actual")
        ax.plot([0, 300], [0, 600], ":", color="0.5", lw=0.8, label="cap rho = 2")
        ax.set_xlabel("actual current i_s [A]")
        ax.set_title(f"current headroom at +5 min, T_lim = {t_lim:.0f} degC (seed 0, oracle)", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("allowed current rho* i_s [A] (counterfactual)")
    axes[0].legend(fontsize=7, markerscale=3)
    fig.tight_layout()
    f = out_dir / "f_headroom_vs_current.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(str(f))
    return files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=str(REPO_ROOT / "reports" / "runs"))
    ap.add_argument("--out", default=str(REPO_ROOT / "reports" / "step5b_f.json"))
    ap.add_argument("--fig-dir", default=str(REPO_ROOT / "reports" / "figures" / "step5b"))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--sections", default="forecast,scenario,headroom")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    from thermal.train.fold_data import DeglitchSpec, load_fold_data
    from thermal.train.sfan_runner import _load_base

    runs_root = Path(args.runs_root)
    data = load_fold_data(FOLD, DeglitchSpec("slew", 5, 1.0))          # the training de-glitch (slew 1 K/step)
    stats = physical_scaling_stats()                                   # the training scaling (physical limits)
    inputs = [forecast_inputs_from_raw(data.raw[p], p, stats, "test", "none") for p in data.fold.test]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    sections = set(args.sections.split(","))
    res: dict[str, Any] = {"fold": FOLD, "test": list(data.fold.test), "configs": {}, "scenario": {}}
    if Path(args.out).exists() and sections != {"forecast", "scenario", "headroom"}:
        res = json.loads(Path(args.out).read_text())                   # merge the sections run now
    ev_keep = None
    for name in [c for c in args.configs.split(",") if c and "forecast" in sections]:
        kw = dict(CONFIGS[name])
        refresh = kw.pop("refresh", None)
        cfg = ForecastConfig(**kw)
        res["configs"][name] = {"config": {**cfg.to_dict(), "refresh_steps": refresh}, "seeds": {}}
        for s in seeds:
            model, _, _ = _load_base(runs_root / base_run(s))
            if refresh:
                model = RefreshedHold(model, refresh)
            t0 = time.perf_counter()
            ev = evaluate_forecast(model, inputs, cfg)
            wall = time.perf_counter() - t0
            run = RunDir(f"forecast__v3-dense__{FOLD}__{name}__dg-slew1__s{s}", runs_root)
            write_forecast_run(run, ev, {"base_run": base_run(s), "config_name": name, "wall_s": wall})
            # replay nowcast vs the run's stored predictions (float32 scan) -- consistency of the inputs
            tag = "oracle" if cfg.init == "oracle" else "cold"
            chk = None
            pfile = runs_root / base_run(s).replace("__oracle__", f"__{tag}__") / "preds.npz"
            if pfile.exists():
                with np.load(pfile) as z:
                    chk = max(float(np.max(np.abs(r.yhat[:, 0] - z[f"test/p{r.pid:03d}/yhat"][:, 0]))) for r in ev.profiles)
            res["configs"][name]["seeds"][s] = {"summary": ev.summary, "headroom": ev.headroom, "wall_s": wall,
                                                "nowcast_vs_run_preds_max_abs_k": chk}
            print(f"[{name} s{s}] {wall:.0f} s; nowcast vs run preds {chk}", flush=True)
            if name == "oracle" and s == seeds[0]:
                ev_keep = ev
    # what-if scenario family (oracle init)
    for s in (seeds if "scenario" in sections else []):
        model, _, _ = _load_base(runs_root / base_run(s))
        m64, _ = prepare_model(model, True)
        t0 = time.perf_counter()
        per = [scenario_family(m64, inp, data.raw[inp.pid], stats) for inp in inputs]
        pooled = pooled_scenario(per)
        pooled["wall_s"] = time.perf_counter() - t0
        res["scenario"][s] = {"pooled": pooled, "per_profile": {str(inp.pid): {k: v for k, v in p.items() if k != "arrays"}
                                                               for inp, p in zip(inputs, per)}}
        print(f"[scenario s{s}] {json.dumps(_jsonable({k: pooled[k] for k in ('hold_end', 'scenario_end', 'n_match')}))[:400]}",
              flush=True)
    res["scenario_definition"] = {"hold_steps": HOLD_N, "idle_steps": IDLE_N, "refresh_steps": REFRESH_N, "init": "oracle",
                                  "idle": "u_d = u_q = i_d = i_q = n = 0 (coolant / ambient held)",
                                  "match": "load held 5 min (|dn| < 100 rpm, |di_s| < 10 A), then |n| < 100 rpm, i_s < 10 A for 10 min"}
    # current-scaling headroom (+ the copper-channel gains that make the closed form unusable here)
    hc_keep = None
    if "headroom" in sections:
        res["headroom_current"] = {"definition": {"rho_max": 2.0, "bisection_iters": 30, "i_min_a": I_MIN_A,
                                                  "voltages": "held (counterfactual)", "corrections": "frozen at the scaled input"},
                                   "seeds": {}}
        for s in seeds:
            model, _, _ = _load_base(runs_root / base_run(s))
            m64, _ = prepare_model(model, True)
            d: dict[str, Any] = {"copper_gains": copper_gains(model)}
            for init, burn in (("oracle", 0), ("cold", 2400)):
                t0 = time.perf_counter()
                ent = [e for inp in inputs for e in headroom_current_profile(m64, inp, data.raw[inp.pid], stats, init)]
                d[init] = {"summary": headroom_current_summary(ent, burn), "wall_s": time.perf_counter() - t0}
                if init == "oracle" and s == seeds[0]:
                    hc_keep = ent
                print(f"[headroom {init} s{s}] {d[init]['wall_s']:.0f} s", flush=True)
            res["headroom_current"]["seeds"][str(s)] = d
    if not args.no_figures and "cold" in res["configs"] and (ev_keep is not None or hc_keep is not None):
        res["figures"] = figures(res["configs"], ev_keep, Path(args.fig_dir), hc_keep)
    Path(args.out).write_text(json.dumps(_jsonable(res), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
