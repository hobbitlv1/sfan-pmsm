"""Step 2b: peak-error diagnostics of a trained SFAN run -> ``reports/figures/step2b/`` (+ diagnostics JSON).

    python -I scripts/02b_diagnostics.py --run sfan__default__C__oracle__dg-slew1__s0 [--profiles 20 53 48]

Figures (prefix = ``<variant>_s<seed>``):

* ``<prefix>_errors_p<id>.png`` -- per worst profile: measured vs predicted pm (cold and oracle-lsq init) with the
  coolant; the error e = yhat - y; speed and stator current overlays; Foster spine vs low-passed attention
  correction of pm.
* ``<prefix>_tau.png`` -- learned nominal poles tau0 with the reachable range tau0 e^(+-beta), the scheduled tau_k
  vs speed (coolant 40 degC) and the time constants realised on the test profiles.
* ``<prefix>_attention.png`` -- pm-query attention weights over the K time-scale tokens: time course on the
  first profile, mean weight per speed bin and per current bin (all test profiles).
* ``<prefix>_residues.png`` -- residues R[o, k, j] (K per unit loss) and the pm rise per mode on the first profile
  (sum_j R_pm,k,j s_k,j(t)) plus the boundary part.
* ``<prefix>_diagnostics.json`` -- per-profile worst error (time, value, speed, current, pm), attention means.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from thermal.data.features import physical_scaling_stats
from thermal.data.load import COLUMNS, REPO_ROOT
from thermal.data.packing import prepare_profile
from thermal.models.sfan import SFAN, SFANConfig
from thermal.train.fold_data import DeglitchSpec, load_fold_data
from thermal.train.logging import RUNS_DIR

TS = 0.5
_COL = {c: i for i, c in enumerate(COLUMNS)}


def load_model(run_dir: Path) -> SFAN:
    ck = torch.load(run_dir / "model.pt", weights_only=False)
    if ck["arch"] != "sfan":
        raise SystemExit("diagnostics are defined for SFAN runs")
    m = SFAN(SFANConfig.from_dict(ck["config"]))
    m.load_state_dict(ck["state_dict"])
    return m.eval()


@torch.no_grad()
def run_profile(model: SFAN, inp, init: str):
    f = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))[None]  # noqa: E731
    out = model.forward_profiles(f(inp.phi), f(inp.temps[:, 0]), f(inp.temps[:, 1]), None, init=init,
                                 y0=f(inp.y[0]), return_aux=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="sfan__default__C__oracle__dg-slew1__s0")
    ap.add_argument("--profiles", type=int, nargs="+", default=[20, 53, 48])
    ap.add_argument("--out", default=str(REPO_ROOT / "reports" / "figures" / "step2b"))
    ap.add_argument("--runs-root", default=str(RUNS_DIR))
    args = ap.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(args.runs_root) / args.run
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    spec = cfg["spec"]
    model = load_model(run_dir)
    mc = model.cfg
    prefix = f"{spec['variant']}_s{spec['seed']}"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_fold_data(spec["fold"], DeglitchSpec(spec["deglitch"], 5, spec["deglitch_max_step_k"]))
    stats = physical_scaling_stats()
    test_ids = list(data.fold.test)
    ids = list(dict.fromkeys(args.profiles + test_ids))
    inputs = {p: prepare_profile(data.raw[p], p, stats) for p in ids}
    outs = {p: {init: run_profile(model, inputs[p], init) for init in ("cold", "oracle-lsq")} for p in ids}
    diag: dict = {"run": args.run, "profiles": {}}

    # ---- error vs time with operating point ----------------------------------------------------
    for p in args.profiles:
        inp, raw = inputs[p], data.raw[p]
        t = np.arange(inp.length) * TS / 3600.0
        y = inp.y[:, 0]
        n = raw[:, _COL["motor_speed"]]
        i_s = np.hypot(raw[:, _COL["i_d"]], raw[:, _COL["i_q"]])
        fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        ax[0].plot(t, y, "k", lw=1.2, label="pm measured")
        rec = {}
        for init, col in (("cold", "tab:blue"), ("oracle-lsq", "tab:orange")):
            o = outs[p][init]
            yh = o.y[0, :, 0].numpy()
            e = yh - y
            ax[0].plot(t, yh, color=col, lw=0.9, label=f"SFAN {init}")
            ax[1].plot(t, e, color=col, lw=0.8, label=f"e {init}")
            burn = int(1200 / TS)
            j = int(np.argmax(np.abs(e[burn:]))) + burn if e.size > burn else int(np.argmax(np.abs(e)))
            rec[init] = {"linf": float(np.abs(e).max()), "t_worst_after_burn_h": float(t[j]), "e_worst_after_burn": float(e[j]),
                         "pm_at_worst": float(y[j]), "speed_at_worst_rpm": float(n[j]), "i_s_at_worst_a": float(i_s[j]),
                         "bias": float(e.mean())}
        ax[0].plot(t, inp.temps[:, 0], color="tab:green", lw=0.7, label="coolant")
        ax[0].set_ylabel("°C")
        ax[0].legend(fontsize=7, ncol=4)
        ax[0].set_title(f"profile {p}: {args.run}")
        for lim in (-5, 5):
            ax[1].axhline(lim, color="grey", lw=0.5, ls=":")
        ax[1].axhline(0, color="k", lw=0.5)
        ax[1].set_ylabel("ŷ − y [K]")
        ax[1].legend(fontsize=7)
        ax[2].plot(t, n, color="tab:purple", lw=0.6)
        ax[2].set_ylabel("speed [rpm]", color="tab:purple")
        a2 = ax[2].twinx()
        a2.plot(t, i_s, color="tab:red", lw=0.4, alpha=0.7)
        a2.set_ylabel("i_s [A]", color="tab:red")
        o = outs[p]["oracle-lsq"]
        ax[3].plot(t, o.y_lin[0, :, 0].numpy() - y, color="tab:gray", lw=0.8, label="spine only: y_lin − y")
        if o.corrections is not None:
            ax[3].plot(t, o.corrections[0, :, 0].numpy(), color="tab:cyan", lw=0.8, label="pm correction r̄_pm")
        ax[3].axhline(0, color="k", lw=0.5)
        ax[3].set_ylabel("K (oracle-lsq)")
        ax[3].set_xlabel("time [h]")
        ax[3].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / f"{prefix}_errors_p{p:03d}.png", dpi=110)
        plt.close(fig)
        diag["profiles"][p] = rec

    # ---- time constants ----------------------------------------------------------------------
    lc = json.loads((run_dir / "learned_constants.json").read_text())
    tau0 = np.asarray(lc["tau0_s"])
    grid = np.asarray(lc["schedule_grid"]["tau_s"])            # [coolant, speed, K]
    speeds = np.asarray(lc["schedule_grid"]["speed_rpm"])
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    k = np.arange(mc.K)
    lo, hi = np.asarray(lc["tau_bounds_s"]["min"]), np.asarray(lc["tau_bounds_s"]["max"])
    ax[0].bar(k, tau0 / 60, color="tab:blue", alpha=0.7, label="τ0 learned")
    ax[0].errorbar(k, tau0 / 60, yerr=[(tau0 - lo) / 60, (hi - tau0) / 60], fmt="none", ecolor="k", capsize=3,
                   label="τ0 e^±β")
    init_tau = np.asarray(mc.tau0_init_s)
    ax[0].plot(k, init_tau / 60, "rx", label="τ0 init")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("pole k")
    ax[0].set_ylabel("min")
    ax[0].legend(fontsize=7)
    ax[0].set_title("nominal poles")
    for kk in range(mc.K):
        ax[1].plot(speeds, grid[1, :, kk] / 60, ".-", label=f"k={kk}")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("speed [rpm] (T_c = 40 °C)")
    ax[1].set_ylabel("τ_k [min]")
    ax[1].set_title("scheduled τ vs speed")
    ax[1].legend(fontsize=6, ncol=2)
    p0 = args.profiles[0]
    tau_t = outs[p0]["cold"].aux["tau_s"][0].numpy()           # [T, K]
    n0 = data.raw[p0][:, _COL["motor_speed"]]
    sel = slice(None, None, 20)
    for kk in range(mc.K):
        ax[2].scatter(n0[sel], tau_t[sel, kk] / 60, s=2)
    ax[2].set_yscale("log")
    ax[2].set_xlabel(f"speed [rpm] (profile {p0})")
    ax[2].set_title("realised τ_k(t)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_tau.png", dpi=110)
    plt.close(fig)
    diag["tau0_s"] = tau0.tolist()
    diag["tau_ratio_6000_over_0rpm"] = (grid[1, -1] / grid[1, 0]).tolist()

    # ---- attention -------------------------------------------------------------------------------
    if mc.corrections and mc.attention:
        qi = mc.query_names.index("pm")
        A0 = outs[p0]["oracle-lsq"].aux["attn"][0, :, qi].numpy()      # [T, K]
        t0 = np.arange(A0.shape[0]) * TS / 3600
        allA, alln, alli = [], [], []
        for p in test_ids:
            allA.append(outs[p]["oracle-lsq"].aux["attn"][0, :, qi].numpy())
            raw = data.raw[p]
            alln.append(raw[:, _COL["motor_speed"]])
            alli.append(np.hypot(raw[:, _COL["i_d"]], raw[:, _COL["i_q"]]))
        A, nn_, ii = np.concatenate(allA), np.concatenate(alln), np.concatenate(alli)
        nb = np.linspace(0, 6000, 7)
        ib = np.linspace(0, 300, 7)
        H_n = np.array([A[(nn_ >= a) & (nn_ < b)].mean(0) if ((nn_ >= a) & (nn_ < b)).any() else np.full(mc.K, np.nan)
                        for a, b in zip(nb[:-1], nb[1:])])
        H_i = np.array([A[(ii >= a) & (ii < b)].mean(0) if ((ii >= a) & (ii < b)).any() else np.full(mc.K, np.nan)
                        for a, b in zip(ib[:-1], ib[1:])])
        fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
        ax[0].stackplot(t0[::10], A0[::10].T, labels=[f"k={kk}" for kk in range(mc.K)])
        ax[0].set_xlabel(f"time [h] (profile {p0})")
        ax[0].set_ylabel("pm attention weight")
        ax[0].legend(fontsize=6, ncol=4, loc="upper right")
        a2 = ax[0].twinx()
        a2.plot(t0[::10], data.raw[p0][::10, _COL["motor_speed"]], color="k", lw=0.5)
        a2.set_ylabel("speed [rpm]")
        im = ax[1].imshow(H_n.T, aspect="auto", origin="lower", extent=[0, 6000, -0.5, mc.K - 0.5], cmap="viridis")
        ax[1].set_xlabel("speed bin [rpm] (test G)")
        ax[1].set_ylabel("pole k")
        fig.colorbar(im, ax=ax[1])
        im = ax[2].imshow(H_i.T, aspect="auto", origin="lower", extent=[0, 300, -0.5, mc.K - 0.5], cmap="viridis")
        ax[2].set_xlabel("i_s bin [A] (test G)")
        fig.colorbar(im, ax=ax[2])
        ax[1].set_title("mean pm attention per speed bin")
        ax[2].set_title("mean pm attention per current bin")
        fig.tight_layout()
        fig.savefig(out_dir / f"{prefix}_attention.png", dpi=110)
        plt.close(fig)
        diag["attention_pm_mean"] = A.mean(0).tolist()
        diag["attention_pm_by_speed_bin"] = {"bins_rpm": nb.tolist(), "mean": np.nan_to_num(H_n).tolist()}
        diag["attention_pm_by_current_bin"] = {"bins_a": ib.tolist(), "mean": np.nan_to_num(H_i).tolist()}
        diag["attention_entropy_pm_mean"] = float((-(A * np.log(np.clip(A, 1e-12, 1))).sum(1)).mean())

    # ---- residues and mode contributions --------------------------------------------------------
    R = np.asarray(lc["R_k"])                                    # [4, K, J]
    pi = np.asarray(lc["pi"])
    o = outs[p0]["oracle-lsq"]
    Ps = o.aux["P_states"][0].numpy()                            # [T, K, J]
    b = o.aux["b"][0].numpy()                                    # [T, K]
    contrib = np.einsum("tkj,kj->tk", Ps, R[0])                  # pm rise per mode
    tb = model.dyn.boundary(torch.as_tensor(inputs[p0].temps[:, 0]), torch.as_tensor(inputs[p0].temps[:, 1])).detach().numpy()
    bpart = b @ pi[0] - tb
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1, 1, 2]})
    vmax = np.abs(R[0]).max()
    im = ax[0].imshow(R[0], cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax[0].set_xlabel("loss channel j (0 = i_s² anchored)")
    ax[0].set_ylabel("pole k")
    ax[0].set_title("R_pm [K per unit loss]")
    fig.colorbar(im, ax=ax[0])
    ax[1].bar(np.arange(mc.K), pi[0], color="tab:green")
    ax[1].set_title("π_pm (boundary weights)")
    ax[1].set_xlabel("pole k")
    tt = np.arange(contrib.shape[0]) * TS / 3600
    for kk in range(mc.K):
        ax[2].plot(tt, contrib[:, kk], lw=0.8, label=f"k={kk} ({_t(lc['tau0_s'][kk])})")
    ax[2].plot(tt, bpart, "k--", lw=0.8, label="boundary part π·b − T_b")
    ax[2].plot(tt, inputs[p0].y[:, 0] - tb, color="grey", lw=0.6, alpha=0.6, label="measured pm − T_b")
    ax[2].set_xlabel(f"time [h] (profile {p0}, oracle-lsq)")
    ax[2].set_ylabel("pm rise per mode [K]")
    ax[2].legend(fontsize=6, ncol=3)
    for a in ax[1:]:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_residues.png", dpi=110)
    plt.close(fig)
    diag["pm_mode_contribution_mean_k"] = contrib.mean(0).tolist()
    diag["pm_mode_contribution_at_peak_k"] = contrib[int(np.argmax(inputs[p0].y[:, 0]))].tolist()
    diag["R_pm_sum_over_k"] = R[0].sum(0).tolist()
    (out_dir / f"{prefix}_diagnostics.json").write_text(json.dumps(diag, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in diag.items() if k != "attention_pm_by_current_bin"}, indent=1)[:3000])
    return 0


def _t(x: float) -> str:
    return f"{x:.0f}s" if x < 120 else f"{x / 60:.1f}m"


if __name__ == "__main__":
    sys.exit(main())
