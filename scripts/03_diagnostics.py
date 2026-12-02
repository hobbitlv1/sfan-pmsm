"""Step 3 figures -> ``reports/figures/step3/``.

    python -I scripts/03_diagnostics.py [--drift v3-drift10 v3-drift5u] [--seed 0]

* ``p053_cold_recovery.png`` -- profile 53 (+32 K warm start) under cold init, first 90 min: measured pm, the v3
  candidate without and with the drift state (and S1 / S2 when available), robust error with the 5 / 2.5 K bands,
  drift gain kappa / kappa_max and the pseudo-measurement z.
* ``p020_worst_event.png`` -- profile 20 around the worst oracle event (t = 2.5 ... 3.4 h, cool-down after 50 min at
  5,750 rpm): step-2b default (r_max 6 K) vs v3 (r_max 10 K): pm, error, spine error and the pm correction with its
  bound.
* ``start_class_bars.png`` -- cold-init pm robust L-inf after burn-in per start class (warm 48 / 53, near-coolant
  16 / 20 / 60, selection 58 / 71), mean ± std over seeds, per configuration.
* ``attention_v3.png`` -- pm attention weight per token vs speed bin for the v3 attention runs (all seeds).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from thermal.data.features import physical_scaling_stats
from thermal.data.load import COLUMNS, REPO_ROOT
from thermal.eval.report import load_runs
from thermal.models.sfan import SFAN, SFANConfig
from thermal.train.fold_data import DeglitchSpec, load_fold_data
from thermal.train.logging import RUNS_DIR
from thermal.train.sfan_runner import TS_S, predict_batch, prepare_with_sensors, robust_error

_COL = {c: i for i, c in enumerate(COLUMNS)}


def load(run: str, root: Path) -> SFAN | None:
    p = root / run / "model.pt"
    if not p.exists():
        return None
    ck = torch.load(p, weights_only=False)
    m = SFAN(SFANConfig.from_dict(ck["config"]))
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drift", nargs="+", default=["v3-drift10", "v3-drift5u"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default=str(RUNS_DIR))
    ap.add_argument("--out", default=str(REPO_ROOT / "reports" / "figures" / "step3"))
    args = ap.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch.set_num_threads(2)
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_fold_data("C", DeglitchSpec("slew", 5, 1.0))
    stats = physical_scaling_stats()
    name = lambda v: f"sfan__{v}__C__oracle__dg-slew1__s{args.seed}"  # noqa: E731
    diag: dict = {}

    def prep(m: SFAN, pid: int):
        return prepare_with_sensors(data.raw[pid], pid, stats, tuple(m.cfg.extra_phi_names), m.cfg.sensor_scale_c, 1.0)

    # ---- profile 53 cold-start recovery ------------------------------------------------------------
    models = [(v, load(name(v), root)) for v in ["v3"] + list(args.drift) + ["v3-s1", "v3-s2"]]
    models = [(v, m) for v, m in models if m is not None]
    if models:
        n = int(90 * 60 / TS_S)
        fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
        y = data.raw[53][:n, _COL["pm"]]
        t = np.arange(n) * TS_S / 60
        ax[0].plot(t, y, "k", lw=1.3, label="pm measured")
        ax[0].plot(t, data.raw[53][:n, _COL["coolant"]], color="tab:green", lw=0.7, label="coolant")
        ax[0].plot(t, data.raw[53][:n, _COL["stator_winding"]], color="tab:olive", lw=0.7, label="stator winding")
        diag["p053"] = {}
        for (v, m), col in zip(models, ("tab:blue", "tab:red", "tab:orange", "tab:purple", "tab:brown", "tab:pink")):
            inp = prep(m, 53)
            preds, o, _ = predict_batch(m, [inp], "cold", return_aux=True)
            yh = preds[0][:n, 0]
            e = robust_error(inp.y[:, 0].astype(np.float64), preds[0][:, 0])[:n]
            ax[0].plot(t, yh, color=col, lw=1.0, label=f"{v} (cold)")
            ax[1].plot(t, e, color=col, lw=0.9, label=v)
            diag["p053"][v] = {"e_at_min": {str(mm): float(e[int(mm * 60 / TS_S)]) for mm in (0, 5, 10, 20, 30, 45, 60)}}
            if m.cfg.drift:
                k = o.aux["kappa"][0, :n].double().numpy() / m.drift_net.kappa_max
                if m.has_q:                                   # effective gain kappa q after the cold start
                    k = k * np.exp(m.log_lambda * np.arange(n))
                ax[2].plot(t, k, color=col, lw=0.9, label=f"{v}: κ_eff/κ_max")
                ax[0].plot(t, o.aux["z"][0, :n].double().numpy(), color=col, lw=0.5, ls=":", label=f"{v}: z")
                ax[2].plot(t, o.aux["e"][0, :n].double().numpy() / 40.0, color=col, lw=0.9, ls="--",
                           label=f"{v}: e / 40 K")
        for lim, ls in ((5, ":"), (2.5, "--")):
            for sgn in (-1, 1):
                ax[1].axhline(sgn * lim, color="grey", lw=0.6, ls=ls)
        ax[0].set_ylabel("°C")
        ax[0].legend(fontsize=7, ncol=3)
        ax[0].set_title("profile 53 (pm +32 K above coolant at t = 0), cold init")
        ax[1].set_ylabel("robust error ŷ − med5(y) [K]")
        ax[1].legend(fontsize=7)
        ax[2].set_ylabel("drift gain / state")
        ax[2].legend(fontsize=7)
        ax[2].set_xlabel("time [min]")
        for a in ax:
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "p053_cold_recovery.png", dpi=110)
        plt.close(fig)

    # ---- profile 20 worst event, r_max 6 vs 10 K ---------------------------------------------------
    pair = [(v, load(name(v), root)) for v in ("default-e800", "v3")]
    pair = [(v, m) for v, m in pair if m is not None]
    if pair:
        i0, i1 = int(2.5 * 3600 / TS_S), int(3.4 * 3600 / TS_S)
        fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
        raw = data.raw[20]
        t = np.arange(raw.shape[0])[i0:i1] * TS_S / 3600
        ax[0].plot(t, raw[i0:i1, _COL["pm"]], "k", lw=1.2, label="pm measured")
        diag["p020"] = {}
        for (v, m), col in zip(pair, ("tab:gray", "tab:blue")):
            inp = prep(m, 20)
            preds, o, _ = predict_batch(m, [inp], "oracle-lsq", return_aux=True)
            y = inp.y[:, 0].astype(np.float64)
            e = preds[0][:, 0] - y
            r = o.corrections[0, :, 0].double().numpy()
            sp = o.y_lin[0, :, 0].double().numpy() - y
            ax[0].plot(t, preds[0][i0:i1, 0], color=col, lw=1.0, label=f"{v} (oracle)")
            ax[1].plot(t, e[i0:i1], color=col, lw=0.9, label=f"{v}: error")
            ax[2].plot(t, sp[i0:i1], color=col, lw=0.9, label=f"{v}: spine error y_lin − y")
            ax[3].plot(t, r[i0:i1] / m.cfg.r_max_k, color=col, lw=0.9, label=f"{v}: r̄_pm / r_max ({m.cfg.r_max_k:.0f} K)")
            j = int(np.argmax(np.abs(e[int(1200 / TS_S):]))) + int(1200 / TS_S)
            diag["p020"][v] = {"worst_after_burn_in_k": float(e[j]), "t_h": float(j * TS_S / 3600),
                               "correction_k": float(r[j]), "correction_frac": float(r[j] / m.cfg.r_max_k),
                               "spine_err_k": float(sp[j]), "window_max_abs_err": float(np.abs(e[i0:i1]).max()),
                               "window_max_corr_frac": float(np.abs(r[i0:i1]).max() / m.cfg.r_max_k)}
        a2 = ax[0].twinx()
        a2.plot(t, raw[i0:i1, _COL["motor_speed"]], color="tab:purple", lw=0.5, alpha=0.6)
        a2.set_ylabel("speed [rpm]", color="tab:purple")
        ax[0].legend(fontsize=7)
        ax[0].set_title("profile 20, worst oracle event (cool-down after 50 min at 5,750 rpm)")
        ax[1].axhline(0, color="k", lw=0.5)
        ax[3].axhline(1, color="r", lw=0.6, ls="--")
        ax[3].axhline(-1, color="r", lw=0.6, ls="--")
        ax[3].set_xlabel("time [h]")
        for a in ax[1:]:
            a.legend(fontsize=7)
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "p020_worst_event.png", dpi=110)
        plt.close(fig)

    # ---- per-start-class bars ----------------------------------------------------------------------
    runs = load_runs(root, "sfan__*__C__cold__dg-slew1__s*")
    order = ["default-e800", "v3", "v3-dense", "v3-drift30", "v3-drift10", "v3-drift5", "v3-drift5u", "v3-drift5u-r0",
             "v3-dense-drift5u", "v3-dense-drift5u-r0", "v3-coldtrain-bi-drift5u", "v3-s1", "v3-s2"]
    groups = {v: [r for r in runs if r.name.split("__")[1] == v] for v in order}
    groups = {v: rs for v, rs in groups.items() if rs}
    if groups:
        cats = [("warm 48", "test", 48), ("warm 53", "test", 53), ("near 16", "test", 16), ("near 20", "test", 20),
                ("near 60", "test", 60), ("sel 58", "hpo", 58), ("sel 71", "val", 71)]
        fig, ax = plt.subplots(figsize=(13, 4.5))
        w = 0.8 / len(groups)
        bars = {}
        for gi, (v, rs) in enumerate(groups.items()):
            means, stds = [], []
            for _, split, pid in cats:
                vals = []
                for r in rs:
                    df = r.per_profile
                    s = df[(df["split"] == split) & (df["profile_id"] == pid) & (df["target"] == "pm")]
                    vals += s["linf_robust_after_burn_in"].astype(float).tolist()
                means.append(np.mean(vals) if vals else np.nan)
                stds.append(np.std(vals) if len(vals) > 1 else 0.0)
            bars[v] = means
            ax.bar(np.arange(len(cats)) + gi * w, means, w, yerr=stds, label=f"{v} ({len(rs)} s)", capsize=2,
                   color=plt.cm.tab20(gi % 20))
        ax.set_xticks(np.arange(len(cats)) + 0.4 - w / 2)
        ax.set_xticklabels([c[0] for c in cats])
        ax.axhline(9.9, color="r", lw=0.7, ls="--", label="gate 9.9 K")
        ax.set_ylabel("cold-init pm robust L∞ after 20 min [K]")
        ax.legend(fontsize=7, ncol=3)
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(out / "start_class_bars.png", dpi=110)
        plt.close(fig)
        diag["start_class_bars"] = {v: dict(zip([c[0] for c in cats], m)) for v, m in bars.items()}

    # ---- attention vs speed (v3 attention runs) ------------------------------------------------------
    att = [load(f"sfan__v3__C__oracle__dg-slew1__s{s}", root) for s in (0, 1, 2)]
    att = [m for m in att if m is not None]
    if att:
        bins = [(0, 1000), (1000, 3000), (3000, 5000), (5000, 1e9)]
        fig, ax = plt.subplots(1, len(att), figsize=(4.5 * len(att), 3.6), squeeze=False)
        diag["attention_pm_by_speed"] = {}
        for si, m in enumerate(att):
            acc = {b: [] for b in bins}
            for pid in data.fold.test:
                inp = prep(m, pid)
                _, o, _ = predict_batch(m, [inp], "oracle-lsq", return_aux=True)
                A = o.aux["attn"][0, :, 0].double().numpy()          # [T, K] pm query
                spd = np.abs(data.raw[pid][:, _COL["motor_speed"]])
                for b in bins:
                    msk = (spd >= b[0]) & (spd < b[1])
                    if msk.any():
                        acc[b].append(A[msk])
            for b in bins:
                if acc[b]:
                    w_ = np.concatenate(acc[b]).mean(0)
                    ax[0, si].plot(np.arange(len(w_)), w_, marker="o", ms=3, label=f"{b[0]}-{b[1] if b[1] < 1e8 else 'max'} rpm")
                    diag["attention_pm_by_speed"].setdefault(f"s{si}", {})[str(b)] = w_.tolist()
            ax[0, si].set_xlabel("token k (fast -> slow pole)")
            ax[0, si].set_ylabel("mean pm attention")
            ax[0, si].set_title(f"v3 seed {si}")
            ax[0, si].legend(fontsize=7)
            ax[0, si].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "attention_v3.png", dpi=110)
        plt.close(fig)
    (out / "diagnostics.json").write_text(json.dumps(diag, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in diag.items() if k != "attention_pm_by_speed"}, indent=1, default=float)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
