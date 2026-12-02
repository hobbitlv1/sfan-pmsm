"""Step 3: warm-start probes and drift / observer diagnostics of finished SFAN runs -> ``<run>/probe.json``.

    python -I scripts/03_probe.py                          # every step-3 primary run folder without probe.json
    python -I scripts/03_probe.py --runs sfan__v3__C__oracle__dg-slew1__s0 --force

Per run (primary ``oracle`` folder; the model is ``model.pt``):

* ``recovery``: cold-init start transients of the test profiles (from the cold folder's preds.npz): time until
  the robust pm error |yhat - med5(y)| (spike steps 0) stays below 5 K / 2.5 K for the rest of the profile, the
  error at t = 0 and at 20 min; the same for the oracle folder.
* ``restart``: synthetic warm starts on the selection profiles (58, 71; no test data): the model is cold-started at
  t0 = 30 / 60 / 90 / 120 min inside the profile (rotor hot, state at T_b(t0)); robust L-inf after the 20-min
  burn-in and recovery times (``sfan_runner.restart_probe``). An addition to the plan's {58, 71} rule.
* ``drift`` (drift models): per held-out profile under cold init, the gain statistics kappa / kappa_max (mean, p5,
  p50, p95; 'init' schedule: the effective gain kappa q), the steady-state blend fraction f = kappa / (kappa + 1 -
  lambda) (share of the static pseudo-measurement in the output for a slow error), both also over the first 30 min, the pseudo-measurement alone vs pm (RMSE, L-inf, robust
  L-inf after burn-in) next to the model's own error, |e| percentiles, and kappa / kappa_max by speed bin.
* ``observer`` (S2): gate statistics and stator innovation (RMSE, max) per profile under cold init.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from thermal.data.features import physical_scaling_stats
from thermal.data.load import COLUMNS
from thermal.models.sfan import SFAN, SFANConfig
from thermal.train.fold_data import DeglitchSpec, load_fold_data
from thermal.train.logging import RUNS_DIR, run_complete
from thermal.train.sfan_runner import BURN_IN_S, TS_S, predict_batch, prepare_with_sensors, recovery_time_s, \
    restart_probe, robust_error

# a non-UTF-8 console (cp1252 on Windows; -I ignores PYTHONUTF8) must not kill a run: characters the console cannot
# encode are printed as '?' (reports and logs written to files keep theirs)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

RESTART_PROFILES = (58, 71)
RESTART_T0_S = (1800.0, 3600.0, 5400.0, 7200.0)
SPEED_BINS = ((0, 500), (500, 2000), (2000, 4000), (4000, 1e9))
_COL = {c: i for i, c in enumerate(COLUMNS)}


def load_model(run_dir: Path) -> SFAN:
    ck = torch.load(run_dir / "model.pt", weights_only=False)
    m = SFAN(SFANConfig.from_dict(ck["config"]))
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def transient(y: np.ndarray, yh: np.ndarray) -> dict:
    e = robust_error(y, yh)
    nb = int(BURN_IN_S / TS_S)
    return {"recovery_5k_s": recovery_time_s(e, 5.0), "recovery_2p5k_s": recovery_time_s(e, 2.5),
            "e0_k": float(yh[0] - y[0]), "e_20min_k": float(e[min(nb, len(e) - 1)]),
            "linf_robust_after_burn_in": float(np.abs(e[nb:]).max()) if len(e) > nb else float("nan")}


def _stats(x: np.ndarray) -> dict:
    return {"mean": float(np.mean(x)), "p5": float(np.percentile(x, 5)), "p50": float(np.percentile(x, 50)),
            "p95": float(np.percentile(x, 95)), "max": float(np.max(x))}


def probe(run_dir: Path, data, stats) -> dict:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    spec = cfg["spec"]
    model = load_model(run_dir)
    mc = model.cfg
    out: dict = {"run": run_dir.name, "variant": spec["variant"], "seed": spec["seed"], "recovery": {}, "restart": []}
    slew = float(spec.get("sensor_slew_k", 1.0))

    def prep(pid: int):
        return prepare_with_sensors(data.raw[pid], pid, stats, tuple(mc.extra_phi_names), mc.sensor_scale_c, slew)

    for tag in ("cold", "oracle"):
        d = run_dir.parent / run_dir.name.replace("__oracle__", f"__{tag}__")
        if not (d / "preds.npz").exists():
            continue
        with np.load(d / "preds.npz") as z:
            for key in z.files:
                if not key.endswith("/yhat") or not key.startswith("test/"):
                    continue
                pid = int(key.split("/")[1][1:])
                y = z[key.replace("/yhat", "/y")][:, 0]
                out["recovery"].setdefault(tag, {})[str(pid)] = transient(y, z[key][:, 0])
    for pid in RESTART_PROFILES:
        if pid in data.raw:
            out["restart"] += restart_probe(model, prep(pid), RESTART_T0_S, slew)
    if mc.drift or mc.observer:
        pids = list(data.fold.test) + list(data.fold.val) + list(data.fold.hpo)
        inputs = [prep(p) for p in pids]
        preds, o, b = predict_batch(model, inputs, "cold", slew, return_aux=True)
        lam1 = 1.0 - math.exp(model.log_lambda) if mc.drift else float("nan")
        out["drift" if mc.drift else "observer"] = {}
        for i, (pid, inp) in enumerate(zip(pids, inputs)):
            n = inp.length
            y = inp.y[:, 0].astype(np.float64)
            speed = np.abs(data.raw[pid][:, _COL["motor_speed"]])
            rec: dict = {"model_rmse_k": float(np.sqrt(np.mean((preds[i][:, 0] - y) ** 2))),
                         "model_linf_robust_after_burn_in": float(np.abs(robust_error(y, preds[i][:, 0])[
                             int(BURN_IN_S / TS_S):]).max())}
            if mc.drift:
                k = o.aux["kappa"][i, :n].double().numpy()
                kmax = model.drift_net.kappa_max
                z = o.aux["z"][i, :n].double().numpy()
                e = o.aux["e"][i, :n].double().numpy()
                if model.has_q:                      # effective gain kappa * q, q = r^t after the cold start
                    k = k * np.exp(model.log_lambda * np.arange(n))
                f = k / (k + lam1)
                ez = robust_error(y, z)
                n30 = min(n, int(1800 / TS_S))
                rec.update({"kappa_frac": _stats(k / kmax), "blend_f": _stats(f), "share_f_gt_0p5": float((f > 0.5).mean()),
                            "kappa_frac_first30": _stats(k[:n30] / kmax), "blend_f_first30": _stats(f[:n30]),
                            "z_rmse_k": float(np.sqrt(np.mean((z - y) ** 2))), "z_linf_k": float(np.abs(z - y).max()),
                            "z_linf_robust_after_burn_in": float(np.abs(ez[int(BURN_IN_S / TS_S):]).max()),
                            "abs_e": _stats(np.abs(e)),
                            "kappa_frac_by_speed": {f"{lo}-{hi if hi < 1e8 else 'max'}": (
                                float((k / kmax)[(speed >= lo) & (speed < hi)].mean()) if ((speed >= lo) & (speed < hi)).any()
                                else None) for lo, hi in SPEED_BINS}})
            else:
                obs = o.aux["obs"][i, :n].double().numpy()
                rec.update({"gate": _stats(obs[:, 0]), "innovation_rmse_k": float(np.sqrt(np.mean(obs[:, 1] ** 2))),
                            "innovation_max_k": float(np.abs(obs[:, 1]).max()),
                            "innovation_first_20min_max_k": float(np.abs(obs[:int(BURN_IN_S / TS_S), 1]).max())})
            out["drift" if mc.drift else "observer"][str(pid)] = rec
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None, help="primary run folders (default: every step-3 run)")
    ap.add_argument("--root", default=str(RUNS_DIR))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    root = Path(args.root)
    if args.runs:
        runs = [root / r for r in args.runs]
    else:
        runs = sorted(d for d in root.glob("sfan__*__C__oracle__dg-slew1__s*")
                      if run_complete(d, warn=True) and (d.name.split("__")[1].startswith("v3")
                                                         or d.name.split("__")[1] in ("default-e800",)
                                                         or "drift" in d.name or "-s2" in d.name))
    data = None
    stats = physical_scaling_stats()
    for d in runs:
        if (d / "probe.json").exists() and not args.force:
            continue
        if data is None:
            cfg = yaml.safe_load((d / "config.yaml").read_text())["spec"]
            data = load_fold_data(cfg["fold"], DeglitchSpec(cfg["deglitch"], 5, cfg["deglitch_max_step_k"]))
        res = probe(d, data, stats)
        (d / "probe.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
        rec = res["recovery"].get("cold", {}).get("53", {})
        rs = [r["linf_robust_after_burn_in"] for r in res["restart"]]
        print(f"{d.name}: 53 cold recovery 5K {rec.get('recovery_5k_s', float('nan')) / 60:.1f} min, 2.5K "
              f"{rec.get('recovery_2p5k_s', float('nan')) / 60:.1f} min; restart probe robust L∞ mean "
              f"{np.mean(rs) if rs else float('nan'):.2f} K", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
