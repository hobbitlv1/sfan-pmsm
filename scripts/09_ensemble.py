"""Steps 9a / 9d: seed ensembles of the default model per fold (no training; the specification step 9, §27).

Per fold the members are V1 seeds of ``configs/model/sfan_v3d.yaml`` (fold C: the step-3 runs
``sfan__v3-dense__C__*__s<seed>``; folds A'/B': ``sfan__v3d-v1__<fold>__*__s<seed>`` of ``scripts/09_run_matrix.sh``;
seeds 3-4 trained on the RTX 5060 Ti PC with CUDA). For every init protocol whose member folders
exist (oracle = lsq rule, oracle-run, oracle-run-steady, oracle-pm, cold) the script

1. re-evaluates every member from its ``preds.npz`` (consistency check: equals the run's metrics.json),
2. evaluates the M-of-M ensemble mean and every k-of-M sub-ensemble for k = M-1 ... 2 (``thermal.eval.ensemble.
   analyse_members``; B' also at 0.25 Hz),
3. writes ensemble run folders ``reports/runs/ens__<arm>-m<seeds>__<fold>__<init>__dg-slew1`` (config.yaml,
   metrics.json, per_profile.csv, preds.npz; the M-of-M ensembles only) and the JSON.

Default ``--seeds 0 1 2`` = step 9a (``reports/step9a_ensemble.json``, folders ``ens__{v3-dense,v3d-v1}-m012__*``;
unchanged). Any other seed set (step 9d) requires every listed seed to be finished, adds the ``extras`` (worst samples
of every member and sub-ensemble, the exact subset-mean curve ``mse_vs_k``, member training metadata, a config check)
and writes ``reports/step9d_ensemble<M>.json`` unless ``--out`` is given. ``scripts/09_ensemble5_report.py`` renders
the step-9d tables and figures from that JSON.

    python -I scripts/09_ensemble.py                                    # step 9a: every fold, seeds 0 1 2
    python -I scripts/09_ensemble.py --folds C A_prime                  # a subset
    python -I scripts/09_ensemble.py --seeds 0 1 2 3 4 --arm v3d-v1     # step 9d: 5 seeds, ens__v3d-v1-m01234__*
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from thermal.data.load import REPO_ROOT, TARGET_COLUMNS
from thermal.eval import ensemble as ens
from thermal.eval.evaluate import write_run
from thermal.train.fold_data import DeglitchSpec, load_fold_data
from thermal.train.logging import RunDir, _jsonable, run_complete

# a non-UTF-8 console (cp1252 on Windows; -I ignores PYTHONUTF8) must not kill a run: characters the console cannot
# encode are printed as '?' (reports and logs written to files keep theirs)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

RUNS = REPO_ROOT / "reports" / "runs"
#: fold -> (arm label, run-name template with {init} and {seed}, default member seeds)
MEMBERS: dict[str, tuple[str, str, tuple[int, ...]]] = {
    "C": ("v3-dense", "sfan__v3-dense__C__{init}__dg-slew1__s{seed}", (0, 1, 2)),
    "A_prime": ("v3d-v1", "sfan__v3d-v1__A_prime__{init}__dg-slew1__s{seed}", (0, 1, 2)),
    "B_prime": ("v3d-v1", "sfan__v3d-v1__B_prime__{init}__dg-slew1__s{seed}", (0, 1, 2)),
}
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)
DECIMATE: dict[str, dict[str, int]] = {"B_prime": {"test": 8}}
PARAMS, N_STATE = 1355, 73
#: config keys that may differ between seeds of one arm (everything else must match caveat)
CONFIG_FREE_KEYS: tuple[str, ...] = ("seed", "device", "threads", "num_threads", "command")


def splits_of(summary: dict[str, Any]) -> list[str]:
    return ens.splits_of(summary)


def default_out(seeds: tuple[int, ...], extras: bool = False) -> Path:
    """step9a_ensemble.json for the default seeds without extras (the step-9a output), step9d_ensemble<M>.json
    otherwise (so ``--extras`` never rewrites the step-9a JSON)."""
    step9a = tuple(seeds) == DEFAULT_SEEDS and not extras
    return REPO_ROOT / "reports" / ("step9a_ensemble.json" if step9a else f"step9d_ensemble{len(seeds)}.json")


def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(d, dict):
        return {prefix: d}
    out: dict[str, Any] = {}
    for k, v in d.items():
        out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    return out


def config_check(run_dirs: dict[int, Path]) -> dict[str, Any]:
    """Compare the config.yaml of the members: keys whose values differ (outside ``CONFIG_FREE_KEYS``) and keys that
    only some members have (later code added defaults), with their values."""
    flat = {s: _flatten(yaml.safe_load((p / "config.yaml").read_text(encoding="utf-8")) or {})
            for s, p in run_dirs.items()}
    keys = sorted(set().union(*(set(f) for f in flat.values())))
    differ: dict[str, dict[int, Any]] = {}
    partial: dict[str, dict[int, Any]] = {}
    free: dict[str, dict[int, Any]] = {}
    for k in keys:
        vals = {s: f[k] for s, f in flat.items() if k in f}
        if len(vals) < len(flat):
            partial[k] = vals
        elif len({json.dumps(v, sort_keys=True, default=str) for v in vals.values()}) > 1:
            (free if k.split(".")[-1] in CONFIG_FREE_KEYS else differ)[k] = vals
    return {"differing_keys": differ, "keys_missing_in_some_members": partial, "expected_differences": free}


def member_info(run_dir: Path) -> dict[str, Any]:
    """Training metadata of one member (oracle folder: device, epochs, early stop, best epoch, wall time)."""
    met = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    spec = cfg.get("spec", {})
    return {"device": spec.get("device", "cpu"), "threads": spec.get("threads"),
            **{k: met.get(k) for k in ("best_epoch", "epochs_run", "stopped_early", "best_val_score", "train_time_s",
                                       "weights")}}


def analyse_fold(fold: str, write_runs: bool = True, log=print, seeds: tuple[int, ...] | None = None,
                 arm: str | None = None, extras: bool = False) -> dict[str, Any] | None:
    member_arm, tmpl, default_seeds = MEMBERS[fold]
    seeds = tuple(default_seeds if seeds is None else seeds)
    strict = seeds != tuple(default_seeds)
    label = arm or member_arm
    done = [s for s in seeds if run_complete(RUNS / tmpl.format(init="oracle", seed=s), warn=True)]
    if strict and len(done) < len(seeds):
        raise FileNotFoundError(f"[{fold}] seeds {sorted(set(seeds) - set(done))} not finished (no done.json, or a "
                                f"failed run)")
    if len(done) < 2:
        log(f"[{fold}] only {len(done)} finished member(s) -> skipped")
        return None
    data = load_fold_data(fold, DeglitchSpec("slew", 5, 1.0))
    evals = data.evals
    dec = DECIMATE.get(fold)
    out: dict[str, Any] = {"arm": label, "members": done, "runs": [tmpl.format(init="oracle", seed=s) for s in done],
                           "start_class": {int(p.pid): p.start_class for p in evals},
                           "split_of": {int(p.pid): p.split for p in evals},
                           "mcu_cost": {f"{m}": ens.mcu_cost(m, PARAMS, N_STATE)
                                        for m in range(1, max(3, len(done)) + 1)}, "inits": {}}
    if extras:
        oracle_dirs = {s: RUNS / tmpl.format(init="oracle", seed=s) for s in done}
        out["member_arm"] = member_arm
        out["member_info"] = {s: member_info(p) for s, p in oracle_dirs.items()}
        out["config_check"] = config_check(oracle_dirs)
    key_all = ens.subset_key(done)
    for init in ens.INIT_TAGS:
        if not all((RUNS / tmpl.format(init=init, seed=s) / "preds.npz").exists() for s in done):
            log(f"[{fold} {init}] member folders missing -> skipped")
            continue
        t0 = time.perf_counter()
        members = {s: ens.member_yhat(ens.load_preds(RUNS / tmpl.format(init=init, seed=s))) for s in done}
        recorded = {s: json.loads((RUNS / tmpl.format(init=init, seed=s) / "metrics.json").read_text())
                    ["splits"]["test"]["pm"]["pooled"]["mse"] for s in done}
        r = ens.analyse_members(members, evals, dec, recorded, extras=extras)
        if write_runs:
            yh = ens.ensemble_mean([members[s] for s in done])
            name = f"ens__{label}-{key_all}__{fold}__{init}__dg-slew1"
            run = RunDir(name, RUNS)
            meta = {"run_name": name, "group": name, "model": "ensemble", "variant": label, "fold": fold,
                    "init": init, "members": [tmpl.format(init=init, seed=s) for s in done],
                    "combine": "mean of member outputs (each member with its own state)",
                    "n_params": PARAMS * len(done), "n_state": N_STATE * len(done)}
            if extras:
                meta["member_devices"] = {s: out["member_info"][s]["device"] for s in done}
            write_run(run, meta, {"members": meta["members"], "fold": fold, "init": init,
                                  "command": " ".join(sys.argv)}, yh, [p for p in evals if p.pid in yh],
                      TARGET_COLUMNS, dec)
        r["time_s"] = time.perf_counter() - t0
        out["inits"][init] = r
        eM = r["ensembles"].get(key_all, {}).get("test", {})
        sm = r["seed_mean_std"]["test"]
        log(f"[{fold} {init}] seeds pooled MSE {sm['pooled_mse'][0]:.3f} ± {sm['pooled_mse'][1]:.3f}, L∞ "
            f"{sm['linf_max'][0]:.2f} ± {sm['linf_max'][1]:.2f}  | ensemble {len(done)} "
            f"{eM.get('pooled_mse', np.nan):.3f} / {eM.get('linf_max', np.nan):.2f}  "
            f"(consistency {r['consistency_max_abs_dmse']:.1e})")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", nargs="*", default=list(MEMBERS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS),
                    help="member seeds (default 0 1 2 = step 9a; any other set must be finished on every fold)")
    ap.add_argument("--arm", default=None,
                    help="arm label of the ensemble run folders (default: the members' arm, v3-dense on fold C)")
    ap.add_argument("--out", default=None, help="JSON (default: step9a_ensemble.json for seeds 0 1 2 without "
                                                "--extras, else step9d_ensemble<M>.json)")
    ap.add_argument("--extras", action="store_true", help="worst samples, mse_vs_k, member metadata (on by default "
                                                          "for a non-default seed set)")
    ap.add_argument("--no-runs", action="store_true", help="do not write the ensemble run folders")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = tuple(args.seeds)
    extras = args.extras or seeds != DEFAULT_SEEDS
    outp = Path(args.out) if args.out else default_out(seeds, extras)
    res: dict[str, Any] = {}
    if outp.exists():
        res = json.loads(outp.read_text(encoding="utf-8"))
    for fold in args.folds:
        r = analyse_fold(fold, not args.no_runs, log=lambda m: print(m, flush=True), seeds=seeds, arm=args.arm,
                         extras=extras)
        if r is not None:
            res[fold] = r
    if extras:
        res["meta"] = {"seeds": list(seeds), "arm": args.arm, "command": " ".join(sys.argv),
                       "caveat": "members trained on different hardware: see member_info.device per fold (seeds 0-2 "
                                 "on the M4 CPU, seeds 3-4 on the RTX 5060 Ti with CUDA; same code and config; CPU vs "
                                 "CUDA agreed to 1e-4 K over 55 epochs, plan §29-30)"}
    outp.write_text(json.dumps(_jsonable(res), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
