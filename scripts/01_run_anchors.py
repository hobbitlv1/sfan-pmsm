"""Step 1: fit / train one anchor model on one fold and write ``reports/runs/<run_name>/``.

Examples (venv active, from the repository root)::

    python -I scripts/01_run_anchors.py --model ridge_foster --variant hammerstein --fold C
    python -I scripts/01_run_anchors.py --model ridge_foster --variant wiener --fold C --deglitch slew
    python -I scripts/01_run_anchors.py --model ewma_ols --variant f63 --fold C --deglitch median5+slew
    python -I scripts/01_run_anchors.py --model ewma_tcn --fold C --seed 0
    python -I scripts/01_run_anchors.py --model tnn --fold C --seed 0 --init oracle
    python -I scripts/01_run_anchors.py --model tnn --fold A_prime --seed 0 --init cold --epochs 60
    python -I scripts/01_run_anchors.py --model ewma_tcn --fold B_prime --seed 2 --init cold --deglitch slew \
        --refuse-existing                    # step 17: ewma_tcn__tpel__B_prime__cold__dg-slew1__s2

Model configs: ``configs/model/{ridge_foster,ewma_ols,ewma_tcn_baseline,tnn_ref}.yaml``; command-line
flags override them. ``--deglitch`` applies the causal coolant/ambient de-glitch to every profile.

the specification: ``--dataset hust`` runs the EWMA-TCN (the step-1 YAML unchanged) on the HUST ``released`` fold with the
step-12 contracts (de-glitch slew 2 K/step, input saturation; the fold, the de-glitch and the init label ``cold`` are
implied; ``--fold`` / ``--deglitch`` are refused) -> ``ewma_tcn__tpel__hust4__cold__dg-slew2__s<seed>``; ``--dataset rwth``
is refused (RWTH logs no voltages: the class is not applicable). The closing line prints validation facts only::

    python -I scripts/01_run_anchors.py --model ewma_tcn --dataset hust --seed 0 --refuse-existing
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from thermal.data.load import REPO_ROOT
from thermal.train.fold_data import DeglitchSpec

CONFIGS = {
    "ridge_foster": "configs/model/ridge_foster.yaml",
    "ewma_ols": "configs/model/ewma_ols.yaml",
    "ewma_tcn": "configs/model/ewma_tcn_baseline.yaml",
    "tnn": "configs/model/tnn_ref.yaml",
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--config", default=None, help="model YAML (default: configs/model/<model>.yaml)")
    ap.add_argument("--variant", default=None, help="ridge_foster: hammerstein|wiener; ewma_ols: f63|f108")
    ap.add_argument("--fold", default="C", choices=["C", "A_prime", "B_prime", "D"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, choices=["oracle", "cold"],
                    help="tnn: the start; ewma_tcn: 'cold' labels the stateless model's run in the cold class (step 17; "
                         "same computation as the step-1 default label 'na')")
    ap.add_argument("--deglitch", default="none", choices=["none", "median5", "slew", "median5+slew"])
    ap.add_argument("--deglitch-window", type=int, default=5)
    ap.add_argument("--max-step", type=float, default=1.0, help="slew limit [K/step]")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default=None, choices=["cpu", "mps"])
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--tag", default="", help="suffix appended to the de-glitch part of the run name")
    ap.add_argument("--runs-root", default=str(REPO_ROOT / "reports" / "runs"))
    ap.add_argument("--refuse-existing", action="store_true",
                    help="trained models: stop before any work when the run folder exists (a run is made once)")
    ap.add_argument("--dataset", default="measures_v2", choices=["measures_v2", "hust", "rwth"],
                    help="plan §37.5: hust = the EWMA-TCN on the HUST transfer set hust4 (rwth: not applicable)")
    ap.add_argument("--print-name", action="store_true", help="print the run folder name and exit (plan §37.5 jobs)")
    args = ap.parse_args(argv)
    if args.dataset != "measures_v2":
        return _transfer(args)
    if args.print_name:
        raise SystemExit("--print-name belongs to the transfer runs (--dataset hust)")

    cfg_path = Path(args.config or REPO_ROOT / CONFIGS[args.model])
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if args.variant:
        cfg["variant"] = args.variant
    dg = DeglitchSpec(args.deglitch, args.deglitch_window, args.max_step)
    t0 = time.perf_counter()
    if args.model in ("ridge_foster", "ewma_ols"):
        from thermal.train.anchors import run_closed_form

        res = run_closed_form(cfg, args.fold, dg, runs_root=args.runs_root, tag=args.tag)
    else:
        from thermal.train.anchors import run_trained

        train = cfg.setdefault("train", {})
        if args.epochs is not None:
            train["epochs"] = args.epochs
        if args.device is not None:
            train["device"] = args.device
        if args.threads is not None:
            train["num_threads"] = args.threads
        if args.init is not None:
            cfg["init"] = args.init
        res = run_trained(cfg, args.fold, args.seed, dg, runs_root=args.runs_root, tag=args.tag,
                          refuse_existing=args.refuse_existing)
    pm = res["splits"]["test"]["pm"]["metrics"]
    print(json.dumps({
        "run": res["run_name"], "wall_s": round(time.perf_counter() - t0, 1),
        "test_pm_mse_mean": round(pm["mse"]["mean"], 3), "test_pm_linf_max": round(pm["linf"]["max"], 3),
        "test_pm_linf_robust_after_burn_in_max": round(pm["linf_robust_after_burn_in"]["max"], 3),
    }))
    return 0


def _transfer(args: argparse.Namespace) -> int:
    """the specification: the EWMA-TCN on the HUST transfer set (validation facts printed, never a test number)."""
    if args.dataset == "rwth":
        raise SystemExit("plan §37.5: the EWMA-TCN is not applicable to RWTH (no voltages logged; its 12 TPEL inputs "
                         "do not exist there)")
    if args.model != "ewma_tcn":
        raise SystemExit("plan §37.5: --dataset hust runs the EWMA-TCN only")
    if args.fold != "C" or args.deglitch != "none" or args.tag or args.variant:
        raise SystemExit("--fold / --deglitch / --tag / --variant are implied by the transfer set (plan §37.5)")
    if args.init not in (None, "cold"):
        raise SystemExit("the transfer EWMA-TCN is a cold-class row (--init cold)")
    cfg_path = Path(args.config or REPO_ROOT / CONFIGS[args.model])
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["init"] = "cold"
    train = cfg.setdefault("train", {})
    if args.epochs is not None:
        train["epochs"] = args.epochs
    if args.device is not None:
        train["device"] = args.device
    if args.threads is not None:
        train["num_threads"] = args.threads
    from thermal.train.anchors import run_trained_transfer, transfer_ewma_tcn_name

    if args.print_name:
        print(transfer_ewma_tcn_name(cfg, "hust4", args.seed))
        return 0
    t0 = time.perf_counter()
    res = run_trained_transfer(cfg, "hust4", args.seed, runs_root=args.runs_root,
                               refuse_existing=args.refuse_existing)
    print(json.dumps({"run": res["run_name"], "wall_s": round(time.perf_counter() - t0, 1),
                      "best_epoch": res["best_epoch"], "best_val_score": res["best_val_score"],
                      "epochs_run": res["epochs_run"], "stopped_early": res["stopped_early"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
