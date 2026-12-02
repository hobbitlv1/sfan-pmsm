"""Step 16 (E1): train one GRU baseline under our protocol on one fold and write its run folder; step 17: the same for the LSTM sibling (``--config configs/model/lstm_ref.yaml``, ``model: lstm``); step 17: the raw-input causal TCN (``--config configs/model/tcn_cold.yaml`` or ``configs/model/tcn_oracle.yaml``,
``model: tcn``; whole-session training; the init is implied by the config, a different ``--init`` is refused).

Examples (venv active, from the repository root)::

    python -I scripts/16_gru_baseline.py --fold C --seed 0 --init oracle
    python -I scripts/16_gru_baseline.py --fold B_prime --seed 2 --init cold --device cuda --threads 1
    python -I scripts/16_gru_baseline.py --fold C --seed 0 --init oracle --print-name     # run folder name only
    python -I scripts/16_gru_baseline.py --fold A_prime --seed 1 --init cold --dry-run    # resolved spec, no training
    python -I scripts/15_gpu_jobs.py reports/runs/_matrix/step16_gru.jobs --script scripts/16_gru_baseline.py
    python -I scripts/16_gru_baseline.py --config configs/model/lstm_ref.yaml --fold C --seed 0 --init cold --dry-run
    python -I scripts/15_gpu_jobs.py reports/runs/_matrix/step17_lstm_ref.jobs --script scripts/16_gru_baseline.py
    python -I scripts/16_gru_baseline.py --config configs/model/tcn_oracle.yaml --fold C --seed 0 --dry-run
    python -I scripts/15_gpu_jobs.py reports/runs/_matrix/step17_tcn.jobs --script scripts/16_gru_baseline.py

The frozen recipe and the readings this code fixes are in the docstring of ``thermal.train.gru_runner``; the values in
``configs/model/gru_ref.yaml``. One run = one training of one start (``--init oracle`` or ``--init cold``), written to
``<runs-root>/<model>__<variant>__<fold>__<init>__dg-slew1__s<seed>/`` (``model`` and ``variant`` of the config: e.g.
``gru__ref__...``, ``lstm__ref__...``, ``lstm__hpo07__...``, ``tcn__cold__C__cold__...``, ``tcn__oracle__C__oracle__...``;
the dry run's ``param_counts`` of a TCN carries its receptive field); ``done.json`` (written last) lists that folder only. A
run whose folder already holds a ``done.json`` is refused ("skip (done)"; a failed run: delete its folder to rerun).
the specification (the step-12 transfer datasets): ``--dataset rwth --version {A,S1}`` or ``--dataset hust`` (version hust4)
trains the same recipe file on the RWTH ``paper`` / HUST ``released`` fold (the fold is implied; ``--fold`` may repeat it),
with the set's phi, outputs and the 2 K/step de-glitch (module docstring X1-X4 of ``thermal.train.gru_runner``); the run
folder is ``<model>__<variant>__<tag>__<init>__dg-slew2__s<seed>`` with tag rwthA / rwthS1 / hust4, e.g.::

    python -I scripts/16_gru_baseline.py --dataset rwth --version S1 --seed 0 --init oracle --device cpu --threads 1
    python -I scripts/16_gru_baseline.py --config configs/model/tcn_cold.yaml --dataset hust --seed 2 --dry-run
    python -I scripts/15_gpu_jobs.py reports/runs/_matrix/step17_transfer_rwth.jobs --script scripts/16_gru_baseline.py \
        --device cpu --parallel 3 --threads 1

Standard output is not copied into the run folder by this script: ``scripts/15_gpu_jobs.py`` redirects every job's
stdout / stderr to ``<run folder>/stdout.txt``. The closing summary prints no test number (validation score only).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# a non-UTF-8 console (cp1252 on Windows; -I ignores PYTHONUTF8) must not kill a run: characters the console cannot
# encode are printed as '?' (reports and logs written to files keep theirs)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/model/gru_ref.yaml"
FOLDS = ("C", "A_prime", "B_prime")
TRANSFER_FOLDS = ("paper", "released")                   # the specification (implied by --dataset; checked when given)
DATASETS = ("measures_v2", "rwth", "hust")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG,
                    help="GRU / LSTM / TCN YAML (default: configs/model/gru_ref.yaml; the LSTM: configs/model/lstm_ref.yaml; "
                         "the TCN: configs/model/tcn_cold.yaml or configs/model/tcn_oracle.yaml)")
    ap.add_argument("--fold", default=None, choices=list(FOLDS + TRANSFER_FOLDS),
                    help="measures_v2: C (default) | A_prime | B_prime; a transfer set implies its fold (plan §37.5)")
    ap.add_argument("--dataset", default="measures_v2", choices=list(DATASETS),
                    help="measures_v2 (default) or a step-12 transfer dataset (plan §37.5)")
    ap.add_argument("--version", default=None, choices=["A", "S1", "hust4"],
                    help="transfer version: rwth A (default) | S1; hust hust4 (default)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, choices=["oracle", "cold"],
                    help="start (default: the config's, oracle for the GRU / LSTM; a TCN config implies its own)")
    ap.add_argument("--epochs", type=int, default=None, help="epoch cap (default: the config's, 800)")
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"], help="training device (default: cpu)")
    ap.add_argument("--threads", type=int, default=None, help="torch / OMP / MKL threads (default: the config's, 1)")
    ap.add_argument("--runs-root", default=str(REPO / "reports" / "runs"))
    ap.add_argument("--print-name", action="store_true", help="print the run folder name and exit")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved spec and parameter counts, no training")
    args = ap.parse_args(argv)

    import yaml

    from thermal.train.fold_data import DeglitchSpec
    from thermal.train.logging import run_complete, run_failed, run_name

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO / cfg_path
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    init = args.init or str(cfg.get("init", "oracle"))
    transfer = args.dataset != "measures_v2"
    if not transfer:
        if args.version is not None or args.fold in TRANSFER_FOLDS:
            raise SystemExit("--version and the folds paper / released belong to a transfer dataset (--dataset)")
        args.fold = args.fold or "C"
        dgc = dict(cfg.get("deglitch", {}))
        dg = DeglitchSpec(str(dgc.get("mode", "slew")), int(dgc.get("window", 5)), float(dgc.get("max_step_k", 1.0)))
        slot = args.fold
    else:                                                # the set's tag in the fold slot, its de-glitch
        from thermal.train.gru_runner import transfer_overrides, transfer_set

        try:
            tset = transfer_set(args.dataset, args.version)
            transfer_overrides(tset.dataset, tset.version, args.fold)
        except ValueError as e:
            raise SystemExit(str(e))
        dg, slot = tset.dg, tset.tag
    name = run_name([str(cfg.get("model", "gru")), str(cfg.get("variant", "ref")), slot, init, dg.tag,
                     f"s{args.seed}"])
    if args.print_name:                                  # no torch import: the job launcher calls this per job
        print(name)
        return 0
    run_dir = Path(args.runs_root) / name
    if run_complete(run_dir):
        print(f"skip (done) {name}", flush=True)
        return 0
    if run_failed(run_dir):
        print(f"skip (FAILED earlier; delete the folder to rerun) {name}", flush=True)
        return 1
    threads = int(args.threads if args.threads is not None else cfg.get("train", {}).get("num_threads", 1))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # before the first torch import
        os.environ.setdefault(var, str(threads))
    # deterministic cuBLAS for the cuDNN GRU (seed_everything requests deterministic algorithms; no effect on the CPU)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    from thermal.train.gru_runner import build_model, load_spec, run_gru

    ov: dict = {"fold": args.fold, "seed": args.seed, "init": init, "threads": threads}
    if transfer:
        ov.update({"dataset": tset.dataset, "version": tset.version})
    if args.epochs is not None:
        ov["epochs"] = args.epochs
    if args.device is not None:
        ov["device"] = args.device
    spec = load_spec(cfg_path, **ov)
    if spec.primary_name != name:
        raise SystemExit(f"run name mismatch: {spec.primary_name} vs {name}")
    if args.dry_run and transfer:                        # the specification
        from thermal.data import external
        from thermal.train.gru_runner import transfer_param_counts

        fold = external.load_folds(tset.dataset)[tset.fold]
        counts = build_model(spec).param_count()
        print(json.dumps({"run": name, "spec": spec.as_dict(), "param_counts": counts,
                          "expected_counts": transfer_param_counts(spec), "transfer": tset.tag,
                          "n_train_sessions": len(fold.train), "val_ids": list(fold.val), "test_ids": list(fold.test),
                          "hpo_ids": list(fold.hpo), "runs_root": str(args.runs_root)}, indent=1))
        return 0
    if args.dry_run:
        from thermal.data.packing import fold_ids

        counts = build_model(spec).param_count()
        print(json.dumps({"run": name, "spec": spec.as_dict(), "param_counts": counts,
                          "n_train_sessions": len(fold_ids(spec.fold, "train")),
                          "val_ids": list(fold_ids(spec.fold, "val")), "runs_root": str(args.runs_root)}, indent=1))
        return 0

    t0 = time.perf_counter()
    print(f"spec: {json.dumps(spec.as_dict())}", flush=True)
    res = run_gru(spec, runs_root=args.runs_root, log=lambda m: print(m, flush=True), model_cfg=cfg)
    met = res[spec.init]
    print(json.dumps({"run": name, "wall_s": round(time.perf_counter() - t0, 1), "best_epoch": met["best_epoch"],
                      "best_val_score": met["best_val_score"], "epochs_run": met["epochs_run"],
                      "stopped_early": met["stopped_early"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
