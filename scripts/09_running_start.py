"""Step 9a / the specification (b): evaluate the finished models under the **running-start** oracle rule (evaluation only).

For every finished run of the listed arms (default: the V1 headline runs of folds C, A', B' and the A'/B' train+val
runs) the model is re-evaluated on every held-out profile with the state override
``thermal.train.sfan_runner.running_start_state`` and written as extra run folders of the step-1 convention:

    reports/runs/<arch>__<variant>__<fold>__oracle-run__dg-slew1__s<seed>         declared rule: loss states at the
                                                                                    steady state of the t = 0 operating
                                                                                    point (s_k,j = P_j(0)), boundary
                                                                                    states lsq-fitted to the four
                                                                                    measured temperatures, cbar = 0
    reports/runs/<arch>__<variant>__<fold>__oracle-run-steady__dg-slew1__s<seed>   + the correction low-pass at its
                                                                                    steady value (damped fixed point)

(B' test also at 0.25 Hz.) No weights change; model.pt / learned_constants.json / log.csv are copied from the primary
folder. ``--check`` prints the fold-C start transient of profile 53 under every rule.

    python -I scripts/09_running_start.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

import numpy as np
import torch

from thermal.data.features import physical_scaling_stats
from thermal.data.load import REPO_ROOT, TARGET_COLUMNS
from thermal.eval.evaluate import write_run
from thermal.train.fold_data import load_fold_data
from thermal.train.logging import RunDir, run_complete
from thermal.train.sfan_runner import (FOLD_DECIMATE, _load_base, base_spec_of, predict_running_start,
                                       prepare_with_sensors)

RUNS = REPO_ROOT / "reports" / "runs"
RULES = {"oracle-run": False, "oracle-run-steady": True}
DEFAULT_RUNS = ([f"sfan__v3-dense__C__oracle__dg-slew1__s{s}" for s in range(3)]
                + [f"sfan__v3d-v1__{f}__oracle__dg-slew1__s{s}" for f in ("A_prime", "B_prime") for s in range(3)]
                + [f"sfan__v3d-v1-trainval__{f}__oracle__dg-slew1__s0" for f in ("A_prime", "B_prime")])


def evaluate_run(primary: str, log=print) -> list[str]:
    run_dir = RUNS / primary
    if not run_complete(run_dir, warn=True):
        log(f"skip {primary}: not finished")
        return []
    torch.set_num_threads(2)
    model, _, _ = _load_base(run_dir)
    spec = base_spec_of(run_dir)
    data = load_fold_data(spec.fold, spec.dg)
    stats = physical_scaling_stats()
    inputs = [prepare_with_sensors(data.raw[p.pid], p.pid, stats) for p in data.evals]
    meta0 = json.loads((run_dir / "metrics.json").read_text())
    cfg0 = __import__("yaml").safe_load((run_dir / "config.yaml").read_text())
    written = []
    for tag, steady in RULES.items():
        t0 = time.perf_counter()
        preds = predict_running_start(model, inputs, steady_corrections=steady)
        name = spec.run_name(tag)
        run = RunDir(name, RUNS)
        meta = {k: v for k, v in meta0.items() if k not in ("splits", "targets")}
        meta.update({"run_name": name, "group": name.rsplit("__s", 1)[0], "init": tag,
                     "init_arg": f"running_start_state(steady_corrections={steady})", "oracle_rule": "running-start",
                     "predict_time_s": time.perf_counter() - t0, "evaluation_only": True, "primary_run": primary})
        write_run(run, meta, {**(cfg0 or {}), "eval_init": tag, "command": " ".join(sys.argv)}, preds, data.evals,
                  TARGET_COLUMNS, FOLD_DECIMATE.get(spec.fold))
        for f in ("log.csv", "learned_constants.json", "model.pt"):
            if (run_dir / f).exists():
                shutil.copyfile(run_dir / f, run.file(f))
        written.append(name)
        log(f"[{name}] written ({time.perf_counter() - t0:.1f} s)")
    return written


def check_53(log=print) -> None:
    """Fold-C profile 53 under every rule: e(0), max |e| and its time, per seed (the audit's start transient)."""
    for s in range(3):
        for tag in ("oracle", "oracle-pm", "oracle-run", "oracle-run-steady"):
            d = RUNS / f"sfan__v3-dense__C__{tag}__dg-slew1__s{s}"
            if not (d / "preds.npz").exists():
                continue
            with np.load(d / "preds.npz") as z:
                y, yh = z["test/p053/y"][:, 0].astype(float), z["test/p053/yhat"][:, 0].astype(float)
            e = yh - y
            i = int(np.argmax(np.abs(e)))
            log(f"s{s} {tag:18s} e(0) {e[0]:+.2f} K  max |e| {abs(e[i]):.2f} K at {i * 0.5:.0f} s")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS, help="primary run folders")
    ap.add_argument("--check", action="store_true", help="print the profile-53 start transient per rule")
    args = ap.parse_args(argv)
    for r in args.runs:
        evaluate_run(r, log=lambda m: print(m, flush=True))
    if args.check:
        check_53()
    return 0


if __name__ == "__main__":
    sys.exit(main())
