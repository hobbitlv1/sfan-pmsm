"""Step 1: per-epoch training time of the EWMA-TCN (window mode) and the TNN loop (profile-sequence
mode, TBPTT 512) on CPU with 1 / 4 / 8 intra-op threads and on MPS, fold C, real data.

Every configuration runs in its own subprocess (the torch thread pool is fixed after the first parallel
op). Each worker builds the real fold-C training data, runs ``--warmup`` optimiser steps, then times
``--steps`` steps and extrapolates to a full epoch (TCN: 281 batches of 1024 windows; TNN: 79 chunks of
512 steps over all 62 training profiles). Writes ``reports/runs/bench_device/bench.{json,md}``.

    python -I scripts/01_bench_device.py                 # full matrix
    python -I scripts/01_bench_device.py --steps 20      # quicker
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from thermal.data.load import REPO_ROOT

CONFIGS = [("cpu", 1), ("cpu", 4), ("cpu", 8), ("mps", 4)]


def worker(model: str, device: str, threads: int, steps: int, warmup: int) -> dict:
    import numpy as np
    import torch
    import yaml

    torch.set_num_threads(threads)
    from thermal.train.adapters import to_device, window_mse_step
    from thermal.train.anchors import _ewma_tcn_setup, _tnn_setup
    from thermal.train.fold_data import load_fold_data
    from thermal.train.seed import seed_everything, select_device

    seed_everything(0)
    dev = select_device(device, threads)
    data = load_fold_data("C")
    if model == "ewma_tcn":
        cfg = yaml.safe_load((REPO_ROOT / "configs/model/ewma_tcn_baseline.yaml").read_text())
        m, batches, _, _, extra = _ewma_tcn_setup(cfg, data, 0)
        step = window_mse_step
        n_epoch = -(-extra["windows_per_epoch"] // cfg["batch_size"])
        opt = torch.optim.Adam(m.parameters(), 1e-3)
    else:
        cfg = yaml.safe_load((REPO_ROOT / "configs/model/tnn_ref.yaml").read_text())
        m, batches, step, _, _, extra = _tnn_setup(cfg, data, 0)
        n_epoch = -(-extra["t_max"] // extra["tbptt"])
        opt = torch.optim.Adam(m.parameters(), 1e-3)
    m.to(dev)
    carry = None
    times = []
    it = iter(batches(0))
    for i in range(warmup + steps):
        b = to_device(next(it), dev)
        if dev.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss, carry = step(m, b, carry)
        loss.backward()
        opt.step()
        if dev.type == "mps":
            torch.mps.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    per = float(np.median(times))
    return {"model": model, "device": device, "threads": threads, "steps_timed": steps,
            "s_per_step": per, "steps_per_epoch": int(n_epoch), "s_per_epoch_est": per * n_epoch}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", nargs=3, metavar=("MODEL", "DEVICE", "THREADS"))
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", default=str(REPO_ROOT / "reports" / "runs" / "bench_device"))
    args = ap.parse_args()
    if args.worker:
        mdl, dev, th = args.worker
        steps = args.steps if not (mdl == "tnn" and dev == "mps") else min(args.steps, 6)
        print(json.dumps(worker(mdl, dev, int(th), steps, min(args.warmup, steps))))
        return 0
    rows = []
    for mdl in ("ewma_tcn", "tnn"):
        for dev, th in CONFIGS:
            cmd = [sys.executable, "-I", __file__, "--worker", mdl, dev, str(th), "--steps", str(args.steps),
                   "--warmup", str(args.warmup)]
            out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
            rows.append(json.loads(out))
            print(out, flush=True)
    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "bench.json").write_text(json.dumps(rows, indent=1) + "\n")
    lines = ["| model | device | threads | s / step | steps / epoch | s / epoch (est.) |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['device']} | {r['threads']} | {r['s_per_step']:.4f} | "
                     f"{r['steps_per_epoch']} | {r['s_per_epoch_est']:.1f} |")
    (od / "bench.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
