"""Step 4b: in-sample fit of finished step-4b runs on the fold-C TRAINING profiles -> ``<run>/train_fit.json``.

    python -I scripts/04_train_fit.py                       # every finished step-4b arm run without train_fit.json
    python -I scripts/04_train_fit.py --force --runs sfan__v3d-mse__C__oracle__dg-slew1__s0

Question it answers: does a peak-aware loss reduce the worst case *where it is optimised* (the 62 training profiles,
clean inputs, oracle init with the lsq rule, no augmentation) -- i.e. can the worst case be bought in-sample -- and
does that transfer to the held-out profiles? Per training profile the pm metrics of ``thermal.eval.metrics`` plus the
V1 smooth-max statistic (mean of the top-2 % spike-masked |e|); aggregates: max / mean over profiles and pooled MSE.
Read by ``scripts/04_collect_results.py`` (table "in-sample fit").
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from thermal.data.features import physical_scaling_stats
from thermal.data.packing import make_lanes, prepare_profile
from thermal.eval.metrics import compute_spike_mask, profile_metrics
from thermal.models.sfan import SFAN, SFANConfig
from thermal.train.fold_data import DeglitchSpec, load_fold_data
from thermal.train.logging import RUNS_DIR, run_complete
from thermal.train.sfan_runner import predict_batch

TOPK_FRAC = 0.02


def topk_mean(ae: np.ndarray, keep: np.ndarray, frac: float = TOPK_FRAC) -> float:
    """Mean of the ceil(frac * n) largest |e| over the kept steps (the V1 smooth max, spike-masked)."""
    a = np.sort(ae[keep])[::-1]
    if a.size == 0:
        return float("nan")
    k = max(1, math.ceil(frac * a.size - 1e-9))
    return float(a[:k].mean())


def fit_rows(model: SFAN, data, init: str = "oracle-lsq", batch: int = 8) -> list[dict]:
    """Per training profile pm metrics of ``model`` (clean inputs, physical scaling, given init)."""
    stats = physical_scaling_stats()
    inputs = {p: prepare_profile(data.raw[p], p, stats) for p in data.fold.train}
    rows = []
    for ids in make_lanes({p: i.length for p, i in inputs.items()}, batch):
        preds = predict_batch(model, [inputs[p] for p in ids], init)
        for p, yh in zip(ids, preds):
            y = inputs[p].y[:, 0].astype(np.float64)
            m = profile_metrics(y, yh[:, 0])
            keep = ~compute_spike_mask(y)
            rows.append({"profile_id": int(p), "n": int(y.size), "mse": m["mse"], "mae": m["mae"], "linf": m["linf"],
                         "linf_robust": m["linf_robust"], "linf_robust_after_burn_in": m["linf_robust_after_burn_in"],
                         "max_under": m["max_under"], "share_gt_2p5": m["share_gt_2p5"],
                         "topk2_spikemasked": topk_mean(np.abs(yh[:, 0] - y), keep)})
    return sorted(rows, key=lambda r: r["profile_id"])


def aggregate_rows(rows: list[dict]) -> dict:
    """Max / mean over profiles of the L∞-type metrics, pooled MSE, mean top-2 %."""
    f = lambda k: np.array([r[k] for r in rows], dtype=np.float64)  # noqa: E731
    n = f("n")
    worst = max(rows, key=lambda r: r["linf_robust_after_burn_in"] if math.isfinite(r["linf_robust_after_burn_in"]) else -1)
    return {"profiles": len(rows), "pooled_mse": float((n * f("mse")).sum() / n.sum()), "mae_mean": float(f("mae").mean()),
            "linf_robust_max": float(np.nanmax(f("linf_robust"))), "linf_robust_mean": float(np.nanmean(f("linf_robust"))),
            "rbi_max": float(np.nanmax(f("linf_robust_after_burn_in"))),
            "rbi_mean": float(np.nanmean(f("linf_robust_after_burn_in"))),
            "rbi_p90": float(np.nanpercentile(f("linf_robust_after_burn_in"), 90)),
            "max_under": float(f("max_under").max()), "topk2_mean": float(f("topk2_spikemasked").mean()),
            "topk2_max": float(f("topk2_spikemasked").max()), "worst_profile": worst["profile_id"]}


def run_one(run_dir: Path, data_cache: dict) -> dict:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    dg = DeglitchSpec(**cfg["deglitch"])
    key = (cfg.get("fold", "C"), dg.tag)
    if key not in data_cache:
        data_cache[key] = load_fold_data(key[0], dg)
    ck = torch.load(run_dir / "model.pt", weights_only=False)
    model = SFAN(SFANConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    t0 = time.perf_counter()
    rows = fit_rows(model, data_cache[key])
    out = {"run": run_dir.name, "init": "oracle-lsq", "inputs": "clean training profiles (no augmentation)",
           "aggregate": aggregate_rows(rows), "per_profile": rows, "time_s": time.perf_counter() - t0}
    (run_dir / "train_fit.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


def default_runs(root: Path) -> list[Path]:
    out = []
    for d in sorted(root.glob("sfan__*__C__oracle__dg-slew1__s*")):
        v = d.name.split("__")[1]
        if (v == "v3-dense" or v.startswith("v3d-")) and run_complete(d, warn=True):
            out.append(d)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(RUNS_DIR))
    ap.add_argument("--runs", nargs="*", default=None, help="primary run folder names (default: every step-4b arm run)")
    ap.add_argument("--force", action="store_true", help="recompute existing train_fit.json")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    root = Path(args.root)
    dirs = [root / r for r in args.runs] if args.runs else default_runs(root)
    cache: dict = {}
    for d in dirs:
        if (d / "train_fit.json").exists() and not args.force:
            continue
        res = run_one(d, cache)
        a = res["aggregate"]
        print(f"{d.name}: train pooled MSE {a['pooled_mse']:.3f}, robust >20 min max {a['rbi_max']:.2f} (p{a['worst_profile']}) "
              f"mean {a['rbi_mean']:.2f}, top-2 % mean {a['topk2_mean']:.2f} ({res['time_s']:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
