"""Step 15: the single test read of a candidate arm on the published folds (once, after the gates).

    python -I scripts/15_test_read.py --arm s15-beta-ln3 [--seeds 0 1 2] [--folds C A_prime B_prime]
                                      [--arm-root reports/runs_gpu reports/runs] [--base-root ...] [--out reports/step15_test_read_<arm>.json]

Per fold, init (lsq oracle = ``oracle`` folders, cold = ``cold`` folders) and split (``test``, plus ``test@0.25Hz`` where the
fold writes it): pooled pm MSE / MAE over the test sessions (n-weighted), the maximum raw L∞, robust L∞ after burn-in and
max under-prediction over sessions, per seed; arm vs base as three-seed mean ± sd (ddof 0) and the §34 rule (|Δ| > the
larger of the two sds). Base folders: fold C ``sfan__v3-dense__C__*`` (the M4 headline runs); A'/B' ``sfan__v3d-v1__*``
(the GPU round-2 runs under ``reports/runs_minep800`` when present, same device and recipe as the s15 arms, else the stored
M4 headline runs). The first root that holds a folder wins. Prints a table and writes the JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
METRICS = ("mse", "mae", "linf", "linf_robust_after_burn_in", "max_under")
POOLED = {"mse": "pooled", "mae": "pooled", "linf": "max", "linf_robust_after_burn_in": "max", "max_under": "max"}


def find(roots, name):
    for r in roots:
        d = Path(r) / name
        if (d / "per_profile.csv").exists():
            return d
    return None


def scores(run_dir, split):
    rows = [r for r in csv.DictReader(open(run_dir / "per_profile.csv")) if r["split"] == split and r.get("target", "pm") == "pm"]
    if not rows:
        return None
    n = np.array([float(r["n"]) for r in rows])
    out = {}
    for k in METRICS:
        v = np.array([float(r[k]) for r in rows])
        out[k] = float((n * v).sum() / n.sum()) if POOLED[k] == "pooled" else float(np.nanmax(v))
    out["sessions"] = [int(r["profile_id"]) for r in rows]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--folds", nargs="*", default=["C", "A_prime", "B_prime"])
    ap.add_argument("--arm-root", nargs="*", default=["reports/runs_gpu", "reports/runs"])
    ap.add_argument("--base-root", nargs="*", default=["reports/runs_minep800", "reports/runs"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = {"arm": a.arm, "seeds": a.seeds, "folds": {}}
    for fold in a.folds:
        base_var = "v3-dense" if fold == "C" else "v3d-v1"
        base_roots = ["reports/runs"] if fold == "C" else a.base_root
        for init in ("oracle", "cold"):
            for split in ("test", "test@0.25Hz"):
                b, r, miss = [], [], []
                for s in a.seeds:
                    bd = find(base_roots, f"sfan__{base_var}__{fold}__{init}__dg-slew1__s{s}")
                    rd = find(a.arm_root, f"sfan__{a.arm}__{fold}__{init}__dg-slew1__s{s}")
                    if bd is None or rd is None:
                        miss.append(s); continue
                    bs, rs = scores(bd, split), scores(rd, split)
                    if bs is None or rs is None:
                        continue
                    b.append(bs); r.append(rs)
                if not b:
                    continue
                key = f"{fold}/{init}/{split}"
                entry = {"n_seeds": len(b), "missing_seeds": miss, "sessions": b[0]["sessions"], "metrics": {}}
                for k in METRICS:
                    bv = np.array([x[k] for x in b]); rv = np.array([x[k] for x in r])
                    d = float(rv.mean() - bv.mean()); thr = float(max(bv.std(), rv.std()))
                    cls = "indistinguishable" if abs(d) <= thr else ("better" if d < 0 else "worse")
                    entry["metrics"][k] = {"base": bv.tolist(), "arm": rv.tolist(), "base_mean": float(bv.mean()), "base_sd": float(bv.std()),
                                           "arm_mean": float(rv.mean()), "arm_sd": float(rv.std()), "diff": d, "thr": thr, "class": cls}
                    print(f"{key:26s} {k:26s} base {bv.mean():7.3f}±{bv.std():.3f}  arm {rv.mean():7.3f}±{rv.std():.3f}  diff {d:+.3f} thr {thr:.3f}  {cls}")
                res["folds"][key] = entry
    out = Path(a.out) if a.out else REPO / "reports" / f"step15_test_read_{a.arm}.json"
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
