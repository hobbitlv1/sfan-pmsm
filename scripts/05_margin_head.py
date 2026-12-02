"""Step 5b: stage-2 margin head (version Q) on a frozen, finished SFAN run -- the V3 pinball upper head (tau 0.95)
through the detached margin path (§5 V3, §23 item 2), or V2's asymmetric term as an ablation.

Examples (venv active, from the repository root)::

    python -I scripts/05_margin_head.py --base-run sfan__v3-dense__C__oracle__dg-slew1__s0 --name q95
    python -I scripts/05_margin_head.py --base-run sfan__v3d-cv0__C__oracle__dg-slew1__s0 --name q95
    python -I scripts/05_margin_head.py --base-run sfan__v3-dense__C__oracle__dg-slew1__s0 --name v2asym
    python -I scripts/05_margin_head.py --base-run sfan__v3d-cv2__C__oracle__dg-slew1__s0 --print-name

Names (``thermal.train.sfan_runner.MARGIN_HEADS``): q95 (pinball tau 0.95), v2asym (squared asymmetric, rho 4).
Run folder: ``reports/runs/<arch>__<base variant>-<name>__C__oracle__dg-slew1__s<seed>/`` with model.pt,
margin_train.json, upper_preds.npz and done.json (``thermal.train.sfan_runner.run_margin_head``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from thermal.data.load import REPO_ROOT


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-run", required=True, help="primary run folder of the frozen base (reports/runs/<name>)")
    ap.add_argument("--name", default="q95")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--runs-root", default=str(REPO_ROOT / "reports" / "runs"))
    ap.add_argument("--print-name", action="store_true", help="print the run folder name and exit")
    args = ap.parse_args(argv)

    from thermal.train.sfan_runner import MarginSpec

    kw = {k: getattr(args, k) for k in ("epochs", "lr", "tau", "threads") if getattr(args, k) is not None}
    mspec = MarginSpec(base_run=args.base_run, name=args.name, **kw)
    if args.print_name:
        print(mspec.run_name)
        return 0
    os.environ.setdefault("OMP_NUM_THREADS", str(mspec.threads))
    from thermal.train.sfan_runner import run_margin_head

    print(f"margin: {json.dumps(mspec.as_dict())}", flush=True)
    meta = run_margin_head(mspec, runs_root=args.runs_root, log=lambda m: print(m, flush=True))
    print(json.dumps({"run": meta["run_name"], "wall_s": round(meta["wall_s"], 1), "checks": meta["checks"],
                      "final": meta["history"][-1] if meta["history"] else None}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
