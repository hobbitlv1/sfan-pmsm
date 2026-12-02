"""Step 3: stage-2 fine-tune on a frozen, finished SFAN run -- drift-correction state or S2 observer (§4.2, §6, §20) -- and its evaluation folders.

Examples (venv active, from the repository root)::

    python -I scripts/03_stage2.py --base-run sfan__v3__C__oracle__dg-slew1__s0 --name drift10
    python -I scripts/03_stage2.py --base-run sfan__v3__C__oracle__dg-slew1__s0 --name s2
    python -I scripts/03_stage2.py --base-run sfan__v3__C__oracle__dg-slew1__s1 --name drift5 --print-name

Names (``thermal.train.sfan_runner.STAGE2_VARIANTS``): drift30 / drift10 / drift5 (tau_obs,min = 30 / 10 / 5 min,
plan form z(phi)), drift10m / drift5m (residual form: z also reads the model's own pm estimate), s2 (observer).
``--set key=value`` adds model overrides (e.g. ``--set drift_hidden=16``). Run folders:
``reports/runs/sfan__<base variant>-<name>__C__{oracle,cold,oracle-pm}__dg-slew1__s<seed>``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import yaml

from thermal.data.load import REPO_ROOT

# a non-UTF-8 console (cp1252 on Windows; -I ignores PYTHONUTF8) must not kill a run: characters the console cannot
# encode are printed as '?' (reports and logs written to files keep theirs)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-run", required=True, help="primary run folder of the frozen base (reports/runs/<name>)")
    ap.add_argument("--name", default="drift10")
    ap.add_argument("--suffix", default="", help="appended to the run variant (recipe variants, e.g. -r0)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--min-epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--restarts", type=int, default=None)
    ap.add_argument("--window-steps", type=int, default=None)
    ap.add_argument("--window-lanes", type=int, default=None)
    ap.add_argument("--unperturbed-frac", type=float, default=None, help="observer: share of unshifted trajectory windows")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], help="model override key=value (repeatable)")
    ap.add_argument("--runs-root", default=str(REPO_ROOT / "reports" / "runs"))
    ap.add_argument("--print-name", action="store_true", help="print the primary run folder name and exit")
    args = ap.parse_args(argv)

    from thermal.train.sfan_runner import RunSpec, Stage2Spec

    model = {}
    for it in args.set:
        k, _, v = it.partition("=")
        model[k.strip()] = yaml.safe_load(v)
    kw = {k: getattr(args, k) for k in ("epochs", "min_epochs", "patience", "restarts", "window_steps", "window_lanes",
                                        "unperturbed_frac", "threads") if getattr(args, k) is not None}
    spec2 = Stage2Spec(base_run=args.base_run, name=args.name, suffix=args.suffix, model=model, **kw)
    base_cfg = yaml.safe_load(open(os.path.join(args.runs_root, args.base_run, "config.yaml"), encoding="utf-8")) \
        if os.path.exists(os.path.join(args.runs_root, args.base_run, "config.yaml")) else None
    if args.print_name:
        if base_cfg is None:                                     # base not finished yet: derive from its name
            parts = args.base_run.split("__")
            print("__".join([parts[0], f"{parts[1]}-{args.name}{args.suffix}"] + parts[2:]))
        else:
            sp = base_cfg["spec"]
            print(RunSpec(variant=f"{sp['variant']}-{args.name}{args.suffix}", fold=sp["fold"], seed=int(sp["seed"]),
                          deglitch=sp["deglitch"], deglitch_max_step_k=sp["deglitch_max_step_k"]).primary_name)
        return 0
    os.environ.setdefault("OMP_NUM_THREADS", str(spec2.threads))
    from thermal.train.sfan_runner import run_stage2

    t0 = time.perf_counter()
    print(f"stage2: {json.dumps(spec2.as_dict())}", flush=True)
    res = run_stage2(spec2, runs_root=args.runs_root, log=lambda m: print(m, flush=True))
    summary = {"run": res["_done"]["primary"], "wall_s": round(time.perf_counter() - t0, 1)}
    for tag in ("oracle", "cold", "oracle-pm"):
        pm = res.get(tag, {}).get("splits", {}).get("test", {}).get("pm")
        if pm:
            summary[tag] = {"pooled_mse": round(pm["pooled"]["mse"], 3), "linf_max": round(pm["metrics"]["linf"]["max"], 3),
                            "rbi_max": round(pm["metrics"]["linf_robust_after_burn_in"]["max"], 3)}
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
