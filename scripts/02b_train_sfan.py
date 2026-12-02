"""Step 2b: train one SFAN-family model on one fold and write its run folders (§9 step 2, §14, §17).

Examples (venv active, from the repository root)::

    python -I scripts/02b_train_sfan.py --model configs/model/sfan.yaml --loss configs/loss/v1.yaml --fold C --seed 0 --variant default
    python -I scripts/02b_train_sfan.py --variant zoh --seed 0                       # registry ablation
    python -I scripts/02b_train_sfan.py --variant coldtrain-bi --seed 0              # cold-init training, 20-min burn-in mask
    python -I scripts/02b_train_sfan.py --variant spen --model configs/model/spen.yaml
    python -I scripts/02b_train_sfan.py --variant mytest --set K=4 --set beta=1.0986 --epochs 50
    python -I scripts/02b_train_sfan.py --variant default --seed 1 --print-name      # primary run folder name only
    python -I scripts/02b_train_sfan.py --variant v3d-v1 --fold D --min-epochs 800   # fold D
    python -I scripts/02b_train_sfan.py --variant s15-beta-ln3 --cv-group 2          # CV fold model

Variants (``thermal.train.sfan_runner.VARIANTS``): default, mse, zoh, nocorr, dense, lti, wiener, k1, k2, k4,
j2, j6, unanchored, beta-ln3, ridge-ws, coldtrain-bi, coldtrain, spen. Unknown names use the default settings
plus ``--set`` overrides. Run folders: ``reports/runs/<arch>__<variant>__<fold>__{oracle,cold,oracle-pm}__dg-slew1__s<seed>``
(see the module docstring of ``thermal.train.sfan_runner``).

CV fold models (step 5b): ``--cv-group G`` trains on the fold's non-test pool minus CV group G (the
hour-balanced groups of ``data/processed/splits.json``) minus the validation profile, and scores the group as split
``cal``; ``--cv-val PID`` overrides the validation profile (default: the fold's, or ``sfan_runner.CV_VAL_SUBSTITUTE``
when it lies in the group, fold C group 1: 71 -> 63). Run-name convention of step 5b (``v3d-cv{g}``): a variant whose
registry entry carries no ``cv_group`` gets ``-cv{G}`` appended to its name (``s15-beta-ln3`` group 2 ->
``sfan__s15-beta-ln3-cv2__C__...``), so a CV run never shares a folder with the full-fold run; a step-5b registry
CV variant (``v3d-cv{g}``) keeps its name (``--cv-group`` must then equal its group); an explicit ``--cv-val`` appends
``-val{PID}``.
"""

from __future__ import annotations

import argparse
import dataclasses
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

DEFAULT_LOSS = "configs/loss/v1.yaml"


def parse_set(items: list[str]) -> dict:
    """``key=value`` pairs (values parsed as YAML scalars)."""
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        if not k or not _:
            raise SystemExit(f"--set expects key=value, got {it!r}")
        out[k.strip()] = yaml.safe_load(v)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="model YAML (default: configs/model/<arch>.yaml)")
    ap.add_argument("--loss", default=DEFAULT_LOSS, help="loss YAML | v1..v4 | mse")
    ap.add_argument("--fold", default="C", choices=["C", "A_prime", "B_prime", "D"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", default="default")
    ap.add_argument("--init-train", default=None, choices=["oracle", "cold", "f0"],
                    help="training init (f0: models with a jointly trained initializer only, step 16)")
    ap.add_argument("--burn-in-mask", action="store_true", help="cold training: no loss on the first 20 min")
    ap.add_argument("--warm-start", default=None, choices=["none", "ridge"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--min-epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"], help="training device (gpu-runs branch; "
                    "default: the spec's, cpu)")
    ap.add_argument("--set", action="append", default=[], help="model config override key=value (repeatable)")
    ap.add_argument("--cv-group", type=int, default=None, help="CV fold model: hold out CV group G of the fold's "
                    "non-test pool (scored as split 'cal'); the variant name gets '-cv{G}' (step-5b convention)")
    ap.add_argument("--cv-val", type=int, default=None, help="CV fold model: validation profile (default: the fold's, "
                    "or its registered substitute when it lies in the group); the variant name gets '-val{PID}'")
    ap.add_argument("--runs-root", default=str(REPO_ROOT / "reports" / "runs"))
    ap.add_argument("--print-name", action="store_true", help="print the primary run folder name and exit")
    args = ap.parse_args(argv)

    from thermal.train.sfan_runner import VARIANTS, RunSpec

    ov: dict = {"fold": args.fold, "seed": args.seed}
    if "loss" not in VARIANTS.get(args.variant, {}) or args.loss != DEFAULT_LOSS:
        ov["loss"] = args.loss                          # a registry loss (variant 'mse') wins over the default
    if args.model:
        ov["model_yaml"] = args.model
    if args.init_train:
        ov["init_train"] = args.init_train
    if args.burn_in_mask:
        ov["burn_in_mask"] = True
    if args.warm_start:
        ov["warm_start"] = args.warm_start
    for k in ("epochs", "min_epochs", "patience", "threads", "device"):
        if getattr(args, k) is not None:
            ov[k] = getattr(args, k)
    if args.set:
        ov["model"] = parse_set(args.set)
    reg_group = VARIANTS.get(args.variant, {}).get("cv_group")
    if args.cv_group is not None:
        from thermal.data.load import load_config

        n_splits = int(load_config()["cv"]["n_splits"])
        if not 0 <= args.cv_group < n_splits:
            raise SystemExit(f"--cv-group {args.cv_group}: the folds have {n_splits} CV groups (0..{n_splits - 1})")
        if reg_group is not None and reg_group != args.cv_group:
            raise SystemExit(f"--cv-group {args.cv_group} contradicts variant {args.variant} (CV group {reg_group})")
        ov["cv_group"] = args.cv_group
    if args.cv_val is not None:
        if args.cv_group is None and reg_group is None:
            raise SystemExit("--cv-val needs --cv-group (or a CV registry variant such as v3d-cv0)")
        ov["cv_val"] = args.cv_val
    spec = RunSpec.from_variant(args.variant, **ov)
    # step-5b run-name convention: the CV group (and an explicit validation profile) is part of the variant name
    suffix = (f"-cv{args.cv_group}" if args.cv_group is not None and reg_group is None else "") + \
        (f"-val{args.cv_val}" if args.cv_val is not None else "")
    if suffix:
        spec = dataclasses.replace(spec, variant=args.variant + suffix)
    if args.print_name:
        print(spec.primary_name)
        return 0
    os.environ.setdefault("OMP_NUM_THREADS", str(spec.threads))
    from thermal.train.sfan_runner import run_sfan

    t0 = time.perf_counter()
    print(f"spec: {json.dumps(spec.as_dict())}", flush=True)
    res = run_sfan(spec, runs_root=args.runs_root, log=lambda m: print(m, flush=True))
    summary = {"run": spec.primary_name, "wall_s": round(time.perf_counter() - t0, 1)}
    for tag in [t for t, _ in spec.eval_inits]:
        pm = res[tag]["splits"].get("test", {}).get("pm")
        if pm:
            summary[tag] = {"pooled_mse": round(pm["pooled"]["mse"], 3), "linf_max": round(pm["metrics"]["linf"]["max"], 3),
                            "rbi_max": round(pm["metrics"]["linf_robust_after_burn_in"]["max"], 3)}
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
