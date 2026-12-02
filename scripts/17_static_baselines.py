"""Step 17: random forest and histogram gradient boosting on the 122 static features (14 φ + 108 EWMA of
step 1), every 10th row of the fold's training sessions, the four standardised targets; cold class.

Examples (venv active, from the repository root)::

    python -I scripts/17_static_baselines.py grid                      # fold C, seed 0: the two 3 x 3 grids on val 71
    python -I scripts/17_static_baselines.py fit --model rf --variant ref --fold C --seed 0
    python -I scripts/17_static_baselines.py all                       # 2 models x {ref, tuned} x 3 folds x 3 seeds
    python -I scripts/17_static_baselines.py all --dry-run             # resolved configurations and row counts only

``grid`` featurises and predicts the validation session 71 of fold C only (no test row is computed) and writes the
selection JSON ``reports/runs/_matrix/step17_static_grid.json`` (every configuration's score, leaves, bytes, time and the
winners; refuses to overwrite). ``fit`` / ``all`` write one run folder per (model, variant, fold, seed),
``<runs-root>/<rf|hgb>__<ref|tuned>__<fold>__cold__dg-slew1__s<seed>/`` (the GRU folder contract; test metrics are written
at fit time, the block's single pre-registered read); a folder that exists is never re-fitted (complete: "skip (done)";
incomplete: refused, exit code 1). The fit log prints validation scores only, never a test number. The recipe, the
grid and every reading fixed before the runs: the docstring of ``thermal.train.static_baselines``.

the specification (the step-12 transfer datasets; module docstring S1-S5): ``--dataset rwth`` (version A) or ``--dataset hust``
(hust4) fits the same recipes (the fixed ones and the Paderborn grid winners of the existing selection JSON; no new
grid) on every training row of the RWTH ``paper`` / HUST ``released`` fold; folders
``<rf|hgb>__<ref|tuned>__<rwthA|hust4>__cold__dg-slew2__s<seed>``::

    python -I scripts/17_static_baselines.py all --dataset rwth           # 2 models x {ref, tuned} x 3 seeds
    python -I scripts/17_static_baselines.py fit --dataset hust --model hgb --variant tuned --seed 0
    python -I scripts/17_static_baselines.py all --dataset hust --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from thermal.train import static_baselines as S  # noqa: E402

DEFAULT_RUNS = REPO / "reports" / "runs"
DEFAULT_GRID_JSON = REPO / "reports" / "runs" / "_matrix" / "step17_static_grid.json"


def log(msg: str) -> None:
    print(msg, flush=True)


def _add_common(p: argparse.ArgumentParser, top: bool) -> None:
    """Options accepted before or after the subcommand (the subparser's copies never overwrite a top-level value)."""
    d = (lambda v: v) if top else (lambda v: argparse.SUPPRESS)
    p.add_argument("--runs-root", default=d(str(DEFAULT_RUNS)))
    p.add_argument("--grid-json", default=d(str(DEFAULT_GRID_JSON)), help="the selection JSON of the grid")
    p.add_argument("--n-jobs", type=int, default=d(-1), help="RF n_jobs (default -1, every core; the recipe's)")
    p.add_argument("--dry-run", action="store_true", default=d(False),
                   help="print the resolved configuration(s) and row counts; fit nothing")
    p.add_argument("--dataset", default=d("measures_v2"), choices=["measures_v2", "rwth", "hust"],
                   help="measures_v2 (default) or a step-12 transfer dataset (plan §37.5: rwth version A, hust hust4)")


def _rel(p: Path | str) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def resolve_params(model: str, variant: str, grid_json: Path | str, dry_run: bool = False) -> dict | None:
    if variant == "ref":
        return dict(S.REF_PARAMS[model])
    if dry_run and not Path(grid_json).exists():
        return None
    return S.tuned_params(grid_json, model)


def row_counts(data) -> dict:
    lengths = {int(p): int(data.raw[p].shape[0]) for p in data.fold.train}
    return {"n_train_sessions": len(lengths), "n_train_rows_full": sum(lengths.values()),
            "n_train_rows": int(sum(len(S.subsample_index(n)) for n in lengths.values())),
            "val_ids": [int(p) for p in data.fold.val], "n_heldout_sessions": len(data.evals)}


# ----------------------------------------------------------------------------------------------
def _transfer_rows(data) -> dict:
    lengths = {int(p): int(data.raw[p].shape[0]) for p in data.fold.train}
    return {"n_train_sessions": len(lengths), "n_train_rows_full": sum(lengths.values()),
            "n_train_rows": int(sum(len(S.subsample_index(n, S.TRANSFER_ROW_STEP)) for n in lengths.values())),
            "val_ids": [int(p) for p in data.fold.val], "test_ids": [int(p) for p in data.fold.test],
            "hpo_ids": [int(p) for p in data.fold.hpo], "n_heldout_sessions": len(data.evals)}


def _run_transfer(a: argparse.Namespace, jobs: list[tuple[str, str, int]]) -> tuple[int, int, int]:
    """(fitted, skipped, refused) of transfer jobs; features built once, only when a job is pending."""
    tag = S.TRANSFER_DATASET_TAG[a.dataset]
    pending, skipped, refused = [], 0, 0
    for m, v, s in jobs:
        name = S.transfer_run_name(m, v, tag, s)
        st = S.folder_state(a.runs_root, name)
        if st == "done":
            log(f"skip (done) {name}")
            skipped += 1
        elif st == "incomplete":
            log(f"refuse (folder exists without a complete done.json; delete it to rerun) {name}")
            refused += 1
        else:
            pending.append((m, v, s, name))
    if not pending:
        return 0, skipped, refused
    params = {(m, v): resolve_params(m, v, a.grid_json, a.dry_run) for m, v, _, _ in pending}
    data = S.load_transfer(tag)
    if a.dry_run:
        rc = _transfer_rows(data)
        for m, v, s, name in pending:
            print(json.dumps({"run": name, "model": m, "variant": v, "transfer": tag, "seed": s,
                              "params": params[(m, v)] if params[(m, v)] is not None else "pending: no grid JSON",
                              "n_features": len(S.transfer_feature_names(S.transfer_set_of(tag))),
                              "n_jobs": a.n_jobs, **rc}))
        return 0, skipped, refused
    t0 = time.perf_counter()
    sf = S.build_transfer_static_fold(data, S.transfer_set_of(tag))
    log(f"{tag}: {sf.n_train_rows:,} training rows x {len(sf.names)} features (of {sf.n_rows_full:,}), "
        f"{len(sf.eval_X)} held-out sessions; features {time.perf_counter() - t0:.1f} s")
    for m, v, s, name in pending:
        S.run_static_transfer(m, v, params[(m, v)], s, data, tag, sf, a.runs_root, a.n_jobs, log,
                              None if v == "ref" else _rel(a.grid_json))
    return len(pending), skipped, refused


def cmd_grid(a: argparse.Namespace) -> int:
    if a.dataset != "measures_v2":
        log("refuse: plan §37.5 runs no new search on the transfer datasets (the tuned fits read the Paderborn grid)")
        return 1
    out = Path(a.grid_json)
    if out.exists():
        log(f"refuse: {out} exists (the grid is run once)")
        return 1
    data = S.load_data(S.GRID_FOLD)
    vids = tuple(int(p) for p in data.fold.val)
    if vids != S.GRID_VAL_IDS or set(vids) & set(int(p) for p in data.fold.test):
        raise AssertionError(f"fold C validation sessions {vids}, expected {S.GRID_VAL_IDS} (disjoint from the test set)")
    rc = row_counts(data)
    if a.dry_run:
        print(json.dumps({"command": "grid", "fold": S.GRID_FOLD, "seed": S.GRID_SEED, "score": S.SCORE,
                          "scored_sessions": list(S.GRID_VAL_IDS), "tie_rule": S.TIE_RULE, **rc,
                          "configs": {m: S.grid_configs(m) for m in S.MODELS}, "out": _rel(out),
                          "n_jobs": a.n_jobs}, indent=1))
        return 0
    t0 = time.perf_counter()
    sf = S.build_static_fold(data, eval_ids=S.GRID_VAL_IDS, val_ids=S.GRID_VAL_IDS)
    log(f"grid: fold {S.GRID_FOLD} seed {S.GRID_SEED}, {sf.n_train_rows:,} training rows x {len(sf.names)} features "
        f"(of {sf.n_rows_full:,}), scored on {list(S.GRID_VAL_IDS)} only; features {time.perf_counter() - t0:.1f} s")
    models = {}
    for m in S.MODELS:
        t1 = time.perf_counter()
        models[m] = S.run_grid(m, sf, S.GRID_VAL_IDS, S.GRID_SEED, a.n_jobs, log)
        models[m]["wall_s"] = time.perf_counter() - t1
        w = models[m]["winner"]
        log(f"grid {m}: winner index {w['index']} ({S._fmt_params(m, w['params'])}), val score {w['val_score']:.6f}, "
            f"leaves {w['n_leaves']:,} ({models[m]['wall_s']:.0f} s)")
    doc = {"plan": S.PLAN, "time": time.strftime("%Y-%m-%d %H:%M %Z"), "fold": S.GRID_FOLD, "seed": S.GRID_SEED,
           "val_ids": list(S.GRID_VAL_IDS), "score": S.SCORE, "tie_rule": S.TIE_RULE,
           "n_train_rows": sf.n_train_rows, "n_train_rows_full": sf.n_rows_full, "row_step": sf.step,
           "n_features": len(sf.names), "deglitch": S.DG.tag, "n_jobs": a.n_jobs,
           "sklearn_version": __import__("sklearn").__version__, "models": models,
           "wall_s": time.perf_counter() - t0, "command": " ".join(sys.argv)}
    S.write_grid_json(out, doc)
    log(f"wrote {_rel(out)} ({doc['wall_s']:.0f} s)")
    return 0


def _jobs(fold: str) -> list[tuple[str, str, int]]:
    return [(m, v, s) for m in S.MODELS for v in S.VARIANTS for s in S.SEEDS]


def _run_fold(a: argparse.Namespace, fold: str, jobs: list[tuple[str, str, int]]) -> tuple[int, int, int]:
    """(fitted, skipped, refused) for the jobs of one fold (features built once, only when a job is pending)."""
    pending, skipped, refused = [], 0, 0
    for m, v, s in jobs:
        name = S.run_folder_name(m, v, fold, s)
        st = S.folder_state(a.runs_root, name)
        if st == "done":
            log(f"skip (done) {name}")
            skipped += 1
        elif st == "incomplete":
            log(f"refuse (folder exists without a complete done.json; delete it to rerun) {name}")
            refused += 1
        else:
            pending.append((m, v, s, name))
    params = {(m, v): resolve_params(m, v, a.grid_json, a.dry_run) for m, v, _, _ in pending}
    if not pending:
        return 0, skipped, refused
    data = S.load_data(fold)
    if a.dry_run:
        rc = row_counts(data)
        for m, v, s, name in pending:
            print(json.dumps({"run": name, "model": m, "variant": v, "fold": fold, "seed": s,
                              "params": params[(m, v)] if params[(m, v)] is not None else "pending: no grid JSON",
                              "n_jobs": a.n_jobs, **rc}))
        return 0, skipped, refused
    t0 = time.perf_counter()
    sf = S.build_static_fold(data)
    log(f"fold {fold}: {sf.n_train_rows:,} training rows x {len(sf.names)} features (of {sf.n_rows_full:,}), "
        f"{len(sf.eval_X)} held-out sessions; features {time.perf_counter() - t0:.1f} s")
    for m, v, s, name in pending:
        S.run_static(m, v, params[(m, v)], s, data, sf, a.runs_root, a.n_jobs, log,
                     None if v == "ref" else _rel(a.grid_json))
    return len(pending), skipped, refused


def cmd_fit(a: argparse.Namespace) -> int:
    if a.variant == "tuned" and not a.dry_run and not Path(a.grid_json).exists():
        log(f"refuse: {a.grid_json} missing (run the grid first: the tuned fit needs its winner)")
        return 1
    if a.dataset != "measures_v2":                       # the specification (the fold is implied by the dataset)
        if a.fold is not None:
            log("refuse: --fold belongs to measures_v2 (a transfer dataset implies its fold)")
            return 1
        _, _, refused = _run_transfer(a, [(a.model, a.variant, a.seed)])
        return 1 if refused else 0
    if a.fold is None:
        log("refuse: --fold is required on measures_v2")
        return 1
    _, _, refused = _run_fold(a, a.fold, [(a.model, a.variant, a.seed)])
    return 1 if refused else 0


def cmd_all(a: argparse.Namespace) -> int:
    if not a.dry_run and not Path(a.grid_json).exists():
        log(f"refuse: {a.grid_json} missing (run the grid first: the tuned fits need its winners)")
        return 1
    t0 = time.perf_counter()
    if a.dataset != "measures_v2":                       # 2 models x 2 variants x 3 seeds on one set
        tot = _run_transfer(a, _jobs(S.TRANSFER_DATASET_TAG[a.dataset]))
        log(f"all ({a.dataset}): fitted {tot[0]}, skipped {tot[1]}, refused {tot[2]} ({time.perf_counter() - t0:.0f} s)")
        return 1 if tot[2] else 0
    tot = [0, 0, 0]
    for fold in S.FOLDS:
        r = _run_fold(a, fold, _jobs(fold))
        tot = [x + y for x, y in zip(tot, r)]
    log(f"all: fitted {tot[0]}, skipped {tot[1]}, refused {tot[2]} ({time.perf_counter() - t0:.0f} s)")
    return 1 if tot[2] else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_common(ap, top=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid", help="fold C, seed 0: both 3 x 3 grids scored on val 71; writes the selection JSON")
    _add_common(g, top=False)
    f = sub.add_parser("fit", help="one run folder")
    _add_common(f, top=False)
    f.add_argument("--model", required=True, choices=list(S.MODELS))
    f.add_argument("--variant", required=True, choices=list(S.VARIANTS))
    f.add_argument("--fold", default=None, choices=list(S.FOLDS), help="required on measures_v2")
    f.add_argument("--seed", required=True, type=int, choices=list(S.SEEDS))
    al = sub.add_parser("all", help="every fixed-recipe and tuned fit: 2 models x 2 variants x 3 folds x 3 seeds")
    _add_common(al, top=False)
    a = ap.parse_args(argv)
    return {"grid": cmd_grid, "fit": cmd_fit, "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
