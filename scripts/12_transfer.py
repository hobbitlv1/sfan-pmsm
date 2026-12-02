"""Step 12: two-motor transfer (reports/step12_transfer.md) -- data, anchors, training, evaluation, tables.

Sub-commands (run from the repository root with ``.venv/bin/python -I scripts/12_transfer.py <cmd> ...``; on the
Windows GPU PC ``python -I -X utf8 scripts/12_transfer.py <cmd> ...``)::

    prepare   [--dataset rwth|hust|all]           build data/processed/<dataset>/ (deterministic; prints the fingerprint)
    anchors   [--dataset ...]                     ridge Foster on every fold (+ the shipped HUST LPTN per fold and on all
                                                  16 sessions) -> reports/runs/step12/<dataset>/
    train     --dataset D --fold F --variant V --seed S [--device cpu|cuda] [--threads N] [--epochs E]
                                                  one SFAN run (run_sfan) -> reports/runs/step12/<dataset>/
    matrix    --list [--device cuda --threads 1]  print the command list of the step-12 matrix (114 runs)
    matrix    --run --workers 7 [--device cuda]   run the list with N parallel workers (skips finished runs; one log per
                                                  run under reports/runs/step12/logs/; CUBLAS_WORKSPACE_CONFIG=:4096:8)
    tnn       --dataset D --fold F --seed S [--outputs hust4|hust10] [--init oracle|cold] [--update-matched]
                                                  the TNN port (notebook protocol, CPU) on one fold
    evaluate  [--dataset ...]                     add the all-steady running-start folder to every finished run
    collect   [--pilot]                           reports/step12_tables.{md,json} + reports/figures/step12/

Datasets are untrusted downloads: they are only parsed by pandas (``thermal.data.external``), never executed.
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
DATASETS = ("rwth", "hust")
FOLDS = {"rwth": ["paper", "paper-b"] + [f"cv{k}" for k in range(5)], "hust": ["released"] + [f"cv{k}" for k in range(7)]}
VARIANTS = {"rwth": ["v3d-rwth-A", "v3d-rwth-S1"], "hust": ["v3d-hust4", "v3d-hust10", "v3d-hust10b"]}
SEEDS = (0, 1, 2)


def _datasets(arg: str) -> list[str]:
    return list(DATASETS) if arg == "all" else [arg]


def cmd_prepare(args) -> int:
    from thermal.data import external

    for d in _datasets(args.dataset):
        s = external.prepare(d)
        print(json.dumps(s, indent=1))
    return 0


def cmd_anchors(args) -> int:
    from thermal.train import transfer

    out = {}
    for d in _datasets(args.dataset):
        for fold in FOLDS[d]:
            m = transfer.run_ridge(d, fold, root=args.runs_root)
            t0 = m["targets"][0]
            te = m["splits"].get("test", {}).get(t0)
            out[f"{d}/ridge/{fold}"] = round(te["pooled"]["mse"], 3) if te else None
            print(f"[ridge {d} {fold}] alpha {m['alpha_per_target']}", flush=True)
        if d == "hust":
            for fold in FOLDS[d] + [None]:
                transfer.run_lptn(fold, root=args.runs_root)
                print(f"[lptn3_shipped {fold or 'all'}] written", flush=True)
    print(json.dumps({"written": sorted(out)}, indent=1))
    return 0


def cmd_train(args) -> int:
    from thermal.train import transfer
    from thermal.train.sfan_runner import RunSpec

    ov: dict = {"fold": args.fold, "seed": args.seed, "threads": args.threads, "device": args.device}
    if args.epochs is not None:
        ov.update({"epochs": args.epochs, "min_epochs": args.epochs})
    spec = RunSpec.from_variant(args.variant, **ov)
    if spec.dataset != args.dataset:
        raise SystemExit(f"variant {args.variant} belongs to dataset {spec.dataset}, not {args.dataset}")
    root = transfer.runs_root(args.dataset, args.runs_root)
    if args.print_name:
        print(root / spec.primary_name)
        return 0
    from thermal.train.sfan_runner import is_done, run_sfan

    if is_done(spec, root) and not args.force:
        print(f"done already: {root / spec.primary_name}")
        return 0
    os.environ.setdefault("OMP_NUM_THREADS", str(spec.threads))
    t0 = time.perf_counter()
    print(f"spec: {json.dumps(spec.as_dict())}", flush=True)
    res = run_sfan(spec, runs_root=root, log=lambda m: print(m, flush=True))
    summary = {"run": spec.primary_name, "wall_s": round(time.perf_counter() - t0, 1),
               "epochs_run": res["_done"]["epochs_run"], "train_time_s": round(res["_done"]["train_time_s"], 1)}
    print(json.dumps(summary), flush=True)
    return 0


def cmd_tnn(args) -> int:
    from thermal.data import external
    from thermal.train import transfer

    outs = external.dataset_spec(args.dataset).outputs(args.outputs)
    t0 = time.perf_counter()
    m = transfer.run_tnn(args.dataset, args.fold, outs, args.seed, args.init, args.runs_root, args.epochs, args.threads,
                         args.update_matched)
    print(json.dumps({"run": m["run_name"], "wall_s": round(time.perf_counter() - t0, 1), "n_params": m["n_params"],
                      "epoch_time_s_median": m["epoch_time_s_median"]}), flush=True)
    return 0


def matrix_commands(device: str = "cuda", threads: int = 1, python: str = "python -I -X utf8") -> list[str]:
    """The step-12 matrix: rwth {A, S1} x {paper, paper-b, cv0-cv4} x seeds 0-2 (42) + hust {4, 10, 10b} x {released,
    cv0-cv6} x 3 (72) = 114 runs (paper-b and hust10b: post-pilot additions, report §0.10), ordered by seed."""
    cmds = []
    for seed in SEEDS:
        for d in ("rwth", "hust"):
            for fold in FOLDS[d]:
                for v in VARIANTS[d]:
                    cmds.append(f"{python} scripts/12_transfer.py train --dataset {d} --fold {fold} --variant {v} "
                                f"--seed {seed} --device {device} --threads {threads}")
    return cmds


def cmd_matrix(args) -> int:
    cmds = matrix_commands(args.device, args.threads, args.python)
    if args.list:
        print("\n".join(cmds))
        print(f"# {len(cmds)} runs", file=sys.stderr)
    if args.run:
        return run_matrix(args.device, args.threads, args.workers, args.filter)
    return 0


def run_matrix(device: str, threads: int, workers: int, only: str | None = None, logs_dir=None) -> int:
    """Run the matrix with ``workers`` parallel subprocesses (this interpreter, ``-I``); finished runs are skipped by
    ``train`` itself (done.json). Each run's log is opened in append mode with a time-stamped header, so a rerun (or
    the "done already" line of a skipped run) never overwrites an earlier log. Returns the number of failed runs."""
    import shlex
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    from thermal.data.load import REPO_ROOT

    logs = Path(logs_dir) if logs_dir is not None else REPO_ROOT / "reports" / "runs" / "step12" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OMP_NUM_THREADS": str(threads),
           "PYTHONIOENCODING": "utf-8"}
    jobs = [c.split("scripts/12_transfer.py", 1)[1] for c in matrix_commands(device, threads, "python")]
    if only:
        jobs = [j for j in jobs if only in j]

    def one(arg: str) -> int:
        a = shlex.split(arg)
        tag = "_".join(a[i + 1] for i, x in enumerate(a) if x in ("--dataset", "--fold", "--variant", "--seed"))
        cmd = [sys.executable, "-I", "-X", "utf8", str(REPO_ROOT / "scripts" / "12_transfer.py"), *a]
        with open(logs / f"{tag}.log", "a", encoding="utf-8") as fh:
            fh.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(a)}\n")
            fh.flush()
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO_ROOT, env=env)
        print(f"[{time.strftime('%H:%M:%S')}] rc {rc} {tag}", flush=True)
        return rc

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rcs = list(ex.map(one, jobs))
    bad = sum(1 for r in rcs if r != 0)
    print(f"{len(rcs)} runs, {bad} failed", flush=True)
    return bad


def cmd_evaluate(args) -> int:
    from thermal.train import transfer
    from thermal.train.logging import run_complete

    n = 0
    for d in _datasets(args.dataset):
        root = transfer.runs_root(d, args.runs_root)
        if not root.exists():
            continue
        for done in sorted(root.glob("sfan__*__oracle__*/done.json")):
            if not run_complete(done.parent, warn=True):      # done.json status failed: skipped
                continue
            m = transfer.evaluate_steady(done.parent, force=args.force)
            if m is not None:
                n += 1
                print(f"[steady] {done.parent.name}", flush=True)
    print(f"{n} all-steady folders written")
    return 0


def cmd_collect(args) -> int:
    from thermal.train.transfer_report import collect

    res = collect(args.runs_root, pilot=args.pilot, figures=not args.no_figures)
    print(json.dumps(res, indent=1)[:4000])
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--dataset", default="all", choices=["all", *DATASETS])
    p = sub.add_parser("anchors")
    p.add_argument("--dataset", default="all", choices=["all", *DATASETS])
    p.add_argument("--runs-root", default=None)
    p = sub.add_parser("train")
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--fold", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--epochs", type=int, default=None, help="smoke runs only (sets min_epochs too)")
    p.add_argument("--runs-root", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--print-name", action="store_true")
    p = sub.add_parser("tnn")
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--fold", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outputs", default=None, help="output set (hust4 | hust10; rwth: rwth)")
    p.add_argument("--init", default="oracle", choices=["oracle", "cold"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--update-matched", action="store_true", help="epochs = round(7900 / TBPTT chunks per epoch), §0.10")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--runs-root", default=None)
    p = sub.add_parser("matrix")
    p.add_argument("--list", action="store_true")
    p.add_argument("--run", action="store_true", help="run the matrix with --workers parallel subprocesses")
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--filter", default=None, help="run only the commands containing this substring")
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--python", default="python -I -X utf8")
    p = sub.add_parser("evaluate")
    p.add_argument("--dataset", default="all", choices=["all", *DATASETS])
    p.add_argument("--runs-root", default=None)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("collect")
    p.add_argument("--runs-root", default=None)
    p.add_argument("--pilot", action="store_true", help="label every SFAN row 'pilot' (seed 0 only)")
    p.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    return {"prepare": cmd_prepare, "anchors": cmd_anchors, "train": cmd_train, "tnn": cmd_tnn, "matrix": cmd_matrix,
            "evaluate": cmd_evaluate, "collect": cmd_collect}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
