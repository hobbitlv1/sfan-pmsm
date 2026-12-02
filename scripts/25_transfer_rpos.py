"""Step 25 (the specification (a) and 71.13; the run list of addendum 71.14): the transfer retraining in the headline form.

    python -I scripts/25_transfer_rpos.py matrix --list [--device cuda] [--threads 1] [--python "python -I -X utf8"]
    python -I scripts/25_transfer_rpos.py matrix --run --workers N [--device cuda] [--threads 1] [--filter S]

Training only. Every run is one call of ``scripts/12_transfer.py train`` (the launcher of the record, unchanged) for a
headline-form twin of ``thermal.train.sfan_runner.TRANSFER_RPOS_VARIANTS`` (the signed-residue variant of step 12 or
step 18 with the one model key ``copper_residue_nonneg: true``), on the folds and seeds of the record (``TWIN_RUNS``,
96 runs). The runs go to their own runs root, ``reports/runs/step25_transfer_rpos/<dataset>/`` (folder names
``sfan__<twin>__<fold>__<init>__dg-slew2__s<seed>``, so no name of the record can be written), with one log per run
in ``reports/runs/step25_transfer_rpos/logs/<dataset>_<fold>_<twin>_<seed>.log`` (append mode, time-stamped header).
The step-12 runs root ``reports/runs/step12`` is refused, so that ``scripts/12_transfer.py evaluate`` and ``collect``
(which scan every folder of their root) never see a twin. Finished runs are skipped by ``train`` itself (done.json),
so ``--run`` can be restarted. ``--run`` sets ``CUBLAS_WORKSPACE_CONFIG=:4096:8``, ``OMP_NUM_THREADS`` = ``--threads``
and ``PYTHONIOENCODING=utf-8`` for every child, as ``scripts/12_transfer.py matrix --run`` does.

What this script does not do: no ``evaluate`` (all-steady folders), no ``collect``, no development read and no test read
of step 12, 18 or 20; it opens no run folder. As in the record, the training itself evaluates every held-out split of
its fold (test, val, hpo) and writes those predictions and metrics into the run folders and one test line into the run's
log (``sfan_runner.run_sfan``); nothing here reads them.

Order: seed-major (all of seed 0 first), so that a partial matrix covers every (twin, fold) once.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# a non-UTF-8 console (cp1252 on Windows; -I ignores PYTHONUTF8) must not kill a run (as scripts/12_transfer.py)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

DEFAULT_RUNS_ROOT: str = "reports/runs/step25_transfer_rpos"         # relative to the repository root
STEP12_RUNS_ROOT: Path = REPO / "reports" / "runs" / "step12"
RWTH_FOLDS: tuple[str, ...] = ("paper", "cv0", "cv1", "cv2", "cv3", "cv4")
SEEDS: tuple[int, ...] = (0, 1, 2)
#: (dataset, twin, folds): the SFAN runs of the transfer study whose results enter the paper, and the runs that the
#: selection rule needs before it is applied (the fold-paper runs of the A2 and S3 twins: read on test
#: only if that rule selects them); the specification draft, table of runs.
TWIN_RUNS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("rwth", "v3d-rpos-rwth-A", RWTH_FOLDS),           # step 12 (paper: the transfer tables; cv: step 20, step-18 base)
    ("rwth", "v3d-rpos-rwth-S1", RWTH_FOLDS),          # step 12 (paper: the transfer tables; cv: step-18 base)
    ("hust", "v3d-rpos-hust4", ("released",)),         # step 12 (the transfer tables)
    ("hust", "v3d-rpos-hust10", ("released",)),        # step 12 (the ten-output sentence)
    ("rwth", "v3d-rpos-rwth-A2", RWTH_FOLDS),          # step 18 (development matrix)
    ("rwth", "v3d-rpos-rwth-S3", RWTH_FOLDS),          # step 18
    ("rwth", "v3d-rpos-rwth-S1S3", RWTH_FOLDS),        # step 18 (paper: the transfer tables after the 38.3 rule)
)
N_RUNS: int = 96


def _check_twins() -> None:
    """Every variant of ``TWIN_RUNS`` is a registered twin of the dataset it is listed with."""
    from thermal.train.sfan_runner import TRANSFER_RPOS_VARIANTS

    for d, v, _ in TWIN_RUNS:
        if v not in TRANSFER_RPOS_VARIANTS:
            raise SystemExit(f"{v} is not a registered headline-form twin (sfan_runner.TRANSFER_RPOS_VARIANTS)")
        if TRANSFER_RPOS_VARIANTS[v]["dataset"] != d:
            raise SystemExit(f"{v} belongs to dataset {TRANSFER_RPOS_VARIANTS[v]['dataset']}, not {d}")


def _check_root(runs_root: str) -> None:
    """Refuse the step-12 runs root (or a folder inside it): its scanners would read the twins."""
    r = Path(runs_root)
    r = (r if r.is_absolute() else REPO / r).resolve()
    s12 = STEP12_RUNS_ROOT.resolve()
    if r == s12 or s12 in r.parents:
        raise SystemExit(f"refused: the runs root {runs_root} is (inside) the step-12 runs root {STEP12_RUNS_ROOT}")


def matrix_args(device: str = "cuda", threads: int = 1, runs_root: str = DEFAULT_RUNS_ROOT) -> list[list[str]]:
    """The argument lists of the 96 training calls (what follows ``scripts/12_transfer.py``), seed-major. Lists, not
    strings: a runs root with backslashes (a Windows path) must reach the child unchanged."""
    _check_twins()
    _check_root(runs_root)
    out = []
    for seed in SEEDS:
        for d, v, folds in TWIN_RUNS:
            for fold in folds:
                out.append(["train", "--dataset", d, "--fold", fold, "--variant", v, "--seed", str(seed),
                            "--device", device, "--threads", str(threads), "--runs-root", str(runs_root)])
    if len(out) != N_RUNS or len({tuple(a) for a in out}) != N_RUNS:
        raise SystemExit(f"the twin matrix has {len(out)} commands ({len({tuple(a) for a in out})} distinct), "
                         f"expected {N_RUNS}")
    return out


def matrix_commands(device: str = "cuda", threads: int = 1, python: str = "python -I -X utf8",
                    runs_root: str = DEFAULT_RUNS_ROOT) -> list[str]:
    """The 96 training commands of the twin matrix as text, seed-major (``matrix --list``)."""
    return [f"{python} scripts/12_transfer.py " + " ".join(a) for a in matrix_args(device, threads, runs_root)]


def run_matrix(device: str, threads: int, workers: int, only: str | None = None,
               runs_root: str = DEFAULT_RUNS_ROOT) -> int:
    """Run the twin matrix with ``workers`` parallel ``scripts/12_transfer.py train`` subprocesses (this interpreter,
    ``-I -X utf8``, cwd = the repository root); returns the number of failed runs."""
    jobs = matrix_args(device, threads, runs_root)
    if only:
        jobs = [a for a in jobs if only in " " + " ".join(a)]
    root = Path(runs_root) if Path(runs_root).is_absolute() else REPO / runs_root
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OMP_NUM_THREADS": str(threads),
           "PYTHONIOENCODING": "utf-8"}

    def one(a: list[str]) -> int:
        tag = "_".join(a[i + 1] for i, x in enumerate(a) if x in ("--dataset", "--fold", "--variant", "--seed"))
        cmd = [sys.executable, "-I", "-X", "utf8", str(REPO / "scripts" / "12_transfer.py"), *a]
        with open(logs / f"{tag}.log", "a", encoding="utf-8") as fh:
            fh.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(a)}\n")
            fh.flush()
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO, env=env)
        print(f"[{time.strftime('%H:%M:%S')}] rc {rc} {tag}", flush=True)
        return rc

    with ThreadPoolExecutor(max_workers=workers) as ex:
        rcs = list(ex.map(one, jobs))
    bad = sum(1 for r in rcs if r != 0)
    print(f"{len(rcs)} runs, {bad} failed", flush=True)
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("matrix")
    p.add_argument("--list", action="store_true")
    p.add_argument("--run", action="store_true", help="run the matrix with --workers parallel subprocesses")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--filter", default=None, help="run only the commands containing this substring")
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--python", default="python -I -X utf8")
    p.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT, help="tests only; the step-12 runs root is refused")
    a = ap.parse_args(argv)
    cmds = matrix_commands(a.device, a.threads, a.python, a.runs_root)
    if a.list:
        print("\n".join(cmds))
        print(f"# {len(cmds)} runs", file=sys.stderr)
    if a.run:
        return run_matrix(a.device, a.threads, a.workers, a.filter, a.runs_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
