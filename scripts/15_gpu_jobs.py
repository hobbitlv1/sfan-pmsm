"""Step 15: cross-platform job launcher for training batches (the Windows / CUDA counterpart of scripts/09_run_matrix.sh).

    python -I scripts/15_gpu_jobs.py JOBS_FILE [--parallel N] [--device cuda] [--threads 1] [--runs-root reports/runs]
                                     [--python PATH] [--script scripts/02b_train_sfan.py] [--dry-run]

* One job per line of JOBS_FILE: the arguments of the training script (comment lines start with #). ``--device`` and
  ``--threads`` are appended to every job that does not set them.
* ``--script`` (default scripts/02b_train_sfan.py; a relative path is taken from the repository root) is the training
  script of every job of the file, e.g. scripts/16_gru_baseline.py (step 16). It must accept the
  appended ``--device`` / ``--threads`` / ``--runs-root`` and print its primary run folder name with ``--print-name``.
* Resumable: a job whose primary run folder has a complete ``done.json`` (``thermal.train.logging.run_complete``) is
  skipped; a failed one (``status: failed``) is reported and skipped too (delete the folder to rerun it).
* ``--parallel`` jobs run at once; each job's stdout/stderr goes to ``<run folder>/stdout.txt``; the launcher prints one
  line per start / finish with the exit code and exits non-zero if any job failed. The child processes are detached from
  the launcher's terminal as far as the platform allows (``start_new_session`` on POSIX, a new process group on Windows),
  so an SSH session may end before the batch does when the launcher itself is started detached (see the GPU brief).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


DEFAULT_SCRIPT = "scripts/02b_train_sfan.py"


def script_path(script: str | Path = DEFAULT_SCRIPT) -> Path:
    """The training script (a relative path is resolved against the repository root); it must exist."""
    p = Path(script)
    p = p if p.is_absolute() else REPO / p
    if not p.is_file():
        raise SystemExit(f"training script not found: {p}")
    return p


def primary_name(python: str, args: list[str], script: str | Path = DEFAULT_SCRIPT) -> str:
    out = subprocess.run([python, "-I", "-X", "utf8", str(script_path(script)), *args, "--print-name"],
                         capture_output=True, text=True, cwd=REPO)
    if out.returncode != 0:
        raise SystemExit(f"bad job {' '.join(args)}: {out.stderr.strip()[-400:]}")
    return out.stdout.strip().splitlines()[-1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--runs-root", default=str(REPO / "reports" / "runs"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--script", default=DEFAULT_SCRIPT, help="training script of every job (default: %(default)s)")
    ap.add_argument("--poll-s", type=float, default=20.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    script = script_path(a.script)
    sys.path.insert(0, str(REPO / "src"))
    from thermal.train.logging import run_complete, run_failed  # noqa: E402

    runs_root = Path(a.runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    jobs: list[list[str]] = []
    for line in Path(a.jobs).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        args = line.split()
        if "--device" not in args:
            args += ["--device", a.device]
        if "--threads" not in args:
            args += ["--threads", str(a.threads)]
        if "--runs-root" not in args:
            args += ["--runs-root", str(runs_root)]
        jobs.append(args)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    pending = []
    for args in jobs:
        name = primary_name(a.python, args, script)
        d = runs_root / name
        if run_complete(d):
            print(f"skip (done) {name}")
            continue
        if run_failed(d):
            print(f"skip (FAILED earlier; delete the folder to rerun) {name}")
            continue
        pending.append((name, args))
    via = "" if a.script == DEFAULT_SCRIPT else f", script {a.script}"
    print(f"{len(pending)} job(s) to run, {a.parallel} in parallel, device {a.device}, {a.threads} thread(s) each{via}")
    if a.dry_run:
        for name, args in pending:
            print(" ", name, "<-", " ".join(args))
        return 0
    running: dict[str, tuple[subprocess.Popen, float]] = {}
    failures = 0
    popen_kw: dict = {"cwd": REPO, "env": env}
    if os.name == "nt":
        popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kw["start_new_session"] = True
    while pending or running:
        while pending and len(running) < a.parallel:
            name, args = pending.pop(0)
            d = runs_root / name
            d.mkdir(parents=True, exist_ok=True)
            log = open(d / "stdout.txt", "a", encoding="utf-8")
            # -X utf8: under -I, PYTHONUTF8 / PYTHONIOENCODING are ignored, and on Windows a redirected stdout would
            # otherwise be cp1252, which cannot encode the run summary's "L∞" (UnicodeEncodeError before done.json).
            p = subprocess.Popen([a.python, "-I", "-X", "utf8", str(script), *args],
                                 stdout=log, stderr=subprocess.STDOUT, **popen_kw)
            (d / "running.pid").write_text(str(p.pid), encoding="utf-8")
            running[name] = (p, time.time())
            print(f"{time.strftime('%F %T')} start pid {p.pid} {name}", flush=True)
        for name in list(running):
            p, t0 = running[name]
            rc = p.poll()
            if rc is None:
                continue
            del running[name]
            d = runs_root / name
            ok = rc == 0 and run_complete(d)
            failures += 0 if ok else 1
            print(f"{time.strftime('%F %T')} {'done' if ok else 'FAILED'} rc {rc} {name} after {(time.time() - t0) / 60:.1f} min",
                  flush=True)
        if running:
            time.sleep(a.poll_s)
    print(f"finished: {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
