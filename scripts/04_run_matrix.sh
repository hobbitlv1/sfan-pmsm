#!/usr/bin/env bash
# Step 4b job runner (the specification step 4): loss versions on the default model configs/model/sfan_v3d.yaml, fold C,
# 800 epochs, N jobs of THREADS threads in parallel.
#
#   scripts/04_run_matrix.sh [N_PARALLEL] [JOB_FILE | extra]   # default: 5 jobs, the built-in step-4b list; THREADS=2
#   scripts/04_run_matrix.sh 5 extra                           # second wave (built-in list extra_jobs below)
#
# * One job = one line of arguments for scripts/02b_train_sfan.py (built-in list below, or JOB_FILE); the variants
#   v3d-* are registered in thermal.train.sfan_runner.STEP4B_LOSSES (model sfan_v3d.yaml, 800 epochs, the arm's loss).
# * Arm V1 = the step-3 runs sfan__v3-dense__C__*__s{0,1,2} (same model config, loss = preset v1, 800 epochs; reuse
#   checked in reports/step4b_losses.md: identical config and bit-identical first two training epochs with the current
#   code), so it is not in the list.
# * Order = highest value first: seed 0 of the main arms + the strong peak setting, seeds 1-2 of MSE / V4, the LSE arm,
#   seeds 1-2 of V2-hot / DRO, then the single-seed lambda2 / top-k sensitivity (first to be cut); the second wave
#   (`extra`: item-7 combination probe + strong seeds 1-2) was chosen after seeds 0-1 of every main arm.
# * Resumable: a job whose primary run folder reports/runs/<run>/done.json exists is skipped; a job whose
#   running.pid points to a live process is skipped too (already running; checked again after waiting for a slot).
# * Slots are global: N_PARALLEL counts every live job of any runner (running.pid files under reports/runs/).
# * stdout/stderr of each job -> reports/runs/<primary run>/stdout.txt, preceded by the sha1 of the model / loss / runner
#   sources at the job's start (sfan.py may be edited concurrently during the matrix; provenance per run).
# * Bash 3.2 compatible (macOS /bin/bash): the job slots are polled, no `wait -n`.
# * THREADS (default 2) -> OMP_NUM_THREADS and --threads of every job. Measured on the M4 (sfan_v3d, 2 threads):
#   1 job 1.54 s/epoch, 4 jobs 3.67 s, 5 jobs 4.15 s per epoch (aggregate 0.65 / 1.09 / 1.20 epochs/s).
set -u
cd "$(dirname "$0")/.." || exit 1
# shellcheck disable=SC1091
source .venv/bin/activate
N_PAR="${1:-5}"
THREADS="${THREADS:-2}"
JOB_FILE="${2:-}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" VECLIB_MAXIMUM_THREADS="$THREADS"
RUNS=reports/runs
mkdir -p "$RUNS"

default_jobs() {   # highest value first: every main arm reaches 3 seeds before the single-seed lambda2 / top-k sweep
cat <<'JOBS'
--variant v3d-mse --seed 0
--variant v3d-v4 --seed 0
--variant v3d-v2hot --seed 0
--variant v3d-dro --seed 0
--variant v3d-strong --seed 0
--variant v3d-mse --seed 1
--variant v3d-v4 --seed 1
--variant v3d-mse --seed 2
--variant v3d-v4 --seed 2
--variant v3d-lse --seed 0
--variant v3d-v2hot --seed 1
--variant v3d-dro --seed 1
--variant v3d-v2hot --seed 2
--variant v3d-dro --seed 2
--variant v3d-l02 --seed 0
--variant v3d-l005 --seed 0
--variant v3d-top5 --seed 0
JOBS
}

extra_jobs() {   # second wave (JOB_FILE = extra), decided after seeds 0-1 of every main arm: no arm beat V1 on the
# {58, 71} rule, so the item-7 combination runs as a single-seed probe (V1 + V4 + DRO) and two slots confirm the
# strong peak setting (the "can the worst case be bought" question) with paired seeds 1 and 2
cat <<'JOBS'
--variant v3d-strong --seed 1
--variant v3d-strong --seed 2
--variant v3d-v4dro --seed 0
JOBS
}

if [ "$JOB_FILE" = "extra" ]; then JOBS=$(extra_jobs)
elif [ -n "$JOB_FILE" ]; then JOBS=$(grep -v '^[[:space:]]*#' "$JOB_FILE" | grep -v '^[[:space:]]*$')
else JOBS=$(default_jobs); fi

running() {   # number of live jobs (any runner): live pids in reports/runs/*/running.pid
  local n=0 f
  for f in "$RUNS"/*/running.pid; do
    [ -f "$f" ] || continue
    [ -f "$(dirname "$f")/done.json" ] && continue
    kill -0 "$(cat "$f")" 2>/dev/null && n=$((n + 1))
  done
  echo "$n"
}

claimed() {   # 0 if the job is finished or currently running
  local dir="$1"
  [ -f "$dir/done.json" ] && return 0
  [ -f "$dir/running.pid" ] && kill -0 "$(cat "$dir/running.pid")" 2>/dev/null && return 0
  return 1
}

provenance() {   # sha1 of the sources that define a run
  echo "# provenance $(date '+%F %T')"
  shasum src/thermal/models/sfan.py src/thermal/models/scan.py src/thermal/losses/*.py src/thermal/train/sfan_runner.py \
    src/thermal/train/loop.py | sed 's/^/# /'
}

SCRIPT=scripts/02b_train_sfan.py
PIDS=""
echo "$(date '+%F %T') runner: $(echo "$JOBS" | wc -l | tr -d ' ') jobs, $N_PAR in parallel"
while IFS= read -r LINE; do
  [ -z "$LINE" ] && continue
  # shellcheck disable=SC2086
  NAME=$(python -I $SCRIPT $LINE --print-name) || { echo "bad job: $LINE"; continue; }
  DIR="$RUNS/$NAME"
  if [ -f "$DIR/done.json" ]; then echo "$(date '+%F %T') skip (done)    $NAME"; continue; fi
  if [ -f "$DIR/running.pid" ] && kill -0 "$(cat "$DIR/running.pid")" 2>/dev/null; then
    echo "$(date '+%F %T') skip (running) $NAME"; continue
  fi
  while [ "$(running)" -ge "$N_PAR" ]; do sleep 20; done
  if claimed "$DIR"; then echo "$(date '+%F %T') skip (claimed meanwhile) $NAME"; continue; fi
  mkdir -p "$DIR"
  provenance > "$DIR/stdout.txt"
  # shellcheck disable=SC2086
  python -I $SCRIPT $LINE --threads "$THREADS" >> "$DIR/stdout.txt" 2>&1 &
  PID=$!
  echo "$PID" > "$DIR/running.pid"
  PIDS="$PIDS $PID"
  echo "$(date '+%F %T') start pid $PID $NAME  ($LINE)"
  sleep 5
done <<< "$JOBS"
for P in $PIDS; do while kill -0 "$P" 2>/dev/null; do sleep 30; done; done
echo "$(date '+%F %T') runner: all jobs finished"
echo "$JOBS" | while IFS= read -r LINE; do
  [ -z "$LINE" ] && continue
  # shellcheck disable=SC2086
  NAME=$(python -I $SCRIPT $LINE --print-name)
  if [ -f "$RUNS/$NAME/done.json" ]; then echo "  done   $NAME"; else echo "  FAILED $NAME (see $RUNS/$NAME/stdout.txt)"; fi
done
