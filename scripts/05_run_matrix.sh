#!/usr/bin/env bash
# Step 5b job runner (the specification step 5, §19, §23): the 5 cross-validation fold models of version Q (sfan_v3d, V1,
# 800 epochs, seed 0, fold C) and the stage-2 margin heads, N jobs of THREADS threads in parallel.
#
#   scripts/05_run_matrix.sh [N_PARALLEL] [JOB_FILE]           # default: 5 jobs, the built-in step-5b list; THREADS=2
#
# * One job = one line. Plain lines are arguments of scripts/02b_train_sfan.py (the CV fold models are registry
#   variants v3d-cv0 .. v3d-cv4 of thermal.train.sfan_runner.VARIANTS); a line starting with "margin " runs
#   scripts/05_margin_head.py with the rest of the line (V3 pinball margin head on a frozen, finished base run).
# * Resumable: a job whose primary run folder reports/runs/<run>/done.json exists is skipped; a job whose
#   running.pid points to a live process is skipped too (checked again after waiting for a slot).
# * Slots are global (live running.pid files under reports/runs), shared with the step-2b/3/4b runners.
# * stdout/stderr of each job -> reports/runs/<primary run>/stdout.txt; this runner logs to stdout.
# * Bash 3.2 compatible (macOS /bin/bash): the job slots are polled, no `wait -n`.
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

default_jobs() {   # the CV fold models first (the main cost), then the margin heads
cat <<'JOBS'
--variant v3d-cv0 --seed 0 --epochs 800
--variant v3d-cv1 --seed 0 --epochs 800
--variant v3d-cv2 --seed 0 --epochs 800
--variant v3d-cv3 --seed 0 --epochs 800
--variant v3d-cv4 --seed 0 --epochs 800
margin --base-run sfan__v3-dense__C__oracle__dg-slew1__s0 --name q95
margin --base-run sfan__v3-dense__C__oracle__dg-slew1__s1 --name q95
margin --base-run sfan__v3-dense__C__oracle__dg-slew1__s2 --name q95
margin --base-run sfan__v3-dense__C__oracle__dg-slew1__s0 --name v2asym
margin --base-run sfan__v3d-cv0__C__oracle__dg-slew1__s0 --name q95
margin --base-run sfan__v3d-cv1__C__oracle__dg-slew1__s0 --name q95
margin --base-run sfan__v3d-cv2__C__oracle__dg-slew1__s0 --name q95
margin --base-run sfan__v3d-cv3__C__oracle__dg-slew1__s0 --name q95
margin --base-run sfan__v3d-cv4__C__oracle__dg-slew1__s0 --name q95
margin --base-run sfan__v3d-cv0__C__oracle__dg-slew1__s0 --name v2asym
margin --base-run sfan__v3d-cv1__C__oracle__dg-slew1__s0 --name v2asym
margin --base-run sfan__v3d-cv2__C__oracle__dg-slew1__s0 --name v2asym
margin --base-run sfan__v3d-cv3__C__oracle__dg-slew1__s0 --name v2asym
margin --base-run sfan__v3d-cv4__C__oracle__dg-slew1__s0 --name v2asym
JOBS
}

if [ -n "$JOB_FILE" ]; then JOBS=$(grep -v '^[[:space:]]*#' "$JOB_FILE" | grep -v '^[[:space:]]*$'); else JOBS=$(default_jobs); fi

script_of() {   # "<script> <args>" of a job line
  case "$1" in
    margin\ *) echo "scripts/05_margin_head.py ${1#margin }";;
    *) echo "scripts/02b_train_sfan.py $1";;
  esac
}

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

PIDS=""
echo "$(date '+%F %T') runner: $(echo "$JOBS" | wc -l | tr -d ' ') jobs, $N_PAR in parallel"
while IFS= read -r LINE; do
  [ -z "$LINE" ] && continue
  CMD=$(script_of "$LINE")
  # shellcheck disable=SC2086
  NAME=$(python -I $CMD --print-name) || { echo "bad job: $LINE"; continue; }
  DIR="$RUNS/$NAME"
  if [ -f "$DIR/done.json" ]; then echo "$(date '+%F %T') skip (done)    $NAME"; continue; fi
  if [ -f "$DIR/running.pid" ] && kill -0 "$(cat "$DIR/running.pid")" 2>/dev/null; then
    echo "$(date '+%F %T') skip (running) $NAME"; continue
  fi
  while [ "$(running)" -ge "$N_PAR" ]; do sleep 20; done
  if claimed "$DIR"; then echo "$(date '+%F %T') skip (claimed meanwhile) $NAME"; continue; fi
  case "$LINE" in
    margin\ *)   # wait for the base run to finish
      BASE=$(echo "$LINE" | sed -n 's/.*--base-run \([^ ]*\).*/\1/p')
      while [ ! -f "$RUNS/$BASE/done.json" ]; do sleep 30; done;;
  esac
  mkdir -p "$DIR"
  # shellcheck disable=SC2086
  python -I $CMD --threads "$THREADS" > "$DIR/stdout.txt" 2>&1 &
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
  CMD=$(script_of "$LINE")
  # shellcheck disable=SC2086
  NAME=$(python -I $CMD --print-name)
  if [ -f "$RUNS/$NAME/done.json" ]; then echo "  done   $NAME"; else echo "  FAILED $NAME (see $RUNS/$NAME/stdout.txt)"; fi
done
