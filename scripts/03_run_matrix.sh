#!/usr/bin/env bash
# Step 3 job runner (the specification step 3, §20 item 9): SFAN 800-epoch runs on fold C, N jobs of THREADS threads in parallel.
#
#   scripts/03_run_matrix.sh [N_PARALLEL] [JOB_FILE]           # default: 5 jobs, the built-in step-3 list; THREADS=2
#
# * One job = one line of arguments for scripts/02b_train_sfan.py (built-in list below, or JOB_FILE); a line starting
#   with "stage2 " runs scripts/03_stage2.py with the rest of the line (drift state / S2 observer on a finished base).
# * Resumable: a job whose primary run folder reports/runs/<run>/done.json exists is skipped; a job whose
#   running.pid points to a live process is skipped too (already running; checked again after waiting for a slot).
# * Slots are global: N_PARALLEL counts every live step-2b/3 job (running.pid files), so several runner instances
#   (e.g. a second job file) never exceed N_PARALLEL together.
# * stdout/stderr of each job -> reports/runs/<primary run>/stdout.txt; this runner logs to stdout.
# * Bash 3.2 compatible (macOS /bin/bash): the job slots are polled, no `wait -n`.
# * THREADS (default 2) -> OMP_NUM_THREADS and --threads (torch.set_num_threads) of every job.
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

default_jobs() {   # highest value first; stage-2 drift / observer runs: scripts/03_stage2.py
cat <<'EOF'
--variant v3 --seed 0 --epochs 800
--variant v3 --seed 1 --epochs 800
--variant v3 --seed 2 --epochs 800
--variant v3-dense --seed 0 --epochs 800
--variant v3-dense --seed 1 --epochs 800
--variant v3-dense --seed 2 --epochs 800
EOF
}

if [ -n "$JOB_FILE" ]; then JOBS=$(grep -v '^[[:space:]]*#' "$JOB_FILE" | grep -v '^[[:space:]]*$'); else JOBS=$(default_jobs); fi

running() {   # number of live step-2b/3 jobs (any runner): live pids in reports/runs/*/running.pid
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
  case "$LINE" in
    stage2\ *) SCRIPT=scripts/03_stage2.py; ARGS="${LINE#stage2 }";;
    *) SCRIPT=scripts/02b_train_sfan.py; ARGS="$LINE";;
  esac
  # shellcheck disable=SC2086
  NAME=$(python -I $SCRIPT $ARGS --print-name) || { echo "bad job: $LINE"; continue; }
  DIR="$RUNS/$NAME"
  if [ -f "$DIR/done.json" ]; then echo "$(date '+%F %T') skip (done)    $NAME"; continue; fi
  if [ -f "$DIR/running.pid" ] && kill -0 "$(cat "$DIR/running.pid")" 2>/dev/null; then
    echo "$(date '+%F %T') skip (running) $NAME"; continue
  fi
  while [ "$(running)" -ge "$N_PAR" ]; do sleep 20; done
  if claimed "$DIR"; then echo "$(date '+%F %T') skip (claimed meanwhile) $NAME"; continue; fi
  case "$LINE" in
    stage2\ *)   # wait for the base run to finish
      BASE=$(echo "$ARGS" | sed -n 's/.*--base-run \([^ ]*\).*/\1/p')
      while [ ! -f "$RUNS/$BASE/done.json" ]; do sleep 30; done;;
  esac
  mkdir -p "$DIR"
  # shellcheck disable=SC2086
  python -I $SCRIPT $ARGS --threads "$THREADS" > "$DIR/stdout.txt" 2>&1 &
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
  case "$LINE" in
    stage2\ *) SCRIPT=scripts/03_stage2.py; ARGS="${LINE#stage2 }";;
    *) SCRIPT=scripts/02b_train_sfan.py; ARGS="$LINE";;
  esac
  # shellcheck disable=SC2086
  NAME=$(python -I $SCRIPT $ARGS --print-name)
  if [ -f "$RUNS/$NAME/done.json" ]; then echo "  done   $NAME"; else echo "  FAILED $NAME (see $RUNS/$NAME/stdout.txt)"; fi
done
