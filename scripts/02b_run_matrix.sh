#!/usr/bin/env bash
# Step 2b job runner (the specification step 2, §17): the SFAN ablation matrix on fold C, N single-threaded jobs in parallel.
#
#   scripts/02b_run_matrix.sh [N_PARALLEL] [JOB_FILE]          # default: 4 jobs, the built-in job list
#
# * One job = one line of arguments for scripts/02b_train_sfan.py (built-in list below, or JOB_FILE).
# * Resumable: a job whose primary run folder reports/runs/<run>/done.json exists is skipped; a job whose
#   running.pid points to a live process is skipped too (already running; checked again after waiting for a slot).
# * Slots are global: N_PARALLEL counts every live step-2b job (running.pid files), so several runner instances
#   (e.g. a second job file) never exceed N_PARALLEL together.
# * stdout/stderr of each job -> reports/runs/<primary run>/stdout.txt; this runner logs to stdout.
# * Bash 3.2 compatible (macOS /bin/bash): the job slots are polled, no `wait -n`.
# * OMP_NUM_THREADS=1 and --threads 1 (torch.set_num_threads(1)) for every job.
set -u
cd "$(dirname "$0")/.." || exit 1
# shellcheck disable=SC1091
source .venv/bin/activate
N_PAR="${1:-4}"
JOB_FILE="${2:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
RUNS=reports/runs
mkdir -p "$RUNS"

default_jobs() {
cat <<'EOF'
--variant default --seed 0
--variant default --seed 1
--variant default --seed 2
--variant mse --seed 0
--variant zoh --seed 0
--variant nocorr --seed 0
--variant wiener --seed 0
--variant dense --seed 0
--variant lti --seed 0
--variant k1 --seed 0
--variant k2 --seed 0
--variant k4 --seed 0
--variant j2 --seed 0
--variant j6 --seed 0
--variant unanchored --seed 0
--variant beta-ln3 --seed 0
--variant ridge-ws --seed 0
--variant coldtrain-bi --seed 0
--variant spen --seed 0 --model configs/model/spen.yaml
EOF
}

if [ -n "$JOB_FILE" ]; then JOBS=$(grep -v '^[[:space:]]*#' "$JOB_FILE" | grep -v '^[[:space:]]*$'); else JOBS=$(default_jobs); fi

running() {   # number of live step-2b jobs (any runner): live pids in reports/runs/*/running.pid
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
while IFS= read -r ARGS; do
  [ -z "$ARGS" ] && continue
  # shellcheck disable=SC2086
  NAME=$(python -I scripts/02b_train_sfan.py $ARGS --print-name) || { echo "bad job: $ARGS"; continue; }
  DIR="$RUNS/$NAME"
  if [ -f "$DIR/done.json" ]; then echo "$(date '+%F %T') skip (done)    $NAME"; continue; fi
  if [ -f "$DIR/running.pid" ] && kill -0 "$(cat "$DIR/running.pid")" 2>/dev/null; then
    echo "$(date '+%F %T') skip (running) $NAME"; continue
  fi
  while [ "$(running)" -ge "$N_PAR" ]; do sleep 20; done
  if claimed "$DIR"; then echo "$(date '+%F %T') skip (claimed meanwhile) $NAME"; continue; fi
  mkdir -p "$DIR"
  # shellcheck disable=SC2086
  python -I scripts/02b_train_sfan.py $ARGS --threads 1 > "$DIR/stdout.txt" 2>&1 &
  PID=$!
  echo "$PID" > "$DIR/running.pid"
  PIDS="$PIDS $PID"
  echo "$(date '+%F %T') start pid $PID $NAME  ($ARGS)"
  sleep 5
done <<< "$JOBS"
for P in $PIDS; do while kill -0 "$P" 2>/dev/null; do sleep 30; done; done
echo "$(date '+%F %T') runner: all jobs finished"
for ARGS in $(echo "$JOBS" | tr ' ' '#'); do
  A=$(echo "$ARGS" | tr '#' ' ')
  # shellcheck disable=SC2086
  NAME=$(python -I scripts/02b_train_sfan.py $A --print-name)
  if [ -f "$RUNS/$NAME/done.json" ]; then echo "  done   $NAME"; else echo "  FAILED $NAME (see $RUNS/$NAME/stdout.txt)"; fi
done
