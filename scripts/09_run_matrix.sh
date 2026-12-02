#!/usr/bin/env bash
# Step 9a job runner (the specification step 9, §3 folds A'/B', §23, §25): the default model configs/model/sfan_v3d.yaml on the
# cross-folds A' (TNN split: test 60, 62, 74; val 58, 65, 72) and B' (pfNDM split: test 65, 72; val 58), 800 epochs,
# N jobs of THREADS threads in parallel.
#
#   scripts/09_run_matrix.sh [N_PARALLEL] [JOB_FILE]      # default: 5 jobs, the built-in step-9a list; THREADS=2
#
# * One job = one line. Plain lines are arguments of scripts/02b_train_sfan.py (variants of
#   thermal.train.sfan_runner.VARIANTS: v3d-v1 = V1 headline arm, v3d-gdro = V1 + globally normalised group-DRO,
#   v3d-strong = lambda2 0.5 / top-1 %, v3d-v1-trainval = published practice: train + val, fixed 800 epochs, no early
#   stopping); a line starting with "margin " runs scripts/05_margin_head.py with the rest of the line (V3 pinball
#   margin head on a frozen, finished base: the upper bound y+raw needed by the offset-transfer check of §25; the
#   runner waits for the base's done.json).
# * Order = the brief's priorities: (1) V1 x 3 seeds on A' and B'; (3) re-validation candidates, seed 0 of every arm
#   before seed 1; (5) published practice; (4) the margin heads (cheap, ~1.5 min each) last because they need the
#   finished bases. (2) ensembles need no training (scripts/09_ensemble.py).
# * Early stopping on A'/B' (no code change needed: train.loop.fit scores every validation profile): score =
#   mean_p + 0.5 max_p of the cold-init robust L-inf after the 20-min burn-in over the fold's val set; patience 20
#   evaluations, min 100 epochs; best EMA weights restored (v3d-v1-trainval: final EMA weights).
# * Resumable: a job whose primary run folder reports/runs/<run>/done.json exists is skipped; a job whose
#   running.pid points to a live process is skipped too (checked again after waiting for a slot).
# * Slots are global (live running.pid files under reports/runs), shared with the other step runners.
# * stdout/stderr of each job -> reports/runs/<primary run>/stdout.txt, preceded by the sha1 of the sources that
#   define a run; this runner logs to its own stdout (redirect to reports/runs/_matrix/step9a_runner.log).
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

default_jobs() {
cat <<'JOBS'
--variant v3d-v1 --fold A_prime --seed 0
--variant v3d-v1 --fold B_prime --seed 0
--variant v3d-v1 --fold A_prime --seed 1
--variant v3d-v1 --fold B_prime --seed 1
--variant v3d-v1 --fold A_prime --seed 2
--variant v3d-v1 --fold B_prime --seed 2
--variant v3d-gdro --fold A_prime --seed 0
--variant v3d-strong --fold A_prime --seed 0
--variant v3d-gdro --fold B_prime --seed 0
--variant v3d-strong --fold B_prime --seed 0
--variant v3d-gdro --fold A_prime --seed 1
--variant v3d-strong --fold A_prime --seed 1
--variant v3d-gdro --fold B_prime --seed 1
--variant v3d-strong --fold B_prime --seed 1
--variant v3d-v1-trainval --fold A_prime --seed 0
--variant v3d-v1-trainval --fold B_prime --seed 0
margin --base-run sfan__v3d-v1__A_prime__oracle__dg-slew1__s0 --name q95
margin --base-run sfan__v3d-v1__A_prime__oracle__dg-slew1__s1 --name q95
margin --base-run sfan__v3d-v1__A_prime__oracle__dg-slew1__s2 --name q95
margin --base-run sfan__v3d-v1__B_prime__oracle__dg-slew1__s0 --name q95
margin --base-run sfan__v3d-v1__B_prime__oracle__dg-slew1__s1 --name q95
margin --base-run sfan__v3d-v1__B_prime__oracle__dg-slew1__s2 --name q95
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

provenance() {   # sha1 of the sources that define a run
  echo "# provenance $(date '+%F %T')"
  shasum src/thermal/models/sfan.py src/thermal/models/scan.py src/thermal/losses/*.py src/thermal/train/sfan_runner.py \
    src/thermal/train/loop.py | sed 's/^/# /'
}

PIDS=""
echo "$(date '+%F %T') runner: $(echo "$JOBS" | wc -l | tr -d ' ') jobs, $N_PAR in parallel, $THREADS threads each"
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
  case "$LINE" in
    margin\ *)   # wait for the base run to finish; give up when the base has neither done.json nor a live process
      BASE=$(echo "$LINE" | sed -n 's/.*--base-run \([^ ]*\).*/\1/p')
      BASE_OK=1
      while [ ! -f "$RUNS/$BASE/done.json" ]; do
        if [ -f "$RUNS/$BASE/running.pid" ] && kill -0 "$(cat "$RUNS/$BASE/running.pid")" 2>/dev/null; then sleep 30
        elif [ -f "$RUNS/$BASE/running.pid" ]; then BASE_OK=0; break   # base started and died without done.json
        else sleep 30; fi                                               # base not started yet (queued earlier)
      done
      if [ "$BASE_OK" = 0 ]; then echo "$(date '+%F %T') FAILED base $BASE -> skip $NAME"; continue; fi;;
  esac
  while [ "$(running)" -ge "$N_PAR" ]; do sleep 20; done
  if claimed "$DIR"; then echo "$(date '+%F %T') skip (claimed meanwhile) $NAME"; continue; fi
  mkdir -p "$DIR"
  provenance > "$DIR/stdout.txt"
  # shellcheck disable=SC2086
  python -I $CMD --threads "$THREADS" >> "$DIR/stdout.txt" 2>&1 &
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
