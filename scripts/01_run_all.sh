#!/usr/bin/env bash
# Step 1: every command behind reports/step1_anchors.md (venv active, repository root).
#   bash scripts/01_run_all.sh closed     # closed-form anchors (ridge Foster, EWMA-OLS), ~1-2 min
#   bash scripts/01_run_all.sh trained    # EWMA-TCN + TNN matrix, 4 parallel jobs x 1 thread, ~1 h on the M4
#   bash scripts/01_run_all.sh bench      # device timing benchmark, ~1 min
#   bash scripts/01_run_all.sh collect    # tables -> reports/runs/step1_tables.md
set -euo pipefail
cd "$(dirname "$0")/.."
PY="python -I"
RUN="$PY scripts/01_run_anchors.py"
JOBS=${JOBS:-4}

closed() {
  # fold C: Hammerstein vs Wiener ridge, EWMA-OLS 63/108 -- de-glitch off/on (brief modes + 2 extra settings)
  for m in "ridge_foster hammerstein" "ridge_foster wiener" "ewma_ols f63" "ewma_ols f108"; do
    set -- $m
    for dg in none median5 slew median5+slew; do $RUN --model $1 --variant $2 --fold C --deglitch $dg; done
    $RUN --model $1 --variant $2 --fold C --deglitch median5 --deglitch-window 21
    $RUN --model $1 --variant $2 --fold C --deglitch median5+slew --deglitch-window 21 --max-step 0.25
  done
  # folds A' and B' (de-glitch off and the step-1 choice)
  for f in A_prime B_prime; do
    for m in "ridge_foster hammerstein" "ridge_foster wiener" "ewma_ols f63" "ewma_ols f108"; do
      set -- $m
      $RUN --model $1 --variant $2 --fold $f --deglitch none
      $RUN --model $1 --variant $2 --fold $f --deglitch median5+slew --deglitch-window 21 --max-step 0.25
    done
  done
}

trained() {
  {
    for s in 0 1 2; do echo "--model ewma_tcn --fold C --seed $s"; done                  # stop: robust L-inf composite
    for s in 0 1 2; do echo "--model ewma_tcn --config configs/model/ewma_tcn_esmse.yaml --fold C --seed $s"; done  # stop: val MSE
    for s in 0 1 2; do for i in oracle cold; do echo "--model tnn --fold C --seed $s --init $i"; done; done
    for f in A_prime B_prime; do for i in oracle cold; do echo "--model tnn --fold $f --seed 0 --init $i"; done; done
  } | xargs -P "$JOBS" -I{} sh -c "$RUN {} --threads 1"
}

bench() { $PY scripts/01_bench_device.py --steps 30; }
collect() { $PY scripts/01_collect_results.py; }

"${1:-closed}"
