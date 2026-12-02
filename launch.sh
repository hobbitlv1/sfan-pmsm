#!/usr/bin/env bash
# Automatic one-command setup & reproduction launcher for SFAN v3d (macOS / Linux).
# Examples:
#   ./launch.sh                     # creates .sfan-therm, installs deps, runs doctor + verify + eval (if data)
#   ./launch.sh verify              # zero-dataset verification (checksums, unit tests, C99 firmware)
#   ./launch.sh download            # fetch public RWTH + HUST datasets (and Paderborn if Kaggle CLI is set up)
#   ./launch.sh eval                # score the bundled checkpoints and check them against the article
#   ./launch.sh train --mode quick  # train 1 SFAN v3d seed from scratch on Fold C
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: python3 (>= 3.11) is required." >&2
  exit 1
fi

VENV_DIR="${SFAN_VENV_DIR:-$ROOT_DIR/.sfan-therm}"
if [ ! -d "$VENV_DIR" ]; then
  echo "[launch] Creating isolated virtual environment in $VENV_DIR ..."
  "$PYTHON_BIN" -m venv --prompt sfan-therm "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

if [ ! -f "$VENV_DIR/.sfan_installed" ]; then
  echo "[launch] Upgrading pip and installing SFAN dependencies ..."
  python -m pip install --upgrade pip >/dev/null
  python -m pip install -r requirements.txt
  python -m pip install --no-deps -e .
  touch "$VENV_DIR/.sfan_installed"
fi

if [ "$#" -eq 0 ]; then
  exec python reproduce.py all
else
  exec python reproduce.py "$@"
fi
