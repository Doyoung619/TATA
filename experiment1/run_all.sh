#!/usr/bin/env bash
# One-shot entry point for the full TATA synthetic experiment suite.
#
# Usage:
#   bash /data1/doyoung/TATA/experiment1/run_all.sh   # run everything
#   bash run_all.sh --skip-existing                # resume / fill in gaps
#   bash run_all.sh --only 'A1_|A2_'               # subset
#   bash run_all.sh --parallel 4                   # fewer concurrent configs
#
set -euo pipefail
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

PY="/home/compu/miniforge3/envs/doyoung_env/bin/python"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

exec "$PY" run_all.py "$@"
