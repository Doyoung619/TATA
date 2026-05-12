#!/usr/bin/env bash
# Parallel launcher for Experiment 3: prepare -> acquire -> 3 train_eval on GPUs 0,1,2 -> aggregate
#
# Usage:
#   bash experiment3/run_parallel.sh                  # default (fast) config
#   bash experiment3/run_parallel.sh --debug          # very small smoke test
#
set -euo pipefail
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false

PY="${PY:-/home/compu/miniforge3/envs/doyoung_env/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# ---- Shared run knobs ----
MODE="${MODE:-fast}"                # fast | main
EXTRA_ARGS=( "$@" )

if [[ "$MODE" == "main" ]]; then
    SHARED=( --max-examples 3000 --n-acq 600 --n-target-unlabeled 300 --n-test 300
             --initial-size 64 --budget 128 --train-steps 60 --batch-size 2
             --grad-accum 4 --max-length 512 --max-prompt-length 256 --seed 0 )
else
    SHARED=( --max-examples 1500 --n-acq 400 --n-target-unlabeled 200 --n-test 200
             --initial-size 48 --budget 96 --train-steps 30 --batch-size 2
             --grad-accum 4 --max-length 384 --max-prompt-length 192 --seed 0 )
fi

OUTROOT="experiment3/results_parallel"
mkdir -p "$OUTROOT"

echo "=== STAGE prepare ==="
"$PY" experiment3/run_experiment3.py --stage prepare --outdir "$OUTROOT" \
    "${SHARED[@]}" "${EXTRA_ARGS[@]}"

echo "=== STAGE acquire ==="
"$PY" experiment3/run_experiment3.py --stage acquire --outdir "$OUTROOT" \
    "${SHARED[@]}" "${EXTRA_ARGS[@]}"

echo "=== STAGE train_eval (parallel on GPUs 0,1,2) ==="
PIDS=()
for i in 0 1 2; do
    case "$i" in
        0) METHOD=random ;;
        1) METHOD=dopt ;;
        2) METHOD=tata ;;
    esac
    METHOD_DIR="$OUTROOT/$METHOD"
    mkdir -p "$METHOD_DIR"
    LOG="$METHOD_DIR/train_eval_$METHOD.log"
    echo "[launch] GPU$i -> $METHOD  (log: $LOG)"
    CUDA_VISIBLE_DEVICES=$i "$PY" experiment3/run_experiment3.py \
        --stage train_eval --method "$METHOD" --outdir "$METHOD_DIR" \
        "${SHARED[@]}" "${EXTRA_ARGS[@]}" >"$LOG" 2>&1 &
    PIDS+=( $! )
done

RC=0
for pid in "${PIDS[@]}"; do
    wait "$pid" || RC=$?
done
echo "All train_eval workers exited (rc=$RC)."

echo "=== STAGE aggregate ==="
"$PY" experiment3/run_experiment3.py --stage aggregate \
    --input-root "$OUTROOT" --outdir "$OUTROOT" \
    "${SHARED[@]}" "${EXTRA_ARGS[@]}"

exit $RC
