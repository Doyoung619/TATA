#!/usr/bin/env bash
# Multi-round acquisition: 5 rounds × batch_per_round=48 (total budget 240),
# 5 seeds × 3 methods on GPU 0/1/2 in parallel per seed.
set -euo pipefail
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false

PY="${PY:-/home/compu/miniforge3/envs/doyoung_env/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

SEEDS="${SEEDS:-0 1 2 3 4}"
ROUNDS="${ROUNDS:-5}"
BATCH_PER_ROUND="${BATCH_PER_ROUND:-48}"
TRAIN_STEPS="${TRAIN_STEPS:-80}"

# Acquisition pool params (must match prepare). Use the same n_acq=800 as v2.
SHARED_PREP=( --max-examples 3000 --n-acq 800 --n-target-unlabeled 300 --n-test 300
              --initial-size 64 --max-length 512 --max-prompt-length 256 )

# Per-method args for multiround.
SHARED_MR=( --rounds "$ROUNDS" --batch-per-round "$BATCH_PER_ROUND"
            --train-steps "$TRAIN_STEPS"
            --max-examples 3000 --n-acq 800 --n-target-unlabeled 300 --n-test 300
            --initial-size 64 --max-length 512 --max-prompt-length 256
            --batch-size 2 --grad-accum 4 )

OUTROOT="experiment3/results_multiround"
mkdir -p "$OUTROOT"
echo "=== MULTIROUND: SEEDS='$SEEDS' rounds=$ROUNDS batch_per_round=$BATCH_PER_ROUND train_steps=$TRAIN_STEPS ==="
echo "=== outroot=$OUTROOT ==="

# We need splits cached for each seed (prepare). Recompute on first if absent.
for seed in $SEEDS; do
    SEED_OUT="$OUTROOT/seed${seed}"
    mkdir -p "$SEED_OUT"

    if [[ ! -f "experiment3/cache/splits_seed_${seed}.json" ]]; then
        echo "=== SEED $seed: prepare (cached split missing) ==="
        "$PY" experiment3/run_experiment3.py --stage prepare \
            --seed "$seed" --outdir "$SEED_OUT" \
            "${SHARED_PREP[@]}" --budget "$((ROUNDS * BATCH_PER_ROUND))" \
            --train-steps "$TRAIN_STEPS"
    else
        echo "=== SEED $seed: split cached, skip prepare ==="
    fi

    echo "=== SEED $seed: 3 methods in parallel on GPU 0/1/2 ==="
    PIDS=()
    for i in 0 1 2; do
        case "$i" in
            0) METHOD=random ;;
            1) METHOD=dopt ;;
            2) METHOD=tata ;;
        esac
        METHOD_DIR="$SEED_OUT/$METHOD"
        mkdir -p "$METHOD_DIR"
        LOG="$METHOD_DIR/multiround_${METHOD}.log"
        echo "[launch] seed=$seed GPU=$i method=$METHOD log=$LOG"
        CUDA_VISIBLE_DEVICES=$i "$PY" experiment3/run_multiround.py \
            --method "$METHOD" --seed "$seed" --outdir "$METHOD_DIR" \
            "${SHARED_MR[@]}" >"$LOG" 2>&1 &
        PIDS+=( $! )
    done
    RC=0
    for pid in "${PIDS[@]}"; do
        wait "$pid" || RC=$?
    done
    if [[ "$RC" -ne 0 ]]; then
        echo "[err] seed=$seed failed (rc=$RC)" >&2
        exit "$RC"
    fi
done

echo "=== Concat per-method across seeds + aggregate + plot ==="
"$PY" experiment3/aggregate_multiround.py --root "$OUTROOT" --seeds $SEEDS

echo "=== DONE ==="
