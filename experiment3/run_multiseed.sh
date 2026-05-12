#!/usr/bin/env bash
# Multi-seed parallel launcher for Experiment 3.
# For each seed in SEEDS, runs: prepare -> acquire -> 3 train_evals on GPUs 0,1,2 -> per-seed aggregate.
# After all seeds done, concatenates per-method CSVs across seeds and runs final aggregate
# (mean +/- SEM across seeds).
#
# Usage:
#   MODE=fast bash experiment3/run_multiseed.sh
#   MODE=main bash experiment3/run_multiseed.sh
#   SEEDS="0 1 2" MODE=fast bash experiment3/run_multiseed.sh
set -euo pipefail
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false

PY="${PY:-/home/compu/miniforge3/envs/doyoung_env/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

MODE="${MODE:-fast}"
SEEDS="${SEEDS:-0 1 2}"

if [[ "$MODE" == "main" ]]; then
    SHARED_BASE=( --max-examples 3000 --n-acq 600 --n-target-unlabeled 300 --n-test 300
                  --initial-size 64 --budget 128 --train-steps 60 --batch-size 2
                  --grad-accum 4 --max-length 512 --max-prompt-length 256 )
elif [[ "$MODE" == "fast" ]]; then
    SHARED_BASE=( --max-examples 1500 --n-acq 400 --n-target-unlabeled 200 --n-test 200
                  --initial-size 48 --budget 96 --train-steps 30 --batch-size 2
                  --grad-accum 4 --max-length 384 --max-prompt-length 192 )
else
    echo "[err] MODE must be 'fast' or 'main', got '$MODE'" >&2
    exit 2
fi

OUTROOT="experiment3/results_${MODE}_multiseed"
mkdir -p "$OUTROOT"
echo "=== MODE=$MODE  SEEDS='$SEEDS'  OUTROOT=$OUTROOT ==="
echo "=== Mode switching invalidates cache; first prepare will recompute. ==="

FIRST_SEED=true
for seed in $SEEDS; do
    SEED_OUT="$OUTROOT/seed${seed}"
    mkdir -p "$SEED_OUT"

    # Force cache rebuild on the first seed of this run (handles mode switching, stale cache).
    if [[ "$FIRST_SEED" == "true" ]]; then
        RECOMPUTE=( --recompute-cache true )
        FIRST_SEED=false
    else
        RECOMPUTE=()
    fi

    echo ""
    echo "=== SEED $seed: prepare ==="
    "$PY" experiment3/run_experiment3.py --stage prepare \
        --seed "$seed" --outdir "$SEED_OUT" \
        "${SHARED_BASE[@]}" "${RECOMPUTE[@]}"

    echo "=== SEED $seed: acquire ==="
    "$PY" experiment3/run_experiment3.py --stage acquire \
        --seed "$seed" --outdir "$SEED_OUT" \
        "${SHARED_BASE[@]}"

    echo "=== SEED $seed: train_eval (parallel on GPUs 0,1,2) ==="
    PIDS=()
    for i in 0 1 2; do
        case "$i" in
            0) METHOD=random ;;
            1) METHOD=dopt ;;
            2) METHOD=tata ;;
        esac
        METHOD_DIR="$SEED_OUT/$METHOD"
        mkdir -p "$METHOD_DIR"
        LOG="$METHOD_DIR/train_eval_${METHOD}.log"
        echo "[launch] seed=$seed GPU=$i method=$METHOD log=$LOG"
        CUDA_VISIBLE_DEVICES=$i "$PY" experiment3/run_experiment3.py \
            --stage train_eval --method "$METHOD" \
            --seed "$seed" --outdir "$METHOD_DIR" \
            "${SHARED_BASE[@]}" >"$LOG" 2>&1 &
        PIDS+=( $! )
    done
    RC=0
    for pid in "${PIDS[@]}"; do
        wait "$pid" || RC=$?
    done
    if [[ "$RC" -ne 0 ]]; then
        echo "[err] seed=$seed train_eval failed (rc=$RC)" >&2
        exit "$RC"
    fi
    echo "=== SEED $seed: per-seed aggregate ==="
    "$PY" experiment3/run_experiment3.py --stage aggregate \
        --input-root "$SEED_OUT" --outdir "$SEED_OUT" \
        --seed "$seed" "${SHARED_BASE[@]}"
done

echo ""
echo "=== Cross-seed concat + aggregate ==="
"$PY" - <<PYEOF
import pandas as pd
from pathlib import Path
outroot = Path("$OUTROOT")
seeds = "$SEEDS".split()
methods = ["random", "dopt", "tata"]
for m in methods:
    method_dir = outroot / m
    method_dir.mkdir(parents=True, exist_ok=True)
    eval_frames, sel_frames = [], []
    for s in seeds:
        ep = outroot / f"seed{s}" / m / f"eval_metrics_{m}.csv"
        sp = outroot / f"seed{s}" / m / f"selection_summary_{m}.csv"
        if ep.exists():
            eval_frames.append(pd.read_csv(ep))
        if sp.exists():
            sel_frames.append(pd.read_csv(sp))
    if eval_frames:
        pd.concat(eval_frames, ignore_index=True).to_csv(method_dir / f"eval_metrics_{m}.csv", index=False)
    if sel_frames:
        pd.concat(sel_frames, ignore_index=True).to_csv(method_dir / f"selection_summary_{m}.csv", index=False)
    print(f"[concat] {m}: {len(eval_frames)} seeds merged")
PYEOF

"$PY" experiment3/run_experiment3.py --stage aggregate \
    --input-root "$OUTROOT" --outdir "$OUTROOT" \
    --seed 0 "${SHARED_BASE[@]}"

echo "=== DONE: outputs in $OUTROOT ==="
