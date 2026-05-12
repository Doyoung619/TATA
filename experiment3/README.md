# Experiment 3 — TATA on Tiny-Model DPO Fine-Tuning (proof of concept)

This is a **tiny open-model DPO fine-tuning proof-of-concept**. It uses
**one-shot acquisition only** — the three acquisition methods (Random, ADPO,
TATA) each select a single batch from a target-shifted acquisition pool, then a
fresh copy of [`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
is **LoRA-DPO-fine-tuned** on `initial + selected` and evaluated on the
target-test set. The goal is **not** state-of-the-art alignment performance;
it is to show that TATA-selected data has promise when actually used for DPO.

## Pipeline

The script is staged so the expensive parts run once and the LM training
parallelizes cleanly across GPUs.

```
prepare   -> load+filter HH-RLHF, sentence-transformer encode, PCA, KMeans,
             write cache/processed_pairs.jsonl, cache/acquisition_features.npz,
             cache/splits_seed_<seed>.json
acquire   -> train logistic acquisition head on the initial set, select
             one batch per method, write cache/selected_indices_seed_<seed>.json
train_eval (per method, gets its own GPU via CUDA_VISIBLE_DEVICES):
          -> load fresh SmolLM2 + reference SmolLM2, attach LoRA, DPO-train
             on initial+selected for `--train-steps`, evaluate on target test,
             save adapter, eval_metrics_<method>.csv, selection_summary_<method>.csv
aggregate -> merge per-method CSVs, write eval_metrics.csv,
             selection_summary.csv, tiny_dpo_results.{png,pdf},
             selection_target_ratio.png
all_parallel -> run prepare, acquire, three train_eval in parallel
                (GPU 0,1,2 -> random, dopt, tata), then aggregate
```

The cache files and per-method output directories ensure no race conditions:
only `prepare` writes the cache, only `acquire` writes
`selected_indices_seed_<seed>.json`, and each `train_eval` worker writes
only to `results_parallel/<method>/`.

## Run

### Debug single process (smoke test, under 1 minute on one GPU)
```
python experiment3/run_experiment3.py --debug --stage all_parallel \
    --outdir experiment3/debug_results
```

### Parallel fast run on GPUs 0,1,2 (recommended)
```
bash experiment3/run_parallel.sh
```

### Explicit fast parallel commands
```
python experiment3/run_experiment3.py --stage prepare \
    --max-examples 1500 --n-acq 400 --n-target-unlabeled 200 --n-test 200 \
    --initial-size 48 --budget 96 --train-steps 30 --max-length 384 \
    --seed 0 --outdir experiment3/results_parallel

python experiment3/run_experiment3.py --stage acquire \
    --max-examples 1500 --n-acq 400 --n-target-unlabeled 200 --n-test 200 \
    --initial-size 48 --budget 96 --seed 0 \
    --outdir experiment3/results_parallel

CUDA_VISIBLE_DEVICES=0 python experiment3/run_experiment3.py \
    --stage train_eval --method random \
    --max-examples 1500 --n-acq 400 --n-target-unlabeled 200 --n-test 200 \
    --initial-size 48 --budget 96 --train-steps 30 --max-length 384 \
    --seed 0 --outdir experiment3/results_parallel/random &

CUDA_VISIBLE_DEVICES=1 python experiment3/run_experiment3.py \
    --stage train_eval --method dopt \
    --max-examples 1500 --n-acq 400 --n-target-unlabeled 200 --n-test 200 \
    --initial-size 48 --budget 96 --train-steps 30 --max-length 384 \
    --seed 0 --outdir experiment3/results_parallel/dopt &

CUDA_VISIBLE_DEVICES=2 python experiment3/run_experiment3.py \
    --stage train_eval --method tata \
    --max-examples 1500 --n-acq 400 --n-target-unlabeled 200 --n-test 200 \
    --initial-size 48 --budget 96 --train-steps 30 --max-length 384 \
    --seed 0 --outdir experiment3/results_parallel/tata &

wait

python experiment3/run_experiment3.py --stage aggregate \
    --input-root experiment3/results_parallel \
    --outdir experiment3/results_parallel
```

### Main run (60 train steps, max-length 512)
Use `MODE=main bash experiment3/run_parallel.sh` or expand the explicit
commands above with `--max-examples 3000 --n-acq 600 --train-steps 60
--max-length 512`.

## Outputs

```
experiment3/results_parallel/
├── random/
│   ├── adapter/                 # LoRA adapter
│   ├── eval_metrics_random.csv
│   ├── selection_summary_random.csv
│   └── train_eval_random.log
├── dopt/...
├── tata/...
├── eval_metrics.csv             # all methods merged
├── selection_summary.csv        # all methods merged
├── tiny_dpo_results.{png,pdf}   # 1×4 bar chart: NLL, Brier, ECE, Accuracy
└── selection_target_ratio.png   # bar chart of target-cluster selection rate
```

## Expected qualitative result

- TATA has lower target NLL, Brier, or ECE than Random and ADPO.
- TATA selects a higher fraction of target-cluster examples than ADPO.
- Accuracy is competitive but does not need to be the best.

This experiment is intentionally small. Its role in the paper is to show that
TATA-selected examples remain useful when **actually fine-tuning** an LM,
even at the proof-of-concept scale of SmolLM2-135M with 30 training steps.
