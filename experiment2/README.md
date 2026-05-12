# Experiment 2 — TATA on Real Preference Data (frozen embeddings + logistic head)

This experiment uses **frozen sentence-transformer embeddings** and a **logistic
preference head** on the Anthropic/hh-rlhf preference dataset. It compares
three acquisition rules — Random, ADPO (D-optimal), and TATA — under a target
shift induced by KMeans clustering. **No LLM fine-tuning happens here**; that
is the role of Experiment 3.

## Pipeline

1. Load Anthropic/hh-rlhf (helpful-base split).
2. Split each example into prompt / chosen / rejected by longest common
   prefix, snapping to the last `"\n\nAssistant:"` boundary.
3. Encode `"Prompt: ... Response: ..."` with sentence-transformers
   (`all-MiniLM-L6-v2`).
4. Pair feature: `base_phi = emb_chosen - emb_rejected`, PCA to 128 dims,
   normalized to unit norm.
5. Pair representation `0.5*(emb_chosen+emb_rejected)` is KMeans-clustered
   (k = 4). The largest cluster is the target distribution.
6. The target-test set and target-unlabeled pool (for $\hat\Sigma_T$) are
   drawn from the target cluster only. The acquisition pool is a mixture of
   20% target-cluster examples and 80% non-target — so Random matches the
   acquisition marginal, while TATA should preferentially recover the target
   slice.
7. Active learning with logistic head: 10 rounds × batch 100, starting from
   100 initial labels. Methods compared: Random, ADPO, TATA.
8. Evaluation on target-test with `nll`, `brier`, `ece`, `accuracy`,
   `target_trace`, `selected_target_ratio`, `cumulative_target_ratio`.

Embeddings are cached to `cache/processed_embeddings.npz`; pass
`--recompute-cache true` to rebuild.

## Run

Debug (under 1 minute, single seed):

```
python experiment2/run_experiment2.py --debug
```

Main (3 seeds, ≈ a few minutes after the one-time embedding pass):

```
python experiment2/run_experiment2.py \
    --max-examples 8000 \
    --n-acq 3000 \
    --n-target-unlabeled 1000 \
    --n-test 1000 \
    --initial-size 100 \
    --batch-size 100 \
    --rounds 10 \
    --seeds 0 1 2 \
    --outdir experiment2/results
```

## Outputs

```
experiment2/results/
├── metrics.csv                      # per-seed-per-method-per-round
├── summary.csv                      # mean ± SEM aggregated over seeds
├── final_table.csv                  # final round mean ± SEM per method
├── fig_experiment2_main.{png,pdf}   # 2×3 panel of all 6 metrics
└── selection_ratio.png              # cumulative target selection ratio
```

## Expected qualitative result

- TATA improves target NLL, Brier, and/or ECE compared with Random and ADPO.
- TATA reduces `target_trace` faster than ADPO.
- TATA selects a higher fraction of target-cluster examples than ADPO and
  Random.
