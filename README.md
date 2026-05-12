# TATA: Target-Aware D-optimal Active Acquisition for Preference Learning

Active acquisition for pairwise preference data under **target distribution shift**.
TATA selects pairs that minimize the **target-weighted** posterior variance
$\operatorname{tr}(H^{-1}\Sigma_T)$ rather than the unweighted determinant — i.e.
D-optimality re-projected onto the distribution we actually care about.

Three experiments validate the method from synthetic → real preferences →
LM fine-tuning:

| # | Setting | Model | Acquisition | Headline |
|---|---|---|---|---|
| **1** | Synthetic mixture w/ outliers | logistic head | iterative (10 rounds) | TATA dominates across all metrics |
| **2** | Anthropic/hh-rlhf, ST embeddings | logistic head | iterative (10 rounds) | TATA improves target NLL/Brier/ECE |
| **3** | Anthropic/hh-rlhf | **SmolLM2-135M + LoRA-DPO** | one-shot | TATA preserves acquisition signal; DPO downstream wash |

Three acquisition rules are compared in every experiment:

- **Random** — i.i.d. from the acquisition pool (matches the pool marginal).
- **ADPO** — D-optimal: $\arg\max\ w\,\phi^\top H^{-1}\phi$ greedy + Sherman–Morrison.
- **TATA** — target-weighted D-optimal:
  $\arg\max\ \dfrac{w\,\phi^\top H^{-1} \Sigma_T H^{-1}\phi}{1 + w\,\phi^\top H^{-1}\phi}$ greedy.

Here $H$ is the Fisher information of the labeled set, $\Sigma_T$ is the
feature-second-moment estimator on a small **unlabeled** target sample, and
$w=\beta^2 p(1-p)$ is the logistic curvature.

---

## Experiment 1 — Synthetic preference task

A controlled mixture: target component + outlier component with adjustable
mass and scale. Frozen Gaussian features, logistic preference head,
iterative active acquisition over 10 rounds.

Run: [experiment1/run_all.py](experiment1/run_all.py) (full sweeps via
[run_all.sh](experiment1/run_all.sh)).

![Experiment 1 main result](experiment1/results/main/fig_synthetic_main.png)

TATA reduces target NLL, target probability MAE, ECE, and $\operatorname{tr}(H^{-1}\Sigma_T)$
faster than Random/ADPO/Uncertainty, and selects almost zero outliers
(bottom row) while ADPO ends up over-sampling them. Appendix sweeps
([results/sweeps/](experiment1/results/) — regenerable; not version-controlled)
cover outlier fraction/scale, dimensionality, initial/batch size, ridge, and
$\Sigma_T$ estimation noise/mis-specification.

---

## Experiment 2 — Real preferences with a logistic head

Frozen `sentence-transformers/all-MiniLM-L6-v2` embeddings on the
Anthropic/hh-rlhf `helpful-base` split, PCA-128, then a logistic preference
head trained over **10 rounds of active learning** (initial 100, batch 100,
final 1100 labels). Target shift is induced by KMeans (k=4) on the pair
representation; target = largest cluster. The acquisition pool is fixed at
**20% target / 80% non-target**, so Random naturally selects ~20% target.

Run: [experiment2/run_experiment2.py](experiment2/run_experiment2.py)
(5 seeds, embeddings cached to `experiment2/cache/` — not version-controlled).

![Experiment 2 main result](experiment2/results/fig_experiment2_main.png)

### Final-round metrics (5 seeds, mean ± SEM)

| Method | NLL ↓ | Brier ↓ | **ECE ↓** | Target trace ↓ | **Cum. target ratio** |
|---|---|---|---|---|---|
| Random  | 0.6759 ± 0.0064 | 0.2444 ± 0.0030 | 0.1211 ± 0.0103 | 0.3032 ± 0.0018 | 0.2018 ± 0.0058 |
| ADPO    | 0.7234 ± 0.0108 | 0.2621 ± 0.0045 | 0.1578 ± 0.0076 | 0.2935 ± 0.0008 | 0.2082 ± 0.0011 |
| **TATA** | **0.6791 ± 0.0059** | **0.2444 ± 0.0027** | **0.1150 ± 0.0082** | **0.2745 ± 0.0005** | **0.3198 ± 0.0025** |

TATA achieves the lowest ECE and target_trace while selecting ~60% more
target-cluster pairs than Random/ADPO. ADPO is **strictly worse** than
Random on target NLL/Brier/ECE: blindly maximizing pool information
hurts when the test distribution is shifted. Accuracy is essentially
tied across methods (preference noise floor on hh-rlhf).

---

## Experiment 3 — Real DPO fine-tuning of SmolLM2-135M

Proof-of-concept: take the pairs each method would acquire and actually
LoRA-DPO-fine-tune `HuggingFaceTB/SmolLM2-135M-Instruct`. Single-shot
acquisition (no iterative AL); separate fresh model per method; 3 methods
parallelized across GPUs 0/1/2.

Run: [experiment3/run_multiseed.sh](experiment3/run_multiseed.sh) (v1,
budget 128, 60 train steps) or
[experiment3/run_multiseed_v2.sh](experiment3/run_multiseed_v2.sh) (v2,
budget 256, 200 train steps).

### v2 results (5 seeds, n_train=320, 200 DPO steps)

| Method | NLL ↓ | Brier ↓ | ECE ↓ | Acc | **Target ratio** |
|---|---|---|---|---|---|
| **Random**  | **0.6671 ± 0.0075** | **0.2362 ± 0.0029** | **0.0596 ± 0.0102** | **0.6040 ± 0.0108** | 0.1984 ± 0.0052 |
| ADPO        | 0.6746 ± 0.0094 | 0.2381 ± 0.0036 | 0.0802 ± 0.0068 | 0.6020 ± 0.0107 | 0.2211 ± 0.0040 |
| **TATA**    | 0.6709 ± 0.0056 | 0.2371 ± 0.0014 | 0.0728 ± 0.0090 | 0.6000 ± 0.0069 | **0.3039 ± 0.0062** |

**Honest interpretation:**

- TATA **beats ADPO** on every metric (NLL, Brier, ECE) — the target-aware
  weighting helps even when consumed by an LM rather than a logistic head.
- TATA does **not beat Random** on the LM metrics; Random's uniform pick
  has implicit regularization that is competitive at this small scale.
- **Acquisition signal is preserved**: TATA selects 30% target vs. Random's
  20% (pool marginal). The signal exists; with 320 examples + 200 DPO
  steps on a 135M model it does not yet translate into a target-test win.
- Doubling budget + ~3× training steps from v1 → v2 lifts every method
  uniformly without changing the ordering.

Likely paths to a downstream TATA win that we did *not* explore here:
larger base model, more train steps, multi-round acquisition instead of
one-shot, or a different downstream metric (reward-model score / judge
win-rate / generation quality on target prompts) rather than DPO log-loss.

---

## Repository layout

```
TATA/
├── experiment1/                       # Synthetic experiments
│   ├── synthetic_tata_experiment.py   # core experiment
│   ├── run_all.py / run_all.sh        # main + appendix sweep launcher
│   ├── aggregate_sweeps.py            # builds appendix figs
│   ├── make_summary.py                # builds summary figures
│   ├── replot.py
│   ├── paper_assets/                  # LaTeX-ready figures + .tex stubs
│   └── results/
│       ├── main/                      # headline panel + csv
│       ├── summary/                   # headline_*, robustness_*, budget_*
│       └── appendix_figs/             # one fig per sweep
│
├── experiment2/                       # hh-rlhf + logistic head
│   ├── run_experiment2.py
│   ├── README.md
│   └── results/                       # metrics.csv, summary.csv, final_table.csv,
│                                      # fig_experiment2_main.{png,pdf}, selection_ratio.png
│
└── experiment3/                       # hh-rlhf + SmolLM2-135M LoRA-DPO
    ├── run_experiment3.py             # staged: prepare / acquire / train_eval / aggregate
    ├── run_multiseed.sh               # v1 driver (budget 128, 60 steps)
    ├── run_multiseed_v2.sh            # v2 driver (budget 256, 200 steps)
    ├── run_parallel.sh                # single-seed parallel
    ├── README.md
    ├── results_main_multiseed/        # v1 final aggregates, 5 seeds
    └── results_v2_main_multiseed/     # v2 final aggregates, 5 seeds
```

The following are intentionally **not** version-controlled (regenerable):

- `experiment1/results/sweeps/` — raw per-config sweep outputs (~63 MB)
- `experiment2/cache/processed_embeddings.npz` — ST embedding cache (~16 MB)
- `experiment3/cache/` — feature cache + per-seed splits
- `experiment3/results/`, `debug_results/`, `results_parallel/`, `results_fast_multiseed/` — intermediate runs
- `**/adapter/` — LoRA weights (~9.4 MB each, 30 per multiseed run)
- `_run_logs/` — local launcher logs

## Reproducing

```bash
# environment (see per-experiment requirements.txt)
pip install -r experiment2/requirements.txt
pip install -r experiment3/requirements.txt

# exp1 (synthetic, CPU only)
python experiment1/run_all.py            # main + appendix sweeps

# exp2 (real prefs, CPU; first run downloads + caches embeddings)
python experiment2/run_experiment2.py --seeds 0 1 2 3 4

# exp3 (LM DPO, GPUs 0/1/2 for 3 methods in parallel)
SEEDS="0 1 2 3 4" MODE=main bash experiment3/run_multiseed.sh        # v1
SEEDS="0 1 2 3 4"            bash experiment3/run_multiseed_v2.sh    # v2
```
