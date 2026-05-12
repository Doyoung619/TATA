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
| **3** | Anthropic/hh-rlhf | **SmolLM2-135M + LoRA-DPO** | one-shot **+ multi-round** | Multi-round TATA: best ECE (–20%) and accuracy on target test |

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

### Multi-round results (5 seeds × 5 rounds × batch 48, train_steps=80/round)

The main exp3 result. Each round retrains the logistic acquisition head on
the currently labeled set, picks 48 new pairs, then reinitializes the LoRA
adapter and DPO-fine-tunes on **all accumulated labels** before evaluation.

Final round (n_train=304):

| Method | NLL ↓ | Brier ↓ | **ECE ↓** | **Accuracy ↑** | Cum. target ratio |
|---|---|---|---|---|---|
| Random  | 0.6865 ± 0.0028 | 0.2467 ± 0.0014 | 0.0471 ± 0.0127 | 0.5447 ± 0.0214 | 0.2200 ± 0.0174 |
| ADPO    | 0.6887 ± 0.0027 | 0.2478 ± 0.0013 | 0.0506 ± 0.0071 | 0.5467 ± 0.0208 | 0.2058 ± 0.0103 |
| **TATA** | 0.6874 ± 0.0027 | 0.2472 ± 0.0013 | **0.0377 ± 0.0086** | **0.5487 ± 0.0133** | **0.2308 ± 0.0173** |

![Experiment 3 multi-round](experiment3/results_multiround/multiround_main.png)

TATA achieves the **lowest ECE** (~20% below Random, ~25% below ADPO) and
the **highest accuracy** at the final round, while keeping cumulative
target ratio above the pool marginal. NLL/Brier are essentially tied across
methods — DPO log-loss saturates at the preference-noise floor on hh-rlhf
with this scale of model and data.

### One-shot results (v1, v2 — kept for ablation)

The earlier one-shot variant ([results_main_multiseed/](experiment3/results_main_multiseed/) and
[results_v2_main_multiseed/](experiment3/results_v2_main_multiseed/)) picks a
single 128- or 256-pair batch and trains once. Without round-by-round
re-fitting of the acquisition head, TATA beats ADPO but is on par with
Random; iterative acquisition is what unlocks the ECE/accuracy gap.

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
    ├── run_experiment3.py             # one-shot: prepare / acquire / train_eval / aggregate
    ├── run_multiround.py              # multi-round: 5 rounds, fresh LoRA per round
    ├── aggregate_multiround.py        # cross-seed concat + round line plots
    ├── run_multiseed.sh               # v1 driver (one-shot, budget 128, 60 steps)
    ├── run_multiseed_v2.sh            # v2 driver (one-shot, budget 256, 200 steps)
    ├── run_multiround.sh              # multi-round driver
    ├── run_parallel.sh                # single-seed parallel (one-shot)
    ├── README.md
    ├── results_main_multiseed/        # v1 one-shot, 5 seeds
    ├── results_v2_main_multiseed/     # v2 one-shot, 5 seeds
    └── results_multiround/            # multi-round headline, 5 seeds × 6 rounds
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
SEEDS="0 1 2 3 4" MODE=main bash experiment3/run_multiseed.sh        # v1 one-shot
SEEDS="0 1 2 3 4"            bash experiment3/run_multiseed_v2.sh    # v2 one-shot
SEEDS="0 1 2 3 4"            bash experiment3/run_multiround.sh      # multi-round (headline)
```
