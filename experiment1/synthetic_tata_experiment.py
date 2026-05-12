"""Synthetic active-learning experiment for TATA.

Compares acquisition strategies (random, uncertainty, D-optimal, TATA-identity,
TATA) on a controlled binary preference task. Acquisition pool is contaminated
with outliers in feature directions that are irrelevant to the target task.
TATA should down-weight those directions because of its target-aware trace.

Run: see __main__ at bottom for default CLI flags.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Larger fonts for paper-ready figures.
plt.rcParams.update({
    "font.size":         13,
    "axes.titlesize":    16,
    "axes.titleweight":  "bold",
    "axes.labelsize":    15,
    "xtick.labelsize":   13,
    "ytick.labelsize":   13,
    "legend.fontsize":   13,
    "lines.linewidth":   2.4,
    "grid.linestyle":    ":",
    "grid.alpha":        0.5,
    "figure.dpi":        100,
})
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=ConvergenceWarning)


METHODS = ["random", "uncertainty", "dopt", "tata_identity", "tata"]

METHOD_STYLE: Dict[str, Dict[str, str]] = {
    "random":         {"color": "#7f7f7f", "linestyle": "--",  "label": "Random"},
    "uncertainty":    {"color": "#1f77b4", "linestyle": "-.",  "label": "Uncertainty"},
    "dopt":           {"color": "#d62728", "linestyle": "-",   "label": "ADPO"},
    "tata_identity":  {"color": "#ff7f0e", "linestyle": "-",   "label": "TATA (I)"},
    "tata":           {"color": "#2ca02c", "linestyle": "-",   "label": "TATA"},
}


@dataclass
class Config:
    d: int
    target_dim: int
    outlier_dim: int
    n_pool: int
    n_target_unlabeled: int
    n_test: int
    initial_size: int
    batch_size: int
    rounds: int
    outlier_frac: float
    target_scale: float
    noise_scale: float
    outlier_scale: float
    theta_scale: float
    ridge: float
    ece_bins: int
    sigma_misspec_alpha: float
    x_acquired_max: int
    save_per_panel: bool
    n_jobs: int
    quiet: bool
    seeds: List[int]
    outdir: Path


# --------------------------------------------------------------------------- #
# Numerics                                                                    #
# --------------------------------------------------------------------------- #


def sigmoid(x: np.ndarray) -> np.ndarray:
    return expit(x)


def safe_inv(M: np.ndarray, jitter: float = 1e-8) -> np.ndarray:
    d = M.shape[0]
    I = np.eye(d)
    try:
        return np.linalg.solve(M, I)
    except np.linalg.LinAlgError:
        return np.linalg.solve(M + jitter * I, I)


# --------------------------------------------------------------------------- #
# Data                                                                        #
# --------------------------------------------------------------------------- #


def _sample_target_like(n: int, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, cfg.d))
    X = rng.normal(0.0, cfg.noise_scale, size=(n, cfg.d))
    X[:, : cfg.target_dim] += rng.normal(0.0, cfg.target_scale, size=(n, cfg.target_dim))
    return X


def _sample_outlier(n: int, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, cfg.d))
    X = rng.normal(0.0, cfg.noise_scale, size=(n, cfg.d))
    outlier_start = cfg.d - cfg.outlier_dim
    X[:, outlier_start:] += rng.normal(0.0, cfg.outlier_scale, size=(n, cfg.outlier_dim))
    return X


def generate_synthetic_data(cfg: Config, seed: int) -> dict:
    rng = np.random.default_rng(seed)

    # theta_star nonzero only on target-relevant dims
    theta_star = np.zeros(cfg.d)
    target_part = rng.normal(0.0, 1.0, size=cfg.target_dim)
    target_part = target_part / (np.linalg.norm(target_part) + 1e-12)
    theta_star[: cfg.target_dim] = target_part * cfg.theta_scale

    # acquisition pool: mixture
    n_outlier = int(round(cfg.n_pool * cfg.outlier_frac))
    n_target = cfg.n_pool - n_outlier
    X_pool_target = _sample_target_like(n_target, cfg, rng)
    X_pool_outlier = _sample_outlier(n_outlier, cfg, rng)
    X_pool = np.vstack([X_pool_target, X_pool_outlier])
    is_outlier = np.concatenate(
        [np.zeros(n_target, dtype=bool), np.ones(n_outlier, dtype=bool)]
    )
    perm = rng.permutation(cfg.n_pool)
    X_pool = X_pool[perm]
    is_outlier = is_outlier[perm]

    p_star_pool = sigmoid(X_pool @ theta_star)
    y_pool = rng.binomial(1, p_star_pool).astype(np.int64)

    # target unlabeled pool (for Sigma_T estimation)
    X_target_unlabeled = _sample_target_like(cfg.n_target_unlabeled, cfg, rng)

    # target test
    X_test = _sample_target_like(cfg.n_test, cfg, rng)
    p_star_test = sigmoid(X_test @ theta_star)
    y_test = rng.binomial(1, p_star_test).astype(np.int64)

    return {
        "theta_star": theta_star,
        "X_pool": X_pool,
        "y_pool": y_pool,
        "p_star_pool": p_star_pool,
        "is_outlier": is_outlier,
        "X_target_unlabeled": X_target_unlabeled,
        "X_test": X_test,
        "y_test": y_test,
        "p_star_test": p_star_test,
    }


# --------------------------------------------------------------------------- #
# Model + information matrix                                                  #
# --------------------------------------------------------------------------- #


def fit_logistic(X_lab: np.ndarray, y_lab: np.ndarray, ridge: float) -> np.ndarray:
    d = X_lab.shape[1]
    if X_lab.shape[0] == 0 or len(np.unique(y_lab)) < 2:
        return np.zeros(d)
    C = 1.0 / ridge
    clf = LogisticRegression(
        penalty="l2",
        C=C,
        fit_intercept=False,
        solver="lbfgs",
        max_iter=1000,
    )
    clf.fit(X_lab, y_lab)
    return clf.coef_[0].astype(np.float64)


def predict_proba(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return sigmoid(X @ theta)


def compute_information_matrix(
    X_lab: np.ndarray, theta: np.ndarray, ridge: float
) -> Tuple[np.ndarray, np.ndarray]:
    d = theta.shape[0]
    H = ridge * np.eye(d)
    if X_lab.shape[0] > 0:
        p = predict_proba(X_lab, theta)
        w = p * (1.0 - p)
        Xw = X_lab * np.sqrt(w)[:, None]
        H = H + Xw.T @ Xw
    H = 0.5 * (H + H.T)
    H_inv = safe_inv(H)
    H_inv = 0.5 * (H_inv + H_inv.T)
    return H, H_inv


def estimate_sigma_target(X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    S = (X.T @ X) / max(n, 1)
    return 0.5 * (S + S.T)


def sherman_morrison_update(H_inv: np.ndarray, phi: np.ndarray, w: float) -> np.ndarray:
    Hp = H_inv @ phi
    denom = 1.0 + w * (phi @ Hp)
    update = np.outer(Hp, Hp) * (w / denom)
    H_inv_new = H_inv - update
    return 0.5 * (H_inv_new + H_inv_new.T)


# --------------------------------------------------------------------------- #
# Acquisition                                                                 #
# --------------------------------------------------------------------------- #


def _quad_form(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """row-wise x^T M x for all rows of X. O(n*d²) via two GEMMs."""
    return np.sum((X @ M) * X, axis=1)


def select_random(
    rng: np.random.Generator, pool_idx: np.ndarray, batch_size: int
) -> np.ndarray:
    take = min(batch_size, pool_idx.size)
    return rng.choice(pool_idx, size=take, replace=False)


def select_uncertainty(
    theta_hat: np.ndarray, X_pool: np.ndarray, pool_idx: np.ndarray, batch_size: int
) -> np.ndarray:
    X_cand = X_pool[pool_idx]
    p = predict_proba(X_cand, theta_hat)
    w = p * (1.0 - p)
    k = min(batch_size, pool_idx.size)
    top = np.argpartition(-w, kth=k - 1)[:k]
    return pool_idx[top]


def select_dopt_greedy(
    theta_hat: np.ndarray,
    H_inv: np.ndarray,
    X_pool: np.ndarray,
    pool_idx: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    X_cand = X_pool[pool_idx].copy()
    p = predict_proba(X_cand, theta_hat)
    w = p * (1.0 - p)
    available = np.ones(pool_idx.size, dtype=bool)
    selected: List[int] = []
    H_inv_cur = H_inv.copy()
    take = min(batch_size, pool_idx.size)
    for _ in range(take):
        q = _quad_form(X_cand, H_inv_cur)
        score = w * q
        score[~available] = -np.inf
        j = int(np.argmax(score))
        selected.append(j)
        available[j] = False
        H_inv_cur = sherman_morrison_update(H_inv_cur, X_cand[j], float(w[j]))
    return pool_idx[np.array(selected, dtype=np.int64)]


def select_tata_greedy(
    theta_hat: np.ndarray,
    H_inv: np.ndarray,
    Sigma: np.ndarray,
    X_pool: np.ndarray,
    pool_idx: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    X_cand = X_pool[pool_idx].copy()
    p = predict_proba(X_cand, theta_hat)
    w = p * (1.0 - p)
    available = np.ones(pool_idx.size, dtype=bool)
    selected: List[int] = []
    H_inv_cur = H_inv.copy()
    take = min(batch_size, pool_idx.size)
    for _ in range(take):
        HSH = H_inv_cur @ Sigma @ H_inv_cur
        HSH = 0.5 * (HSH + HSH.T)
        numer = _quad_form(X_cand, HSH)
        denom_q = _quad_form(X_cand, H_inv_cur)
        denom = 1.0 + w * denom_q
        score = w * numer / np.maximum(denom, 1e-30)
        score[~available] = -np.inf
        j = int(np.argmax(score))
        selected.append(j)
        available[j] = False
        H_inv_cur = sherman_morrison_update(H_inv_cur, X_cand[j], float(w[j]))
    return pool_idx[np.array(selected, dtype=np.int64)]


# --------------------------------------------------------------------------- #
# Metrics                                                                     #
# --------------------------------------------------------------------------- #


def _soft_ece(p_hat: np.ndarray, p_star: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = p_hat.size
    ece = 0.0
    idx = np.clip(np.digitize(p_hat, edges[1:-1], right=False), 0, n_bins - 1)
    for b in range(n_bins):
        mask = idx == b
        if not np.any(mask):
            continue
        conf = float(p_hat[mask].mean())
        true = float(p_star[mask].mean())
        ece += (mask.sum() / n) * abs(conf - true)
    return float(ece)


def compute_metrics(
    theta_hat: np.ndarray,
    H_inv: np.ndarray,
    X_test: np.ndarray,
    p_star_test: np.ndarray,
    y_test: np.ndarray,
    Sigma_T_eval: np.ndarray,
    selected_outliers_this_round: int | None,
    selected_count_this_round: int | None,
    cumulative_outlier_count: int,
    cumulative_acquired_count: int,
    X_pool_full: np.ndarray,
    theta_star: np.ndarray,
    ece_bins: int = 10,
) -> Dict[str, float]:
    p_hat = predict_proba(X_test, theta_hat)
    p_hat_clip = np.clip(p_hat, 1e-6, 1.0 - 1e-6)
    p_star_clip = np.clip(p_star_test, 1e-6, 1.0 - 1e-6)

    prob_mae = float(np.mean(np.abs(p_hat - p_star_test)))
    expected_nll = float(
        -np.mean(p_star_clip * np.log(p_hat_clip) + (1.0 - p_star_clip) * np.log(1.0 - p_hat_clip))
    )
    sampled_nll = float(
        -np.mean(y_test * np.log(p_hat_clip) + (1 - y_test) * np.log(1.0 - p_hat_clip))
    )
    brier = float(np.mean((p_hat - y_test) ** 2))
    soft_ece = _soft_ece(p_hat, p_star_test, n_bins=ece_bins)
    accuracy = float(np.mean((p_hat >= 0.5).astype(np.int64) == y_test))
    target_trace = float(np.trace(H_inv @ Sigma_T_eval))

    if selected_count_this_round is None or selected_count_this_round == 0:
        selected_outlier_ratio = float("nan")
    else:
        selected_outlier_ratio = float(selected_outliers_this_round) / float(selected_count_this_round)

    if cumulative_acquired_count == 0:
        cumulative_outlier_ratio = float("nan")
    else:
        cumulative_outlier_ratio = float(cumulative_outlier_count) / float(cumulative_acquired_count)

    max_logit_error_pool = float(np.max(np.abs(X_pool_full @ theta_hat - X_pool_full @ theta_star)))

    return {
        "prob_mae": prob_mae,
        "expected_nll": expected_nll,
        "sampled_nll": sampled_nll,
        "brier": brier,
        "soft_ece": soft_ece,
        "accuracy": accuracy,
        "target_trace": target_trace,
        "selected_outlier_ratio": selected_outlier_ratio,
        "cumulative_outlier_ratio": cumulative_outlier_ratio,
        "max_logit_error_pool": max_logit_error_pool,
    }


# --------------------------------------------------------------------------- #
# Active learning loop                                                        #
# --------------------------------------------------------------------------- #


def _initial_labeled_indices(n_pool: int, initial_size: int, seed: int) -> np.ndarray:
    init_rng = np.random.default_rng(seed * 100003 + 7)
    return init_rng.choice(n_pool, size=initial_size, replace=False)


def run_one_seed(cfg: Config, seed: int) -> pd.DataFrame:
    data = generate_synthetic_data(cfg, seed)
    X_pool = data["X_pool"]
    y_pool = data["y_pool"]
    is_outlier = data["is_outlier"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    p_star_test = data["p_star_test"]
    theta_star = data["theta_star"]
    X_target_unlabeled = data["X_target_unlabeled"]

    # Sigma_T for evaluation: always from the target unlabeled pool (clean)
    Sigma_T_eval = estimate_sigma_target(X_target_unlabeled)

    # Sigma_T for acquisition: possibly mixed with outlier-distribution covariance
    if cfg.sigma_misspec_alpha > 0:
        mis_rng = np.random.default_rng(seed * 31337 + 13)
        X_mis = _sample_outlier(cfg.n_target_unlabeled, cfg, mis_rng)
        Sigma_mis = estimate_sigma_target(X_mis)
        Sigma_T_acq = (1.0 - cfg.sigma_misspec_alpha) * Sigma_T_eval + cfg.sigma_misspec_alpha * Sigma_mis
        Sigma_T_acq = 0.5 * (Sigma_T_acq + Sigma_T_acq.T)
    else:
        Sigma_T_acq = Sigma_T_eval
    Sigma_I = np.eye(cfg.d)

    n_pool = X_pool.shape[0]
    initial_idx = _initial_labeled_indices(n_pool, cfg.initial_size, seed)

    rows: List[dict] = []

    for method in METHODS:
        method_rng = np.random.default_rng(seed * 9973 + abs(hash(method)) % 100003)

        labeled_idx = np.array(sorted(initial_idx.tolist()), dtype=np.int64)
        pool_idx = np.array(sorted(set(range(n_pool)) - set(labeled_idx.tolist())), dtype=np.int64)
        cumulative_outlier_count = 0
        cumulative_acquired_count = 0
        last_round_outliers = 0
        last_round_picked = 0

        for r in range(cfg.rounds + 1):
            X_lab = X_pool[labeled_idx]
            y_lab = y_pool[labeled_idx]
            theta_hat = fit_logistic(X_lab, y_lab, cfg.ridge)
            _, H_inv = compute_information_matrix(X_lab, theta_hat, cfg.ridge)

            if r == 0:
                m = compute_metrics(
                    theta_hat, H_inv, X_test, p_star_test, y_test,
                    Sigma_T_eval,
                    selected_outliers_this_round=None,
                    selected_count_this_round=None,
                    cumulative_outlier_count=0,
                    cumulative_acquired_count=0,
                    X_pool_full=X_pool, theta_star=theta_star,
                    ece_bins=cfg.ece_bins,
                )
            else:
                m = compute_metrics(
                    theta_hat, H_inv, X_test, p_star_test, y_test,
                    Sigma_T_eval,
                    selected_outliers_this_round=last_round_outliers,
                    selected_count_this_round=last_round_picked,
                    cumulative_outlier_count=cumulative_outlier_count,
                    cumulative_acquired_count=cumulative_acquired_count,
                    X_pool_full=X_pool, theta_star=theta_star,
                    ece_bins=cfg.ece_bins,
                )

            n_acquired = int(labeled_idx.size - cfg.initial_size)
            row = {
                "seed": seed,
                "method": method,
                "round": r,
                "n_labels": int(labeled_idx.size),
                "n_acquired": n_acquired,
                **m,
            }
            rows.append(row)

            if not cfg.quiet:
                print(
                    f"[seed={seed}] {method:>14s}  r={r:>2d}  "
                    f"n_acq={n_acquired:>4d}  "
                    f"mae={m['prob_mae']:.4f}  "
                    f"nll={m['expected_nll']:.4f}  "
                    f"ece={m['soft_ece']:.4f}  "
                    f"tr={m['target_trace']:.3f}  "
                    f"out_cum={m['cumulative_outlier_ratio'] if not np.isnan(m['cumulative_outlier_ratio']) else 0.0:.3f}",
                    flush=True,
                )

            if r == cfg.rounds:
                break
            if pool_idx.size == 0:
                last_round_outliers = 0
                last_round_picked = 0
                continue

            if method == "random":
                selected = select_random(method_rng, pool_idx, cfg.batch_size)
            elif method == "uncertainty":
                selected = select_uncertainty(theta_hat, X_pool, pool_idx, cfg.batch_size)
            elif method == "dopt":
                selected = select_dopt_greedy(theta_hat, H_inv, X_pool, pool_idx, cfg.batch_size)
            elif method == "tata_identity":
                selected = select_tata_greedy(theta_hat, H_inv, Sigma_I, X_pool, pool_idx, cfg.batch_size)
            elif method == "tata":
                selected = select_tata_greedy(theta_hat, H_inv, Sigma_T_acq, X_pool, pool_idx, cfg.batch_size)
            else:
                raise ValueError(method)

            last_round_picked = int(selected.size)
            last_round_outliers = int(np.sum(is_outlier[selected]))
            cumulative_acquired_count += last_round_picked
            cumulative_outlier_count += last_round_outliers

            new_lab = np.concatenate([labeled_idx, selected])
            labeled_idx = np.array(sorted(set(new_lab.tolist())), dtype=np.int64)
            pool_set = set(pool_idx.tolist()) - set(selected.tolist())
            pool_idx = np.array(sorted(pool_set), dtype=np.int64)

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Aggregation + plotting                                                      #
# --------------------------------------------------------------------------- #


METRIC_COLS = [
    "prob_mae", "expected_nll", "sampled_nll", "brier", "soft_ece",
    "accuracy", "target_trace",
    "selected_outlier_ratio", "cumulative_outlier_ratio",
    "max_logit_error_pool",
]


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["method", "round", "n_labels", "n_acquired"], as_index=False)
    agg = {}
    for col in METRIC_COLS:
        agg[col + "_mean"] = (col, "mean")
        agg[col + "_sem"] = (col, lambda s: s.std(ddof=1) / np.sqrt(max(s.count(), 1)))
    return grouped.agg(**agg)


def make_final_table(df: pd.DataFrame, rounds: int) -> pd.DataFrame:
    final = df[df["round"] == rounds]
    out_rows = []
    for method in METHODS:
        sub = final[final["method"] == method]
        row = {"method": method}
        for col in METRIC_COLS:
            vals = sub[col].dropna().values
            if vals.size == 0:
                row[col] = "nan"
            else:
                mu = float(np.mean(vals))
                sem = float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0
                row[col] = f"{mu:.4f} ± {sem:.4f}"
        out_rows.append(row)
    return pd.DataFrame(out_rows)


PANEL_DEFS = [
    ("prob_mae", "Target probability MAE"),
    ("expected_nll", "Expected NLL"),
    ("soft_ece", "Soft ECE"),
    ("target_trace", r"Target trace $\mathrm{tr}(H^{-1}\Sigma_T)$"),
    ("selected_outlier_ratio", "Selected outlier ratio (batch)"),
    ("cumulative_outlier_ratio", "Cumulative outlier ratio"),
]


def _draw_panel(ax, summary: pd.DataFrame, col: str, title: str,
                x_max: int, ece_bins: int) -> None:
    panel_title = f"Soft ECE ({ece_bins} bins)" if col == "soft_ece" else title
    for method in METHODS:
        sub = summary[summary["method"] == method].sort_values("n_acquired")
        if sub.empty:
            continue
        x = sub["n_acquired"].values.astype(float)
        mean = sub[col + "_mean"].values.astype(float)
        sem = sub[col + "_sem"].values.astype(float)
        mask = ~np.isnan(mean)
        if not np.any(mask):
            continue
        x_m, mean_m, sem_m = x[mask], mean[mask], sem[mask]
        style = METHOD_STYLE[method]
        ax.plot(x_m, mean_m, color=style["color"], linestyle=style["linestyle"],
                label=style["label"], linewidth=2.0)
        ax.fill_between(x_m, mean_m - sem_m, mean_m + sem_m,
                        color=style["color"], alpha=0.15, linewidth=0)
    ax.set_xlabel("Number of acquired labels")
    ax.set_ylabel(panel_title)
    ax.set_title(panel_title)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, x_max)


def plot_results(summary: pd.DataFrame, outdir: Path,
                 ece_bins: int = 10, x_acquired_max: int = 1000,
                 save_per_panel: bool = True) -> None:
    # combined 2x3
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    axes = axes.flatten()
    for ax, (col, title) in zip(axes, PANEL_DEFS):
        _draw_panel(ax, summary, col, title, x_acquired_max, ece_bins)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHODS),
               bbox_to_anchor=(0.5, 1.04), frameon=False)
    fig.savefig(outdir / "fig_synthetic_main.png", dpi=160, bbox_inches="tight")
    fig.savefig(outdir / "fig_synthetic_main.pdf", bbox_inches="tight")
    plt.close(fig)

    if save_per_panel:
        panel_dir = outdir / "panels"
        panel_dir.mkdir(parents=True, exist_ok=True)
        for col, title in PANEL_DEFS:
            fig, ax = plt.subplots(figsize=(5.6, 3.9), constrained_layout=True)
            _draw_panel(ax, summary, col, title, x_acquired_max, ece_bins)
            ax.legend(loc="best", frameon=True, fontsize=9)
            fig.savefig(panel_dir / f"{col}.png", dpi=160, bbox_inches="tight")
            fig.savefig(panel_dir / f"{col}.pdf", bbox_inches="tight")
            plt.close(fig)


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #


def parse_args(argv: List[str] | None = None) -> Config:
    p = argparse.ArgumentParser(description="Synthetic TATA active-learning experiment")
    p.add_argument("--d", type=int, default=30)
    p.add_argument("--target-dim", type=int, default=10)
    p.add_argument("--outlier-dim", type=int, default=10)
    p.add_argument("--n-pool", type=int, default=5000)
    p.add_argument("--n-target-unlabeled", type=int, default=5000)
    p.add_argument("--n-test", type=int, default=5000)
    p.add_argument("--initial-size", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--outlier-frac", type=float, default=0.25)
    p.add_argument("--target-scale", type=float, default=1.0)
    p.add_argument("--noise-scale", type=float, default=0.15)
    p.add_argument("--outlier-scale", type=float, default=4.0)
    p.add_argument("--theta-scale", type=float, default=2.0)
    p.add_argument("--ridge", type=float, default=1.0)
    p.add_argument("--ece-bins", type=int, default=10)
    p.add_argument("--sigma-misspec-alpha", type=float, default=0.0,
                   help="Convex mix Sigma_T with outlier-distribution covariance (0=none, 1=full).")
    p.add_argument("--x-acquired-max", type=int, default=1000,
                   help="Right edge of x-axis (number of acquired labels).")
    p.add_argument("--no-per-panel", action="store_true",
                   help="Skip saving individual panel figures.")
    p.add_argument("--n-jobs", type=int, default=1,
                   help="Parallel seeds via joblib (>=1).")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--outdir", type=str, default="results_synthetic_tata")
    args = p.parse_args(argv)

    return Config(
        d=args.d,
        target_dim=args.target_dim,
        outlier_dim=args.outlier_dim,
        n_pool=args.n_pool,
        n_target_unlabeled=args.n_target_unlabeled,
        n_test=args.n_test,
        initial_size=args.initial_size,
        batch_size=args.batch_size,
        rounds=args.rounds,
        outlier_frac=args.outlier_frac,
        target_scale=args.target_scale,
        noise_scale=args.noise_scale,
        outlier_scale=args.outlier_scale,
        theta_scale=args.theta_scale,
        ridge=args.ridge,
        ece_bins=args.ece_bins,
        sigma_misspec_alpha=args.sigma_misspec_alpha,
        x_acquired_max=args.x_acquired_max,
        save_per_panel=not args.no_per_panel,
        n_jobs=max(1, args.n_jobs),
        quiet=args.quiet,
        seeds=list(args.seeds),
        outdir=Path(args.outdir),
    )


def _run_one_seed_wrapper(cfg: Config, seed: int) -> pd.DataFrame:
    """Joblib-friendly wrapper that pins BLAS threads to 1 inside workers."""
    for env_var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(env_var, "1")
    return run_one_seed(cfg, seed)


def main(argv: List[str] | None = None) -> int:
    cfg = parse_args(argv)
    if cfg.target_dim + cfg.outlier_dim > cfg.d:
        raise ValueError(
            f"target_dim ({cfg.target_dim}) + outlier_dim ({cfg.outlier_dim}) must be <= d ({cfg.d})"
        )

    cfg.outdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if cfg.n_jobs > 1 and len(cfg.seeds) > 1:
        from joblib import Parallel, delayed
        n_jobs = min(cfg.n_jobs, len(cfg.seeds))
        dfs = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_run_one_seed_wrapper)(cfg, s) for s in cfg.seeds
        )
    else:
        dfs = []
        for seed in cfg.seeds:
            if not cfg.quiet:
                print(f"\n=== seed {seed} ===")
            dfs.append(run_one_seed(cfg, seed))
    df = pd.concat(dfs, ignore_index=True)

    metrics_csv = cfg.outdir / "metrics.csv"
    df.to_csv(metrics_csv, index=False)

    summary = summarize_results(df)
    summary_csv = cfg.outdir / "summary.csv"
    summary.to_csv(summary_csv, index=False)

    final_table = make_final_table(df, cfg.rounds)
    final_csv = cfg.outdir / "final_table.csv"
    final_table.to_csv(final_csv, index=False)

    plot_results(summary, cfg.outdir,
                 ece_bins=cfg.ece_bins,
                 x_acquired_max=cfg.x_acquired_max,
                 save_per_panel=cfg.save_per_panel)

    elapsed = time.time() - t0
    print(f"\nElapsed: {elapsed:.1f}s")
    if not cfg.quiet:
        print("\nFinal-round summary (mean ± SEM over seeds):")
        print(final_table.to_string(index=False))
    print(f"\nDone. Results saved to {cfg.outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
