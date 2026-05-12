"""Experiment 2 for TATA: real preference data, frozen embeddings, logistic head.

Uses Anthropic/hh-rlhf (helpful-base) with sentence-transformer embeddings to
compare Random, ADPO (D-optimal), and TATA acquisition under a target-shift
split induced by KMeans clustering on pair-level representations.

Run:
    python experiment2/run_experiment2.py --debug                   # smoke test
    python experiment2/run_experiment2.py                           # full default
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

import warnings

warnings.filterwarnings("ignore", category=ConvergenceWarning)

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


HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_FILE = CACHE_DIR / "processed_embeddings.npz"


METHODS = ["random", "dopt", "tata"]
METHOD_STYLE: Dict[str, Dict[str, str]] = {
    "random":  {"color": "#7f7f7f", "linestyle": "--",  "label": "Random"},
    "dopt":    {"color": "#d62728", "linestyle": "-",   "label": "ADPO"},
    "tata":    {"color": "#2ca02c", "linestyle": "-",   "label": "TATA"},
}


@dataclass
class Config:
    dataset_name: str
    dataset_config: str
    split: str
    embedding_model: str
    max_examples: int
    n_acq: int
    n_target_unlabeled: int
    n_test: int
    target_acq_frac: float
    initial_size: int
    batch_size: int
    rounds: int
    kmeans_k: int
    target_cluster: int
    beta: float
    ridge: float
    pca_dim: int
    seeds: List[int]
    outdir: Path
    recompute_cache: bool
    debug: bool


# --------------------------------------------------------------------------- #
# Data preparation                                                            #
# --------------------------------------------------------------------------- #


def _longest_common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def split_prompt_chosen_rejected(chosen_text: str, rejected_text: str) -> Tuple[str, str, str] | None:
    """Returns (prompt, chosen, rejected) or None if too short."""
    if not chosen_text or not rejected_text:
        return None
    k = _longest_common_prefix(chosen_text, rejected_text)
    prefix = chosen_text[:k]
    cut = prefix.rfind("\n\nAssistant:")
    if cut >= 0:
        prefix = prefix[: cut + len("\n\nAssistant:")]
    prompt = prefix.strip()
    chosen = chosen_text[len(prefix):].strip()
    rejected = rejected_text[len(prefix):].strip()
    if len(prompt) > 10 and len(chosen) > 5 and len(rejected) > 5:
        return prompt, chosen, rejected
    return None


def load_and_process_dataset(cfg: Config) -> List[dict]:
    from datasets import load_dataset
    try:
        ds = load_dataset(cfg.dataset_name, cfg.dataset_config, split=cfg.split)
    except Exception as e:
        print(f"[warn] load_dataset with config '{cfg.dataset_config}' failed: {e}; retrying without config.")
        ds = load_dataset(cfg.dataset_name, split=cfg.split)

    rows: List[dict] = []
    for ex in ds:
        chosen = ex.get("chosen", "")
        rejected = ex.get("rejected", "")
        if not isinstance(chosen, str) or not isinstance(rejected, str):
            continue
        out = split_prompt_chosen_rejected(chosen, rejected)
        if out is None:
            continue
        prompt, c, r = out
        rows.append({"prompt": prompt, "chosen": c, "rejected": r})
        if len(rows) >= cfg.max_examples:
            break
    print(f"[data] kept {len(rows)} examples after filtering")
    return rows


def compute_embeddings(rows: List[dict], cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    from sentence_transformers import SentenceTransformer
    print(f"[emb] loading {cfg.embedding_model}")
    enc = SentenceTransformer(cfg.embedding_model)
    chosen_texts = [f"Prompt: {r['prompt']}\nResponse: {r['chosen']}" for r in rows]
    rejected_texts = [f"Prompt: {r['prompt']}\nResponse: {r['rejected']}" for r in rows]
    bsz = 128
    emb_chosen = enc.encode(chosen_texts, batch_size=bsz, show_progress_bar=True,
                            convert_to_numpy=True, normalize_embeddings=False)
    emb_rejected = enc.encode(rejected_texts, batch_size=bsz, show_progress_bar=True,
                              convert_to_numpy=True, normalize_embeddings=False)
    return emb_chosen.astype(np.float32), emb_rejected.astype(np.float32)


def maybe_cache_or_compute(cfg: Config) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (base_phi, pair_repr, processed_rows_indicator) after PCA."""
    if CACHE_FILE.exists() and not cfg.recompute_cache:
        data = np.load(CACHE_FILE, allow_pickle=True)
        base_phi = data["base_phi"]
        pair_repr = data["pair_repr"]
        if base_phi.shape[0] >= cfg.max_examples:
            print(f"[cache] using cached embeddings: {base_phi.shape}")
            return base_phi[: cfg.max_examples], pair_repr[: cfg.max_examples]
    rows = load_and_process_dataset(cfg)
    emb_chosen, emb_rejected = compute_embeddings(rows, cfg)
    base_phi_raw = emb_chosen - emb_rejected
    pair_repr = 0.5 * (emb_chosen + emb_rejected)

    # PCA on base_phi
    print(f"[pca] fitting on base_phi shape {base_phi_raw.shape}")
    pca = PCA(n_components=min(cfg.pca_dim, base_phi_raw.shape[0], base_phi_raw.shape[1]))
    base_phi = pca.fit_transform(base_phi_raw).astype(np.float32)
    # normalize to unit norm
    norms = np.linalg.norm(base_phi, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    base_phi = base_phi / norms

    np.savez(CACHE_FILE, base_phi=base_phi, pair_repr=pair_repr.astype(np.float32))
    print(f"[cache] saved {CACHE_FILE}")
    return base_phi, pair_repr.astype(np.float32)


# --------------------------------------------------------------------------- #
# Target-shift split                                                          #
# --------------------------------------------------------------------------- #


def kmeans_split(pair_repr: np.ndarray, cfg: Config, seed: int) -> Tuple[np.ndarray, int]:
    km = KMeans(n_clusters=cfg.kmeans_k, n_init=10, random_state=seed)
    labels = km.fit_predict(pair_repr)
    if cfg.target_cluster >= 0:
        target = cfg.target_cluster
    else:
        # largest cluster
        unique, counts = np.unique(labels, return_counts=True)
        target = int(unique[np.argmax(counts)])
    print(f"[split] target cluster = {target}, sizes = {dict(zip(unique.tolist(), counts.tolist())) if cfg.target_cluster < 0 else 'set explicitly'}")
    return labels, target


def make_split(base_phi: np.ndarray, cluster_labels: np.ndarray, target_cluster: int,
               cfg: Config, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    target_idx = np.where(cluster_labels == target_cluster)[0]
    nontarget_idx = np.where(cluster_labels != target_cluster)[0]
    rng.shuffle(target_idx)
    rng.shuffle(nontarget_idx)

    n_t_unl = cfg.n_target_unlabeled
    n_test = cfg.n_test
    if target_idx.size < n_t_unl + n_test + 50:
        raise RuntimeError(
            f"target cluster too small ({target_idx.size}) for n_target_unlabeled+n_test+50"
        )
    t_unlabeled = target_idx[:n_t_unl]
    t_test = target_idx[n_t_unl : n_t_unl + n_test]
    remaining_target = target_idx[n_t_unl + n_test:]

    n_target_acq = int(round(cfg.target_acq_frac * cfg.n_acq))
    n_non_target_acq = cfg.n_acq - n_target_acq
    if remaining_target.size < n_target_acq:
        n_target_acq = remaining_target.size
        n_non_target_acq = cfg.n_acq - n_target_acq
    if nontarget_idx.size < n_non_target_acq:
        n_non_target_acq = nontarget_idx.size

    acq_target = remaining_target[:n_target_acq]
    acq_nontarget = nontarget_idx[:n_non_target_acq]
    acq_pool = np.concatenate([acq_target, acq_nontarget])
    is_target_acq = np.concatenate([
        np.ones(acq_target.size, dtype=bool),
        np.zeros(acq_nontarget.size, dtype=bool),
    ])
    perm = rng.permutation(acq_pool.size)
    acq_pool = acq_pool[perm]
    is_target_acq = is_target_acq[perm]

    return {
        "target_unlabeled": t_unlabeled,
        "target_test": t_test,
        "acq_pool": acq_pool,
        "is_target_acq": is_target_acq,
        "target_cluster": target_cluster,
    }


def randomize_orientation(base_phi: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (phi_ordered, y) where y in {0,1} and phi_ordered = ±base_phi."""
    rng = np.random.default_rng(seed)
    flip = rng.integers(0, 2, size=base_phi.shape[0]).astype(np.int64)
    y = (1 - flip).astype(np.int64)  # flip=0 -> label=1, flip=1 -> label=0
    sign = np.where(flip == 0, 1.0, -1.0).astype(np.float32)[:, None]
    phi_ordered = sign * base_phi
    return phi_ordered, y


# --------------------------------------------------------------------------- #
# Model + acquisition primitives                                              #
# --------------------------------------------------------------------------- #


def sigmoid(x: np.ndarray) -> np.ndarray:
    return expit(x)


def fit_logistic(X: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    d = X.shape[1]
    if X.shape[0] == 0 or len(np.unique(y)) < 2:
        return np.zeros(d)
    clf = LogisticRegression(
        penalty="l2", C=1.0 / ridge, fit_intercept=False,
        solver="lbfgs", max_iter=1000,
    )
    clf.fit(X, y)
    return clf.coef_[0].astype(np.float64)


def predict_proba(X: np.ndarray, theta: np.ndarray, beta: float) -> np.ndarray:
    return sigmoid(beta * (X @ theta))


def info_matrix(X_lab: np.ndarray, theta: np.ndarray, ridge: float, beta: float
                ) -> Tuple[np.ndarray, np.ndarray]:
    d = theta.shape[0]
    H = ridge * np.eye(d, dtype=np.float64)
    if X_lab.shape[0] > 0:
        p = predict_proba(X_lab, theta, beta)
        w = (beta ** 2) * p * (1.0 - p)
        Xw = X_lab.astype(np.float64) * np.sqrt(w)[:, None]
        H = H + Xw.T @ Xw
    H = 0.5 * (H + H.T)
    try:
        H_inv = np.linalg.solve(H, np.eye(d))
    except np.linalg.LinAlgError:
        H_inv = np.linalg.solve(H + 1e-8 * np.eye(d), np.eye(d))
    H_inv = 0.5 * (H_inv + H_inv.T)
    return H, H_inv


def estimate_sigma_target(phi_target: np.ndarray) -> np.ndarray:
    S = phi_target.astype(np.float64).T @ phi_target.astype(np.float64) / max(phi_target.shape[0], 1)
    return 0.5 * (S + S.T)


def sherman_morrison_update(H_inv: np.ndarray, phi: np.ndarray, w: float) -> np.ndarray:
    Hp = H_inv @ phi
    denom = 1.0 + w * (phi @ Hp)
    H_inv_new = H_inv - np.outer(Hp, Hp) * (w / denom)
    return 0.5 * (H_inv_new + H_inv_new.T)


def _quad_form(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    return np.sum((X @ M) * X, axis=1)


# --------------------------------------------------------------------------- #
# Acquisition methods                                                         #
# --------------------------------------------------------------------------- #


def select_random(rng: np.random.Generator, pool_local: np.ndarray, batch_size: int) -> np.ndarray:
    take = min(batch_size, pool_local.size)
    return rng.choice(pool_local, size=take, replace=False)


def select_dopt(theta: np.ndarray, H_inv: np.ndarray, phi_pool: np.ndarray,
                pool_local: np.ndarray, batch_size: int, beta: float) -> np.ndarray:
    X_cand = phi_pool[pool_local].astype(np.float64).copy()
    p = predict_proba(X_cand, theta, beta)
    w = (beta ** 2) * p * (1.0 - p)
    H_inv_cur = H_inv.copy()
    available = np.ones(pool_local.size, dtype=bool)
    chosen: List[int] = []
    take = min(batch_size, pool_local.size)
    for _ in range(take):
        q = _quad_form(X_cand, H_inv_cur)
        score = w * q
        score[~available] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j)
        available[j] = False
        H_inv_cur = sherman_morrison_update(H_inv_cur, X_cand[j], float(w[j]))
    return pool_local[np.array(chosen, dtype=np.int64)]


def select_tata(theta: np.ndarray, H_inv: np.ndarray, Sigma_T: np.ndarray,
                phi_pool: np.ndarray, pool_local: np.ndarray, batch_size: int, beta: float
                ) -> np.ndarray:
    X_cand = phi_pool[pool_local].astype(np.float64).copy()
    p = predict_proba(X_cand, theta, beta)
    w = (beta ** 2) * p * (1.0 - p)
    H_inv_cur = H_inv.copy()
    available = np.ones(pool_local.size, dtype=bool)
    chosen: List[int] = []
    take = min(batch_size, pool_local.size)
    for _ in range(take):
        HSH = H_inv_cur @ Sigma_T @ H_inv_cur
        HSH = 0.5 * (HSH + HSH.T)
        numer = _quad_form(X_cand, HSH)
        denom = 1.0 + w * _quad_form(X_cand, H_inv_cur)
        score = w * numer / np.maximum(denom, 1e-30)
        score[~available] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j)
        available[j] = False
        H_inv_cur = sherman_morrison_update(H_inv_cur, X_cand[j], float(w[j]))
    return pool_local[np.array(chosen, dtype=np.int64)]


# --------------------------------------------------------------------------- #
# Metrics                                                                     #
# --------------------------------------------------------------------------- #


def ece_10(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    n = p.size
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if not np.any(m):
            continue
        e += (m.sum() / n) * abs(p[m].mean() - y[m].mean())
    return float(e)


def compute_round_metrics(theta: np.ndarray, H_inv: np.ndarray, Sigma_T: np.ndarray,
                          phi_test: np.ndarray, y_test: np.ndarray, beta: float,
                          batch_target_cnt: int | None, batch_total_cnt: int | None,
                          cum_target_cnt: int, cum_total_cnt: int) -> Dict[str, float]:
    p = predict_proba(phi_test, theta, beta)
    p_clip = np.clip(p, 1e-6, 1 - 1e-6)
    nll = float(-np.mean(y_test * np.log(p_clip) + (1 - y_test) * np.log(1.0 - p_clip)))
    brier = float(np.mean((p - y_test) ** 2))
    ece = ece_10(p, y_test)
    acc = float(np.mean((p >= 0.5).astype(np.int64) == y_test))
    target_trace = float(np.trace(H_inv @ Sigma_T))
    if batch_total_cnt is None or batch_total_cnt == 0:
        sel = float("nan")
    else:
        sel = batch_target_cnt / batch_total_cnt
    if cum_total_cnt == 0:
        cum = float("nan")
    else:
        cum = cum_target_cnt / cum_total_cnt
    return {
        "nll": nll, "brier": brier, "ece": ece, "accuracy": acc,
        "target_trace": target_trace,
        "selected_target_ratio": sel,
        "cumulative_target_ratio": cum,
    }


# --------------------------------------------------------------------------- #
# Active learning loop                                                        #
# --------------------------------------------------------------------------- #


def run_seed(cfg: Config, seed: int, base_phi: np.ndarray, pair_repr: np.ndarray) -> pd.DataFrame:
    cluster_labels, target_cluster = kmeans_split(pair_repr, cfg, seed)
    split = make_split(base_phi, cluster_labels, target_cluster, cfg, seed)

    # randomized orientation
    phi_ordered, y_all = randomize_orientation(base_phi, seed * 9001 + 17)

    acq_pool_idx = split["acq_pool"]
    is_target_acq = split["is_target_acq"]
    t_unlabeled = split["target_unlabeled"]
    t_test = split["target_test"]

    phi_target_unl = phi_ordered[t_unlabeled]
    Sigma_T = estimate_sigma_target(phi_target_unl)

    phi_test = phi_ordered[t_test]
    y_test = y_all[t_test]

    # Initial labeled set: drawn from acq_pool only
    init_rng = np.random.default_rng(seed * 31337 + 7)
    init_local = init_rng.choice(acq_pool_idx.size, size=cfg.initial_size, replace=False)
    initial_global = acq_pool_idx[init_local]
    remaining_local_mask = np.ones(acq_pool_idx.size, dtype=bool)
    remaining_local_mask[init_local] = False

    rows: List[dict] = []
    for method in METHODS:
        m_rng = np.random.default_rng(seed * 9973 + abs(hash(method)) % 100003)
        labeled_global = list(initial_global)
        pool_local = np.where(remaining_local_mask)[0]
        cum_target_cnt = 0
        cum_total_cnt = 0
        last_batch_target = 0
        last_batch_total = 0

        for r in range(cfg.rounds + 1):
            X_lab = phi_ordered[np.array(labeled_global)]
            y_lab = y_all[np.array(labeled_global)]
            theta = fit_logistic(X_lab, y_lab, cfg.ridge)
            _, H_inv = info_matrix(X_lab, theta, cfg.ridge, cfg.beta)

            if r == 0:
                m = compute_round_metrics(
                    theta, H_inv, Sigma_T, phi_test, y_test, cfg.beta,
                    None, None, 0, 0,
                )
            else:
                m = compute_round_metrics(
                    theta, H_inv, Sigma_T, phi_test, y_test, cfg.beta,
                    last_batch_target, last_batch_total, cum_target_cnt, cum_total_cnt,
                )

            rows.append({
                "seed": seed,
                "method": method,
                "round": r,
                "n_labels": len(labeled_global),
                **m,
            })
            print(
                f"[seed={seed}] {method:>6s}  r={r:>2d}  n={len(labeled_global):>4d}  "
                f"nll={m['nll']:.4f}  brier={m['brier']:.4f}  ece={m['ece']:.4f}  "
                f"acc={m['accuracy']:.3f}  tr={m['target_trace']:.3f}  "
                f"cum_tgt={m['cumulative_target_ratio'] if not np.isnan(m['cumulative_target_ratio']) else 0.0:.3f}",
                flush=True,
            )

            if r == cfg.rounds:
                break
            if pool_local.size == 0:
                last_batch_target, last_batch_total = 0, 0
                continue

            if method == "random":
                sel_local = select_random(m_rng, pool_local, cfg.batch_size)
            elif method == "dopt":
                sel_local = select_dopt(theta, H_inv, phi_ordered[acq_pool_idx], pool_local,
                                        cfg.batch_size, cfg.beta)
            elif method == "tata":
                sel_local = select_tata(theta, H_inv, Sigma_T, phi_ordered[acq_pool_idx],
                                        pool_local, cfg.batch_size, cfg.beta)
            else:
                raise ValueError(method)

            sel_global = acq_pool_idx[sel_local]
            last_batch_total = int(sel_local.size)
            last_batch_target = int(np.sum(is_target_acq[sel_local]))
            cum_total_cnt += last_batch_total
            cum_target_cnt += last_batch_target

            labeled_global.extend(sel_global.tolist())
            pool_local = np.array(sorted(set(pool_local.tolist()) - set(sel_local.tolist())), dtype=np.int64)

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Aggregation + plotting                                                      #
# --------------------------------------------------------------------------- #


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["method", "round", "n_labels"], as_index=False)
    agg = {}
    for col in ["nll", "brier", "ece", "accuracy", "target_trace",
                "selected_target_ratio", "cumulative_target_ratio"]:
        agg[col + "_mean"] = (col, "mean")
        agg[col + "_sem"] = (col, lambda s: s.std(ddof=1) / np.sqrt(max(s.count(), 1)))
    return g.agg(**agg)


def make_final_table(df: pd.DataFrame, rounds: int) -> pd.DataFrame:
    final = df[df["round"] == rounds]
    out = []
    for method in METHODS:
        sub = final[final["method"] == method]
        row = {"method": method}
        for col in ["nll", "brier", "ece", "accuracy", "target_trace",
                    "selected_target_ratio", "cumulative_target_ratio"]:
            v = sub[col].dropna().values
            if v.size == 0:
                row[col] = "nan"
                continue
            mu = float(np.mean(v))
            sem = float(np.std(v, ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
            row[col] = f"{mu:.4f} ± {sem:.4f}"
        out.append(row)
    return pd.DataFrame(out)


PANELS = [
    ("nll",                       "Target NLL"),
    ("brier",                     "Brier"),
    ("ece",                       "Soft ECE (10 bins)"),
    ("accuracy",                  "Accuracy"),
    ("target_trace",              r"Target trace $\mathrm{tr}(H^{-1}\Sigma_T)$"),
    ("cumulative_target_ratio",   "Cumulative target ratio"),
]


def _plot_panel(ax, summary, col, title):
    for method in METHODS:
        sub = summary[summary["method"] == method].sort_values("n_labels")
        if sub.empty:
            continue
        x = sub["n_labels"].values.astype(float)
        m = sub[col + "_mean"].values.astype(float)
        s = sub[col + "_sem"].values.astype(float)
        mask = ~np.isnan(m)
        if not np.any(mask):
            continue
        x, m, s = x[mask], m[mask], np.nan_to_num(s[mask])
        st = METHOD_STYLE[method]
        ax.plot(x, m, color=st["color"], linestyle=st["linestyle"], label=st["label"], linewidth=2.4)
        ax.fill_between(x, m - s, m + s, color=st["color"], alpha=0.15)
    ax.set_xlabel("Number of labels")
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)


def plot_main(summary: pd.DataFrame, outdir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    axes = axes.flatten()
    for ax, (col, title) in zip(axes, PANELS):
        _plot_panel(ax, summary, col, title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(METHODS),
               bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.savefig(outdir / "fig_experiment2_main.png", dpi=160, bbox_inches="tight")
    fig.savefig(outdir / "fig_experiment2_main.pdf", bbox_inches="tight")
    plt.close(fig)

    # Selection ratio standalone
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    _plot_panel(ax, summary, "cumulative_target_ratio", "Cumulative target ratio")
    ax.legend(loc="best", fontsize=12)
    fig.savefig(outdir / "selection_ratio.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #


def _str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    return v.lower() in {"true", "1", "yes", "y", "t"}


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-name", default="Anthropic/hh-rlhf")
    p.add_argument("--dataset-config", default="helpful-base")
    p.add_argument("--split", default="train")
    p.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--max-examples", type=int, default=8000)
    p.add_argument("--n-acq", type=int, default=3000)
    p.add_argument("--n-target-unlabeled", type=int, default=1000)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--target-acq-frac", type=float, default=0.20)
    p.add_argument("--initial-size", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--kmeans-k", type=int, default=4)
    p.add_argument("--target-cluster", type=int, default=-1)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--ridge", type=float, default=1.0)
    p.add_argument("--pca-dim", type=int, default=128)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--outdir", type=str, default=str(HERE / "results"))
    p.add_argument("--recompute-cache", type=_str2bool, default=False)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args(argv)

    if args.debug:
        args.max_examples = 1000
        args.n_acq = 300
        args.n_target_unlabeled = 100
        args.n_test = 100
        args.initial_size = 40
        args.batch_size = 40
        args.rounds = 3
        args.seeds = [0]
        args.pca_dim = 64

    return Config(
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        split=args.split,
        embedding_model=args.embedding_model,
        max_examples=args.max_examples,
        n_acq=args.n_acq,
        n_target_unlabeled=args.n_target_unlabeled,
        n_test=args.n_test,
        target_acq_frac=args.target_acq_frac,
        initial_size=args.initial_size,
        batch_size=args.batch_size,
        rounds=args.rounds,
        kmeans_k=args.kmeans_k,
        target_cluster=args.target_cluster,
        beta=args.beta,
        ridge=args.ridge,
        pca_dim=args.pca_dim,
        seeds=list(args.seeds),
        outdir=Path(args.outdir),
        recompute_cache=args.recompute_cache,
        debug=args.debug,
    )


def main(argv=None) -> int:
    cfg = parse_args(argv)
    cfg.outdir.mkdir(parents=True, exist_ok=True)
    print(f"[cfg] {asdict(cfg)}")

    base_phi, pair_repr = maybe_cache_or_compute(cfg)
    print(f"[features] base_phi {base_phi.shape}  pair_repr {pair_repr.shape}")

    t0 = time.time()
    dfs = []
    for seed in cfg.seeds:
        print(f"\n=== seed {seed} ===")
        dfs.append(run_seed(cfg, seed, base_phi, pair_repr))
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(cfg.outdir / "metrics.csv", index=False)

    summary = summarize(df)
    summary.to_csv(cfg.outdir / "summary.csv", index=False)

    final_table = make_final_table(df, cfg.rounds)
    final_table.to_csv(cfg.outdir / "final_table.csv", index=False)

    plot_main(summary, cfg.outdir)

    print(f"\nElapsed: {time.time() - t0:.1f}s")
    print("\nFinal-round table (mean ± SEM):")
    print(final_table.to_string(index=False))
    print(f"\nDone. Results in {cfg.outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
