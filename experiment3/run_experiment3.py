"""Experiment 3 for TATA: tiny open-model DPO fine-tuning proof-of-concept.

One-shot acquisition (no multi-round AL); the three acquisition methods
(Random, ADPO/D-optimal, TATA) each pick a single batch from the acquisition
pool, then a fresh copy of SmolLM2-135M-Instruct is LoRA-DPO-fine-tuned on
the initial set plus the selected batch and evaluated on the held-out target
test set.

Stages (selectable with --stage):
    prepare      load+embed+cluster+split; writes cache files
    acquire      train logistic acquisition head, select indices per method
    train_eval   one method DPO fine-tunes + evaluates (uses CUDA_VISIBLE_DEVICES)
    aggregate    merge per-method outputs into CSVs + plots
    all_parallel run prepare, acquire, then 3 train_eval in parallel, then aggregate
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import warnings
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
from sklearn.linear_model import LogisticRegression


warnings.filterwarnings("ignore")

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

METHODS = ["random", "dopt", "tata"]
METHOD_STYLE = {
    "random":  {"color": "#7f7f7f", "label": "Random"},
    "dopt":    {"color": "#d62728", "label": "ADPO"},
    "tata":    {"color": "#2ca02c", "label": "TATA"},
}


@dataclass
class Config:
    model_name: str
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
    budget: int
    kmeans_k: int
    target_cluster: int
    pca_dim: int
    ridge: float
    beta_acq: float
    beta_dpo: float
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    learning_rate: float
    train_steps: int
    batch_size: int
    grad_accum: int
    max_length: int
    max_prompt_length: int
    seed: int
    outdir: Path
    device: str
    recompute_cache: bool
    debug: bool
    stage: str
    method: str
    input_root: Path


# --------------------------------------------------------------------------- #
# Argparse                                                                    #
# --------------------------------------------------------------------------- #


def _str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).lower() in {"true", "1", "yes", "y", "t"}


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--dataset-name", default="Anthropic/hh-rlhf")
    p.add_argument("--dataset-config", default="helpful-base")
    p.add_argument("--split", default="train")
    p.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--max-examples", type=int, default=3000)
    p.add_argument("--n-acq", type=int, default=600)
    p.add_argument("--n-target-unlabeled", type=int, default=300)
    p.add_argument("--n-test", type=int, default=300)
    p.add_argument("--target-acq-frac", type=float, default=0.20)
    p.add_argument("--initial-size", type=int, default=64)
    p.add_argument("--budget", type=int, default=128)
    p.add_argument("--kmeans-k", type=int, default=4)
    p.add_argument("--target-cluster", type=int, default=-1)
    p.add_argument("--pca-dim", type=int, default=128)
    p.add_argument("--ridge", type=float, default=1.0)
    p.add_argument("--beta-acq", type=float, default=1.0)
    p.add_argument("--beta-dpo", type=float, default=0.1)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--train-steps", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--max-prompt-length", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", type=str, default=str(HERE / "results"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--recompute-cache", type=_str2bool, default=False)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--stage", choices=["prepare", "acquire", "train_eval", "aggregate", "all_parallel"],
                   default="all_parallel")
    p.add_argument("--method", choices=METHODS, default="random",
                   help="Used by stage=train_eval to pick which selected indices to load.")
    p.add_argument("--input-root", default=None,
                   help="Used by stage=aggregate to set the root containing method subdirs.")
    args = p.parse_args(argv)

    if args.debug:
        args.max_examples = 500
        args.n_acq = 100
        args.n_target_unlabeled = 50
        args.n_test = 50
        args.initial_size = 16
        args.budget = 32
        args.train_steps = 5
        args.max_length = 256
        args.pca_dim = 64

    outdir = Path(args.outdir)
    input_root = Path(args.input_root) if args.input_root else outdir

    return Config(
        model_name=args.model_name,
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
        budget=args.budget,
        kmeans_k=args.kmeans_k,
        target_cluster=args.target_cluster,
        pca_dim=args.pca_dim,
        ridge=args.ridge,
        beta_acq=args.beta_acq,
        beta_dpo=args.beta_dpo,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        learning_rate=args.learning_rate,
        train_steps=args.train_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        seed=args.seed,
        outdir=outdir,
        device=args.device,
        recompute_cache=args.recompute_cache,
        debug=args.debug,
        stage=args.stage,
        method=args.method,
        input_root=input_root,
    )


# --------------------------------------------------------------------------- #
# Data prep helpers                                                           #
# --------------------------------------------------------------------------- #


def _longest_common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def split_prompt_chosen_rejected(chosen_text: str, rejected_text: str) -> Tuple[str, str, str] | None:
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


def _processed_path() -> Path:
    return CACHE_DIR / "processed_pairs.jsonl"


def _features_path() -> Path:
    return CACHE_DIR / "acquisition_features.npz"


def _split_path(seed: int) -> Path:
    return CACHE_DIR / f"splits_seed_{seed}.json"


def _selected_path(seed: int) -> Path:
    return CACHE_DIR / f"selected_indices_seed_{seed}.json"


# --------------------------------------------------------------------------- #
# STAGE: prepare                                                              #
# --------------------------------------------------------------------------- #


def stage_prepare(cfg: Config) -> None:
    from datasets import load_dataset

    if _processed_path().exists() and _features_path().exists() and _split_path(cfg.seed).exists() \
            and not cfg.recompute_cache:
        print("[prepare] cache complete; nothing to do (pass --recompute-cache true to rebuild)")
        return

    # Load + filter
    try:
        ds = load_dataset(cfg.dataset_name, cfg.dataset_config, split=cfg.split)
    except Exception as e:
        print(f"[prepare] config load failed: {e}; retry without config")
        ds = load_dataset(cfg.dataset_name, split=cfg.split)

    rows = []
    for ex in ds:
        c = ex.get("chosen", "")
        r = ex.get("rejected", "")
        if not isinstance(c, str) or not isinstance(r, str):
            continue
        out = split_prompt_chosen_rejected(c, r)
        if out is None:
            continue
        rows.append({"prompt": out[0], "chosen": out[1], "rejected": out[2]})
        if len(rows) >= cfg.max_examples:
            break
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(rows)
    rows = rows[: cfg.max_examples]
    print(f"[prepare] kept {len(rows)} examples after filter+shuffle")

    with open(_processed_path(), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Embeddings
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(cfg.embedding_model)
    chosen_texts = [f"Prompt: {r['prompt']}\nResponse: {r['chosen']}" for r in rows]
    rejected_texts = [f"Prompt: {r['prompt']}\nResponse: {r['rejected']}" for r in rows]
    emb_chosen = enc.encode(chosen_texts, batch_size=128, show_progress_bar=True,
                            convert_to_numpy=True, normalize_embeddings=False)
    emb_rejected = enc.encode(rejected_texts, batch_size=128, show_progress_bar=True,
                              convert_to_numpy=True, normalize_embeddings=False)
    base_phi_raw = (emb_chosen - emb_rejected).astype(np.float32)
    pair_repr = (0.5 * (emb_chosen + emb_rejected)).astype(np.float32)

    pca_dim = min(cfg.pca_dim, base_phi_raw.shape[0], base_phi_raw.shape[1])
    pca = PCA(n_components=pca_dim)
    base_phi = pca.fit_transform(base_phi_raw).astype(np.float32)
    norms = np.linalg.norm(base_phi, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    base_phi = base_phi / norms

    np.savez(_features_path(), base_phi=base_phi, pair_repr=pair_repr)
    print(f"[prepare] features saved to {_features_path()}")

    # Split
    km = KMeans(n_clusters=cfg.kmeans_k, n_init=10, random_state=cfg.seed)
    cluster_labels = km.fit_predict(pair_repr)
    if cfg.target_cluster >= 0:
        target_cluster = cfg.target_cluster
    else:
        unique, counts = np.unique(cluster_labels, return_counts=True)
        target_cluster = int(unique[np.argmax(counts)])
    print(f"[prepare] target cluster = {target_cluster}")

    rng2 = np.random.default_rng(cfg.seed * 31337 + 7)
    target_idx = np.where(cluster_labels == target_cluster)[0]
    nontarget_idx = np.where(cluster_labels != target_cluster)[0]
    rng2.shuffle(target_idx)
    rng2.shuffle(nontarget_idx)

    n_t_unl = min(cfg.n_target_unlabeled, target_idx.size // 3)
    n_test = min(cfg.n_test, target_idx.size // 3)
    t_unlabeled = target_idx[:n_t_unl]
    t_test = target_idx[n_t_unl : n_t_unl + n_test]
    rest_target = target_idx[n_t_unl + n_test:]

    n_target_acq = int(round(cfg.target_acq_frac * cfg.n_acq))
    if rest_target.size < n_target_acq:
        n_target_acq = rest_target.size
    n_non_target_acq = cfg.n_acq - n_target_acq
    if nontarget_idx.size < n_non_target_acq:
        n_non_target_acq = nontarget_idx.size

    acq_target = rest_target[:n_target_acq]
    acq_non_target = nontarget_idx[:n_non_target_acq]
    acq_pool = np.concatenate([acq_target, acq_non_target])
    is_target_acq = np.concatenate([
        np.ones(acq_target.size, dtype=bool),
        np.zeros(acq_non_target.size, dtype=bool),
    ])
    perm = rng2.permutation(acq_pool.size)
    acq_pool = acq_pool[perm]
    is_target_acq = is_target_acq[perm]

    init_local = rng2.choice(acq_pool.size, size=min(cfg.initial_size, acq_pool.size),
                             replace=False)
    init_global = acq_pool[init_local].tolist()
    init_local_set = set(int(i) for i in init_local.tolist())

    split = {
        "target_unlabeled": t_unlabeled.tolist(),
        "target_test": t_test.tolist(),
        "acq_pool": acq_pool.tolist(),
        "is_target_acq": [bool(x) for x in is_target_acq.tolist()],
        "initial_local": list(init_local_set),
        "initial_global": init_global,
        "target_cluster": int(target_cluster),
    }
    with open(_split_path(cfg.seed), "w") as f:
        json.dump(split, f)
    print(f"[prepare] split saved to {_split_path(cfg.seed)}")


# --------------------------------------------------------------------------- #
# STAGE: acquire                                                              #
# --------------------------------------------------------------------------- #


def randomize_orientation(base_phi: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    flip = rng.integers(0, 2, size=base_phi.shape[0]).astype(np.int64)
    y = (1 - flip).astype(np.int64)
    sign = np.where(flip == 0, 1.0, -1.0).astype(np.float32)[:, None]
    return sign * base_phi, y


def _quad(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    return np.sum((X @ M) * X, axis=1)


def _sigmoid(x):
    return expit(x)


def fit_logistic(X, y, ridge):
    d = X.shape[1]
    if X.shape[0] == 0 or len(np.unique(y)) < 2:
        return np.zeros(d)
    clf = LogisticRegression(penalty="l2", C=1.0 / ridge, fit_intercept=False,
                             solver="lbfgs", max_iter=1000)
    clf.fit(X, y)
    return clf.coef_[0].astype(np.float64)


def info_matrix(X_lab, theta, ridge, beta):
    d = theta.shape[0]
    H = ridge * np.eye(d)
    if X_lab.shape[0] > 0:
        p = _sigmoid(beta * (X_lab @ theta))
        w = (beta ** 2) * p * (1 - p)
        Xw = X_lab.astype(np.float64) * np.sqrt(w)[:, None]
        H = H + Xw.T @ Xw
    H = 0.5 * (H + H.T)
    H_inv = np.linalg.solve(H + 1e-8 * np.eye(d), np.eye(d))
    return H, 0.5 * (H_inv + H_inv.T)


def sherman_morrison(H_inv, phi, w):
    Hp = H_inv @ phi
    denom = 1.0 + w * (phi @ Hp)
    return 0.5 * (H_inv - np.outer(Hp, Hp) * (w / denom) + (H_inv - np.outer(Hp, Hp) * (w / denom)).T)


def stage_acquire(cfg: Config) -> None:
    if not _features_path().exists() or not _split_path(cfg.seed).exists():
        raise RuntimeError("Missing cache files. Run --stage prepare first.")
    if _selected_path(cfg.seed).exists() and not cfg.recompute_cache:
        print(f"[acquire] selected indices already exist at {_selected_path(cfg.seed)}; skip")
        return

    feats = np.load(_features_path())
    base_phi = feats["base_phi"]
    with open(_split_path(cfg.seed)) as f:
        split = json.load(f)

    acq_pool = np.array(split["acq_pool"], dtype=np.int64)
    is_target_acq = np.array(split["is_target_acq"], dtype=bool)
    initial_local = np.array(split["initial_local"], dtype=np.int64)
    t_unlabeled = np.array(split["target_unlabeled"], dtype=np.int64)

    phi_ordered, y_all = randomize_orientation(base_phi, seed=cfg.seed * 9001 + 17)
    phi_target_unl = phi_ordered[t_unlabeled]
    Sigma_T = (phi_target_unl.astype(np.float64).T @ phi_target_unl.astype(np.float64)
               ) / max(phi_target_unl.shape[0], 1)
    Sigma_T = 0.5 * (Sigma_T + Sigma_T.T)

    phi_acq = phi_ordered[acq_pool]
    y_acq = y_all[acq_pool]

    init_X = phi_acq[initial_local]
    init_y = y_acq[initial_local]
    theta = fit_logistic(init_X, init_y, cfg.ridge)
    _, H_inv = info_matrix(init_X, theta, cfg.ridge, cfg.beta_acq)

    remaining_local = np.array(sorted(set(range(acq_pool.size)) - set(initial_local.tolist())),
                               dtype=np.int64)

    selected: Dict[str, dict] = {}
    rng = np.random.default_rng(cfg.seed * 9973 + 11)

    # Random
    take = min(cfg.budget, remaining_local.size)
    sel_local = rng.choice(remaining_local, size=take, replace=False)
    selected["random"] = {
        "local": sel_local.tolist(),
        "global": acq_pool[sel_local].tolist(),
        "target_count": int(is_target_acq[sel_local].sum()),
        "total": int(sel_local.size),
    }

    # ADPO/D-opt greedy
    X_pool = phi_acq[remaining_local].astype(np.float64).copy()
    p_pool = _sigmoid(cfg.beta_acq * (X_pool @ theta))
    w_pool = (cfg.beta_acq ** 2) * p_pool * (1 - p_pool)
    H_inv_cur = H_inv.copy()
    available = np.ones(remaining_local.size, dtype=bool)
    chosen_local: List[int] = []
    for _ in range(min(cfg.budget, remaining_local.size)):
        score = w_pool * _quad(X_pool, H_inv_cur)
        score[~available] = -np.inf
        j = int(np.argmax(score))
        chosen_local.append(j)
        available[j] = False
        phi = X_pool[j]
        Hp = H_inv_cur @ phi
        denom = 1.0 + float(w_pool[j]) * float(phi @ Hp)
        H_inv_cur = H_inv_cur - np.outer(Hp, Hp) * (float(w_pool[j]) / denom)
        H_inv_cur = 0.5 * (H_inv_cur + H_inv_cur.T)
    sel_local_d = remaining_local[np.array(chosen_local, dtype=np.int64)]
    selected["dopt"] = {
        "local": sel_local_d.tolist(),
        "global": acq_pool[sel_local_d].tolist(),
        "target_count": int(is_target_acq[sel_local_d].sum()),
        "total": int(sel_local_d.size),
    }

    # TATA greedy
    H_inv_cur = H_inv.copy()
    available = np.ones(remaining_local.size, dtype=bool)
    chosen_local = []
    for _ in range(min(cfg.budget, remaining_local.size)):
        HSH = H_inv_cur @ Sigma_T @ H_inv_cur
        HSH = 0.5 * (HSH + HSH.T)
        numer = _quad(X_pool, HSH)
        denom = 1.0 + w_pool * _quad(X_pool, H_inv_cur)
        score = w_pool * numer / np.maximum(denom, 1e-30)
        score[~available] = -np.inf
        j = int(np.argmax(score))
        chosen_local.append(j)
        available[j] = False
        phi = X_pool[j]
        Hp = H_inv_cur @ phi
        d2 = 1.0 + float(w_pool[j]) * float(phi @ Hp)
        H_inv_cur = H_inv_cur - np.outer(Hp, Hp) * (float(w_pool[j]) / d2)
        H_inv_cur = 0.5 * (H_inv_cur + H_inv_cur.T)
    sel_local_t = remaining_local[np.array(chosen_local, dtype=np.int64)]
    selected["tata"] = {
        "local": sel_local_t.tolist(),
        "global": acq_pool[sel_local_t].tolist(),
        "target_count": int(is_target_acq[sel_local_t].sum()),
        "total": int(sel_local_t.size),
    }

    for m in METHODS:
        print(f"[acquire] {m:>6s}  target_count={selected[m]['target_count']} / {selected[m]['total']} "
              f"= {selected[m]['target_count'] / max(selected[m]['total'], 1):.3f}")

    with open(_selected_path(cfg.seed), "w") as f:
        json.dump(selected, f)
    print(f"[acquire] selected indices saved to {_selected_path(cfg.seed)}")


# --------------------------------------------------------------------------- #
# STAGE: train_eval                                                           #
# --------------------------------------------------------------------------- #


def _load_processed(cfg: Config) -> List[dict]:
    rows: List[dict] = []
    with open(_processed_path()) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def _build_dpo_model(cfg: Config):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, TaskType

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, torch_dtype=dtype)
    ref_model = AutoModelForCausalLM.from_pretrained(cfg.model_name, torch_dtype=dtype)

    try:
        lc = LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            bias="none", task_type=TaskType.CAUSAL_LM, target_modules="all-linear",
        )
        model = get_peft_model(model, lc)
    except Exception as e:
        print(f"[train] all-linear LoRA failed ({e}); retry with explicit modules")
        lc = LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            bias="none", task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lc)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    ref_model.to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    return model, ref_model, tokenizer, device, dtype


def _tokenize_pair(tokenizer, prompts: List[str], completions: List[str],
                   max_length: int, max_prompt_length: int, device):
    import torch
    full_texts = [p + c for p, c in zip(prompts, completions)]
    prompt_enc = tokenizer(prompts, max_length=max_prompt_length, truncation=True,
                           padding=False, add_special_tokens=False)
    prompt_lens = [len(ids) for ids in prompt_enc["input_ids"]]

    full_enc = tokenizer(full_texts, max_length=max_length, truncation=True,
                         padding="longest", return_tensors="pt",
                         add_special_tokens=False)
    input_ids = full_enc["input_ids"].to(device)
    attn = full_enc["attention_mask"].to(device)

    # build completion mask: 1 on completion tokens, 0 on prompt tokens (and on pad)
    bsz, seq_len = input_ids.shape
    completion_mask = torch.zeros_like(input_ids, dtype=torch.float32)
    for i in range(bsz):
        pl = min(prompt_lens[i], seq_len)
        completion_mask[i, pl:] = 1.0
    completion_mask = completion_mask * attn.float()
    return input_ids, attn, completion_mask


def _sequence_logprob(model, input_ids, attn, completion_mask) -> "torch.Tensor":
    import torch
    out = model(input_ids=input_ids, attention_mask=attn)
    logits = out.logits[:, :-1, :].float()
    labels = input_ids[:, 1:]
    mask = completion_mask[:, 1:]
    logp = torch.log_softmax(logits, dim=-1)
    gathered = torch.gather(logp, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    return (gathered * mask).sum(dim=-1)


def stage_train_eval(cfg: Config) -> None:
    import torch
    if not _selected_path(cfg.seed).exists():
        raise RuntimeError("Missing selected indices. Run --stage acquire first.")
    with open(_selected_path(cfg.seed)) as f:
        selected = json.load(f)
    with open(_split_path(cfg.seed)) as f:
        split = json.load(f)

    method_sel = selected[cfg.method]
    acq_pool = np.array(split["acq_pool"], dtype=np.int64)
    initial_local = np.array(split["initial_local"], dtype=np.int64)
    initial_global = acq_pool[initial_local].tolist()
    train_global = initial_global + method_sel["global"]
    test_global = list(split["target_test"])

    rows = _load_processed(cfg)
    train_examples = [rows[i] for i in train_global]
    test_examples = [rows[i] for i in test_global]

    cfg.outdir.mkdir(parents=True, exist_ok=True)
    print(f"[train_eval/{cfg.method}] device={cfg.device} n_train={len(train_examples)} n_test={len(test_examples)}")

    model, ref_model, tokenizer, device, dtype = _build_dpo_model(cfg)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg.learning_rate)
    model.train()

    eff_bsz = cfg.batch_size
    rng = np.random.default_rng(cfg.seed * 12345 + 1)

    for step in range(1, cfg.train_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for sub in range(cfg.grad_accum):
            idx = rng.choice(len(train_examples), size=eff_bsz, replace=True)
            prompts = [train_examples[int(i)]["prompt"] + " " for i in idx]
            chosens = [train_examples[int(i)]["chosen"] for i in idx]
            rejecteds = [train_examples[int(i)]["rejected"] for i in idx]

            ci, ca, cm = _tokenize_pair(tokenizer, prompts, chosens,
                                         cfg.max_length, cfg.max_prompt_length, device)
            ri, ra, rm = _tokenize_pair(tokenizer, prompts, rejecteds,
                                         cfg.max_length, cfg.max_prompt_length, device)

            logp_pi_c = _sequence_logprob(model, ci, ca, cm)
            logp_pi_r = _sequence_logprob(model, ri, ra, rm)
            with torch.no_grad():
                logp_ref_c = _sequence_logprob(ref_model, ci, ca, cm)
                logp_ref_r = _sequence_logprob(ref_model, ri, ra, rm)

            margin = cfg.beta_dpo * ((logp_pi_c - logp_pi_r) - (logp_ref_c - logp_ref_r))
            loss = -torch.nn.functional.logsigmoid(margin).mean() / cfg.grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        if step % max(1, cfg.train_steps // 10) == 0 or step == 1:
            print(f"[train/{cfg.method}] step {step}/{cfg.train_steps}  loss={loss.item()*cfg.grad_accum:.4f}",
                  flush=True)

    # Save adapter
    adapter_dir = cfg.outdir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    print(f"[train/{cfg.method}] adapter saved to {adapter_dir}")

    # ---- Evaluate ----
    model.eval()
    eval_rng = np.random.default_rng(cfg.seed * 31337 + 99)
    ps, ys, margins = [], [], []
    eval_bsz = min(8, len(test_examples))
    with torch.no_grad():
        for start in range(0, len(test_examples), eval_bsz):
            batch = test_examples[start:start + eval_bsz]
            B = len(batch)
            prompts = [b["prompt"] + " " for b in batch]
            flips = eval_rng.integers(0, 2, size=B).tolist()
            y1s, y2s = [], []
            ss = []
            for b, fl in zip(batch, flips):
                if fl == 0:
                    y1s.append(b["chosen"]); y2s.append(b["rejected"]); ss.append(1)
                else:
                    y1s.append(b["rejected"]); y2s.append(b["chosen"]); ss.append(0)

            i1, a1, m1 = _tokenize_pair(tokenizer, prompts, y1s, cfg.max_length, cfg.max_prompt_length, device)
            i2, a2, m2 = _tokenize_pair(tokenizer, prompts, y2s, cfg.max_length, cfg.max_prompt_length, device)
            lp_pi_1 = _sequence_logprob(model, i1, a1, m1)
            lp_pi_2 = _sequence_logprob(model, i2, a2, m2)
            lp_ref_1 = _sequence_logprob(ref_model, i1, a1, m1)
            lp_ref_2 = _sequence_logprob(ref_model, i2, a2, m2)
            margin = cfg.beta_dpo * ((lp_pi_1 - lp_pi_2) - (lp_ref_1 - lp_ref_2))
            p = torch.sigmoid(margin)
            ps.extend(p.float().cpu().numpy().tolist())
            ys.extend(ss)
            margins.extend(margin.float().cpu().numpy().tolist())

    ps_arr = np.array(ps, dtype=np.float64)
    ys_arr = np.array(ys, dtype=np.int64)
    p_clip = np.clip(ps_arr, 1e-6, 1 - 1e-6)
    nll = float(-np.mean(ys_arr * np.log(p_clip) + (1 - ys_arr) * np.log(1 - p_clip)))
    brier = float(np.mean((ps_arr - ys_arr) ** 2))
    acc = float(np.mean((ps_arr >= 0.5).astype(np.int64) == ys_arr))
    edges = np.linspace(0.0, 1.0, 11)
    idx = np.clip(np.digitize(ps_arr, edges[1:-1]), 0, 9)
    ece = 0.0
    for b in range(10):
        m = idx == b
        if not np.any(m):
            continue
        ece += (m.sum() / ps_arr.size) * abs(ps_arr[m].mean() - ys_arr[m].mean())
    avg_margin = float(np.mean(margins))
    mean_pred_prob = float(np.mean(ps_arr))

    sel_ratio = method_sel["target_count"] / max(method_sel["total"], 1)
    eval_df = pd.DataFrame([{
        "method": cfg.method,
        "seed": cfg.seed,
        "model_name": cfg.model_name,
        "n_initial": len(initial_global),
        "n_selected": method_sel["total"],
        "n_train": len(train_examples),
        "nll": nll,
        "brier": brier,
        "ece": float(ece),
        "accuracy": acc,
        "avg_margin": avg_margin,
        "mean_pred_prob": mean_pred_prob,
        "selected_target_ratio": sel_ratio,
    }])
    sel_df = pd.DataFrame([{
        "method": cfg.method,
        "seed": cfg.seed,
        "selected_count": method_sel["total"],
        "selected_target_count": method_sel["target_count"],
        "selected_target_ratio": sel_ratio,
    }])
    eval_df.to_csv(cfg.outdir / f"eval_metrics_{cfg.method}.csv", index=False)
    sel_df.to_csv(cfg.outdir / f"selection_summary_{cfg.method}.csv", index=False)
    print(f"[train_eval/{cfg.method}] done.")
    print(eval_df.to_string(index=False))

    # cleanup
    del model, ref_model
    torch.cuda.empty_cache()
    gc.collect()


# --------------------------------------------------------------------------- #
# STAGE: aggregate                                                            #
# --------------------------------------------------------------------------- #


def stage_aggregate(cfg: Config) -> None:
    root = cfg.input_root
    eval_rows, sel_rows = [], []
    for m in METHODS:
        ep = root / m / f"eval_metrics_{m}.csv"
        sp = root / m / f"selection_summary_{m}.csv"
        if ep.exists():
            eval_rows.append(pd.read_csv(ep))
        if sp.exists():
            sel_rows.append(pd.read_csv(sp))

    if not eval_rows:
        print(f"[aggregate] no eval files under {root}")
        return
    eval_df = pd.concat(eval_rows, ignore_index=True)
    sel_df = pd.concat(sel_rows, ignore_index=True) if sel_rows else pd.DataFrame()
    cfg.outdir.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(cfg.outdir / "eval_metrics.csv", index=False)
    if not sel_df.empty:
        sel_df.to_csv(cfg.outdir / "selection_summary.csv", index=False)

    # bar plot
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), constrained_layout=True)
    panels = [
        ("nll", "NLL"),
        ("brier", "Brier"),
        ("ece", "ECE (10 bins)"),
        ("accuracy", "Accuracy"),
    ]
    xs = np.arange(len(METHODS))
    for ax, (col, title) in zip(axes, panels):
        vals = []
        errs = []
        for m in METHODS:
            sub = eval_df[eval_df["method"] == m][col]
            vals.append(float(sub.mean()) if not sub.empty else float("nan"))
            errs.append(float(sub.sem()) if sub.size > 1 else 0.0)
        colors = [METHOD_STYLE[m]["color"] for m in METHODS]
        ax.bar(xs, vals, yerr=errs, color=colors, alpha=0.85, capsize=4)
        ax.set_xticks(xs)
        ax.set_xticklabels([METHOD_STYLE[m]["label"] for m in METHODS])
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
    fig.savefig(cfg.outdir / "tiny_dpo_results.png", dpi=160, bbox_inches="tight")
    fig.savefig(cfg.outdir / "tiny_dpo_results.pdf", bbox_inches="tight")
    plt.close(fig)

    # selection ratio
    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    vals = [float(eval_df[eval_df["method"] == m]["selected_target_ratio"].mean()) for m in METHODS]
    colors = [METHOD_STYLE[m]["color"] for m in METHODS]
    ax.bar(xs, vals, color=colors, alpha=0.85)
    ax.set_xticks(xs)
    ax.set_xticklabels([METHOD_STYLE[m]["label"] for m in METHODS])
    ax.set_ylabel("Selected target ratio")
    ax.set_title("Selected target cluster ratio")
    ax.grid(True, axis="y", alpha=0.3)
    fig.savefig(cfg.outdir / "selection_target_ratio.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(eval_df.to_string(index=False))
    print(f"[aggregate] outputs at {cfg.outdir}")


# --------------------------------------------------------------------------- #
# STAGE: all_parallel                                                         #
# --------------------------------------------------------------------------- #


def stage_all_parallel(cfg: Config) -> None:
    # 1) prepare
    print("\n=== STAGE prepare ===")
    stage_prepare(cfg)
    # 2) acquire
    print("\n=== STAGE acquire ===")
    stage_acquire(cfg)

    # 3) train_eval in parallel on GPUs 0,1,2
    print("\n=== STAGE train_eval (parallel on GPUs 0,1,2) ===")
    base_args = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--stage", "train_eval",
        "--model-name", cfg.model_name,
        "--dataset-name", cfg.dataset_name,
        "--dataset-config", cfg.dataset_config,
        "--split", cfg.split,
        "--embedding-model", cfg.embedding_model,
        "--max-examples", str(cfg.max_examples),
        "--n-acq", str(cfg.n_acq),
        "--n-target-unlabeled", str(cfg.n_target_unlabeled),
        "--n-test", str(cfg.n_test),
        "--target-acq-frac", str(cfg.target_acq_frac),
        "--initial-size", str(cfg.initial_size),
        "--budget", str(cfg.budget),
        "--kmeans-k", str(cfg.kmeans_k),
        "--target-cluster", str(cfg.target_cluster),
        "--pca-dim", str(cfg.pca_dim),
        "--ridge", str(cfg.ridge),
        "--beta-acq", str(cfg.beta_acq),
        "--beta-dpo", str(cfg.beta_dpo),
        "--lora-r", str(cfg.lora_r),
        "--lora-alpha", str(cfg.lora_alpha),
        "--lora-dropout", str(cfg.lora_dropout),
        "--learning-rate", str(cfg.learning_rate),
        "--train-steps", str(cfg.train_steps),
        "--batch-size", str(cfg.batch_size),
        "--grad-accum", str(cfg.grad_accum),
        "--max-length", str(cfg.max_length),
        "--max-prompt-length", str(cfg.max_prompt_length),
        "--seed", str(cfg.seed),
    ]
    if cfg.debug:
        base_args.append("--debug")

    procs = []
    parallel_root = cfg.outdir
    parallel_root.mkdir(parents=True, exist_ok=True)
    for gpu_id, method in enumerate(METHODS):
        method_dir = parallel_root / method
        method_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env.setdefault("PYTHONNOUSERSITE", "1")
        cmd = base_args + ["--method", method, "--outdir", str(method_dir)]
        log = method_dir / f"train_eval_{method}.log"
        f = open(log, "w")
        f.write("$ " + " ".join(cmd) + "\n\n")
        f.flush()
        print(f"[launch] GPU{gpu_id} -> {method}  (log: {log})")
        p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        procs.append((p, f, method))
    rc = 0
    for p, f, method in procs:
        ret = p.wait()
        f.close()
        print(f"[done]  {method} exit {ret}")
        if ret != 0:
            rc = ret

    print("\n=== STAGE aggregate ===")
    cfg.input_root = parallel_root
    stage_aggregate(cfg)
    if rc != 0:
        sys.exit(rc)


def main(argv=None) -> int:
    cfg = parse_args(argv)
    print(f"[cfg] {asdict(cfg)}")
    if cfg.stage == "prepare":
        stage_prepare(cfg)
    elif cfg.stage == "acquire":
        stage_acquire(cfg)
    elif cfg.stage == "train_eval":
        stage_train_eval(cfg)
    elif cfg.stage == "aggregate":
        stage_aggregate(cfg)
    elif cfg.stage == "all_parallel":
        stage_all_parallel(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
