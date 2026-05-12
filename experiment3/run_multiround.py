"""Multi-round acquisition variant of experiment 3.

Single seed × single method × R rounds. Each round:
  1. fit logistic head on currently labeled (acq) pairs
  2. acquire `batch_per_round` examples using the chosen method
  3. attach a *fresh* LoRA adapter, DPO-train on (initial + all acquired so far)
  4. evaluate on the held-out target_test set
  5. record (round, n_train, nll, brier, ece, accuracy, ...)

The base model + reference are loaded once and reused across rounds; only the
LoRA adapter is reset each round. Runs in one process — orchestrate methods
across GPUs externally via CUDA_VISIBLE_DEVICES.

Output: <outdir>/multiround_<method>.csv with one row per round (R+1 rows
including round 0 which is initial-only).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Re-use helpers from the existing experiment3 module.
from run_experiment3 import (  # type: ignore
    Config,
    METHODS,
    _features_path,
    _split_path,
    _load_processed,
    _build_dpo_model,
    _tokenize_pair,
    _sequence_logprob,
    randomize_orientation,
    fit_logistic,
    info_matrix,
    sherman_morrison,
    _sigmoid,
    _quad,
    _str2bool,
)


# --------------------------------------------------------------------------- #
# Acquisition functions (extracted, deterministic)                            #
# --------------------------------------------------------------------------- #


def _acquire_random(
    rng: np.random.Generator, remaining_local: np.ndarray, batch_size: int
) -> np.ndarray:
    take = min(batch_size, remaining_local.size)
    return rng.choice(remaining_local, size=take, replace=False)


def _acquire_dopt(
    remaining_local: np.ndarray,
    phi_acq: np.ndarray,
    theta: np.ndarray,
    H_inv: np.ndarray,
    batch_size: int,
    beta_acq: float,
) -> np.ndarray:
    X_pool = phi_acq[remaining_local].astype(np.float64).copy()
    p = _sigmoid(beta_acq * (X_pool @ theta))
    w = (beta_acq**2) * p * (1.0 - p)
    H_inv_cur = H_inv.copy()
    available = np.ones(remaining_local.size, dtype=bool)
    chosen: List[int] = []
    take = min(batch_size, remaining_local.size)
    for _ in range(take):
        score = w * _quad(X_pool, H_inv_cur)
        score[~available] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j)
        available[j] = False
        H_inv_cur = sherman_morrison(H_inv_cur, X_pool[j], float(w[j]))
    return remaining_local[np.array(chosen, dtype=np.int64)]


def _acquire_tata(
    remaining_local: np.ndarray,
    phi_acq: np.ndarray,
    theta: np.ndarray,
    H_inv: np.ndarray,
    Sigma_T: np.ndarray,
    batch_size: int,
    beta_acq: float,
) -> np.ndarray:
    X_pool = phi_acq[remaining_local].astype(np.float64).copy()
    p = _sigmoid(beta_acq * (X_pool @ theta))
    w = (beta_acq**2) * p * (1.0 - p)
    H_inv_cur = H_inv.copy()
    available = np.ones(remaining_local.size, dtype=bool)
    chosen: List[int] = []
    take = min(batch_size, remaining_local.size)
    for _ in range(take):
        HSH = H_inv_cur @ Sigma_T @ H_inv_cur
        HSH = 0.5 * (HSH + HSH.T)
        numer = _quad(X_pool, HSH)
        denom = 1.0 + w * _quad(X_pool, H_inv_cur)
        score = w * numer / np.maximum(denom, 1e-30)
        score[~available] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j)
        available[j] = False
        H_inv_cur = sherman_morrison(H_inv_cur, X_pool[j], float(w[j]))
    return remaining_local[np.array(chosen, dtype=np.int64)]


# --------------------------------------------------------------------------- #
# LoRA reset + DPO training + evaluation                                      #
# --------------------------------------------------------------------------- #


def _reset_lora(model) -> None:
    """Re-initialize the LoRA adapter weights in-place so each round starts
    from the same point on the optimization landscape. lora_A is Kaiming-
    uniform, lora_B is zero (PEFT default)."""
    import torch
    from torch.nn import init

    for n, m in model.named_modules():
        if hasattr(m, "lora_A") and hasattr(m, "lora_B"):
            try:
                for adapter_name in list(m.lora_A.keys()):
                    init.kaiming_uniform_(m.lora_A[adapter_name].weight, a=5**0.5)
                    init.zeros_(m.lora_B[adapter_name].weight)
            except Exception:
                pass


def _dpo_train(
    model,
    ref_model,
    tokenizer,
    device,
    cfg: Config,
    train_examples: List[dict],
    rng: np.random.Generator,
) -> None:
    import torch

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
    )
    model.train()
    for step in range(1, cfg.train_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for _sub in range(cfg.grad_accum):
            idx = rng.choice(len(train_examples), size=cfg.batch_size, replace=True)
            prompts = [train_examples[int(i)]["prompt"] + " " for i in idx]
            chosens = [train_examples[int(i)]["chosen"] for i in idx]
            rejecteds = [train_examples[int(i)]["rejected"] for i in idx]

            ci, ca, cm = _tokenize_pair(
                tokenizer, prompts, chosens, cfg.max_length, cfg.max_prompt_length, device
            )
            ri, ra, rm = _tokenize_pair(
                tokenizer, prompts, rejecteds, cfg.max_length, cfg.max_prompt_length, device
            )

            logp_pi_c = _sequence_logprob(model, ci, ca, cm)
            logp_pi_r = _sequence_logprob(model, ri, ra, rm)
            with torch.no_grad():
                logp_ref_c = _sequence_logprob(ref_model, ci, ca, cm)
                logp_ref_r = _sequence_logprob(ref_model, ri, ra, rm)

            margin = cfg.beta_dpo * (
                (logp_pi_c - logp_pi_r) - (logp_ref_c - logp_ref_r)
            )
            loss = -torch.nn.functional.logsigmoid(margin).mean() / cfg.grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        optimizer.step()


def _dpo_eval(
    model,
    ref_model,
    tokenizer,
    device,
    cfg: Config,
    test_examples: List[dict],
    eval_rng: np.random.Generator,
) -> Dict[str, float]:
    import torch

    model.eval()
    ps, ys, margins = [], [], []
    eval_bsz = min(8, len(test_examples))
    with torch.no_grad():
        for start in range(0, len(test_examples), eval_bsz):
            batch = test_examples[start : start + eval_bsz]
            B = len(batch)
            prompts = [b["prompt"] + " " for b in batch]
            flips = eval_rng.integers(0, 2, size=B).tolist()
            y1s, y2s, ss = [], [], []
            for b, fl in zip(batch, flips):
                if fl == 0:
                    y1s.append(b["chosen"])
                    y2s.append(b["rejected"])
                    ss.append(1)
                else:
                    y1s.append(b["rejected"])
                    y2s.append(b["chosen"])
                    ss.append(0)

            i1, a1, m1 = _tokenize_pair(
                tokenizer, prompts, y1s, cfg.max_length, cfg.max_prompt_length, device
            )
            i2, a2, m2 = _tokenize_pair(
                tokenizer, prompts, y2s, cfg.max_length, cfg.max_prompt_length, device
            )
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
    return {
        "nll": nll,
        "brier": brier,
        "ece": float(ece),
        "accuracy": acc,
        "avg_margin": float(np.mean(margins)),
        "mean_pred_prob": float(np.mean(ps_arr)),
    }


# --------------------------------------------------------------------------- #
# Main multi-round driver                                                     #
# --------------------------------------------------------------------------- #


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--outdir", type=str, required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--batch-per-round", type=int, default=48)
    p.add_argument("--train-steps", type=int, default=80)
    # Standard exp3 params (must match prepare/split):
    p.add_argument("--model-name", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--dataset-name", default="Anthropic/hh-rlhf")
    p.add_argument("--dataset-config", default="helpful-base")
    p.add_argument("--split", default="train")
    p.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--max-examples", type=int, default=3000)
    p.add_argument("--n-acq", type=int, default=800)
    p.add_argument("--n-target-unlabeled", type=int, default=300)
    p.add_argument("--n-test", type=int, default=300)
    p.add_argument("--target-acq-frac", type=float, default=0.20)
    p.add_argument("--initial-size", type=int, default=64)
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
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--max-prompt-length", type=int, default=256)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Build a Config to satisfy helper signatures (input_root + stage unused here).
    # Note: cfg.budget here just records total budget; per-round size is args.batch_per_round.
    budget_total = args.rounds * args.batch_per_round
    cfg = Config(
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
        budget=budget_total,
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
        recompute_cache=False,
        debug=False,
        stage="multiround",
        method=args.method,
        input_root=outdir,
    )

    # --- Load cache --- #
    if not _features_path().exists() or not _split_path(cfg.seed).exists():
        raise RuntimeError(
            "Missing cache files. Run --stage prepare (run_experiment3.py) first "
            "with the same --n-acq / --initial-size / etc."
        )

    feats = np.load(_features_path())
    base_phi = feats["base_phi"]
    with open(_split_path(cfg.seed)) as f:
        split = json.load(f)

    acq_pool = np.array(split["acq_pool"], dtype=np.int64)
    is_target_acq = np.array(split["is_target_acq"], dtype=bool)
    initial_local = np.array(split["initial_local"], dtype=np.int64)
    t_unlabeled = np.array(split["target_unlabeled"], dtype=np.int64)
    t_test = list(split["target_test"])

    phi_ordered, _y_all = randomize_orientation(base_phi, seed=cfg.seed * 9001 + 17)
    phi_target_unl = phi_ordered[t_unlabeled]
    Sigma_T = (
        phi_target_unl.astype(np.float64).T @ phi_target_unl.astype(np.float64)
    ) / max(phi_target_unl.shape[0], 1)
    Sigma_T = 0.5 * (Sigma_T + Sigma_T.T)
    phi_acq = phi_ordered[acq_pool]

    rows = _load_processed(cfg)
    test_examples = [rows[i] for i in t_test]

    print(
        f"[multiround/{cfg.method}] seed={cfg.seed} rounds={args.rounds} "
        f"batch_per_round={args.batch_per_round} acq_pool={acq_pool.size} "
        f"n_test={len(test_examples)}",
        flush=True,
    )

    # --- Build LM + ref once --- #
    model, ref_model, tokenizer, device, _dtype = _build_dpo_model(cfg)

    # --- Round loop --- #
    labeled_local: List[int] = initial_local.tolist()
    cum_target = 0
    cum_total = 0
    metric_rows: List[Dict] = []
    acq_rng = np.random.default_rng(cfg.seed * 9973 + abs(hash(cfg.method)) % 100003)

    # Reset y-label-acq for fitting logistic head: use binary-flipped labels
    # We need y for the acq points only. Recompute using same flips as randomize_orientation.
    # randomize_orientation already returned y_all; rebuild for acq pool.
    _phi_o2, y_all2 = randomize_orientation(base_phi, seed=cfg.seed * 9001 + 17)
    y_acq = y_all2[acq_pool]

    for r in range(args.rounds + 1):
        t_round = time.time()
        if r > 0:
            # 1. Fit logistic head on currently labeled subset
            labeled_arr = np.array(labeled_local, dtype=np.int64)
            init_X = phi_acq[labeled_arr]
            init_y = y_acq[labeled_arr]
            theta = fit_logistic(init_X, init_y, cfg.ridge)
            _, H_inv = info_matrix(init_X, theta, cfg.ridge, cfg.beta_acq)

            # 2. Acquire batch
            remaining_local = np.array(
                sorted(set(range(acq_pool.size)) - set(labeled_local)), dtype=np.int64
            )
            if cfg.method == "random":
                sel = _acquire_random(acq_rng, remaining_local, args.batch_per_round)
            elif cfg.method == "dopt":
                sel = _acquire_dopt(
                    remaining_local, phi_acq, theta, H_inv,
                    args.batch_per_round, cfg.beta_acq,
                )
            elif cfg.method == "tata":
                sel = _acquire_tata(
                    remaining_local, phi_acq, theta, H_inv, Sigma_T,
                    args.batch_per_round, cfg.beta_acq,
                )
            else:
                raise ValueError(cfg.method)

            batch_target = int(is_target_acq[sel].sum())
            batch_total = int(sel.size)
            cum_target += batch_target
            cum_total += batch_total
            labeled_local.extend(sel.tolist())
        else:
            batch_target, batch_total = 0, 0

        # 3. Reset LoRA adapter for fresh training
        _reset_lora(model)

        # 4. DPO train on accumulated labeled set
        train_global = acq_pool[np.array(labeled_local)].tolist()
        train_examples = [rows[i] for i in train_global]
        train_rng = np.random.default_rng(
            cfg.seed * 12345 + r * 7919 + abs(hash(cfg.method)) % 1000003
        )
        _dpo_train(model, ref_model, tokenizer, device, cfg, train_examples, train_rng)

        # 5. Eval
        eval_rng = np.random.default_rng(cfg.seed * 31337 + r * 1009 + 99)
        m = _dpo_eval(
            model, ref_model, tokenizer, device, cfg, test_examples, eval_rng
        )

        sel_ratio_batch = (batch_target / batch_total) if batch_total > 0 else float("nan")
        cum_ratio = (cum_target / cum_total) if cum_total > 0 else float("nan")
        n_train = len(labeled_local)
        elapsed = time.time() - t_round
        row = {
            "method": cfg.method,
            "seed": cfg.seed,
            "round": r,
            "n_train": n_train,
            "batch_target_count": batch_target,
            "batch_total": batch_total,
            "selected_target_ratio_batch": sel_ratio_batch,
            "cumulative_target_ratio": cum_ratio,
            "elapsed_sec": elapsed,
            **m,
        }
        metric_rows.append(row)
        print(
            f"[multiround/{cfg.method}] r={r}  n_train={n_train}  "
            f"nll={m['nll']:.4f} brier={m['brier']:.4f} ece={m['ece']:.4f} "
            f"acc={m['accuracy']:.3f}  cum_target={cum_ratio if not np.isnan(cum_ratio) else 0.0:.3f} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

    df = pd.DataFrame(metric_rows)
    out_path = outdir / f"multiround_{cfg.method}.csv"
    df.to_csv(out_path, index=False)
    print(f"[multiround/{cfg.method}] wrote {out_path}", flush=True)

    # cleanup
    import torch
    del model, ref_model
    torch.cuda.empty_cache()
    gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
