"""Curated headline summary centered on prob_mae and expected_nll.

Produces:
    results/summary/headline_main.{png,pdf}          1x2 of main run (prob_mae, NLL vs n_acquired)
    results/summary/headline_sweeps.{png,pdf}        2x4: {prob_mae, NLL} x {A1, A2, A3, B3} final-round
    results/summary/robustness_sweeps.{png,pdf}      2x2: {prob_mae, NLL} x {A5 ridge, B2 n_T}
    results/summary/budget_sweeps.{png,pdf}          2x2: {prob_mae, NLL} x {A4a init, A4b batch}
    results/summary/master_table.csv                 final-round (prob_mae, NLL) for every (config, method) + TATA-vs-ADPO delta
    results/summary/headline_table.csv               focused: TATA & ADPO at fixed checkpoints across the headline sweeps
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

# share styles with the rest of the pipeline
from aggregate_sweeps import METHODS, METHOD_STYLE, _final_per_method, _extract_float, _extract_int


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MAIN = RESULTS / "main"
SWEEPS = RESULTS / "sweeps"
OUT = RESULTS / "summary"

CORE_METRICS = [
    ("prob_mae", "Target probability MAE"),
    ("expected_nll", "Expected NLL"),
]


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _plot_curve_panel(ax, summary: pd.DataFrame, col: str, title: str,
                       x_max: int) -> None:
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
        x_m, mean_m, sem_m = x[mask], mean[mask], np.nan_to_num(sem[mask])
        style = METHOD_STYLE[method]
        ax.plot(x_m, mean_m, color=style["color"], linestyle=style["linestyle"],
                label=style["label"], linewidth=2.0)
        ax.fill_between(x_m, mean_m - sem_m, mean_m + sem_m,
                        color=style["color"], alpha=0.15, linewidth=0)
    ax.set_xlabel("Number of acquired labels")
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, x_max)


def _plot_sweep_panel(ax, df: pd.DataFrame, metric: str, title: str,
                       x_label: str, log_x: bool) -> None:
    for method in METHODS:
        sub = df[df["method"] == method].sort_values("x")
        if sub.empty:
            continue
        x = sub["x"].values.astype(float)
        mean = sub[f"{metric}_mean"].values.astype(float)
        sem = sub[f"{metric}_sem"].values.astype(float)
        valid = ~np.isnan(mean)
        x, mean, sem = x[valid], mean[valid], np.nan_to_num(sem[valid])
        if x.size == 0:
            continue
        style = METHOD_STYLE[method]
        ax.plot(x, mean, color=style["color"], linestyle=style["linestyle"],
                marker="o", markersize=5, label=style["label"], linewidth=2.0)
        ax.fill_between(x, mean - sem, mean + sem, color=style["color"], alpha=0.15)
    ax.set_xlabel(x_label)
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if log_x:
        ax.set_xscale("log")


def _gather_sweep(sweep_name: str, extractor: Callable[[str], float]) -> pd.DataFrame:
    sweep_dir = SWEEPS / sweep_name
    if not sweep_dir.exists():
        return pd.DataFrame()
    rows: List[dict] = []
    for sub in sorted(sweep_dir.iterdir()):
        if not sub.is_dir():
            continue
        try:
            x = float(extractor(sub.name))
        except Exception:
            continue
        finals = _final_per_method(sub)
        if finals is None:
            continue
        for _, r in finals.iterrows():
            row = {"x": x, "config": sub.name, "method": r["method"]}
            for m_col, _ in CORE_METRICS:
                row[f"{m_col}_mean"] = r[f"{m_col}_mean"]
                row[f"{m_col}_sem"] = r[f"{m_col}_sem"]
            rows.append(row)
    return pd.DataFrame(rows)


def _add_shared_legend(fig, axes, anchor_y: float = 1.07) -> None:
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        if h:
            break
    fig.legend(h, l, loc="lower center", ncol=len(METHODS),
               bbox_to_anchor=(0.5, anchor_y), frameon=False, fontsize=11)


def _save(fig, path: Path) -> None:
    fig.savefig(path.with_suffix(".png"), dpi=160, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Figures                                                                     #
# --------------------------------------------------------------------------- #


def make_headline_main() -> None:
    summary_csv = MAIN / "summary.csv"
    if not summary_csv.exists():
        print("[skip] main summary missing")
        return
    summary = pd.read_csv(summary_csv)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for ax, (col, title) in zip(axes, CORE_METRICS):
        _plot_curve_panel(ax, summary, col, title, x_max=1000)
    _add_shared_legend(fig, axes, anchor_y=1.05)
    _save(fig, OUT / "headline_main")


def make_headline_sweeps() -> None:
    sweeps = [
        ("A1_outlier_frac",   "Outlier fraction",                            _extract_float, False),
        ("A2_outlier_scale",  "Outlier scale (log)",                         _extract_float, True),
        ("A3_dimensionality", "Feature dimension d",                          _extract_int,   False),
        ("B3_sigma_T_mis",    r"$\Sigma_T$ misspecification $\alpha$",        _extract_float, False),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.4), constrained_layout=True)
    sweep_titles = {
        "A1_outlier_frac":   "A1: Outlier fraction",
        "A2_outlier_scale":  "A2: Outlier scale",
        "A3_dimensionality": "A3: Dimensionality",
        "B3_sigma_T_mis":    r"B3: $\Sigma_T$ misspecification",
    }
    for col_i, (name, x_label, extractor, log_x) in enumerate(sweeps):
        df = _gather_sweep(name, extractor)
        if df.empty:
            for r in range(2):
                axes[r, col_i].set_visible(False)
            continue
        for r, (m_col, m_title) in enumerate(CORE_METRICS):
            _plot_sweep_panel(axes[r, col_i], df, m_col, m_title, x_label, log_x)
            if r == 0:
                axes[r, col_i].set_title(sweep_titles.get(name, name), fontsize=12)
            else:
                axes[r, col_i].set_title("")
    _add_shared_legend(fig, axes.flatten(), anchor_y=1.02)
    _save(fig, OUT / "headline_sweeps")


def make_robustness_sweeps() -> None:
    sweeps = [
        ("A5_ridge",            r"Ridge $\lambda$ (log)",          _extract_float, True),
        ("B2_sigma_T_samples",  r"$n_T$ target-unlabeled (log)",   _extract_int,   True),
    ]
    sweep_titles = {
        "A5_ridge":           r"A5: Ridge $\lambda$",
        "B2_sigma_T_samples": r"B2: $n_T$ (target unlabeled)",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4), constrained_layout=True)
    for col_i, (name, x_label, extractor, log_x) in enumerate(sweeps):
        df = _gather_sweep(name, extractor)
        if df.empty:
            for r in range(2):
                axes[r, col_i].set_visible(False)
            continue
        for r, (m_col, m_title) in enumerate(CORE_METRICS):
            _plot_sweep_panel(axes[r, col_i], df, m_col, m_title, x_label, log_x)
            if r == 0:
                axes[r, col_i].set_title(sweep_titles.get(name, name), fontsize=12)
            else:
                axes[r, col_i].set_title("")
    _add_shared_legend(fig, axes.flatten(), anchor_y=1.02)
    _save(fig, OUT / "robustness_sweeps")


def make_budget_sweeps() -> None:
    sweeps = [
        ("A4a_initial_size", "Initial labeled size",   _extract_int, False),
        ("A4b_batch_size",   "Batch size",             _extract_int, False),
    ]
    sweep_titles = {
        "A4a_initial_size": "A4a: Initial labeled size",
        "A4b_batch_size":   "A4b: Batch size",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4), constrained_layout=True)
    for col_i, (name, x_label, extractor, log_x) in enumerate(sweeps):
        df = _gather_sweep(name, extractor)
        if df.empty:
            for r in range(2):
                axes[r, col_i].set_visible(False)
            continue
        for r, (m_col, m_title) in enumerate(CORE_METRICS):
            _plot_sweep_panel(axes[r, col_i], df, m_col, m_title, x_label, log_x)
            if r == 0:
                axes[r, col_i].set_title(sweep_titles.get(name, name), fontsize=12)
            else:
                axes[r, col_i].set_title("")
    _add_shared_legend(fig, axes.flatten(), anchor_y=1.02)
    _save(fig, OUT / "budget_sweeps")


# --------------------------------------------------------------------------- #
# Master table                                                                #
# --------------------------------------------------------------------------- #


def _collect_finals(sweep_root: Path) -> List[Tuple[str, pd.DataFrame]]:
    """Returns [(label, final_df), ...] for main + every sweep config."""
    items: List[Tuple[str, pd.DataFrame]] = []
    if MAIN.exists():
        f = _final_per_method(MAIN)
        if f is not None:
            items.append(("main", f))
    if not sweep_root.exists():
        return items
    for sweep in sorted(sweep_root.iterdir()):
        if not sweep.is_dir():
            continue
        for cfg in sorted(sweep.iterdir()):
            if not cfg.is_dir():
                continue
            f = _final_per_method(cfg)
            if f is None:
                continue
            items.append((f"{sweep.name}/{cfg.name}", f))
    return items


def make_master_table() -> None:
    items = _collect_finals(SWEEPS)
    if not items:
        print("[skip] master table: no data")
        return

    rows = []
    for label, finals in items:
        # Build a method->row dict for quick TATA-vs-ADPO delta
        f_by_m = {r["method"]: r for _, r in finals.iterrows()}
        for method in METHODS:
            if method not in f_by_m:
                continue
            r = f_by_m[method]
            rows.append({
                "config": label,
                "method": method,
                "prob_mae_mean": float(r["prob_mae_mean"]),
                "prob_mae_sem":  float(r["prob_mae_sem"]),
                "expected_nll_mean": float(r["expected_nll_mean"]),
                "expected_nll_sem":  float(r["expected_nll_sem"]),
                "n_labels":     int(r["n_labels"]),
                "n_acquired":   int(r["n_acquired"]),
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "master_table.csv", index=False)

    # TATA-vs-ADPO delta wide table
    pivot = df.pivot_table(
        index="config",
        columns="method",
        values=["prob_mae_mean", "expected_nll_mean"],
        aggfunc="first",
    )

    delta_rows = []
    for cfg in pivot.index:
        delta = {"config": cfg}
        for m in ("prob_mae", "expected_nll"):
            try:
                tata = pivot.loc[cfg, (f"{m}_mean", "tata")]
                adpo = pivot.loc[cfg, (f"{m}_mean", "dopt")]
                rand = pivot.loc[cfg, (f"{m}_mean", "random")]
                tata_i = pivot.loc[cfg, (f"{m}_mean", "tata_identity")]
            except KeyError:
                continue
            delta[f"{m}_TATA"] = tata
            delta[f"{m}_ADPO"] = adpo
            delta[f"{m}_Random"] = rand
            delta[f"{m}_TATAi"] = tata_i
            delta[f"{m}_rel_impr_vs_ADPO"] = (adpo - tata) / max(adpo, 1e-12)
            delta[f"{m}_rel_impr_vs_Random"] = (rand - tata) / max(rand, 1e-12)
        delta_rows.append(delta)
    pd.DataFrame(delta_rows).to_csv(OUT / "headline_table.csv", index=False)


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_headline_main()
    make_headline_sweeps()
    make_robustness_sweeps()
    make_budget_sweeps()
    make_master_table()
    print(f"\nWrote curated summary to {OUT}")


if __name__ == "__main__":
    main()
