"""Aggregates appendix sweep results into per-sweep summary figures.

Reads each sweep's per-config summary.csv, takes the final-round (max n_labels)
row for each method, and plots the sweep parameter vs key metrics with one line
per method. Saves both 2x2 combined and per-panel figures.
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


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SWEEPS = RESULTS / "sweeps"
FIGS = RESULTS / "appendix_figs"

METHODS = ["random", "uncertainty", "dopt", "tata_identity", "tata"]
METHOD_STYLE = {
    "random":         {"color": "#7f7f7f", "linestyle": "--", "label": "Random"},
    "uncertainty":    {"color": "#1f77b4", "linestyle": "-.", "label": "Uncertainty"},
    "dopt":           {"color": "#d62728", "linestyle": "-",  "label": "ADPO"},
    "tata_identity":  {"color": "#ff7f0e", "linestyle": "-",  "label": "TATA (I)"},
    "tata":           {"color": "#2ca02c", "linestyle": "-",  "label": "TATA"},
}

APPENDIX_METRICS = [
    ("prob_mae", "Target probability MAE"),
    ("soft_ece", "Soft ECE"),
    ("target_trace", r"Target trace $\mathrm{tr}(H^{-1}\Sigma_T)$"),
    ("cumulative_outlier_ratio", "Cumulative outlier ratio"),
]


def _final_per_method(subdir: Path) -> pd.DataFrame | None:
    summary_csv = subdir / "summary.csv"
    if not summary_csv.exists():
        return None
    df = pd.read_csv(summary_csv)
    if df.empty:
        return None
    max_n = df.groupby("method")["n_labels"].transform("max")
    return df[df["n_labels"] == max_n].copy()


def _extract_float(token: str) -> float:
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", token)
    if m is None:
        raise ValueError(f"no number in {token!r}")
    return float(m.group(0))


def _extract_int(token: str) -> int:
    m = re.search(r"\d+", token)
    if m is None:
        raise ValueError(f"no integer in {token!r}")
    return int(m.group(0))


def _draw_sweep_panel(ax, df: pd.DataFrame, metric: str, title: str,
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


def make_sweep_figures(sweep_dir: Path,
                       x_label: str,
                       x_extractor: Callable[[str], float],
                       fig_name: str,
                       log_x: bool = False) -> pd.DataFrame | None:
    if not sweep_dir.exists():
        print(f"  [skip] {sweep_dir} not found")
        return None
    subdirs = sorted([d for d in sweep_dir.iterdir() if d.is_dir()])
    rows: List[dict] = []
    for sub in subdirs:
        try:
            x = float(x_extractor(sub.name))
        except Exception as e:
            print(f"  [warn] cannot parse {sub.name}: {e}")
            continue
        finals = _final_per_method(sub)
        if finals is None:
            print(f"  [warn] no summary in {sub}")
            continue
        for _, r in finals.iterrows():
            row = {"x": x, "config": sub.name, "method": r["method"]}
            for m_col, _ in APPENDIX_METRICS:
                row[f"{m_col}_mean"] = r[f"{m_col}_mean"]
                row[f"{m_col}_sem"] = r[f"{m_col}_sem"]
            rows.append(row)
    if not rows:
        return None
    df = pd.DataFrame(rows)

    FIGS.mkdir(parents=True, exist_ok=True)
    df.to_csv(FIGS / f"{fig_name}_data.csv", index=False)

    # Combined 2x2
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), constrained_layout=True)
    axes = axes.flatten()
    for ax, (m_col, m_title) in zip(axes, APPENDIX_METRICS):
        _draw_sweep_panel(ax, df, m_col, m_title, x_label, log_x)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHODS),
               bbox_to_anchor=(0.5, 1.04), frameon=False)
    fig.savefig(FIGS / f"{fig_name}.png", dpi=160, bbox_inches="tight")
    fig.savefig(FIGS / f"{fig_name}.pdf", bbox_inches="tight")
    plt.close(fig)

    # Per-panel
    panel_dir = FIGS / fig_name
    panel_dir.mkdir(parents=True, exist_ok=True)
    for m_col, m_title in APPENDIX_METRICS:
        fig, ax = plt.subplots(figsize=(5.6, 3.9), constrained_layout=True)
        _draw_sweep_panel(ax, df, m_col, m_title, x_label, log_x)
        ax.legend(loc="best", frameon=True, fontsize=9)
        fig.savefig(panel_dir / f"{m_col}.png", dpi=160, bbox_inches="tight")
        fig.savefig(panel_dir / f"{m_col}.pdf", bbox_inches="tight")
        plt.close(fig)

    return df


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)

    sweeps = [
        # (dir name,                 x_label,                              extractor,                fig_name,                 log_x)
        ("A1_outlier_frac",          "Outlier fraction",                   _extract_float,            "A1_outlier_frac",        False),
        ("A2_outlier_scale",         "Outlier scale",                      _extract_float,            "A2_outlier_scale",       True),
        ("A3_dimensionality",        "Feature dimension d",                _extract_int,              "A3_dimensionality",      False),
        ("A4a_initial_size",         "Initial labeled size",               _extract_int,              "A4a_initial_size",       False),
        ("A4b_batch_size",           "Batch size",                         _extract_int,              "A4b_batch_size",         False),
        ("A5_ridge",                 r"Ridge $\lambda$",                   _extract_float,            "A5_ridge",               True),
        ("B2_sigma_T_samples",       r"$n_T$ (target unlabeled size)",     _extract_int,              "B2_sigma_T_samples",     True),
        ("B3_sigma_T_mis",           r"$\Sigma_T$ misspecification $\alpha$", _extract_float,         "B3_sigma_T_mis",         False),
    ]

    for sub_name, x_label, extractor, fig_name, log_x in sweeps:
        print(f"=== {fig_name} ===")
        make_sweep_figures(SWEEPS / sub_name, x_label, extractor, fig_name, log_x)

    print(f"\nAppendix figures written to {FIGS}")


if __name__ == "__main__":
    main()
