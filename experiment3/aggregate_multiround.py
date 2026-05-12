"""Aggregate multi-round results: concat across seeds + line plots."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = ["random", "dopt", "tata"]
STYLE = {
    "random": {"color": "#7f7f7f", "linestyle": "--", "label": "Random"},
    "dopt":   {"color": "#d62728", "linestyle": "-",  "label": "ADPO"},
    "tata":   {"color": "#2ca02c", "linestyle": "-",  "label": "TATA"},
}

plt.rcParams.update({
    "font.size":         13,
    "axes.titlesize":    16,
    "axes.titleweight":  "bold",
    "axes.labelsize":    14,
    "xtick.labelsize":   12,
    "ytick.labelsize":   12,
    "legend.fontsize":   13,
    "lines.linewidth":   2.4,
    "grid.linestyle":    ":",
    "grid.alpha":        0.5,
    "figure.dpi":        110,
})

PANELS = [
    ("nll", "Target NLL"),
    ("brier", "Brier"),
    ("ece", "Soft ECE (10 bins)"),
    ("accuracy", "Accuracy"),
    ("cumulative_target_ratio", "Cumulative target ratio"),
]


def _summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per (method, round, n_train) compute mean & SEM across seeds."""
    cols = [
        "nll", "brier", "ece", "accuracy",
        "selected_target_ratio_batch", "cumulative_target_ratio",
    ]
    agg = {}
    for c in cols:
        agg[c + "_mean"] = (c, "mean")
        agg[c + "_sem"] = (c, lambda s: float(s.std(ddof=1) / np.sqrt(max(s.count(), 1))))
    return df.groupby(["method", "round", "n_train"], as_index=False).agg(**agg)


def _plot_panel(ax, summary: pd.DataFrame, col: str, title: str) -> None:
    for m in METHODS:
        sub = summary[summary["method"] == m].sort_values("n_train")
        if sub.empty:
            continue
        x = sub["n_train"].values.astype(float)
        y = sub[f"{col}_mean"].values.astype(float)
        s = sub[f"{col}_sem"].values.astype(float)
        mask = ~np.isnan(y)
        if not np.any(mask):
            continue
        x, y, s = x[mask], y[mask], np.nan_to_num(s[mask])
        st = STYLE[m]
        ax.plot(x, y, color=st["color"], linestyle=st["linestyle"],
                label=st["label"], linewidth=2.4, marker="o", markersize=5)
        ax.fill_between(x, y - s, y + s, color=st["color"], alpha=0.15)
    ax.set_xlabel("Number of training pairs")
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    args = p.parse_args()

    root = Path(args.root)

    # Concat per method across seeds.
    all_frames: List[pd.DataFrame] = []
    for m in METHODS:
        m_frames = []
        for s in args.seeds:
            csv = root / f"seed{s}" / m / f"multiround_{m}.csv"
            if csv.exists():
                m_frames.append(pd.read_csv(csv))
        if not m_frames:
            print(f"[aggregate] no rows for method {m}")
            continue
        mdf = pd.concat(m_frames, ignore_index=True)
        method_dir = root / m
        method_dir.mkdir(parents=True, exist_ok=True)
        mdf.to_csv(method_dir / f"multiround_{m}.csv", index=False)
        all_frames.append(mdf)
        print(f"[aggregate] {m}: {len(m_frames)} seeds, {len(mdf)} rows")

    if not all_frames:
        print("[aggregate] nothing to aggregate.")
        return 1
    df = pd.concat(all_frames, ignore_index=True)
    df.to_csv(root / "multiround_all.csv", index=False)
    summary = _summarize(df)
    summary.to_csv(root / "multiround_summary.csv", index=False)
    print(f"[aggregate] wrote {root / 'multiround_summary.csv'}")

    # Main figure: 1 × 5 line panel.
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.3), constrained_layout=True)
    for ax, (col, title) in zip(axes, PANELS):
        _plot_panel(ax, summary, col, title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=len(METHODS), bbox_to_anchor=(0.5, 1.02), frameon=False)
    out_png = root / "multiround_main.png"
    out_pdf = root / "multiround_main.pdf"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[aggregate] wrote {out_png}")

    # Compact 2x2 (NLL, Brier, ECE, Accuracy)
    fig2, axes2 = plt.subplots(2, 2, figsize=(11, 8.5), constrained_layout=True)
    for ax, (col, title) in zip(axes2.flatten(), PANELS[:4]):
        _plot_panel(ax, summary, col, title)
    h, l = axes2[0, 0].get_legend_handles_labels()
    fig2.legend(h, l, loc="lower center", ncol=len(METHODS),
                bbox_to_anchor=(0.5, 1.02), frameon=False)
    out_png2 = root / "multiround_compact.png"
    out_pdf2 = root / "multiround_compact.pdf"
    fig2.savefig(out_png2, dpi=160, bbox_inches="tight")
    fig2.savefig(out_pdf2, bbox_inches="tight")
    plt.close(fig2)
    print(f"[aggregate] wrote {out_png2}")

    # Final-round table
    last_round = int(df["round"].max())
    last = df[df["round"] == last_round]
    print(f"\n=== Final round (r={last_round}) mean ± SEM across {len(args.seeds)} seeds ===")
    for m in METHODS:
        sub = last[last["method"] == m]
        if sub.empty:
            continue
        parts = [f"{m:>6s}"]
        for c in ["nll", "brier", "ece", "accuracy", "cumulative_target_ratio"]:
            v = sub[c].values
            mu = float(np.mean(v))
            sem = float(np.std(v, ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
            parts.append(f"{c}={mu:.4f}±{sem:.4f}")
        print("  ".join(parts))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
