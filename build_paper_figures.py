"""Build paper-ready figures and LaTeX tables for the PC-DDAAL paper.

Reads aggregated CSVs from experiment1-a, experiment1-b, experiment2,
experiment3, and writes
  - main_figure/figs/*.pdf and *.png
  - main_figure/tables/*.tex
  - appendix_figure/figs/*.pdf and *.png
  - appendix_figure/tables/*.tex

All method labels follow the PC-DDAAL naming convention.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# ----------------------------------------------------------------------
# Global config
# ----------------------------------------------------------------------
ROOT = Path("/data1/doyoung/TATA")
EXP1A = ROOT / "experiment1-a"
EXP1B = ROOT / "experiment1-b"
EXP2 = ROOT / "experiment2"
EXP3 = ROOT / "experiment3"

MAIN_FIG = ROOT / "main_figure" / "figs"
MAIN_TBL = ROOT / "main_figure" / "tables"
APP_FIG = ROOT / "appendix_figure" / "figs"
APP_TBL = ROOT / "appendix_figure" / "tables"
for d in (MAIN_FIG, MAIN_TBL, APP_FIG, APP_TBL):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         12,
    "axes.titlesize":    13,
    "axes.labelsize":    12,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   10,
    "legend.frameon":    False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "lines.linewidth":   2.0,
    "lines.markersize":  5,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "savefig.dpi":       180,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})

# PC-DDAAL method styling (replaces TATA naming)
STYLE: Dict[str, Dict[str, str]] = {
    "random":         {"color": "#7f7f7f", "ls": "--",  "label": "Random",        "marker": "o"},
    "uncertainty":    {"color": "#1f77b4", "ls": "-.",  "label": "Uncertainty",   "marker": "^"},
    "dopt":           {"color": "#d62728", "ls": "-",   "label": "ADPO",          "marker": "s"},
    "tata_identity":  {"color": "#ff7f0e", "ls": "-",   "label": "PC-DDAAL\\,$(I)$", "marker": "D"},
    "tata":           {"color": "#2ca02c", "ls": "-",   "label": "PC-DDAAL",      "marker": "v"},
    "pcddaal":        {"color": "#2ca02c", "ls": "-",   "label": "PC-DDAAL",      "marker": "v"},
}

# matplotlib-safe (no LaTeX) versions for figure legends
LEGEND_LABEL = {
    "random":        "Random",
    "uncertainty":   "Uncertainty",
    "dopt":          "ADPO",
    "tata_identity": "PC-DDAAL (I)",
    "tata":          "PC-DDAAL",
    "pcddaal":       "PC-DDAAL",
}


def save_fig(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"  [fig] {out_path.with_suffix('.pdf').relative_to(ROOT)}")


def _plot_curve(ax, df_method: pd.DataFrame, x_col: str, ymean: str, ysem: str,
                method_key: str) -> None:
    style = STYLE[method_key]
    x = df_method[x_col].values
    m = df_method[ymean].values
    s = df_method[ysem].values if ysem in df_method.columns else np.zeros_like(m)
    ax.plot(x, m, color=style["color"], linestyle=style["ls"],
            marker=style["marker"], markevery=max(len(x)//10, 1),
            label=LEGEND_LABEL[method_key])
    ax.fill_between(x, m - s, m + s, color=style["color"], alpha=0.18, linewidth=0)


# ----------------------------------------------------------------------
# Experiment 1-a: synthetic active DPO
# ----------------------------------------------------------------------
def build_exp1a_main_figure() -> None:
    """Main paper headline: 3-panel synthetic experiment view."""
    df = pd.read_csv(EXP1A / "results" / "main" / "summary.csv")
    methods = ["random", "uncertainty", "dopt", "tata_identity", "tata"]
    panels = [
        ("prob_mae",     "Target probability MAE $\\downarrow$"),
        ("expected_nll", "Expected NLL $\\downarrow$"),
        ("target_trace", "Target trace $\\mathrm{tr}(H^{-1}\\Sigma_T)$ $\\downarrow$"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    for ax, (col, title) in zip(axes, panels):
        for m in methods:
            sub = df[df["method"] == m].sort_values("n_acquired")
            _plot_curve(ax, sub, "n_acquired",
                        col + "_mean", col + "_sem", m)
        ax.set_xlabel("Number of acquired labels")
        ax.set_title(title)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.04), fontsize=11)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save_fig(fig, MAIN_FIG / "fig_synth_main")


def build_exp1a_main_table() -> None:
    df = pd.read_csv(EXP1A / "results" / "main" / "final_table.csv")
    order = ["random", "uncertainty", "dopt", "tata_identity", "tata"]
    name = {"random": "Random", "uncertainty": "Uncertainty",
            "dopt": "ADPO", "tata_identity": "PC-DDAAL\\,$(I)$",
            "tata": "\\textbf{PC-DDAAL}"}
    cols = [("prob_mae",                 "prob\\_MAE $\\downarrow$"),
            ("expected_nll",             "Expected NLL $\\downarrow$"),
            ("soft_ece",                 "Soft ECE $\\downarrow$"),
            ("target_trace",             "$\\mathrm{tr}(H^{-1}\\widehat\\Sigma_T)$ $\\downarrow$"),
            ("cumulative_outlier_ratio", "Outlier ratio $\\downarrow$")]
    lines = ["\\begin{tabular}{l c c c c c}", "\\toprule",
             "Method & " + " & ".join(h for _, h in cols) + " \\\\",
             "\\midrule"]
    for m in order:
        row = df[df["method"] == m].iloc[0]
        cells = [row[c] for c, _ in cols]
        cells_tex = []
        for v in cells:
            v = str(v).replace("±", "\\pm")
            cells_tex.append(f"${v}$")
        line = name[m] + " & " + " & ".join(cells_tex) + " \\\\"
        lines.append(line)
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = MAIN_TBL / "tab_exp1a_main.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"  [tab] {out.relative_to(ROOT)}")


def build_exp1a_appendix_sweeps() -> None:
    """Copy appendix sweeps with PC-DDAAL relabel — we redraw them all from
    each per-config summary.csv so the legend says PC-DDAAL."""
    sweeps = [
        ("A1_outlier_frac",  "Outlier fraction",          "of_",     float),
        ("A2_outlier_scale", "Outlier scale (log)",       "os_",     float),
        ("A3_dimensionality","Feature dimension $d$",     "d_",      int),
        ("A4a_initial_size", "Initial labeled size",      "init_",   int),
        ("A4b_batch_size",   "Batch size",                "batch_",  int),
        ("A5_ridge",         "Ridge $\\lambda$",          "ridge_",  float),
        ("B2_sigma_T_samples","$n_T$ (target unlabeled)", "ntar_",   int),
        ("B3_sigma_T_mis",   "$\\widehat\\Sigma_T$ misspec.\\ $\\alpha$", "alpha_", float),
    ]
    metrics = [
        ("prob_mae",                 "Target probability MAE"),
        ("soft_ece",                 "Soft ECE"),
        ("target_trace",             "Target trace $\\mathrm{tr}(H^{-1}\\Sigma_T)$"),
        ("cumulative_outlier_ratio", "Cumulative outlier ratio"),
    ]
    methods = ["random", "uncertainty", "dopt", "tata_identity", "tata"]
    final_round = 20

    sweeps_dir = EXP1A / "results" / "sweeps"
    for name, xlabel, prefix, dtype in sweeps:
        sweep_dir = sweeps_dir / name
        if not sweep_dir.exists():
            print(f"  [skip] {name} missing")
            continue
        # find per-config subdirs and their final-round mean ± SEM
        x_vals = []
        per_method: Dict[str, Dict[str, list]] = {m: {c[0] + "_mean": [], c[0] + "_sem": []} for m, c in zip(methods, metrics * 5)}
        per_method = {m: {f"{c}_mean": [] for c, _ in metrics} for m in methods}
        for m in methods:
            for c, _ in metrics:
                per_method[m][f"{c}_sem"] = []
        for cfg_dir in sorted(sweep_dir.iterdir(),
                              key=lambda p: float(p.name.split("_", 1)[1]) if p.is_dir() and "_" in p.name else 0):
            if not cfg_dir.is_dir():
                continue
            s = cfg_dir.name.split("_", 1)
            if len(s) != 2:
                continue
            try:
                xv = dtype(s[1])
            except ValueError:
                continue
            summ = cfg_dir / "summary.csv"
            if not summ.exists():
                continue
            df = pd.read_csv(summ)
            x_vals.append(xv)
            for m in methods:
                row = df[(df["method"] == m) & (df["round"] == final_round)]
                if row.empty:
                    row = df[df["method"] == m].sort_values("round").iloc[-1:]
                for c, _ in metrics:
                    per_method[m][f"{c}_mean"].append(float(row[f"{c}_mean"].iloc[0]))
                    per_method[m][f"{c}_sem"].append(float(row[f"{c}_sem"].iloc[0]))

        if not x_vals:
            continue
        order = np.argsort(x_vals)
        x_vals = np.array(x_vals)[order]

        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
        log_x = name in ("A2_outlier_scale", "A5_ridge", "B2_sigma_T_samples")
        for ax, (c, ctitle) in zip(axes.flat, metrics):
            for m in methods:
                mean = np.array(per_method[m][f"{c}_mean"])[order]
                sem  = np.array(per_method[m][f"{c}_sem"])[order]
                st = STYLE[m]
                ax.plot(x_vals, mean, color=st["color"], linestyle=st["ls"],
                        marker=st["marker"], label=LEGEND_LABEL[m])
                ax.fill_between(x_vals, mean - sem, mean + sem,
                                color=st["color"], alpha=0.18, linewidth=0)
            ax.set_title(ctitle)
            ax.set_xlabel(xlabel)
            if log_x:
                ax.set_xscale("log")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=5,
                   bbox_to_anchor=(0.5, -0.01), fontsize=10)
        fig.suptitle(f"Sweep {name.replace('_', ' ')}", fontsize=12)
        fig.tight_layout(rect=[0, 0.03, 1, 0.96])
        save_fig(fig, APP_FIG / f"fig_sweep_{name}")


# ----------------------------------------------------------------------
# Experiment 1-b: bound verification
# ----------------------------------------------------------------------
def build_exp1b_main_figure() -> None:
    """Two-panel: bound vs practical (PC-DDAAL, clean) AND 1/J_T linearity."""
    df = pd.read_csv(EXP1B / "results" / "aggregate" / "clean_aligned_summary.csv")
    pc = df[df["method"] == "pcddaal"].sort_values("acquired_labels")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax = axes[0]
    ax.plot(pc["acquired_labels"], pc["target_prob_mae_mean"],
            color="#2ca02c", lw=2.4, label="Practical: target prob MAE")
    ax.fill_between(pc["acquired_labels"],
                    pc["target_prob_mae_mean"] - pc["target_prob_mae_sem"],
                    pc["target_prob_mae_mean"] + pc["target_prob_mae_sem"],
                    color="#2ca02c", alpha=0.2, linewidth=0)
    ax.plot(pc["acquired_labels"], pc["oracle_trace_bound_mean"],
            color="#1f77b4", lw=2.2, linestyle="--",
            label="Oracle trace bound $(\\beta/4)R_n\\sqrt{J_T}$")
    ax.fill_between(pc["acquired_labels"],
                    pc["oracle_trace_bound_mean"] - pc["oracle_trace_bound_sem"],
                    pc["oracle_trace_bound_mean"] + pc["oracle_trace_bound_sem"],
                    color="#1f77b4", alpha=0.18, linewidth=0)
    ax.plot(pc["acquired_labels"], pc["analytic_trace_bound_mean"],
            color="#d62728", lw=2.0, linestyle="-.",
            label="Analytic bound $(\\beta/4)\\beta_n(\\delta)\\sqrt{J_T}$")
    ax.set_yscale("log")
    ax.set_xlabel("Number of acquired labels")
    ax.set_ylabel("Calibration error / bound (log)")
    ax.set_title("(a) Oracle bound tracks the practical error")
    ax.legend(loc="lower left", fontsize=9)

    ax = axes[1]
    ax.plot(pc["acquired_labels"], 1.0 / pc["target_trace_mean"],
            color="#2ca02c", lw=2.4, label="Empirical $1/J_T(H_n)$")
    ax.set_xlabel("Number of acquired labels $n$")
    ax.set_ylabel("$1/J_T(H_n)$")
    ax.set_title("(b) $1/J_T$ grows approximately linearly in $n$")
    # linear reference fit
    x = pc["acquired_labels"].values.astype(float)
    y = (1.0 / pc["target_trace_mean"].values)
    if len(x) >= 2:
        slope = np.polyfit(x, y, 1)
        ax.plot(x, np.polyval(slope, x), color="#7f7f7f", linestyle=":",
                lw=1.6, label=f"Linear fit (slope={slope[0]:.4f})")
    ax.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    save_fig(fig, MAIN_FIG / "fig_bound_verification")


def build_exp1b_method_comparison_outlier() -> None:
    """Appendix: PC-DDAAL vs ADPO vs Random under outlier mismatch."""
    df = pd.read_csv(EXP1B / "results" / "aggregate" / "outlier_mismatch_summary.csv")
    methods = ["random", "dopt", "pcddaal"]
    panels = [
        ("target_prob_mae",          "Target probability MAE $\\downarrow$"),
        ("target_trace",             "Target trace $\\mathrm{tr}(H^{-1}\\Sigma_T)$ $\\downarrow$"),
        ("logdet_H",                 "$\\log\\det H_n$"),
        ("cumulative_outlier_ratio", "Cumulative outlier ratio $\\downarrow$"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6))
    for ax, (col, title) in zip(axes, panels):
        for m in methods:
            sub = df[df["method"] == m].sort_values("acquired_labels")
            _plot_curve(ax, sub, "acquired_labels", col + "_mean", col + "_sem", m)
        ax.set_xlabel("Number of acquired labels")
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.04), fontsize=11)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    save_fig(fig, APP_FIG / "fig_exp1b_outlier_comparison")


def build_exp1b_table() -> None:
    """Combined table for experiment 1-b: clean + outlier, final round."""
    csv_clean = pd.read_csv(EXP1B / "results" / "aggregate" / "clean_aligned_summary.csv")
    csv_out = pd.read_csv(EXP1B / "results" / "aggregate" / "outlier_mismatch_summary.csv")
    last_round = csv_clean["round"].max()

    def fmt(mean, sem):
        return f"${mean:.4f} \\pm {sem:.4f}$"

    name = {"random": "Random", "dopt": "ADPO", "pcddaal": "\\textbf{PC-DDAAL}"}
    lines = ["\\begin{tabular}{l l c c c c c}", "\\toprule",
             "Setting & Method & MAE $\\downarrow$ & $J_T(H_n)$ $\\downarrow$ & Oracle bd & "
             "$\\log\\det H$ & Outlier ratio $\\downarrow$ \\\\",
             "\\midrule"]
    for config_name, df in [("Clean aligned", csv_clean), ("Outlier mismatch", csv_out)]:
        first = True
        for m in ["random", "dopt", "pcddaal"]:
            row = df[(df["method"] == m) & (df["round"] == last_round)].iloc[0]
            setting_cell = f"\\multirow{{3}}{{*}}{{{config_name}}}" if first else ""
            first = False
            line = (f"{setting_cell} & {name[m]} & "
                    f"{fmt(row['target_prob_mae_mean'],   row['target_prob_mae_sem'])} & "
                    f"{fmt(row['target_trace_mean'],      row['target_trace_sem'])} & "
                    f"{fmt(row['oracle_trace_bound_mean'],row['oracle_trace_bound_sem'])} & "
                    f"{fmt(row['logdet_H_mean'],          row['logdet_H_sem'])} & "
                    f"{fmt(row['cumulative_outlier_ratio_mean'], row['cumulative_outlier_ratio_sem'])} \\\\")
            lines.append(line)
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    out = MAIN_TBL / "tab_exp1b_bound.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"  [tab] {out.relative_to(ROOT)}")


# ----------------------------------------------------------------------
# Experiment 2: real preference data (hh-rlhf, frozen embeddings)
# ----------------------------------------------------------------------
def build_exp2_main_figure() -> None:
    df = pd.read_csv(EXP2 / "results" / "summary.csv")
    methods = ["random", "dopt", "tata"]
    panels = [
        ("ece",          "ECE $\\downarrow$"),
        ("accuracy",     "Accuracy $\\uparrow$"),
        ("target_trace", "Target trace $\\mathrm{tr}(H^{-1}\\Sigma_T)$ $\\downarrow$"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7))
    for ax, (col, title) in zip(axes, panels):
        for m in methods:
            sub = df[df["method"] == m].sort_values("n_labels")
            _plot_curve(ax, sub, "n_labels", col + "_mean", col + "_sem", m)
        ax.set_xlabel("Number of labels")
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.05), fontsize=11)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save_fig(fig, MAIN_FIG / "fig_exp2_real_pref")


def build_exp2_main_table() -> None:
    df = pd.read_csv(EXP2 / "results" / "final_table.csv")
    name = {"random": "Random", "dopt": "ADPO", "tata": "\\textbf{PC-DDAAL}"}
    cols = [("nll",                       "NLL $\\downarrow$"),
            ("brier",                     "Brier $\\downarrow$"),
            ("ece",                       "ECE $\\downarrow$"),
            ("accuracy",                  "Accuracy $\\uparrow$"),
            ("target_trace",              "$\\mathrm{tr}(H^{-1}\\widehat\\Sigma_T)$ $\\downarrow$"),
            ("cumulative_target_ratio",   "Target acq.~ratio $\\uparrow$")]
    lines = ["\\begin{tabular}{l " + "c" * len(cols) + "}", "\\toprule",
             "Method & " + " & ".join(h for _, h in cols) + " \\\\",
             "\\midrule"]
    for m in ["random", "dopt", "tata"]:
        row = df[df["method"] == m].iloc[0]
        cells = []
        for c, _ in cols:
            v = str(row[c]).replace("±", "\\pm")
            cells.append(f"${v}$")
        lines.append(name[m] + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = MAIN_TBL / "tab_exp2_real_pref.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"  [tab] {out.relative_to(ROOT)}")


def build_exp2_selection_ratio_appendix() -> None:
    df = pd.read_csv(EXP2 / "results" / "summary.csv")
    methods = ["random", "dopt", "tata"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for m in methods:
        sub = df[df["method"] == m].sort_values("n_labels")
        _plot_curve(ax, sub, "n_labels",
                    "cumulative_target_ratio_mean",
                    "cumulative_target_ratio_sem", m)
    ax.set_xlabel("Number of labels")
    ax.set_ylabel("Cumulative target-cluster ratio")
    ax.set_title("hh-rlhf (frozen embeddings): target slice acquired by each rule")
    ax.legend(loc="best")
    fig.tight_layout()
    save_fig(fig, APP_FIG / "fig_exp2_target_selection")


# ----------------------------------------------------------------------
# Experiment 3: LLM fine-tuning (hh-rlhf, SmolLM2-135M LoRA-DPO)
# ----------------------------------------------------------------------
def build_exp3_table_main() -> None:
    """Multi-round final-round ECE/Accuracy comparison (table only for main paper).
    Source: _run_logs/exp3_multiround.log (final round r=5, n_train=304)."""
    log_path = ROOT / "_run_logs" / "exp3_multiround.log"
    mr_re = re.compile(
        r"(random|dopt|tata)\s+nll=([\d.]+)±([\d.]+)\s+"
        r"brier=([\d.]+)±([\d.]+)\s+ece=([\d.]+)±([\d.]+)\s+"
        r"accuracy=([\d.]+)±([\d.]+)"
    )
    results: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for line in log_path.read_text().splitlines():
        m = mr_re.search(line)
        if m:
            nums = list(map(float, m.groups()[1:]))
            results[m.group(1)] = {
                "nll":      (nums[0], nums[1]),
                "brier":    (nums[2], nums[3]),
                "ece":      (nums[4], nums[5]),
                "accuracy": (nums[6], nums[7]),
            }
    name = {"random": "Random", "dopt": "ADPO", "tata": "\\textbf{PC-DDAAL}"}
    order = ["random", "dopt", "tata"]
    def f(t):
        return f"${t[0]:.4f} \\pm {t[1]:.4f}$"
    lines = ["\\begin{tabular}{l c c c c}", "\\toprule",
             "Method & NLL $\\downarrow$ & Brier $\\downarrow$ & ECE $\\downarrow$ & Accuracy $\\uparrow$ \\\\",
             "\\midrule"]
    for m in order:
        r = results[m]
        lines.append(f"{name[m]} & {f(r['nll'])} & {f(r['brier'])} & {f(r['ece'])} & {f(r['accuracy'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = MAIN_TBL / "tab_exp3_multiround.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"  [tab] {out.relative_to(ROOT)}")
    # also keep machine-readable
    (MAIN_TBL / "tab_exp3_multiround.json").write_text(
        json.dumps({k: {k2: list(v2) for k2, v2 in v.items()} for k, v in results.items()}, indent=2))


def build_exp3_zoom_figure_appendix() -> None:
    """Re-render the multiround ECE/Acc zoom into appendix_figure/figs with PC-DDAAL label."""
    log_path = ROOT / "_run_logs" / "exp3_multiround.log"
    mr_re = re.compile(
        r"(random|dopt|tata)\s+nll=([\d.]+)±([\d.]+)\s+"
        r"brier=([\d.]+)±([\d.]+)\s+ece=([\d.]+)±([\d.]+)\s+"
        r"accuracy=([\d.]+)±([\d.]+)"
    )
    multiround: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for line in log_path.read_text().splitlines():
        m = mr_re.search(line)
        if m:
            nums = list(map(float, m.groups()[1:]))
            multiround[m.group(1)] = {
                "nll": (nums[0], nums[1]),
                "brier": (nums[2], nums[3]),
                "ece": (nums[4], nums[5]),
                "accuracy": (nums[6], nums[7]),
            }
    methods = ["random", "dopt", "tata"]
    labels = {"random": "Random", "dopt": "ADPO", "tata": "PC-DDAAL"}
    colors = {"random": "#7f7f7f", "dopt": "#d62728", "tata": "#2ca02c"}

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4))
    x = np.arange(len(methods))
    width = 0.55

    ax = axes[0]
    ece_means = [multiround[m]["ece"][0] for m in methods]
    ece_sems  = [multiround[m]["ece"][1] for m in methods]
    ax.bar(x, ece_means, width, yerr=ece_sems,
           color=[colors[m] for m in methods],
           capsize=5, edgecolor="black", linewidth=0.7)
    ece_top = max(m + s for m, s in zip(ece_means, ece_sems))
    ax.set_ylim(0.025, ece_top + 0.022)
    ax.set_xticks(x); ax.set_xticklabels([labels[m] for m in methods])
    ax.set_ylabel("ECE"); ax.set_title("ECE $\\downarrow$ (multi-round, final round)")
    for xi, mean, sem in zip(x, ece_means, ece_sems):
        ax.text(xi, mean + sem + 0.0015, f"{mean:.4f}\n$\\pm${sem:.4f}",
                ha="center", va="bottom", fontsize=10)
    drop = (1 - multiround["tata"]["ece"][0] / multiround["random"]["ece"][0]) * 100
    ax.text(0.02, 0.97, f"PC-DDAAL: $-${drop:.0f}\\% ECE vs.\\ Random",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=10, color=colors["tata"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                      ec=colors["tata"], lw=0.8, alpha=0.9))

    ax = axes[1]
    acc_means = [multiround[m]["accuracy"][0] for m in methods]
    acc_sems  = [multiround[m]["accuracy"][1] for m in methods]
    ax.bar(x, acc_means, width, yerr=acc_sems,
           color=[colors[m] for m in methods],
           capsize=5, edgecolor="black", linewidth=0.7)
    acc_top = max(m + s for m, s in zip(acc_means, acc_sems))
    ax.set_ylim(0.525, acc_top + 0.022)
    ax.set_xticks(x); ax.set_xticklabels([labels[m] for m in methods])
    ax.set_ylabel("Accuracy"); ax.set_title("Accuracy $\\uparrow$ (multi-round, final round)")
    for xi, mean, sem in zip(x, acc_means, acc_sems):
        ax.text(xi, mean + sem + 0.0015, f"{mean:.4f}\n$\\pm${sem:.4f}",
                ha="center", va="bottom", fontsize=10)
    gain = (multiround["tata"]["accuracy"][0] - multiround["random"]["accuracy"][0]) * 100
    ax.text(0.02, 0.97, f"PC-DDAAL: $+${gain:.2f}\\,pp Acc vs.\\ Random",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=10, color=colors["tata"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                      ec=colors["tata"], lw=0.8, alpha=0.9))

    # axis-break markers
    for ax in axes:
        d = 0.015
        kw = dict(transform=ax.transAxes, color="k", clip_on=False, lw=1.0)
        ax.plot((-d, +d), (-d, +d), **kw)
        ax.plot((-d, +d), (-d + 0.012, +d + 0.012), **kw)
    fig.suptitle("Experiment 3 — SmolLM2-135M LoRA-DPO, hh-rlhf "
                 "(5 rounds × 48, 5 seeds; y-axes truncated)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_fig(fig, APP_FIG / "fig_exp3_multiround_zoom")


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main() -> None:
    print("== Building main_figure/figs and main_figure/tables ==")
    build_exp1a_main_figure()
    build_exp1a_main_table()
    build_exp1b_main_figure()
    build_exp1b_table()
    build_exp2_main_figure()
    build_exp2_main_table()
    build_exp3_table_main()

    print("\n== Building appendix_figure/figs and appendix_figure/tables ==")
    build_exp1a_appendix_sweeps()
    build_exp1b_method_comparison_outlier()
    build_exp2_selection_ratio_appendix()
    build_exp3_zoom_figure_appendix()

    print("\n== Done ==")
    print(f"  main_figure: {MAIN_FIG} | {MAIN_TBL}")
    print(f"  appendix_figure: {APP_FIG} | {APP_TBL}")


if __name__ == "__main__":
    main()
