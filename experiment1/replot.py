"""Replot all figures from existing summary.csv files (no re-running of experiments).

Use this after editing METHOD_STYLE labels (or panel layout) to refresh every
per-config figure under results/ without recomputing the active-learning runs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Reuse the canonical plotter from the main script
from synthetic_tata_experiment import plot_results


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def _replot_one(config_dir: Path,
                ece_bins: int = 10,
                x_acquired_max: int = 1000) -> bool:
    summary_csv = config_dir / "summary.csv"
    if not summary_csv.exists():
        return False
    summary = pd.read_csv(summary_csv)
    plot_results(summary, config_dir,
                 ece_bins=ece_bins,
                 x_acquired_max=x_acquired_max,
                 save_per_panel=True)
    return True


def main() -> int:
    # main run + every sweep config
    config_dirs = [RESULTS / "main"]
    sweeps_root = RESULTS / "sweeps"
    if sweeps_root.exists():
        for sweep in sorted(sweeps_root.iterdir()):
            if not sweep.is_dir():
                continue
            for cfg in sorted(sweep.iterdir()):
                if cfg.is_dir():
                    config_dirs.append(cfg)

    if not config_dirs:
        print("No config directories found.")
        return 1

    ok, missed = 0, 0
    for d in config_dirs:
        if _replot_one(d):
            ok += 1
            print(f"  [ok ] {d.relative_to(RESULTS)}")
        else:
            missed += 1
            print(f"  [skip] {d.relative_to(RESULTS)}  (no summary.csv)")

    print(f"\nReplotted: {ok}   Skipped: {missed}   Total: {len(config_dirs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
