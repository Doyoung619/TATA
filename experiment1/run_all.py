"""One-shot orchestrator: main run + all appendix sweeps + aggregation.

Launches `synthetic_tata_experiment.py` for many configs in parallel
(subprocess pool), then calls `aggregate_sweeps.py` to build appendix figures.

Layout produced (rooted at <ROOT>/results/):
    main/                        # default config
    sweeps/A1_outlier_frac/...
    sweeps/A2_outlier_scale/...
    sweeps/A3_dimensionality/...
    sweeps/A4a_initial_size/...
    sweeps/A4b_batch_size/...
    sweeps/A5_ridge/...
    sweeps/B2_sigma_T_samples/...
    sweeps/B3_sigma_T_mis/...
    appendix_figs/               # aggregated sweep summaries
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple


ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "synthetic_tata_experiment.py"
AGG = ROOT / "aggregate_sweeps.py"
RESULTS = ROOT / "results"

DEFAULT_PYTHON = "/home/compu/miniforge3/envs/doyoung_env/bin/python"


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def build_jobs() -> List[Tuple[str, List[str], Path]]:
    """Returns list of (job_name, extra_cli_args, outdir)."""
    jobs: List[Tuple[str, List[str], Path]] = []

    # --- Main (default config) ---
    jobs.append((
        "main",
        ["--rounds", "20"],
        RESULTS / "main",
    ))

    # --- A1: outlier_frac sweep ---
    for frac in [0.0, 0.05, 0.10, 0.25, 0.40, 0.60]:
        jobs.append((
            f"A1_frac_{frac:.2f}",
            ["--outlier-frac", str(frac), "--rounds", "20"],
            RESULTS / "sweeps" / "A1_outlier_frac" / f"frac_{frac:.2f}",
        ))

    # --- A2: outlier_scale sweep ---
    for scale in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
        jobs.append((
            f"A2_scale_{scale}",
            ["--outlier-scale", str(scale), "--rounds", "20"],
            RESULTS / "sweeps" / "A2_outlier_scale" / f"scale_{scale:05.2f}",
        ))

    # --- A3: dimensionality sweep ---
    for d, td, od in [(10, 4, 4), (30, 10, 10), (60, 20, 20), (100, 30, 30)]:
        jobs.append((
            f"A3_d_{d}",
            ["--d", str(d), "--target-dim", str(td), "--outlier-dim", str(od),
             "--rounds", "20"],
            RESULTS / "sweeps" / "A3_dimensionality" / f"d_{d:03d}",
        ))

    # --- A4a: initial_size sweep (batch=50) ---
    for init in [20, 50, 100, 200, 500]:
        jobs.append((
            f"A4a_init_{init}",
            ["--initial-size", str(init), "--batch-size", "50",
             "--rounds", "20"],
            RESULTS / "sweeps" / "A4a_initial_size" / f"init_{init:03d}",
        ))

    # --- A4b: batch_size sweep (initial=100) ---
    for batch in [25, 50, 100]:
        n_rounds = _ceil_div(1000, batch)
        jobs.append((
            f"A4b_batch_{batch}",
            ["--initial-size", "100", "--batch-size", str(batch),
             "--rounds", str(n_rounds)],
            RESULTS / "sweeps" / "A4b_batch_size" / f"batch_{batch:03d}",
        ))

    # --- A5: ridge sweep ---
    for ridge in [0.1, 0.3, 1.0, 3.0, 10.0]:
        jobs.append((
            f"A5_ridge_{ridge}",
            ["--ridge", str(ridge), "--rounds", "20"],
            RESULTS / "sweeps" / "A5_ridge" / f"ridge_{ridge:06.2f}",
        ))

    # --- B2: Sigma_T sample size ---
    for nT in [50, 200, 1000, 5000]:
        jobs.append((
            f"B2_nT_{nT}",
            ["--n-target-unlabeled", str(nT), "--rounds", "20"],
            RESULTS / "sweeps" / "B2_sigma_T_samples" / f"nT_{nT:05d}",
        ))

    # --- B3: Sigma_T misspecification ---
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        jobs.append((
            f"B3_alpha_{alpha:.2f}",
            ["--sigma-misspec-alpha", str(alpha), "--rounds", "20"],
            RESULTS / "sweeps" / "B3_sigma_T_mis" / f"alpha_{alpha:.2f}",
        ))

    return jobs


def run_one(python_bin: str, job_name: str, extra: List[str], outdir: Path,
            seeds_per_config: int) -> Tuple[str, int, float]:
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        python_bin, str(SCRIPT),
        "--ece-bins", "10",
        "--x-acquired-max", "1000",
        "--n-jobs", str(seeds_per_config),
        "--quiet",
        "--outdir", str(outdir),
        *extra,
    ]
    env = os.environ.copy()
    env.setdefault("PYTHONNOUSERSITE", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")

    log = outdir / "run.log"
    t0 = time.time()
    with open(log, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n\n")
        f.flush()
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return job_name, proc.returncode, time.time() - t0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=DEFAULT_PYTHON,
                        help="Python interpreter for child processes.")
    parser.add_argument("--parallel", type=int, default=8,
                        help="How many configs run concurrently.")
    parser.add_argument("--seeds-per-config", type=int, default=5,
                        help="joblib n_jobs inside each child (seed-level parallelism).")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip configs that already have final_table.csv.")
    parser.add_argument("--only", type=str, default=None,
                        help="Comma-separated regex(es); only run matching job names.")
    parser.add_argument("--no-aggregate", action="store_true",
                        help="Skip aggregate_sweeps.py at the end.")
    args = parser.parse_args()

    jobs = build_jobs()

    if args.only:
        pats = [p.strip() for p in args.only.split(",") if p.strip()]
        regexes = [re.compile(p) for p in pats]
        jobs = [j for j in jobs if any(rx.search(j[0]) for rx in regexes)]

    if args.skip_existing:
        kept = []
        for j in jobs:
            name, _, outdir = j
            if (outdir / "final_table.csv").exists():
                print(f"[skip] {name} already has final_table.csv")
                continue
            kept.append(j)
        jobs = kept

    if not jobs:
        print("No jobs to run.")
        return 0

    print(f"Total configs: {len(jobs)}")
    print(f"Concurrent configs: {args.parallel}")
    print(f"Seeds per config:   {args.seeds_per_config}")
    print(f"Python:             {args.python}")
    print()

    t0 = time.time()
    completed = 0
    failed: List[str] = []
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futures = {
            ex.submit(run_one, args.python, name, extra, outdir, args.seeds_per_config): name
            for name, extra, outdir in jobs
        }
        for fut in as_completed(futures):
            name, code, dt = fut.result()
            completed += 1
            elapsed = time.time() - t0
            status = "OK " if code == 0 else f"FAIL({code})"
            print(f"[{elapsed:7.1f}s] ({completed}/{len(jobs)}) {status:>9s}  {name}  ({dt:.0f}s)",
                  flush=True)
            if code != 0:
                failed.append(name)

    total = time.time() - t0
    print(f"\nAll configs done in {total:.0f}s.")
    if failed:
        print(f"Failures: {failed}")
        print("Check run.log in each failed outdir.")

    if not args.no_aggregate:
        print("\nAggregating sweep figures...")
        env = os.environ.copy()
        env.setdefault("PYTHONNOUSERSITE", "1")
        agg_proc = subprocess.run([args.python, str(AGG)], env=env)
        if agg_proc.returncode != 0:
            print(f"Aggregation FAILED (code {agg_proc.returncode})")
            return 1

    print(f"\nResults at: {RESULTS}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
