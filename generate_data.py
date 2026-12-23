"""
generate_data.py — Generate training data for the ML initialization

Solves the cavity across a range of Re from a cold start and saves each
converged (u, v, p) state. Finished cases are skipped, so an interrupted run
can be restarted.

Usage:
    python generate_data.py                # Re = 50 to 2000, step 25
    python generate_data.py --workers 8    # 8 cases at a time
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# One BLAS thread per case: the parallelism is across cases
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

from cases import run_case

# Tighter than the solver default, so the training targets carry less
# iteration error than the tolerance the benchmark converges to.
DATA_TOL = 1e-6


def state_path(folder, Re):
    return os.path.join(folder, f"Re{Re:05d}.npz")


def generate(Re, N, tol, folder):
    grid, history, seconds = run_case(Re, N, tol=tol)
    np.savez(state_path(folder, Re), u=grid.u, v=grid.v, p=grid.p)
    return Re, len(history), seconds


def main():
    parser = argparse.ArgumentParser(description="Generate ML training data")
    parser.add_argument('--N', type=int, default=128, help='Grid size')
    parser.add_argument('--min_re', type=int, default=50)
    parser.add_argument('--max_re', type=int, default=2000)
    parser.add_argument('--step', type=int, default=25)
    parser.add_argument('--tol', type=float, default=DATA_TOL)
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--out', default='./ml_data')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    all_re = range(args.min_re, args.max_re + 1, args.step)
    todo = [Re for Re in all_re if not os.path.exists(state_path(args.out, Re))]
    print(f"{len(todo)} of {len(all_re)} cases to run, {args.N}x{args.N}, "
          f"tol {args.tol:.0e}, {args.workers} workers")

    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        # Slowest (highest Re) first, so the workers finish together
        jobs = [pool.submit(generate, Re, args.N, args.tol, args.out)
                for Re in reversed(todo)]
        for i, job in enumerate(as_completed(jobs), 1):
            Re, iters, seconds = job.result()
            print(f"  [{i}/{len(todo)}] Re={Re}: {iters} iterations, "
                  f"{seconds:.0f} s", flush=True)
    print(f"Done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
