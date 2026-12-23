"""
benchmark_gpu.py — Time per SIMPLE iteration, NumPy vs CuPy

Writes figures/data/gpu_timing.json, which generate_final_figures.py plots.
The two backends solve the pressure correction differently: the CPU reuses a
sparse LU factorization, the GPU runs conjugate gradients capped at 100
iterations. mass_left records the fraction of the mass imbalance that remains
after one correction, so the timings can be read with that in mind.

Usage:
    python benchmark_gpu.py
"""

import argparse
import json
import os
import time

import numpy as np

from cases import make_solver
from simple import HAS_GPU

OUT = './figures/data/gpu_timing.json'
SIZES = [32, 64, 128, 256, 384, 512]


def benchmark(N, use_gpu, warmup=50, repeats=5, n=50):
    """Return per-iteration times in ms (one per repeat) and mass_left.

    Each repeat is 50 iterations, so it includes exactly one refactorization
    of the CPU pressure matrix.
    """
    solver = make_solver(400, N, use_gpu=use_gpu)
    for _ in range(warmup):
        solver.step()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(n):
            solver.step()        # returns a Python float: GPU is synced
        times.append((time.perf_counter() - t0) / n * 1e3)
    solver._solve_u_momentum(1.0)
    solver._solve_v_momentum(1.0)
    before = solver._mass_residual_raw()
    solver._solve_pressure_correction(before)
    solver._correct()
    return times, solver._mass_residual_raw() / before


def main():
    parser = argparse.ArgumentParser(description="CPU vs GPU timing")
    parser.add_argument('--sizes', type=int, nargs='+', default=SIZES)
    parser.add_argument('--cpu_name', default='CPU')
    parser.add_argument('--gpu_name', default='GPU')
    parser.add_argument('--out', default=OUT)
    args = parser.parse_args()
    if not HAS_GPU:
        raise SystemExit("CuPy is required for this benchmark.")

    results = dict(cpu_name=args.cpu_name, gpu_name=args.gpu_name, cases=[])
    for N in args.sizes:
        cpu, cpu_left = benchmark(N, False)
        gpu, gpu_left = benchmark(N, True)
        results['cases'].append(dict(N=N, cpu_ms=cpu, gpu_ms=gpu,
                                     cpu_mass_left=cpu_left,
                                     gpu_mass_left=gpu_left))
        print(f"  {N:4d}²: CPU {np.mean(cpu):8.2f} ms (mass left {cpu_left:.1e}) | "
              f"GPU {np.mean(gpu):8.2f} ms (mass left {gpu_left:.1e})", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=1)
    print(f"  Saved: {args.out}")


if __name__ == "__main__":
    main()
