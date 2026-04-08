"""
benchmark_ml.py — Benchmark ML-Accelerated Initialization

Compares solver convergence with two strategies:
  1. Cold start (u=0, v=0, p=0)
  2. ML warm start (u, v, p from neural network prediction)

Usage:
    python benchmark_ml.py --Re 750
    python benchmark_ml.py --sweep
"""

import argparse
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

from grid import StaggeredGrid
from boundary import apply_velocity_bc
from simple import SIMPLESolver
from ml_init import load_model, predict_state


def get_solver_params(Re):
    if Re <= 400:
        return dict(N=128, alpha_u=0.7, alpha_p=0.3, max_iter=30000)
    elif Re <= 1000:
        return dict(N=128, alpha_u=0.3, alpha_p=0.1, max_iter=50000)
    else:
        return dict(N=128, alpha_u=0.2, alpha_p=0.1, max_iter=60000)


def run_with_init(Re, u_init=None, v_init=None, p_init=None, label=""):
    """Run solver with optional full-state initialization."""
    params = get_solver_params(Re)
    N = params['N']

    grid = StaggeredGrid(N, N, 1.0, 1.0)
    apply_velocity_bc(grid, 1.0)

    # Apply ML-predicted initial fields
    if u_init is not None:
        grid.u = u_init.copy()
    if v_init is not None:
        grid.v = v_init.copy()
    if p_init is not None:
        grid.p = p_init.copy()

    # Re-apply BCs after setting initial fields (ensure walls are correct)
    apply_velocity_bc(grid, 1.0)

    solver = SIMPLESolver(grid, Re, params['alpha_u'], params['alpha_p'],
                          params['max_iter'], tol=5e-4, scheme='quick')

    t0 = time.time()
    converged = solver.solve(U_lid=1.0, verbose=False)
    elapsed = time.time() - t0

    iters = len(solver.residual_history)
    final_res = solver.residual_history[-1] if solver.residual_history else float('nan')

    print(f"    {label:<15} | {iters:5d} iters | {elapsed:6.1f}s | "
          f"res={final_res:.2e} | {'OK' if converged else 'FAIL'}")

    return solver, elapsed


def benchmark_single(Re, model, out_dir):
    """Compare cold vs ML init for one Re."""
    print(f"\n  Re = {Re}")

    # Cold start
    s_cold, t_cold = run_with_init(Re, label="Cold (zeros)")

    # ML init — predict full state
    u_pred, v_pred, p_pred = predict_state(model, Re)
    s_ml, t_ml = run_with_init(Re, u_init=u_pred, v_init=v_pred,
                                p_init=p_pred, label="ML init (u,v,p)")

    iters_cold = len(s_cold.residual_history)
    iters_ml = len(s_ml.residual_history)
    speedup_iters = iters_cold / max(iters_ml, 1)
    speedup_time = t_cold / max(t_ml, 0.01)

    print(f"    Speedup: {speedup_iters:.1f}x iterations, {speedup_time:.1f}x wall time")

    return dict(
        Re=Re,
        cold_history=s_cold.residual_history,
        ml_history=s_ml.residual_history,
        cold_iters=iters_cold, ml_iters=iters_ml,
        cold_time=t_cold, ml_time=t_ml,
        speedup_iters=speedup_iters, speedup_time=speedup_time,
    )


def plot_convergence_comparison(results, out_dir):
    """Convergence curves: cold vs ML for each Re."""
    n = len(results)
    if n == 1:
        fig, ax = plt.subplots(figsize=(9, 5))
        axes = [ax]
    else:
        cols = min(n, 3)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4.5*rows))
        axes = np.array(axes).ravel()

    for i, r in enumerate(results):
        ax = axes[i]
        ax.semilogy(r['cold_history'], color='#607D8B', lw=1.2,
                     label=f"Cold start ({r['cold_iters']} iters)")
        ax.semilogy(r['ml_history'], color='#E91E63', lw=1.2,
                     label=f"ML init ({r['ml_iters']} iters)")
        ax.axhline(5e-4, color='#999', ls='--', lw=0.8, label='Tolerance')
        ax.set_xlabel('Iteration'); ax.set_ylabel('Mass Residual')
        ax.set_title(f"Re={r['Re']} — {r['speedup_iters']:.1f}x speedup")
        ax.legend(fontsize=8)
        ax.grid(True, which='both', alpha=0.2)

    for j in range(len(results), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('ML-Accelerated Initialization — Convergence Comparison',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/ml_convergence_comparison.png'
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved: {path}")


def plot_speedup_sweep(results, out_dir):
    """Bar chart of speedup across Re values."""
    if len(results) < 3:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    re_vals = [r['Re'] for r in results]
    iter_speedups = [r['speedup_iters'] for r in results]
    time_speedups = [r['speedup_time'] for r in results]

    x = np.arange(len(re_vals))
    ax1.bar(x, iter_speedups, color='#E91E63', width=0.6,
            edgecolor='black', linewidth=0.5)
    ax1.set_xticks(x); ax1.set_xticklabels([f'{r}' for r in re_vals])
    ax1.set_xlabel('Re'); ax1.set_ylabel('Iteration Speedup (×)')
    ax1.set_title('Iteration Count Reduction')
    ax1.axhline(1.0, color='#999', ls='--', lw=0.8)

    ax2.bar(x, time_speedups, color='#4CAF50', width=0.6,
            edgecolor='black', linewidth=0.5)
    ax2.set_xticks(x); ax2.set_xticklabels([f'{r}' for r in re_vals])
    ax2.set_xlabel('Re'); ax2.set_ylabel('Wall Time Speedup (×)')
    ax2.set_title('Wall Clock Speedup')
    ax2.axhline(1.0, color='#999', ls='--', lw=0.8)

    fig.suptitle('ML Initialization — Speedup Across Reynolds Numbers',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/ml_speedup_sweep.png'
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark ML Initialization")
    parser.add_argument('--Re', type=float, nargs='+', default=[750],
                        help='Re values to test')
    parser.add_argument('--sweep', action='store_true',
                        help='Test Re=100,250,500,750,1000,1250,1500,1800')
    parser.add_argument('--model', type=str, default='./ml_model.pt')
    parser.add_argument('--out', type=str, default='./results')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    if args.sweep:
        re_list = [100, 250, 500, 750, 1000, 1250, 1500, 1800]
    else:
        re_list = [int(r) for r in args.Re]

    print("="*60)
    print("  ML INITIALIZATION BENCHMARK")
    print(f"  Test Re values: {re_list}")
    print("="*60)

    model = load_model(args.model)
    print(f"  Model loaded from {args.model}")

    results = []
    for Re in re_list:
        r = benchmark_single(Re, model, args.out)
        results.append(r)

    print(f"\n{'='*60}")
    print(f"  {'Re':>6} | {'Cold iters':>10} | {'ML iters':>10} | "
          f"{'Iter ×':>7} | {'Time ×':>7}")
    print(f"  {'-'*55}")
    for r in results:
        print(f"  {r['Re']:>6} | {r['cold_iters']:>10} | {r['ml_iters']:>10} | "
              f"{r['speedup_iters']:>7.1f} | {r['speedup_time']:>7.1f}")
    print(f"{'='*60}")

    plot_convergence_comparison(results, args.out)
    plot_speedup_sweep(results, args.out)


if __name__ == "__main__":
    main()