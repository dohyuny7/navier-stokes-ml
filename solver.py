"""
solver.py — Driver for 2D Lid-Driven Cavity SIMPLE Solver

Usage:
    python solver.py                    # full suite (Re=100, 400, 1000)
    python solver.py --quick            # Re=100 only
    python solver.py --Re 1000          # single Re
    python solver.py --Re 1000 --gpu    # single Re on GPU
    python solver.py --Re 1000 --auto   # auto-select CPU/GPU
"""

import argparse
import time
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from grid import StaggeredGrid
from boundary import apply_velocity_bc
from simple import SIMPLESolver
from post import (plot_validation, plot_flowfield,
                  plot_convergence, plot_grid_independence)


def get_defaults(Re):
    """Empirically tuned parameters for each Re range."""
    if Re <= 400:
        return dict(N=64,  alpha_u=0.7, alpha_p=0.3, max_iter=30000)
    elif Re <= 1000:
        return dict(N=128, alpha_u=0.3, alpha_p=0.1, max_iter=50000)
    elif Re <= 3200:
        return dict(N=256, alpha_u=0.2, alpha_p=0.1, max_iter=100000)
    else:
        return dict(N=256, alpha_u=0.15, alpha_p=0.08, max_iter=150000)


def run_case(Re, N, alpha_u, alpha_p, max_iter, tol,
             scheme, use_gpu, auto_profile):
    """Run a single cavity case."""
    print(f"\n{'='*60}")
    print(f"  Re={Re}, {N}x{N}, {scheme.upper()}, GPU={use_gpu}")
    print(f"  alpha_u={alpha_u}, alpha_p={alpha_p}, tol={tol:.0e}")
    print(f"{'='*60}")

    grid = StaggeredGrid(N, N, 1.0, 1.0)
    print(f"  {grid.info()}")

    apply_velocity_bc(grid, 1.0)
    solver = SIMPLESolver(grid, Re, alpha_u, alpha_p, max_iter, tol,
                          scheme=scheme, use_gpu=use_gpu)

    t0 = time.time()
    solver.solve(U_lid=1.0, verbose=True, auto_profile=auto_profile)
    elapsed = time.time() - t0

    print(f"  Wall time: {elapsed:.1f} s")
    print(f"  Iterations: {len(solver.residual_history)}")
    print(f"  Final residual: {solver.residual_history[-1]:.3e}")
    return grid, solver, elapsed


def main():
    parser = argparse.ArgumentParser(description="2D Cavity — SIMPLE Solver")
    parser.add_argument('--quick', action='store_true', help='Re=100 only')
    parser.add_argument('--scheme', default='quick', choices=['upwind', 'quick'])
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--auto', action='store_true', help='Auto CPU/GPU')
    parser.add_argument('--Re', type=int, default=None)
    parser.add_argument('--tol', type=float, default=5e-4)
    parser.add_argument('--N', type=int, default=None)
    parser.add_argument('--alpha_u', type=float, default=None)
    parser.add_argument('--alpha_p', type=float, default=None)
    args = parser.parse_args()

    out = "./results"
    os.makedirs(out, exist_ok=True)

    print("\n" + "="*60)
    print("  2D LID-DRIVEN CAVITY — SIMPLE SOLVER")
    print(f"  Scheme: {args.scheme.upper()}")
    print(f"  Backend: {'AUTO' if args.auto else ('GPU' if args.gpu else 'CPU')}")
    print("="*60)

    def build(Re):
        d = get_defaults(Re)
        return dict(
            Re=Re,
            N=args.N or d['N'],
            alpha_u=args.alpha_u if args.alpha_u is not None else d['alpha_u'],
            alpha_p=args.alpha_p if args.alpha_p is not None else d['alpha_p'],
            max_iter=d['max_iter'],
            tol=args.tol,
            scheme=args.scheme,
            use_gpu=args.gpu,
            auto_profile=args.auto,
        )

    # Single Re
    if args.Re is not None:
        p = build(args.Re)
        g, s, _ = run_case(**p)
        plot_validation(g, args.Re, out)
        plot_flowfield(g, args.Re, out)
        plot_convergence(s.residual_history, args.Re, p['N'], out)
        return

    # Full suite
    for Re in [100, 400]:
        p = build(Re)
        g, s, _ = run_case(**p)
        plot_validation(g, Re, out)
        plot_flowfield(g, Re, out)
        plot_convergence(s.residual_history, Re, p['N'], out)
        if args.quick and Re == 100:
            return

    p = build(1000)
    g1000, s1000, _ = run_case(**p)
    plot_validation(g1000, 1000, out)
    plot_flowfield(g1000, 1000, out)
    plot_convergence(s1000.residual_history, 1000, p['N'], out)

    # Grid independence (Re=400)
    gi = []
    for N in [32, 64, 128]:
        g, s, _ = run_case(Re=400, N=N, alpha_u=0.7, alpha_p=0.3,
                           max_iter=30000, tol=args.tol, scheme=args.scheme,
                           use_gpu=args.gpu, auto_profile=args.auto)
        gi.append((g, f'{N}×{N}'))
    plot_grid_independence(gi, 400, out)


if __name__ == "__main__":
    main()