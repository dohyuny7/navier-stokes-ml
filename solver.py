"""
solver.py — Driver for 2D Lid-Driven Cavity SIMPLE Solver

Usage:
    python solver.py                    # full suite (Re=100, 400, 1000)
    python solver.py --quick            # Re=100 only
    python solver.py --Re 1000          # single Re
    python solver.py --Re 1000 --gpu    # single Re on GPU
    python solver.py --Re 1000 --auto   # time both backends, use the faster
"""

import argparse
import os

from cases import (ALPHA_P, ALPHA_U, TOL, default_grid, fastest_backend,
                   run_case)
from post import (plot_convergence, plot_grid_study, plot_pressure,
                  plot_streamlines, plot_validation)

OUT = "./results"


def main():
    parser = argparse.ArgumentParser(description="2D Cavity — SIMPLE Solver")
    parser.add_argument('--quick', action='store_true', help='Re=100 only')
    parser.add_argument('--scheme', default='quick', choices=['upwind', 'quick'])
    parser.add_argument('--gpu', action='store_true', help='Use the GPU')
    parser.add_argument('--auto', action='store_true',
                        help='Time both backends and use the faster one')
    parser.add_argument('--Re', type=int, default=None)
    parser.add_argument('--tol', type=float, default=TOL)
    parser.add_argument('--N', type=int, default=None)
    parser.add_argument('--alpha_u', type=float, default=ALPHA_U)
    parser.add_argument('--alpha_p', type=float, default=ALPHA_P)
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)

    def solve(Re, N=None):
        N = N or args.N or default_grid(Re)
        print(f"\nRe={Re}, {N}x{N}, {args.scheme}, tol={args.tol:.0e}")
        use_gpu = fastest_backend(Re, N) if args.auto else args.gpu
        grid, history, seconds = run_case(
            Re, N, verbose=True, tol=args.tol, scheme=args.scheme,
            use_gpu=use_gpu, alpha_u=args.alpha_u, alpha_p=args.alpha_p)
        print(f"  {len(history)} iterations, {seconds:.1f} s")
        return grid, history

    if args.Re is not None:
        re_list = [args.Re]
    else:
        re_list = [100] if args.quick else [100, 400, 1000]

    for Re in re_list:
        grid, history = solve(Re)
        case = [(Re, grid)]
        plot_validation(case, f'{OUT}/validation_Re{Re}.png')
        plot_streamlines(case, f'{OUT}/streamlines_Re{Re}.png')
        plot_pressure(case, f'{OUT}/pressure_Re{Re}.png')
        plot_convergence([(f'Re = {Re}', history)], args.tol,
                         f'{OUT}/convergence_Re{Re}.png')

    if args.Re is None and not args.quick:
        grids = [solve(400, N)[0] for N in (32, 64, 128)]
        plot_grid_study(grids, 400, f'{OUT}/grid_study_Re400.png')


if __name__ == "__main__":
    main()
