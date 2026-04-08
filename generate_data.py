"""
generate_data.py — Generate Training Data for ML Initialization

Runs the SIMPLE solver across a range of Re values on a fixed grid,
saves each converged pressure field as a .npy file.

Usage:
    python generate_data.py                # default sweep: Re = 50 to 2000, step 50
    python generate_data.py --step 25      # finer sweep
    python generate_data.py --max_re 3000  # extend range
"""

import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from grid import StaggeredGrid
from boundary import apply_velocity_bc
from simple import SIMPLESolver


def get_solver_params(Re):
    """URFs tuned per Re range (same as solver.py)."""
    if Re <= 400:
        return dict(alpha_u=0.7, alpha_p=0.3)
    elif Re <= 1000:
        return dict(alpha_u=0.3, alpha_p=0.1)
    else:
        return dict(alpha_u=0.2, alpha_p=0.1)


def main():
    parser = argparse.ArgumentParser(description="Generate ML training data")
    parser.add_argument('--N', type=int, default=128, help='Grid size')
    parser.add_argument('--min_re', type=int, default=50, help='Min Re')
    parser.add_argument('--max_re', type=int, default=2000, help='Max Re')
    parser.add_argument('--step', type=int, default=50, help='Re step size')
    parser.add_argument('--tol', type=float, default=5e-4, help='Convergence tol')
    parser.add_argument('--max_iter', type=int, default=60000)
    parser.add_argument('--out', type=str, default='./ml_data')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    re_values = list(range(args.min_re, args.max_re + 1, args.step))
    N = args.N

    print("="*60)
    print(f"  ML DATA GENERATION")
    print(f"  Grid: {N}x{N}, Re range: {re_values[0]}-{re_values[-1]}, "
          f"step: {args.step}")
    print(f"  Total cases: {len(re_values)}")
    print("="*60)

    metadata = []
    t_total = time.time()

    for i, Re in enumerate(re_values):
        params = get_solver_params(Re)

        print(f"\n  [{i+1}/{len(re_values)}] Re={Re} "
              f"(alpha_u={params['alpha_u']}, alpha_p={params['alpha_p']})")

        grid = StaggeredGrid(N, N, 1.0, 1.0)
        apply_velocity_bc(grid, 1.0)
        solver = SIMPLESolver(grid, Re, params['alpha_u'], params['alpha_p'],
                              args.max_iter, args.tol, scheme='quick')

        t0 = time.time()
        converged = solver.solve(U_lid=1.0, verbose=False)
        elapsed = time.time() - t0
        iters = len(solver.residual_history)
        final_res = solver.residual_history[-1] if solver.residual_history else float('nan')

        status = "OK" if converged else "FAILED"
        print(f"    {status} | {iters} iters | {elapsed:.1f}s | res={final_res:.2e}")

        if converged:
            # Save pressure field
            p_field = np.array(grid.p)
            fname = f"Re{Re:05d}.npy"
            np.save(os.path.join(args.out, fname), p_field)

            # Save velocity fields too (useful for future extensions)
            np.save(os.path.join(args.out, f"Re{Re:05d}_u.npy"), np.array(grid.u))
            np.save(os.path.join(args.out, f"Re{Re:05d}_v.npy"), np.array(grid.v))

            metadata.append(dict(Re=Re, iters=iters, time=elapsed,
                                 residual=final_res, file=fname))
        else:
            print(f"    *** SKIPPING — did not converge")

    # Save metadata
    re_list = np.array([m['Re'] for m in metadata])
    np.save(os.path.join(args.out, 're_values.npy'), re_list)

    total_time = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"  DONE — {len(metadata)}/{len(re_values)} cases converged")
    print(f"  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"  Data saved to: {args.out}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()