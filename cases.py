"""
cases.py — Lid-driven cavity setup shared by every script

Relaxation factors, tolerance, and the one function that runs a case.
"""

import time

from grid import StaggeredGrid
from boundary import apply_velocity_bc
from simple import SIMPLESolver, HAS_GPU

# Normalized mass residual. Looser values stop while the flow is still
# developing. On 128x128, 5e-4 leaves the velocity field 12-13% (Re=400) and
# 5-6% (Re=1000) from the 1e-6 solution; 1e-5 leaves 0.2% and 0.3%.
TOL = 1e-5
MAX_ITER = 200000


def relaxation(Re):
    """(alpha_u, alpha_p), tuned so the Jacobi momentum updates stay stable.

    Checked on 128x128 up to Re=2000. At Re=2000, (0.2, 0.1) oscillates
    instead of converging.
    """
    if Re <= 400:
        return 0.7, 0.3
    if Re <= 1000:
        return 0.3, 0.1
    if Re <= 1500:
        return 0.2, 0.1
    return 0.15, 0.08


def default_grid(Re):
    return 64 if Re <= 400 else 128


def make_solver(Re, N, tol=TOL, scheme='quick', use_gpu=False,
                alpha_u=None, alpha_p=None, init=None):
    """Build a cavity solver. init is an optional (u, v, p) starting state."""
    au, ap = relaxation(Re)
    grid = StaggeredGrid(N, N)
    if init is not None:
        grid.u, grid.v, grid.p = (f.astype(float) for f in init)
    apply_velocity_bc(grid)
    return SIMPLESolver(grid, Re,
                        alpha_u=au if alpha_u is None else alpha_u,
                        alpha_p=ap if alpha_p is None else alpha_p,
                        max_iter=MAX_ITER, tol=tol,
                        scheme=scheme, use_gpu=use_gpu)


def run_case(Re, N, verbose=False, **kwargs):
    """Solve one case. Returns (grid, residual_history, seconds).

    Raises if the solver does not converge, so an unconverged field can never
    end up in the training data or in a figure.
    """
    solver = make_solver(Re, N, **kwargs)
    t0 = time.perf_counter()
    converged = solver.solve(verbose=verbose)
    seconds = time.perf_counter() - t0
    if not converged:
        raise RuntimeError(f"Re={Re}, {N}x{N} did not converge "
                           f"(residual {solver.residual_history[-1]:.2e})")
    return solver.grid, solver.residual_history, seconds


def time_per_iteration(Re, N, use_gpu, warmup=5, n=20):
    """Mean wall time of one full SIMPLE iteration, in seconds."""
    solver = make_solver(Re, N, use_gpu=use_gpu)
    for _ in range(warmup):
        solver.step()
    t0 = time.perf_counter()
    for _ in range(n):
        solver.step()          # returns a Python float, so the GPU is synced
    return (time.perf_counter() - t0) / n


def fastest_backend(Re, N):
    """Time both backends briefly; True if the GPU is faster."""
    if not HAS_GPU:
        print("  CuPy not found, using the CPU.")
        return False
    cpu, gpu = (time_per_iteration(Re, N, g) for g in (False, True))
    print(f"  CPU {cpu*1e3:.1f} ms/iter, GPU {gpu*1e3:.1f} ms/iter")
    return gpu < cpu
