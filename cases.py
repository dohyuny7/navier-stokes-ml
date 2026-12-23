"""
cases.py — Lid-driven cavity setup shared by every script

Relaxation factors, tolerance, and the one function that runs a case.
"""

import time

from grid import StaggeredGrid
from boundary import apply_velocity_bc
from simple import SIMPLESolver, HAS_GPU

# Largest of the normalized mass and momentum residuals. On 128x128 this leaves
# the velocity field within 0.2% of the fully converged one for Re <= 2000.
TOL = 1e-5
MAX_ITER = 200000

# Under-relaxation. Stable for 100 <= Re <= 2000 on grids up to 128x128.
ALPHA_U = 0.9
ALPHA_P = 0.3


def default_grid(Re):
    return 64 if Re <= 400 else 128


def make_solver(Re, N, tol=TOL, scheme='quick', use_gpu=False,
                alpha_u=ALPHA_U, alpha_p=ALPHA_P, init=None):
    """Build a cavity solver. init is an optional (u, v, p) starting state."""
    grid = StaggeredGrid(N, N)
    if init is not None:
        grid.u, grid.v, grid.p = (f.astype(float) for f in init)
    apply_velocity_bc(grid)
    return SIMPLESolver(grid, Re,
                        alpha_u=alpha_u, alpha_p=alpha_p,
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
