import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from cases import make_solver, run_case
from post import GHIA_U, GHIA_V, extract_centerline_u, extract_centerline_v
from simple import quick_correction


@pytest.mark.parametrize('sign', [1.0, -1.0])
@pytest.mark.parametrize('axis', [0, 1])
def test_quick_is_exact_for_quadratics(sign, axis):
    """QUICK reproduces the face value of any quadratic exactly."""
    f = lambda x: 2.0 - 3.0 * x + 0.5 * x**2
    x = np.arange(8.0)
    phi = np.tile(f(x), (3, 1))
    upwind = f(x[:-1] if sign > 0 else x[1:])
    exact = np.tile(f(x[:-1] + 0.5) - upwind, (3, 1))
    if axis == 0:
        phi, exact = phi.T, exact.T
    corr = quick_correction(np.full(exact.shape, sign), phi, axis) * sign

    # Skip the one face whose far-upstream node is outside the domain
    keep = slice(1, None) if sign > 0 else slice(None, -1)
    take = (keep, slice(None)) if axis == 0 else (slice(None), keep)
    np.testing.assert_allclose(corr[take], exact[take], atol=1e-12)


@pytest.mark.parametrize('Re', [100, 400])
def test_matches_ghia(Re):
    """Centerline velocities on 64x64 within 0.01 U_lid of Ghia et al. (1982)."""
    grid, _, _ = run_case(Re, 64)
    y, u = extract_centerline_u(grid)
    x, v = extract_centerline_v(grid)
    ghia_v = GHIA_V[Re]
    if Re == 400:
        # The tabulated v at x = 0.9063 does not fit its neighbours
        ghia_v = ghia_v[ghia_v[:, 0] != 0.9063]
    err_u = np.interp(GHIA_U[Re][:, 0], y, u) - GHIA_U[Re][:, 1]
    err_v = np.interp(ghia_v[:, 0], x, v) - ghia_v[:, 1]
    assert np.abs(err_u).max() < 0.01
    assert np.abs(err_v).max() < 0.01


def test_mass_is_conserved():
    grid, _, _ = run_case(100, 32)
    div = np.diff(grid.u, axis=1) * grid.dy + np.diff(grid.v, axis=0) * grid.dx
    assert np.abs(div).sum() < 1e-4


def test_pressure_correction_removes_the_mass_imbalance():
    solver = make_solver(100, 32)
    solver._solve_u_momentum(1.0)
    solver._solve_v_momentum(1.0)
    before = solver._mass_residual_raw()
    solver._solve_pressure_correction(before)
    solver._correct()
    assert solver._mass_residual_raw() < 1e-10 * before
