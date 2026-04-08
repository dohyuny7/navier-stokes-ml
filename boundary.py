"""
boundary.py — Lid-Driven Cavity Boundary Conditions

Top wall:  u = U_lid (moving lid), v = 0
All others: u = 0, v = 0 (no-slip)

The lid velocity enters the u-momentum equation via wall ghost cells,
not by setting u directly at the top row (u-nodes are at cell centers
in y, not on the wall itself).
"""

import numpy as np
from grid import StaggeredGrid


def apply_velocity_bc(grid: StaggeredGrid, U_lid: float = 1.0):
    """Set velocity BCs on wall faces."""
    grid.u[:, 0]       = 0.0   # left wall
    grid.u[:, grid.Nx] = 0.0   # right wall
    grid.v[0, :]       = 0.0   # bottom wall
    grid.v[grid.Ny, :] = 0.0   # top wall