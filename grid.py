"""
grid.py — Staggered MAC Grid for 2D Incompressible Navier-Stokes

Layout (Nx=4 example):
    u lives on vertical cell faces:   (Ny, Nx+1)
    v lives on horizontal cell faces:  (Ny+1, Nx)
    p lives at cell centers:           (Ny, Nx)

Indexing convention: array[j, i] where j = row (y), i = column (x).
"""

import numpy as np


class StaggeredGrid:

    def __init__(self, Nx: int, Ny: int, Lx: float = 1.0, Ly: float = 1.0):
        self.Nx, self.Ny = Nx, Ny
        self.Lx, self.Ly = Lx, Ly
        self.dx = Lx / Nx
        self.dy = Ly / Ny

        # Cell center coordinates (pressure nodes)
        self.xc = np.linspace(self.dx / 2, Lx - self.dx / 2, Nx)
        self.yc = np.linspace(self.dy / 2, Ly - self.dy / 2, Ny)

        # Fields
        self.u  = np.zeros((Ny, Nx + 1))
        self.v  = np.zeros((Ny + 1, Nx))
        self.p  = np.zeros((Ny, Nx))
        self.pp = np.zeros((Ny, Nx))

    def cell_center_velocity(self):
        """Interpolate staggered u,v to cell centers for post-processing."""
        uc = 0.5 * (self.u[:, :-1] + self.u[:, 1:])
        vc = 0.5 * (self.v[:-1, :] + self.v[1:, :])
        return uc, vc

    def info(self):
        return f"StaggeredGrid {self.Nx}x{self.Ny}, dx={self.dx:.6f}, dy={self.dy:.6f}"
