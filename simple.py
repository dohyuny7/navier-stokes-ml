"""
simple.py — Vectorized SIMPLE Algorithm for 2D Incompressible Navier-Stokes

Uniform staggered grid. Scalar dx, dy throughout.

Convection schemes:
    'upwind' — first-order upwind (stable, diffusive)
    'quick'  — QUICK via deferred correction (third-order, sharp)

GPU backend: optional CuPy acceleration with auto-profiling.
"""

import numpy as np
import time
from scipy import sparse
from scipy.sparse.linalg import spsolve, splu
from grid import StaggeredGrid
from boundary import apply_velocity_bc

try:
    import cupy as cp
    import cupyx.scipy.sparse as cusp
    import cupyx.scipy.sparse.linalg as cusplin
    HAS_GPU = True
except ImportError:
    HAS_GPU = False


class SIMPLESolver:

    def __init__(self, grid: StaggeredGrid, Re: float,
                 alpha_u: float = 0.7, alpha_p: float = 0.3,
                 max_iter: int = 10000, tol: float = 1e-6,
                 scheme: str = 'quick', use_gpu: bool = False):
        self.grid = grid
        self.Re = Re
        self.nu = 1.0 / Re
        self.alpha_u = alpha_u
        self.alpha_p = alpha_p
        self.max_iter = max_iter
        self.tol = tol
        self.scheme = scheme.lower()

        self.use_gpu = use_gpu and HAS_GPU
        if use_gpu and not HAS_GPU:
            print("  *** WARNING: CuPy not found. Falling back to CPU.")

        self.xp = cp if self.use_gpu else np

        grid.u = self.xp.array(grid.u)
        grid.v = self.xp.array(grid.v)
        grid.p = self.xp.array(grid.p)
        grid.pp = self.xp.array(grid.pp)

        self.d_u = self.xp.zeros_like(grid.u)
        self.d_v = self.xp.zeros_like(grid.v)
        self.residual_history = []

        self._init_matrix_structure()

    # ------------------------------------------------------------------
    # Main solve loop
    # ------------------------------------------------------------------
    def solve(self, U_lid: float = 1.0, verbose: bool = True,
              auto_profile: bool = False):
        grid = self.grid

        if auto_profile:
            self._profile_and_select(U_lid)

        ref_flux = abs(U_lid) * grid.Ly
        if ref_flux < 1e-30:
            ref_flux = 1.0

        def pull_to_cpu():
            if self.use_gpu:
                grid.u = cp.asnumpy(grid.u)
                grid.v = cp.asnumpy(grid.v)
                grid.p = cp.asnumpy(grid.p)
                grid.pp = cp.asnumpy(grid.pp)

        for it in range(1, self.max_iter + 1):
            self._solve_u_momentum(U_lid)
            self._solve_v_momentum(U_lid)
            apply_velocity_bc(grid, U_lid)

            raw_res = self._mass_residual_raw()
            res = raw_res / ref_flux

            self._solve_pressure_correction(raw_res)
            self._correct()
            apply_velocity_bc(grid, U_lid)
            self.residual_history.append(res)

            if verbose and (it % 200 == 0 or it <= 5):
                print(f"  Iter {it:5d} | Mass residual: {res:.3e}")

            if np.isnan(res):
                print(f"  *** DIVERGED at iteration {it}")
                pull_to_cpu()
                return False

            if res < self.tol and it >= 10:
                if verbose:
                    print(f"  *** Converged at iteration {it}, "
                          f"residual = {res:.3e}")
                pull_to_cpu()
                return True

        if verbose:
            print(f"  *** NOT converged after {self.max_iter} iters, "
                  f"residual = {self.residual_history[-1]:.3e}")
        pull_to_cpu()
        return False

    # ------------------------------------------------------------------
    # U-momentum
    # ------------------------------------------------------------------
    def _solve_u_momentum(self, U_lid: float):
        g = self.grid
        Nx, Ny = g.Nx, g.Ny
        dx, dy = g.dx, g.dy
        nu = self.nu
        xp = self.xp
        u, v, p = g.u, g.v, g.p

        De = Dw = nu * dy / dx
        Dn = Ds = nu * dx / dy

        # Face velocities
        ue = 0.5 * (u[:, 1:Nx] + u[:, 2:Nx+1])
        uw = 0.5 * (u[:, 0:Nx-1] + u[:, 1:Nx])
        vn = 0.5 * (v[1:Ny+1, 0:Nx-1] + v[1:Ny+1, 1:Nx])
        vs = 0.5 * (v[0:Ny, 0:Nx-1] + v[0:Ny, 1:Nx])

        Fe = ue * dy;  Fw = uw * dy
        Fn = vn * dx;  Fs = vs * dx

        # Upwind coefficients
        aE = De + xp.maximum(-Fe, 0.0)
        aW = Dw + xp.maximum( Fw, 0.0)
        aN = Dn + xp.maximum(-Fn, 0.0)
        aS = Ds + xp.maximum( Fs, 0.0)

        Sp = (p[:, 0:Nx-1] - p[:, 1:Nx]) * dy

        aP = xp.zeros((Ny, Nx-1))
        rhs = Sp.copy()

        # East/West neighbors
        rhs += aE * u[:, 2:Nx+1];  aP += aE
        rhs += aW * u[:, 0:Nx-1];  aP += aW

        # North interior
        if Ny > 1:
            rhs[:-1, :] += aN[:-1, :] * u[1:Ny, 1:Nx]
            aP[:-1, :] += aN[:-1, :]
        # North wall (lid)
        rhs[-1, :] += 2.0 * aN[-1, :] * U_lid
        aP[-1, :] += 2.0 * aN[-1, :]

        # South interior
        if Ny > 1:
            rhs[1:, :] += aS[1:, :] * u[0:Ny-1, 1:Nx]
            aP[1:, :] += aS[1:, :]
        # South wall (u=0)
        aP[0, :] += 2.0 * aS[0, :]

        # QUICK deferred correction
        if self.scheme == 'quick':
            phi_P = u[:, 1:Nx]
            phi_E = u[:, 2:Nx+1]
            phi_W = u[:, 0:Nx-1]

            # East face
            phi_EE = xp.zeros_like(phi_P)
            have_EE = xp.ones_like(Fe, dtype=bool)
            if Nx >= 3:
                phi_EE[:, :-1] = u[:, 3:Nx+1]
            have_EE[:, -1] = False
            ce_neg = xp.where(have_EE,
                              3/8*(phi_P - phi_E) - 1/8*(phi_E - phi_EE),
                              0.5*(phi_P - phi_E))

            # West face
            phi_WW = xp.zeros_like(phi_P)
            have_WW = xp.ones_like(Fw, dtype=bool)
            if Nx >= 3:
                phi_WW[:, 1:] = u[:, 0:Nx-2]
            have_WW[:, 0] = False
            cw_pos = xp.where(have_WW,
                              3/8*(phi_P - phi_W) - 1/8*(phi_W - phi_WW),
                              0.5*(phi_P - phi_W))

            Sq = -(xp.where(Fe >= 0,
                            Fe * (3/8*(phi_E - phi_P) - 1/8*(phi_P - phi_W)),
                            Fe * ce_neg))
            Sq += (xp.where(Fw >= 0,
                            Fw * cw_pos,
                            Fw * (3/8*(phi_W - phi_P) - 1/8*(phi_P - phi_E))))
            rhs += Sq

        aP = xp.maximum(aP, 1e-30)
        aP_ur = aP / self.alpha_u
        rhs += (1.0 - self.alpha_u) * aP_ur * u[:, 1:Nx]
        g.u[:, 1:Nx] = rhs / aP_ur
        self.d_u[:, 1:Nx] = dy / aP_ur

    # ------------------------------------------------------------------
    # V-momentum
    # ------------------------------------------------------------------
    def _solve_v_momentum(self, U_lid: float):
        g = self.grid
        Nx, Ny = g.Nx, g.Ny
        dx, dy = g.dx, g.dy
        nu = self.nu
        xp = self.xp
        u, v, p = g.u, g.v, g.p

        De = Dw = nu * dy / dx
        Dn = Ds = nu * dx / dy

        # Face velocities
        ue = 0.5 * (u[0:Ny-1, 1:Nx+1] + u[1:Ny, 1:Nx+1])
        uw = 0.5 * (u[0:Ny-1, 0:Nx] + u[1:Ny, 0:Nx])
        vn = 0.5 * (v[1:Ny, :] + v[2:Ny+1, :])
        vs = 0.5 * (v[0:Ny-1, :] + v[1:Ny, :])

        Fe = ue * dy;  Fw = uw * dy
        Fn = vn * dx;  Fs = vs * dx

        aE = De + xp.maximum(-Fe, 0.0)
        aW = Dw + xp.maximum( Fw, 0.0)
        aN = Dn + xp.maximum(-Fn, 0.0)
        aS = Ds + xp.maximum( Fs, 0.0)

        Sp = (p[0:Ny-1, :] - p[1:Ny, :]) * dx

        aP = xp.zeros((Ny-1, Nx))
        rhs = Sp.copy()

        # East/West walls
        aP[:, -1] += 2.0 * aE[:, -1]
        aP[:, 0] += 2.0 * aW[:, 0]

        # East/West interior
        if Nx > 1:
            rhs[:, :-1] += aE[:, :-1] * v[1:Ny, 1:Nx];  aP[:, :-1] += aE[:, :-1]
            rhs[:, 1:] += aW[:, 1:] * v[1:Ny, 0:Nx-1];   aP[:, 1:] += aW[:, 1:]

        # North/South interior
        if Ny > 2:
            rhs[:-1, :] += aN[:-1, :] * v[2:Ny, :];  aP[:-1, :] += aN[:-1, :]
            rhs[1:, :] += aS[1:, :] * v[1:Ny-1, :];   aP[1:, :] += aS[1:, :]

        # N/S walls (v=0 ghost → doubles into aP)
        aP[-1, :] += aN[-1, :]
        aP[0, :] += aS[0, :]

        aP = xp.maximum(aP, 1e-30)
        aP_ur = aP / self.alpha_u
        rhs += (1.0 - self.alpha_u) * aP_ur * v[1:Ny, :]
        g.v[1:Ny, :] = rhs / aP_ur
        self.d_v[1:Ny, :] = dx / aP_ur

    # ------------------------------------------------------------------
    # Pressure correction
    # ------------------------------------------------------------------
    def _solve_pressure_correction(self, raw_res: float):
        g = self.grid
        Nx, Ny = g.Nx, g.Ny
        dx, dy = g.dx, g.dy
        N = Nx * Ny
        xp = self.xp

        aE = xp.zeros((Ny, Nx)); aW = xp.zeros((Ny, Nx))
        aN = xp.zeros((Ny, Nx)); aS = xp.zeros((Ny, Nx))

        aE[:, :-1] = self.d_u[:, 1:Nx] * dy / dx
        aW[:, 1:]  = self.d_u[:, 1:Nx] * dy / dx
        aN[:-1, :] = self.d_v[1:Ny, :] * dx / dy
        aS[1:, :]  = self.d_v[1:Ny, :] * dx / dy

        aP_pp = aE + aW + aN + aS
        rhs_2d = ((g.u[:, :Nx] - g.u[:, 1:Nx+1]) * dy
                  + (g.v[:Ny, :] - g.v[1:Ny+1, :]) * dx)

        vals_list = [aP_pp.ravel(), -aE[:, :-1].ravel(), -aW[:, 1:].ravel(),
                     -aN[:-1, :].ravel(), -aS[1:, :].ravel()]

        all_vals = xp.concatenate(vals_list)
        all_vals = xp.concatenate([all_vals[self.ref_mask], xp.array([1.0])])
        rhs = rhs_2d.ravel().copy(); rhs[0] = 0.0

        if self.use_gpu:
            A = cusp.csr_matrix((all_vals, (self.all_rows, self.all_cols)),
                                shape=(N, N))
            M_inv = cusp.diags(1.0 / A.diagonal())
            cg_tol = max(1e-5, raw_res * 0.1)
            pp_flat, _ = cusplin.cg(A, rhs, rtol=cg_tol, M=M_inv, maxiter=100)
        else:
            # Update values in the precomputed CSC matrix (structure unchanged)
            all_vals_np = np.asarray(all_vals)
            self._A_csc.data[:] = all_vals_np[self._val_to_csc]

            # Refactorize periodically or on first call
            self._lu_iter += 1
            if self._lu_cache is None or self._lu_iter % self._refactor_interval == 0:
                self._lu_cache = splu(self._A_csc)

            pp_flat = self._lu_cache.solve(np.asarray(rhs))

        g.pp = pp_flat.reshape((Ny, Nx))

    # ------------------------------------------------------------------
    # Correction & residual
    # ------------------------------------------------------------------
    def _correct(self):
        g = self.grid
        g.p += self.alpha_p * g.pp
        g.u[:, 1:g.Nx] += (self.d_u[:, 1:g.Nx]
                            * (g.pp[:, 0:g.Nx-1] - g.pp[:, 1:g.Nx]))
        g.v[1:g.Ny, :] += (self.d_v[1:g.Ny, :]
                            * (g.pp[0:g.Ny-1, :] - g.pp[1:g.Ny, :]))

    def _mass_residual_raw(self) -> float:
        g = self.grid
        xp = self.xp
        div = ((g.u[:, 1:g.Nx+1] - g.u[:, 0:g.Nx]) * g.dy
               + (g.v[1:g.Ny+1, :] - g.v[0:g.Ny, :]) * g.dx)
        return float(xp.sum(xp.abs(div)))

    # ------------------------------------------------------------------
    # Sparse matrix structure (precomputed)
    # ------------------------------------------------------------------
    def _init_matrix_structure(self):
        Nx, Ny = self.grid.Nx, self.grid.Ny
        N = Nx * Ny
        xp = self.xp
        idx = xp.arange(N).reshape((Ny, Nx))

        rows_list, cols_list = [], []
        rows_list.append(idx.ravel());            cols_list.append(idx.ravel())
        rows_list.append(idx[:, :-1].ravel());    cols_list.append((idx[:, :-1] + 1).ravel())
        rows_list.append(idx[:, 1:].ravel());     cols_list.append((idx[:, 1:] - 1).ravel())
        rows_list.append(idx[:-1, :].ravel());    cols_list.append((idx[:-1, :] + Nx).ravel())
        rows_list.append(idx[1:, :].ravel());     cols_list.append((idx[1:, :] - Nx).ravel())

        all_rows = xp.concatenate(rows_list)
        all_cols = xp.concatenate(cols_list)
        self.ref_mask = all_rows != 0
        self.all_rows = xp.concatenate([all_rows[self.ref_mask], xp.array([0])])
        self.all_cols = xp.concatenate([all_cols[self.ref_mask], xp.array([0])])

        # Precompute CSC matrix shell for CPU path.
        # Structure (row/col indices) is fixed — only values change per iteration.
        # We also cache the LU factorization and reuse it for multiple iterations,
        # since the pressure correction matrix changes slowly.
        if not self.use_gpu:
            rows_np = np.asarray(self.all_rows)
            cols_np = np.asarray(self.all_cols)
            dummy_vals = np.ones(len(rows_np))
            self._A_csc = sparse.csc_matrix((dummy_vals, (rows_np, cols_np)),
                                             shape=(N, N))
            # Map from our concatenated values array → CSC internal data array.
            # CSC reorders entries during construction, so we need the permutation.
            A_coo = sparse.coo_matrix((np.arange(len(rows_np), dtype=np.float64),
                                       (rows_np, cols_np)), shape=(N, N))
            A_csc_idx = A_coo.tocsc()
            self._val_to_csc = A_csc_idx.data.astype(int)

            self._lu_cache = None
            self._lu_iter = 0
            self._refactor_interval = 10  # refactorize every N iters

    # ------------------------------------------------------------------
    # Auto-profiling (CPU vs GPU)
    # ------------------------------------------------------------------
    def _profile_and_select(self, U_lid):
        if not HAS_GPU:
            self.use_gpu = False
            self.xp = np
            return

        print("\n" + "-"*30)
        print(" PROFILING HARDWARE...")

        # CPU
        self.use_gpu = False; self.xp = np
        self.grid.u = np.array(cp.asnumpy(self.grid.u))
        self.grid.v = np.array(cp.asnumpy(self.grid.v))
        self.grid.p = np.array(cp.asnumpy(self.grid.p))
        self.all_rows = np.array(cp.asnumpy(self.all_rows))
        self.all_cols = np.array(cp.asnumpy(self.all_cols))
        self.ref_mask = np.array(cp.asnumpy(self.ref_mask))
        self.d_u = np.zeros_like(self.grid.u)
        self.d_v = np.zeros_like(self.grid.v)

        t0 = time.time()
        for _ in range(5):
            self._solve_u_momentum(U_lid)
            self._solve_v_momentum(U_lid)
            self._solve_pressure_correction(1.0)
        cpu_time = (time.time() - t0) / 5
        print(f" CPU: {cpu_time*1000:.1f} ms/iter")

        # GPU
        self.use_gpu = True; self.xp = cp
        self.grid.u = cp.array(self.grid.u)
        self.grid.v = cp.array(self.grid.v)
        self.grid.p = cp.array(self.grid.p)
        self.all_rows = cp.array(self.all_rows)
        self.all_cols = cp.array(self.all_cols)
        self.ref_mask = cp.array(self.ref_mask)
        self.d_u = cp.zeros_like(self.grid.u)
        self.d_v = cp.zeros_like(self.grid.v)

        self._solve_u_momentum(U_lid)
        self._solve_pressure_correction(1.0)

        t0 = time.time()
        for _ in range(5):
            self._solve_u_momentum(U_lid)
            self._solve_v_momentum(U_lid)
            self._solve_pressure_correction(1.0)
        gpu_time = (time.time() - t0) / 5
        print(f" GPU: {gpu_time*1000:.1f} ms/iter")

        if gpu_time < cpu_time:
            print(" >> GPU selected.")
        else:
            self.use_gpu = False; self.xp = np
            self.grid.u = cp.asnumpy(self.grid.u)
            self.grid.v = cp.asnumpy(self.grid.v)
            self.grid.p = cp.asnumpy(self.grid.p)
            self.all_rows = cp.asnumpy(self.all_rows)
            self.all_cols = cp.asnumpy(self.all_cols)
            self.ref_mask = cp.asnumpy(self.ref_mask)
            self.d_u = np.zeros_like(self.grid.u)
            self.d_v = np.zeros_like(self.grid.v)
            print(" >> CPU selected.")
        print("-"*30 + "\n")