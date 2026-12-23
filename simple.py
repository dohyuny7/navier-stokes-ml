"""
simple.py — Vectorized SIMPLE Algorithm for 2D Incompressible Navier-Stokes

Uniform staggered grid. Scalar dx, dy throughout.

Convection schemes:
    'upwind' — first-order upwind (stable, diffusive)
    'quick'  — QUICK via deferred correction, on all faces of u and v

GPU backend: optional CuPy acceleration.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from grid import StaggeredGrid
from boundary import apply_velocity_bc

try:
    import cupy as cp
    import cupyx.scipy.sparse as cusp
    import cupyx.scipy.sparse.linalg as cusplin
    HAS_GPU = True
except ImportError:
    HAS_GPU = False


def quick_correction(F, phi, axis, xp=np):
    """Flux correction F * (phi_QUICK - phi_upwind) on interior faces.

    phi holds n nodes along `axis`; F holds the n-1 face fluxes between them,
    positive in the direction of increasing index. For F > 0 on the face
    between P and E, with W upstream of P:

        phi_QUICK - phi_P = 3/8 (phi_E - phi_P) + 1/8 (phi_P - phi_W)

    and the mirror image for F < 0. Where the far-upstream node would lie
    outside the domain, the face value falls back to central differencing.
    """
    d = xp.diff(xp.moveaxis(phi, axis, 0), axis=0)
    F = xp.moveaxis(F, axis, 0)

    pos = 0.5 * d
    pos[1:] = 3/8 * d[1:] + 1/8 * d[:-1]
    neg = -0.5 * d
    neg[:-1] = -(3/8 * d[:-1] + 1/8 * d[1:])

    return xp.moveaxis(F * xp.where(F >= 0, pos, neg), 0, axis)


class SIMPLESolver:

    def __init__(self, grid: StaggeredGrid, Re: float,
                 alpha_u: float = 0.7, alpha_p: float = 0.3,
                 max_iter: int = 100000, tol: float = 1e-5,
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
    def step(self, U_lid: float = 1.0) -> float:
        """One SIMPLE iteration. Returns the largest normalized residual.

        Momentum: sum |a_P u - sum(a_nb u_nb) - b| / (U^2 L), the imbalance of
        the current field before the update. Mass: sum |div| / (U L) of the
        predicted velocity, before the pressure correction removes it.
        """
        self._solve_u_momentum(U_lid)
        self._solve_v_momentum(U_lid)
        apply_velocity_bc(self.grid)
        raw_res = self._mass_residual_raw()
        self._solve_pressure_correction(raw_res)
        self._correct()
        apply_velocity_bc(self.grid)
        U, L = abs(U_lid) or 1.0, self.grid.Ly
        return max(raw_res / (U * L), float(self.mom_res_u) / (U * U * L),
                   float(self.mom_res_v) / (U * U * L))

    def solve(self, U_lid: float = 1.0, verbose: bool = True):
        grid = self.grid

        def pull_to_cpu():
            if self.use_gpu:
                grid.u = cp.asnumpy(grid.u)
                grid.v = cp.asnumpy(grid.v)
                grid.p = cp.asnumpy(grid.p)
                grid.pp = cp.asnumpy(grid.pp)

        for it in range(1, self.max_iter + 1):
            res = self.step(U_lid)
            self.residual_history.append(res)

            if verbose and (it % 1000 == 0 or it <= 5):
                print(f"  Iter {it:5d} | Residual: {res:.3e}")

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

        # QUICK deferred correction (wall faces carry no convective flux)
        if self.scheme == 'quick':
            Fx = 0.5 * (u[:, :-1] + u[:, 1:]) * dy
            cx = quick_correction(Fx, u, 1, xp)
            rhs += cx[:, :-1] - cx[:, 1:]
            if Ny > 1:
                cy = quick_correction(Fn[:-1, :], u[:, 1:Nx], 0, xp)
                rhs[:-1, :] -= cy
                rhs[1:, :] += cy

        aP = xp.maximum(aP, 1e-30)
        aP_ur = aP / self.alpha_u
        rhs += (1.0 - self.alpha_u) * aP_ur * u[:, 1:Nx]
        u_new = rhs / aP_ur
        self.mom_res_u = xp.abs(aP_ur * (u_new - u[:, 1:Nx])).sum()
        g.u[:, 1:Nx] = u_new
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

        # N/S walls (v = 0 on the wall node itself)
        aP[-1, :] += aN[-1, :]
        aP[0, :] += aS[0, :]

        # QUICK deferred correction (wall faces carry no convective flux)
        if self.scheme == 'quick':
            Fy = 0.5 * (v[:-1, :] + v[1:, :]) * dx
            cy = quick_correction(Fy, v, 0, xp)
            rhs += cy[:-1, :] - cy[1:, :]
            if Nx > 1:
                cx = quick_correction(Fe[:, :-1], v[1:Ny, :], 1, xp)
                rhs[:, :-1] -= cx
                rhs[:, 1:] += cx

        aP = xp.maximum(aP, 1e-30)
        aP_ur = aP / self.alpha_u
        rhs += (1.0 - self.alpha_u) * aP_ur * v[1:Ny, :]
        v_new = rhs / aP_ur
        self.mom_res_v = xp.abs(aP_ur * (v_new - v[1:Ny, :])).sum()
        g.v[1:Ny, :] = v_new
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

        aE[:, :-1] = self.d_u[:, 1:Nx] * dy
        aW[:, 1:]  = self.d_u[:, 1:Nx] * dy
        aN[:-1, :] = self.d_v[1:Ny, :] * dx
        aS[1:, :]  = self.d_v[1:Ny, :] * dx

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
            self._refactor_interval = 50  # iterations between LU refactorizations
