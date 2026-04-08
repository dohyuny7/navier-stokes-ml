"""
post.py — Validation, Visualization, and Analysis

- Ghia et al. (1982) benchmark data for Re = 100, 400, 1000
- Centerline velocity extraction from staggered grid
- Comparison plots against Ghia
- Streamline and pressure contour visualization
- Convergence history plots
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from grid import StaggeredGrid


# ============================================================================
# Ghia, Ghia & Shin (1982) — J. Comp. Physics, Vol. 48, pp. 387-411
# ============================================================================

GHIA_U = {
    100: np.array([
        [1.0000,  1.00000], [0.9766,  0.84123], [0.9688,  0.78871],
        [0.9609,  0.73722], [0.9531,  0.68717], [0.8516,  0.23151],
        [0.7344,  0.00332], [0.6172, -0.13641], [0.5000, -0.20581],
        [0.4531, -0.21090], [0.2813, -0.15662], [0.1719, -0.10150],
        [0.1016, -0.06434], [0.0703, -0.04775], [0.0625, -0.04192],
        [0.0547, -0.03717], [0.0000,  0.00000],
    ]),
    400: np.array([
        [1.0000,  1.00000], [0.9766,  0.75837], [0.9688,  0.68439],
        [0.9609,  0.61756], [0.9531,  0.55892], [0.8516,  0.29093],
        [0.7344,  0.16256], [0.6172,  0.02135], [0.5000, -0.11477],
        [0.4531, -0.17119], [0.2813, -0.32726], [0.1719, -0.24299],
        [0.1016, -0.14612], [0.0703, -0.10338], [0.0625, -0.09266],
        [0.0547, -0.08186], [0.0000,  0.00000],
    ]),
    1000: np.array([
        [1.0000,  1.00000], [0.9766,  0.65928], [0.9688,  0.57492],
        [0.9609,  0.51117], [0.9531,  0.46604], [0.8516,  0.33304],
        [0.7344,  0.18719], [0.6172,  0.05702], [0.5000, -0.06080],
        [0.4531, -0.10648], [0.2813, -0.27805], [0.1719, -0.38289],
        [0.1016, -0.29730], [0.0703, -0.22220], [0.0625, -0.20196],
        [0.0547, -0.18109], [0.0000,  0.00000],
    ]),
}

GHIA_V = {
    100: np.array([
        [0.0000,  0.00000], [0.0625,  0.09233], [0.0703,  0.10091],
        [0.0781,  0.10890], [0.0938,  0.12317], [0.1563,  0.16077],
        [0.2266,  0.17507], [0.2344,  0.17527], [0.5000,  0.05454],
        [0.8047, -0.24533], [0.8594, -0.22445], [0.9063, -0.16914],
        [0.9453, -0.10313], [0.9531, -0.08864], [0.9609, -0.07391],
        [0.9688, -0.05906], [1.0000,  0.00000],
    ]),
    400: np.array([
        [0.0000,  0.00000], [0.0625,  0.18360], [0.0703,  0.19713],
        [0.0781,  0.20920], [0.0938,  0.22965], [0.1563,  0.28124],
        [0.2266,  0.30203], [0.2344,  0.30174], [0.5000,  0.05186],
        [0.8047, -0.38598], [0.8594, -0.44993], [0.9063, -0.23827],
        [0.9453, -0.22847], [0.9531, -0.19254], [0.9609, -0.15663],
        [0.9688, -0.12146], [1.0000,  0.00000],
    ]),
    1000: np.array([
        [0.0000,  0.00000], [0.0625,  0.27485], [0.0703,  0.29012],
        [0.0781,  0.30353], [0.0938,  0.32627], [0.1563,  0.37095],
        [0.2266,  0.33075], [0.2344,  0.32235], [0.5000,  0.02526],
        [0.8047, -0.31966], [0.8594, -0.42665], [0.9063, -0.51550],
        [0.9453, -0.39188], [0.9531, -0.33714], [0.9609, -0.27669],
        [0.9688, -0.21388], [1.0000,  0.00000],
    ]),
}


# ============================================================================
# Centerline extraction
# ============================================================================

def extract_centerline_u(grid: StaggeredGrid):
    """u along vertical centerline x = 0.5.
    On a uniform grid with even Nx, face index Nx//2 is exactly at x = Lx/2."""
    i_center = grid.Nx // 2
    u_mid = grid.u[:, i_center]
    if hasattr(u_mid, 'get'):
        u_mid = u_mid.get()
    y = np.concatenate([[0.0], grid.yc, [grid.Ly]])
    u = np.concatenate([[0.0], u_mid, [1.0]])
    return y, u


def extract_centerline_v(grid: StaggeredGrid):
    """v along horizontal centerline y = 0.5.
    On a uniform grid with even Ny, face index Ny//2 is exactly at y = Ly/2."""
    j_center = grid.Ny // 2
    v_mid = grid.v[j_center, :]
    if hasattr(v_mid, 'get'):
        v_mid = v_mid.get()
    x = np.concatenate([[0.0], grid.xc, [grid.Lx]])
    v = np.concatenate([[0.0], v_mid, [0.0]])
    return x, v


# ============================================================================
# Plotting
# ============================================================================

def plot_validation(grid, Re, save_dir="./results"):
    """Centerline profiles vs Ghia benchmark."""
    if Re not in GHIA_U:
        print(f"  No Ghia data for Re={Re}")
        return

    y, u = extract_centerline_u(grid)
    x, v = extract_centerline_v(grid)
    ghia_u = GHIA_U[Re]
    ghia_v = GHIA_V[Re]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(u, y, 'b-', lw=1.5, label=f'Solver ({grid.Nx}×{grid.Ny})')
    ax1.plot(ghia_u[:, 1], ghia_u[:, 0], 'ro', ms=5, label='Ghia et al. (1982)')
    ax1.set_xlabel('u / U_lid'); ax1.set_ylabel('y / L')
    ax1.set_title('u along vertical centerline')
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(x, v, 'b-', lw=1.5, label=f'Solver ({grid.Nx}×{grid.Ny})')
    ax2.plot(ghia_v[:, 0], ghia_v[:, 1], 'ro', ms=5, label='Ghia et al. (1982)')
    ax2.set_xlabel('x / L'); ax2.set_ylabel('v / U_lid')
    ax2.set_title('v along horizontal centerline')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    fig.suptitle(f'Lid-Driven Cavity — Re = {Re}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = f'{save_dir}/validation_Re{Re}.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_flowfield(grid, Re, save_dir="./results"):
    """Streamlines + pressure contours."""
    uc, vc = grid.cell_center_velocity()
    uc = np.asarray(uc); vc = np.asarray(vc)
    p = np.asarray(grid.p)

    X, Y = np.meshgrid(grid.xc, grid.yc)
    speed = np.sqrt(uc**2 + vc**2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.streamplot(grid.xc, grid.yc, uc, vc,
                   color=speed, cmap='coolwarm', density=2.0, linewidth=0.8)
    ax1.set_title(f'Streamlines (Re={Re})')
    ax1.set_xlabel('x'); ax1.set_ylabel('y')
    ax1.set_aspect('equal')

    cp = ax2.contourf(X, Y, p, levels=30, cmap='RdBu_r')
    plt.colorbar(cp, ax=ax2, label='Pressure')
    ax2.set_title(f'Pressure Field (Re={Re})')
    ax2.set_xlabel('x'); ax2.set_ylabel('y')
    ax2.set_aspect('equal')

    fig.suptitle(f'Lid-Driven Cavity — Re = {Re}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = f'{save_dir}/flowfield_Re{Re}.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_convergence(residuals, Re, N, save_dir="./results"):
    """Residual history on log scale."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(range(1, len(residuals)+1), residuals, 'b-', lw=0.8)
    ax.set_xlabel('Iteration'); ax.set_ylabel('Residual')
    ax.set_title(f'Convergence History — Re={Re}, {N}×{N}')
    ax.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    path = f'{save_dir}/convergence_Re{Re}_N{N}.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_grid_independence(results, Re, save_dir="./results"):
    """Overlay centerline profiles from multiple grid resolutions."""
    if Re not in GHIA_U:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    for idx, (grid, label) in enumerate(results):
        y, u = extract_centerline_u(grid)
        x, v = extract_centerline_v(grid)
        c = colors[idx % len(colors)]
        ax1.plot(u, y, '-', color=c, lw=1.2, label=label)
        ax2.plot(x, v, '-', color=c, lw=1.2, label=label)

    ax1.plot(GHIA_U[Re][:, 1], GHIA_U[Re][:, 0], 'ko', ms=4, label='Ghia et al.')
    ax2.plot(GHIA_V[Re][:, 0], GHIA_V[Re][:, 1], 'ko', ms=4, label='Ghia et al.')

    ax1.set_xlabel('u / U_lid'); ax1.set_ylabel('y / L')
    ax1.set_title('u along vertical centerline')
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('x / L'); ax2.set_ylabel('v / U_lid')
    ax2.set_title('v along horizontal centerline')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    fig.suptitle(f'Grid Independence Study — Re = {Re}',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = f'{save_dir}/grid_independence_Re{Re}.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")