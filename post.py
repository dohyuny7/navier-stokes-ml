"""
post.py — Ghia et al. (1982) benchmark data and plots of the solved cavity

Every plotting function takes a list of cases, so the same code draws a single
run from solver.py and the multi-Re figures in the README.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from grid import StaggeredGrid

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
SEQUENTIAL = ['#84b9f3', '#257de0', '#0e3d7e']   # coarse to fine
INK = '#444444'
BLUES = LinearSegmentedColormap.from_list('blues', SEQUENTIAL)

plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 12, 'legend.fontsize': 9,
    'axes.grid': True, 'grid.alpha': 0.25, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.dpi': 180, 'savefig.bbox': 'tight',
})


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

# The Re=400 entry at x = 0.9063 (-0.23827) does not fit its neighbours. It is
# kept as tabulated and marked separately in the plots.
SUSPECT_V = {400: 0.9063}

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
    y = np.concatenate([[0.0], grid.yc, [grid.Ly]])
    u = np.concatenate([[0.0], u_mid, [1.0]])
    return y, u


def extract_centerline_v(grid: StaggeredGrid):
    """v along horizontal centerline y = 0.5.
    On a uniform grid with even Ny, face index Ny//2 is exactly at y = Ly/2."""
    j_center = grid.Ny // 2
    v_mid = grid.v[j_center, :]
    x = np.concatenate([[0.0], grid.xc, [grid.Lx]])
    v = np.concatenate([[0.0], v_mid, [0.0]])
    return x, v


# ============================================================================
# Plotting
# ============================================================================

def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


def _plot_ghia(ax_u, ax_v, Re, color):
    style = dict(ls='none', marker='o', ms=5, mfc='white', mec=color, mew=1.3)
    ax_u.plot(GHIA_U[Re][:, 1], GHIA_U[Re][:, 0], **style)
    x, v = GHIA_V[Re].T
    suspect = x == SUSPECT_V.get(Re)
    ax_v.plot(x[~suspect], v[~suspect], **style)
    ax_v.plot(x[suspect], v[suspect], ls='none', marker='x', ms=6, mec=color)


def _label_centerlines(ax_u, ax_v):
    ax_u.set(xlabel='$u / U_{lid}$', ylabel='$y / L$',
             title='u on the vertical centerline')
    ax_v.set(xlabel='$x / L$', ylabel='$v / U_{lid}$',
             title='v on the horizontal centerline')


def _ghia_legend(ax_u, ax_v, re_list):
    ax_u.plot([], [], 'o', color=INK, ms=5, mfc='white', mew=1.3,
              label='Ghia et al. (1982)')
    if any(Re in SUSPECT_V for Re in re_list):
        ax_v.plot([], [], 'x', color=INK, ms=6, label='Outlier in the Ghia table')
        ax_v.legend(loc='upper right')
    ax_u.legend(loc='lower right')


def plot_validation(cases, path):
    """Centerline profiles against Ghia. cases: list of (Re, grid)."""
    fig, (ax_u, ax_v) = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
    for (Re, grid), color in zip(cases, (BLUE, ORANGE, AQUA)):
        y, u = extract_centerline_u(grid)
        x, v = extract_centerline_v(grid)
        ax_u.plot(u, y, color=color, label=f'Re = {Re} ({grid.Nx}×{grid.Ny})')
        ax_v.plot(x, v, color=color)
        if Re in GHIA_U:
            _plot_ghia(ax_u, ax_v, Re, color)
    _label_centerlines(ax_u, ax_v)
    _ghia_legend(ax_u, ax_v, [Re for Re, _ in cases])
    save(fig, path)


def plot_grid_study(grids, Re, path):
    """Centerline profiles on successively finer grids at one Re."""
    fig, (ax_u, ax_v) = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
    for grid, color in zip(grids, SEQUENTIAL):
        y, u = extract_centerline_u(grid)
        x, v = extract_centerline_v(grid)
        ax_u.plot(u, y, color=color, label=f'{grid.Nx}×{grid.Ny}')
        ax_v.plot(x, v, color=color)
    _plot_ghia(ax_u, ax_v, Re, INK)
    _label_centerlines(ax_u, ax_v)
    _ghia_legend(ax_u, ax_v, [Re])
    fig.suptitle(f'Re = {Re}')
    save(fig, path)


def plot_convergence(cases, tol, path):
    """Residual histories. cases: list of (label, history)."""
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    for (label, history), color in zip(cases, (BLUE, ORANGE, AQUA)):
        ax.semilogy(range(1, len(history) + 1), history, color=color, label=label)
    ax.axhline(tol, color=INK, ls='--', lw=1, label=f'Tolerance ({tol:.0e})')
    ax.set(xlabel='SIMPLE iteration', ylabel='Normalized residual')
    ax.legend()
    save(fig, path)


def _field_axes(n):
    fig, axes = plt.subplots(1, n, figsize=(4.7 * n + 0.8, 4.6),
                             layout='constrained', squeeze=False)
    for ax in axes[0]:
        ax.set(xlabel='$x / L$', ylabel='$y / L$', aspect='equal',
               xlim=(0, 1), ylim=(0, 1))
        ax.grid(False)
    return fig, axes[0]


def plot_streamlines(cases, path):
    """Streamlines colored by speed. cases: list of (Re, grid)."""
    fig, axes = _field_axes(len(cases))
    for ax, (Re, grid) in zip(axes, cases):
        uc, vc = grid.cell_center_velocity()
        lines = ax.streamplot(grid.xc, grid.yc, uc, vc, color=np.hypot(uc, vc),
                              cmap=BLUES, norm=plt.Normalize(0, 1),
                              density=1.8, linewidth=0.8, arrowsize=0.8)
        ax.set(title=f'Re = {Re}', xlim=(0, 1), ylim=(0, 1))
    fig.colorbar(lines.lines, ax=axes, label='Speed / $U_{lid}$', shrink=0.9)
    save(fig, path)


def plot_pressure(cases, path, limit=0.12):
    """Pressure relative to the cavity center, on one shared scale.

    The lid corners are singular, so the scale is clipped at +/- limit.
    """
    fig, axes = _field_axes(len(cases))
    levels = np.linspace(-limit, limit, 25)
    for ax, (Re, grid) in zip(axes, cases):
        j, i = grid.Ny // 2, grid.Nx // 2
        p = grid.p - grid.p[j-1:j+1, i-1:i+1].mean()
        filled = ax.contourf(grid.xc, grid.yc, p, levels=levels,
                             cmap='RdBu_r', extend='both')
        ax.set_title(f'Re = {Re}')
    fig.colorbar(filled, ax=axes, shrink=0.9, ticks=levels[::4],
                 label=r'$(p - p_{center}) / \rho U_{lid}^2$')
    save(fig, path)
