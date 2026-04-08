"""
generate_final_figures.py — Portfolio Figure Generator

Generates all key figures for the project in one run:

  SOLVER VALIDATION
    1. Combined validation (Re=100, 400, 1000 vs Ghia)
    2. Grid independence study (Re=400, 32/64/128)
    3. Convergence history overlay (all Re)

  FLOW PHYSICS
    4. Streamline triptych (Re=100, 400, 1000)
    5. Pressure field triptych

  PERFORMANCE
    6. GPU crossover benchmark

  ML INITIALIZATION
    7. ML convergence comparison (sweep)
    8. ML speedup bar chart
    9. Training curve (overfitting check)

Usage:
    python generate_final_figures.py                # everything
    python generate_final_figures.py --skip-gpu     # skip GPU benchmark
    python generate_final_figures.py --skip-ml      # skip ML figures
"""

import argparse
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

sys.path.insert(0, os.path.dirname(__file__))

from grid import StaggeredGrid
from boundary import apply_velocity_bc
from simple import SIMPLESolver
from post import (GHIA_U, GHIA_V, extract_centerline_u, extract_centerline_v)

OUT = "./figures"

plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 9,
    'figure.dpi': 180,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.15,
    'axes.grid': True,
    'grid.alpha': 0.25,
})

COLORS = {100: '#2196F3', 400: '#FF9800', 1000: '#E91E63'}


def get_params(Re):
    if Re <= 400:
        return dict(alpha_u=0.7, alpha_p=0.3, max_iter=30000)
    elif Re <= 1000:
        return dict(alpha_u=0.3, alpha_p=0.1, max_iter=50000)
    else:
        return dict(alpha_u=0.2, alpha_p=0.1, max_iter=60000)


def run(Re, N, scheme='quick', use_gpu=False, verbose=True):
    p = get_params(Re)
    grid = StaggeredGrid(N, N, 1.0, 1.0)
    apply_velocity_bc(grid, 1.0)
    solver = SIMPLESolver(grid, Re, p['alpha_u'], p['alpha_p'],
                          p['max_iter'], 5e-4, scheme=scheme, use_gpu=use_gpu)
    t0 = time.time()
    solver.solve(U_lid=1.0, verbose=verbose)
    return grid, solver, time.time() - t0


# ==================================================================
# Fig 1: Combined Validation
# ==================================================================
def fig_validation(cases):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    for Re, grid in cases:
        c = COLORS[Re]
        y, u = extract_centerline_u(grid)
        x, v = extract_centerline_v(grid)
        ax1.plot(u, y, '-', color=c, lw=1.5, label=f'Re={Re} ({grid.Nx}²)')
        ax2.plot(x, v, '-', color=c, lw=1.5, label=f'Re={Re} ({grid.Nx}²)')

        if Re in GHIA_U:
            ax1.plot(GHIA_U[Re][:, 1], GHIA_U[Re][:, 0], 'o', color=c,
                     ms=4, mfc='none', mew=1.2)
            ax2.plot(GHIA_V[Re][:, 0], GHIA_V[Re][:, 1], 'o', color=c,
                     ms=4, mfc='none', mew=1.2)

    ax1.plot([], [], 'ko', ms=4, mfc='none', mew=1.2, label='Ghia et al. (1982)')
    ax2.plot([], [], 'ko', ms=4, mfc='none', mew=1.2, label='Ghia et al. (1982)')
    ax1.set_xlabel('u / U_lid'); ax1.set_ylabel('y / L')
    ax1.set_title('u along vertical centerline'); ax1.legend(loc='lower right')
    ax2.set_xlabel('x / L'); ax2.set_ylabel('v / U_lid')
    ax2.set_title('v along horizontal centerline'); ax2.legend(loc='upper right')

    fig.suptitle('Solver Validation — Ghia et al. (1982)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/01_validation.png'); plt.close()
    print(f"  Saved: {OUT}/01_validation.png")


# ==================================================================
# Fig 2: Grid Independence
# ==================================================================
def fig_grid_independence(gi_cases):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    colors = ['#90CAF9', '#2196F3', '#0D47A1']

    for (grid, label), c in zip(gi_cases, colors):
        y, u = extract_centerline_u(grid)
        x, v = extract_centerline_v(grid)
        ax1.plot(u, y, '-', color=c, lw=1.3, label=label)
        ax2.plot(x, v, '-', color=c, lw=1.3, label=label)

    ax1.plot(GHIA_U[400][:, 1], GHIA_U[400][:, 0], 'ko', ms=5, mfc='none',
             mew=1.2, label='Ghia et al.')
    ax2.plot(GHIA_V[400][:, 0], GHIA_V[400][:, 1], 'ko', ms=5, mfc='none',
             mew=1.2, label='Ghia et al.')

    ax1.set_xlabel('u / U_lid'); ax1.set_ylabel('y / L')
    ax1.set_title('u along vertical centerline'); ax1.legend()
    ax2.set_xlabel('x / L'); ax2.set_ylabel('v / U_lid')
    ax2.set_title('v along horizontal centerline'); ax2.legend()

    fig.suptitle('Grid Independence — Re=400, QUICK', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/02_grid_independence.png'); plt.close()
    print(f"  Saved: {OUT}/02_grid_independence.png")


# ==================================================================
# Fig 3: Convergence History
# ==================================================================
def fig_convergence(history_data):
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, res, color, ls in history_data:
        ax.semilogy(range(1, len(res)+1), res, ls, color=color, lw=0.9, label=label)
    ax.set_xlabel('Iteration'); ax.set_ylabel('Mass Residual')
    ax.set_title('Convergence History'); ax.legend()
    ax.grid(True, which='both', alpha=0.2)
    fig.suptitle('SIMPLE Solver Convergence', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/03_convergence.png'); plt.close()
    print(f"  Saved: {OUT}/03_convergence.png")


# ==================================================================
# Fig 4 & 5: Flowfield Triptych
# ==================================================================
def fig_streamlines(cases):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (Re, grid) in zip(axes, cases):
        uc, vc = grid.cell_center_velocity()
        uc = np.asarray(uc); vc = np.asarray(vc)
        speed = np.sqrt(uc**2 + vc**2)
        ax.streamplot(grid.xc, grid.yc, uc, vc, color=speed,
                      cmap='coolwarm', density=2.0, linewidth=0.7)
        ax.set_title(f'Re = {Re}'); ax.set_aspect('equal')
        ax.set_xlabel('x'); ax.set_ylabel('y')
    fig.suptitle('Streamline Evolution', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/04_streamlines.png'); plt.close()
    print(f"  Saved: {OUT}/04_streamlines.png")


def fig_pressure(cases):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (Re, grid) in zip(axes, cases):
        X, Y = np.meshgrid(grid.xc, grid.yc)
        p = np.asarray(grid.p)
        cp = ax.contourf(X, Y, p, levels=30, cmap='RdBu_r')
        plt.colorbar(cp, ax=ax, shrink=0.8)
        ax.set_title(f'Re = {Re}'); ax.set_aspect('equal')
        ax.set_xlabel('x'); ax.set_ylabel('y')
    fig.suptitle('Pressure Field Evolution', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/05_pressure.png'); plt.close()
    print(f"  Saved: {OUT}/05_pressure.png")


# ==================================================================
# Fig 6: GPU Crossover
# ==================================================================
def fig_gpu_crossover():
    try:
        import cupy as cp
    except ImportError:
        print("  *** CuPy not available — skipping GPU benchmark")
        return

    grid_sizes = [32, 64, 128, 256]
    n_warmup, n_bench = 3, 10
    cpu_times, gpu_times = [], []

    for N in grid_sizes:
        print(f"  Benchmarking {N}²...")

        # CPU
        grid = StaggeredGrid(N, N); apply_velocity_bc(grid, 1.0)
        s = SIMPLESolver(grid, 400, 0.7, 0.3, 100, 1e-6, scheme='quick', use_gpu=False)
        for _ in range(n_warmup):
            s._solve_u_momentum(1.0); s._solve_v_momentum(1.0)
            s._solve_pressure_correction(1.0)
        t0 = time.time()
        for _ in range(n_bench):
            s._solve_u_momentum(1.0); s._solve_v_momentum(1.0)
            s._solve_pressure_correction(1.0)
        cpu_times.append((time.time() - t0) / n_bench)

        # GPU
        grid = StaggeredGrid(N, N); apply_velocity_bc(grid, 1.0)
        s = SIMPLESolver(grid, 400, 0.7, 0.3, 100, 1e-6, scheme='quick', use_gpu=True)
        for _ in range(n_warmup + 2):
            s._solve_u_momentum(1.0); s._solve_v_momentum(1.0)
            s._solve_pressure_correction(1.0)
        cp.cuda.Stream.null.synchronize()
        t0 = time.time()
        for _ in range(n_bench):
            s._solve_u_momentum(1.0); s._solve_v_momentum(1.0)
            s._solve_pressure_correction(1.0)
        cp.cuda.Stream.null.synchronize()
        gpu_times.append((time.time() - t0) / n_bench)

    # Try 512
    try:
        N = 512; grid_sizes.append(N)
        print(f"  Benchmarking {N}²...")
        grid = StaggeredGrid(N, N); apply_velocity_bc(grid, 1.0)
        s = SIMPLESolver(grid, 400, 0.7, 0.3, 100, 1e-6, scheme='quick', use_gpu=False)
        for _ in range(n_warmup):
            s._solve_u_momentum(1.0); s._solve_v_momentum(1.0)
            s._solve_pressure_correction(1.0)
        t0 = time.time()
        for _ in range(n_bench):
            s._solve_u_momentum(1.0); s._solve_v_momentum(1.0)
            s._solve_pressure_correction(1.0)
        cpu_times.append((time.time() - t0) / n_bench)

        grid = StaggeredGrid(N, N); apply_velocity_bc(grid, 1.0)
        s = SIMPLESolver(grid, 400, 0.7, 0.3, 100, 1e-6, scheme='quick', use_gpu=True)
        for _ in range(n_warmup + 2):
            s._solve_u_momentum(1.0); s._solve_v_momentum(1.0)
            s._solve_pressure_correction(1.0)
        cp.cuda.Stream.null.synchronize()
        t0 = time.time()
        for _ in range(n_bench):
            s._solve_u_momentum(1.0); s._solve_v_momentum(1.0)
            s._solve_pressure_correction(1.0)
        cp.cuda.Stream.null.synchronize()
        gpu_times.append((time.time() - t0) / n_bench)
    except Exception as e:
        print(f"  512² failed: {e}")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    cells = [n**2 for n in grid_sizes]
    cpu_ms = [t*1000 for t in cpu_times]
    gpu_ms = [t*1000 for t in gpu_times]

    ax1.loglog(cells, cpu_ms, 'o-', color='#2196F3', lw=2, ms=8, label='CPU (NumPy)')
    ax1.loglog(cells, gpu_ms, 's-', color='#E91E63', lw=2, ms=8, label='GPU (CuPy)')
    ax1.set_xlabel('Total Cells'); ax1.set_ylabel('Time/Iteration (ms)')
    ax1.set_title('Absolute Performance'); ax1.legend()
    for n, c in zip(grid_sizes, cells):
        ax1.annotate(f'{n}²', (c, max(cpu_ms[grid_sizes.index(n)],
                     gpu_ms[grid_sizes.index(n)])),
                     textcoords="offset points", xytext=(0, 12),
                     ha='center', fontsize=8, color='#555')

    speedup = [c/g for c, g in zip(cpu_times, gpu_times)]
    ax2.semilogx(cells, speedup, 'o-', color='#4CAF50', lw=2, ms=8)
    ax2.axhline(1.0, color='#999', ls='--', lw=1)
    ax2.fill_between(cells, 1.0, speedup,
                     where=[s > 1 for s in speedup], alpha=0.15, color='#4CAF50')
    ax2.fill_between(cells, 1.0, speedup,
                     where=[s < 1 for s in speedup], alpha=0.15, color='#F44336')
    ax2.set_xlabel('Total Cells'); ax2.set_ylabel('GPU Speedup (×)')
    ax2.set_title('GPU Speedup Factor')

    fig.suptitle('CPU vs GPU Performance', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/06_gpu_crossover.png'); plt.close()
    print(f"  Saved: {OUT}/06_gpu_crossover.png")


# ==================================================================
# Fig 7-9: ML Figures
# ==================================================================
def fig_ml(model_path='./ml_model.pt'):
    from ml_init import load_model, predict_state

    model = load_model(model_path)

    # Run sweep
    re_list = [100, 250, 500, 750, 1000, 1250, 1500, 1800]
    results = []

    print("\n  Running ML benchmark sweep...")
    for Re in re_list:
        p = get_params(Re)
        N = 128

        # Cold
        grid_c = StaggeredGrid(N, N); apply_velocity_bc(grid_c, 1.0)
        s_c = SIMPLESolver(grid_c, Re, p['alpha_u'], p['alpha_p'],
                           p['max_iter'], 5e-4, scheme='quick')
        t0 = time.time()
        s_c.solve(U_lid=1.0, verbose=False)
        t_cold = time.time() - t0

        # ML
        u_p, v_p, p_p = predict_state(model, Re)
        grid_m = StaggeredGrid(N, N); apply_velocity_bc(grid_m, 1.0)
        grid_m.u = u_p.copy(); grid_m.v = v_p.copy(); grid_m.p = p_p.copy()
        apply_velocity_bc(grid_m, 1.0)
        s_m = SIMPLESolver(grid_m, Re, p['alpha_u'], p['alpha_p'],
                           p['max_iter'], 5e-4, scheme='quick')
        t0 = time.time()
        s_m.solve(U_lid=1.0, verbose=False)
        t_ml = time.time() - t0

        ic = len(s_c.residual_history); im = len(s_m.residual_history)
        sp = ic / max(im, 1)
        print(f"    Re={Re:5d} | Cold: {ic:5d} | ML: {im:5d} | {sp:.1f}x")

        results.append(dict(Re=Re, cold_history=s_c.residual_history,
                            ml_history=s_m.residual_history,
                            cold_iters=ic, ml_iters=im,
                            speedup=sp, cold_time=t_cold, ml_time=t_ml))

    # Fig 7: Convergence comparison
    n = len(results)
    cols = min(n, 4); rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5*cols, 4*rows))
    axes = np.array(axes).ravel()

    for i, r in enumerate(results):
        ax = axes[i]
        ax.semilogy(r['cold_history'], color='#607D8B', lw=1.0,
                     label=f"Cold ({r['cold_iters']})")
        ax.semilogy(r['ml_history'], color='#E91E63', lw=1.0,
                     label=f"ML ({r['ml_iters']})")
        ax.axhline(5e-4, color='#999', ls='--', lw=0.6)
        ax.set_title(f"Re={r['Re']} — {r['speedup']:.1f}×", fontsize=10)
        ax.legend(fontsize=7); ax.grid(True, which='both', alpha=0.15)
        if i >= (rows-1)*cols: ax.set_xlabel('Iteration')
        if i % cols == 0: ax.set_ylabel('Residual')

    for j in range(len(results), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('ML-Accelerated Initialization — Convergence Comparison',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/07_ml_convergence.png'); plt.close()
    print(f"  Saved: {OUT}/07_ml_convergence.png")

    # Fig 8: Speedup bar chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    re_vals = [r['Re'] for r in results]
    x = np.arange(len(re_vals))

    ax1.bar(x, [r['speedup'] for r in results], color='#E91E63', width=0.6,
            edgecolor='black', linewidth=0.5)
    ax1.axhline(1.0, color='#999', ls='--', lw=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels(re_vals)
    ax1.set_xlabel('Re'); ax1.set_ylabel('Iteration Speedup (×)')
    ax1.set_title('Iteration Reduction')

    time_sp = [r['cold_time']/max(r['ml_time'], 0.01) for r in results]
    ax2.bar(x, time_sp, color='#4CAF50', width=0.6,
            edgecolor='black', linewidth=0.5)
    ax2.axhline(1.0, color='#999', ls='--', lw=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels(re_vals)
    ax2.set_xlabel('Re'); ax2.set_ylabel('Wall Time Speedup (×)')
    ax2.set_title('Wall Clock Speedup')

    fig.suptitle('ML Initialization — Speedup Across Re',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/08_ml_speedup.png'); plt.close()
    print(f"  Saved: {OUT}/08_ml_speedup.png")

    # Fig 9: Training curve
    hist_path = model_path.replace('.pt', '_history.npz')
    if os.path.exists(hist_path):
        h = np.load(hist_path)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.semilogy(h['epoch'], h['train_loss'], color='#2196F3', lw=1.0, label='Train')
        ax.semilogy(h['epoch'], h['val_loss'], color='#E91E63', lw=1.0, label='Validation')
        ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss')
        ax.set_title('PCA-Compressed Flow State Model')
        ax.legend(); ax.grid(True, which='both', alpha=0.2)
        ax.text(0.98, 0.98,
                f"Train: {len(h['train_re'])} samples\n"
                f"Val: {len(h['val_re'])} samples\n"
                f"Architecture: PCA + MLP",
                transform=ax.transAxes, fontsize=9, va='top', ha='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        fig.suptitle('ML Model Training Curve', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{OUT}/09_ml_training.png'); plt.close()
        print(f"  Saved: {OUT}/09_ml_training.png")


# ==================================================================
# Main
# ==================================================================
def main():
    global OUT
    parser = argparse.ArgumentParser(description="Generate Portfolio Figures")
    parser.add_argument('--skip-gpu', action='store_true')
    parser.add_argument('--skip-ml', action='store_true')
    parser.add_argument('--out', type=str, default=OUT)
    args = parser.parse_args()

    OUT = args.out
    os.makedirs(OUT, exist_ok=True)

    print("\n" + "="*60)
    print("  GENERATING FINAL PORTFOLIO FIGURES")
    print("="*60)

    # --- Run solver cases ---
    print("\n--- Running Re=100 (64²) ---")
    g100, s100, _ = run(100, 64, verbose=False)
    print("    Done")

    print("--- Running Re=400 (64²) ---")
    g400, s400, _ = run(400, 64, verbose=False)
    print("    Done")

    print("--- Running Re=1000 (128²) ---")
    g1000, s1000, _ = run(1000, 128, verbose=False)
    print("    Done")

    print("--- Grid independence (Re=400: 32/64/128) ---")
    gi = []
    for N in [32, 64, 128]:
        g, s, _ = run(400, N, verbose=False)
        gi.append((g, f'{N}×{N}'))
        print(f"    {N}² done")

    # --- Generate figures ---
    print("\n--- Generating solver figures ---")
    fig_validation([(100, g100), (400, g400), (1000, g1000)])
    fig_grid_independence(gi)
    fig_convergence([
        ('Re=100 (64²)', s100.residual_history, '#2196F3', '-'),
        ('Re=400 (64²)', s400.residual_history, '#FF9800', '-'),
        ('Re=1000 (128²)', s1000.residual_history, '#E91E63', '-'),
    ])
    fig_streamlines([(100, g100), (400, g400), (1000, g1000)])
    fig_pressure([(100, g100), (400, g400), (1000, g1000)])

    if not args.skip_gpu:
        print("\n--- GPU benchmark ---")
        fig_gpu_crossover()
    else:
        print("\n  [Skipping GPU benchmark]")

    if not args.skip_ml:
        print("\n--- ML figures ---")
        fig_ml()
    else:
        print("\n  [Skipping ML figures]")

    print("\n" + "="*60)
    print(f"  ALL FIGURES SAVED TO {OUT}/")
    print("="*60)


if __name__ == "__main__":
    main()