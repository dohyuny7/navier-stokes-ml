"""
generate_final_figures.py — All figures in the README

Runs the solver cases for figures 1-5. Figures 6-8 plot the saved results of
benchmark_gpu.py and benchmark_ml.py (in figures/data), and figure 9 needs the
trained model and its training data. Figures whose inputs are missing are
skipped.

Usage:
    python generate_final_figures.py
    python generate_final_figures.py --skip-solver    # figures 6-9 only
"""

import argparse
import json
import os

import numpy as np
import matplotlib.pyplot as plt

from cases import TOL, default_grid, run_case
from post import (AQUA, BLUE, INK, ORANGE, plot_convergence, plot_grid_study,
                  plot_pressure, plot_streamlines, plot_validation, save)

OUT = './figures'
STARTS = [('cold', 'Cold start', BLUE),
          ('continuation', 'Continuation from 0.9 Re', ORANGE),
          ('ml', 'ML prediction', AQUA)]


def solver_figures():
    print("Solving the validation cases...")
    solved = {Re: run_case(Re, default_grid(Re))[:2] for Re in (100, 400, 1000)}
    cases = [(Re, grid) for Re, (grid, _) in solved.items()]
    plot_validation(cases, f'{OUT}/01_validation.png')

    grids = [run_case(400, N)[0] for N in (32, 64, 128)]
    plot_grid_study(grids, 400, f'{OUT}/02_grid_independence.png')

    plot_convergence([(f'Re = {Re} ({g.Nx}×{g.Ny})', h)
                      for Re, (g, h) in solved.items()],
                     TOL, f'{OUT}/03_convergence.png')
    plot_streamlines(cases, f'{OUT}/04_streamlines.png')
    plot_pressure(cases, f'{OUT}/05_pressure.png')


def gpu_figure(data):
    N = np.array([c['N'] for c in data['cases']])
    cpu, gpu = (np.array([c[k] for c in data['cases']]) for k in ('cpu_ms', 'gpu_ms'))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    for t, left, name, color in (
            (cpu, 'cpu_mass_left', data['cpu_name'] + ' (LU)', BLUE),
            (gpu, 'gpu_mass_left', data['gpu_name'] + ' (CG, 100 iterations max)', ORANGE)):
        mean = t.mean(axis=1)
        ax1.errorbar(N, mean, yerr=[mean - t.min(axis=1), t.max(axis=1) - mean],
                     color=color, marker='o', ms=7, capsize=3, label=name)
        ax2.plot(N, [100 * c[left] for c in data['cases']], color=color,
                 marker='o', ms=7, label=name)
    ax1.set(ylabel='Time per SIMPLE iteration [ms]', title='Cost of one iteration')
    ax2.set(ylabel='Mass imbalance left after the correction [%]',
            title='Work done by that iteration')
    for ax in (ax1, ax2):
        ax.set(xscale='log', yscale='log', xlabel='N (N×N grid)')
        ax.set_xticks(N, N)
        ax.minorticks_off()
        ax.legend()
    save(fig, f'{OUT}/06_gpu_crossover.png')


def ml_figures(data):
    results = data['results']
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharey=True,
                             layout='constrained')
    for ax, r in zip(axes.flat, results):
        for key, label, color in STARTS:
            h = r[key]['history']
            ax.semilogy(np.arange(len(h)) * data['history_stride'] + 1, h,
                        color=color, lw=1.4, label=label)
        ax.axhline(data['tol'], color=INK, ls='--', lw=1, label='Tolerance')
        ax.set_title(f"Re = {r['Re']}")
    for ax in axes[1]:
        ax.set_xlabel('SIMPLE iteration')
    for ax in axes[:, 0]:
        ax.set_ylabel('Normalized residual')
    axes[0, 0].legend()
    save(fig, f'{OUT}/07_ml_convergence.png')

    x = np.arange(len(results))
    its = {k: np.array([r[k]['iterations'] for r in results]) for k, _, _ in STARTS}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), layout='constrained')
    for i, (key, label, color) in enumerate(STARTS):
        ax1.bar(x + 0.27 * (i - 1), its[key], 0.25, color=color, label=label)
    ax1.set(ylabel='Iterations to converge', title='Iterations by starting point')
    for i, (key, label, color) in enumerate(STARTS[:2]):
        bars = ax2.bar(x + 0.4 * (i - 0.5), its[key] / its['ml'], 0.37, color=color,
                       label='vs ' + label[0].lower() + label[1:])
        ax2.bar_label(bars, fmt='%.1f', fontsize=8, color=INK, padding=2)
    ax2.axhline(1, color=INK, ls='--', lw=1)
    ax2.set(ylabel='Iteration ratio (×)', title='Iterations saved by the ML start')
    for ax in (ax1, ax2):
        ax.set_xticks(x, [r['Re'] for r in results])
        ax.set_xlabel('Re (none in the training data)')
        ax.grid(axis='x', visible=False)
        ax.margins(y=0.25)
        ax.legend(loc='upper right')
    save(fig, f'{OUT}/08_ml_speedup.png')


def training_figure(model_path, data_dir):
    from ml_init import history_path, load_model, load_states, pack_state, predict_state

    h = np.load(history_path(model_path))
    Re, states = load_states(data_dir)
    model = load_model(model_path)
    n_vel = 2 * len(predict_state(model, Re[0])[0].ravel())   # u and v entries
    error = np.array([
        np.linalg.norm(pack_state(*predict_state(model, r))[:n_vel] - s[:n_vel])
        / np.linalg.norm(s[:n_vel]) for r, s in zip(Re, states)])
    held_out = np.isin(Re, h['val_re'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), layout='constrained')
    ax1.semilogy(h['train_loss'], color=BLUE, label=f"Training ({len(h['train_re'])} Re)")
    ax1.semilogy(h['val_loss'], color=ORANGE, label=f"Validation ({len(h['val_re'])} Re)")
    ax1.set(xlabel='Epoch', ylabel='MSE of normalized PCA coefficients',
            title='Training curve')
    ax2.semilogy(Re[~held_out], error[~held_out], 'o', color=BLUE, ms=6, label='Training')
    ax2.semilogy(Re[held_out], error[held_out], 's', color=ORANGE, ms=7, label='Validation')
    ax2.set(xlabel='Re', ylabel='Relative L2 error of (u, v)', title='Prediction error')
    ax1.legend()
    ax2.legend()
    save(fig, f'{OUT}/09_ml_training.png')


def main():
    parser = argparse.ArgumentParser(description="Generate the README figures")
    parser.add_argument('--skip-solver', action='store_true')
    parser.add_argument('--model', default='./ml_model.pt')
    parser.add_argument('--data', default='./ml_data')
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if not args.skip_solver:
        solver_figures()
    for name, plot in (('gpu_timing', gpu_figure), ('ml_benchmark', ml_figures)):
        path = f'{OUT}/data/{name}.json'
        if os.path.exists(path):
            with open(path) as f:
                plot(json.load(f))
        else:
            print(f"  Skipped: {path} not found")
    if os.path.exists(args.model) and os.path.isdir(args.data):
        training_figure(args.model, args.data)
    else:
        print("  Skipped: figure 9 needs the trained model and its data")


if __name__ == "__main__":
    main()
