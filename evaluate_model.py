"""
evaluate_model.py — Evaluate ML Pressure Initializer

Produces diagnostic figures for model health:
  1. Training curve: train vs val loss over epochs (overfitting check)
  2. Per-Re prediction error: L2 error at every Re in the dataset
  3. Field comparison: predicted vs actual pressure for select Re values

Usage:
    python evaluate_model.py                          # all diagnostics
    python evaluate_model.py --model ./ml_model.pt    # custom model path
"""

import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

from ml_init import load_model, predict_pressure

OUT = "./ml_eval"


def fig1_training_curves(hist_path, out_dir):
    """Plot train vs val loss over epochs."""
    h = np.load(hist_path)
    epochs = h['epoch']
    train_loss = h['train_loss']
    val_loss = h['val_loss']
    train_re = h['train_re']
    val_re = h['val_re']

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogy(epochs, train_loss, color='#2196F3', lw=1.0, label='Train loss')
    ax.semilogy(epochs, val_loss, color='#E91E63', lw=1.0, label='Val loss')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE Loss (normalized)')
    ax.set_title('Training Curve — Overfitting Check')
    ax.legend()
    ax.grid(True, which='both', alpha=0.2)

    # Annotate split info
    ax.text(0.98, 0.98,
            f"Train: {len(train_re)} samples\n"
            f"Val: {len(val_re)} samples\n"
            f"Val Re: {', '.join(f'{r:.0f}' for r in val_re)}",
            transform=ax.transAxes, fontsize=8, va='top', ha='right',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    # Check for overfitting: val loss diverging from train loss
    final_train = train_loss[-1]
    final_val = val_loss[-1]
    ratio = final_val / max(final_train, 1e-30)

    if ratio > 5.0:
        verdict = "OVERFITTING — val loss >> train loss"
        color = '#F44336'
    elif ratio > 2.0:
        verdict = "MILD OVERFITTING — monitor closely"
        color = '#FF9800'
    else:
        verdict = "HEALTHY — val tracks train"
        color = '#4CAF50'

    ax.text(0.02, 0.02, verdict, transform=ax.transAxes, fontsize=10,
            fontweight='bold', color=color, va='bottom')

    plt.tight_layout()
    path = f'{out_dir}/ml_training_curve.png'
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

    return train_re, val_re


def fig2_per_re_error(model, data_dir, train_re, val_re, out_dir):
    """L2 error at every Re in the dataset, colored by train/val."""
    re_all = np.load(os.path.join(data_dir, 're_values.npy'))

    re_list = []
    errors = []
    is_val = []

    for Re in re_all:
        Re_int = int(Re)
        fname = os.path.join(data_dir, f"Re{Re_int:05d}.npy")
        if not os.path.exists(fname):
            continue

        p_true = np.load(fname)
        p_pred = predict_pressure(model, Re_int)

        # Relative L2 error
        l2_true = np.sqrt(np.mean(p_true**2))
        if l2_true < 1e-15:
            l2_true = 1.0
        l2_err = np.sqrt(np.mean((p_pred - p_true)**2)) / l2_true

        re_list.append(Re_int)
        errors.append(l2_err)
        is_val.append(Re in val_re)

    re_arr = np.array(re_list)
    err_arr = np.array(errors)
    val_mask = np.array(is_val)

    fig, ax = plt.subplots(figsize=(10, 5))

    # Train points
    ax.bar(re_arr[~val_mask], err_arr[~val_mask], width=35, color='#2196F3',
           label='Train', edgecolor='black', linewidth=0.3)
    # Val points
    ax.bar(re_arr[val_mask], err_arr[val_mask], width=35, color='#E91E63',
           label='Validation (held out)', edgecolor='black', linewidth=0.3)

    ax.set_xlabel('Reynolds Number')
    ax.set_ylabel('Relative L₂ Error')
    ax.set_title('Prediction Error Per Re — Train vs Held-Out')
    ax.legend()
    ax.grid(True, alpha=0.2)
    ax.set_yscale('log')

    # Summary stats
    train_err = err_arr[~val_mask]
    val_err = err_arr[val_mask]
    ax.text(0.98, 0.98,
            f"Train mean: {train_err.mean():.4f}\n"
            f"Val mean:   {val_err.mean():.4f}\n"
            f"Val max:    {val_err.max():.4f}",
            transform=ax.transAxes, fontsize=9, va='top', ha='right',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    plt.tight_layout()
    path = f'{out_dir}/ml_per_re_error.png'
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

    # Print table
    print(f"\n  {'Re':>6} | {'L2 Error':>10} | {'Split':>5}")
    print(f"  {'-'*30}")
    for r, e, v in zip(re_list, errors, is_val):
        tag = "VAL" if v else "train"
        print(f"  {r:>6} | {e:>10.6f} | {tag:>5}")

    return re_arr, err_arr, val_mask


def fig3_field_comparison(model, data_dir, out_dir, re_show=None):
    """Side-by-side predicted vs actual pressure fields."""
    re_all = np.load(os.path.join(data_dir, 're_values.npy'))

    if re_show is None:
        # Pick low, mid, high Re
        re_show = [re_all[0], re_all[len(re_all)//2], re_all[-1]]

    n = len(re_show)
    fig, axes = plt.subplots(2, n, figsize=(5*n, 9))
    if n == 1:
        axes = axes.reshape(2, 1)

    for col, Re in enumerate(re_show):
        Re_int = int(Re)
        fname = os.path.join(data_dir, f"Re{Re_int:05d}.npy")

        p_pred = predict_pressure(model, Re_int)

        # Predicted
        im1 = axes[0, col].contourf(p_pred, levels=30, cmap='RdBu_r')
        plt.colorbar(im1, ax=axes[0, col], shrink=0.8)
        axes[0, col].set_title(f'ML Predicted (Re={Re_int})')
        axes[0, col].set_aspect('equal')

        # Actual
        if os.path.exists(fname):
            p_true = np.load(fname)
            im2 = axes[1, col].contourf(p_true, levels=30, cmap='RdBu_r')
            plt.colorbar(im2, ax=axes[1, col], shrink=0.8)

            l2 = np.sqrt(np.mean((p_pred - p_true)**2))
            axes[1, col].set_title(f'Solver (Re={Re_int}), L2={l2:.2e}')
        else:
            axes[1, col].text(0.5, 0.5, 'No data', ha='center', va='center',
                              transform=axes[1, col].transAxes)
            axes[1, col].set_title(f'Solver (Re={Re_int})')
        axes[1, col].set_aspect('equal')

    fig.suptitle('Pressure Field: ML Prediction vs Solver',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = f'{out_dir}/ml_field_comparison.png'
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate ML Pressure Model")
    parser.add_argument('--model', type=str, default='./ml_model.pt')
    parser.add_argument('--data', type=str, default='./ml_data')
    parser.add_argument('--out', type=str, default=OUT)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print("="*60)
    print("  ML MODEL EVALUATION")
    print("="*60)

    # Fig 1: Training curves
    hist_path = args.model.replace('.pt', '_history.npz')
    if os.path.exists(hist_path):
        print("\n--- Training curves ---")
        train_re, val_re = fig1_training_curves(hist_path, args.out)
    else:
        print(f"\n  *** No history file found at {hist_path}")
        print(f"      Retrain with updated ml_init.py to generate it.")
        # Fallback: treat all as train
        re_all = np.load(os.path.join(args.data, 're_values.npy'))
        train_re = re_all
        val_re = np.array([])

    # Fig 2: Per-Re error
    print("\n--- Per-Re prediction error ---")
    model = load_model(args.model)
    fig2_per_re_error(model, args.data, train_re, val_re, args.out)

    # Fig 3: Field comparisons (low, mid, high Re)
    print("\n--- Field comparisons ---")
    fig3_field_comparison(model, args.data, args.out)

    print(f"\n{'='*60}")
    print(f"  DONE — figures saved to {args.out}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()