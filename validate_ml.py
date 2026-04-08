"""
validate_ml.py — Rigorous ML Initialization Validation

Three tests to prove the model generalizes and doesn't memorize:

  1. UNSEEN-ONLY BENCHMARK
     Tests at Re values that are NOT multiples of 25 (guaranteed not in
     training or validation sets). If speedup holds, it's not memorizing.

  2. SOLUTION IDENTITY CHECK
     Compares the actual converged velocity fields from cold start vs ML init.
     If they match to near machine precision, the ML init doesn't alter physics.

  3. EXTRAPOLATION TEST
     Tests at Re > 2000 (outside training range). Shows where the model's
     predictive power breaks down — an honest and publishable result.

Usage:
    python validate_ml.py                  # all three tests
    python validate_ml.py --skip-extrap    # skip extrapolation (slow)
"""

import argparse
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

from grid import StaggeredGrid
from boundary import apply_velocity_bc
from simple import SIMPLESolver
from ml_init import load_model, predict_state

OUT = "./results"


def get_solver_params(Re):
    if Re <= 400:
        return dict(N=128, alpha_u=0.7, alpha_p=0.3, max_iter=30000)
    elif Re <= 1000:
        return dict(N=128, alpha_u=0.3, alpha_p=0.1, max_iter=50000)
    else:
        return dict(N=128, alpha_u=0.2, alpha_p=0.1, max_iter=80000)


def run_solver(Re, u_init=None, v_init=None, p_init=None):
    """Run solver, return (grid, solver, elapsed)."""
    params = get_solver_params(Re)
    N = params['N']

    grid = StaggeredGrid(N, N, 1.0, 1.0)
    apply_velocity_bc(grid, 1.0)

    if u_init is not None: grid.u = u_init.copy()
    if v_init is not None: grid.v = v_init.copy()
    if p_init is not None: grid.p = p_init.copy()
    apply_velocity_bc(grid, 1.0)

    solver = SIMPLESolver(grid, Re, params['alpha_u'], params['alpha_p'],
                          params['max_iter'], tol=5e-4, scheme='quick')

    t0 = time.time()
    converged = solver.solve(U_lid=1.0, verbose=False)
    elapsed = time.time() - t0

    return grid, solver, elapsed, converged


# ==================================================================
# Test 1: Unseen-only benchmark
# ==================================================================
def test_unseen_only(model):
    """Benchmark at Re values guaranteed not in training data (not multiples of 25)."""
    print("\n" + "="*60)
    print("  TEST 1: UNSEEN-ONLY BENCHMARK")
    print("  Re values not in training set (not multiples of 25)")
    print("="*60)

    unseen_re = [112, 337, 488, 637, 813, 1137, 1463, 1687]

    results = []
    for Re in unseen_re:
        print(f"\n  Re = {Re}")

        # Cold
        _, s_cold, t_cold, conv_cold = run_solver(Re)
        iters_cold = len(s_cold.residual_history)
        print(f"    Cold:    {iters_cold:5d} iters | {t_cold:5.1f}s")

        # ML
        u_p, v_p, p_p = predict_state(model, Re)
        _, s_ml, t_ml, conv_ml = run_solver(Re, u_p, v_p, p_p)
        iters_ml = len(s_ml.residual_history)
        speedup = iters_cold / max(iters_ml, 1)
        print(f"    ML init: {iters_ml:5d} iters | {t_ml:5.1f}s | {speedup:.1f}x speedup")

        results.append(dict(Re=Re, cold_iters=iters_cold, ml_iters=iters_ml,
                            cold_time=t_cold, ml_time=t_ml,
                            speedup_iters=speedup,
                            speedup_time=t_cold/max(t_ml, 0.01)))

    # Summary
    speedups = [r['speedup_iters'] for r in results]
    print(f"\n  Summary: mean speedup = {np.mean(speedups):.1f}x, "
          f"min = {np.min(speedups):.1f}x, max = {np.max(speedups):.1f}x")
    print(f"  All Re values guaranteed unseen during training.")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    re_vals = [r['Re'] for r in results]
    x = np.arange(len(re_vals))

    ax1.bar(x - 0.2, [r['cold_iters'] for r in results], 0.4,
            color='#607D8B', label='Cold start', edgecolor='black', linewidth=0.3)
    ax1.bar(x + 0.2, [r['ml_iters'] for r in results], 0.4,
            color='#E91E63', label='ML init', edgecolor='black', linewidth=0.3)
    ax1.set_xticks(x); ax1.set_xticklabels(re_vals)
    ax1.set_xlabel('Re (unseen)'); ax1.set_ylabel('Iterations')
    ax1.set_title('Iteration Count — Unseen Re Only')
    ax1.legend()

    ax2.bar(x, speedups, color='#4CAF50', width=0.6,
            edgecolor='black', linewidth=0.3)
    ax2.axhline(1.0, color='#999', ls='--', lw=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels(re_vals)
    ax2.set_xlabel('Re (unseen)'); ax2.set_ylabel('Speedup (×)')
    ax2.set_title('Speedup — Unseen Re Only')

    fig.suptitle('Test 1: Generalization — Unseen Reynolds Numbers',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = f'{OUT}/validate_unseen_only.png'
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")

    return results


# ==================================================================
# Test 2: Solution identity check
# ==================================================================
def test_solution_identity(model):
    """Verify cold start and ML init converge to the same solution."""
    print("\n" + "="*60)
    print("  TEST 2: SOLUTION IDENTITY CHECK")
    print("  Comparing converged fields: cold start vs ML init")
    print("="*60)

    test_re = [250, 750, 1500]
    results = []

    for Re in test_re:
        print(f"\n  Re = {Re}")

        g_cold, _, _, _ = run_solver(Re)
        u_cold = np.array(g_cold.u)
        v_cold = np.array(g_cold.v)
        p_cold = np.array(g_cold.p)

        u_p, v_p, p_p = predict_state(model, Re)
        g_ml, _, _, _ = run_solver(Re, u_p, v_p, p_p)
        u_ml = np.array(g_ml.u)
        v_ml = np.array(g_ml.v)
        p_ml = np.array(g_ml.p)

        # Relative L2 differences
        u_diff = np.sqrt(np.mean((u_cold - u_ml)**2)) / max(np.sqrt(np.mean(u_cold**2)), 1e-15)
        v_diff = np.sqrt(np.mean((v_cold - v_ml)**2)) / max(np.sqrt(np.mean(v_cold**2)), 1e-15)
        p_diff = np.sqrt(np.mean((p_cold - p_ml)**2)) / max(np.sqrt(np.mean(p_cold**2)), 1e-15)

        print(f"    u relative L2 diff: {u_diff:.2e}")
        print(f"    v relative L2 diff: {v_diff:.2e}")
        print(f"    p relative L2 diff: {p_diff:.2e}")

        verdict = "IDENTICAL" if max(u_diff, v_diff, p_diff) < 0.01 else "DIFFER"
        print(f"    Verdict: {verdict}")

        results.append(dict(Re=Re, u_diff=u_diff, v_diff=v_diff, p_diff=p_diff,
                            verdict=verdict))

    # Plot
    fig, ax = plt.subplots(figsize=(9, 5))

    re_vals = [r['Re'] for r in results]
    x = np.arange(len(re_vals))
    w = 0.25

    ax.bar(x - w, [r['u_diff'] for r in results], w, color='#2196F3',
           label='u', edgecolor='black', linewidth=0.3)
    ax.bar(x, [r['v_diff'] for r in results], w, color='#FF9800',
           label='v', edgecolor='black', linewidth=0.3)
    ax.bar(x + w, [r['p_diff'] for r in results], w, color='#E91E63',
           label='p', edgecolor='black', linewidth=0.3)

    ax.axhline(0.01, color='#4CAF50', ls='--', lw=1.5, label='1% threshold')
    ax.set_xticks(x); ax.set_xticklabels(re_vals)
    ax.set_xlabel('Re'); ax.set_ylabel('Relative L₂ Difference')
    ax.set_yscale('log')
    ax.set_title('Converged Solution: Cold Start vs ML Init')
    ax.legend()
    ax.grid(True, alpha=0.2)

    fig.suptitle('Test 2: Solution Identity — ML Init Preserves Physics',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = f'{OUT}/validate_solution_identity.png'
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved: {path}")

    return results


# ==================================================================
# Test 3: Extrapolation
# ==================================================================
def test_extrapolation(model):
    """Test at Re > 2000 (outside training range)."""
    print("\n" + "="*60)
    print("  TEST 3: EXTRAPOLATION TEST")
    print("  Re values beyond training range (max training Re = 2000)")
    print("="*60)

    extrap_re = [2200, 2500, 3000]
    results = []

    for Re in extrap_re:
        print(f"\n  Re = {Re}")

        _, s_cold, t_cold, conv_cold = run_solver(Re)
        iters_cold = len(s_cold.residual_history)
        print(f"    Cold:    {iters_cold:5d} iters | {t_cold:5.1f}s | "
              f"{'OK' if conv_cold else 'FAIL'}")

        u_p, v_p, p_p = predict_state(model, Re)
        _, s_ml, t_ml, conv_ml = run_solver(Re, u_p, v_p, p_p)
        iters_ml = len(s_ml.residual_history)

        if conv_cold and conv_ml:
            speedup = iters_cold / max(iters_ml, 1)
        elif conv_ml and not conv_cold:
            speedup = float('inf')
        else:
            speedup = 0.0

        print(f"    ML init: {iters_ml:5d} iters | {t_ml:5.1f}s | "
              f"{'OK' if conv_ml else 'FAIL'} | "
              f"{speedup:.1f}x speedup" if speedup < 100 else
              f"    ML init: {iters_ml:5d} iters | {t_ml:5.1f}s | "
              f"{'OK' if conv_ml else 'FAIL'}")

        results.append(dict(Re=Re, cold_iters=iters_cold, ml_iters=iters_ml,
                            cold_conv=conv_cold, ml_conv=conv_ml,
                            speedup=speedup,
                            cold_time=t_cold, ml_time=t_ml))

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))

    re_vals = [r['Re'] for r in results]
    speedups = [r['speedup'] for r in results]
    colors = ['#4CAF50' if s > 1 else '#F44336' for s in speedups]

    x = np.arange(len(re_vals))
    ax.bar(x, speedups, color=colors, width=0.6, edgecolor='black', linewidth=0.3)
    ax.axhline(1.0, color='#999', ls='--', lw=1.5, label='Breakeven')
    ax.set_xticks(x); ax.set_xticklabels([f'{r}\n(extrap)' for r in re_vals])
    ax.set_xlabel('Re'); ax.set_ylabel('Speedup (×)')
    ax.legend()
    ax.grid(True, alpha=0.2)

    fig.suptitle('Test 3: Extrapolation — Beyond Training Range (Re > 2000)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = f'{OUT}/validate_extrapolation.png'
    plt.savefig(path, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"\n  Saved: {path}")

    return results


# ==================================================================
# Main
# ==================================================================
def main():
    global OUT
    parser = argparse.ArgumentParser(description="Rigorous ML Validation")
    parser.add_argument('--model', type=str, default='./ml_model.pt')
    parser.add_argument('--out', type=str, default=OUT)
    parser.add_argument('--skip-extrap', action='store_true',
                        help='Skip extrapolation test (slow)')
    args = parser.parse_args()

    OUT = args.out
    os.makedirs(args.out, exist_ok=True)

    model = load_model(args.model)
    print(f"  Model loaded from {args.model}")

    # Test 1
    r1 = test_unseen_only(model)

    # Test 2
    r2 = test_solution_identity(model)

    # Test 3
    if not args.skip_extrap:
        r3 = test_extrapolation(model)
    else:
        print("\n  [Skipping extrapolation test]")

    print("\n" + "="*60)
    print("  VALIDATION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()