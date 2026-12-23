"""
benchmark_ml.py — How many iterations does the ML initialization save?

For each Re, solves the cavity to the same tolerance from three starting points:

    cold          u = v = p = 0
    continuation  the converged solution at 0.9 Re
    interpolation linear interpolation between the two nearest solved Re in
                  the training data, with no network
    ml            the network's prediction

The default Re values are not multiples of 25, so none of them are in the
training or validation data. Results go to figures/data/ml_benchmark.json,
which generate_final_figures.py plots.

Usage:
    python benchmark_ml.py
    python benchmark_ml.py --Re 640 910
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

from cases import TOL, run_case
from ml_init import (MODEL_PATH, load_model, load_states,
                     predict_state, unpack_state)

OUT = './figures/data/ml_benchmark.json'
UNSEEN_RE = [112, 337, 488, 637, 813, 1137, 1463, 1687]
HISTORY_STRIDE = 20


def relative_difference(a, b):
    """Relative L2 difference of two (u, v, p) states, velocity only."""
    a, b = velocity(a), velocity(b)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def velocity(state):
    u, v, _ = state
    return np.concatenate([u.ravel(), v.ravel()])


def interpolate(folder, Re, N):
    known, states = load_states(folder)
    i = np.searchsorted(known, Re)
    w = (Re - known[i-1]) / (known[i] - known[i-1])
    return unpack_state((1 - w) * states[i-1] + w * states[i], N)


def benchmark(Re, model_path, data_dir, N):
    neighbour, _, _ = run_case(0.9 * Re, N)
    starts = dict(cold=None,
                  continuation=(neighbour.u, neighbour.v, neighbour.p),
                  interpolation=interpolate(data_dir, Re, N),
                  ml=predict_state(load_model(model_path), Re))

    result, final = dict(Re=Re), {}
    for name, init in starts.items():
        grid, history, _ = run_case(Re, N, init=init)
        final[name] = (grid.u, grid.v, grid.p)
        result[name] = dict(
            iterations=len(history),
            history=[float(f'{r:.3g}') for r in history[::HISTORY_STRIDE]])
        if init is not None:
            result[name].update(
                start_error=relative_difference(init, final['cold']),
                difference_from_cold=relative_difference(final[name], final['cold']))
    return result


def main():
    parser = argparse.ArgumentParser(description="Benchmark ML initialization")
    parser.add_argument('--Re', type=int, nargs='+', default=UNSEEN_RE)
    parser.add_argument('--N', type=int, default=128)
    parser.add_argument('--model', default=MODEL_PATH)
    parser.add_argument('--data', default='./ml_data')
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--out', default=OUT)
    args = parser.parse_args()

    n = len(args.Re)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(benchmark, args.Re, [args.model] * n,
                                [args.data] * n, [args.N] * n))

    names = ['cold', 'continuation', 'interpolation', 'ml']
    print("Iterations to converge\n     Re" + "".join(f"{n:>15}" for n in names)
          + "   ml vs cold (final fields)")
    for r in results:
        print(f"  {r['Re']:5d}" + "".join(f"{r[n]['iterations']:15d}" for n in names)
              + f"   {r['ml']['difference_from_cold']:.1e}")

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(dict(tol=TOL, N=args.N, history_stride=HISTORY_STRIDE,
                       results=results), f)
    print(f"  Saved: {args.out}")


if __name__ == "__main__":
    main()
