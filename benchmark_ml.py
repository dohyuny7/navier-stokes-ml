"""
benchmark_ml.py — How many iterations does the ML initialization save?

For each Re, solves the cavity to the same tolerance from three starting points:

    cold          u = v = p = 0
    continuation  the converged solution at 0.9 Re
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
from ml_init import MODEL_PATH, load_model, pack_state, predict_state

OUT = './figures/data/ml_benchmark.json'
UNSEEN_RE = [112, 337, 488, 637, 813, 1137, 1463, 1687]
HISTORY_STRIDE = 20


def relative_difference(a, b):
    """Relative L2 difference of the velocity fields of two grids."""
    a, b = (np.concatenate([g.u.ravel(), g.v.ravel()]) for g in (a, b))
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def benchmark(Re, model_path, N):
    neighbour, _, _ = run_case(0.9 * Re, N)
    prediction = predict_state(load_model(model_path), Re)
    starts = dict(cold=None,
                  continuation=(neighbour.u, neighbour.v, neighbour.p),
                  ml=prediction)

    result, grids = dict(Re=Re), {}
    for name, init in starts.items():
        grids[name], history, _ = run_case(Re, N, init=init)
        result[name] = dict(
            iterations=len(history),
            history=[float(f'{r:.3g}') for r in history[::HISTORY_STRIDE]])
    for name in ('continuation', 'ml'):
        result[name]['difference_from_cold'] = relative_difference(
            grids[name], grids['cold'])

    converged = pack_state(grids['cold'].u, grids['cold'].v, 0 * grids['cold'].p)
    predicted = pack_state(prediction[0], prediction[1], 0 * prediction[2])
    result['ml']['prediction_error'] = float(
        np.linalg.norm(predicted - converged) / np.linalg.norm(converged))
    return result


def main():
    parser = argparse.ArgumentParser(description="Benchmark ML initialization")
    parser.add_argument('--Re', type=int, nargs='+', default=UNSEEN_RE)
    parser.add_argument('--N', type=int, default=128)
    parser.add_argument('--model', default=MODEL_PATH)
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--out', default=OUT)
    args = parser.parse_args()

    n = len(args.Re)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(benchmark, args.Re, [args.model] * n, [args.N] * n))

    print("     Re |   cold | contin. |     ml | vs cold | vs contin. | ml - cold")
    for r in results:
        cold, cont, ml = (r[k]['iterations'] for k in ('cold', 'continuation', 'ml'))
        print(f"  {r['Re']:5d} | {cold:6d} | {cont:7d} | {ml:6d} | {cold/ml:6.1f}x | "
              f"{cont/ml:9.1f}x | {r['ml']['difference_from_cold']:.1e}")

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(dict(tol=TOL, N=args.N, history_stride=HISTORY_STRIDE,
                       results=results), f)
    print(f"  Saved: {args.out}")


if __name__ == "__main__":
    main()
