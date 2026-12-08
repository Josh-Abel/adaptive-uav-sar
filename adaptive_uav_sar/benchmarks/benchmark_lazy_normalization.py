"""Benchmark sequential single-cell Bayesian updates from the project root.

Run: python -m adaptive_uav_sar.benchmark.benchmark_lazy_normalization
"""
import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from adaptive_uav_sar.simulation.detection_model import BeliefMap, explicit_update


def numpy_update_inplace(belief, cell, pd):
    """Fast eager baseline: normalize every cell, without repeated validation."""
    # Since the input is already normalized, only the observed cell is needed
    # to compute Z = 1 - b(c) * P_D. The division still touches every cell.
    z = 1.0 - belief[cell] * pd
    belief[cell] *= 1.0 - pd
    belief /= z
    return belief


def benchmark_case(size, updates, repeats, pd, seed, snapshot_every):
    # Generate one strictly positive prior and one observation sequence per size.
    # Every implementation receives exactly the same failed observations.
    # Random cell visits isolate update performance from UAV routing decisions.
    rng = np.random.default_rng(seed)
    prior = rng.random((size, size)) + 0.01
    prior /= prior.sum()
    cells = [tuple(map(int, c)) for c in rng.integers(0, size, (updates, 2))]
    methods = ('reference', 'numpy_inplace', 'lazy')
    times = {method: [] for method in methods}
    errors = {method: [] for method in methods}

    def run(method, count):
        # Exclude initialization and input copying from update timings.
        state = BeliefMap(prior) if method == 'lazy' else prior.copy()
        start = perf_counter()
        for i, cell in enumerate(cells[:count], 1):
            if method == 'lazy':
                state.update_failure(cell, pd)
            elif method == 'reference':
                state = explicit_update(state, cell, pd)
            else:
                numpy_update_inplace(state, cell, pd)
            # Optional full-map reads model visualization or logging overhead.
            # Eager implementations already have a normalized array available.
            if snapshot_every and i % snapshot_every == 0:
                snapshot = state.normalized_map() if method == 'lazy' else state
                _ = snapshot[0, 0]
        # Include one final normalized posterior for each implementation.
        result = state.normalized_map() if method == 'lazy' else state
        elapsed = perf_counter() - start
        return elapsed, result

    # Warm up each implementation before collecting measurements.
    for method in methods:
        run(method, min(10, updates))

    for repeat in range(repeats):
        # Rotate execution order to reduce systematic timing-order bias.
        order = methods[repeat % len(methods):] + methods[:repeat % len(methods)]
        results = {}
        for method in order:
            elapsed, posterior = run(method, updates)
            times[method].append(elapsed)
            results[method] = posterior
        # Validate outside the timed section. The reference is the existing
        # full-map Bayesian implementation, not a separate approximation.
        for method, posterior in results.items():
            np.testing.assert_allclose(posterior, results['reference'], rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(posterior.sum(), 1.0, rtol=0, atol=1e-10)
            errors[method].append(float(np.max(np.abs(posterior - results['reference']))))

    # Median runtime is less sensitive to occasional scheduling interruptions.
    med = {method: median(times[method]) for method in methods}
    return [dict(size=size, cells=size*size, updates=updates, repeats=repeats,
                 pd=pd, seed=seed, snapshot_every=snapshot_every, method=method,
                 median_seconds=med[method], min_seconds=min(times[method]),
                 max_seconds=max(times[method]), us_per_update=1e6*med[method]/updates,
                 speedup_vs_lazy=med[method]/med['lazy'],
                 max_abs_error=max(errors[method])) for method in methods]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', nargs='+', type=int, default=[32, 128, 256, 512, 1024])
    parser.add_argument('--updates', type=int, default=1000)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--pd', type=float, default=0.8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--snapshot-every', type=int, default=0,
                        help='Materialize the posterior every N updates; 0 means final only.')
    # Save results relative to this script, regardless of
    # the current working directory.
    parser.add_argument(
        '--csv',
        type=Path,
        default=Path(__file__).resolve().parent / 'results' / 'lazy_normalization_results.csv'
    )
    args = parser.parse_args()
    if min(args.sizes) < 2 or args.updates < 1 or args.repeats < 1 or args.snapshot_every < 0 or not 0 <= args.pd < 1 or args.seed < 0:
        parser.error('sizes >= 2, updates/repeats >= 1, snapshot interval/seed >= 0, and 0 <= pd < 1 required')
    rows = []
    print(f'NumPy {np.__version__}; {args.updates} observations, {args.repeats} repeats per size; P_D={args.pd}')
    print(f'{"Grid":>10} {"Method":>15} {"Median (s)":>12} {"us/update":>12} {"/lazy":>10} {"Max error":>12}')
    for size in args.sizes:
        case = benchmark_case(size, args.updates, args.repeats, args.pd, args.seed, args.snapshot_every)
        rows.extend(case)
        for row in case:
            print(f'{size:>4}x{size:<5} {row["method"]:>15} {row["median_seconds"]:12.6f} '
                  f'{row["us_per_update"]:12.3f} {row["speedup_vs_lazy"]:10.2f} {row["max_abs_error"]:12.3e}')
    # Save results only after all numerical comparisons have passed.
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'All posterior checks passed. Results saved to {args.csv}')


if __name__ == '__main__':
    main()
