"""Run a matched synthetic SAR trial from the project root.

The runner prepares experimental inputs; Simulator owns all search execution.
"""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import argparse
import csv
import json
import math

import numpy as np

from .heatmap_corruption.spatial_displacement import (
    gaussian_mixture_heatmap, spatial_displacement,
)
from .heatmap_corruption.incorrect_confidence import incorrect_confidence
from .heatmap_corruption.incorrect_relative_weighting import incorrect_relative_weighting
from .simulation.config import SimulationConfig
from .simulation.detection_model import DetectionModel
from .simulation.probability_support import normalize_prior
from .simulation.results import SimulationResult
from .simulation.simulator import Simulator
from .search_strategies.fixed_rank import FixedRankedStrategy
from .search_strategies.adaptive_greedy import AdaptiveGreedyStrategy


@dataclass(frozen=True, eq=False)
class TrialResult:
    """Shared scenario inputs and one result per requested strategy."""
    ground_truth: np.ndarray
    corrupted_prior: np.ndarray
    metadata: dict
    results: tuple[SimulationResult, ...]


def run_trial(ground_truth: np.ndarray, config: SimulationConfig,
              sensor: DetectionModel, *, strategies=('S1', 'S2', 'S3'),
              corruption='spatial_displacement', alpha=.5, mode=None,
              target_seed=42, corruption_seed=43, weighting_m=4, weighting_k=2,
              floor_epsilon=.01, confidence_include_zero_cells=False) -> TrialResult:
    """Run one matched trial on a fully valid, obstacle-free rectangular grid.

    The config's random_seed controls sensing. Its probability_floor must be
    zero; floor_epsilon is used only for S5/S7. All other config settings are
    shared. Corruption mode defaults depend on the selected corruption family.
    """
    strategies = tuple(strategies)
    supported = {'S1', 'S2', 'S3', 'S4', 'S5', 'S7'}
    if not strategies or len(set(strategies)) != len(strategies) or not set(strategies) <= supported:
        raise ValueError('Choose distinct implemented strategies: S1, S2, S3, S4, S5, S7.')
    if config.probability_floor != 0:
        raise ValueError('Use floor_epsilon for S5/S7, not config.probability_floor.')
    if not math.isfinite(floor_epsilon) or not 0 <= floor_epsilon < 1:
        raise ValueError('floor_epsilon must be in [0, 1).')
    for seed in (target_seed, corruption_seed):
        if type(seed) is not int or seed < 0:
            raise ValueError('Target and corruption seeds must be nonnegative integers.')
    truth = normalize_prior(ground_truth)
    config.validate_for_map(truth.shape)
    if config.invalid_cells_as_obstacles:
        raise NotImplementedError('Obstacle-aware experiments are not implemented.')

    # NumPy samples a flattened categorical distribution. Convert the sampled
    # index back to (row, column), never sample from the corrupted map.
    rng = np.random.default_rng(target_seed)
    index = rng.choice(truth.size, p=truth.ravel())
    target = tuple(map(int, np.unravel_index(index, truth.shape)))

    # Each corruption function already returns its achieved severity and other
    # diagnostics. Keep these rather than reimplementing its mathematics.
    if corruption == 'spatial_displacement':
        corrupted, info = spatial_displacement(truth, alpha, mode or 'wrap',
                                               corruption_seed, renormalize=True)
    elif corruption == 'incorrect_confidence':
        if mode is not None:
            raise ValueError('Confidence corruption has no selectable mode.')
        mask = np.ones(truth.shape, dtype=bool) if confidence_include_zero_cells else None
        corrupted, info = incorrect_confidence(truth, alpha, valid_mask=mask)
    elif corruption == 'incorrect_relative_weighting':
        corrupted, info = incorrect_relative_weighting(
            truth, alpha, m=weighting_m, k=weighting_k,
            mode=mode or 'max_tv', seed=corruption_seed)
    else:
        raise ValueError(f'Unknown corruption family: {corruption}')
    # Even crop outputs must have unit mass before entering SimulationState.
    # Do not floor here: SimulationState applies the configured epsilon once.
    corrupted = normalize_prior(corrupted)
    truth.setflags(write=False)
    corrupted.setflags(write=False)

    metadata = dict(corruption=corruption, corruption_info=info, alpha=float(alpha),
                    target_seed=target_seed, corruption_seed=corruption_seed,
                    target_position=target, map_shape=truth.shape,
                    config=asdict(config), sensor=asdict(sensor),
                    floor_epsilon=floor_epsilon,
                    pre_floor_zero_support_count=int(np.count_nonzero(corrupted == 0)),
                    pre_floor_target_probability=float(corrupted[target]),
                    whole_map_tv=float(.5 * np.abs(truth - corrupted).sum()))
    results = []
    for name in strategies:
        # S1 gets the correct prior; S4 starts uniformly; all other implemented
        # experimental policies share the same corrupted map before flooring.
        prior = truth if name == 'S1' else (
            np.full(truth.shape, 1 / truth.size) if name == 'S4' else corrupted)
        episode_config = replace(config, probability_floor=floor_epsilon) if name in ('S5', 'S7') else config
        policy = FixedRankedStrategy() if name in ('S2', 'S7') else AdaptiveGreedyStrategy()
        result = Simulator(episode_config, sensor, policy, name).run(prior, target)
        results.append(result)
    return TrialResult(truth, corrupted, metadata, tuple(results))


def summary_rows(trial: TrialResult) -> list[dict]:
    """Attach scalar scenario identifiers to the existing result summaries."""
    rows = []
    m = trial.metadata
    for result in trial.results:
        uses_corruption = result.strategy_name not in ('S1', 'S4')
        rows.append(dict(**result.summary(), scenario_corruption=m['corruption'],
                         scenario_alpha=m['alpha'], target_seed=m['target_seed'],
                         corruption_seed=m['corruption_seed'],
                         target_row=m['target_position'][0], target_col=m['target_position'][1],
                         uses_corrupted_prior=uses_corruption,
                         scenario_whole_map_tv=m['whole_map_tv'],
                         pre_floor_zero_support_count=(m['pre_floor_zero_support_count'] if uses_corruption else
                                                       int(np.count_nonzero(result.initial_belief == 0))),
                         pre_floor_target_probability=(m['pre_floor_target_probability'] if uses_corruption else
                                                       result.initial_target_probability)))
    return rows


def _json_safe(value):
    """Encode nonfinite diagnostics (e.g. gamma=inf at alpha=1) explicitly."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def save_trial(trial: TrialResult, output_dir: Path) -> None:
    """Save scenario maps, settings and scalar metrics; do not duplicate histories.

    Require a new directory to avoid overwriting another trial's results.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = summary_rows(trial)
    with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / 'metadata.json').open('w', encoding='utf-8') as f:
        json.dump(_json_safe(trial.metadata), f, indent=2, allow_nan=False)
    np.savez_compressed(output_dir / 'scenario_maps.npz', ground_truth=trial.ground_truth,
                        corrupted_prior=trial.corrupted_prior)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, default=100, help='Synthetic square map size')
    parser.add_argument('--truth-npy', type=Path, help='Optional custom synthetic truth map')
    parser.add_argument('--strategies', nargs='+', default=['S1', 'S2', 'S3'])
    parser.add_argument('--corruption', choices=['spatial_displacement', 'incorrect_confidence',
                                                  'incorrect_relative_weighting'], default='spatial_displacement')
    parser.add_argument('--alpha', type=float, default=.5)
    parser.add_argument('--mode', help='Corruption-specific mode (default wrap or max_tv)')
    parser.add_argument('--weighting-m', type=int, default=4)
    parser.add_argument('--weighting-k', type=int, default=2)
    parser.add_argument('--confidence-include-zero-cells', action='store_true')
    parser.add_argument('--regions', type=int, default=5, help='Search regions per axis')
    parser.add_argument('--budget', type=float, default=20_000)
    parser.add_argument('--pd', type=float, default=.8)
    parser.add_argument('--target-seed', type=int, default=42)
    parser.add_argument('--corruption-seed', type=int, default=43)
    parser.add_argument('--sensor-seed', type=int, default=44)
    parser.add_argument('--floor-epsilon', type=float, default=.01)
    parser.add_argument('--no-transit-sensing', action='store_true')
    parser.add_argument('--no-transit-updates', action='store_true')
    parser.add_argument('--no-sweep-snapshots', action='store_true')
    parser.add_argument('--snapshot-interval', type=int)
    parser.add_argument('--output-dir', type=Path, help='Optional NEW directory for trial files')
    args = parser.parse_args()
    if args.truth_npy is None and args.size < 2:
        parser.error('--size must be at least 2 for the synthetic helper')
    config = SimulationConfig(search_budget=args.budget, regions_per_axis=args.regions,
                              random_seed=args.sensor_seed,
                              detect_during_transit=not args.no_transit_sensing,
                              update_belief_during_transit=not (args.no_transit_sensing or args.no_transit_updates),
                              snapshot_after_sweep=not args.no_sweep_snapshots,
                              belief_snapshot_interval=args.snapshot_interval)
    truth = (np.load(args.truth_npy, allow_pickle=False) if args.truth_npy is not None
             else gaussian_mixture_heatmap(args.size))
    trial = run_trial(truth, config, DetectionModel(args.pd), strategies=args.strategies,
                      corruption=args.corruption, alpha=args.alpha, mode=args.mode,
                      target_seed=args.target_seed, corruption_seed=args.corruption_seed,
                      weighting_m=args.weighting_m, weighting_k=args.weighting_k,
                      floor_epsilon=args.floor_epsilon,
                      confidence_include_zero_cells=args.confidence_include_zero_cells)
    print(f"Target: {trial.metadata['target_position']} | map: {truth.shape} | "
          f"corruption: {args.corruption} | alpha: {args.alpha} | TV: {trial.metadata['whole_map_tv']:.4f}")
    print(f"{'Strategy':<10} {'Termination':<25} {'Distance':>10} {'Obs':>8} {'Sweeps':>8} {'Coverage':>10}")
    for r in trial.results:
        print(f'{r.strategy_name:<10} {r.termination_reason.value:<25} {r.distance_traveled:10.2f} '
              f'{r.observation_count:8d} {r.completed_sweeps:8d} {r.coverage_fraction:10.2%}')
    if args.output_dir is not None:
        save_trial(trial, args.output_dir)
        print(f'Saved trial to {args.output_dir}')


if __name__ == '__main__':
    main()
