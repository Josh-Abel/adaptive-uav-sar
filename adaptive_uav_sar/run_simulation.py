"""Run a matched synthetic SAR trial from the adaptive-uav-sar root.

The runner prepares experimental inputs; Simulator owns all search execution.
"""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import argparse
import csv
import json
import math

import numpy as np

from .heatmap_corruption.spatial_displacement import gaussian_mixture_heatmap
from .scenario_preparation import PreparedScenario, prepare_scenario
from .experiment_exports import save_trial_histories
from .simulation.config import SimulationConfig
from .simulation.detection_model import DetectionModel
from .simulation.results import SimulationResult
from .simulation.simulator import Simulator
from .search_strategies.fixed_rank import FixedRankedStrategy
from .search_strategies.adaptive_greedy import AdaptiveGreedyStrategy
from .search_strategies.conventional_coverage import ConventionalCoverageStrategy


@dataclass(frozen=True, eq=False)
class TrialResult:
    """Shared scenario inputs and one result per requested strategy."""
    ground_truth: np.ndarray
    corrupted_prior: np.ndarray
    metadata: dict
    results: tuple[SimulationResult, ...]


def _validate_trial_options(config: SimulationConfig, strategies,
                            floor_epsilon: float) -> tuple[str, ...]:
    """Validate episode-specific settings before executing any strategy."""
    strategies = tuple(strategies)
    supported = {'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7'}
    if not strategies or len(set(strategies)) != len(strategies) or not set(strategies) <= supported:
        raise ValueError('Choose distinct implemented strategies: S1, S2, S3, S4, S5, S6, S7.')
    if config.probability_floor != 0:
        raise ValueError('Use floor_epsilon for S5/S7, not config.probability_floor.')
    if not math.isfinite(floor_epsilon) or not 0 <= floor_epsilon < 1:
        raise ValueError('floor_epsilon must be in [0, 1).')
    return strategies


def run_trial(ground_truth: np.ndarray, config: SimulationConfig,
              sensor: DetectionModel, *, strategies=('S1', 'S2', 'S3'),
              corruption='spatial_displacement', alpha=.5, mode=None,
              target_seed=42, corruption_seed=43, weighting_m=4, weighting_k=2,
              target_position: tuple[int, int] | None = None,
              floor_epsilon=.01, confidence_include_zero_cells=False,
              target_valid_mask: np.ndarray | None = None,
              uav_traversable_mask: np.ndarray | None = None) -> TrialResult:
    """Run one matched trial with optional independent target and UAV masks.

    The config's random_seed controls sensing. Its probability_floor must be
    zero; floor_epsilon is used only for S5/S7. All other config settings are
    shared. Corruption mode defaults depend on the selected corruption family.
    Masks default to all True; unreachable target-valid mass is retained.
    Explicit target_position overrides sampling, including target_seed.
    Any in-bounds target-valid cell is allowed, regardless of probability or reachability.
    """
    strategies = _validate_trial_options(config, strategies, floor_epsilon)
    scenario = prepare_scenario(
        ground_truth, config, corruption=corruption, alpha=alpha, mode=mode,
        corruption_seed=corruption_seed, weighting_m=weighting_m, weighting_k=weighting_k,
        confidence_include_zero_cells=confidence_include_zero_cells,
        target_valid_mask=target_valid_mask, uav_traversable_mask=uav_traversable_mask)
    return run_prepared_trial(scenario, config, sensor, strategies=strategies,
                              target_seed=target_seed, target_position=target_position,
                              floor_epsilon=floor_epsilon)


def resolve_episode_inputs(
    scenario: PreparedScenario, config: SimulationConfig, name: str, floor_epsilon: float,
) -> tuple[np.ndarray, SimulationConfig, FixedRankedStrategy | AdaptiveGreedyStrategy | ConventionalCoverageStrategy]:
    """Resolve the same prior, episode config and fresh policy used by the runner.

    Identity planning may initialize state from these inputs without running a
    search. Keep policy construction and floor assignment in this single place.
    """
    _validate_trial_options(config, (name,), floor_epsilon)
    if name == 'S1':
        prior = scenario.ground_truth
    elif name in ('S4', 'S6'):
        prior = scenario.uniform_prior
    else:
        prior = scenario.corrupted_prior
    episode_config = replace(config, probability_floor=floor_epsilon) if name in ('S5', 'S7') else config
    if name == 'S6':
        policy = ConventionalCoverageStrategy()
    elif name in ('S2', 'S7'):
        policy = FixedRankedStrategy()
    else:
        policy = AdaptiveGreedyStrategy()
    return prior, episode_config, policy


def run_prepared_trial(scenario: PreparedScenario, config: SimulationConfig,
                       sensor: DetectionModel, *, strategies=('S1', 'S2', 'S3'),
                       target_seed=42, target_position: tuple[int, int] | None = None,
                       floor_epsilon=.01) -> TrialResult:
    """Execute independent episodes using already prepared maps and masks."""
    strategies = _validate_trial_options(config, strategies, floor_epsilon)
    scenario.validate_config(config)
    truth = scenario.ground_truth
    corrupted = scenario.corrupted_prior
    valid = scenario.target_valid_mask
    traversable = scenario.uav_traversable_mask
    reachable = scenario.reachable_mask
    # Explicit placements need physical validity, not probability support.
    # Phase 6 eligibility restrictions belong to the experimental target selector.
    if target_position is None:
        if type(target_seed) is not int or target_seed < 0:
            raise ValueError('Target seed must be a nonnegative integer.')
        rng = np.random.default_rng(target_seed)
        index = rng.choice(truth.size, p=truth.ravel())
        target = tuple(map(int, np.unravel_index(index, truth.shape)))
        selection_mode = 'sampled'
    else:
        if (not isinstance(target_position, tuple) or len(target_position) != 2
                or any(type(v) is not int for v in target_position)
                or not all(0 <= v < n for v, n in zip(target_position, truth.shape))):
            raise ValueError('target_position must be an in-bounds (row, column) integer tuple.')
        if not valid[target_position]:
            raise ValueError('Target must be in a valid cell.')
        target = target_position
        selection_mode = 'explicit'

    # The scenario returns a deep copy of its target-independent diagnostics.
    metadata = scenario.metadata
    metadata.update(target_seed=target_seed if selection_mode == 'sampled' else None,
                    target_selection_mode=selection_mode, target_position=target,
                    config=asdict(config), sensor=asdict(sensor), floor_epsilon=floor_epsilon,
                    target_reachable=bool(reachable[target]),
                    pre_floor_target_probability=float(corrupted[target]))
    results = []
    for name in strategies:
        prior, episode_config, policy = resolve_episode_inputs(scenario, config, name, floor_epsilon)
        result = Simulator(episode_config, sensor, policy, name).run(
            prior, target, target_valid_mask=valid, uav_traversable_mask=traversable)
        results.append(result)
    metadata['strategy_metadata'] = {name: strategy_metadata(name) for name in strategies}
    return TrialResult(truth, corrupted, metadata, tuple(results))


def strategy_metadata(name: str) -> dict:
    """Describe the policy's information use, independent of observed outcomes."""
    prior_types = {'S1': 'correct', 'S2': 'corrupted', 'S3': 'corrupted',
                   'S4': 'uniform', 'S5': 'corrupted', 'S6': 'uniform_placeholder',
                   'S7': 'corrupted'}
    return dict(prior_type=prior_types[name],
                uses_probability_for_selection=name != 'S6',
                updates_belief=name in ('S1', 'S3', 'S4', 'S5'),
                belief_is_operational=name != 'S6',
                uses_corrupted_prior=name in ('S2', 'S3', 'S5', 'S7'))


def summary_rows(trial: TrialResult) -> list[dict]:
    """Attach scalar scenario identifiers to the existing result summaries."""
    rows = []
    m = trial.metadata
    for result in trial.results:
        policy_info = strategy_metadata(result.strategy_name)
        uses_corruption = policy_info['uses_corrupted_prior']
        rows.append(dict(**result.summary(), **policy_info, scenario_corruption=m['corruption'],
                         scenario_alpha=m['alpha'], target_seed=m['target_seed'],
                         target_selection_mode=m['target_selection_mode'],
                         corruption_seed=m['corruption_seed'],
                         target_row=m['target_position'][0], target_col=m['target_position'][1],
                         scenario_whole_map_tv=m['whole_map_tv'],
                         pre_floor_zero_support_count=(m['pre_floor_zero_support_count'] if uses_corruption else
                                                       result.initial_zero_support_count),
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


def save_trial(trial: TrialResult, output_dir: Path, *, export_histories: bool = False) -> None:
    """Save scenario maps, settings, scalar metrics and optional compact histories.

    Require a new directory to avoid overwriting another trial's results.
    """
    if type(export_histories) is not bool:
        raise ValueError('export_histories must be a Boolean.')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = summary_rows(trial)
    with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / 'metadata.json').open('w', encoding='utf-8') as f:
        json.dump(_json_safe(trial.metadata), f, indent=2, allow_nan=False)
    # The first result already stores the shared effective masks; no new
    # persistent mask fields are needed on TrialResult.
    first = trial.results[0]
    np.savez_compressed(output_dir / 'scenario_maps.npz', ground_truth=trial.ground_truth,
                        corrupted_prior=trial.corrupted_prior,
                        target_valid_mask=first.target_valid_mask,
                        uav_traversable_mask=first.uav_traversable_mask)
    if export_histories:
        save_trial_histories(trial, output_dir)


# Plot selection is separate from simulation configuration and research settings.
PLOT_TYPES = ('overview', 'belief-evolution', 'diagnostics', 'comparison', 'animation')


def save_trial_plots(trial: TrialResult, output_dir: Path, *, plots,
                     animation_frames: int = 500, animation_fps: int = 20,
                     animation_format: str = 'gif') -> None:
    """Export selected visualizations from existing results to output_dir/plots.

    No simulation, posterior replay or snapshot generation occurs here.
    Existing figures owned by the caller are left open. Each new figure is
    closed after its export, including when a plotting function raises.
    """
    selected = set(plots)
    if not selected <= set(PLOT_TYPES) | {'all'}:
        raise ValueError('Unknown plot type.')
    if not selected:
        return
    if 'all' in selected:
        selected = set(PLOT_TYPES)
    if 'animation' in selected:
        if type(animation_frames) is not int or animation_frames < 2:
            raise ValueError('animation_frames must be an integer >= 2.')
        if type(animation_fps) is not int or animation_fps < 1:
            raise ValueError('animation_fps must be a positive integer.')
        if animation_format not in ('gif', 'mp4'):
            raise ValueError('animation_format must be gif or mp4.')

    # Import the visualization layer only when explicitly requested.
    import matplotlib.pyplot as plt
    from .plots import plot_simulation as plotting

    path = Path(output_dir) / 'plots'
    # Never overwrite an existing visualization export.
    path.mkdir(exist_ok=False)

    def export(function, *args, **kwargs):
        existing = set(plt.get_fignums())
        try:
            # Save synchronously; keep the returned figure/animation alive
            # through export. No interactive windows are opened by the runner.
            return function(*args, show=False, **kwargs)
        finally:
            for number in set(plt.get_fignums()) - existing:
                plt.close(number)

    for result in trial.results:
        name = result.strategy_name
        if 'overview' in selected:
            export(plotting.plot_simulation, result, ground_truth=trial.ground_truth,
                   save_path=path / f'{name}_overview.png')
        if 'belief-evolution' in selected:
            export(plotting.plot_belief_evolution, result,
                   save_path=path / f'{name}_belief_evolution.png')
        if 'diagnostics' in selected:
            export(plotting.plot_search_diagnostics, result,
                   save_path=path / f'{name}_diagnostics.png')
        if 'animation' in selected:
            export(plotting.animate_simulation, result, fps=animation_fps,
                   max_frames=animation_frames,
                   save_path=path / f'{name}_animation.{animation_format}')
    if 'comparison' in selected:
        export(plotting.plot_trial_comparison, trial,
               save_path=path / 'strategy_comparison.png',
               metrics_save_path=path / 'strategy_metrics.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, default=100, help='Synthetic square map size')
    parser.add_argument('--truth-npy', type=Path, help='Optional custom synthetic truth map')
    parser.add_argument('--target-valid-mask-npy', type=Path, help='Optional Boolean target-validity mask')
    parser.add_argument('--uav-traversable-mask-npy', type=Path, help='Optional Boolean UAV traversability mask')
    parser.add_argument('--invalid-cells-as-obstacles', action='store_true')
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
    parser.add_argument('--target-position', nargs=2, type=int, metavar=('ROW', 'COL'),
                        help='Explicit zero-based target coordinates; overrides target sampling')
    parser.add_argument('--corruption-seed', type=int, default=43)
    parser.add_argument('--sensor-seed', type=int, default=44)
    parser.add_argument('--floor-epsilon', type=float, default=.01)
    parser.add_argument('--no-transit-sensing', action='store_true')
    parser.add_argument('--no-transit-updates', action='store_true')
    parser.add_argument('--no-sweep-snapshots', action='store_true')
    parser.add_argument('--snapshot-interval', type=int)
    parser.add_argument('--no-belief-checkpoints', action='store_true')
    parser.add_argument('--log-belief-entropy', action='store_true')
    parser.add_argument('--export-histories', action='store_true',
                        help='Export compact belief and region histories; requires --output-dir')
    parser.add_argument('--output-dir', type=Path, help='Optional NEW directory for trial files')
    parser.add_argument('--plots', nargs='+', choices=(*PLOT_TYPES, 'all'), default=(),
                        help='Optional plot exports (all includes animation); requires --output-dir')
    parser.add_argument('--animation-frames', type=int, default=500)
    parser.add_argument('--animation-fps', type=int, default=20)
    parser.add_argument('--animation-format', choices=['gif', 'mp4'], default='gif')
    args = parser.parse_args()
    if args.export_histories and args.output_dir is None:
        parser.error('--export-histories requires --output-dir')
    if args.no_belief_checkpoints and args.log_belief_entropy:
        parser.error('--log-belief-entropy requires belief checkpoints')
    if args.plots and args.output_dir is None:
        parser.error('--plots requires --output-dir')
    if 'animation' in args.plots or 'all' in args.plots:
        if args.animation_frames < 2 or args.animation_fps < 1:
            parser.error('Animation requires at least 2 frames and positive fps')
        if args.animation_format == 'mp4':
            from matplotlib.animation import writers
            if not writers.is_available('ffmpeg'):
                parser.error('MP4 export requires FFmpeg; use GIF instead')
    if args.truth_npy is None and args.size < 2:
        parser.error('--size must be at least 2 for the synthetic helper')
    config = SimulationConfig(search_budget=args.budget, regions_per_axis=args.regions,
                              random_seed=args.sensor_seed,
                              invalid_cells_as_obstacles=args.invalid_cells_as_obstacles,
                              detect_during_transit=not args.no_transit_sensing,
                              update_belief_during_transit=not (args.no_transit_sensing or args.no_transit_updates),
                              snapshot_after_sweep=not args.no_sweep_snapshots,
                              belief_snapshot_interval=args.snapshot_interval,
                              log_belief_checkpoints=not args.no_belief_checkpoints,
                              log_belief_entropy=args.log_belief_entropy)
    truth = (np.load(args.truth_npy, allow_pickle=False) if args.truth_npy is not None
             else gaussian_mixture_heatmap(args.size))
    valid = (np.load(args.target_valid_mask_npy, allow_pickle=False)
             if args.target_valid_mask_npy is not None else None)
    traversable = (np.load(args.uav_traversable_mask_npy, allow_pickle=False)
                   if args.uav_traversable_mask_npy is not None else None)
    trial = run_trial(truth, config, DetectionModel(args.pd), strategies=args.strategies,
                      corruption=args.corruption, alpha=args.alpha, mode=args.mode,
                      target_seed=args.target_seed, corruption_seed=args.corruption_seed,
                      target_position=tuple(args.target_position) if args.target_position is not None else None,
                      weighting_m=args.weighting_m, weighting_k=args.weighting_k,
                      floor_epsilon=args.floor_epsilon,
                      confidence_include_zero_cells=args.confidence_include_zero_cells,
                      target_valid_mask=valid, uav_traversable_mask=traversable)
    print(f"Target: {trial.metadata['target_position']} | map: {truth.shape} | "
          f"corruption: {args.corruption} | alpha: {args.alpha} | TV: {trial.metadata['whole_map_tv']:.4f}")
    print(f"{'Strategy':<10} {'Termination':<25} {'Distance':>10} {'Obs':>8} {'Sweeps':>8} {'Coverage':>10}")
    for r in trial.results:
        print(f'{r.strategy_name:<10} {r.termination_reason.value:<25} {r.distance_traveled:10.2f} '
              f'{r.observation_count:8d} {r.completed_sweeps:8d} {r.coverage_fraction:10.2%}')
    if args.output_dir is not None:
        if args.export_histories:
            save_trial(trial, args.output_dir, export_histories=True)
        else:
            save_trial(trial, args.output_dir)
        print(f'Saved trial to {args.output_dir}')
        if args.plots:
            if not (config.snapshot_after_sweep or config.belief_snapshot_interval):
                print('Belief logging disabled: plots will use the available initial belief only.')
            save_trial_plots(trial, args.output_dir, plots=args.plots,
                             animation_frames=args.animation_frames,
                             animation_fps=args.animation_fps,
                             animation_format=args.animation_format)
            print(f'Saved plots to {args.output_dir / "plots"}')


if __name__ == '__main__':
    main()
