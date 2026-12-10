"""Noninteractive tests of post-episode visualization."""
from collections import Counter
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
import numpy as np

from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.simulation.simulator import Simulator
from adaptive_uav_sar.simulation.region_sweep import partition_regions
from adaptive_uav_sar.search_strategies.fixed_rank import FixedRankedStrategy
from adaptive_uav_sar.search_strategies.adaptive_greedy import AdaptiveGreedyStrategy
from adaptive_uav_sar.plots.plot_simulation import (
    plot_simulation, _observation_count_map, _region_sweep_counts,
    _sweep_boundaries, plot_belief_evolution, _select_snapshots,
    animate_simulation, _animation_frames,
    plot_trial_comparison, plot_search_diagnostics, _coverage_history, _target_diagnostics, _regional_probability_history,
)


class TestPlotSimulation(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def run_episode(self, *, logging=True, obstacles=False, pd=0, budget=30, adaptive=False):
        valid = np.ones((4, 6), dtype=bool)
        valid[0, 1] = False
        traversable = np.ones_like(valid)
        if obstacles:
            traversable[:, 3] = False
        prior = valid.astype(float) / valid.sum()
        config = SimulationConfig(regions_per_axis=2, start_position=(0, 0),
                                  search_budget=budget, snapshot_after_sweep=logging)
        strategy = AdaptiveGreedyStrategy() if adaptive else FixedRankedStrategy()
        return Simulator(config, DetectionModel(pd), strategy).run(
            prior, (3, 5), target_valid_mask=valid, uav_traversable_mask=traversable)

    def test_rectangular_coordinates(self):
        # Row/column positions and region boundaries match rectangular geometry.
        r = self.run_episode()
        fig = plot_simulation(r, show=False)
        ax = fig.axes[1]
        self.assertEqual(ax.get_xlim(), (-.5, 5.5))
        self.assertEqual(ax.get_ylim(), (3.5, -.5))
        np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[5, 3]])
        self.assertTrue(any(np.allclose(line.get_xdata(), [2.5, 2.5]) for line in ax.lines))

    def test_observation_counts(self):
        # Count all observations, including invalid cells and repeated visits.
        r = self.run_episode(budget=100)
        counts = _observation_count_map(r)
        self.assertEqual(counts.sum(), r.observation_count)
        self.assertGreater(counts.max(), 1)
        self.assertGreater(counts[0, 1], 0)
        np.testing.assert_array_equal(counts, _observation_count_map(r, 'transit') + _observation_count_map(r, 'sweep'))
        with self.assertRaises(ValueError):
            _observation_count_map(r, 'other')

    def test_sweep_counts(self):
        # Count completed visits only, including repeated sweeps.
        r = self.run_episode(budget=100)
        counts = _region_sweep_counts(r, partition_regions((4, 6), 2))
        self.assertEqual(counts.sum(), r.completed_sweeps)
        self.assertGreater(counts.max(), 1)
        for i, count in enumerate(counts):
            self.assertEqual(count, r.regions_completed.count(i))

    def test_shared_scale_and_invalid_mask(self):
        # Shared scales preserve absolute probability; invalidity is explicit.
        r = self.run_episode(adaptive=True)
        fig = plot_simulation(r, ground_truth=r.initial_belief, show=False)
        images = [ax.images[0] for ax in fig.axes[:3]]
        self.assertTrue(all(im.norm is images[0].norm for im in images))
        self.assertTrue(images[0].get_array().mask[0, 1])
        self.assertFalse(images[0].get_array().mask[0, 0])

    def test_independent_scale(self):
        # Independent scaling uses separate normalization objects.
        r = self.run_episode()
        fig = plot_simulation(r, shared_scale=False, show=False)
        self.assertIsNot(fig.axes[1].images[0].norm, fig.axes[2].images[0].norm)

    def test_disabled_logging(self):
        # Missing ground truth and final snapshot produce explicit placeholders.
        r = self.run_episode(logging=False)
        fig = plot_simulation(r, show=False)
        self.assertFalse(fig.axes[0].images)
        self.assertFalse(fig.axes[2].images)
        self.assertIn('disabled', fig.axes[2].texts[0].get_text())

    def test_trajectory_segments(self):
        # Each phase draws exactly the executed segments in column/row order.
        r = self.run_episode()
        fig = plot_simulation(r, show=False)
        collections = [c for c in fig.axes[3].collections if isinstance(c, LineCollection)]
        for c in collections:
            expected = [[e.start[::-1], e.end[::-1]] for e in r.movements if e.phase == c.get_label().lower()]
            np.testing.assert_array_equal(c.get_segments(), expected)
        self.assertEqual(sum(len(c.get_segments()) for c in collections), len(r.movements))

    def test_trajectory_order_markers(self):
        # Each nonempty transit and sweep gets one directional arrow; widths stay constant.
        r = self.run_episode(budget=100)
        fig = plot_simulation(r, show=False)
        ax = fig.axes[3]
        boundaries = list(_sweep_boundaries(r, partition_regions((4, 6), 2)))
        arrows = Counter(p.get_label() for p in ax.patches if isinstance(p, FancyArrowPatch))
        previous = 0
        transits = sweeps = 0
        for n, first, last, complete in boundaries:
            transits += first.total_distance > previous
            sweeps += last.total_distance > first.total_distance
            previous = last.total_distance
        transits += r.distance_traveled > previous
        self.assertEqual(arrows['Transit direction'], transits)
        self.assertEqual(arrows['Sweep direction'], sweeps)
        for c in ax.collections:
            if isinstance(c, LineCollection):
                np.testing.assert_allclose(c.get_linewidths(), 1.05)
        labels = ', '.join(t.get_text().replace('\n', ', ') for t in ax.texts).split(', ')
        for n, _, _, complete in boundaries:
            self.assertIn(f'S{n}', labels)
            self.assertIn(f'E{n}' if complete else f'E{n}*', labels)

    def test_sweep_boundaries_without_logging(self):
        # Reconstruction works without snapshots and agrees with recorded sweep snapshots.
        r = self.run_episode(budget=100)
        other = self.run_episode(budget=100, logging=False)
        regions = partition_regions((4, 6), 2)
        actual = list(_sweep_boundaries(other, regions))
        snapshots = [s for s in r.belief_history if s.reason == 'sweep']
        self.assertEqual(len(snapshots), sum(b[3] for b in actual))
        for (_, first, last, complete), snapshot in zip(actual, snapshots):
            self.assertTrue(complete)
            self.assertEqual(last.index + 1, snapshot.observation_count)
            self.assertEqual(last.position, snapshot.position)
            self.assertEqual(last.total_distance, snapshot.total_distance)
            self.assertEqual(first.position, regions[snapshot.region_id].entry)

    def test_single_cell_sweep_has_labels_but_no_sweep_arrow(self):
        # A stationary completed sweep must not invent a movement direction.
        cfg = SimulationConfig(regions_per_axis=2, start_position=(0, 0), search_budget=2)
        r = Simulator(cfg, DetectionModel(1), FixedRankedStrategy()).run(np.full((2, 2), .25), (0, 0))
        fig = plot_simulation(r, show=False)
        self.assertEqual({t.get_text() for t in fig.axes[3].texts}, {'S1', 'E1'})
        self.assertFalse(any(isinstance(p, FancyArrowPatch) for p in fig.axes[3].patches))

    def test_interrupted_transit_no_sweep_labels(self):
        # A hit during transit does not mark the destination sweep as started.
        cfg = SimulationConfig(regions_per_axis=1, start_position=(1, 1))
        r = Simulator(cfg, DetectionModel(1), FixedRankedStrategy()).run(np.full((3, 3), 1/9), (1, 1))
        fig = plot_simulation(r, show=False)
        self.assertFalse(fig.axes[3].texts)
        self.assertFalse(any(isinstance(p, FancyArrowPatch) for p in fig.axes[3].patches))

    def test_obstacle_layers(self):
        # Blocked cells, disconnected free cells and invalid targets are distinct.
        r = self.run_episode(obstacles=True)
        fig = plot_simulation(r, show_unreachable=True, show=False)
        layers = fig.axes[3].images
        self.assertEqual(len(layers), 3)
        np.testing.assert_array_equal(~layers[0].get_array().mask, ~r.target_valid_mask)
        np.testing.assert_array_equal(~layers[1].get_array().mask, ~r.uav_traversable_mask)
        expected = np.zeros((4, 6), dtype=bool)
        expected[:, 4:] = True
        np.testing.assert_array_equal(~layers[2].get_array().mask, expected)
        self.assertGreater(r.initial_belief[:, 3].sum(), 0)

    def test_reachability_optional(self):
        # Avoid BFS when not requested; compute once when requested.
        r = self.run_episode(obstacles=True)
        from adaptive_uav_sar.simulation.pathfinding import reachable_cells
        with patch('adaptive_uav_sar.plots.plot_simulation.reachable_cells', wraps=reachable_cells) as bfs:
            plot_simulation(r, show=False, show_trajectory_order=False)
            bfs.assert_not_called()
            plot_simulation(r, show_unreachable=True, show=False)
            bfs.assert_called_once()

    def test_partial_sweep(self):
        # An interrupted selection is outlined, not counted as completed.
        r = self.run_episode(budget=1)
        self.assertIsNotNone(r.interrupted_region)
        fig = plot_simulation(r, show=False)
        self.assertEqual(sum(p.get_label() == 'Interrupted region' for p in fig.axes[5].patches), 1)
        self.assertEqual(r.completed_sweeps, 0)

    def test_zero_distance_detection(self):
        # A hit at initial occupancy renders without movement events.
        cfg = SimulationConfig(regions_per_axis=1, start_position=(0, 0))
        r = Simulator(cfg, DetectionModel(1), FixedRankedStrategy()).run(np.full((2, 2), .25), (0, 0))
        self.assertTrue(r.success)
        self.assertEqual(r.distance_traveled, 0)
        fig = plot_simulation(r, show=False)
        self.assertFalse(any(isinstance(c, LineCollection) for c in fig.axes[3].collections))
        self.assertEqual(len(fig.axes[3].collections), 3)

    def test_route_failure(self):
        # A route failure keeps the real partial path and termination label.
        from adaptive_uav_sar.simulation.movement import TransitRouteError
        with patch('adaptive_uav_sar.simulation.simulator.iter_transit_steps', side_effect=TransitRouteError('test')):
            r = self.run_episode()
        self.assertEqual(r.termination_reason.value, 'route_failure')
        fig = plot_simulation(r, show=False)
        self.assertIn('route_failure', fig._supxlabel.get_text())

    def test_export_and_no_mutation(self):
        # Saving renders the figure without modifying maps or histories.
        r = self.run_episode(adaptive=True)
        before = [p.copy() for p in [r.initial_belief, r.final_belief, r.target_valid_mask, r.uav_traversable_mask]]
        events = r.movements
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'overview.png'
            plot_simulation(r, save_path=path, show=False, probability_overlays=True)
            self.assertGreater(path.stat().st_size, 0)
        for a, b in zip(before, [r.initial_belief, r.final_belief, r.target_valid_mask, r.uav_traversable_mask]):
            np.testing.assert_array_equal(a, b)
        self.assertIs(events, r.movements)

    def test_invalid_truth(self):
        # Reject a mismatched truth map rather than silently normalizing it.
        r = self.run_episode()
        with self.assertRaises(ValueError):
            plot_simulation(r, ground_truth=np.ones((2, 2)), show=False)

    def test_hide_target(self):
        # Target markers and target probability metrics are optional.
        r = self.run_episode()
        fig = plot_simulation(r, show_target=False, show=False)
        self.assertGreaterEqual(len(fig.axes[3].collections), 2 + len(set(e.phase for e in r.movements)))
        self.assertNotIn('Target probability', fig._supxlabel.get_text())

    def test_disable_order_markers(self):
        # Order labels can be disabled when a cleaner path view is preferred.
        r = self.run_episode()
        fig = plot_simulation(r, show=False, show_trajectory_order=False)
        ax = fig.axes[3]
        self.assertFalse(any(t.get_text().isdigit() for t in ax.texts))
        self.assertFalse(any(isinstance(p, FancyArrowPatch) for p in ax.patches))
        self.assertFalse(ax.texts)
        self.assertNotIn('Sweep starts and ends', ax.get_title())


    def test_evolution_default_selection(self):
        # Automatic selection preserves endpoints and references actual maps.
        r = self.run_episode(budget=100, adaptive=True, pd=.8)
        selected = _select_snapshots(r.belief_history, max_snapshots=4)
        self.assertIs(selected[0], r.belief_history[0])
        self.assertIs(selected[-1], r.belief_history[-1])
        self.assertLessEqual(len(selected), 4)
        self.assertEqual([s.total_distance for s in selected], sorted(s.total_distance for s in selected))
        fig = plot_belief_evolution(r, max_snapshots=4, show=False)
        axes = [ax for ax in fig.axes if ax.images and ax.get_title()]
        self.assertEqual(len(axes), len(selected))
        for ax, s in zip(axes, selected):
            np.testing.assert_array_equal(ax.images[0].get_array().data, s.belief)
            self.assertIs(ax.images[0].norm, axes[0].images[0].norm)
            self.assertIn(f'Observations: {s.observation_count}', ax.get_title())
            self.assertTrue(ax.images[0].get_array().mask[0, 1])
            np.testing.assert_array_equal(ax.collections[-1].get_offsets(), [s.position[::-1]])

    def test_evolution_explicit_selection(self):
        # Explicit indices and sweep numbers select exact recorded snapshots.
        r = self.run_episode(budget=100)
        h = r.belief_history
        selected = _select_snapshots(h, snapshot_indices=[len(h)-1, 0, 0])
        self.assertIs(selected[0], h[0])
        self.assertIs(selected[1], h[-1])
        selected = _select_snapshots(h, sweep_numbers=[2, 0, 1])
        self.assertEqual([s.completed_sweeps for s in selected], [0, 1, 2])
        self.assertEqual([s.reason for s in selected], ['initial', 'sweep', 'sweep'])
        for kwargs in ({'snapshot_indices': [-1]}, {'sweep_numbers': [999]},
                       {'max_snapshots': 1}, {'snapshot_indices': [0], 'sweep_numbers': [0]}):
            with self.assertRaises(ValueError):
                _select_snapshots(h, **kwargs)

    def test_evolution_coincident_snapshots(self):
        # Prefer sweep metadata for coincident interval/sweep records automatically.
        cfg = SimulationConfig(regions_per_axis=1, start_position=(0, 0),
                               search_budget=10, belief_snapshot_interval=1)
        r = Simulator(cfg, DetectionModel(0), FixedRankedStrategy()).run(np.full((2, 2), .25), (1, 1))
        h = r.belief_history
        pairs = [(i, i+1) for i in range(len(h)-1) if h[i].reason == 'interval'
                 and h[i+1].reason == 'sweep']
        self.assertTrue(pairs)
        i, j = pairs[0]
        self.assertEqual(h[i].observation_count, h[j].observation_count)
        explicit = _select_snapshots(h, snapshot_indices=[i,j])
        self.assertEqual([s.reason for s in explicit], ['interval','sweep'])
        automatic = _select_snapshots(h, max_snapshots=100)
        self.assertFalse(any(s is h[i] for s in automatic))
        self.assertTrue(any(s is h[j] for s in automatic))

    def test_evolution_disabled_logging(self):
        # No final map is invented when belief logging is disabled.
        r = self.run_episode(logging=False)
        fig = plot_belief_evolution(r, show=False)
        self.assertIn('unavailable', fig._supxlabel.get_text())
        np.testing.assert_array_equal(fig.axes[0].images[0].get_array().data, r.initial_belief)
        self.assertEqual(sum(bool(ax.images) and bool(ax.get_title()) for ax in fig.axes), 1)

    def test_evolution_zero_distance(self):
        # A detection at the starting cell retains both endpoint snapshots.
        cfg = SimulationConfig(regions_per_axis=1, start_position=(0, 0))
        r = Simulator(cfg, DetectionModel(1), FixedRankedStrategy()).run(np.full((2, 2), .25), (0, 0))
        selected = _select_snapshots(r.belief_history)
        self.assertEqual([s.reason for s in selected], ['initial','final'])
        fig = plot_belief_evolution(r, shared_scale=False, show=False)
        self.assertIsNot(fig.axes[0].images[0].norm, fig.axes[1].images[0].norm)
        self.assertIn('detected', fig.axes[1].get_title())

    def test_evolution_export_obstacles_and_visibility(self):
        # Overlay masks without altering saved probabilities, and hide markers.
        r = self.run_episode(obstacles=True, adaptive=True, pd=.8)
        before = [s.belief.copy() for s in r.belief_history]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'evolution.png'
            fig = plot_belief_evolution(r, max_snapshots=2, show_target=False, show_uav=False,
                                        show_obstacles=True, show_unreachable=True, save_path=path, show=False)
            self.assertGreater(path.stat().st_size, 0)
        self.assertFalse(fig.axes[0].collections)
        self.assertEqual(len(fig.axes[0].images), 3)
        self.assertGreater(r.initial_belief[:, 3].sum(), 0)
        for old, s in zip(before, r.belief_history):
            np.testing.assert_array_equal(old, s.belief)

    def test_evolution_fixed_prior(self):
        # Fixed-ranked snapshots preserve the unchanged operational prior.
        r = self.run_episode(budget=100)
        for s in _select_snapshots(r.belief_history):
            np.testing.assert_allclose(s.belief, r.initial_belief)

    def test_diagnostic_coverage(self):
        # Coverage counts unique valid observations, not movement or revisits.
        r = self.run_episode(budget=100)
        x, y = _coverage_history(r)
        self.assertEqual(x[-1], r.distance_traveled)
        self.assertEqual(y[-1], r.coverage_fraction)
        self.assertTrue(np.all(np.diff(y) >= 0))
        for distance in np.unique(x):
            seen = {e.position for e in r.observations if e.total_distance <= distance
                    and r.target_valid_mask[e.position]}
            self.assertAlmostEqual(y[x == distance][-1], len(seen)/r.target_valid_mask.sum())

    def test_diagnostic_regional_mass(self):
        # Regional mass retains inaccessible cells and matches saved maps.
        r = self.run_episode(obstacles=True, adaptive=True, pd=.8)
        regions = partition_regions(r.initial_belief.shape, 2)
        x, masses = _regional_probability_history(r, regions)
        np.testing.assert_allclose(masses.sum(axis=1), 1)
        for i, snap in enumerate(r.belief_history):
            self.assertEqual(x[i], snap.total_distance)
            np.testing.assert_allclose(masses[i], [snap.belief[g.slices].sum() for g in regions])
        self.assertGreater(masses[-1, 1], 0)

    def test_diagnostic_target_opportunities(self):
        # Distinguish misses, hits, and physically unreachable targets.
        from adaptive_uav_sar.simulation.pathfinding import reachable_cells
        r = self.run_episode(obstacles=True)
        mask = reachable_cells((0,0), r.uav_traversable_mask)
        self.assertEqual(_target_diagnostics(r, mask), dict(attempts=0, misses=0, first_distance=None, reachable=False))
        r = self.run_episode(budget=100)
        target = _target_diagnostics(r, None)
        self.assertGreater(target['attempts'], 0)
        self.assertEqual(target['attempts'], target['misses'])
        cfg = SimulationConfig(regions_per_axis=1, start_position=(0,0))
        r = Simulator(cfg, DetectionModel(1), FixedRankedStrategy()).run(np.full((2,2), .25), (0,0))
        self.assertEqual(_target_diagnostics(r, None), dict(attempts=1, misses=0, first_distance=0., reachable=True))
        fig = plot_search_diagnostics(r, show=False)
        self.assertEqual(fig.axes[0].lines[0].get_ydata()[-1], .25)

    def test_diagnostic_delta_and_sequence(self):
        # Render signed belief change and the true completed/interrupted sequence.
        r = self.run_episode(adaptive=True, pd=.8, budget=30)
        fig = plot_search_diagnostics(r, show=False)
        np.testing.assert_allclose(fig.axes[4].images[0].get_array().data, r.final_belief-r.initial_belief)
        np.testing.assert_array_equal(fig.axes[3].lines[0].get_ydata(), r.regions_completed)
        if r.interrupted_region is not None:
            self.assertEqual(fig.axes[3].lines[1].get_ydata()[0], r.interrupted_region)
        norm = fig.axes[4].images[0].norm
        self.assertEqual(norm.vmin, -norm.vmax)

    def test_diagnostic_disabled_logging(self):
        # Without logging, only recorded scalar endpoints and initial regional mass exist.
        r = self.run_episode(logging=False, adaptive=True, pd=.8)
        fig = plot_search_diagnostics(r, show=False)
        np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(), [r.initial_target_probability,r.final_target_probability])
        self.assertTrue(all(len(line.get_xdata()) == 1 for line in fig.axes[2].lines))
        self.assertFalse(fig.axes[4].images)

    def test_diagnostic_explicit_regions_and_hidden_target(self):
        # Explicit IDs override the limit; hiding target removes privileged diagnostics.
        r = self.run_episode()
        fig = plot_search_diagnostics(r, max_regions=1, region_ids=[2,0,2], show_target=False, show=False)
        self.assertEqual([line.get_label() for line in fig.axes[2].lines], ['R2','R0'])
        self.assertFalse(fig.axes[1].lines)
        self.assertNotIn('Target probability:', fig.axes[5].texts[0].get_text())
        with self.assertRaises(ValueError):
            plot_search_diagnostics(r, region_ids=[4], show=False)

    def test_diagnostic_fixed_and_export(self):
        # Fixed belief has no material change, and plotting/export preserves maps.
        r = self.run_episode()
        before = r.initial_belief.copy()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'diagnostics.png'
            fig = plot_search_diagnostics(r, save_path=path, show=False)
            self.assertGreater(path.stat().st_size, 0)
        np.testing.assert_allclose(fig.axes[4].images[0].get_array().data, 0, atol=1e-15)
        np.testing.assert_array_equal(before, r.initial_belief)

    def comparison_trial(self):
        from adaptive_uav_sar.run_simulation import TrialResult
        from dataclasses import replace
        fixed = replace(self.run_episode(budget=30), strategy_name='S2')
        adaptive = replace(self.run_episode(budget=30, adaptive=True), strategy_name='S3')
        return TrialResult(fixed.initial_belief, fixed.initial_belief, {}, (fixed, adaptive))

    def test_comparison_shared_scales(self):
        # Probability and observation scales are shared across strategy rows.
        trial = self.comparison_trial()
        fig, metrics = plot_trial_comparison(trial, show=False)
        images = [fig.axes[i].images[0] for i in (0,1,2,4,5,6)]
        self.assertTrue(all(im.norm is images[0].norm for im in images))
        self.assertIs(fig.axes[3].images[0].norm, fig.axes[7].images[0].norm)
        np.testing.assert_array_equal(fig.axes[5].images[0].get_array().data, trial.results[1].initial_belief)

    def test_comparison_curves(self):
        # Each curve ends at its actual recorded distance and coverage.
        trial = self.comparison_trial()
        _, fig = plot_trial_comparison(trial, show=False)
        for i, r in enumerate(trial.results):
            line = fig.axes[0].lines[2*i]
            self.assertEqual(line.get_xdata()[-1], r.distance_traveled)
            self.assertEqual(line.get_ydata()[-1], r.coverage_fraction)
            self.assertEqual(fig.axes[1].lines[i].get_linestyle(), 'None')
        self.assertEqual(fig.axes[0].get_xlim(), fig.axes[1].get_xlim())

    def test_comparison_missing_history(self):
        # Unlogged final maps remain unavailable; scalar endpoints are shown.
        from dataclasses import replace
        trial = self.comparison_trial()
        results = tuple(replace(r, belief_history=()) for r in trial.results)
        fig, metrics = plot_trial_comparison(replace(trial, results=results), show=False)
        self.assertFalse(fig.axes[2].images)
        self.assertFalse(fig.axes[6].images)
        self.assertEqual(len(metrics.axes[1].lines[0].get_xdata()), 2)

    def test_comparison_selection_and_hidden_target(self):
        # Select/reorder rows and hide target-specific markers and traces.
        trial = self.comparison_trial()
        fig, metrics = plot_trial_comparison(trial, strategies=['S3'], show_target=False, show=False)
        self.assertIn('S3', fig.axes[0].get_title())
        self.assertFalse(fig.axes[0].collections)
        self.assertFalse(metrics.axes[1].lines)
        with self.assertRaises(ValueError):
            plot_trial_comparison(trial, strategies=['unknown'], show=False)

    def test_comparison_reject_mismatch(self):
        # A different target invalidates the matched scenario comparison.
        from dataclasses import replace
        trial = self.comparison_trial()
        with self.assertRaises(ValueError):
            plot_trial_comparison(replace(trial, results=(trial.results[0], replace(trial.results[1], target_position=(0,0)))), show=False)

    def test_comparison_export_and_no_mutation(self):
        # Both figures save, and source belief maps remain unchanged.
        trial = self.comparison_trial()
        before = [r.initial_belief.copy() for r in trial.results]
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/'spatial.png', Path(d)/'metrics.png'
            plot_trial_comparison(trial, save_path=a, metrics_save_path=b, show=False)
            self.assertGreater(a.stat().st_size, 0)
            self.assertGreater(b.stat().st_size, 0)
        for r, old in zip(trial.results, before):
            np.testing.assert_array_equal(r.initial_belief, old)

    def test_animation_frame_selection(self):
        # Sample only executed distances, preserving pre-search and terminal states.
        r = self.run_episode(budget=100, adaptive=True)
        frames = _animation_frames(r, 9)
        self.assertEqual(len(frames), 9)
        self.assertEqual(frames[0][:3], (0., 0, 0))
        self.assertEqual(frames[-1], (r.distance_traveled, len(r.movements),
                                     r.observation_count, len(r.belief_history)-1, True))
        for d, m, n, k, terminal in frames[1:]:
            self.assertEqual(m, sum(e.total_distance <= d for e in r.movements))
            self.assertEqual(n, sum(e.total_distance <= d for e in r.observations))
            if k >= 0:
                self.assertLessEqual(r.belief_history[k].total_distance, d)
                self.assertLessEqual(r.belief_history[k].observation_count, n)
        self.assertEqual(len(_animation_frames(r, 2)), 2)

    def test_animation_zero_distance(self):
        # Initial occupancy and final hit are distinct even at identical distance.
        cfg = SimulationConfig(regions_per_axis=1, start_position=(0,0), belief_snapshot_interval=1)
        r = Simulator(cfg, DetectionModel(1), FixedRankedStrategy()).run(np.full((2,2), .25), (0,0))
        frames = _animation_frames(r, 10)
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0], (0., 0, 0, 0, False))
        self.assertEqual(frames[-1], (0., 0, 1, len(r.belief_history)-1, True))
        a = animate_simulation(r, show=False)
        a._init_draw()
        a._func(frames[-1])
        self.assertIn('detected', a._fig.axes[1].get_title())

    def test_animation_artist_replay(self):
        # Rendered segments and belief correspond to the selected event prefix.
        r = self.run_episode(adaptive=True, obstacles=True, budget=50)
        a = animate_simulation(r, max_frames=8, trail_length=3, show_unreachable=True, show=False)
        a._init_draw()
        frames = list(a.new_frame_seq())
        for frame in (frames[-1], frames[2], frames[0], frames[-1]):
            a._func(frame)
            d, m, n, k, terminal = frame
            ax = a._fig.axes[1]
            lines = [c for c in ax.collections if isinstance(c, LineCollection)]
            for j, phase in enumerate(('transit','sweep')):
                expected = [[e.start[::-1], e.end[::-1]] for e in r.movements[:m] if e.phase == phase]
                actual = lines[2*j].get_segments() + lines[2*j+1].get_segments()
                self.assertEqual(len(actual), len(expected))
                for x, y in zip(actual, expected):
                    np.testing.assert_array_equal(x, y)
            expected_belief = r.belief_history[k].belief if k >= 0 else r.initial_belief
            np.testing.assert_array_equal(a._fig.axes[0].images[0].get_array().data, expected_belief)
            position = r.movements[m-1].end if m else r.config.start_position
            np.testing.assert_array_equal(ax.collections[-1].get_offsets(), [position[::-1]])
        self.assertIn(f'Completed sweeps {r.completed_sweeps}', a._fig._supxlabel.get_text())

    def test_animation_no_logging(self):
        # An unavailable posterior is never replaced with an invented update.
        r = self.run_episode(logging=False, adaptive=True)
        a = animate_simulation(r, show=False)
        a._init_draw(); a._func(list(a.new_frame_seq())[-1])
        self.assertIn('No later snapshots', a._fig.axes[0].get_title())
        np.testing.assert_array_equal(a._fig.axes[0].images[0].get_array().data, r.initial_belief)

    def test_animation_route_failure(self):
        # A failed route ends the replay at the recorded position and distance.
        from adaptive_uav_sar.simulation.movement import TransitRouteError
        with patch('adaptive_uav_sar.simulation.simulator.iter_transit_steps', side_effect=TransitRouteError('test')):
            r = self.run_episode()
        a = animate_simulation(r, show=False)
        a._init_draw(); a._func(list(a.new_frame_seq())[-1])
        self.assertIn('route failure', a._fig.axes[1].get_title())
        self.assertEqual(list(a.new_frame_seq())[-1][0], r.distance_traveled)

    def test_animation_gif_export_and_validation(self):
        # Export real GIF frames and reject invalid rendering arguments.
        from PIL import Image
        r = self.run_episode(budget=4)
        before = r.initial_belief.copy()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'replay.gif'
            a = animate_simulation(r, max_frames=4, fps=5, save_path=path, show=False)
            with Image.open(path) as im:
                self.assertEqual(im.format, 'GIF')
                self.assertGreaterEqual(im.n_frames, 2)
            self.assertGreater(path.stat().st_size, 0)
        np.testing.assert_array_equal(before, r.initial_belief)
        for kw in ({'fps':0}, {'max_frames':1}, {'trail_length':0}, {'save_path':'bad.png'}):
            with self.assertRaises(ValueError):
                animate_simulation(r, show=False, **kw)

    def test_outside_region_detour_visualization(self):
        # A real detour leaves region 0, returns, and finishes before region 1 begins.
        # Check the independent expected path, not just agreement between plot helpers.
        from adaptive_uav_sar.simulation.pathfinding import reachable_cells

        mask = np.ones((6, 6), dtype=bool)
        mask[:3, 1] = False
        expected_path = [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1),
                         (3, 2), (2, 2), (1, 2), (0, 2), (0, 3),
                         (0, 4), (0, 5), (1, 5), (1, 4), (1, 3)]
        for logging in (False, True):
            with self.subTest(logging=logging):
                config = SimulationConfig(
                    regions_per_axis=2, start_position=(0, 0), search_budget=14,
                    snapshot_after_sweep=logging)
                r = Simulator(config, DetectionModel(.5), FixedRankedStrategy()).run(
                    np.full((6, 6), 1/36), (0, 1), uav_traversable_mask=mask)
                self.assertEqual(r.trajectory, expected_path)
                self.assertEqual(r.regions_started, (0, 1))
                self.assertEqual(r.regions_completed, (0,))
                self.assertEqual(r.interrupted_region, 1)
                self.assertEqual(r.coverage_fraction, 15/36)
                regions = partition_regions((6, 6), 2)
                boundaries = list(_sweep_boundaries(r, regions, reachable_cells((0, 0), mask)))
                self.assertEqual([(n, f.index, l.index, done) for n, f, l, done in boundaries],
                                 [(1, 0, 8, True), (2, 9, 14, False)])

                fig = plot_simulation(r, show=False)
                ax = fig.axes[3]
                labels = {t.get_text(): tuple(t.xy) for t in ax.texts}
                self.assertEqual(labels, {'S1': (0, 0), 'E1': (2, 0),
                                          'S2': (3, 0), 'E2*': (3, 1)})
                arrows = Counter(p.get_label() for p in ax.patches
                                 if isinstance(p, FancyArrowPatch))
                self.assertEqual(arrows, {'Sweep direction': 2, 'Transit direction': 1})
                lines = {c.get_label(): c for c in ax.collections if isinstance(c, LineCollection)}
                sweep_pairs = list(zip(expected_path[:8], expected_path[1:9]))
                sweep_pairs += list(zip(expected_path[9:-1], expected_path[10:]))
                np.testing.assert_array_equal(lines['Sweep'].get_segments(),
                                              [[a[::-1], b[::-1]] for a, b in sweep_pairs])
                np.testing.assert_array_equal(lines['Transit'].get_segments(), [[[2, 0], [3, 0]]])
                for line in lines.values():
                    np.testing.assert_allclose(line.get_linewidths(), 1.05)
                expected_counts = np.zeros((6, 6), dtype=int)
                for cell in expected_path:
                    expected_counts[cell] += 1
                np.testing.assert_array_equal(fig.axes[4].images[0].get_array(), expected_counts)
                distances, coverage = _coverage_history(r)
                np.testing.assert_allclose(distances, [0] + list(range(15)))
                np.testing.assert_allclose(coverage, np.arange(16)/36)

                # Replay the detour, the completed first sweep, and the interrupted second sweep.
                animation = animate_simulation(r, max_frames=30, show=False)
                animation._init_draw()
                frames = {f[0]: f for f in animation.new_frame_seq() if f[2]}
                for distance, completed in ((4, 0), (8, 1), (14, 1)):
                    frame = frames[distance]
                    animation._func(frame)
                    path_ax = animation._fig.axes[1]
                    np.testing.assert_array_equal(path_ax.collections[-1].get_offsets(),
                                                  [expected_path[distance][::-1]])
                    self.assertIn(f'Completed sweeps {completed}', animation._fig._supxlabel.get_text())
                    self.assertIn(f'Coverage {(distance+1)/36:.1%}', animation._fig._supxlabel.get_text())
                    lines = [c for c in path_ax.collections if isinstance(c, LineCollection)]
                    expected = [[e.start[::-1], e.end[::-1]] for e in r.movements[:distance]
                                if e.phase == 'sweep']
                    np.testing.assert_array_equal(lines[2].get_segments() + lines[3].get_segments(), expected)
                    expected_belief = r.belief_history[frame[3]].belief if frame[3] >= 0 else r.initial_belief
                    np.testing.assert_array_equal(animation._fig.axes[0].images[0].get_array().data,
                                                  expected_belief)
                plt.close('all')

if __name__ == '__main__':
    unittest.main()
