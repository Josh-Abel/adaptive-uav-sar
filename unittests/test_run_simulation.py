"""Tests for matched trial preparation, strategy mapping and result exports."""
import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.run_simulation import (run_trial, summary_rows, save_trial,
                                           save_trial_plots, main, run_prepared_trial, prepare_scenario)
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.simulation.probability_support import apply_probability_floor


class TestRunSimulation(unittest.TestCase):
    def make_trial(self, truth=None, **kwargs):
        if truth is None:
            truth = np.arange(1., 17).reshape(4, 4)
        config = SimulationConfig(regions_per_axis=2, search_budget=12,
                                  snapshot_after_sweep=False, random_seed=44)
        return run_trial(truth, config, DetectionModel(.8), **kwargs)

    def test_matched_inputs(self):
        # All strategies share the target and settings, while S2/S3 share the prior.
        trial = self.make_trial()
        a, b, c = trial.results
        self.assertEqual([r.strategy_name for r in trial.results], ['S1', 'S2', 'S3'])
        self.assertEqual(a.target_position, b.target_position)
        self.assertEqual(b.target_position, c.target_position)
        self.assertEqual(a.config, c.config)
        self.assertEqual(a.sensor, b.sensor)
        np.testing.assert_array_equal(a.initial_belief, trial.ground_truth)
        np.testing.assert_array_equal(b.initial_belief, c.initial_belief)
        self.assertEqual(b.bayesian_update_count, 0)

    def test_target_from_truth(self):
        # A point-mass truth determines the target even when corruption moves all mass.
        truth = np.zeros((4, 4)); truth[0, 0] = 1
        trial = self.make_trial(truth, alpha=1)
        self.assertEqual(trial.metadata['target_position'], (0, 0))
        self.assertEqual(trial.corrupted_prior[0, 0], 0)

    def test_corruption_once(self):
        # Corruption is generated once, not separately per policy.
        from adaptive_uav_sar.scenario_preparation import spatial_displacement
        with patch('adaptive_uav_sar.scenario_preparation.spatial_displacement', wraps=spatial_displacement) as fn:
            self.make_trial()
            self.assertEqual(fn.call_count, 1)

    def test_reproducibility(self):
        # Repeating the same seeds reproduces maps, summaries and movement histories.
        a, b = self.make_trial(), self.make_trial()
        np.testing.assert_array_equal(a.corrupted_prior, b.corrupted_prior)
        self.assertEqual(summary_rows(a), summary_rows(b))
        self.assertEqual(a.results[2].movements, b.results[2].movements)
        self.assertEqual(a.results[2].observations, b.results[2].observations)

    def test_target_seed_independence(self):
        # Changing corruption parameters must not change the sampled target.
        a = self.make_trial(alpha=0, corruption_seed=1)
        b = self.make_trial(alpha=1, corruption_seed=2)
        self.assertEqual(a.metadata['target_position'], b.metadata['target_position'])

    def test_zero_alpha(self):
        # Zero corruption preserves the normalized truth for all families.
        for family in ('spatial_displacement', 'incorrect_confidence', 'incorrect_relative_weighting'):
            with self.subTest(family=family):
                t = self.make_trial(corruption=family, alpha=0)
                np.testing.assert_array_equal(t.ground_truth, t.corrupted_prior)
                self.assertEqual(t.metadata['whole_map_tv'], 0)

    def test_corruption_modes(self):
        # Every existing displacement and weighting mode runs with normalized priors.
        for family, modes in [('spatial_displacement', ('wrap', 'crop', 'support')),
                              ('incorrect_relative_weighting', ('max_tv', 'flip', 'random_extreme', 'random_weights'))]:
            for mode in modes:
                with self.subTest(mode=mode):
                    t = self.make_trial(corruption=family, mode=mode)
                    self.assertAlmostEqual(t.corrupted_prior.sum(), 1)
                    self.assertEqual(t.metadata['corruption_info']['mode'], mode)

    def test_floor_and_uniform(self):
        # S4 is uniform; S5/S7 share a floor-adjusted prior applied exactly once.
        truth = np.zeros((4, 4)); truth[:2, :2] = .25
        t = self.make_trial(truth, strategies=('S2', 'S3', 'S4', 'S5', 'S7'), floor_epsilon=.2)
        fixed, adaptive, uniform, floored, fixed_floor = t.results
        np.testing.assert_array_equal(uniform.initial_belief, np.full((4, 4), 1/16))
        expected = apply_probability_floor(t.corrupted_prior, .2)
        np.testing.assert_allclose(floored.initial_belief, expected)
        np.testing.assert_array_equal(floored.initial_belief, fixed_floor.initial_belief)
        self.assertEqual(fixed_floor.bayesian_update_count, 0)
        self.assertEqual(adaptive.config.probability_floor, 0)
        self.assertEqual(floored.initial_zero_support_count, 0)
        self.assertGreater(t.metadata['pre_floor_zero_support_count'], 0)

    def test_confidence_mask(self):
        # Negative confidence alpha can restore support only when explicitly requested.
        truth = np.zeros((4, 4)); truth[0, 0] = 1
        a = self.make_trial(truth, corruption='incorrect_confidence', alpha=-1)
        b = self.make_trial(truth, corruption='incorrect_confidence', alpha=-1,
                            confidence_include_zero_cells=True)
        self.assertEqual(np.count_nonzero(a.corrupted_prior), 1)
        np.testing.assert_array_equal(b.corrupted_prior, np.full((4, 4), 1/16))

    def test_input_validation(self):
        # Reject unsupported strategies, modes and invalid seed/floor parameters.
        for kwargs in (dict(strategies=('S8',)), dict(strategies=('S1', 'S1')),
                       dict(strategies=()), dict(target_seed=-1), dict(floor_epsilon=1),
                       dict(corruption='incorrect_confidence', mode='wrap'),
                       dict(corruption='unknown')):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.make_trial(**kwargs)

    def test_config_floor_rejected(self):
        # Prevent accidental flooring of the baseline strategies.
        with self.assertRaises(ValueError):
            run_trial(np.ones((4, 4)), SimulationConfig(regions_per_axis=2, probability_floor=.1),
                      DetectionModel())

    def test_input_unchanged(self):
        # Normalization and corruption must not mutate the caller's truth map.
        truth = np.arange(1., 17).reshape(4, 4)
        original = truth.copy()
        t = self.make_trial(truth)
        np.testing.assert_array_equal(truth, original)
        self.assertFalse(t.ground_truth.flags.writeable)
        self.assertFalse(t.corrupted_prior.flags.writeable)

    def test_export(self):
        # CSV rows, JSON metadata and compressed maps are saved without overwriting.
        t = self.make_trial(corruption='incorrect_confidence', alpha=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trial'
            save_trial(t, path)
            with (path / 'summary.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]['uses_corrupted_prior'], 'False')
            self.assertEqual(rows[1]['uses_corrupted_prior'], 'True')
            metadata = json.loads((path / 'metadata.json').read_text())
            self.assertEqual(metadata['corruption_info']['gamma'], 'inf')
            with np.load(path / 'scenario_maps.npz') as maps:
                np.testing.assert_array_equal(maps['ground_truth'], t.ground_truth)
                np.testing.assert_array_equal(maps['corrupted_prior'], t.corrupted_prior)
            with self.assertRaises(FileExistsError):
                save_trial(t, path)


class TestRunnerPlots(unittest.TestCase):
    def make_trial(self):
        config = SimulationConfig(regions_per_axis=2, search_budget=12, random_seed=44)
        return run_trial(np.arange(1., 17).reshape(4, 4), config,
                         DetectionModel(.8), strategies=('S2', 'S3'))

    def test_no_plots_is_noop(self):
        # Empty selection does not invoke plotting or create a directory.
        trial = self.make_trial()
        with tempfile.TemporaryDirectory() as tmp:
            save_trial_plots(trial, Path(tmp), plots=())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_selected_plots_use_existing_results(self):
        # Forward actual results and truth, without executing another mission.
        from adaptive_uav_sar.plots import plot_simulation as plotting
        trial = self.make_trial()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(plotting, 'plot_simulation') as overview, \
                patch.object(plotting, 'plot_trial_comparison') as comparison, \
                patch.object(plotting, 'plot_belief_evolution') as evolution, \
                patch('adaptive_uav_sar.run_simulation.Simulator.run') as run:
            save_trial_plots(trial, Path(tmp), plots=('overview', 'comparison'))
            self.assertEqual(overview.call_count, 2)
            for call, result in zip(overview.call_args_list, trial.results):
                self.assertIs(call.args[0], result)
                self.assertIs(call.kwargs['ground_truth'], trial.ground_truth)
                self.assertFalse(call.kwargs['show'])
            self.assertIs(comparison.call_args.args[0], trial)
            self.assertFalse(comparison.call_args.kwargs['show'])
            evolution.assert_not_called()
            run.assert_not_called()

    def test_all_real_exports(self):
        # Exercise all five existing plotting functions, including actual GIFs.
        import matplotlib.pyplot as plt
        trial = self.make_trial()
        caller = plt.figure()
        before = set(plt.get_fignums())
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                save_trial_plots(trial, path, plots=('all',), animation_frames=2,
                                 animation_fps=5)
                expected = {'strategy_comparison.png', 'strategy_metrics.png'}
                for r in trial.results:
                    expected.update(f'{r.strategy_name}_{suffix}' for suffix in
                                    ('overview.png', 'belief_evolution.png',
                                     'diagnostics.png', 'animation.gif'))
                files = list((path / 'plots').iterdir())
                self.assertEqual({f.name for f in files}, expected)
                self.assertTrue(all(f.stat().st_size > 0 for f in files))
                self.assertEqual(set(plt.get_fignums()), before)
                with self.assertRaises(FileExistsError):
                    save_trial_plots(trial, path, plots=('overview',))
        finally:
            plt.close(caller)

    def test_cleanup_on_plot_failure(self):
        # Close newly created figures even if a plot export raises.
        import matplotlib.pyplot as plt
        from adaptive_uav_sar.plots import plot_simulation as plotting
        trial = self.make_trial()
        before = set(plt.get_fignums())
        def fail(*args, **kwargs):
            plt.figure()
            raise RuntimeError('export failed')
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(plotting, 'plot_simulation', side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'export failed'):
                save_trial_plots(trial, Path(tmp), plots=('overview',))
        self.assertEqual(set(plt.get_fignums()), before)

    def test_invalid_plot_settings(self):
        # Invalid selections and animation settings fail before creating files.
        trial = self.make_trial()
        with tempfile.TemporaryDirectory() as tmp:
            for kwargs in (dict(plots=('unknown',)),
                           dict(plots=('animation',), animation_frames=1),
                           dict(plots=('animation',), animation_fps=0),
                           dict(plots=('animation',), animation_format='avi')):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    save_trial_plots(trial, Path(tmp), **kwargs)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_cli_reuses_trial_and_optional_exports(self):
        # Main runs one trial and sends that same object to both export layers.
        from contextlib import redirect_stdout
        from io import StringIO
        trial = self.make_trial()
        for flags in ([], ['--plots', 'overview', 'comparison']):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'trial'
                with patch('sys.argv', ['run_simulation', '--output-dir', str(path), *flags]), \
                        patch('adaptive_uav_sar.run_simulation.run_trial', return_value=trial) as run, \
                        patch('adaptive_uav_sar.run_simulation.save_trial', wraps=save_trial) as save, \
                        patch('adaptive_uav_sar.run_simulation.save_trial_plots') as plots, \
                        redirect_stdout(StringIO()):
                    main()
                run.assert_called_once()
                self.assertIs(save.call_args.args[0], trial)
                if flags:
                    self.assertIs(plots.call_args.args[0], trial)
                else:
                    plots.assert_not_called()
                self.assertTrue((path / 'summary.csv').exists())

    def test_cli_validation_before_simulation(self):
        # Missing output directory or invalid animation options fail before a run.
        from contextlib import redirect_stderr
        from io import StringIO
        for flags in (['--plots', 'overview'],
                      ['--plots', 'animation', '--output-dir', 'unused', '--animation-frames', '1'],
                      ['--plots', 'all', '--output-dir', 'unused', '--animation-fps', '0']):
            with self.subTest(flags=flags), patch('sys.argv', ['run_simulation', *flags]), \
                    patch('adaptive_uav_sar.run_simulation.run_trial') as run, redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 2)
                run.assert_not_called()


class TestObstacleAwareRunner(unittest.TestCase):
    def config(self, **kwargs):
        return SimulationConfig(regions_per_axis=2, search_budget=30,
                                random_seed=44, **kwargs)

    def test_independent_masks_and_unreachable_target(self):
        # An unreachable but valid target is sampled, and its mass is retained.
        truth = np.zeros((4, 4)); truth[0, 0] = 1
        valid = np.ones((4, 4), dtype=bool); valid[3, 3] = False
        flight = np.ones_like(valid); flight[:, 1] = False
        trial = run_trial(truth, self.config(), DetectionModel(1), alpha=0,
                          strategies=('S1', 'S2', 'S3', 'S4', 'S5', 'S7'),
                          target_valid_mask=valid, uav_traversable_mask=flight)
        self.assertEqual(trial.metadata['target_position'], (0, 0))
        self.assertFalse(trial.metadata['target_reachable'])
        self.assertEqual(trial.metadata['reachable_cell_count'], 8)
        self.assertEqual(trial.metadata['ground_truth_unreachable_mass'], 1)
        self.assertEqual(trial.metadata['corrupted_prior_unreachable_mass'], 1)
        for r in trial.results:
            np.testing.assert_array_equal(r.target_valid_mask, valid)
            np.testing.assert_array_equal(r.uav_traversable_mask, flight)
            self.assertFalse(r.success)
            self.assertTrue(all(flight[e.position] for e in r.observations))
            self.assertTrue(np.all(r.initial_belief[~valid] == 0))
        self.assertTrue(trial.results[0].final_target_probability == 1)
        np.testing.assert_allclose(trial.results[3].initial_belief, valid / valid.sum())
        expected = apply_probability_floor(trial.corrupted_prior, .01, valid)
        for r in trial.results[4:]:
            np.testing.assert_array_equal(r.initial_belief, expected)
        self.assertEqual(trial.metadata['pre_floor_zero_support_count'], 14)
        self.assertEqual(summary_rows(trial)[0]['pre_floor_zero_support_count'], 14)
        self.assertEqual(summary_rows(trial)[3]['pre_floor_zero_support_count'], 0)

    def test_mask_truth_before_sampling(self):
        # Invalid high-mass cells cannot be sampled or included in the correct prior.
        truth = np.zeros((4, 4)); truth[0, 0] = 100; truth[3, 3] = 1
        valid = np.ones((4, 4), dtype=bool); valid[0, 0] = False
        trial = run_trial(truth, self.config(), DetectionModel(1), alpha=0,
                          target_valid_mask=valid)
        self.assertEqual(trial.metadata['target_position'], (3, 3))
        self.assertEqual(trial.ground_truth[3, 3], 1)
        self.assertEqual(trial.ground_truth[0, 0], 0)
        self.assertTrue(trial.results[0].uav_traversable_mask[0, 0])
        self.assertEqual(truth[0, 0], 100)

    def test_effective_traversability_and_input_independence(self):
        # The opt-in intersection does not mutate either caller-owned mask.
        valid = np.ones((4, 4), dtype=bool); valid[0, 0] = False
        flight = np.ones_like(valid); flight[1, 1] = False
        original_valid, original_flight = valid.copy(), flight.copy()
        trial = run_trial(np.ones((4, 4)), self.config(invalid_cells_as_obstacles=True),
                          DetectionModel(.8), alpha=0, target_valid_mask=valid,
                          uav_traversable_mask=flight)
        np.testing.assert_array_equal(valid, original_valid)
        np.testing.assert_array_equal(flight, original_flight)
        for r in trial.results:
            np.testing.assert_array_equal(r.uav_traversable_mask, valid & flight)
        self.assertEqual(trial.metadata['uav_blocked_cell_count'], 2)
        self.assertEqual(trial.metadata['target_invalid_cell_count'], 1)

    def test_masked_corruption_diagnostics(self):
        # A controlled corruption loses known mass; retain pre/post-mask TV.
        truth = np.zeros((4, 4)); truth[0, 0] = 1
        valid = np.ones((4, 4), dtype=bool); valid[0, 1] = False
        q = np.zeros((4, 4)); q[0, 0] = .25; q[0, 1] = .5; q[1, 0] = .25
        with patch('adaptive_uav_sar.scenario_preparation.spatial_displacement',
                   return_value=(q, {'achieved_alpha': .5})) as corrupt:
            trial = run_trial(truth, self.config(), DetectionModel(.8),
                              target_valid_mask=valid)
        corrupt.assert_called_once()
        self.assertAlmostEqual(trial.metadata['corruption_masked_mass'], .5)
        self.assertAlmostEqual(trial.metadata['pre_mask_tv'], .75)
        self.assertAlmostEqual(trial.metadata['whole_map_tv'], .5)
        self.assertEqual(trial.corrupted_prior[0, 1], 0)
        self.assertEqual(trial.corrupted_prior[1, 0], .5)
        self.assertEqual(trial.metadata['corruption_info']['achieved_alpha'], .5)

    def test_no_surviving_corruption(self):
        # No fallback or resampling when all corrupted mass is invalid.
        truth = np.zeros((4, 4)); truth[0, 0] = 1
        valid = np.ones((4, 4), dtype=bool); valid[0, 1] = False
        q = np.zeros_like(truth); q[0, 1] = 1
        with patch('adaptive_uav_sar.scenario_preparation.spatial_displacement', return_value=(q, {})) as corrupt, \
                patch('adaptive_uav_sar.run_simulation.Simulator.run') as run:
            with self.assertRaisesRegex(ValueError, 'no positive probability mass'):
                run_trial(truth, self.config(), DetectionModel(), target_valid_mask=valid)
            corrupt.assert_called_once()
            run.assert_not_called()

    def test_masked_confidence_and_weighting(self):
        # Confidence support expansion uses valid cells; weighting preserves validity.
        valid = np.ones((4, 4), dtype=bool); valid[0, 0] = False
        truth = np.zeros((4, 4)); truth[0, 1] = .6; truth[3, 3] = .4
        for family, alpha, expand in [('incorrect_confidence', -1, True),
                                      ('incorrect_confidence', -1, False),
                                      ('incorrect_relative_weighting', .5, False)]:
            with self.subTest(family=family, expand=expand):
                t = run_trial(truth, self.config(), DetectionModel(), corruption=family,
                              alpha=alpha, target_valid_mask=valid,
                              confidence_include_zero_cells=expand)
                self.assertTrue(np.all(t.corrupted_prior[~valid] == 0))
                self.assertAlmostEqual(t.corrupted_prior.sum(), 1)
                self.assertEqual(t.metadata['corruption_masked_mass'], 0)
                if expand:
                    np.testing.assert_allclose(t.corrupted_prior, valid / valid.sum())
                else:
                    np.testing.assert_array_equal(t.corrupted_prior > 0, truth > 0)

    def test_invalid_masks_and_start(self):
        # Reject malformed masks, no surviving truth and blocked starts before execution.
        blocked = np.ones((4, 4), dtype=bool); blocked[2, 2] = False
        for kwargs in (dict(target_valid_mask=np.ones((4, 4))),
                       dict(target_valid_mask=np.ones((3, 3), dtype=bool)),
                       dict(target_valid_mask=np.zeros((4, 4), dtype=bool)),
                       dict(uav_traversable_mask=np.ones((4, 4))),
                       dict(uav_traversable_mask=np.ones((3, 3), dtype=bool)),
                       dict(uav_traversable_mask=blocked)):
            with self.subTest(kwargs=kwargs), patch('adaptive_uav_sar.run_simulation.Simulator.run') as run:
                with self.assertRaises(ValueError):
                    run_trial(np.ones((4, 4)), self.config(), DetectionModel(), **kwargs)
                run.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'starting cell is blocked'):
            run_trial(np.ones((4, 4)), self.config(invalid_cells_as_obstacles=True),
                      DetectionModel(), target_valid_mask=blocked)

    def test_all_true_masks_preserve_behavior(self):
        # Explicit open masks and the intersection flag preserve old open-grid missions.
        truth = np.arange(1., 17).reshape(4, 4)
        a = run_trial(truth, self.config(), DetectionModel())
        b = run_trial(truth, self.config(invalid_cells_as_obstacles=True), DetectionModel(),
                      target_valid_mask=np.ones_like(truth, dtype=bool),
                      uav_traversable_mask=np.ones_like(truth, dtype=bool))
        self.assertEqual(summary_rows(a), summary_rows(b))
        for x, y in zip(a.results, b.results):
            self.assertEqual(x.movements, y.movements)
            self.assertEqual(x.observations, y.observations)
            np.testing.assert_array_equal(x.final_belief, y.final_belief)

    def test_mask_cli_export(self):
        # Actual CLI loads Boolean masks and exports the effective shared environment.
        from contextlib import redirect_stdout
        from io import StringIO
        valid = np.ones((4, 4), dtype=bool); valid[0, 0] = False
        flight = np.ones_like(valid); flight[1, 1] = False
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp); np.save(p / 'valid.npy', valid); np.save(p / 'flight.npy', flight)
            np.save(p / 'truth.npy', np.ones((4, 4)))
            out = p / 'trial'
            args = ['run_simulation', '--truth-npy', str(p / 'truth.npy'),
                    '--target-valid-mask-npy', str(p / 'valid.npy'),
                    '--uav-traversable-mask-npy', str(p / 'flight.npy'),
                    '--invalid-cells-as-obstacles', '--regions', '2', '--budget', '30',
                    '--alpha', '0', '--output-dir', str(out)]
            with patch('sys.argv', args), redirect_stdout(StringIO()):
                main()
            with np.load(out / 'scenario_maps.npz', allow_pickle=False) as maps:
                np.testing.assert_array_equal(maps['target_valid_mask'], valid)
                np.testing.assert_array_equal(maps['uav_traversable_mask'], valid & flight)
            meta = json.loads((out / 'metadata.json').read_text())
            self.assertEqual(meta['uav_blocked_cell_count'], 2)
            self.assertEqual(meta['target_valid_cell_count'], 15)


class TestExplicitTargetsAndS6(unittest.TestCase):
    def trial(self, truth=None, **kwargs):
        if truth is None:
            truth = np.arange(1., 17).reshape(4, 4)
        kwargs.setdefault('target_position', (0, 1))
        kwargs.setdefault('strategies', ('S6',))
        config = SimulationConfig(regions_per_axis=2, search_budget=25)
        return run_trial(truth, config, DetectionModel(.8), **kwargs)

    def test_explicit_target(self):
        # Use the supplied coordinates in every episode.
        t = self.trial(strategies=tuple(f'S{i}' for i in range(1, 8)))
        self.assertEqual(len(t.results), 7)
        self.assertTrue(all(r.target_position == (0, 1) for r in t.results))

    def test_no_sampling(self):
        # An explicit target must not invoke the target-sampling RNG.
        # Use confidence corruption (no RNG) and mock execution, which owns its RNG.
        with patch('adaptive_uav_sar.run_simulation.np.random.default_rng') as rng,                 patch('adaptive_uav_sar.run_simulation.Simulator.run'):
            self.trial(corruption='incorrect_confidence')
            rng.assert_not_called()

    def test_unused_seed(self):
        # The seed has no effect when target sampling is bypassed.
        a = self.trial(target_seed=-1)
        b = self.trial(target_seed=123)
        self.assertIsNone(a.metadata['target_seed'])
        self.assertEqual(summary_rows(a), summary_rows(b))
        self.assertEqual(a.results[0].observations, b.results[0].observations)

    def test_explicit_metadata(self):
        # Preserve placement mode and resolved coordinates in exported rows.
        t = self.trial()
        self.assertEqual(t.metadata['target_selection_mode'], 'explicit')
        self.assertEqual(t.metadata['target_position'], (0, 1))
        row = summary_rows(t)[0]
        self.assertEqual(row['target_selection_mode'], 'explicit')
        self.assertIsNone(row['target_seed'])
        self.assertEqual((row['target_row'], row['target_col']), (0, 1))

    def test_sampled_metadata(self):
        # Preserve legacy seeded sampling and identify its mode.
        a = self.trial(target_position=None, target_seed=12)
        b = self.trial(target_position=None, target_seed=12)
        self.assertEqual(a.metadata['target_selection_mode'], 'sampled')
        self.assertEqual(a.metadata['target_seed'], 12)
        self.assertEqual(summary_rows(a), summary_rows(b))

    def test_out_of_bounds(self):
        # Reject coordinates outside either map axis.
        for target in ((-1, 0), (4, 0), (0, -1), (0, 4)):
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.trial(target_position=target)

    def test_malformed_coordinates(self):
        # Match SimulationState's strict tuple of Python integers contract.
        for target in ([0, 1], (0,), (0, 1, 2), (True, 1), (0., 1), '01', 1):
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.trial(target_position=target)

    def test_invalid_target(self):
        # Reject a physically invalid target before executing any episode.
        valid = np.ones((4, 4), dtype=bool); valid[0, 1] = False
        with patch('adaptive_uav_sar.run_simulation.Simulator.run') as run:
            with self.assertRaises(ValueError):
                self.trial(target_valid_mask=valid)
            run.assert_not_called()

    def test_zero_truth_target(self):
        # Generic explicit placement need not lie in reference support.
        truth = np.zeros((4, 4)); truth[3, 3] = 1
        t = self.trial(truth, alpha=0)
        self.assertEqual(t.ground_truth[0, 1], 0)
        self.assertEqual(t.results[0].target_position, (0, 1))

    def test_unreachable_target(self):
        # Target validity and flight reachability remain separate.
        flight = np.ones((4, 4), dtype=bool); flight[0, 1] = False
        t = self.trial(uav_traversable_mask=flight)
        self.assertFalse(t.metadata['target_reachable'])
        self.assertFalse(t.results[0].success)

    def test_start_target(self):
        # Explicit placement may coincide with initial occupancy.
        t = self.trial(target_position=(2, 2))
        self.assertEqual(t.results[0].target_position, (2, 2))

    def test_uniform_placeholder(self):
        # S4 and S6 start uniformly but use separate episode states.
        t = self.trial(strategies=('S4', 'S6'))
        a, b = t.results
        np.testing.assert_array_equal(b.initial_belief, np.full((4, 4), 1/16))
        np.testing.assert_array_equal(a.initial_belief, b.initial_belief)
        self.assertFalse(np.shares_memory(a.initial_belief, b.initial_belief))
        np.testing.assert_array_equal(b.initial_belief, b.final_belief)
        self.assertEqual(b.bayesian_update_count, 0)

    def test_masked_placeholder(self):
        # Uniformity is over target-valid cells, not traversable cells.
        valid = np.ones((4, 4), dtype=bool); valid[0, 0] = False
        flight = np.ones_like(valid); flight[3, 3] = False
        t = self.trial(target_valid_mask=valid, uav_traversable_mask=flight)
        np.testing.assert_allclose(t.results[0].initial_belief, valid / valid.sum())

    def test_no_floor_s6(self):
        # Requested epsilon applies only to S5 and S7.
        t = self.trial(floor_epsilon=.2)
        self.assertEqual(t.results[0].config.probability_floor, 0)
        self.assertEqual(t.results[0].bayesian_update_count, 0)

    def test_s6_cross_corruption(self):
        # Different corruption maps must not change S6's physical episode.
        a = self.trial(alpha=0)
        b = self.trial(alpha=1)
        self.assertFalse(np.array_equal(a.corrupted_prior, b.corrupted_prior))
        x, y = a.results[0], b.results[0]
        for field in ('movements', 'observations', 'regions_started', 'regions_completed',
                      'termination_reason', 'success', 'distance_traveled', 'distance_to_detection'):
            self.assertEqual(getattr(x, field), getattr(y, field), field)
        self.assertEqual(x.summary(), y.summary())

    def test_strategy_metadata(self):
        # Distinguish operational priors from S6's unused placeholder.
        names = tuple(f'S{i}' for i in range(1, 8))
        t = self.trial(strategies=names)
        for name, row in zip(names, summary_rows(t)):
            expected = {'S1': 'correct', 'S2': 'corrupted', 'S3': 'corrupted',
                        'S4': 'uniform', 'S5': 'corrupted', 'S6': 'uniform_placeholder',
                        'S7': 'corrupted'}[name]
            self.assertEqual(row['prior_type'], expected)
            self.assertEqual(row['uses_corrupted_prior'], name in ('S2', 'S3', 'S5', 'S7'))
            self.assertEqual(row['updates_belief'], name in ('S1', 'S3', 'S4', 'S5'))
            self.assertEqual(row['belief_is_operational'], name != 'S6')
            self.assertEqual(row['uses_probability_for_selection'], name != 'S6')
            for key, value in t.metadata['strategy_metadata'][name].items():
                self.assertEqual(row[key], value)
        row = summary_rows(t)[5]
        self.assertEqual(row['pre_floor_zero_support_count'], 0)
        self.assertEqual(row['pre_floor_target_probability'], 1/16)

    def test_s6_only_prepares_corruption(self):
        # Preserve the shared scenario-map contract even for S6 alone.
        t = self.trial(alpha=1)
        self.assertAlmostEqual(t.corrupted_prior.sum(), 1)
        self.assertFalse(np.array_equal(t.ground_truth, t.corrupted_prior))

    def test_cli_explicit_export(self):
        # Exercise actual CLI parsing, execution and JSON/CSV metadata export.
        from contextlib import redirect_stdout
        from io import StringIO
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trial'
            truth_path = Path(tmp) / 'truth.npy'
            np.save(truth_path, np.ones((4, 4)))
            args = ['run_simulation', '--truth-npy', str(truth_path), '--regions', '2',
                    '--strategies', 'S6', '--target-position', '0', '1', '--budget', '25',
                    '--output-dir', str(path)]
            with patch('sys.argv', args), redirect_stdout(StringIO()):
                main()
            meta = json.loads((path / 'metadata.json').read_text())
            self.assertEqual(meta['target_position'], [0, 1])
            self.assertIsNone(meta['target_seed'])
            with (path / 'summary.csv').open(newline='') as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row['prior_type'], 'uniform_placeholder')
            self.assertEqual(row['belief_is_operational'], 'False')
            self.assertEqual(row['target_selection_mode'], 'explicit')

    def test_cli_noninteger(self):
        # Reject noninteger CLI coordinates before simulation.
        from contextlib import redirect_stderr
        from io import StringIO
        with patch('sys.argv', ['run_simulation', '--target-position', '0.5', '1']),                 redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main()


class TestPreparedTrials(unittest.TestCase):
    def setUp(self):
        self.truth = np.arange(1., 17).reshape(4, 4)
        self.config = SimulationConfig(regions_per_axis=2, search_budget=12)
        self.sensor = DetectionModel(.8)
        self.scenario = prepare_scenario(self.truth, self.config)

    def execute(self, scenario=None, config=None, sensor=None, **kwargs):
        return run_prepared_trial(self.scenario if scenario is None else scenario,
                                  self.config if config is None else config,
                                  self.sensor if sensor is None else sensor, **kwargs)

    def assert_equivalent(self, a, b):
        """Compare complete public episode data, including array-valued history."""
        self.assertEqual(a.metadata, b.metadata)
        self.assertEqual(summary_rows(a), summary_rows(b))
        np.testing.assert_array_equal(a.ground_truth, b.ground_truth)
        np.testing.assert_array_equal(a.corrupted_prior, b.corrupted_prior)
        self.assertEqual(len(a.results), len(b.results))
        for x, y in zip(a.results, b.results):
            for name in ('strategy_name', 'config', 'sensor', 'target_position',
                         'final_position', 'movements', 'observations', 'regions_started',
                         'regions_completed', 'termination_reason', 'interrupted_region',
                         'bayesian_update_count', 'final_target_probability', 'distance_traveled'):
                self.assertEqual(getattr(x, name), getattr(y, name), name)
            for name in ('initial_belief', 'target_valid_mask', 'uav_traversable_mask'):
                np.testing.assert_array_equal(getattr(x, name), getattr(y, name))
            self.assertEqual(len(x.belief_history), len(y.belief_history))
            # Dataclass snapshots contain NumPy arrays; compare fields individually.
            from dataclasses import fields
            for xs, ys in zip(x.belief_history, y.belief_history):
                for f in fields(xs):
                    xv, yv = getattr(xs, f.name), getattr(ys, f.name)
                    if isinstance(xv, np.ndarray):
                        np.testing.assert_array_equal(xv, yv)
                    else:
                        self.assertEqual(xv, yv)

    def test_wrapper_equivalence(self):
        # All seven strategies agree between the public wrapper and prepared API.
        names = tuple(f'S{i}' for i in range(1, 8))
        opts = dict(strategies=names, target_position=(0, 0), floor_epsilon=.2)
        self.assert_equivalent(run_trial(self.truth, self.config, self.sensor, **opts),
                               self.execute(**opts))

    def test_masked_sampled_equivalence(self):
        # Masking, sampled target and nondefault corruption remain equivalent.
        valid = np.ones((4, 4), bool); valid[0, 0] = False
        flight = np.ones((4, 4), bool); flight[:, 1] = False
        opts = dict(corruption='incorrect_relative_weighting', alpha=.3,
                    target_valid_mask=valid, uav_traversable_mask=flight)
        scenario = prepare_scenario(self.truth, self.config, **opts)
        a = run_trial(self.truth, self.config, self.sensor, target_seed=11, **opts)
        self.assert_equivalent(a, self.execute(scenario, target_seed=11))

    def test_corruption_once_across_trials(self):
        # Preparing once is sufficient for multiple targets, seeds and strategies.
        from adaptive_uav_sar.scenario_preparation import spatial_displacement
        with patch('adaptive_uav_sar.scenario_preparation.spatial_displacement',
                   wraps=spatial_displacement) as corrupt:
            scenario = prepare_scenario(self.truth, self.config)
            for i in range(3):
                self.execute(scenario, replace(self.config, random_seed=i),
                             target_position=(0, i), strategies=('S3', 'S6'))
            corrupt.assert_called_once()

    def test_reuse_runner_reachability(self):
        # Runner-level reachability is computed once; simulator routing remains independent.
        from adaptive_uav_sar.scenario_preparation import reachable_cells
        flight = np.ones((4, 4), bool); flight[:, 1] = False
        with patch('adaptive_uav_sar.scenario_preparation.reachable_cells',
                   wraps=reachable_cells) as reach:
            scenario = prepare_scenario(self.truth, self.config, uav_traversable_mask=flight)
            a = self.execute(scenario, target_position=(0, 0), strategies=('S6',))
            b = self.execute(scenario, target_position=(0, 3), strategies=('S6',))
            reach.assert_called_once()
        self.assertFalse(a.metadata['target_reachable'])
        self.assertTrue(b.metadata['target_reachable'])

    def test_per_trial_metadata(self):
        # Target and sensor metadata are recomputed while static fields stay constant.
        a = self.execute(target_position=(0, 0), strategies=('S6',))
        b = self.execute(config=replace(self.config, random_seed=100),
                         sensor=DetectionModel(.5), target_position=(3, 3), strategies=('S3',))
        self.assertEqual(b.metadata['config']['random_seed'], 100)
        self.assertEqual(b.metadata['sensor']['P_D'], .5)
        self.assertEqual(a.metadata['target_position'], (0, 0))
        self.assertEqual(b.metadata['target_position'], (3, 3))
        for trial in (a, b):
            self.assertEqual(trial.metadata['pre_floor_target_probability'],
                             self.scenario.corrupted_prior[trial.metadata['target_position']])
            self.assertEqual(trial.metadata['whole_map_tv'], self.scenario.metadata['whole_map_tv'])

    def test_trial_metadata_isolation(self):
        # A modified result dictionary must not contaminate future trials.
        a = self.execute(strategies=('S6',))
        expected = self.scenario.metadata
        a.metadata['corruption_info']['mode'] = 'modified'
        a.metadata['strategy_metadata']['S6']['updates_belief'] = True
        b = self.execute(strategies=('S6',))
        self.assertEqual(self.scenario.metadata, expected)
        self.assertEqual(b.metadata['corruption_info'], expected['corruption_info'])
        self.assertFalse(b.metadata['strategy_metadata']['S6']['updates_belief'])

    def test_independent_episode_state(self):
        # Adaptive updates and trial order cannot change shared map inputs.
        before = self.scenario.corrupted_prior.copy()
        opts = dict(target_position=(0, 0), strategies=('S3', 'S4', 'S6'))
        a = self.execute(**opts)
        self.execute(target_position=(3, 3), strategies=('S5',), floor_epsilon=.2)
        b = self.execute(**opts)
        self.assert_equivalent(a, b)
        np.testing.assert_array_equal(self.scenario.corrupted_prior, before)
        self.assertFalse(np.shares_memory(a.results[0].initial_belief,
                                         b.results[0].initial_belief))
        self.assertFalse(np.shares_memory(a.results[1].initial_belief,
                                         self.scenario.uniform_prior))

    def test_floor_once_per_episode(self):
        # Reuse pre-floor maps across epsilons and leave the source unchanged.
        truth = np.zeros((4, 4)); truth[0, 0] = 1
        scenario = prepare_scenario(truth, self.config, alpha=0)
        for epsilon in (0., .1, .3):
            t = self.execute(scenario, target_position=(3, 3),
                             strategies=('S2', 'S5', 'S7', 'S6'), floor_epsilon=epsilon)
            expected = apply_probability_floor(scenario.corrupted_prior, epsilon)
            np.testing.assert_allclose(t.results[1].initial_belief, expected)
            np.testing.assert_allclose(t.results[2].initial_belief, expected)
            np.testing.assert_array_equal(t.results[0].initial_belief, truth)
            np.testing.assert_array_equal(t.results[3].initial_belief, scenario.uniform_prior)
        np.testing.assert_array_equal(scenario.corrupted_prior, truth)

    def test_changed_episode_config(self):
        # Reuse with a changed region partition, budget and explicit equivalent start.
        cfg = replace(self.config, regions_per_axis=1, search_budget=4,
                      start_position=(2, 2), random_seed=5)
        trial = self.execute(config=cfg, strategies=('S6',), target_position=(0, 0))
        self.assertEqual(trial.results[0].config, cfg)
        self.assertLessEqual(trial.results[0].distance_traveled, cfg.search_budget)

    def test_incompatible_config_before_execution(self):
        # Fail before creating an incompatible episode.
        with patch('adaptive_uav_sar.run_simulation.Simulator.run') as run:
            for cfg in (replace(self.config, start_position=(0, 0)),
                        replace(self.config, invalid_cells_as_obstacles=True),
                        replace(self.config, probability_floor=.1)):
                with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                    self.execute(config=cfg)
            run.assert_not_called()

    def test_prepared_target_validation(self):
        # The prepared API preserves target and sampling validation independently.
        valid = np.ones((4, 4), bool); valid[0, 0] = False
        scenario = prepare_scenario(self.truth, self.config, alpha=0, target_valid_mask=valid)
        for opts in (dict(target_position=(0, 0)), dict(target_position=(4, 0)),
                     dict(target_position=(True, 1)), dict(target_seed=-1)):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.execute(scenario, **opts)
        t = self.execute(scenario, target_position=(0, 1), target_seed=-1)
        self.assertIsNone(t.metadata['target_seed'])

    def test_prepared_exports(self):
        # Existing JSON, CSV and NPZ exports work unchanged for prepared trials.
        t = self.execute(strategies=('S6',), target_position=(0, 1))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'trial'
            save_trial(t, path)
            meta = json.loads((path / 'metadata.json').read_text())
            self.assertEqual(meta['target_position'], [0, 1])
            with (path / 'summary.csv').open(newline='') as f:
                self.assertEqual(next(csv.DictReader(f))['prior_type'], 'uniform_placeholder')
            with np.load(path / 'scenario_maps.npz') as maps:
                np.testing.assert_array_equal(maps['ground_truth'], self.scenario.ground_truth)
                np.testing.assert_array_equal(maps['uav_traversable_mask'], self.scenario.uav_traversable_mask)


if __name__ == '__main__':
    unittest.main()
