"""Tests for matched trial preparation, strategy mapping and result exports."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.run_simulation import (run_trial, summary_rows, save_trial,
                                           save_trial_plots, main)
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
        from adaptive_uav_sar.run_simulation import spatial_displacement
        with patch('adaptive_uav_sar.run_simulation.spatial_displacement', wraps=spatial_displacement) as fn:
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
        for kwargs in (dict(strategies=('S6',)), dict(strategies=('S1', 'S1')),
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
        with patch('adaptive_uav_sar.run_simulation.spatial_displacement',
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
        with patch('adaptive_uav_sar.run_simulation.spatial_displacement', return_value=(q, {})) as corrupt, \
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


if __name__ == '__main__':
    unittest.main()
