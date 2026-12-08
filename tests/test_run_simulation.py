"""Tests for matched trial preparation, strategy mapping and result exports."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.run_simulation import run_trial, summary_rows, save_trial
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


if __name__ == '__main__':
    unittest.main()
