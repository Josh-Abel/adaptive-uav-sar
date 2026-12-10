"""Test reusable target-independent scenario preparation."""
from dataclasses import FrozenInstanceError, replace
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.scenario_preparation import prepare_scenario
from adaptive_uav_sar.simulation.config import SimulationConfig


class TestScenarioPreparation(unittest.TestCase):
    def setUp(self):
        self.truth = np.arange(1., 17).reshape(4, 4)
        self.config = SimulationConfig(regions_per_axis=2, search_budget=12)

    def prepare(self, **kwargs):
        return prepare_scenario(self.truth, self.config, **kwargs)

    def test_all_families(self):
        # Every corruption family produces normalized reusable maps.
        for family in ('spatial_displacement', 'incorrect_confidence',
                       'incorrect_relative_weighting'):
            with self.subTest(family=family):
                s = self.prepare(corruption=family)
                self.assertAlmostEqual(s.ground_truth.sum(), 1)
                self.assertAlmostEqual(s.corrupted_prior.sum(), 1)
                self.assertAlmostEqual(s.uniform_prior.sum(), 1)
                self.assertEqual(s.metadata['corruption'], family)

    def test_masked_uniform(self):
        # Uniform probability depends on target validity, not UAV flight access.
        valid = np.ones((4, 4), bool); valid[0, 0] = False
        flight = np.ones_like(valid); flight[0, 1] = False
        s = self.prepare(alpha=0, target_valid_mask=valid, uav_traversable_mask=flight)
        np.testing.assert_array_equal(s.uniform_prior, valid / valid.sum())
        self.assertEqual(s.ground_truth[0, 0], 0)
        self.assertGreater(s.uniform_prior[0, 1], 0)
        self.assertFalse(s.reachable_mask[0, 1])

    def test_effective_obstacles(self):
        # Target-invalid cells become obstacles only when the flag is enabled.
        valid = np.ones((4, 4), bool); valid[0, 0] = False
        cfg = replace(self.config, invalid_cells_as_obstacles=True)
        s = prepare_scenario(self.truth, cfg, alpha=0, target_valid_mask=valid)
        self.assertFalse(s.uav_traversable_mask[0, 0])
        self.assertFalse(s.reachable_mask[0, 0])

    def test_disconnected_mass(self):
        # Reachability never removes probability on otherwise valid cells.
        flight = np.ones((4, 4), bool); flight[:, 1] = False
        s = self.prepare(alpha=0, uav_traversable_mask=flight)
        self.assertFalse(s.reachable_mask[0, 0])
        self.assertGreater(s.ground_truth[0, 0], 0)
        self.assertAlmostEqual(s.metadata['ground_truth_unreachable_mass'],
                               s.ground_truth[~s.reachable_mask].sum())
        self.assertEqual(s.metadata['reachable_cell_count'], 8)

    def test_readonly_arrays(self):
        # Prepared arrays must not allow ordinary writes or re-enabling writes.
        s = self.prepare()
        for name in ('ground_truth', 'corrupted_prior', 'uniform_prior',
                     'target_valid_mask', 'uav_traversable_mask', 'reachable_mask'):
            with self.subTest(name=name):
                a = getattr(s, name)
                self.assertFalse(a.flags.writeable)
                with self.assertRaises(ValueError):
                    a[0, 0] = 0
                with self.assertRaises(ValueError):
                    a.setflags(write=True)

    def test_frozen_fields(self):
        # Prevent accidental reassignment of the scenario's fields.
        s = self.prepare()
        with self.assertRaises(FrozenInstanceError):
            s.start_position = (0, 0)

    def test_nested_metadata_copy(self):
        # Mutating a nested list or dictionary returned by metadata cannot leak.
        s = self.prepare(corruption='incorrect_relative_weighting')
        original = s.metadata
        modified = s.metadata
        modified['corruption_info']['regions'][0]['rank'] = -1
        modified['corruption_info']['original_weights'].append(-1)
        self.assertEqual(s.metadata, original)

    def test_input_independence(self):
        # Prepared arrays own their data and survive later edits to input arrays.
        valid = np.ones((4, 4), bool); flight = valid.copy()
        original = self.truth.copy()
        s = self.prepare(alpha=0, target_valid_mask=valid, uav_traversable_mask=flight)
        np.testing.assert_array_equal(self.truth, original)
        self.assertTrue(valid.all() and flight.all())
        self.truth[:] = 0; valid[:] = False; flight[:] = False
        np.testing.assert_allclose(s.ground_truth, original / original.sum())
        self.assertTrue(s.target_valid_mask.all() and s.uav_traversable_mask.all())

    def test_target_independent_metadata(self):
        # No target, sensor or episode-specific values are stored in a scenario.
        s = self.prepare()
        for key in ('target_seed', 'target_position', 'target_selection_mode',
                    'target_reachable', 'pre_floor_target_probability',
                    'config', 'sensor', 'floor_epsilon', 'strategy_metadata'):
            self.assertNotIn(key, s.metadata)

    def test_compatible_config(self):
        # Resolved start equivalence is sufficient; per-episode settings may vary.
        s = self.prepare()
        s.validate_config(replace(self.config, start_position=(2, 2),
                                  regions_per_axis=1, random_seed=99,
                                  search_budget=20, snapshot_after_sweep=False))

    def test_incompatible_config(self):
        # A changed start, obstacle policy or oversized region partition is invalid.
        s = self.prepare()
        for change in (dict(start_position=(0, 0)),
                       dict(invalid_cells_as_obstacles=True), dict(regions_per_axis=5)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                s.validate_config(replace(self.config, **change))

    def test_invalid_inputs(self):
        # Reject bad masks, blocked start, invalid seed and corruption settings.
        blocked = np.ones((4, 4), bool); blocked[2, 2] = False
        for kwargs in (dict(corruption_seed=-1), dict(corruption_seed=True),
                       dict(corruption='unknown'), dict(target_valid_mask=np.zeros((4, 4), bool)),
                       dict(uav_traversable_mask=np.ones((3, 4), bool)),
                       dict(uav_traversable_mask=blocked),
                       dict(corruption='incorrect_confidence', mode='wrap')):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.prepare(**kwargs)

    def test_no_surviving_mass(self):
        # All corrupted mass on invalid cells must raise rather than invent support.
        valid = np.ones((4, 4), bool); valid[0, 0] = False
        q = np.zeros((4, 4)); q[0, 0] = 1
        with patch('adaptive_uav_sar.scenario_preparation.spatial_displacement',
                   return_value=(q, {})):
            with self.assertRaisesRegex(ValueError, 'no positive probability mass'):
                self.prepare(target_valid_mask=valid)


if __name__ == '__main__':
    unittest.main()
