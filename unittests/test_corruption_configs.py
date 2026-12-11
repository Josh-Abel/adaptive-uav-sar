"""Tests of the fixed Phase 6 protocol and real prepared maps."""
from dataclasses import FrozenInstanceError
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.experiments.corruption_configs import (
    PHASE6_CORRUPTIONS,
    phase6_simulation_config,
    prepare_corruption_scenarios,
)


class TestCorruptionConfigs(unittest.TestCase):
    def test_approved_configurations(self):
        # Verify the exact approved IDs, families, modes and severities.
        actual = [(c.corruption_id, c.family, c.alpha, c.mode)
                  for c in PHASE6_CORRUPTIONS]
        self.assertEqual(actual, [
            ('C0', 'spatial_displacement', 0.0, 'wrap'),
            ('C1', 'spatial_displacement', 0.10, 'wrap'),
            ('C2', 'spatial_displacement', 0.50, 'wrap'),
            ('C3', 'incorrect_confidence', 0.25, None),
            ('C4', 'incorrect_confidence', 0.75, None),
            ('C5', 'incorrect_relative_weighting', 0.50, 'max_tv'),
            ('C6', 'incorrect_relative_weighting', 1.00, 'max_tv'),
        ])

    def test_family_settings(self):
        # Verify common seeds, support preservation and weighting partition.
        for c in PHASE6_CORRUPTIONS:
            with self.subTest(corruption=c.corruption_id):
                self.assertEqual(c.seed, 43)
                self.assertFalse(c.confidence_include_zero_cells)
                expected = (5, 2) if c.corruption_id in ('C5', 'C6') else (None, None)
                self.assertEqual((c.weighting_m, c.weighting_k), expected)

    def test_immutable_configuration(self):
        # Prevent accidental changes to the shared experimental protocol.
        self.assertIsInstance(PHASE6_CORRUPTIONS, tuple)
        with self.assertRaises(FrozenInstanceError):
            PHASE6_CORRUPTIONS[0].alpha = 0.5

    def test_simulation_config(self):
        # Use experiment controls rather than the generic simulator defaults.
        config = phase6_simulation_config()
        self.assertEqual(config.search_budget, 20_000.0)
        self.assertEqual(config.resolve_start_position((100, 100)), (50, 50))
        self.assertEqual(config.regions_per_axis, 5)
        self.assertEqual(config.sweep_pattern, 'lawnmower')
        self.assertTrue(config.detect_during_transit)
        self.assertTrue(config.update_belief_during_transit)
        self.assertFalse(config.invalid_cells_as_obstacles)
        self.assertEqual(config.probability_floor, 0.0)
        self.assertEqual(config.random_seed, 1000)


class TestPreparedCorruptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenarios = prepare_corruption_scenarios()
        cls.reference = cls.scenarios['C0'].ground_truth

    def test_order_and_reference(self):
        # Every configuration shares the original synthetic generator output.
        from adaptive_uav_sar.heatmap_corruption.spatial_displacement import (
            gaussian_mixture_heatmap,
        )
        self.assertEqual(list(self.scenarios), [f'C{i}' for i in range(7)])
        np.testing.assert_array_equal(self.reference, gaussian_mixture_heatmap(size=100))
        for scenario in self.scenarios.values():
            np.testing.assert_array_equal(scenario.ground_truth, self.reference)

    def test_identity(self):
        # C0 is an exact identity, not a small perturbation of the reference.
        scenario = self.scenarios['C0']
        np.testing.assert_array_equal(scenario.corrupted_prior, self.reference)
        self.assertEqual(scenario.metadata['whole_map_tv'], 0.0)
        self.assertEqual(scenario.metadata['corruption_info']['dx'], 0)
        self.assertEqual(scenario.metadata['corruption_info']['dy'], 0)

    def test_map_invariants(self):
        # All maps are normalized, nonnegative, finite and mask-compliant.
        for name, scenario in self.scenarios.items():
            with self.subTest(corruption=name):
                for array in (scenario.ground_truth, scenario.corrupted_prior,
                              scenario.uniform_prior):
                    self.assertEqual(array.shape, (100, 100))
                    self.assertTrue(np.isfinite(array).all())
                    self.assertTrue((array >= 0).all())
                    self.assertAlmostEqual(float(array.sum()), 1.0, places=12)
                    self.assertTrue((array[~scenario.target_valid_mask] == 0).all())
                for mask in (scenario.target_valid_mask, scenario.uav_traversable_mask,
                             scenario.reachable_mask):
                    self.assertEqual(mask.dtype, np.dtype(bool))
                    self.assertEqual(mask.shape, (100, 100))
                    self.assertTrue(mask.all())
                self.assertEqual(scenario.start_position, (50, 50))
                self.assertFalse(scenario.invalid_cells_as_obstacles)
                scenario.validate_config(phase6_simulation_config())

    def test_wrap_metadata(self):
        # Displacement must be the recorded periodic shift, with unchanged support size.
        for name in ('C1', 'C2'):
            scenario = self.scenarios[name]
            info = scenario.metadata['corruption_info']
            self.assertEqual(info['mode'], 'wrap')
            self.assertEqual(info['seed'], 43)
            expected = np.roll(self.reference, (info['dy'], info['dx']), axis=(0, 1))
            np.testing.assert_array_equal(scenario.corrupted_prior, expected)
            self.assertAlmostEqual(info['achieved_alpha'], info['displacement_distance'] /
                                   info['max_displacement'])
            self.assertGreater(info['displacement_distance'], 0.0)
            self.assertGreater(scenario.metadata['whole_map_tv'], 0.0)

    def test_confidence_support(self):
        # Overconfidence sharpens existing support without introducing or losing cells.
        for name, gamma in (('C3', 5 / 3), ('C4', 7.0)):
            scenario = self.scenarios[name]
            info = scenario.metadata['corruption_info']
            np.testing.assert_array_equal(scenario.corrupted_prior > 0, self.reference > 0)
            self.assertAlmostEqual(info['gamma'], gamma)
            self.assertLess(info['entropy_change'], 0.0)
        self.assertGreater(self.scenarios['C4'].corrupted_prior.max(),
                           self.scenarios['C3'].corrupted_prior.max())

    def test_weighting_support(self):
        # Partial weighting retains support; maximal weighting removes a selected region.
        partial = self.scenarios['C5']
        maximum = self.scenarios['C6']
        np.testing.assert_array_equal(partial.corrupted_prior > 0, self.reference > 0)
        self.assertTrue(np.any((self.reference > 0) & (maximum.corrupted_prior == 0)))
        self.assertFalse(np.any((self.reference == 0) & (maximum.corrupted_prior > 0)))
        for scenario in (partial, maximum):
            info = scenario.metadata['corruption_info']
            self.assertEqual((info['m'], info['k'], info['mode'], info['seed']),
                             (5, 2, 'max_tv', 43))
            self.assertEqual(info['x_edges'], list(range(0, 101, 20)))
            self.assertEqual(info['y_edges'], list(range(0, 101, 20)))
            self.assertAlmostEqual(sum(r['original_mass'] for r in info['regions']),
                                   sum(r['final_mass'] for r in info['regions']))
        removed = [r for r in maximum.metadata['corruption_info']['regions']
                   if r['final_mass'] == 0]
        self.assertEqual(len(removed), 1)
        y0, y1, x0, x1 = removed[0]['bounds']
        self.assertTrue((maximum.corrupted_prior[y0:y1, x0:x1] == 0).all())

    def test_pre_floor_metadata(self):
        # Keep unsupported cells and preserve the existing actual TV diagnostics.
        for c in PHASE6_CORRUPTIONS:
            scenario = self.scenarios[c.corruption_id]
            q = scenario.corrupted_prior
            metadata = scenario.metadata
            self.assertEqual(metadata['corruption'], c.family)
            self.assertEqual(metadata['alpha'], c.alpha)
            self.assertEqual(metadata['corruption_seed'], c.seed)
            self.assertEqual(metadata['pre_floor_zero_support_count'], int((q == 0).sum()))
            self.assertGreater(metadata['pre_floor_zero_support_count'], 0)
            self.assertAlmostEqual(metadata['whole_map_tv'],
                                   float(0.5 * np.abs(self.reference - q).sum()))
            self.assertEqual(metadata['corruption_masked_mass'], 0.0)

    def test_immutable_maps_and_metadata(self):
        # A caller cannot accidentally change shared prepared inputs.
        scenario = self.scenarios['C1']
        for array in (scenario.ground_truth, scenario.corrupted_prior, scenario.uniform_prior,
                      scenario.target_valid_mask, scenario.uav_traversable_mask,
                      scenario.reachable_mask):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        metadata = scenario.metadata
        metadata['corruption_info']['dx'] = 999
        self.assertNotEqual(scenario.metadata['corruption_info']['dx'], 999)

    def test_determinism(self):
        # Repeated generation is deterministic and creates fresh scenario objects.
        second = prepare_corruption_scenarios()
        for name, first in self.scenarios.items():
            self.assertIsNot(first, second[name])
            np.testing.assert_array_equal(first.corrupted_prior, second[name].corrupted_prior)
            self.assertEqual(first.metadata, second[name].metadata)

    def test_preparation_once_per_map(self):
        # The original generator runs once and preparation runs once per configuration.
        from adaptive_uav_sar import scenario_preparation as preparation
        from adaptive_uav_sar.heatmap_corruption import spatial_displacement as displacement
        with patch.object(displacement, 'gaussian_mixture_heatmap',
                          wraps=displacement.gaussian_mixture_heatmap) as generator:
            with patch.object(preparation, 'prepare_scenario',
                              wraps=preparation.prepare_scenario) as prepare:
                prepare_corruption_scenarios()
        generator.assert_called_once_with(size=100)
        self.assertEqual(prepare.call_count, 7)
        self.assertTrue(all(call.args[0] is prepare.call_args_list[0].args[0]
                            for call in prepare.call_args_list))


if __name__ == '__main__':
    unittest.main()
