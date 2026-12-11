"""Tests for research-only map information and floor diagnostics."""
import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from adaptive_uav_sar.experiments.map_metrics import (
    analyze_map_information, analyze_probability_floor, analyze_target_probabilities,
    jensen_shannon_divergence, probability_ratio, spearman_correlation,
)


class TestMapMetricMath(unittest.TestCase):
    def test_identity(self):
        # Identical maps have no divergence.
        p = np.array([[.25, .75, 0]])
        self.assertEqual(jensen_shannon_divergence(p, p), 0)

    def test_disjoint(self):
        # Disjoint point masses have exactly one bit of JSD.
        self.assertEqual(jensen_shannon_divergence(np.array([[1, 0]]), np.array([[0, 1]])), 1)

    def test_partial_overlap(self):
        # Known value and symmetry distinguish divergence from distance.
        p, q = np.array([[1., 0]]), np.array([[.5, .5]])
        self.assertAlmostEqual(jensen_shannon_divergence(p, q), .3112781244591328)
        self.assertEqual(jensen_shannon_divergence(p, q), jensen_shannon_divergence(q, p))

    def test_subnormal_support(self):
        # Positive subnormal cells must not produce log-of-zero NaNs.
        p = np.array([[1., np.nextafter(0., 1.)]])
        self.assertTrue(np.isfinite(jensen_shannon_divergence(p, np.array([[1., 0.]]))))

    def test_invalid_maps(self):
        # Reject malformed, unnormalized, negative and nonfinite maps.
        p = np.array([[1., 0.]])
        for q in (np.array([1., 0.]), np.array([[1.]]), np.array([[2., 0.]]),
                  np.array([[2., -1.]]), np.array([[np.nan, 0.]])):
            with self.subTest(q=q), self.assertRaises(ValueError):
                jensen_shannon_divergence(p, q)

    def test_rank_identity_and_reverse(self):
        # Perfect monotonic orders have correlations +1 and -1.
        p = np.array([0, 1, 2, 3])
        self.assertEqual(spearman_correlation(p, p**2), 1)
        self.assertAlmostEqual(spearman_correlation(p, -p), -1)

    def test_average_ties(self):
        # Average ranks [1.5,1.5,3,4] and [1,2,3.5,3.5].
        self.assertAlmostEqual(spearman_correlation(np.array([0, 0, 1, 2]),
                                                    np.array([0, 1, 2, 2])), 8/9)

    def test_constant_ranks(self):
        # A constant vector, including one element, has undefined correlation.
        self.assertIsNone(spearman_correlation(np.array([0, 0]), np.array([0, 1])))
        self.assertIsNone(spearman_correlation(np.array([1]), np.array([1])))

    def test_invalid_ranks(self):
        # Rank vectors must be aligned and finite.
        for q in (np.array([]), np.array([1, 2]), np.array([np.inf])):
            with self.assertRaises(ValueError):
                spearman_correlation(np.array([1]), q)

    def test_ratios(self):
        # Zero numerator differs from an undefined zero denominator.
        self.assertEqual(probability_ratio(.2, .5), 2.5)
        self.assertEqual(probability_ratio(.2, 0), 0)
        self.assertIsNone(probability_ratio(0, 0))
        self.assertIsNone(probability_ratio(0, .5))
        with self.assertRaises(ValueError):
            probability_ratio(-1, 1)


class TestPreparedMapMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from adaptive_uav_sar.experiments.corruption_configs import (
            prepare_corruption_scenarios, phase6_simulation_config,
        )
        cls.scenarios = prepare_corruption_scenarios()
        cls.config = phase6_simulation_config()

    def test_identity_metrics(self):
        # C0 retains entropy, support and rank ordering.
        m = analyze_map_information(self.scenarios['C0'], self.config)
        self.assertEqual(m.total_variation, 0)
        self.assertEqual(m.jensen_shannon_divergence_bits, 0)
        self.assertEqual(m.entropy_change_bits, 0)
        self.assertEqual(m.lost_reference_mass, 0)
        self.assertEqual(m.regional_spearman, 1)
        self.assertEqual(m.reference_zero_count, m.corrupted_zero_count)
        with self.assertRaises(FrozenInstanceError):
            m.total_variation = 1

    def test_all_maps(self):
        # Actual corruption TV agrees with existing metadata; support counts are exact.
        for name, s in self.scenarios.items():
            with self.subTest(name=name):
                m = analyze_map_information(s, self.config)
                self.assertAlmostEqual(m.total_variation, s.metadata['whole_map_tv'])
                self.assertAlmostEqual(m.lost_reference_mass, s.ground_truth[s.corrupted_prior == 0].sum())
                self.assertEqual(m.corrupted_zero_count, s.metadata['pre_floor_zero_support_count'])
                self.assertTrue(0 <= m.jensen_shannon_divergence_bits <= 1)
                if name in ('C3', 'C4'):
                    self.assertEqual(m.lost_reference_mass, 0)
                    self.assertLess(m.entropy_change_bits, 0)
                if name in ('C1', 'C2'):
                    self.assertAlmostEqual(m.entropy_change_bits, 0)

    def test_target_ratios(self):
        # A T3a target has zero pre-floor cell and region ratios.
        m = analyze_target_probabilities(self.scenarios['C6'], self.config, (33, 37))
        self.assertEqual(m.cell_probability_ratio, 0)
        self.assertEqual(m.region_probability_ratio, 0)
        self.assertEqual(m.region_id, 6)

    def test_floor_levels(self):
        # Each epsilon restores support on a fresh copy of the same map.
        s = self.scenarios['C6']
        prior = s.corrupted_prior.copy()
        for epsilon in (0, .01, .05, .10):
            with self.subTest(epsilon=epsilon):
                m = analyze_probability_floor(s, self.config, (33, 37), epsilon)
                self.assertAlmostEqual(m.allocated_mass, epsilon)
                self.assertEqual(m.before.corrupted_probability, 0)
                self.assertAlmostEqual(m.after.corrupted_probability, epsilon / m.zero_count_before)
                self.assertEqual(m.zero_count_after, 0 if epsilon else m.zero_count_before)
                self.assertEqual(m.before, analyze_target_probabilities(s, self.config, (33, 37)))
        np.testing.assert_array_equal(s.corrupted_prior, prior)

    def test_ineligible_target(self):
        # Research diagnostics enforce controlled target eligibility.
        with self.assertRaises(ValueError):
            analyze_probability_floor(self.scenarios['C0'], self.config, (50, 50), .01)

    def test_full_support(self):
        # A floor allocates nothing if all valid cells already have support.
        from adaptive_uav_sar.scenario_preparation import prepare_scenario
        from adaptive_uav_sar.simulation.config import SimulationConfig
        config = SimulationConfig(regions_per_axis=2)
        s = prepare_scenario(np.full((2, 2), .25), config, alpha=0)
        m = analyze_probability_floor(s, config, (0, 0), .10)
        self.assertEqual(m.allocated_mass, 0)
        self.assertEqual(m.before, m.after)

    def test_masked_floor(self):
        # Invalid cells never receive floor mass or count as valid zero cells.
        from adaptive_uav_sar.scenario_preparation import prepare_scenario
        from adaptive_uav_sar.simulation.config import SimulationConfig
        config = SimulationConfig(regions_per_axis=2)
        p = np.array([[.75, .25], [0., 0.]])
        valid = np.array([[True, True], [True, False]])
        s = prepare_scenario(p, config, alpha=0, target_valid_mask=valid)
        m = analyze_probability_floor(s, config, (0, 0), .10)
        self.assertEqual(m.zero_count_before, 1)
        self.assertEqual(m.zero_count_after, 0)
        self.assertAlmostEqual(m.allocated_mass, .10)
        self.assertAlmostEqual(m.after.corrupted_probability, .675)
        self.assertEqual(analyze_map_information(s, config).reference_zero_count, 1)

    def test_floor_changes_rank(self):
        # A newly supported region can outrank a formerly positive region.
        from adaptive_uav_sar.scenario_preparation import prepare_scenario
        from adaptive_uav_sar.simulation.config import SimulationConfig
        config = SimulationConfig(regions_per_axis=2)
        s = prepare_scenario(np.array([[.49, .49], [.02, 0.]]), config, alpha=0)
        m = analyze_probability_floor(s, config, (1, 0), .10)
        self.assertEqual(m.before.corrupted_region_rank, 3)
        self.assertEqual(m.after.corrupted_region_rank, 4)
        self.assertAlmostEqual(m.after.region_probability_ratio, .9)
