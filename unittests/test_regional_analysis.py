"""Regional classifications, probability ranks and prepared-map integration."""
from dataclasses import FrozenInstanceError, replace
import unittest

import numpy as np

from adaptive_uav_sar.experiments.regional_analysis import classify_regions, analyze_regions


class TestRegionClassification(unittest.TestCase):
    def test_group_sizes(self):
        # Verify rounded-up group sizes for every positive count from 1 to 25.
        for n in range(1, 26):
            with self.subTest(n=n):
                masses = {i: float(i + 1) for i in range(n)}
                classes = classify_regions(masses, masses)
                k = (n + 4) // 5
                self.assertEqual(list(classes.values()).count('high'), k)
                self.assertEqual(list(classes.values()).count('low'), min(k, n-k))
                self.assertEqual(classes[n-1], 'high')
                if n > 1:
                    self.assertEqual(classes[0], 'low')

    def test_ties(self):
        # Equal masses use ascending IDs in one descending-mass ordering.
        masses = {i: 0.2 for i in reversed(range(5))}
        self.assertEqual(classify_regions(masses, masses),
                         {0:'high', 1:'medium', 2:'medium', 3:'medium', 4:'low'})

    def test_accessibility(self):
        # Inaccessible positive and zero regions are excluded from classification.
        self.assertEqual(classify_regions({0:.8, 1:.15, 2:.05, 3:0., 4:0.}, {1,2,3}),
                         {0:None, 1:'high', 2:'low', 3:'zero', 4:None})

    def test_zero_only(self):
        # Reachable regions can all have zero mass when truth is disconnected.
        self.assertEqual(classify_regions({0:1., 1:0.}, {1}), {0:None, 1:'zero'})

    def test_no_accessible(self):
        # An empty accessibility subset yields no classifications.
        self.assertEqual(classify_regions({0:1.}, []), {0:None})

    def test_tiny_positive(self):
        # Positive support is never rounded to zero.
        self.assertEqual(classify_regions({0:1., 1:1e-300, 2:0.}, {0,1,2}),
                         {0:'high', 1:'low', 2:'zero'})

    def test_invalid(self):
        # Reject invalid masses and region IDs instead of silently dropping them.
        for mass in (-1., float('inf'), float('nan')):
            with self.subTest(mass=mass), self.assertRaises(ValueError):
                classify_regions({0:mass}, {0})
        with self.assertRaises(ValueError):
            classify_regions({0:1.}, {1})

    def test_input_unchanged(self):
        # Classification leaves the input mapping unchanged.
        masses = {2:.2, 0:.5, 1:.3}
        before = masses.copy()
        classify_regions(masses, iter(masses))
        self.assertEqual(masses, before)


class TestRegionalIntegration(unittest.TestCase):
    def setUp(self):
        from adaptive_uav_sar.scenario_preparation import prepare_scenario
        from adaptive_uav_sar.simulation.config import SimulationConfig
        self.prepare = prepare_scenario
        self.config = SimulationConfig(regions_per_axis=2, start_position=(0,0))

    def test_identity_and_ranks(self):
        # Verify canonical IDs, exact identity, tied ranks and zero classification.
        p = np.array([[.5,.25],[.25,0.]])
        rows = analyze_regions(self.prepare(p, self.config, alpha=0), self.config)
        self.assertEqual([r.region_id for r in rows], list(range(4)))
        self.assertEqual([r.reference_rank for r in rows], [1,2,2,4])
        self.assertEqual([r.reference_class for r in rows], ['high','medium','low','zero'])
        for row in rows:
            self.assertEqual(row.reference_mass, row.corrupted_mass)
            self.assertEqual(row.reference_class, row.corrupted_class)
            self.assertEqual(row.reference_rank, row.corrupted_rank)

    def test_independent_classifications(self):
        # Verify classes follow each map independently after actual displacement.
        p = np.array([[.8,.2],[0.,0.]])
        scenario = self.prepare(p, self.config, alpha=1., mode='wrap')
        rows = analyze_regions(scenario, self.config)
        self.assertEqual(rows[0].reference_class, 'high')
        self.assertEqual(rows[0].corrupted_class, 'zero')
        self.assertEqual(rows[3].corrupted_class, 'high')

    def test_unreachable_mass_and_rank(self):
        # Inaccessible mass still contributes to full-partition rank and totals.
        p = np.zeros((4,4)); p[0,0]=.2; p[0,3]=.8
        mask = np.ones((4,4), dtype=bool); mask[:,1]=False
        scenario = self.prepare(p, self.config, alpha=0, uav_traversable_mask=mask)
        rows = analyze_regions(scenario, self.config)
        self.assertEqual(rows[0].reference_class, 'high')
        self.assertEqual(rows[0].reference_rank, 2)
        self.assertFalse(rows[1].accessible)
        self.assertIsNone(rows[1].reference_class)
        self.assertEqual(rows[1].reference_mass, .8)
        self.assertEqual(sum(r.reference_mass for r in rows), 1.)

    def test_invalid_but_reachable(self):
        # A physically reachable region can contain no valid target cells.
        valid = np.ones((2,2), dtype=bool); valid[0,1]=False
        scenario = self.prepare(np.ones((2,2)), self.config, alpha=0,
                                target_valid_mask=valid)
        row = analyze_regions(scenario, self.config)[1]
        self.assertTrue(row.accessible)
        self.assertEqual(row.reference_class, 'zero')

    def test_uneven_geometry(self):
        # Reuse canonical uneven rectangular geometry and conserve total mass.
        scenario = self.prepare(np.ones((5,7)), self.config, alpha=0)
        rows = analyze_regions(scenario, self.config)
        self.assertEqual([r.region.shape for r in rows], [(3,4),(3,3),(2,4),(2,3)])
        self.assertAlmostEqual(sum(r.reference_mass for r in rows), 1.)
        self.assertAlmostEqual(rows[0].reference_mass, 12/35)

    def test_no_floor_or_mutation(self):
        # Episode epsilon must not affect pre-floor classification or maps.
        scenario = self.prepare(np.array([[1.,0.],[0.,0.]]), self.config, alpha=0)
        before = scenario.corrupted_prior.copy()
        rows = analyze_regions(scenario, self.config)
        self.assertEqual(rows, analyze_regions(scenario, replace(self.config, probability_floor=.1)))
        np.testing.assert_array_equal(scenario.corrupted_prior, before)
        with self.assertRaises(FrozenInstanceError):
            rows[0].reference_mass = 0.

    def test_config_compatibility(self):
        # Changing the environment start must be rejected before analysis.
        scenario = self.prepare(np.ones((2,2)), self.config, alpha=0)
        with self.assertRaises(ValueError):
            analyze_regions(scenario, replace(self.config, start_position=(1,1)))

    def test_all_seven_maps(self):
        # Check actual Phase 6 maps without re-corruption or episode execution.
        from adaptive_uav_sar.experiments.corruption_configs import (
            prepare_corruption_scenarios, phase6_simulation_config)
        scenarios = prepare_corruption_scenarios()
        config = phase6_simulation_config()
        analyses = {key: analyze_regions(s, config) for key,s in scenarios.items()}
        baseline = analyses['C0']
        for key, rows in analyses.items():
            with self.subTest(key=key):
                self.assertEqual(len(rows), 25)
                self.assertTrue(all(r.accessible for r in rows))
                self.assertEqual([r.reference_mass for r in rows],
                                 [r.reference_mass for r in baseline])
                self.assertAlmostEqual(sum(r.corrupted_mass for r in rows), 1.)
                self.assertTrue(all(r.corrupted_class is not None for r in rows))
        self.assertTrue(any(r.reference_mass > 0 and r.corrupted_mass == 0
                            for r in analyses['C6']))


if __name__ == '__main__':
    unittest.main()
