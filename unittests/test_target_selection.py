"""Unit and integration checks for deterministic controlled target selection."""
from dataclasses import dataclass
import unittest

import numpy as np

from adaptive_uav_sar.experiments.regional_analysis import RegionalAnalysis
from adaptive_uav_sar.experiments.target_selection import (
    SCENARIO_LABELS, TargetCandidate, describe_target, eligibility_labels,
    enumerate_candidates, select_scenario_targets, select_targets,
)


@dataclass(frozen=True)
class RegionFixture:
    """Minimal region identifier for isolated predicate/selection tests."""
    id: int


def region(i=0, p=.4, q=.2, pc='high', qc='high'):
    return RegionalAnalysis(RegionFixture(i), True, p, q, pc, qc, 1, 1)


def candidate(row, col, distance, region_id=0, labels=('T1',)):
    return TargetCandidate((row, col), distance, .01, .01, region(region_id), labels)


class TestTargetSelection(unittest.TestCase):
    def test_overlapping_labels(self):
        # Exact half-mass boundary belongs to T2 even if the region stays high.
        self.assertEqual(eligibility_labels(region(), .01), ('T1', 'T2'))

    def test_t2_boundary(self):
        # A positive mass just above half must not qualify for T2.
        self.assertEqual(eligibility_labels(region(q=.200001), .01), ('T1',))

    def test_support_loss(self):
        # Distinguish a missing entire region from an unsupported cell.
        self.assertEqual(eligibility_labels(region(q=0, qc='zero'), 0), ('T3a',))
        self.assertEqual(eligibility_labels(region(), 0), ('T3b',))

    def test_low_scenarios(self):
        # T4 requires low in both maps; T5 includes exact doubling.
        self.assertEqual(eligibility_labels(region(p=.1, q=.1, pc='low', qc='low'), .01), ('T4',))
        self.assertEqual(eligibility_labels(region(p=.1, q=.2, pc='low'), .01), ('T5',))
        self.assertEqual(eligibility_labels(region(p=.1, q=.199, pc='low'), .01), ())

    def test_no_label(self):
        # Eligible cells can match none of the experimental scenarios.
        self.assertEqual(eligibility_labels(region(pc='medium'), .01), ())

    def test_empty(self):
        # Record absent scenarios without manufacturing a target.
        result = select_scenario_targets((), 'T1')
        self.assertEqual((result.candidate_count, result.shortfall), (0, 3))
        self.assertIsNotNone(result.unavailable_reason)

    def test_single(self):
        # A single candidate fills the middle stratum only.
        result = select_scenario_targets((candidate(0, 1, 4),), 'T1')
        self.assertEqual(result.selections[0].percentile, 50)
        self.assertEqual(result.shortfall, 2)
        self.assertEqual(result.selections[0].distance_deviation, 0)

    def test_two(self):
        # Equal-distance candidates use row/column order for near and far.
        a, b = candidate(1, 0, 2), candidate(0, 1, 2)
        result = select_scenario_targets((a, b), 'T1')
        self.assertEqual([s.percentile for s in result.selections], [10, 90])
        self.assertEqual([s.candidate for s in result.selections], [b, a])
        self.assertEqual(result.shortfall, 1)

    def test_linear_quantiles(self):
        # Quantiles use all cells equally and permit reuse of a single region.
        pool = tuple(candidate(0, i, float(i)) for i in range(5))
        result = select_scenario_targets(pool, 'T1')
        np.testing.assert_allclose([s.requested_distance for s in result.selections], [.4, 2, 3.6])
        self.assertEqual([s.candidate.position for s in result.selections], [(0, 0), (0, 2), (0, 4)])

    def test_diversity(self):
        # A different region wins even when farther from the desired quantile.
        pool = (candidate(0, 0, 1), candidate(0, 1, 2), candidate(0, 2, 3),
                candidate(1, 0, 100, 1), candidate(2, 0, 200, 2))
        result = select_scenario_targets(pool, 'T1')
        self.assertEqual([s.candidate.region_id for s in result.selections], [0, 1, 2])
        self.assertEqual(result.selections[1].distance_deviation, 97)

    def test_determinism(self):
        # Input ordering cannot affect ties or the final selected coordinates.
        pool = tuple(candidate(0, i, 1) for i in range(5))
        self.assertEqual(select_scenario_targets(pool, 'T1'), select_scenario_targets(pool[::-1], 'T1'))

    def test_filter_and_overlap(self):
        # The same coordinate can be selected separately under two labels.
        a = candidate(0, 1, 1, labels=('T1', 'T2'))
        b = candidate(0, 2, 2, labels=())
        for label in ('T1', 'T2'):
            result = select_scenario_targets((a, b), label)
            self.assertEqual(result.candidate_count, 1)
            self.assertEqual(result.selections[0].candidate.eligibility_labels, ('T1', 'T2'))
            self.assertEqual(result.selections[0].scenario_label, label)

    def test_invalid_input(self):
        # Reject unknown labels and duplicate matching cell coordinates.
        a = candidate(0, 1, 1)
        with self.assertRaises(ValueError):
            select_scenario_targets((a,), 'unknown')
        with self.assertRaises(ValueError):
            select_scenario_targets((a, a), 'T1')


class TestTargetIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from adaptive_uav_sar.experiments.corruption_configs import (
            prepare_corruption_scenarios, phase6_simulation_config,
        )
        cls.maps = prepare_corruption_scenarios()
        cls.config = phase6_simulation_config()

    def test_all_maps(self):
        # All 42 pairs retain exact candidate counts and valid distinct selections.
        for key, scenario in self.maps.items():
            with self.subTest(corruption=key):
                candidates = enumerate_candidates(scenario, self.config)
                results = select_targets(scenario, self.config)
                self.assertEqual(tuple(r.scenario_label for r in results), SCENARIO_LABELS)
                for r in results:
                    self.assertEqual(r.candidate_count, sum(r.scenario_label in c.eligibility_labels for c in candidates))
                    self.assertEqual(len(r.selections), min(3, r.candidate_count))
                    self.assertEqual(len({s.candidate.position for s in r.selections}), len(r.selections))
                    for s in r.selections:
                        self.assertIn(r.scenario_label, s.candidate.eligibility_labels)

    def test_identity(self):
        # Identity cannot lose regional or cell support or double regional mass.
        results = {r.scenario_label: r for r in select_targets(self.maps['C0'], self.config)}
        for label in ('T2', 'T3a', 'T3b', 'T5'):
            self.assertEqual(results[label].candidate_count, 0)
        self.assertGreater(results['T1'].candidate_count, 0)
        self.assertGreater(results['T4'].candidate_count, 0)

    def test_matched_coordinate(self):
        # The same eligible coordinate can be described under every corruption.
        c = enumerate_candidates(self.maps['C0'], self.config)[0]
        for scenario in self.maps.values():
            actual = describe_target(scenario, self.config, c.position)
            self.assertEqual(actual.reference_probability, c.reference_probability)
            self.assertEqual(actual.distance, c.distance)
            self.assertEqual(actual.corrupted_probability, scenario.corrupted_prior[c.position])

    def test_masks_and_start(self):
        # A valid but unreachable positive cell, an invalid cell and the start are excluded.
        from adaptive_uav_sar.scenario_preparation import prepare_scenario
        from adaptive_uav_sar.simulation.config import SimulationConfig
        p = np.ones((4, 4))
        valid = np.ones_like(p, dtype=bool)
        valid[0, 1] = False
        traversable = np.ones_like(valid)
        traversable[:, 2] = False
        config = SimulationConfig(start_position=(0, 0), regions_per_axis=2)
        scenario = prepare_scenario(p, config, alpha=0, target_valid_mask=valid,
                                    uav_traversable_mask=traversable)
        cells = {c.position for c in enumerate_candidates(scenario, config)}
        self.assertEqual(cells, {(r, c) for r in range(4) for c in range(2)} - {(0, 0), (0, 1)})
        for position in ((0, 0), (0, 1), (0, 3), (-1, 0)):
            with self.assertRaises(ValueError):
                describe_target(scenario, config, position)

    def test_repeated_selection(self):
        # Selection is deterministic and does not modify prepared maps.
        scenario = self.maps['C2']
        before = scenario.corrupted_prior.copy()
        self.assertEqual(select_targets(scenario, self.config), select_targets(scenario, self.config))
        np.testing.assert_array_equal(before, scenario.corrupted_prior)


if __name__ == '__main__':
    unittest.main()
