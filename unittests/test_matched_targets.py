"""Tests for matched-target preparation and retained selection provenance."""
from collections import Counter
from dataclasses import FrozenInstanceError, dataclass, replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.experiments.matched_targets import (
    build_matched_targets, target_id,
)
from adaptive_uav_sar.experiments.regional_analysis import RegionalAnalysis
from adaptive_uav_sar.experiments.target_selection import (
    enumerate_candidates, select_scenario_targets,
)
from adaptive_uav_sar.simulation.config import SimulationConfig


@dataclass(frozen=True)
class FixtureRegion:
    """Minimal geometry fixture for exercising the real candidate enumerator."""
    id: int = 0

    @property
    def slices(self):
        return (slice(0, 2), slice(0, 2))

    r0 = c0 = 0


class TestMatchedTargetRegistry(unittest.TestCase):
    def setUp(self):
        # Small fixture maps; regional classifications are deliberately supplied
        # to exercise overlapping, unlabeled and changed eligibility cases.
        self.config = SimulationConfig(start_position=(0, 0), regions_per_axis=1)
        truth = np.array([[.25, .25], [.25, .25]])
        mask = np.ones((2, 2), dtype=bool)
        self.reports = []
        self.regions = {}
        for i in range(7):
            q = truth.copy() if i != 2 else np.array([[.5, 0.], [.25, .25]])
            scenario = SimpleNamespace(ground_truth=truth.copy(), corrupted_prior=q,
                target_valid_mask=mask.copy(), uav_traversable_mask=mask.copy(),
                reachable_mask=mask.copy(), start_position=(0, 0),
                invalid_cells_as_obstacles=False)
            # The supplied regional records isolate the label predicates from
            # region classification. They are synthetic test inputs, not results.
            region = RegionalAnalysis(FixtureRegion(), True, 1.,
                .4 if i == 1 else 1., 'high', 'medium' if i == 3 else 'high', 1, 1)
            self.regions[id(scenario)] = (region,)
            with patch('adaptive_uav_sar.experiments.target_selection.analyze_regions',
                       return_value=(region,)):
                candidates = enumerate_candidates(scenario, self.config)
            labels = ('T1', 'T2') if i == 1 else ('T1',) if i == 0 else ()
            selections = tuple(select_scenario_targets(candidates, label) for label in labels)
            self.reports.append(SimpleNamespace(corruption_id=f'C{i}', scenario=scenario,
                                                selections=selections))

    def build(self, reports=None):
        # Mock only regional analysis, allowing the production enumeration and
        # label predicates to run on each fixture array.
        with patch('adaptive_uav_sar.experiments.target_selection.analyze_regions',
                   side_effect=lambda scenario, config: self.regions[id(scenario)]):
            return build_matched_targets(self.reports if reports is None else reports,
                                         self.config)

    def test_coordinate_id(self):
        # IDs encode zero-based coordinates and are independent of labels.
        self.assertEqual(target_id((33, 37)), 'R033_C037')
        self.assertEqual(target_id((0, 0)), 'R000_C000')
        for invalid in ([1, 2], (True, 2), (-1, 2), (1,), (1., 2)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                target_id(invalid)

    def test_registry_and_provenance(self):
        # Three coordinates are selected nine times across map/label occurrences.
        result = self.build()
        self.assertEqual(len(result.targets), 3)
        self.assertEqual(len(result.provenance), 9)
        self.assertEqual(len(result.matched), 21)
        self.assertEqual(len({p.target_id for p in result.provenance}), 3)
        self.assertEqual({p.selection.scenario_label for p in result.provenance}, {'T1', 'T2'})
        self.assertEqual(len({(m.corruption_id, m.target_id) for m in result.matched}), 21)

    def test_actual_labels(self):
        # The same coordinate may have multiple, changed or no labels.
        records = {(m.corruption_id, m.target.position): m for m in self.build().matched}
        self.assertEqual(records['C0', (0, 1)].eligibility_labels, ('T1',))
        self.assertEqual(records['C1', (0, 1)].eligibility_labels, ('T1', 'T2'))
        self.assertEqual(records['C2', (0, 1)].eligibility_labels, ('T3b',))
        self.assertEqual(records['C3', (0, 1)].eligibility_labels, ())

    def test_epsilon_grids(self):
        # Union levels must not leak into the narrower label-specific grid.
        records = {(m.corruption_id, m.target.position): m for m in self.build().matched}
        overlap = records['C1', (0, 1)]
        self.assertEqual(overlap.epsilon_ids, ('E0', 'E1', 'E2', 'E3'))
        self.assertEqual(overlap.requested_labels, ('T1', 'T2'))
        self.assertEqual(overlap.epsilon_ids_for_label('T2'), ('E0', 'E1'))
        unlabeled = records['C3', (0, 1)]
        self.assertEqual(unlabeled.requested_labels, (None,))
        self.assertEqual(unlabeled.epsilon_ids, ('E0', 'E1'))
        self.assertEqual(unlabeled.epsilon_ids_for_label(None), ('E0', 'E1'))
        with self.assertRaises(ValueError):
            unlabeled.epsilon_ids_for_label('T1')
        with self.assertRaises(ValueError):
            overlap.epsilon_ids_for_label(None)

    def test_deterministic_order(self):
        # Changing report and selection order must not change the registry.
        first = self.build()
        shuffled = [SimpleNamespace(corruption_id=r.corruption_id, scenario=r.scenario,
                    selections=tuple(replace(s, selections=tuple(reversed(s.selections)))
                                     for s in reversed(r.selections)))
                    for r in reversed(self.reports)]
        self.assertEqual(first, self.build(shuffled))
        self.assertEqual([t.position for t in first.targets], [(0, 1), (1, 0), (1, 1)])

    def test_enumeration_once(self):
        # Reuse one coordinate index per corruption rather than rescan per target.
        with patch('adaptive_uav_sar.experiments.matched_targets.enumerate_candidates',
                   wraps=enumerate_candidates) as enumerate_map:
            self.build()
        self.assertEqual(enumerate_map.call_count, 7)

    def test_missing_duplicate_reports(self):
        # A partial or duplicated corruption suite must not silently proceed.
        for reports in (self.reports[:-1], self.reports + [self.reports[0]]):
            with self.assertRaises(ValueError):
                self.build(reports)

    def test_inconsistent_environment(self):
        # Shared physical coordinate IDs require identical environments.
        self.reports[6].scenario.ground_truth[0, 0] = .5
        with self.assertRaisesRegex(ValueError, 'Inconsistent matched environment'):
            self.build()

    def test_stale_selection(self):
        # Reject stale original cell/region diagnostics rather than lose provenance.
        result = self.reports[0].selections[0]
        selection = result.selections[0]
        changed = replace(selection, candidate=replace(selection.candidate,
                                                       corrupted_probability=.123))
        self.reports[0].selections = (replace(result, selections=(changed,) + result.selections[1:]),)
        with self.assertRaisesRegex(ValueError, 'Stale selection'):
            self.build()

    def test_duplicate_selection_occurrence(self):
        # A repeated map/label/percentile occurrence is malformed, not a new target.
        self.reports[0].selections *= 2
        with self.assertRaisesRegex(ValueError, 'Duplicate selection occurrence'):
            self.build()

    def test_immutable_records_and_inputs(self):
        # Analysis does not change supplied arrays and records cannot be reassigned.
        before = [r.scenario.corrupted_prior.copy() for r in self.reports]
        registry = self.build()
        for r, original in zip(self.reports, before):
            np.testing.assert_array_equal(r.scenario.corrupted_prior, original)
        with self.assertRaises(FrozenInstanceError):
            registry.targets[0].position = (0, 0)
        with self.assertRaises(FrozenInstanceError):
            registry.matched[0].corruption_id = 'C9'


class TestRealMatchedTargets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from adaptive_uav_sar.experiments.preparation_diagnostics import prepare_diagnostics
        cls.reports = prepare_diagnostics()
        cls.registry = build_matched_targets(cls.reports)

    def test_protocol_counts(self):
        # Verify the established Step 6.8 counts against actual regenerated maps.
        r = self.registry
        self.assertEqual((len(r.targets), len(r.provenance), len(r.matched)), (45, 63, 315))
        self.assertEqual(Counter(m.corruption_id for m in r.matched),
                         {f'C{i}': 45 for i in range(7)})

    def test_recomputed_diagnostics(self):
        # Compare every matched record with the existing pre-floor enumerator.
        from adaptive_uav_sar.experiments.corruption_configs import phase6_simulation_config
        for report in self.reports:
            indexed = {c.position: c for c in enumerate_candidates(report.scenario,
                                                                   phase6_simulation_config())}
            for m in self.registry.matched:
                if m.corruption_id == report.corruption_id:
                    self.assertEqual(m.candidate, indexed[m.target.position])
                    self.assertEqual(m.candidate.corrupted_probability,
                                     report.scenario.corrupted_prior[m.target.position])

    def test_selection_provenance(self):
        # Original selection data remain exactly accessible through Group A records.
        expected = [(r.corruption_id, s) for r in self.reports
                    for result in r.selections for s in result.selections]
        self.assertEqual([(p.corruption_id, p.selection) for p in self.registry.provenance], expected)

    def test_union_and_label_specific_grids(self):
        # Every matched target has a valid union grid and per-label applicability.
        from adaptive_uav_sar.experiments.experiment_config import epsilon_ids_for_label
        for m in self.registry.matched:
            union = set()
            for label in m.requested_labels:
                self.assertEqual(m.epsilon_ids_for_label(label), epsilon_ids_for_label(label))
                union.update(m.epsilon_ids_for_label(label))
            self.assertEqual(set(m.epsilon_ids), union)
        self.assertTrue(any(not m.eligibility_labels for m in self.registry.matched))

    def test_archive_crosscheck_counts(self):
        # Independent Step 6.8 archive cross-check: validate the expected
        # per-map counts of unlabeled, overlapping and full-grid conditions.
        expected = [(0, 0, 36), (12, 0, 25), (5, 0, 20), (0, 0, 36),
                    (1, 10, 28), (0, 10, 36), (1, 0, 36)]
        for i, counts in enumerate(expected):
            records = [m for m in self.registry.matched if m.corruption_id == f'C{i}']
            actual = (sum(not m.eligibility_labels for m in records),
                      sum(len(m.eligibility_labels) > 1 for m in records),
                      sum(len(m.epsilon_ids) == 4 for m in records))
            self.assertEqual(actual, counts, f'C{i}')

    def test_deterministic(self):
        # The same prepared maps produce identical records regardless of input order.
        self.assertEqual(self.registry, build_matched_targets(reversed(self.reports)))


if __name__ == '__main__':
    unittest.main()
