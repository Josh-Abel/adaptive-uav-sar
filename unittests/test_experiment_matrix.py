"""Verify requested matrix expansion and deterministic identities."""
from collections import Counter
from dataclasses import FrozenInstanceError
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.experiments.experiment_config import ExperimentConfig
from adaptive_uav_sar.experiments.experiment_matrix import (
    array_fingerprint, build_experiment_matrix, content_id,
)
import test_matched_targets as fixtures


class TestExperimentMatrix(unittest.TestCase):
    def setUp(self):
        # Reuse the previous step's actual enumeration fixtures and region mocks.
        self.fixture = fixtures.TestMatchedTargetRegistry()
        self.fixture.setUp()
        for report in self.fixture.reports:
            report.scenario.uniform_prior = report.scenario.ground_truth.copy()

    def build(self, config=None, reports=None):
        # Region analysis is mocked only; matrix, registry and predicates are real.
        with patch('adaptive_uav_sar.experiments.target_selection.analyze_regions',
                   side_effect=lambda scenario, config: self.fixture.regions[id(scenario)]):
            return build_experiment_matrix(self.fixture.reports if reports is None else reports,
                                           config)

    def test_canonical_hash(self):
        # Dictionary insertion order cannot change a content ID.
        self.assertEqual(content_id('req', {'a': 1, 'b': 2}),
                         content_id('req', {'b': 2, 'a': 1}))
        with self.assertRaises(ValueError):
            content_id('req', {'x': float('nan')})

    def test_exact_array_fingerprint(self):
        # Shape, dtype and even one representable floating-point change matter.
        a = np.array([[.25, .75]])
        self.assertEqual(array_fingerprint(a), array_fingerprint(a.copy()))
        self.assertNotEqual(array_fingerprint(a), array_fingerprint(a.T))
        self.assertNotEqual(array_fingerprint(a), array_fingerprint(a.astype(np.float32)))
        b = a.copy(); b[0, 0] = np.nextafter(b[0, 0], 1.)
        self.assertNotEqual(array_fingerprint(a), array_fingerprint(b))

    def test_unique_requests(self):
        # All analysis rows have distinct full identifiers, even when conditions coincide.
        matrix = self.build()
        self.assertEqual(len({r.request_id for r in matrix.requests}), len(matrix.requests))
        self.assertTrue(all(r.request_id.startswith('req_') and len(r.request_id) == 68
                            for r in matrix.requests))
        self.assertLess(matrix.unique_named_conditions, len(matrix.requests))
        self.assertTrue(matrix.experiment_id.startswith('exp_'))

    def test_group_a_provenance(self):
        # A uses exactly the original selection labels and percentiles.
        matrix = self.build()
        expected = {(p.corruption_id, p.target_id, p.selection.scenario_label,
                     p.selection.percentile) for p in matrix.registry.provenance}
        actual = {(r.corruption_id, r.target_id, r.requested_label, r.selection_percentile)
                  for r in matrix.requests if r.group == 'A'}
        self.assertEqual(actual, expected)

    def test_groups_bc_labels(self):
        # B/C retain actual eligibility including unlabeled cases and no fake percentile.
        matrix = self.build()
        expected = {(m.corruption_id, m.target_id, label) for m in matrix.registry.matched
                    for label in m.requested_labels}
        for group in ('B', 'C'):
            rows = [r for r in matrix.requests if r.group == group]
            self.assertEqual({(r.corruption_id, r.target_id, r.requested_label) for r in rows}, expected)
            self.assertTrue(all(r.selection_percentile is None for r in rows))
            self.assertTrue(all(not r.eligibility_labels for r in rows if r.requested_label is None))

    def test_overlap_grid(self):
        # T2 cannot inherit T1's E2/E3; both share the same E0 named condition.
        rows = [r for r in self.build().requests if r.group == 'B' and r.corruption_id == 'C1'
                and r.position == (0, 1) and r.sensor_seed == 1000]
        self.assertEqual(Counter(r.requested_label for r in rows), {'T1': 13, 'T2': 9})
        self.assertFalse(any(r.strategy_config.epsilon_id in ('E2','E3') for r in rows
                             if r.requested_label == 'T2'))
        self.assertEqual(len({r.condition_key for r in rows}), 13)

    def test_unlabeled_grid(self):
        # Unlabeled B/C conditions still include the approved partial grid.
        rows = [r for r in self.build().requests if r.corruption_id == 'C3'
                and r.position == (0, 1) and r.sensor_seed == 1000]
        self.assertEqual(Counter(r.group for r in rows), {'B': 9, 'C': 6})
        self.assertTrue(all(r.requested_label is None for r in rows))

    def test_group_c_subset(self):
        # A and C add analysis rows, not additional distinct named B conditions.
        matrix = self.build()
        b = {r.condition_key for r in matrix.requests if r.group == 'B'}
        self.assertTrue(all(r.condition_key in b for r in matrix.requests))
        self.assertEqual(matrix.unique_named_conditions, len(b))
        self.assertEqual({r.strategy_config.strategy for r in matrix.requests if r.group == 'C'},
                         {'S2','S3','S5','S7'})

    def test_nested_scope(self):
        # Pilot IDs persist in controlled runs; the experiment scope ID changes.
        pilot = self.build()
        controlled = self.build(ExperimentConfig('controlled'))
        self.assertEqual(pilot.protocol_id, controlled.protocol_id)
        self.assertNotEqual(pilot.experiment_id, controlled.experiment_id)
        self.assertEqual({r.request_id for r in pilot.requests},
                         {r.request_id for r in controlled.requests if r.sensor_seed < 1003})
        self.assertEqual(len(controlled.requests), 10 * len(pilot.requests))

    def test_reordered_reports(self):
        # Input ordering must not change the IDs or canonical request order.
        self.assertEqual(self.build(), self.build(reports=reversed(self.fixture.reports)))

    def test_logging_identity(self):
        # Changed effective logging is part of the protocol identity.
        a = self.build(); b = self.build(ExperimentConfig(log_belief_entropy=True))
        self.assertNotEqual(a.protocol_id, b.protocol_id)
        self.assertFalse({r.request_id for r in a.requests} & {r.request_id for r in b.requests})

    def test_map_identity(self):
        # A changed prepared array must invalidate protocol and request identity.
        before = self.build()
        prior = self.fixture.reports[0].scenario.uniform_prior
        prior[0, 0], prior[0, 1] = .125, .375
        after = self.build()
        self.assertNotEqual(before.protocol_id, after.protocol_id)
        self.assertFalse({r.request_id for r in before.requests} &
                         {r.request_id for r in after.requests})

    def test_immutable(self):
        # Requests and matrix records cannot be changed after identity construction.
        matrix = self.build()
        with self.assertRaises(FrozenInstanceError):
            matrix.requests[0].sensor_seed = 999


class TestRealExperimentMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from adaptive_uav_sar.experiments.preparation_diagnostics import prepare_diagnostics
        cls.reports = prepare_diagnostics()
        cls.matrix = build_experiment_matrix(cls.reports)

    def test_real_counts(self):
        # Expected totals derive from the locally validated 63/315/335 conditions.
        self.assertEqual(Counter(r.group for r in self.matrix.requests),
                         {'A': 2097, 'B': 11649, 'C': 8634})
        self.assertEqual(len(self.matrix.requests), 22380)
        self.assertEqual(self.matrix.unique_named_conditions, 11109)

    def test_real_group_subset(self):
        # All A and C conditions occur in the B union, without proving equivalence.
        b = {r.condition_key for r in self.matrix.requests if r.group == 'B'}
        self.assertTrue(all(r.condition_key in b for r in self.matrix.requests))

    def test_real_seed_counts(self):
        # Each pilot seed expands the exact same requested analysis scope.
        self.assertEqual(Counter(r.sensor_seed for r in self.matrix.requests),
                         {1000: 7460, 1001: 7460, 1002: 7460})


if __name__ == '__main__':
    unittest.main()
