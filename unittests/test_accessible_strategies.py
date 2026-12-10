"""Tests for accessible-region views and policies; keep earlier strategy suites."""
from dataclasses import FrozenInstanceError, replace
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.state import SimulationState
from adaptive_uav_sar.simulation.detection_model import BeliefMap
from adaptive_uav_sar.simulation.pathfinding import reachable_cells
from adaptive_uav_sar.simulation.region_sweep import partition_regions, reachable_region_entry
from adaptive_uav_sar.search_strategies.base_strategy import StrategyView, build_strategy_view
from adaptive_uav_sar.search_strategies.fixed_rank import FixedRankedStrategy
from adaptive_uav_sar.search_strategies.adaptive_greedy import AdaptiveGreedyStrategy
from adaptive_uav_sar.search_strategies.region_ranking import region_ranking_key


class TestAccessibleStrategies(unittest.TestCase):
    def make_view(self, ids=None, masses=None):
        return StrategyView((0, 0), tuple(partition_regions((4, 4), 2)),
                            masses if masses is not None else {0: .45, 1: .3, 2: .15, 3: .1},
                            20, 0, ids)

    def test_default_all_regions(self):
        # Legacy construction preserves the original set of candidates.
        view = self.make_view()
        self.assertEqual(view.accessible_region_ids, frozenset(range(4)))
        fixed = FixedRankedStrategy()
        fixed.reset(view)
        self.assertEqual(fixed.ranking, (0, 1, 2, 3))
        self.assertEqual(AdaptiveGreedyStrategy().select_region(view), 0)

    def test_immutable_accessibility(self):
        # Mutating the input set cannot change the restricted view.
        ids = {1, 2}
        view = self.make_view(ids)
        ids.add(0)
        self.assertEqual(view.accessible_region_ids, frozenset({1, 2}))
        with self.assertRaises(FrozenInstanceError):
            view.accessible_region_ids = frozenset({0})

    def test_invalid_accessibility(self):
        # Reject empty sets, unknown IDs and noninteger IDs.
        for ids in (set(), {4}, {-1, 1}, {True}, {1.0}):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.make_view(ids)

    def test_fixed_skips_and_cycles(self):
        # Inaccessible regions are omitted without fake completed sweeps.
        view = self.make_view({1, 3})
        fixed = FixedRankedStrategy()
        fixed.reset(view)
        self.assertEqual(fixed.ranking, (1, 3))
        self.assertEqual([fixed.select_region(replace(view, completed_sweeps=n))
                          for n in range(6)], [1, 3, 1, 3, 1, 3])
        self.assertEqual(fixed.select_region(view), fixed.select_region(view))

    def test_fixed_reset(self):
        # A fresh episode replaces the old accessible ranking.
        fixed = FixedRankedStrategy()
        fixed.reset(self.make_view({1, 3}))
        fixed.reset(self.make_view({0, 2}))
        self.assertEqual(fixed.ranking, (0, 2))

    def test_fixed_inconsistent_view(self):
        # Do not return a region excluded by the current decision view.
        fixed = FixedRankedStrategy()
        fixed.reset(self.make_view({0, 1}))
        with self.assertRaises(ValueError):
            fixed.select_region(self.make_view({1}))

    def test_fixed_ignores_updated_masses(self):
        # Eligibility does not turn the fixed strategy into an adaptive one.
        view = self.make_view({1, 2})
        fixed = FixedRankedStrategy()
        fixed.reset(view)
        later = replace(view, region_probabilities={0: .1, 1: .05, 2: .8, 3: .05})
        self.assertEqual(fixed.select_region(later), 1)
        self.assertFalse(fixed.updates_belief)

    def test_adaptive_selects_accessible_best(self):
        # Highest overall mass is unreachable; choose the best eligible region.
        view = self.make_view({1, 2, 3})
        strategy = AdaptiveGreedyStrategy()
        self.assertEqual(strategy.select_region(view), 1)
        later = replace(view, region_probabilities={0: .45, 1: .05, 2: .4, 3: .1},
                        completed_sweeps=1)
        self.assertEqual(strategy.select_region(later), 2)
        self.assertTrue(strategy.updates_belief)

    def test_single_accessible_region(self):
        # Both policies permit repeated selection of the sole feasible region.
        view = self.make_view({3})
        fixed, adaptive = FixedRankedStrategy(), AdaptiveGreedyStrategy()
        fixed.reset(view)
        for n in range(3):
            later = replace(view, completed_sweeps=n)
            self.assertEqual(fixed.select_region(later), 3)
            self.assertEqual(adaptive.select_region(later), 3)

    def test_zero_mass_accessible(self):
        # Zero belief is not an accessibility constraint.
        view = self.make_view({1, 2}, {0: 1., 1: 0., 2: 0., 3: 0.})
        fixed = FixedRankedStrategy()
        fixed.reset(view)
        self.assertEqual(fixed.ranking, (1, 2))
        self.assertEqual(AdaptiveGreedyStrategy().select_region(view), 1)

    def test_full_partition_tie_break(self):
        # Filtering must preserve the original key, including full neighbor mass.
        view = self.make_view({1, 2}, {0: .4, 1: .2, 2: .2, 3: .2})
        expected = tuple(r.id for r in sorted(view.regions, key=region_ranking_key(view))
                         if r.id in view.accessible_region_ids)
        fixed = FixedRankedStrategy()
        fixed.reset(view)
        self.assertEqual(fixed.ranking, expected)
        self.assertEqual(AdaptiveGreedyStrategy().select_region(view), expected[0])

    def test_adapter_real_reachability_and_mass(self):
        # Real BFS-derived IDs exclude a disconnected region, retain blocked mass,
        # and do not materialize the normalized posterior or expose hidden state.
        mask = np.ones((4, 4), dtype=bool)
        mask[:, 1] = False
        prior = np.full((4, 4), 1/16)
        state = SimulationState(SimulationConfig(regions_per_axis=2,
                                start_position=(0, 0), snapshot_after_sweep=False),
                                prior, (0, 1), uav_traversable_mask=mask)
        regions = partition_regions(prior.shape, 2)
        reachable = reachable_cells(state.position, state.uav_traversable_mask)
        ids = frozenset(r.id for r in regions if reachable_region_entry(r, reachable) is not None)
        self.assertEqual(ids, frozenset({0, 2}))
        with patch.object(BeliefMap, 'normalized_map', side_effect=AssertionError):
            view = build_strategy_view(state, regions, accessible_region_ids=ids)
        self.assertEqual(view.accessible_region_ids, ids)
        self.assertEqual(dict(view.region_probabilities), {i: .25 for i in range(4)})
        self.assertEqual(set(vars(view)), {'position', 'regions', 'region_probabilities',
                                          'remaining_budget', 'completed_sweeps', 'accessible_region_ids'})
        self.assertEqual(state.belief_map.probability((0, 1)), 1/16)
        np.testing.assert_array_equal(state.current_belief, prior)
        self.assertEqual(state.movements, [])
        self.assertEqual(state.observations, [])

    def test_adapter_decision_boundary(self):
        # Accessible IDs do not bypass the existing active-region restriction.
        state = SimulationState(SimulationConfig(regions_per_axis=1),
                                np.full((2, 2), .25), (0, 0))
        state.start_region(0)
        with self.assertRaises(ValueError):
            build_strategy_view(state, partition_regions((2, 2), 1),
                                accessible_region_ids=frozenset({0}))


if __name__ == '__main__':
    unittest.main()
