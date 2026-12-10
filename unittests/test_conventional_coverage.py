"""Unit and simulator integration tests for conventional coverage (S6)."""

import unittest
from dataclasses import replace

import numpy as np

from adaptive_uav_sar.search_strategies.base_strategy import StrategyView
from adaptive_uav_sar.search_strategies.conventional_coverage import ConventionalCoverageStrategy
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.simulation.region_sweep import Region, partition_regions
from adaptive_uav_sar.simulation.results import TerminationReason
from adaptive_uav_sar.simulation.simulator import Simulator


class TestConventionalCoverage(unittest.TestCase):
    def view(self, m=3, *, shape=None, accessible=None, position=(0, 0), masses=None):
        """Create the same restricted decision view used by real policies."""
        regions = tuple(partition_regions(shape or (m * 2, m * 2), m))
        if masses is None:
            masses = dict.fromkeys(range(m * m), 1 / (m * m))
        return StrategyView(position, regions, masses, 100, 0, accessible)

    def initialized(self, view=None):
        """Return a policy initialized with a supplied or default view."""
        strategy = ConventionalCoverageStrategy()
        strategy.reset(self.view() if view is None else view)
        return strategy

    def test_order_2(self):
        # Reverse the second region row in an even-sized partition.
        self.assertEqual(self.initialized(self.view(2)).coverage_order, (0, 1, 3, 2))

    def test_order_3(self):
        # Alternate row directions in an odd-sized partition.
        self.assertEqual(self.initialized().coverage_order, (0, 1, 2, 5, 4, 3, 6, 7, 8))

    def test_order_5(self):
        # Verify the exact approved Phase 6 region order.
        self.assertEqual(self.initialized(self.view(5, shape=(100, 100))).coverage_order,
                         (0, 1, 2, 3, 4, 9, 8, 7, 6, 5, 10, 11, 12, 13, 14,
                          19, 18, 17, 16, 15, 20, 21, 22, 23, 24))

    def test_single_region(self):
        # A single region remains selected after every completed sweep.
        view = self.view(1)
        strategy = self.initialized(view)
        self.assertEqual(strategy.coverage_order, (0,))
        self.assertEqual(strategy.select_region(replace(view, completed_sweeps=9)), 0)

    def test_uneven_partition(self):
        # Unequal cell counts must not change geometric region order.
        self.assertEqual(self.initialized(self.view(3, shape=(7, 10))).coverage_order,
                         (0, 1, 2, 5, 4, 3, 6, 7, 8))

    def test_input_region_order(self):
        # The row-major IDs, not input tuple ordering, determine the schedule.
        view = self.view()
        shuffled = replace(view, regions=tuple(reversed(view.regions)))
        self.assertEqual(self.initialized(view).coverage_order,
                         self.initialized(shuffled).coverage_order)

    def test_cycles(self):
        # Restart the exact sequence after each full cycle without repeats within it.
        view = self.view()
        strategy = self.initialized(view)
        selections = [strategy.select_region(replace(view, completed_sweeps=k))
                      for k in range(27)]
        expected = [0, 1, 2, 5, 4, 3, 6, 7, 8]
        self.assertEqual(selections, expected * 3)
        for start in range(0, 27, 9):
            self.assertEqual(set(selections[start:start + 9]), set(range(9)))

    def test_repeated_selection(self):
        # Selecting alone never advances the schedule.
        view = self.view()
        strategy = self.initialized(view)
        self.assertEqual([strategy.select_region(view) for _ in range(5)], [0] * 5)

    def test_incomplete_sweep(self):
        # Movement and spent budget cannot advance an uncompleted sweep.
        view = self.view()
        strategy = self.initialized(view)
        partial = replace(view, position=(2, 2), remaining_budget=50)
        self.assertEqual(strategy.select_region(partial), 0)

    def test_reset_replaces_order(self):
        # Reuse a policy instance on a differently sized partition.
        strategy = self.initialized()
        strategy.reset(self.view(2))
        self.assertEqual(strategy.coverage_order, (0, 1, 3, 2))

    def test_reset_required(self):
        # Reject selection before a coverage schedule exists.
        with self.assertRaises(RuntimeError):
            ConventionalCoverageStrategy().select_region(self.view())

    def test_reset_mid_episode(self):
        # Reject accidental reset after the episode has completed a sweep.
        with self.assertRaises(ValueError):
            self.initialized(replace(self.view(), completed_sweeps=1))

    def test_no_updates(self):
        # The simulator must never apply Bayesian updates for this strategy.
        self.assertFalse(self.initialized().updates_belief)

    def test_initial_probability_independence(self):
        # Opposite point-mass priors produce identical schedules.
        a = self.view(masses={i: float(i == 0) for i in range(9)})
        b = self.view(masses={i: float(i == 8) for i in range(9)})
        self.assertEqual(self.initialized(a).coverage_order,
                         self.initialized(b).coverage_order)

    def test_start_independence(self):
        # The UAV start does not rotate or reorder the geometric schedule.
        self.assertEqual(self.initialized(self.view(position=(5, 5))).coverage_order,
                         self.initialized().coverage_order)

    def test_later_probability_independence(self):
        # A later view with different masses still selects by completed sweeps.
        view = self.view()
        strategy = self.initialized(view)
        changed = replace(view, completed_sweeps=3,
                          region_probabilities={i: float(i == 8) for i in range(9)})
        self.assertEqual(strategy.select_region(changed), 5)

    def test_zero_mass_regions(self):
        # Accessible regions with no probability mass remain scheduled.
        view = self.view(masses={i: float(i == 4) for i in range(9)})
        self.assertEqual(set(self.initialized(view).coverage_order), set(range(9)))

    def test_inaccessible_regions(self):
        # Filter inaccessible regions, including the first region, without rerouting.
        view = self.view(accessible=frozenset({2, 3, 4, 6, 7, 8}))
        strategy = self.initialized(view)
        expected = (2, 4, 3, 6, 7, 8)
        self.assertEqual(strategy.coverage_order, expected)
        self.assertEqual([strategy.select_region(replace(view, completed_sweeps=k))
                          for k in range(12)], list(expected) * 2)

    def test_one_accessible_region(self):
        # A singleton accessible subset repeats its sole region, not region zero.
        view = self.view(accessible=frozenset({7}))
        strategy = self.initialized(view)
        self.assertEqual(strategy.coverage_order, (7,))
        self.assertEqual(strategy.select_region(replace(view, completed_sweeps=3)), 7)

    def test_reset_accessibility(self):
        # Reset rebuilds the filtered order for the new environment.
        strategy = self.initialized(self.view(accessible=frozenset({0, 1})))
        strategy.reset(self.view(accessible=frozenset({4, 5})))
        self.assertEqual(strategy.coverage_order, (5, 4))

    def test_inconsistent_accessibility(self):
        # Reject selection when a previously scheduled region is now inaccessible.
        view = self.view()
        strategy = self.initialized(view)
        with self.assertRaises(ValueError):
            strategy.select_region(replace(view, accessible_region_ids=frozenset({1})))

    def test_malformed_partition(self):
        # Reject non-square region counts, duplicate IDs and noncanonical IDs.
        view = self.view(2)
        cases = (view.regions[:3], (view.regions[0],) * 4,
                 view.regions[:3] + (Region(4, 2, 4, 2, 4),))
        for regions in cases:
            with self.subTest(regions=regions), self.assertRaises(ValueError):
                self.initialized(replace(view, regions=regions, accessible_region_ids=None))

    def test_read_only_order(self):
        # Expose the schedule without permitting callers to replace it.
        strategy = self.initialized()
        self.assertIsInstance(strategy.coverage_order, tuple)
        with self.assertRaises(AttributeError):
            strategy.coverage_order = (8,)


class TestConventionalCoverageIntegration(unittest.TestCase):
    def run_episode(self, prior=None, *, target=(3, 3), pd=0.0, budget=35,
                    m=2, start=(0, 0), strategy=None, **masks):
        """Execute the real simulator with a fresh S6 policy by default."""
        if prior is None:
            prior = np.full((4, 4), 1 / 16)
        config = SimulationConfig(regions_per_axis=m, start_position=start,
                                  search_budget=budget, random_seed=42,
                                  snapshot_after_sweep=True)
        policy = ConventionalCoverageStrategy() if strategy is None else strategy
        return Simulator(config, DetectionModel(pd), policy, 'S6').run(prior, target, **masks)

    def test_detection_terminates(self):
        # S6 still detects targets and stops immediately on a certain hit.
        result = self.run_episode(target=(0, 1), pd=1.0)
        self.assertTrue(result.success)
        self.assertEqual(result.termination_reason, TerminationReason.DETECTED)
        self.assertEqual(result.distance_to_detection, 1.0)
        self.assertEqual(result.regions_started, (0,))
        self.assertEqual(result.bayesian_update_count, 0)

    def test_misses_leave_belief_unchanged(self):
        # Real negative observations with positive sensor sensitivity do not update S6.
        result = self.run_episode(target=(0, 1), pd=.5, budget=3)
        self.assertFalse(result.success)
        self.assertGreater(result.observation_count, 0)
        self.assertTrue(any(o.position == (0, 1) and not o.detected
                            for o in result.observations))
        self.assertEqual(result.bayesian_update_count, 0)
        for snapshot in result.belief_history:
            np.testing.assert_array_equal(snapshot.belief, result.initial_belief)
        self.assertEqual(result.initial_target_probability, result.final_target_probability)

    def test_physical_prior_independence(self):
        # Matched physical episodes are identical despite opposite initial priors.
        a = np.zeros((4, 4)); a[0, 0] = 1
        b = np.zeros((4, 4)); b[3, 3] = 1
        left = self.run_episode(a, pd=.8)
        right = self.run_episode(b, pd=.8)
        for name in ('regions_started', 'regions_completed', 'movements', 'observations',
                     'termination_reason', 'success', 'distance_traveled', 'distance_to_detection'):
            with self.subTest(field=name):
                self.assertEqual(getattr(left, name), getattr(right, name))
        self.assertFalse(np.array_equal(left.initial_belief, right.initial_belief))
        self.assertEqual(left.bayesian_update_count, 0)
        self.assertEqual(right.bayesian_update_count, 0)

    def test_budget_interrupted_sweep(self):
        # An interrupted sweep does not trigger selection of the next region.
        result = self.run_episode(budget=1)
        self.assertEqual(result.termination_reason, TerminationReason.BUDGET_EXHAUSTED)
        self.assertEqual(result.regions_started, (0,))
        self.assertEqual(result.regions_completed, ())
        self.assertEqual(result.interrupted_region, 0)
        self.assertEqual(result.distance_traveled, 1.0)

    def test_no_progress_guard(self):
        # A one-cell map cannot be sensed repeatedly at zero movement cost.
        result = self.run_episode(np.ones((1, 1)), target=(0, 0), m=1)
        self.assertEqual(result.termination_reason, TerminationReason.NO_PROGRESS)
        self.assertEqual(result.regions_completed, (0,))
        self.assertEqual(result.observation_count, 1)

    def test_obstacle_accessibility(self):
        # Keep a partially reachable region and skip completely unreachable regions.
        mask = np.ones((4, 4), dtype=bool)
        mask[:, 2:] = False
        mask[0, 1] = False
        policy = ConventionalCoverageStrategy()
        result = self.run_episode(strategy=policy, uav_traversable_mask=mask)
        self.assertEqual(policy.coverage_order, (0, 2))
        self.assertGreaterEqual(len(result.regions_completed), 2)
        self.assertEqual(result.regions_completed[:2], (0, 2))
        self.assertTrue(all(mask[cell] for cell in result.trajectory))

    def test_transit_detection(self):
        # A hit during transit stops S6 before its scheduled first sweep begins.
        result = self.run_episode(target=(2, 2), start=(3, 3), pd=1.0)
        self.assertTrue(result.success)
        self.assertEqual(result.regions_started, (0,))
        self.assertEqual(result.regions_completed, ())
        self.assertEqual(result.observations[-1].phase, 'transit')
        self.assertEqual(result.observations[-1].position, (2, 2))


if __name__ == '__main__':
    unittest.main()
