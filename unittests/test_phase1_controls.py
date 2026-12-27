"""Phase 1 control contracts and matched physical regression tests."""
import unittest
from dataclasses import replace

import numpy as np

from adaptive_uav_sar.game_plan_3.controls import ControlledGreedyStrategy, make_control
from adaptive_uav_sar.search_strategies.adaptive_greedy import AdaptiveGreedyStrategy
from adaptive_uav_sar.search_strategies.base_strategy import StrategyView
from adaptive_uav_sar.search_strategies.fixed_rank import FixedRankedStrategy
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.simulation.region_sweep import partition_regions
from adaptive_uav_sar.simulation.results import TerminationReason
from adaptive_uav_sar.simulation.simulator import Simulator


class UpdatingFixedRank(FixedRankedStrategy):
    """C-D computes a posterior but never uses it for decisions."""

    @property
    def updates_belief(self):
        return True


def initial(masses, accessible=None):
    side = 3 if len(masses) == 9 else 2
    regions = partition_regions((side, side), side)
    return StrategyView((0, 0), tuple(regions), dict(enumerate(masses)),
                        100, 0, accessible)


def fly(policy, *, budget=60, seed=1017, prior=None, target=(3, 3),
        transit_updates=True, mask=None):
    if prior is None:
        prior = np.kron([[.4, .3], [.2, .1]], np.ones((2, 2)) / 4)
    config = SimulationConfig(regions_per_axis=2, start_position=(0, 0),
                              search_budget=budget, random_seed=seed,
                              update_belief_during_transit=transit_updates,
                              snapshot_after_sweep=False)
    return Simulator(config, DetectionModel(.8), policy).run(
        prior, target, uav_traversable_mask=mask)


class TestControlDecisions(unittest.TestCase):
    def test_registration(self):
        for name in ('C-A', 'C-B', 'C-C'):
            self.assertIs(make_control(name).updates_belief, name == 'C-B')
        for name in ('C-D', 'S2', 'S3', 'unknown'):
            with self.assertRaises(ValueError):
                make_control(name)
        with self.assertRaises(TypeError):
            ControlledGreedyStrategy(updates_belief=1, require_full_cycle=True)

    def test_accessibility_zero_mass_and_cycle_reset(self):
        v = initial([.1, .8, .1, 0], {0, 2, 3})
        for name in ('C-A', 'C-B'):
            p = make_control(name)
            p.reset(v)
            for count, expected in enumerate([0, 2, 3, 0, 2, 3, 0]):
                view = replace(v, completed_sweeps=count)
                for _ in range(2):
                    self.assertEqual(p.select_region(view), expected)

    def test_position_breaks_frozen_tie(self):
        v = initial([.5, .2, .2, .1])
        fixed = FixedRankedStrategy()
        dynamic = make_control('C-A')
        for policy in (fixed, dynamic):
            policy.reset(v)
            self.assertEqual(policy.select_region(v), 0)
        moved = replace(v, position=(1, 0), completed_sweeps=1)
        self.assertEqual(fixed.select_region(moved), 1)
        self.assertEqual(dynamic.select_region(moved), 2)

    def test_completed_neighbor_still_contributes_to_ranking(self):
        # 5 neighbors 2 but not 0. Both candidates are equidistant.
        v = initial([.2, 0, .2, 0, 0, .6, 0, 0, 0])
        p = make_control('C-A')
        p.reset(v)
        self.assertEqual(p.select_region(v), 5)
        self.assertEqual(p.select_region(replace(v, completed_sweeps=1, position=(0, 1))), 2)

    def test_updated_surrounding_mass_includes_inaccessible_neighbors(self):
        v = initial([.1, 0, .1, .2, .6, 0, 0, 0, 0], {0, 2, 4})
        p = make_control('C-B')
        p.reset(v)
        self.assertEqual(p.select_region(v), 4)
        updated = dict(enumerate([.2, 0, .2, .04, .4, .16, 0, 0, 0]))
        self.assertEqual(p.select_region(replace(v, completed_sweeps=1,
                                                position=(0, 1), region_probabilities=updated)), 2)

    def test_reset_clears_both_completed_and_pending(self):
        v = initial([.4, .3, .2, .1])
        p = make_control('C-B')
        p.reset(v)
        self.assertEqual(p.select_region(v), 0)
        self.assertEqual(p.select_region(replace(v, completed_sweeps=1)), 1)
        p.reset(v)
        self.assertEqual(p.select_region(v), 0)

    def test_invalid_lifecycle(self):
        p = make_control('C-A')
        v = initial([.4, .3, .2, .1])
        with self.assertRaises(RuntimeError):
            p.select_region(v)
        with self.assertRaises(ValueError):
            p.reset(replace(v, completed_sweeps=1))
        p.reset(v)
        with self.assertRaises(ValueError):
            p.select_region(replace(v, completed_sweeps=1))
        p.select_region(v)
        for bad in (replace(v, completed_sweeps=2), replace(v, accessible_region_ids={0})):
            with self.assertRaises(ValueError):
                p.select_region(bad)
        p.select_region(replace(v, completed_sweeps=1))
        with self.assertRaises(ValueError):
            p.select_region(v)


class TestControlFlights(unittest.TestCase):
    def assert_same_flight(self, left, right):
        for field in ('regions_started', 'regions_completed', 'movements', 'observations',
                      'termination_reason', 'distance_traveled', 'final_position',
                      'interrupted_region', 'first_target_cell_observation_distance',
                      'target_cell_observation_count', 'distance_to_detection'):
            self.assertEqual(getattr(left, field), getattr(right, field), field)

    def test_distinct_frozen_masses_match_s2(self):
        a = fly(make_control('C-A'))
        self.assertGreater(len(a.regions_completed), 4)
        self.assertEqual(a.bayesian_update_count, 0)
        self.assert_same_flight(a, fly(FixedRankedStrategy()))

    def test_c_d_updates_but_follows_s2(self):
        for seed, budget in ((1017, 60), (42, 60), (1017, 2)):
            with self.subTest(seed=seed, budget=budget):
                fixed = fly(FixedRankedStrategy(), seed=seed, budget=budget)
                shadow = fly(UpdatingFixedRank(), seed=seed, budget=budget)
                self.assert_same_flight(fixed, shadow)
                self.assertGreater(shadow.bayesian_update_count, 0)
                self.assertNotEqual(fixed.final_target_probability, shadow.final_target_probability)

    def test_unrestricted_updated_matches_original_s3(self):
        for seed in (42, 1017):
            equivalent = ControlledGreedyStrategy(updates_belief=True, require_full_cycle=False)
            actual = fly(equivalent, seed=seed)
            expected = fly(AdaptiveGreedyStrategy(), seed=seed)
            self.assert_same_flight(actual, expected)
            self.assertEqual(actual.bayesian_update_count, expected.bayesian_update_count)
            self.assertEqual(actual.final_target_probability, expected.final_target_probability)

    def test_unique_maximum_repeats_with_return_transit(self):
        r = fly(make_control('C-C'), budget=20)
        self.assertGreater(len(r.regions_completed), 2)
        self.assertEqual(set(r.regions_started), {0})
        self.assertEqual(r.bayesian_update_count, 0)
        self.assertTrue(any(e.phase == 'transit' for e in r.movements))
        self.assertEqual(r.termination_reason, TerminationReason.BUDGET_EXHAUSTED)

    def test_transit_changes_order_without_completing_region(self):
        # Transit to 3 crosses the two positive cells in 0. A miss
        # reduces their combined weight from .25 to .05, below region 1.
        prior = np.zeros((4, 4))
        prior[0, 0] = prior[1, 1] = .125
        prior[0, 2], prior[2, 0], prior[2, 2] = .2, .1, .45
        a = fly(make_control('C-A'), prior=prior, target=(3, 0))
        b = fly(make_control('C-B'), prior=prior, target=(3, 0))
        off = fly(make_control('C-B'), prior=prior, target=(3, 0), transit_updates=False)
        self.assertEqual(a.regions_started[:2], (3, 0))
        self.assertEqual(b.regions_started[:2], (3, 1))
        self.assertEqual(off.regions_started[:2], (3, 0))
        self.assertEqual(set(b.regions_completed[:4]), {0, 1, 2, 3})

    def test_partial_sweep(self):
        for name in ('C-A', 'C-B', 'C-C'):
            r = fly(make_control(name), budget=2)
            self.assertEqual(r.regions_started, (0,))
            self.assertEqual(r.regions_completed, ())
            self.assertEqual(r.termination_reason, TerminationReason.BUDGET_EXHAUSTED)

    def test_hit_at_budget_boundary(self):
        for name in ('C-A', 'C-B', 'C-C'):
            r = fly(make_control(name), target=(1, 1), seed=42, budget=2)
            self.assertEqual(r.termination_reason, TerminationReason.DETECTED)
            self.assertEqual(r.distance_traveled, 2)
            self.assertEqual(r.target_cell_observation_count, 1)

    def test_repeated_misses_and_later_detection(self):
        r = fly(make_control('C-C'), target=(0, 0), budget=40)
        attempts = [e.detected for e in r.observations if e.position == (0, 0)]
        self.assertEqual(attempts, [False] * 3 + [True])
        self.assertEqual(r.target_cell_observation_count, 4)

    def test_hidden_target_independence_before_detection(self):
        for name in ('C-A', 'C-B', 'C-C'):
            one = fly(make_control(name), budget=10, target=(3, 3))
            two = fly(make_control(name), budget=10, target=(3, 2))
            self.assertEqual(one.target_cell_observation_count, 0)
            self.assertEqual(two.target_cell_observation_count, 0)
            self.assertEqual(one.regions_started, two.regions_started)
            self.assertEqual(one.movements, two.movements)

    def test_actual_reachable_component(self):
        mask = np.ones((4, 4), dtype=bool)
        mask[:, 2:] = False
        for name in ('C-A', 'C-B'):
            r = fly(make_control(name), mask=mask, target=(3, 1))
            self.assertEqual(set(r.regions_completed[:2]), {0, 2})
            self.assertFalse(set(r.regions_started) - {0, 2})


if __name__ == '__main__':
    unittest.main()
