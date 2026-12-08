"""Unit tests for fixed ranked-region coverage."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.search_strategies.base_strategy import build_strategy_view
from adaptive_uav_sar.search_strategies.fixed_rank import FixedRankedStrategy
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.state import SimulationState
from adaptive_uav_sar.simulation.region_sweep import partition_regions
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.belief_map_updating.belief_integration import observe_and_update


class TestFixedRankedStrategy(unittest.TestCase):
    def make_state(self, prior=None, start=(0, 0), **settings):
        if prior is None:
            prior = np.array([[.25, .10], [.50, .15]])
        m = settings.pop('regions_per_axis', 2)
        return SimulationState(SimulationConfig(regions_per_axis=m,
                               start_position=start, snapshot_after_sweep=False,
                               **settings), prior, (0, 0))

    def view(self, state):
        return build_strategy_view(state, partition_regions(
            state.initial_belief.shape, state.config.regions_per_axis))

    def test_initial_ranking(self):
        # Rank by initial probability even when a lower-mass region is closer.
        strategy = FixedRankedStrategy()
        strategy.reset(self.view(self.make_state()))
        self.assertEqual(strategy.ranking, (2, 0, 3, 1))
        self.assertFalse(strategy.updates_belief)

    def test_distance_tie(self):
        # Equal-mass regions prefer the nearest entry to the initial UAV pose.
        strategy = FixedRankedStrategy()
        strategy.reset(self.view(self.make_state(np.full((2, 2), .25), start=(1, 1))))
        self.assertEqual(strategy.ranking, (3, 1, 2, 0))

    def test_surrounding_mass_tie(self):
        # Equal mass and distance favor the region with more neighboring mass.
        prior = np.array([[0., .25, .25], [.25, 0., 0.], [.25, 0., 0.]])
        # Regions 1 and 3 are equally distant; here their neighborhoods tie.
        # Move the extra mass to region 8's upper neighbor (5), favoring 1.
        prior[2, 0] = 0
        prior[1, 2] = .25
        strategy = FixedRankedStrategy()
        strategy.reset(self.view(self.make_state(prior, regions_per_axis=3)))
        self.assertLess(strategy.ranking.index(1), strategy.ranking.index(3))
        # Reverse the map across the diagonal to favor region 3 instead.
        strategy.reset(self.view(self.make_state(prior.T, regions_per_axis=3)))
        self.assertLess(strategy.ranking.index(3), strategy.ranking.index(1))

    def test_id_fallback(self):
        # Equal probability, distance and surrounding mass prefer smaller ID.
        strategy = FixedRankedStrategy()
        strategy.reset(self.view(self.make_state(np.full((2, 2), .25))))
        self.assertEqual(strategy.ranking, (0, 1, 2, 3))

    def test_cycles(self):
        # Complete each region once per cycle and repeat the exact same order.
        state = self.make_state()
        strategy = FixedRankedStrategy()
        strategy.reset(self.view(state))
        selected = []
        for _ in range(12):
            region = strategy.select_region(self.view(state))
            selected.append(region)
            state.start_region(region)
            state.complete_region()
        self.assertEqual(selected, [2, 0, 3, 1] * 3)

    def test_repeated_selection(self):
        # Repeated decisions without sweep completion do not advance the cycle.
        view = self.view(self.make_state())
        strategy = FixedRankedStrategy()
        strategy.reset(view)
        self.assertEqual([strategy.select_region(view) for _ in range(5)], [2] * 5)

    def test_frozen_ranking(self):
        # Later position and probability changes cannot alter the initial ranking.
        state = self.make_state()
        strategy = FixedRankedStrategy()
        strategy.reset(self.view(state))
        state.belief_map.update_failure((1, 0), 1)
        state.record_movement((1, 1), 1, 'transit')
        self.assertEqual(strategy.select_region(self.view(state)), 2)
        self.assertEqual(strategy.ranking, (2, 0, 3, 1))

    def test_reset(self):
        # Reusing a policy for another episode replaces its original ranking.
        strategy = FixedRankedStrategy()
        strategy.reset(self.view(self.make_state()))
        strategy.reset(self.view(self.make_state(np.array([[.1, .2], [.3, .4]]))))
        self.assertEqual(strategy.ranking, (3, 2, 1, 0))

    def test_reset_required(self):
        # Selecting before episode initialization fails explicitly.
        with self.assertRaises(RuntimeError):
            FixedRankedStrategy().select_region(self.view(self.make_state()))

    def test_reset_mid_episode(self):
        # Reject accidental ranking reconstruction after a completed sweep.
        view = self.view(self.make_state())
        with self.assertRaises(ValueError):
            FixedRankedStrategy().reset(replace(view, completed_sweeps=1))

    def test_zero_mass_regions(self):
        # Zero-probability regions are still included in the coverage cycle.
        strategy = FixedRankedStrategy()
        strategy.reset(self.view(self.make_state(np.array([[0., 0.], [1., 0.]]))))
        self.assertEqual(strategy.ranking, (2, 0, 1, 3))

    def test_floor_adjusted_ranking(self):
        # Use the existing floor-adjusted masses without applying a second floor.
        state = self.make_state(np.array([[0., .05], [.95, 0.]]), probability_floor=.2)
        strategy = FixedRankedStrategy()
        strategy.reset(self.view(state))
        self.assertEqual(strategy.ranking, (2, 0, 3, 1))

    def test_no_materialization_and_fixed_observation(self):
        # Actual sensing with the fixed flag leaves the cached belief unchanged.
        state = self.make_state(start=(1, 1))
        strategy = FixedRankedStrategy()
        with patch.object(state.belief_map, 'normalized_map', side_effect=AssertionError):
            before = self.view(state)
            strategy.reset(before)
            result = observe_and_update(state, DetectionModel(.8),
                        np.random.default_rng(42), 'sweep',
                        updates_belief=strategy.updates_belief)
            self.assertFalse(result.detected)
            self.assertEqual(self.view(state), before)
            self.assertEqual(strategy.select_region(self.view(state)), 2)
        self.assertEqual(state.observation_count, 1)
        self.assertEqual(state.belief_map.observations, 0)

    def test_single_region(self):
        # A single region is selected in every cycle.
        state = self.make_state(regions_per_axis=1)
        strategy = FixedRankedStrategy()
        view = self.view(state)
        strategy.reset(view)
        self.assertEqual(strategy.select_region(replace(view, completed_sweeps=9)), 0)

    def test_uneven_partition(self):
        # Rank unequal-sized regions by total probability, not mean cell mass.
        state = self.make_state(np.full((3, 5), 1/15))
        strategy = FixedRankedStrategy()
        strategy.reset(self.view(state))
        self.assertEqual(strategy.ranking, (0, 1, 2, 3))


if __name__ == '__main__':
    unittest.main()
