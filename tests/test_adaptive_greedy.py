"""Unit tests for adaptive greedy region selection."""

import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np

from adaptive_uav_sar.search_strategies.adaptive_greedy import AdaptiveGreedyStrategy
from adaptive_uav_sar.search_strategies.base_strategy import build_strategy_view
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.state import SimulationState
from adaptive_uav_sar.simulation.region_sweep import partition_regions
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.belief_map_updating.belief_integration import observe_and_update


class TestAdaptiveGreedyStrategy(unittest.TestCase):
    def make_state(self, prior=None, start=(0, 0), target=(1, 1), m=2, **settings):
        if prior is None:
            prior = np.array([[.50, .30], [.10, .10]])
        return SimulationState(SimulationConfig(regions_per_axis=m,
                               start_position=start, snapshot_after_sweep=False,
                               **settings), prior, target)

    def view(self, state):
        return build_strategy_view(state, partition_regions(
            state.initial_belief.shape, state.config.regions_per_axis))

    def miss(self, state, pd):
        # Perform a real observation at the current single-cell sweep region.
        policy = AdaptiveGreedyStrategy()
        selected = policy.select_region(self.view(state))
        state.start_region(selected)
        result = observe_and_update(state, DetectionModel(pd), np.random.default_rng(42),
                                    'sweep', updates_belief=policy.updates_belief)
        self.assertFalse(result.detected)
        state.complete_region()

    def test_updates_belief(self):
        # Adaptive policies request sequential Bayesian updating.
        self.assertTrue(AdaptiveGreedyStrategy().updates_belief)

    def test_highest_mass(self):
        # Probability takes precedence over distance.
        state = self.make_state(start=(1, 1))
        self.assertEqual(AdaptiveGreedyStrategy().select_region(self.view(state)), 0)

    def test_real_update_changes_selection(self):
        # A real miss lowers region 0 below region 1 without materializing the map.
        state = self.make_state()
        policy = AdaptiveGreedyStrategy()
        with patch.object(state.belief_map, 'normalized_map', side_effect=AssertionError):
            self.assertEqual(policy.select_region(self.view(state)), 0)
            self.miss(state, .8)
            self.assertEqual(policy.select_region(self.view(state)), 1)
        self.assertEqual(state.belief_map.observations, 1)
        self.assertAlmostEqual(state.current_region_probabilities()[0], .1/.6)

    def test_immediate_revisit(self):
        # A region can remain optimal after a miss and be selected immediately again.
        state = self.make_state()
        self.miss(state, .1)
        self.assertEqual(state.regions_completed, [0])
        self.assertEqual(AdaptiveGreedyStrategy().select_region(self.view(state)), 0)

    def test_distance_tie_uses_current_position(self):
        # Equal masses prefer the closest entry at the current, not initial, pose.
        state = self.make_state(np.full((2, 2), .25))
        policy = AdaptiveGreedyStrategy()
        self.assertEqual(policy.select_region(self.view(state)), 0)
        state.record_movement((1, 1), 2**.5, 'transit')
        self.assertEqual(policy.select_region(self.view(state)), 3)

    def test_surrounding_mass_tie(self):
        # Equal mass and distance prefer the region with more neighboring mass.
        prior = np.array([[0., .25, .25], [.25, 0., .25], [0., 0., 0.]])
        policy = AdaptiveGreedyStrategy()
        self.assertEqual(policy.select_region(self.view(self.make_state(prior, m=3))), 1)
        self.assertEqual(policy.select_region(self.view(self.make_state(prior.T, m=3))), 3)

    def test_id_fallback(self):
        # Equal mass, distance and surrounding mass prefer the smallest ID.
        state = self.make_state(np.array([[0., .5], [.5, 0.]]))
        self.assertEqual(AdaptiveGreedyStrategy().select_region(self.view(state)), 1)

    def test_exact_probability_order(self):
        # Nearly equal but distinct probabilities retain their primary ordering.
        state = self.make_state(np.array([[.5-1e-10, .5+1e-10], [0., 0.]]))
        self.assertEqual(AdaptiveGreedyStrategy().select_region(self.view(state)), 1)

    def test_uneven_partition(self):
        # Use total regional mass, not average probability per cell.
        state = self.make_state(np.full((3, 5), 1/15), start=(2, 4))
        self.assertEqual(AdaptiveGreedyStrategy().select_region(self.view(state)), 0)

    def test_zero_mass_regions(self):
        # Zero-mass regions do not outrank a region with positive mass.
        state = self.make_state(np.array([[0., 0.], [0., 1.]]))
        self.assertEqual(AdaptiveGreedyStrategy().select_region(self.view(state)), 3)

    def test_single_region(self):
        # A one-region partition remains selectable after any number of sweeps.
        view = self.view(self.make_state(m=1))
        self.assertEqual(AdaptiveGreedyStrategy().select_region(replace(view, completed_sweeps=10)), 0)

    def test_repeated_selection_and_reset(self):
        # Selection is stateless and does not advance a hidden schedule.
        policy = AdaptiveGreedyStrategy()
        view = self.view(self.make_state())
        policy.reset(view)
        self.assertEqual([policy.select_region(view) for _ in range(5)], [0]*5)
        other = self.view(self.make_state(np.array([[.1, .2], [.3, .4]])))
        policy.reset(other)
        self.assertEqual(policy.select_region(other), 3)
        self.assertEqual(policy.select_region(view), 0)

    def test_hidden_target_independence(self):
        # Different private target locations cannot change identical public decisions.
        a = self.make_state(target=(0, 0))
        b = self.make_state(target=(1, 1))
        self.miss(a, .1)
        self.miss(b, .1)
        self.assertNotEqual(a.observations[0].detection_probability, b.observations[0].detection_probability)
        self.assertEqual(self.view(a), self.view(b))
        policy = AdaptiveGreedyStrategy()
        self.assertEqual(policy.select_region(self.view(a)), policy.select_region(self.view(b)))

    def test_invalid_partition(self):
        # Reject an incomplete regional probability mapping.
        view = self.view(self.make_state())
        with self.assertRaises(ValueError):
            AdaptiveGreedyStrategy().select_region(replace(view, region_probabilities={0: 1.}))


if __name__ == '__main__':
    unittest.main()
