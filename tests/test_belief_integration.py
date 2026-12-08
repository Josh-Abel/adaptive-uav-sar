"""Integration tests for probability support, observation and lazy updating."""

import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.belief_map_updating.belief_integration import observe_and_update
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel, ImpossibleObservationError, explicit_update
from adaptive_uav_sar.simulation.movement import MovementStep, execute_step
from adaptive_uav_sar.simulation.region_sweep import partition_regions, region_probability_masses
from adaptive_uav_sar.simulation.state import SimulationState


class TestBeliefIntegration(unittest.TestCase):
    def make_state(self, prior=None, target=(1, 1), mask=None, **kwargs):
        config = SimulationConfig(regions_per_axis=2, start_position=(0, 0), **kwargs)
        prior = np.full((2, 2), .25) if prior is None else prior
        return SimulationState(config, prior, target, target_valid_mask=mask)

    def sense(self, state, pd=.8, phase='sweep', updates=True):
        return observe_and_update(state, DetectionModel(pd), np.random.default_rng(42),
                                  phase, updates_belief=updates)

    def test_sequential_updates(self):
        # Compare each posterior against the existing explicit Bayes reference.
        state = self.make_state()
        reference = state.initial_belief.copy()
        for cell in [(0, 0), (0, 1), (0, 0)]:
            if cell != state.position:
                execute_step(state, MovementStep(state.position, cell, 1), 'sweep')
            self.sense(state)
            reference = explicit_update(reference, cell, .8)
            np.testing.assert_allclose(state.current_belief, reference)
        self.assertEqual(state.observation_count, 3)
        self.assertEqual(state.belief_map.observations, 3)
        np.testing.assert_array_equal(state.initial_belief, np.full((2, 2), .25))

    def test_sensor_probability_not_hidden_probability(self):
        # A miss away from the target must still reduce the observed cell belief.
        state = self.make_state()
        self.sense(state)
        self.assertEqual(state.observations[0].detection_probability, 0)
        self.assertAlmostEqual(state.current_belief[0, 0], .05 / .8)

    def test_fixed_prior(self):
        # Fixed strategies log misses but never apply Bayesian updates.
        state = self.make_state()
        self.sense(state, updates=False)
        np.testing.assert_array_equal(state.current_belief, state.initial_belief)
        self.assertEqual(state.observation_count, 1)
        self.assertEqual(state.belief_map.observations, 0)

    def test_hit(self):
        # Positive detections terminate sensing without applying a negative update.
        state = self.make_state(target=(0, 0))
        self.assertTrue(self.sense(state, pd=1).detected)
        self.assertTrue(state.detected)
        np.testing.assert_array_equal(state.current_belief, state.initial_belief)
        self.assertEqual(state.belief_map.observations, 0)

    def test_transit_updates_enabled(self):
        # A transit miss updates when both the strategy and config permit it.
        state = self.make_state()
        self.sense(state, phase='transit')
        self.assertEqual(state.belief_map.observations, 1)

    def test_transit_updates_disabled(self):
        # Transit misses are logged but leave the posterior unchanged when disabled.
        state = self.make_state(update_belief_during_transit=False)
        self.sense(state, phase='transit')
        self.assertEqual(state.observation_count, 1)
        self.assertEqual(state.belief_map.observations, 0)
        self.sense(state)
        self.assertEqual(state.belief_map.observations, 1)

    def test_transit_sensing_disabled(self):
        # No sensor attempt means no update or interval snapshot.
        state = self.make_state(detect_during_transit=False, update_belief_during_transit=False,
                                belief_snapshot_interval=1)
        self.assertIsNone(self.sense(state, phase='transit'))
        self.assertEqual(state.observation_count, 0)
        self.assertEqual(state.belief_map.observations, 0)
        self.assertEqual(len(state.belief_history), 1)

    def test_invalid_target_cell(self):
        # Sensing a target-invalid cell is allowed but supplies no Bayesian evidence.
        prior = np.array([[0., .25], [.25, .5]])
        state = self.make_state(prior, mask=prior > 0)
        self.sense(state)
        self.assertEqual(state.observation_count, 1)
        self.assertEqual(state.belief_map.observations, 0)
        np.testing.assert_array_equal(state.current_belief, prior)
        self.assertEqual(state.current_region_probabilities()[0], 0)

    def test_floor_once(self):
        # Allocate epsilon only to initially unsupported valid cells, never invalid cells.
        prior = np.array([[0., 0.], [.25, .75]])
        mask = np.array([[True, False], [True, True]])
        state = self.make_state(prior, mask=mask, probability_floor=.2)
        np.testing.assert_allclose(state.initial_belief, [[.2, 0], [.2, .6]])
        self.sense(state, pd=1)
        self.assertEqual(state.current_belief[0, 0], 0)
        np.testing.assert_allclose(state.initial_belief, [[.2, 0], [.2, .6]])
        np.testing.assert_array_equal(prior, [[0, 0], [.25, .75]])

    def test_zero_support_without_floor(self):
        # Valid cells with zero initial support remain zero after a miss.
        state = self.make_state(np.array([[0., .25], [.25, .5]]))
        self.sense(state)
        self.assertEqual(state.belief_map.observations, 1)
        np.testing.assert_array_equal(state.current_belief, state.initial_belief)

    def test_zero_sensor_probability(self):
        # A sensor with P_D=0 supplies no informative evidence.
        state = self.make_state()
        self.sense(state, pd=0)
        np.testing.assert_array_equal(state.current_belief, state.initial_belief)

    def test_region_cache(self):
        # Compare cached probabilities with full-map sums on an uneven partition.
        prior = np.arange(1., 16.).reshape(3, 5)
        prior /= prior.sum()
        state = self.make_state(prior)
        self.sense(state)
        regions = partition_regions(prior.shape, 2)
        cached = state.current_region_probabilities()
        np.testing.assert_allclose([cached[r.id] for r in regions],
                                   region_probability_masses(state.current_belief, regions))
        self.assertAlmostEqual(sum(cached.values()), 1)

    def test_no_materialization(self):
        # Ordinary misses and cached regional queries must not normalize the full grid.
        state = self.make_state(snapshot_after_sweep=False)
        with patch.object(state.belief_map, 'normalized_map', side_effect=AssertionError):
            self.sense(state)
            self.assertAlmostEqual(sum(state.current_region_probabilities().values()), 1)
        self.assertEqual(state.belief_map.observations, 1)

    def test_snapshots(self):
        # Interval, sweep and final snapshots reflect the updated posterior independently.
        state = self.make_state(belief_snapshot_interval=1)
        state.start_region(0)
        self.sense(state)
        state.complete_region()
        state.record_final_belief()
        self.assertEqual([s.reason for s in state.belief_history],
                         ['initial', 'interval', 'sweep', 'final'])
        for snapshot in state.belief_history[1:]:
            np.testing.assert_allclose(snapshot.belief, state.current_belief)
            self.assertFalse(snapshot.belief.flags.writeable)
        np.testing.assert_array_equal(state.belief_history[0].belief, state.initial_belief)
        self.assertFalse(np.shares_memory(state.belief_history[1].belief, state.belief_history[2].belief))

    def test_materialized_map_independent(self):
        # Modifying a returned normalized array cannot corrupt lazy weights or caches.
        state = self.make_state()
        state.current_belief[:] = 0
        np.testing.assert_array_equal(state.current_belief, state.initial_belief)

    def test_impossible_observation(self):
        # An impossible miss raises without corrupting the posterior or erasing the physical log.
        state = self.make_state(np.array([[1., 0.], [0., 0.]]), belief_snapshot_interval=1)
        with self.assertRaises(ImpossibleObservationError):
            self.sense(state, pd=1)
        np.testing.assert_array_equal(state.current_belief, state.initial_belief)
        self.assertEqual(state.observation_count, 1)
        self.assertEqual(state.belief_map.observations, 0)
        self.assertEqual(len(state.belief_history), 1)

    def test_final_budget_observation(self):
        # The last affordable cell can still produce an eligible negative update.
        state = self.make_state(search_budget=1)
        execute_step(state, MovementStep((0, 0), (0, 1), 1), 'sweep')
        self.assertEqual(state.remaining_budget, 0)
        self.sense(state)
        self.assertEqual(state.belief_map.observations, 1)


if __name__ == '__main__':
    unittest.main()
