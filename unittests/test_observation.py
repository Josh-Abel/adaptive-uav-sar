"""Unit tests for stochastic observations and simulation-state integration."""

import unittest
from unittest.mock import Mock

import numpy as np

from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.simulation.movement import MovementStep, execute_step
from adaptive_uav_sar.simulation.observation import observe
from adaptive_uav_sar.simulation.state import SimulationState


class TestObservation(unittest.TestCase):
    def make_state(self, target=(0, 0), start=(0, 0), **kwargs):
        config = SimulationConfig(regions_per_axis=2, start_position=start, **kwargs)
        return SimulationState(config, np.full((4, 4), 1 / 16), target)

    def test_certain_detection(self):
        # Check that P_D=1 detects a target at the current cell and updates state.
        state = self.make_state()
        rng = Mock(spec=np.random.Generator)
        rng.random.return_value = .5
        result = observe(state, DetectionModel(1), rng, 'sweep')
        self.assertTrue(result.detected)
        self.assertTrue(state.detected)
        self.assertEqual(state.observations[0].detection_probability, 1)
        rng.random.assert_called_once_with()

    def test_zero_probability(self):
        # Check that P_D=0 always misses, while preserving the existing RNG cadence.
        state = self.make_state()
        rng = Mock(spec=np.random.Generator)
        rng.random.return_value = 0.0
        result = observe(state, DetectionModel(0), rng, 'sweep')
        self.assertFalse(result.detected)
        self.assertFalse(state.detected)
        self.assertEqual(result.P_D, 0)
        rng.random.assert_called_once_with()

    def test_target_outside_footprint(self):
        # Check that a miss elsewhere retains sensor P_D for Bayesian updating.
        state = self.make_state(target=(1, 1))
        rng = Mock(spec=np.random.Generator)
        result = observe(state, DetectionModel(.8), rng, 'sweep')
        self.assertFalse(result.detected)
        self.assertEqual(result.cell, (0, 0))
        self.assertEqual(result.P_D, .8)
        self.assertEqual(state.observations[0].detection_probability, 0)
        rng.random.assert_not_called()

    def test_intermediate_probability(self):
        # Check the Bernoulli threshold with controlled draws, including equality.
        for draw, expected in [(.49, True), (.5, False), (.51, False)]:
            with self.subTest(draw=draw):
                state = self.make_state()
                rng = Mock(spec=np.random.Generator)
                rng.random.return_value = draw
                self.assertEqual(observe(state, DetectionModel(.5), rng, 'sweep').detected,
                                 expected)
                self.assertEqual(state.observations[0].detection_probability, .5)

    def test_seeded_reproducibility(self):
        # Check that repeated episodes with the same seed produce identical traces.
        def trace():
            state = self.make_state()
            rng = np.random.default_rng(42)
            for _ in range(20):
                if observe(state, DetectionModel(.2), rng, 'sweep').detected:
                    break
            return state.observations
        self.assertEqual(trace(), trace())

    def test_transit_disabled(self):
        # Check that disabled transit sensing creates no event and consumes no draw.
        state = self.make_state(detect_during_transit=False, update_belief_during_transit=False)
        rng = Mock(spec=np.random.Generator)
        self.assertIsNone(observe(state, DetectionModel(1), rng, 'transit'))
        self.assertEqual(state.observation_count, 0)
        rng.random.assert_not_called()
        self.assertTrue(observe(state, DetectionModel(1), np.random.default_rng(42), 'sweep').detected)

    def test_transit_detection_without_updates(self):
        # Check that disabling transit updates does not disable physical detection.
        state = self.make_state(update_belief_during_transit=False)
        self.assertTrue(observe(state, DetectionModel(1), np.random.default_rng(42), 'transit').detected)

    def test_after_detection(self):
        # Check that sensing after a successful detection fails without a new event.
        state = self.make_state()
        observe(state, DetectionModel(1), np.random.default_rng(42), 'sweep')
        rng = Mock(spec=np.random.Generator)
        with self.assertRaises(ValueError):
            observe(state, DetectionModel(1), rng, 'sweep')
        self.assertEqual(state.observation_count, 1)
        rng.random.assert_not_called()

    def test_invalid_phase(self):
        # Check that an unknown phase is rejected before sampling or logging.
        state = self.make_state()
        rng = Mock(spec=np.random.Generator)
        with self.assertRaises(ValueError):
            observe(state, DetectionModel(1), rng, 'unknown')
        self.assertEqual(state.observation_count, 0)
        rng.random.assert_not_called()

    def test_final_cell_at_zero_budget(self):
        # Check that sensing remains possible after the final affordable movement.
        state = self.make_state(target=(0, 1), search_budget=1)
        self.assertTrue(execute_step(state, MovementStep((0, 0), (0, 1), 1), 'sweep'))
        self.assertEqual(state.remaining_budget, 0)
        self.assertTrue(observe(state, DetectionModel(1), np.random.default_rng(42), 'sweep').detected)

    def test_event_index_pose_and_phase(self):
        # Check that logging captures the actual pose, phase, index and distance.
        state = self.make_state(target=(0, 2))
        rng = np.random.default_rng(42)
        sensor = DetectionModel(1)
        observe(state, sensor, rng, 'transit')
        execute_step(state, MovementStep((0, 0), (0, 1), 1), 'transit')
        observe(state, sensor, rng, 'sweep')
        self.assertEqual([e.index for e in state.observations], [0, 1])
        self.assertEqual([e.position for e in state.observations], [(0, 0), (0, 1)])
        self.assertEqual([e.phase for e in state.observations], ['transit', 'sweep'])
        self.assertEqual([e.total_distance for e in state.observations], [0, 1])

    def test_no_unintended_mutation(self):
        # Check that observations do not move the UAV, update beliefs or take snapshots.
        state = self.make_state(target=(1, 1), belief_snapshot_interval=1)
        before = state.current_belief.copy()
        observe(state, DetectionModel(.8), np.random.default_rng(42), 'sweep')
        np.testing.assert_array_equal(state.current_belief, before)
        np.testing.assert_array_equal(state.initial_belief, before)
        self.assertEqual(state.position, (0, 0))
        self.assertEqual(state.distance_traveled, 0)
        self.assertEqual(state.movements, [])
        self.assertEqual(len(state.belief_history), 1)

    def test_invalid_target_cell_is_observable(self):
        # Check that flying over a target-invalid cell still records a certain miss.
        mask = np.ones((4, 4), dtype=bool)
        mask[0, 0] = False
        prior = mask.astype(float) / mask.sum()
        state = SimulationState(SimulationConfig(regions_per_axis=2, start_position=(0, 0)),
                                prior, (1, 1), target_valid_mask=mask)
        result = observe(state, DetectionModel(1), np.random.default_rng(42), 'sweep')
        self.assertFalse(result.detected)
        self.assertEqual(state.observations[0].detection_probability, 0)

    def test_target_with_zero_prior_mass(self):
        # Check that a corrupted zero prior does not prevent physical detection.
        prior = np.ones((4, 4))
        prior[0, 0] = 0
        prior /= prior.sum()
        state = SimulationState(SimulationConfig(regions_per_axis=2, start_position=(0, 0)),
                                prior, (0, 0))
        self.assertTrue(observe(state, DetectionModel(1), np.random.default_rng(42), 'sweep').detected)


if __name__ == '__main__':
    unittest.main()
