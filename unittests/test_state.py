"""Unit tests for mutable SAR mission state."""

import unittest
import numpy as np

from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.state import SimulationState


class TestSimulationState(unittest.TestCase):
    def make_state(self, **settings):
        return SimulationState(SimulationConfig(regions_per_axis=2, **settings),
                               np.full((4, 4), 1 / 16), (0, 0))

    def test_initial_state(self):
        # Check the initial position, budget, flags and empty mission history.
        state = self.make_state()
        self.assertEqual(state.position, (2, 2))
        self.assertEqual(state.remaining_budget, 20_000)
        self.assertFalse(state.detected)
        self.assertIsNone(state.current_region)
        self.assertEqual(state.observation_count, 0)
        self.assertEqual(state.trajectory, [(2, 2)])

    def test_custom_start(self):
        # Check that a configured starting position overrides the center.
        self.assertEqual(self.make_state(start_position=(1, 3)).position, (1, 3))

    def test_belief_independence(self):
        # Check that changing the current belief or input cannot modify the prior.
        prior = np.full((4, 4), 1 / 16)
        state = SimulationState(SimulationConfig(regions_per_axis=2), prior, (0, 0))
        prior[0, 0] = 0
        state.belief_map.update_failure((0, 0), P_D=1.0)
        self.assertEqual(state.current_belief[0, 0], 0)
        self.assertEqual(state.initial_belief[0, 0], 1 / 16)
        with self.assertRaises(ValueError):
            state.initial_belief[0, 0] = 0

    def test_invalid_beliefs(self):
        # Reject malformed, unnormalized, negative and nonfinite beliefs.
        for belief in [np.ones(4), np.ones((4, 4)), np.full((4, 4), -1),
                       np.full((4, 4), np.nan)]:
            with self.subTest(belief=belief):
                with self.assertRaises(ValueError):
                    SimulationState(SimulationConfig(regions_per_axis=2), belief, (0, 0))

    def test_zero_prior_target_allowed(self):
        # A true target may occupy a valid cell with zero initial belief.
        belief = np.zeros((4, 4))
        belief[1, 1] = 1
        state = SimulationState(SimulationConfig(regions_per_axis=2), belief, (0, 0))
        self.assertEqual(state.target_position, (0, 0))

    def test_invalid_target(self):
        # Reject a target outside the map or in an invalid target cell.
        config = SimulationConfig(regions_per_axis=2)
        belief = np.zeros((4, 4))
        belief[1, 1] = 1
        mask = np.ones((4, 4), dtype=bool)
        mask[0, 0] = False
        for target in [(4, 0), (0, 0)]:
            with self.subTest(target=target), self.assertRaises(ValueError):
                SimulationState(config, belief, target, target_valid_mask=mask)

    def test_masks(self):
        # Check that invalid target cells become obstacles only when requested.
        mask = np.ones((4, 4), dtype=bool)
        mask[0, 1] = False
        belief = mask.astype(float) / mask.sum()
        for blocked in [False, True]:
            config = SimulationConfig(regions_per_axis=2, invalid_cells_as_obstacles=blocked)
            state = SimulationState(config, belief, (0, 0), target_valid_mask=mask)
            self.assertEqual(bool(state.uav_traversable_mask[0, 1]), not blocked)

    def test_invalid_mask(self):
        # Reject masks with mismatched dimensions or non-Boolean values.
        for mask in [np.ones((2, 2), dtype=bool), np.ones((4, 4))]:
            with self.assertRaises(ValueError):
                SimulationState(SimulationConfig(regions_per_axis=2),
                                np.full((4, 4), 1 / 16), (0, 0), target_valid_mask=mask)

    def test_blocked_start(self):
        # Reject a UAV starting position inside an obstacle.
        mask = np.ones((4, 4), dtype=bool)
        mask[2, 2] = False
        with self.assertRaises(ValueError):
            SimulationState(SimulationConfig(regions_per_axis=2),
                            np.full((4, 4), 1 / 16), (0, 0), uav_traversable_mask=mask)

    def test_movement(self):
        # Check position, cumulative distance, budget and trajectory after movement.
        state = self.make_state(search_budget=5)
        state.record_movement((2, 1), 1, 'transit')
        state.record_movement((1, 1), 1, 'sweep')
        self.assertEqual(state.position, (1, 1))
        self.assertEqual(state.distance_traveled, 2)
        self.assertEqual(state.remaining_budget, 3)
        self.assertEqual(state.trajectory, [(2, 2), (2, 1), (1, 1)])
        self.assertEqual(state.movements[-1].phase, 'sweep')

    def test_invalid_movement(self):
        # Reject invalid distances and destinations without altering mission state.
        state = self.make_state(search_budget=1)
        for destination, distance in [((2, 1), 2), ((2, 1), -1), ((2, 1), 0),
                                      ((4, 1), 1), ((2, 2), 1), ((2, 1), float('nan'))]:
            with self.subTest(destination=destination, distance=distance), self.assertRaises(ValueError):
                state.record_movement(destination, distance, 'transit')
        self.assertEqual(state.distance_traveled, 0)
        self.assertEqual(state.movements, [])

    def test_budget_exhaustion(self):
        # Allow the last cell's observation but prohibit further movement.
        state = self.make_state(search_budget=1)
        state.record_movement((2, 1), 1, 'sweep')
        self.assertEqual(state.remaining_budget, 0)
        state.record_observation(0.5, False, 'sweep')
        with self.assertRaises(ValueError):
            state.record_movement((2, 0), 1, 'sweep')

    def test_observations(self):
        # Check observation indices, metadata, detection flag and unchanged belief.
        state = self.make_state()
        state.record_observation(0.2, False, 'transit')
        state.record_movement((2, 1), 1, 'sweep')
        state.record_observation(0.8, True, 'sweep')
        self.assertEqual(state.observation_count, 2)
        self.assertEqual(state.observations[-1].index, 1)
        self.assertEqual(state.observations[-1].position, (2, 1))
        self.assertEqual(state.observations[-1].total_distance, 1)
        self.assertTrue(state.detected)
        np.testing.assert_array_equal(state.current_belief, state.initial_belief)

    def test_detection_ends_actions(self):
        # Reject further movement and sensing after successful detection.
        state = self.make_state()
        state.record_observation(1, True, 'sweep')
        with self.assertRaises(ValueError):
            state.record_movement((2, 1), 1, 'sweep')
        with self.assertRaises(ValueError):
            state.record_observation(1, True, 'sweep')

    def test_disabled_transit_detection(self):
        # Reject transit observations when the configuration disables them.
        state = self.make_state(detect_during_transit=False, update_belief_during_transit=False)
        with self.assertRaises(ValueError):
            state.record_observation(0.5, False, 'transit')

    def test_invalid_observations(self):
        # Reject invalid probabilities and impossible deterministic outcomes.
        state = self.make_state()
        for probability, detected in [(-1, False), (2, True), (float('nan'), False),
                                      (0, True), (1, False)]:
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                state.record_observation(probability, detected, 'sweep')
        self.assertEqual(state.observation_count, 0)

    def test_region_revisits(self):
        # Check that completed regions can be selected again and visits are retained.
        state = self.make_state()
        for region in [0, 1, 0]:
            state.start_region(region)
            state.complete_region()
        self.assertEqual(state.regions_started, [0, 1, 0])
        self.assertEqual(state.regions_completed, [0, 1, 0])
        self.assertIsNone(state.current_region)

    def test_region_lifecycle(self):
        # Reject invalid IDs, overlapping region selections and missing active regions.
        state = self.make_state()
        with self.assertRaises(ValueError):
            state.complete_region()
        with self.assertRaises(ValueError):
            state.start_region(4)
        state.start_region(0)
        with self.assertRaises(ValueError):
            state.start_region(1)
        self.assertEqual(state.regions_completed, [])

    def test_initial_belief_snapshot(self):
        # Check that the initial snapshot records the prior and initial mission progress.
        state = self.make_state()
        snapshot = state.belief_history[0]
        self.assertEqual(snapshot.reason, 'initial')
        self.assertEqual(snapshot.observation_count, 0)
        self.assertEqual(snapshot.position, (2, 2))
        self.assertEqual(snapshot.total_distance, 0)
        np.testing.assert_array_equal(snapshot.belief, state.initial_belief)

    def test_interval_snapshots(self):
        # Save every second observation after its belief update, including transit.
        state = self.make_state(belief_snapshot_interval=2, snapshot_after_sweep=False)
        for i in range(1, 6):
            state.record_observation(0.2, False, 'transit' if i % 2 == 0 else 'sweep')
            state.belief_map.update_failure(state.position, P_D=0.2)
            state.record_belief_after_observation()
            state.record_belief_after_observation()  # Repeated hook must not duplicate.
            if i == 2:
                np.testing.assert_array_equal(state.belief_history[-1].belief, state.current_belief)
                # Two misses multiply the observed cell weight by 0.8 twice.
                self.assertAlmostEqual(state.current_belief[state.position], 0.8**2 / (15 + 0.8**2))
        self.assertEqual([s.observation_count for s in state.belief_history], [0, 2, 4])
        self.assertEqual([s.reason for s in state.belief_history], ['initial', 'interval', 'interval'])

    def test_sweep_snapshots(self):
        # Save after every completed sweep, including revisits of the same region.
        state = self.make_state()
        for region in (0, 1, 0):
            state.start_region(region)
            state.record_observation(0.2, False, 'sweep')
            state.record_belief_after_observation()
            state.complete_region()
        snapshots = state.belief_history[1:]
        self.assertEqual([s.region_id for s in snapshots], [0, 1, 0])
        self.assertEqual([s.completed_sweeps for s in snapshots], [1, 2, 3])
        self.assertTrue(all(s.reason == 'sweep' for s in snapshots))

    def test_combined_snapshot_triggers(self):
        # Retain both labeled events when an interval coincides with a sweep boundary.
        state = self.make_state(belief_snapshot_interval=1)
        state.start_region(0)
        state.record_observation(0.2, False, 'sweep')
        state.record_belief_after_observation()
        state.complete_region()
        self.assertEqual([s.reason for s in state.belief_history], ['initial', 'interval', 'sweep'])

    def test_snapshot_independence(self):
        # Check that later updates cannot modify earlier snapshots or another mission.
        state, other = self.make_state(), self.make_state()
        state.start_region(0)
        state.complete_region()
        saved = state.belief_history[-1]
        state.belief_map.update_failure((0, 0), P_D=1.0)
        self.assertEqual(state.current_belief[0, 0], 0)
        self.assertEqual(other.current_belief[0, 0], 1 / 16)
        self.assertEqual(saved.belief[0, 0], 1 / 16)
        with self.assertRaises(ValueError):
            saved.belief[0, 0] = 0
        self.assertEqual(len(other.belief_history), 1)

    def test_final_snapshot(self):
        # Save the final map even when detection interrupts an incomplete sweep.
        state = self.make_state()
        state.start_region(1)
        state.record_movement((2, 1), 1, 'sweep')
        state.record_observation(1, True, 'sweep')
        state.record_belief_after_observation()
        state.record_final_belief()
        state.record_final_belief()
        final = state.belief_history[-1]
        self.assertEqual(len(state.belief_history), 2)
        self.assertEqual(final.reason, 'final')
        self.assertEqual(final.region_id, 1)
        self.assertEqual(final.completed_sweeps, 0)
        self.assertEqual(final.total_distance, 1)
        self.assertEqual(final.observation_count, 1)

    def test_disabled_belief_logging(self):
        # Do not allocate any snapshots if both logging triggers are disabled.
        state = self.make_state(snapshot_after_sweep=False)
        state.start_region(0)
        state.record_observation(0.2, False, 'sweep')
        state.record_belief_after_observation()
        state.complete_region()
        state.record_final_belief()
        self.assertEqual(state.belief_history, [])

    def test_independent_missions(self):
        # Check that mutable event histories are not shared between missions.
        first, second = self.make_state(), self.make_state()
        first.start_region(0)
        first.record_movement((2, 1), 1, 'transit')
        self.assertEqual(second.regions_started, [])
        self.assertEqual(second.movements, [])


if __name__ == '__main__':
    unittest.main()
