"""Tests for post-episode results and derived SAR metrics."""
import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import patch
import json
import numpy as np

from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel, ImpossibleObservationError
from adaptive_uav_sar.simulation.state import SimulationState
from adaptive_uav_sar.simulation.results import SimulationResult, TerminationReason
from adaptive_uav_sar.belief_map_updating.belief_integration import observe_and_update


class TestResults(unittest.TestCase):
    def state(self, target=(1, 1), prior=None, mask=None, **kwargs):
        config = SimulationConfig(regions_per_axis=2, start_position=(0, 0), **kwargs)
        return SimulationState(config, np.full((2, 2), .25) if prior is None else prior,
                               target, target_valid_mask=mask)

    def result(self, state, reason=TerminationReason.BUDGET_EXHAUSTED, pd=.8):
        state.record_final_belief()
        return SimulationResult.from_state(state, reason, strategy_name='test',
                                           sensor=DetectionModel(pd))

    def test_detection_at_start(self):
        # Zero-distance success must not be confused with a failed episode.
        state = self.state(target=(0, 0))
        state.record_observation(1, True, 'sweep')
        result = self.result(state, TerminationReason.DETECTED, pd=1)
        self.assertTrue(result.success)
        self.assertEqual(result.distance_to_detection, 0)

    def test_budget_residual(self):
        # An unaffordable next step may leave positive unused budget.
        state = self.state(search_budget=1.5)
        state.start_region(1)
        state.record_movement((0, 1), 1, 'transit')
        result = self.result(state)
        self.assertFalse(result.success)
        self.assertIsNone(result.distance_to_detection)
        self.assertEqual(result.remaining_budget, .5)
        self.assertEqual(result.interrupted_region, 1)
        self.assertEqual(result.completed_sweeps, 0)

    def test_distances_and_trajectory(self):
        # Derive phase distances from recorded costs, and reconstruct the path.
        state = self.state()
        state.record_movement((0, 1), 1.2, 'transit')
        state.record_movement((1, 1), 1, 'sweep')
        state.record_observation(1, True, 'sweep')
        result = self.result(state, TerminationReason.DETECTED, pd=1)
        self.assertAlmostEqual(result.transit_distance, 1.2)
        self.assertEqual(result.sweep_distance, 1)
        self.assertAlmostEqual(result.distance_to_detection, 2.2)
        self.assertEqual(result.trajectory, [(0, 0), (0, 1), (1, 1)])

    def test_coverage(self):
        # Exclude invalid cells, unsensed movement and duplicate observations.
        mask = np.array([[True, False], [True, True]])
        state = self.state(prior=mask / 3, mask=mask)
        state.record_observation(0, False, 'sweep')
        state.record_observation(0, False, 'sweep')
        state.record_movement((0, 1), 1, 'transit')
        state.record_observation(0, False, 'transit')
        state.record_movement((1, 1), 1, 'transit')
        result = self.result(state, TerminationReason.NO_PROGRESS)
        self.assertEqual(result.observation_count, 3)
        self.assertEqual(result.unique_valid_cells_observed, 1)
        self.assertAlmostEqual(result.coverage_fraction, 1/3)

    def test_revisits(self):
        # Include repeated region selections even if the last is interrupted.
        state = self.state()
        for region in (0, 0, 1, 0):
            state.start_region(region)
            state.complete_region()
        state.start_region(0)
        result = self.result(state, TerminationReason.NO_PROGRESS)
        self.assertEqual(result.region_revisits, 3)
        self.assertEqual(result.immediate_revisits, 2)
        self.assertEqual(result.completed_sweeps, 4)
        self.assertEqual(result.unique_regions_completed, 2)
        self.assertEqual(result.interrupted_region, 0)

    def test_belief_metrics(self):
        # Use real sequential updating and existing snapshot checkpoints.
        state = self.state(belief_snapshot_interval=1)
        observe_and_update(state, DetectionModel(.8), np.random.default_rng(42),
                           'sweep', updates_belief=True)
        result = self.result(state, TerminationReason.NO_PROGRESS)
        self.assertEqual(result.bayesian_update_count, 1)
        self.assertEqual(result.initial_target_probability, .25)
        self.assertAlmostEqual(result.final_target_probability, .25/.8)
        self.assertEqual(len(result.target_probability_history), 3)
        self.assertAlmostEqual(result.target_probability_history[-1][2], .25/.8)
        self.assertIs(result.final_belief, state.belief_history[-1].belief)

    def test_disabled_logging(self):
        # Scalar target mass remains available without allocating a full map.
        state = self.state(snapshot_after_sweep=False)
        with patch.object(state.belief_map, 'normalized_map', side_effect=AssertionError):
            result = self.result(state, TerminationReason.NO_PROGRESS)
        self.assertIsNone(result.final_belief)
        self.assertEqual(result.target_probability_history, ())
        self.assertEqual(result.final_target_probability, .25)

    def test_shared_records(self):
        # Reuse immutable records/arrays but isolate history containers.
        state = self.state()
        state.record_observation(0, False, 'sweep')
        result = self.result(state, TerminationReason.NO_PROGRESS)
        self.assertIs(result.observations[0], state.observations[0])
        self.assertIs(result.belief_history[0], state.belief_history[0])
        self.assertIs(result.initial_belief, state.initial_belief)
        state.observations.clear()
        state.belief_history.clear()
        state.belief_map.update_failure((0, 0), .8)
        self.assertEqual(result.observation_count, 1)
        self.assertEqual(result.final_target_probability, .25)
        with self.assertRaises(FrozenInstanceError):
            result.distance_traveled = 5

    def test_impossible_observation(self):
        # Preserve the failed physical observation and the unchanged posterior.
        state = self.state(prior=np.array([[1., 0], [0, 0]]))
        with self.assertRaises(ImpossibleObservationError):
            observe_and_update(state, DetectionModel(1), np.random.default_rng(42),
                               'sweep', updates_belief=True)
        result = self.result(state, TerminationReason.IMPOSSIBLE_OBSERVATION, pd=1)
        self.assertFalse(result.success)
        self.assertEqual(result.observation_count, 1)
        self.assertEqual(result.bayesian_update_count, 0)
        self.assertEqual(result.initial_zero_support_count, 3)
        np.testing.assert_array_equal(result.final_belief, state.initial_belief)

    def test_floor_adjusted_support(self):
        # Report operational support after flooring, not the raw corrupted map.
        state = self.state(prior=np.array([[1., 0], [0, 0]]), probability_floor=.3)
        result = self.result(state, TerminationReason.NO_PROGRESS)
        self.assertEqual(result.initial_zero_support_count, 0)
        self.assertAlmostEqual(result.initial_target_probability, .1)

    def test_invalid_termination(self):
        # Reject contradictory detection reasons and unknown reason values.
        state = self.state()
        for reason in (TerminationReason.DETECTED, 'unknown'):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                self.result(state, reason)
        state = self.state(target=(0, 0))
        state.record_observation(1, True, 'sweep')
        with self.assertRaises(ValueError):
            self.result(state)

    def test_final_snapshot_required(self):
        # Results must not silently create a missing final snapshot.
        state = self.state()
        with self.assertRaises(ValueError):
            SimulationResult.from_state(state, TerminationReason.NO_PROGRESS,
                                         strategy_name='test', sensor=DetectionModel())
        self.assertEqual(len(state.belief_history), 1)

    def test_summary_serializable(self):
        # Scalar export works with standard JSON and keeps failed distance null.
        result = self.result(self.state(), TerminationReason.NO_PROGRESS)
        summary = json.loads(json.dumps(result.summary()))
        self.assertIsNone(summary['distance_to_detection'])
        self.assertEqual(summary['termination_reason'], 'no_progress')
        self.assertEqual(summary['coverage_fraction'], 0)


if __name__ == '__main__':
    unittest.main()
