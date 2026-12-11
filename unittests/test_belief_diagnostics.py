"""Compact diagnostic unit and simulator integration tests."""
from dataclasses import FrozenInstanceError
import unittest
from unittest.mock import patch
import numpy as np
from adaptive_uav_sar.simulation.belief_diagnostics import regional_rank, posterior_entropy_bits
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import BeliefMap, DetectionModel
from adaptive_uav_sar.simulation.state import SimulationState
from adaptive_uav_sar.simulation.results import SimulationResult, TerminationReason
from adaptive_uav_sar.simulation.simulator import Simulator
from adaptive_uav_sar.search_strategies.adaptive_greedy import AdaptiveGreedyStrategy
from adaptive_uav_sar.search_strategies.fixed_rank import FixedRankedStrategy
from adaptive_uav_sar.search_strategies.conventional_coverage import ConventionalCoverageStrategy
from adaptive_uav_sar.run_simulation import run_trial


def config(**kwargs):
    """Small common configuration with full snapshots disabled."""
    return SimulationConfig(**dict(dict(regions_per_axis=2, start_position=(0, 0),
                                        snapshot_after_sweep=False, search_budget=18), **kwargs))


def state(prior=None, target=(3, 3), valid=None, traversable=None, **kwargs):
    """Construct independent state for direct lifecycle tests."""
    return SimulationState(config(**kwargs), np.full((4, 4), 1/16) if prior is None else prior,
                           target, valid, traversable)


class TestBeliefDiagnostics(unittest.TestCase):
    def test_defaults(self):
        # Compact logging is enabled and entropy disabled by default.
        self.assertTrue(SimulationConfig().log_belief_checkpoints)
        self.assertFalse(SimulationConfig().log_belief_entropy)

    def test_invalid_flags(self):
        # Reject non-Boolean flags, including integer lookalikes.
        for name in ('log_belief_checkpoints', 'log_belief_entropy'):
            for value in (0, 1, None, 'true', np.bool_(True)):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    config(**{name: value})

    def test_initial(self):
        # Initial checkpoint precedes all mission events.
        c = state().belief_checkpoints[0]
        self.assertEqual((c.reason, c.observation_count, c.completed_sweeps,
                          c.total_distance, c.bayesian_update_count), ('initial', 0, 0, 0, 0))
        self.assertEqual((c.target_cell_probability, c.target_region_probability,
                          c.target_region_rank, c.entropy_bits), (1/16, .25, 1, None))

    def test_floor(self):
        # Initial diagnostics reflect the already applied probability floor.
        prior = np.zeros((4, 4)); prior[0, 0] = 1
        c = state(prior, probability_floor=.3).belief_checkpoints[0]
        self.assertAlmostEqual(c.target_cell_probability, .3/15)
        self.assertAlmostEqual(c.target_region_probability, .3*4/15)

    def test_zero_support(self):
        # Zero-mass target cells and regions are still recorded.
        prior = np.zeros((4, 4)); prior[0, 0] = 1
        c = state(prior).belief_checkpoints[0]
        self.assertEqual((c.target_cell_probability, c.target_region_probability,
                          c.target_region_rank), (0., 0., 2))

    def test_rank_ties(self):
        # Use minimum competition ranking rather than sequential rank.
        masses = {0: .4, 1: .25, 2: .25, 3: .1}
        self.assertEqual([regional_rank(masses, i) for i in range(4)], [1, 2, 2, 4])

    def test_rank_exact(self):
        # Close but unequal floating-point masses must not be tied.
        self.assertEqual(regional_rank({0: .5, 1: float(np.nextafter(.5, 1))}, 0), 2)

    def test_inaccessible_rank(self):
        # Include probability mass in inaccessible regions in the ranking.
        prior = np.zeros((4, 4)); prior[0, 3] = .75; prior[3, 3] = .25
        mask = np.ones((4, 4), bool); mask[:2, 2:] = False
        self.assertEqual(state(prior, traversable=mask).belief_checkpoints[0].target_region_rank, 2)

    def test_empty_region(self):
        # Include regions with no target-valid cells as zero-mass regions.
        valid = np.ones((4, 4), bool); valid[:2, 2:] = False
        prior = np.zeros((4, 4)); prior[0, 0] = 1
        s = state(prior, valid=valid)
        self.assertEqual(s.current_region_probabilities()[1], 0.)
        self.assertEqual(s.belief_checkpoints[0].target_region_rank, 2)

    def test_rectangular(self):
        # Find target region using canonical labels on an uneven partition.
        c = state(np.full((5, 7), 1/35), target=(4, 6)).belief_checkpoints[0]
        self.assertAlmostEqual(c.target_region_probability, 6/35)
        self.assertEqual(c.target_region_rank, 4)

    def test_entropy_uniform(self):
        # Sixteen equally likely cells have four bits of entropy.
        self.assertAlmostEqual(state(log_belief_entropy=True).belief_checkpoints[0].entropy_bits, 4.)

    def test_entropy_point(self):
        # A point mass has zero entropy and zero terms are ignored.
        self.assertEqual(posterior_entropy_bits(np.array([[1., 0.], [0., 0.]])), 0.)

    def test_entropy_nonuniform(self):
        # Compare against an analytic two-outcome entropy.
        self.assertAlmostEqual(posterior_entropy_bits(np.array([[.25, .75]])),
                               -.25*np.log2(.25)-.75*np.log2(.75))

    def test_logging_independence(self):
        # Either, both or neither logging mechanism can operate.
        for compact in (False, True):
            for full in (False, True):
                with self.subTest(compact=compact, full=full):
                    s = state(log_belief_checkpoints=compact, snapshot_after_sweep=full)
                    s.start_region(0); s.complete_region(); s.record_final_belief()
                    self.assertEqual(len(s.belief_checkpoints), 3 if compact else 0)
                    self.assertEqual(len(s.belief_history), 3 if full else 0)

    def test_no_materialization(self):
        # No full-map allocation is required for ordinary compact checkpoints.
        with patch.object(BeliefMap, 'normalized_map', side_effect=AssertionError):
            s = state(); s.start_region(0); s.complete_region(); s.record_final_belief()
        self.assertEqual(len(s.belief_checkpoints), 3)

    def test_entropy_without_checkpoints(self):
        # Entropy flag has no effect when compact logging is off.
        with patch.object(BeliefMap, 'normalized_map', side_effect=AssertionError):
            s = state(log_belief_checkpoints=False, log_belief_entropy=True)
            s.record_final_belief()
        self.assertEqual(s.belief_checkpoints, [])

    def test_coincident_events(self):
        # Preserve distinct lifecycle events at the same distance; final is idempotent.
        s = state(); s.start_region(0); s.complete_region()
        s.record_final_belief(); s.record_final_belief()
        self.assertEqual([c.reason for c in s.belief_checkpoints], ['initial', 'sweep', 'final'])
        self.assertEqual([c.total_distance for c in s.belief_checkpoints], [0, 0, 0])

    def test_no_interval_checkpoints(self):
        # Interval snapshots do not trigger compact checkpoints.
        s = state(belief_snapshot_interval=1)
        s.record_observation(0, False, 'sweep'); s.record_belief_after_observation()
        self.assertEqual(len(s.belief_checkpoints), 1)
        self.assertEqual(len(s.belief_history), 2)

    def test_adaptive_update(self):
        # Check recorded posterior metrics after an actual Bayesian update.
        s = state(log_belief_entropy=True)
        s.start_region(0); s.record_observation(0, False, 'sweep')
        s.belief_map.update_failure((0, 0), .8); s.complete_region()
        c = s.belief_checkpoints[-1]
        self.assertAlmostEqual(c.target_cell_probability, 1/15.2)
        self.assertAlmostEqual(c.target_region_probability, 4/15.2)
        self.assertEqual((c.bayesian_update_count, c.observation_count, c.completed_sweeps), (1, 1, 1))
        self.assertAlmostEqual(c.entropy_bits, posterior_entropy_bits(s.current_belief))

    def test_frozen_record(self):
        # A checkpoint is immutable and retains values after later updates.
        s = state(); c = s.belief_checkpoints[0]
        s.belief_map.update_failure((0, 0), .8)
        with self.assertRaises(FrozenInstanceError):
            c.target_region_rank = 4
        self.assertEqual(c.target_cell_probability, 1/16)

    def test_result_tuple(self):
        # Copy the history container without duplicating immutable records.
        s = state(); s.record_final_belief()
        r = SimulationResult.from_state(s, TerminationReason.NO_PROGRESS,
                                        strategy_name='test', sensor=DetectionModel())
        self.assertIsInstance(r.belief_checkpoints, tuple)
        self.assertIs(r.belief_checkpoints[0], s.belief_checkpoints[0])
        s.belief_checkpoints.clear()
        self.assertEqual(len(r.belief_checkpoints), 2)
        self.assertEqual(r.target_probability_history, ())

    def test_final_required(self):
        # Result collection cannot silently generate a missing final checkpoint.
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            SimulationResult.from_state(state(), TerminationReason.NO_PROGRESS,
                                        strategy_name='test', sensor=DetectionModel())


class TestCheckpointIntegration(unittest.TestCase):
    def episode(self, policy, pd=.8, target=(3, 3), prior=None, **kwargs):
        """Run the actual closed-loop simulator with configurable logging."""
        return Simulator(config(**kwargs), DetectionModel(pd), policy).run(
            np.full((4, 4), 1/16) if prior is None else prior, target)

    def test_fixed(self):
        # Fixed policies retain probabilities and perform zero Bayesian updates.
        r = self.episode(FixedRankedStrategy(), pd=0, log_belief_entropy=True)
        for c in r.belief_checkpoints:
            self.assertEqual((c.target_cell_probability, c.target_region_probability,
                              c.target_region_rank, c.bayesian_update_count, c.entropy_bits),
                             (1/16, .25, 1, 0, 4.))

    def test_s6(self):
        # S6 retains placeholder diagnostics but marks belief non-operational.
        trial = run_trial(np.full((4, 4), 1/16), config(), DetectionModel(0),
                          strategies=('S6',), target_position=(3, 3), alpha=0)
        self.assertFalse(trial.metadata['strategy_metadata']['S6']['belief_is_operational'])
        for c in trial.results[0].belief_checkpoints:
            self.assertEqual((c.target_cell_probability, c.bayesian_update_count), (1/16, 0))

    def test_partial_sweep(self):
        # An interrupted first sweep produces only initial and final checkpoints.
        r = self.episode(ConventionalCoverageStrategy(), pd=0, search_budget=1)
        self.assertEqual([c.reason for c in r.belief_checkpoints], ['initial', 'final'])
        self.assertEqual(r.belief_checkpoints[-1].total_distance, r.distance_traveled)

    def test_start_detection(self):
        # Immediate detection records separate initial/final events at zero distance.
        r = self.episode(ConventionalCoverageStrategy(), pd=1, target=(0, 0))
        self.assertTrue(r.success)
        self.assertEqual([c.reason for c in r.belief_checkpoints], ['initial', 'final'])
        self.assertEqual(r.belief_checkpoints[-1].observation_count, 1)
        self.assertEqual(r.belief_checkpoints[-1].total_distance, 0.)

    def test_impossible_observation(self):
        # Preserve the last consistent posterior even when a miss is impossible.
        prior = np.zeros((4, 4)); prior[0, 0] = 1
        r = self.episode(AdaptiveGreedyStrategy(), pd=1, prior=prior)
        self.assertEqual(r.termination_reason, TerminationReason.IMPOSSIBLE_OBSERVATION)
        c = r.belief_checkpoints[-1]
        self.assertEqual((c.observation_count, c.bayesian_update_count, c.target_cell_probability), (1, 0, 0.))

    def test_mission_invariance(self):
        # Logging must leave search decisions, observations and posterior unchanged.
        for policy in (AdaptiveGreedyStrategy, FixedRankedStrategy, ConventionalCoverageStrategy):
            baseline = self.episode(policy(), snapshot_after_sweep=True, log_belief_checkpoints=False)
            for entropy in (False, True):
                with self.subTest(policy=policy, entropy=entropy):
                    r = self.episode(policy(), snapshot_after_sweep=True, log_belief_entropy=entropy)
                    for name in ('movements', 'observations', 'regions_started', 'regions_completed',
                                 'termination_reason', 'distance_traveled', 'bayesian_update_count'):
                        self.assertEqual(getattr(r, name), getattr(baseline, name))
                    # Only the four checkpoint-dependent regional summaries may differ.
                    actual, expected = r.summary(), baseline.summary()
                    for key in ('initial_target_region_probability', 'final_target_region_probability',
                                'initial_target_region_rank', 'final_target_region_rank'):
                        self.assertIsNone(expected.pop(key))
                        self.assertIsNotNone(actual.pop(key))
                    self.assertEqual(actual, expected)
                    self.assertEqual(r.region_history, baseline.region_history)
                    np.testing.assert_array_equal(r.final_belief, baseline.final_belief)
                    self.assertEqual(len(r.belief_checkpoints), r.completed_sweeps + 2)
                    self.assertAlmostEqual(r.belief_checkpoints[-1].target_cell_probability,
                                           r.final_target_probability)


if __name__ == '__main__':
    unittest.main()
