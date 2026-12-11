"""Region history and recovery metrics, independent of search policy behavior."""
from dataclasses import FrozenInstanceError
import json
from math import sqrt
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.simulation.movement import TransitRouteError
from adaptive_uav_sar.simulation.region_sweep import SweepRouteError
from adaptive_uav_sar.simulation.results import SimulationResult, TerminationReason
from adaptive_uav_sar.simulation.simulator import Simulator
from adaptive_uav_sar.simulation.state import SimulationState
from adaptive_uav_sar.search_strategies.conventional_coverage import ConventionalCoverageStrategy
from adaptive_uav_sar.search_strategies.adaptive_greedy import AdaptiveGreedyStrategy
from adaptive_uav_sar.search_strategies.fixed_rank import FixedRankedStrategy
from adaptive_uav_sar.run_simulation import run_trial, summary_rows


def config(**kwargs):
    settings = dict(regions_per_axis=2, start_position=(0, 0), search_budget=20,
                    snapshot_after_sweep=False)
    settings.update(kwargs)
    return SimulationConfig(**settings)


def state(target=(3, 3), prior=None, **kwargs):
    return SimulationState(config(**kwargs), np.full((4, 4), 1/16) if prior is None else prior, target)


def finish(s, reason=TerminationReason.BUDGET_EXHAUSTED, pd=.8):
    s.record_final_belief()
    return SimulationResult.from_state(s, reason, strategy_name='test', sensor=DetectionModel(pd))


def episode(target=(3, 3), pd=0., prior=None, policy=None, mask=None, valid=None, **kwargs):
    return Simulator(config(**kwargs), DetectionModel(pd),
                     ConventionalCoverageStrategy() if policy is None else policy).run(
        np.full((4, 4), 1/16) if prior is None else prior, target,
        uav_traversable_mask=mask, target_valid_mask=valid)


class TestRegionHistory(unittest.TestCase):
    def test_selection(self):
        # First selection uses index zero and the current region's cached mass.
        s = state(); s.start_region(2)
        v = finish(s).region_history[0]
        self.assertEqual((v.selection_index, v.region_id, v.selection_distance,
                          v.probability_at_selection), (0, 2, 0., .25))

    def test_entry_and_completion(self):
        # Entry and completion are recorded at their actual distinct distances.
        s = state(); s.start_region(0); s.record_region_entry()
        s.record_movement((0, 1), 1., 'sweep'); s.complete_region()
        v = finish(s).region_history[0]
        self.assertEqual((v.entry_distance, v.end_distance, v.completed), (0., 1., True))

    def test_interrupted_transit(self):
        # A visit can end before the planned entry without completing a sweep.
        s = state(); s.start_region(3); s.record_movement((0, 1), 1., 'transit')
        r = finish(s); v = r.region_history[0]
        self.assertEqual((v.entry_distance, v.end_distance, v.completed), (None, 1., False))
        self.assertEqual(r.interrupted_region, 3)

    def test_interrupted_sweep(self):
        # Arrival is retained even if the sweep itself remains incomplete.
        s = state(); s.start_region(0); s.record_region_entry()
        s.record_movement((0, 1), 1., 'sweep')
        v = finish(s).region_history[0]
        self.assertEqual((v.entry_distance, v.end_distance, v.completed), (0., 1., False))

    def test_revisits(self):
        # Each repeated region selection has a distinct sequential record.
        s = state()
        for region in (0, 0, 1, 0):
            s.start_region(region); s.record_region_entry(); s.complete_region()
        r = finish(s)
        self.assertEqual([v.selection_index for v in r.region_history], list(range(4)))
        self.assertEqual([v.region_id for v in r.region_history], [0, 0, 1, 0])
        self.assertEqual(r.regions_started, r.regions_completed)

    def test_selection_mass_before_update(self):
        # Belief changes during transit cannot retroactively modify selection mass.
        s = state(); s.start_region(0)
        s.belief_map.update_failure((0, 0), .8); s.record_region_entry(); s.complete_region()
        s.start_region(0); r = finish(s)
        self.assertEqual(r.region_history[0].probability_at_selection, .25)
        self.assertAlmostEqual(r.region_history[1].probability_at_selection, .2/.95)

    def test_mass_after_floor(self):
        # Selection mass uses operational belief after the configured floor.
        prior = np.zeros((4, 4)); prior[0, 0] = 1
        s = state(prior=prior, probability_floor=.3); s.start_region(3)
        self.assertAlmostEqual(finish(s).region_history[0].probability_at_selection, .08)

    def test_frozen_record_and_container(self):
        # Finished results share immutable records but not the state's list container.
        s = state(); s.start_region(0); s.record_region_entry(); s.complete_region()
        r = finish(s); self.assertIsInstance(r.region_history, tuple)
        self.assertIs(r.region_history[0], s.region_history[0])
        with self.assertRaises(FrozenInstanceError):
            r.region_history[0].completed = False
        s.region_history.clear(); self.assertEqual(len(r.region_history), 1)

    def test_final_hook_idempotent(self):
        # Repeated termination hooks do not duplicate an interrupted visit.
        s = state(); s.start_region(0); s.record_final_belief(); s.record_final_belief()
        self.assertEqual(len(s.region_history), 1)
        self.assertFalse(s.region_history[0].completed)

    def test_missing_entry_hook(self):
        # Low-level legacy callers may complete a region without reporting arrival.
        s = state(); s.start_region(0); s.complete_region()
        self.assertIsNone(finish(s).region_history[0].entry_distance)

    def test_entry_validation(self):
        # Reject entry without selection and duplicate entry for one selection.
        s = state()
        with self.assertRaises(ValueError): s.record_region_entry()
        s.start_region(0); s.record_region_entry()
        with self.assertRaises(ValueError): s.record_region_entry()

    def test_logging_disabled(self):
        # Region history is always available, independent of belief logging.
        s = state(log_belief_checkpoints=False); s.start_region(1)
        r = finish(s); self.assertEqual(len(r.region_history), 1)
        self.assertEqual(r.belief_checkpoints, ()); self.assertEqual(r.belief_history, ())

    def test_readonly_capture_without_final_hook(self):
        # Legacy result capture with logging off need not mutate the active visit.
        s = state(log_belief_checkpoints=False); s.start_region(0)
        r = SimulationResult.from_state(s, TerminationReason.NO_PROGRESS,
                                        strategy_name='test', sensor=DetectionModel())
        self.assertEqual(len(r.region_history), 1); self.assertEqual(s.region_history, [])
        self.assertFalse(r.region_history[0].completed)


class TestRecoveryMetrics(unittest.TestCase):
    def test_target_region_rectangular(self):
        # Uneven partitions follow the canonical region geometry.
        s = SimulationState(config(), np.full((5, 7), 1/35), (2, 4))
        self.assertEqual(finish(s).target_region_id, 1)

    def test_no_events(self):
        # Missing events are null; counts remain zero.
        r = finish(state())
        self.assertIsNone(r.first_target_region_selection_distance)
        self.assertIsNone(r.first_target_region_entry_distance)
        self.assertIsNone(r.first_target_cell_observation_distance)
        self.assertEqual((r.target_cell_observation_count, r.target_region_selection_count), (0, 0))

    def test_initial_occupancy(self):
        # Initial occupancy counts as physical entry even without sensing or selection.
        r = finish(state(target=(1, 1)))
        self.assertEqual(r.first_target_region_entry_distance, 0.)
        self.assertIsNone(r.first_target_region_selection_distance)
        self.assertIsNone(r.first_target_cell_observation_distance)

    def test_transit_entry_without_selection(self):
        # Crossing the target region while heading elsewhere still counts as entry.
        s = state(target=(1, 3)); s.start_region(3)
        for cell in ((0, 1), (0, 2), (1, 2)):
            s.record_movement(cell, 1., 'transit')
        r = finish(s)
        self.assertEqual(r.first_target_region_entry_distance, 2.)
        self.assertIsNone(r.first_target_region_selection_distance)

    def test_selection_without_entry(self):
        # Selecting the target region alone does not count as physically reaching it.
        s = state(); s.start_region(3); r = finish(s)
        self.assertEqual(r.first_target_region_selection_distance, 0.)
        self.assertIsNone(r.first_target_region_entry_distance)
        self.assertEqual(r.target_region_selection_count, 1)

    def test_sweep_detour_entry(self):
        # Physical occupancy in a region during a sweep detour also counts.
        s = state(target=(1, 2)); s.start_region(0); s.record_region_entry()
        s.record_movement((0, 1), 1., 'sweep'); s.record_movement((0, 2), 1., 'sweep')
        r = finish(s)
        self.assertEqual(r.first_target_region_entry_distance, 2.)
        self.assertIsNone(r.first_target_region_selection_distance)

    def test_target_movement_not_observation(self):
        # Reaching the target cell with no sensor event does not count as observing it.
        s = state(target=(0, 1)); s.record_movement((0, 1), 1., 'transit')
        r = finish(s); self.assertEqual(r.target_cell_observation_count, 0)
        self.assertIsNone(r.first_target_cell_observation_distance)

    def test_repeated_observations(self):
        # Count separate actual misses and a hit in both observation phases.
        s = state(target=(0, 1)); s.record_movement((0, 1), 1., 'transit')
        s.record_observation(.8, False, 'transit'); s.record_observation(.8, False, 'sweep')
        s.record_observation(.8, True, 'sweep'); r = finish(s, TerminationReason.DETECTED)
        self.assertEqual(r.target_cell_observation_count, 3)
        self.assertEqual(r.first_target_cell_observation_distance, 1.)
        self.assertEqual(r.failure_class, 'success')

    def test_repeated_target_selections(self):
        # Include an interrupted final selection when counting target-region visits.
        s = state(); s.start_region(3); s.complete_region(); s.start_region(0); s.complete_region()
        s.start_region(3); r = finish(s)
        self.assertEqual(r.target_region_selection_count, 2)
        self.assertEqual(r.first_target_region_selection_distance, 0.)

    def test_regional_checkpoint_metrics(self):
        # Reuse the initial/final compact checkpoints without a full map.
        s = state(); s.belief_map.update_failure((0, 0), .8)
        with patch.object(s.belief_map, 'normalized_map', side_effect=AssertionError):
            r = finish(s)
            self.assertEqual(r.initial_target_region_probability, .25)
            self.assertAlmostEqual(r.final_target_region_probability, .25/.95)
            self.assertEqual((r.initial_target_region_rank, r.final_target_region_rank), (1, 1))

    def test_disabled_regional_checkpoint_metrics(self):
        # Return null even when a full snapshot happens to be available.
        r = finish(state(log_belief_checkpoints=False, snapshot_after_sweep=True))
        self.assertIsNotNone(r.final_belief)
        self.assertEqual((r.initial_target_region_probability, r.final_target_region_probability,
                          r.initial_target_region_rank, r.final_target_region_rank), (None,)*4)

    def test_region_coverage_failure(self):
        # Budget exhaustion before any target-region occupancy is a region failure.
        self.assertEqual(finish(state()).failure_class, 'region_coverage_failure')

    def test_cell_coverage_failure(self):
        # Physical entry with no target-cell observation is a cell coverage failure.
        self.assertEqual(finish(state(target=(1, 1))).failure_class, 'cell_coverage_failure')

    def test_sensor_failure(self):
        # A target observation with no successful hit is a sensor failure.
        s = state(target=(0, 0)); s.record_observation(.8, False, 'sweep')
        self.assertEqual(finish(s).failure_class, 'sensor_failure')

    def test_abnormal_precedence(self):
        # Each abnormal reason takes precedence over all ordinary failure categories.
        for reason in (TerminationReason.ROUTE_FAILURE, TerminationReason.IMPOSSIBLE_OBSERVATION,
                       TerminationReason.NO_PROGRESS):
            for target, observed in (((3, 3), False), ((1, 1), False), ((0, 0), True)):
                with self.subTest(reason=reason, target=target):
                    s = state(target=target)
                    if observed: s.record_observation(.8, False, 'sweep')
                    self.assertEqual(finish(s, reason).failure_class, 'abnormal_termination')

    def test_summary_json(self):
        # All added summary fields are native JSON scalars, including missing distances.
        r = finish(state()); row = json.loads(json.dumps(r.summary(), allow_nan=False))
        self.assertEqual(row['failure_class'], 'region_coverage_failure')
        self.assertEqual(row['target_region_id'], 3)
        self.assertIsNone(row['first_target_cell_observation_distance'])


class TestRecoveryIntegration(unittest.TestCase):
    def test_start_hit_at_entry(self):
        # A hit at the planned entry records zero selection, entry and observation distances.
        r = episode(target=(0, 0), pd=1)
        self.assertEqual(r.failure_class, 'success')
        self.assertEqual(r.first_target_region_selection_distance, 0.)
        self.assertEqual(r.first_target_region_entry_distance, 0.)
        self.assertEqual(r.first_target_cell_observation_distance, 0.)
        self.assertEqual(r.region_history[0].entry_distance, 0.)
        self.assertFalse(r.region_history[0].completed)

    def test_initial_transit_hit(self):
        # A hit at initial occupancy before transit leaves sweep entry null.
        r = episode(target=(3, 3), pd=1, start_position=(3, 3))
        self.assertTrue(r.success); self.assertIsNone(r.region_history[0].entry_distance)
        self.assertEqual(r.region_history[0].end_distance, 0.)
        self.assertEqual(r.first_target_region_entry_distance, 0.)

    def test_transit_budget(self):
        # Insufficient travel budget interrupts before reaching the planned entry.
        r = episode(start_position=(3, 3), search_budget=1.)
        self.assertEqual(r.termination_reason, TerminationReason.BUDGET_EXHAUSTED)
        self.assertIsNone(r.region_history[0].entry_distance)
        self.assertFalse(r.region_history[0].completed)

    def test_exact_transit_budget(self):
        # Arrival on the exact remaining budget still records entry before sensing.
        r = episode(start_position=(1, 1), search_budget=sqrt(2), target=(0, 0), pd=1)
        self.assertTrue(r.success)
        self.assertAlmostEqual(r.region_history[0].entry_distance, sqrt(2))
        self.assertAlmostEqual(r.first_target_cell_observation_distance, sqrt(2))

    def test_sweep_completion_at_hit(self):
        # A hit on the last required cell preserves completed=True.
        r = episode(target=(1, 0), pd=1)
        self.assertTrue(r.success); self.assertTrue(r.region_history[0].completed)
        self.assertEqual(r.region_history[0].end_distance, 3.)
        self.assertEqual(r.completed_sweeps, 1)

    def test_no_progress_rejected_selection(self):
        # The guard rejects a free repeated visit without logging a new started region.
        r = episode(target=(0, 0), prior=np.ones((1, 1)), regions_per_axis=1)
        self.assertEqual(r.termination_reason, TerminationReason.NO_PROGRESS)
        self.assertEqual(r.failure_class, 'abnormal_termination')
        self.assertEqual(len(r.region_history), 1)
        self.assertEqual(r.regions_started, (0,)); self.assertTrue(r.region_history[0].completed)

    def test_route_failure(self):
        # A route exception before entry finalizes the started visit as incomplete.
        with patch('adaptive_uav_sar.simulation.simulator.iter_transit_steps',
                   side_effect=TransitRouteError('test route failure')):
            r = episode(start_position=(3, 3))
        self.assertEqual(r.failure_class, 'abnormal_termination')
        self.assertIsNone(r.region_history[0].entry_distance)
        self.assertFalse(r.region_history[0].completed)

    def test_sweep_route_failure(self):
        # A sweep route exception after arrival retains the entry distance.
        with patch('adaptive_uav_sar.simulation.simulator.iter_sweep_steps',
                   side_effect=SweepRouteError('test sweep failure')):
            r = episode()
        self.assertEqual(r.failure_class, 'abnormal_termination')
        self.assertEqual(r.region_history[0].entry_distance, 0.)
        self.assertFalse(r.region_history[0].completed)

    def test_impossible_observation_at_entry(self):
        # The entry event is retained even if sensing raises an impossible observation.
        prior = np.zeros((4, 4)); prior[0, 0] = 1.
        r = episode(pd=1., prior=prior, policy=AdaptiveGreedyStrategy())
        self.assertEqual(r.termination_reason, TerminationReason.IMPOSSIBLE_OBSERVATION)
        self.assertEqual(r.region_history[0].entry_distance, 0.)
        self.assertFalse(r.region_history[0].completed)
        self.assertEqual(r.failure_class, 'abnormal_termination')

    def test_alternative_obstacle_entry(self):
        # The actual reachable entry replaces a blocked nominal top-left cell.
        mask = np.ones((4, 4), dtype=bool); mask[0, 0] = False
        r = episode(start_position=(0, 1), target=(0, 1), pd=1, mask=mask)
        self.assertTrue(r.success); self.assertEqual(r.region_history[0].entry_distance, 0.)
        self.assertEqual(r.first_target_cell_observation_distance, 0.)

    def test_unreachable_target(self):
        # A target across a blocked wall remains valid but cannot be physically reached.
        mask = np.ones((4, 4), dtype=bool); mask[:, 2] = False
        r = episode(mask=mask, search_budget=12)
        self.assertIsNone(r.first_target_region_entry_distance)
        self.assertEqual(r.target_cell_observation_count, 0)
        self.assertEqual(r.failure_class, 'region_coverage_failure')

    def test_visit_consistency(self):
        # All policies produce ordered visits consistent with existing region histories.
        for policy in (ConventionalCoverageStrategy, AdaptiveGreedyStrategy, FixedRankedStrategy):
            with self.subTest(policy=policy):
                r = episode(policy=policy(), search_budget=20)
                self.assertEqual(tuple(v.region_id for v in r.region_history), r.regions_started)
                self.assertEqual(tuple(v.region_id for v in r.region_history if v.completed), r.regions_completed)
                for i, v in enumerate(r.region_history):
                    self.assertEqual(v.selection_index, i)
                    self.assertLessEqual(v.selection_distance, v.end_distance)
                    if v.entry_distance is not None:
                        self.assertLessEqual(v.selection_distance, v.entry_distance)
                        self.assertLessEqual(v.entry_distance, v.end_distance)
                    if v.completed: self.assertIsNotNone(v.entry_distance)
                self.assertEqual(r.region_history[-1].end_distance, r.distance_traveled)

    def test_runner_scalar_export(self):
        # Existing runner summaries include new fields without changing S6 provenance.
        trial = run_trial(np.full((4, 4), 1/16), config(), DetectionModel(0.),
                          strategies=('S2', 'S3', 'S6'), target_position=(3, 3), alpha=0)
        rows = summary_rows(trial)
        self.assertTrue(all('failure_class' in row and row['target_region_id'] == 3 for row in rows))
        self.assertFalse(rows[-1]['belief_is_operational'])


if __name__ == '__main__':
    unittest.main()
