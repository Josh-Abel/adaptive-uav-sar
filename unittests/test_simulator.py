"""Integration tests for one closed-loop SAR episode."""
import unittest
from unittest.mock import patch

import numpy as np

from my_experiments.simulation.config import SimulationConfig
from my_experiments.simulation.detection_model import DetectionModel, BeliefMap, explicit_update
from my_experiments.simulation.results import TerminationReason
from my_experiments.simulation.simulator import Simulator
from my_experiments.search_strategies.base_strategy import BaseStrategy, StrategyView
from my_experiments.search_strategies.fixed_rank import FixedRankedStrategy
from my_experiments.search_strategies.adaptive_greedy import AdaptiveGreedyStrategy


class RecordingStrategy(BaseStrategy):
    """Test policy with a predetermined schedule and recorded public views."""
    def __init__(self, order=(0,), updates=True):
        self.order = order
        self._updates = updates
        self.views = []
        self.resets = []

    # Override the abstract property with a concrete property.
    @property
    def updates_belief(self):
        return self._updates

    def reset(self, initial_view):
        self.resets.append(initial_view)
        self.views.clear()

    def select_region(self, view):
        self.views.append(view)
        return self.order[view.completed_sweeps % len(self.order)]


class TestSimulator(unittest.TestCase):
    def run_episode(self, *, prior=None, target=(3, 3), start=(0, 0),
                    budget=3, pd=.8, policy=None, m=2, mask=None, traversable=None, **settings):
        if prior is None:
            prior = np.full((4, 4), 1 / 16)
        config = SimulationConfig(regions_per_axis=m, start_position=start,
                                  search_budget=budget, **settings)
        if policy is None:
            policy = RecordingStrategy()
        return Simulator(config, DetectionModel(pd), policy, 'test').run(
            prior, target, target_valid_mask=mask, uav_traversable_mask=traversable)

    def test_complete_sweep_exact_budget(self):
        # All four cells are observed once, including entry and final budget cell.
        r = self.run_episode()
        self.assertEqual(r.termination_reason, TerminationReason.BUDGET_EXHAUSTED)
        self.assertEqual(r.regions_completed, (0,))
        self.assertIsNone(r.interrupted_region)
        self.assertEqual(r.trajectory, [(0,0), (0,1), (1,1), (1,0)])
        self.assertEqual([o.position for o in r.observations], r.trajectory)
        self.assertEqual(r.observation_count, 4)
        self.assertEqual(r.bayesian_update_count, 4)
        self.assertEqual(r.remaining_budget, 0)

    def test_shared_entry(self):
        # Transit arrival is classified as a sweep observation, never sensed twice.
        r = self.run_episode(start=(2,2), budget=6)
        self.assertEqual([o.position for o in r.observations],
                         [(2,2), (1,1), (0,0), (0,1), (1,1), (1,0)])
        self.assertEqual([o.phase for o in r.observations], ['transit']*2 + ['sweep']*4)
        self.assertEqual(r.regions_completed, (0,))
        self.assertEqual(r.interrupted_region, 0)  # second selection cannot afford transit
        self.assertAlmostEqual(r.distance_traveled, np.sqrt(8)+3)

    def test_disabled_transit_sensing(self):
        # No transit observations, but sweep entry is still observed at arrival.
        r = self.run_episode(start=(2,2), budget=np.sqrt(8),
                             detect_during_transit=False, update_belief_during_transit=False)
        self.assertEqual([(o.position, o.phase) for o in r.observations], [((0,0), 'sweep')])
        self.assertEqual(r.bayesian_update_count, 1)
        self.assertEqual(r.interrupted_region, 0)

    def test_transit_updates_disabled(self):
        # Transit attempts are recorded without changing belief when updates are off.
        r = self.run_episode(start=(2,2), budget=np.sqrt(8), update_belief_during_transit=False)
        self.assertEqual(r.observation_count, 3)
        self.assertEqual(r.bayesian_update_count, 1)
        np.testing.assert_allclose(r.final_belief, explicit_update(r.initial_belief, (0,0), .8))

    def test_partial_transit(self):
        # Insufficient budget stops before an unaffordable step, leaving residual budget.
        r = self.run_episode(start=(2,2), budget=1.5)
        self.assertEqual(r.termination_reason, TerminationReason.BUDGET_EXHAUSTED)
        self.assertEqual(r.final_position, (1,1))
        self.assertGreater(r.remaining_budget, 0)
        self.assertEqual(r.regions_completed, ())
        self.assertEqual(r.interrupted_region, 0)
        self.assertEqual(r.observation_count, 2)

    def test_partial_sweep(self):
        # An interrupted sweep is not counted as completed and retains its final snapshot.
        r = self.run_episode(budget=1.5)
        self.assertEqual(r.interrupted_region, 0)
        self.assertEqual(r.completed_sweeps, 0)
        self.assertEqual(r.distance_traveled, 1)
        self.assertEqual(r.observation_count, 2)
        self.assertEqual(r.belief_history[-1].reason, 'final')

    def test_initial_detection(self):
        # Initial occupancy can produce a zero-distance transit hit.
        r = self.run_episode(start=(2,2), target=(2,2), pd=1)
        self.assertTrue(r.success)
        self.assertEqual(r.distance_to_detection, 0)
        self.assertEqual(r.observations[-1].phase, 'transit')
        self.assertEqual(r.bayesian_update_count, 0)

    def test_transit_detection(self):
        # A transit hit stops immediately, without reaching the chosen entry.
        r = self.run_episode(start=(2,2), target=(1,1), pd=1)
        self.assertTrue(r.success)
        self.assertEqual(r.final_position, (1,1))
        self.assertEqual(r.observation_count, 2)
        self.assertEqual(r.bayesian_update_count, 1)
        self.assertEqual(r.interrupted_region, 0)

    def test_entry_detection(self):
        # Entry hit stops a multi-cell sweep before any sweep movement.
        r = self.run_episode(target=(0,0), pd=1)
        self.assertTrue(r.success)
        self.assertEqual(r.distance_to_detection, 0)
        self.assertEqual(r.observation_count, 1)
        self.assertEqual(r.completed_sweeps, 0)

    def test_mid_sweep_detection(self):
        # A hit before the final sweep cell leaves the region incomplete.
        r = self.run_episode(target=(0,1), pd=1)
        self.assertTrue(r.success)
        self.assertEqual(r.distance_to_detection, 1)
        self.assertEqual(r.completed_sweeps, 0)
        self.assertEqual(r.bayesian_update_count, 1)

    def test_final_cell_detection(self):
        # A hit at the final affordable cell takes precedence over budget exhaustion.
        r = self.run_episode(target=(1,0), pd=1)
        self.assertTrue(r.success)
        self.assertEqual(r.remaining_budget, 0)
        self.assertEqual(r.completed_sweeps, 1)
        self.assertIsNone(r.interrupted_region)
        self.assertEqual(r.bayesian_update_count, 3)

    def test_single_cell_hit(self):
        # A one-cell region can finish successfully without movement.
        r = self.run_episode(prior=np.full((2,2), .25), target=(0,0), pd=1)
        self.assertTrue(r.success)
        self.assertEqual(r.completed_sweeps, 1)
        self.assertEqual(r.distance_traveled, 0)

    def test_zero_distance_guard(self):
        # A second zero-distance sweep must not create unlimited free observations.
        r = self.run_episode(prior=np.full((2,2), .25), target=(1,1), pd=0)
        self.assertEqual(r.termination_reason, TerminationReason.NO_PROGRESS)
        self.assertEqual(r.regions_started, (0,))
        self.assertEqual(r.regions_completed, (0,))
        self.assertEqual(r.observation_count, 1)
        self.assertEqual(r.distance_traveled, 0)

    def test_single_cell_can_continue_elsewhere(self):
        # Zero-distance first sweep does not prevent selection of another region.
        r = self.run_episode(prior=np.full((2,2), .25), target=(1,1), pd=0,
                             policy=RecordingStrategy((0,1)), budget=1)
        self.assertEqual(r.regions_completed, (0,1))
        self.assertEqual(r.observation_count, 2)
        self.assertEqual(r.distance_traveled, 1)

    def test_revisit_after_leaving(self):
        # Returning to an earlier cell after movement is a new observation opportunity.
        r = self.run_episode(prior=np.full((2,2), .25), target=(1,1), pd=0,
                             policy=RecordingStrategy((0,1)), budget=2)
        self.assertEqual(r.regions_completed, (0,1,0))
        self.assertEqual([o.position for o in r.observations], [(0,0),(0,1),(0,0)])
        self.assertEqual(r.region_revisits, 1)

    def test_hit_at_entry_with_exact_transit_budget(self):
        # A hit at the shared entry takes precedence over exhausted transit budget.
        r = self.run_episode(start=(2,2), target=(0,0), pd=1, budget=np.sqrt(8))
        self.assertTrue(r.success)
        self.assertEqual(r.remaining_budget, 0)
        self.assertEqual(r.observations[-1].phase, 'sweep')
        self.assertEqual(r.interrupted_region, 0)

    def test_immediate_multi_cell_revisit(self):
        # A real resweep is permitted and pays return transit and sweep costs.
        r = self.run_episode(budget=7, pd=0)
        self.assertEqual(r.regions_completed, (0,0))
        self.assertEqual(r.immediate_revisits, 1)
        self.assertEqual(r.transit_distance, 1)
        self.assertEqual(r.sweep_distance, 6)
        self.assertEqual(r.observation_count, 8)


    def test_impossible_observation(self):
        # Preserve the physical miss and last consistent posterior on zero likelihood.
        prior = np.zeros((4,4)); prior[0,0] = 1
        r = self.run_episode(prior=prior, pd=1)
        self.assertEqual(r.termination_reason, TerminationReason.IMPOSSIBLE_OBSERVATION)
        self.assertEqual(r.observation_count, 1)
        self.assertEqual(r.bayesian_update_count, 0)
        self.assertEqual(r.interrupted_region, 0)
        np.testing.assert_array_equal(r.final_belief, prior)

    def test_sequential_updates(self):
        # Each stored interval posterior matches explicit Bayes after that observation.
        r = self.run_episode(belief_snapshot_interval=1)
        reference = r.initial_belief.copy()
        intervals = [s for s in r.belief_history if s.reason == 'interval']
        for o, s in zip(r.observations, intervals):
            reference = explicit_update(reference, o.position, .8)
            np.testing.assert_allclose(s.belief, reference)
        self.assertEqual(len(intervals), 4)

    def test_fixed_prior(self):
        # A fixed policy senses but never updates its operational map.
        r = self.run_episode(policy=FixedRankedStrategy())
        self.assertEqual(r.bayesian_update_count, 0)
        self.assertGreater(r.observation_count, 0)
        np.testing.assert_array_equal(r.final_belief, r.initial_belief)

    def test_adaptive_replans(self):
        # The highest initial one-cell region loses mass and another is selected.
        prior = np.array([[.5,.3],[.1,.1]])
        r = self.run_episode(prior=prior, target=(1,1), budget=1,
                             policy=AdaptiveGreedyStrategy())
        self.assertEqual(r.regions_completed, (0,1))
        self.assertEqual(r.bayesian_update_count, 2)

    def test_decision_boundaries(self):
        # Policies receive only restricted views and decide after complete sweeps.
        policy = RecordingStrategy((0,1))
        r = self.run_episode(policy=policy, budget=9)
        self.assertEqual(len(policy.resets), 1)
        self.assertEqual([v.completed_sweeps for v in policy.views], [0,1,2])
        self.assertTrue(all(type(v) is StrategyView for v in policy.views + policy.resets))
        self.assertEqual(set(vars(policy.views[0])), {'position','regions','region_probabilities',
                                                     'remaining_budget','completed_sweeps',
                                                     'accessible_region_ids'})
        self.assertEqual(policy.views[0].accessible_region_ids, frozenset(range(4)))
        self.assertEqual(r.regions_completed, (0,1))
        self.assertLess(policy.views[1].region_probabilities[0], .25)

    def test_invalid_region_id(self):
        # Reject malformed policy selections rather than silently redirecting the UAV.
        for bad in (-1,4,True,0.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.run_episode(policy=RecordingStrategy((bad,)))

    def test_no_full_map_materialization(self):
        # With snapshots disabled, sensing and decisions use lazy caches only.
        with patch.object(BeliefMap, 'normalized_map', side_effect=AssertionError):
            r = self.run_episode(policy=AdaptiveGreedyStrategy(), snapshot_after_sweep=False,
                                 budget=8)
        self.assertEqual(r.belief_history, ())
        self.assertGreater(r.bayesian_update_count, 0)

    def test_reproducible_reuse(self):
        # Reusing a simulator resets the fixed policy, state and sensor random stream.
        config = SimulationConfig(regions_per_axis=2, search_budget=20)
        sim = Simulator(config, DetectionModel(.8), FixedRankedStrategy(), 'S2')
        prior = np.full((4,4), 1/16)
        a, b = sim.run(prior, (0,0)), sim.run(prior, (0,0))
        self.assertEqual(a.summary(), b.summary())
        self.assertEqual(a.observations, b.observations)
        self.assertEqual(a.movements, b.movements)
        np.testing.assert_array_equal(prior, np.full((4,4), 1/16))

    def test_floor_once(self):
        # State applies support restoration once, not again in the simulator.
        prior = np.zeros((4,4)); prior[0,0] = 1
        r = self.run_episode(prior=prior, probability_floor=.15)
        self.assertAlmostEqual(r.initial_belief[0,0], .85)
        self.assertAlmostEqual(r.initial_target_probability, .01)

    def test_invalid_target_cells(self):
        # Traversable target-invalid cells are observed but do not update belief.
        mask = np.ones((4,4), dtype=bool); mask[0,0] = False
        r = self.run_episode(prior=mask / mask.sum(), mask=mask, budget=1)
        self.assertEqual(r.observation_count, 2)
        self.assertEqual(r.bayesian_update_count, 1)
        self.assertEqual(r.unique_valid_cells_observed, 1)

    def test_open_grid_flag_equivalence(self):
        # The flag alone must not change continuous costs, paths or sensing.
        a = self.run_episode(start=(2, 3), budget=12)
        b = self.run_episode(start=(2, 3), budget=12, invalid_cells_as_obstacles=True)
        self.assertEqual(a.summary(), b.summary())
        self.assertEqual(a.movements, b.movements)
        self.assertEqual(a.observations, b.observations)
        np.testing.assert_array_equal(a.final_belief, b.final_belief)

    def test_accessibility_at_every_boundary(self):
        # One BFS, full masses, restricted views, and no selection mid-sweep.
        from my_experiments.simulation.pathfinding import reachable_cells
        mask = np.ones((4,4), bool); mask[:,1] = False
        policy = RecordingStrategy((0,2), updates=False)
        with patch('my_experiments.simulation.simulator.reachable_cells', wraps=reachable_cells) as bfs:
            r = self.run_episode(traversable=mask, policy=policy, budget=9, pd=0)
        self.assertEqual(bfs.call_count, 1)
        self.assertEqual(r.regions_completed, (0,2,0,2))
        for v in policy.resets + policy.views:
            self.assertIs(type(v), StrategyView)
            self.assertEqual(v.accessible_region_ids, frozenset({0,2}))
            self.assertEqual(dict(v.region_probabilities), dict.fromkeys(range(4), .25))
        self.assertEqual([v.completed_sweeps for v in policy.views], list(range(4)))

    def test_inaccessible_custom_selection(self):
        # A custom strategy cannot bypass the eligibility filter.
        mask = np.ones((4,4), bool); mask[:,1] = False
        with self.assertRaisesRegex(ValueError, 'inaccessible'):
            self.run_episode(traversable=mask, policy=RecordingStrategy((1,)))

    def test_fixed_and_adaptive_skip(self):
        # Highest mass region is disconnected; neither strategy may choose it.
        mask = np.ones((4,4), bool); mask[:,1] = False
        prior = np.zeros((4,4)); prior[0,3] = .8; prior[0,0] = .2
        for policy in (FixedRankedStrategy(), AdaptiveGreedyStrategy()):
            with self.subTest(policy=type(policy).__name__):
                r = self.run_episode(prior=prior, traversable=mask, policy=policy,
                                     target=(0,3), budget=1, pd=.8)
                self.assertEqual(r.regions_completed, (0,))
                self.assertGreaterEqual(r.final_target_probability, .8)
                self.assertEqual(r.coverage_fraction, 2/16)

    def test_detour_final_required_hit(self):
        # Detour visits future cells; final required cell is not geometric last.
        mask = np.array([[1,0,1],[1,1,1]], bool)
        r = self.run_episode(prior=np.full((2,3),1/6), traversable=mask,
                             target=(0,2), m=1, budget=4, pd=1)
        self.assertEqual(r.trajectory, [(0,0),(1,0),(1,1),(1,2),(0,2)])
        self.assertTrue(r.success)
        self.assertEqual(r.remaining_budget, 0)
        self.assertEqual(r.regions_completed, (0,))
        self.assertEqual(r.bayesian_update_count, 4)

    def test_detour_partial(self):
        # Unaffordable movement does not count as coverage.
        mask = np.array([[1,0,1],[1,1,1]], bool)
        r = self.run_episode(prior=np.full((2,3),1/6), traversable=mask,
                             target=(0,1), m=1, budget=2.5, pd=.8)
        self.assertEqual(r.termination_reason, TerminationReason.BUDGET_EXHAUSTED)
        self.assertEqual(r.completed_sweeps, 0)
        self.assertEqual(r.observation_count, 3)
        self.assertEqual(r.remaining_budget, .5)
        self.assertEqual(r.interrupted_region, 0)

    def test_outside_detour_and_revisits(self):
        # Outside-region detours are sweep observations; revisits update again.
        mask = np.ones((6,6), bool); mask[:3,1] = False
        r = self.run_episode(prior=np.full((6,6),1/36), traversable=mask,
                             target=(0,1), budget=14, pd=.5, belief_snapshot_interval=1)
        self.assertTrue(any(o.position[0]>=3 and o.phase=='sweep' for o in r.observations))
        self.assertGreater(r.observation_count, len(set(o.position for o in r.observations)))
        reference = r.initial_belief.copy()
        for o in r.observations:
            reference = explicit_update(reference, o.position, .5)
        np.testing.assert_allclose(r.final_belief, reference)
        self.assertEqual(r.bayesian_update_count, r.observation_count)

    def test_alternative_entry(self):
        # Blocked geometric entry is replaced; arrival is sensed once as sweep.
        mask = np.ones((4,4), bool); mask[0,0] = False
        r = self.run_episode(traversable=mask, start=(0,2), target=(0,1),
                             budget=1, pd=1, detect_during_transit=False,
                             update_belief_during_transit=False)
        self.assertTrue(r.success)
        self.assertEqual([(o.position,o.phase) for o in r.observations], [((0,1),'sweep')])
        self.assertEqual(r.remaining_budget, 0)

    def test_effective_single_cell_guard(self):
        # A rectangular region with one reachable cell cannot resample for free.
        mask = np.eye(4, dtype=bool)
        r = self.run_episode(traversable=mask, pd=0)
        self.assertEqual(r.termination_reason, TerminationReason.NO_PROGRESS)
        self.assertEqual(r.regions_completed, (0,))
        self.assertEqual(r.observation_count, 1)

    def test_route_errors(self):
        # Both routing exceptions retain the active region and final snapshot.
        from my_experiments.simulation.movement import TransitRouteError
        from my_experiments.simulation.region_sweep import SweepRouteError
        mask = np.ones((4,4), bool); mask[0,1] = False
        for name, error in [('iter_transit_steps',TransitRouteError),
                            ('iter_obstacle_sweep_steps',SweepRouteError)]:
            with self.subTest(name=name), patch('my_experiments.simulation.simulator.'+name, side_effect=error):
                r = self.run_episode(traversable=mask)
                self.assertEqual(r.termination_reason, TerminationReason.ROUTE_FAILURE)
                self.assertEqual(r.summary()['termination_reason'], 'route_failure')
                self.assertEqual(r.interrupted_region, 0)
                self.assertEqual(r.completed_sweeps, 0)
                self.assertEqual(r.belief_history[-1].reason, 'final')

    def test_truncated_sweep_route(self):
        # A planner returning prematurely is not a completed sweep.
        mask = np.ones((4,4), bool); mask[0,1] = False
        with patch('my_experiments.simulation.simulator.iter_obstacle_sweep_steps', return_value=iter(())):
            r = self.run_episode(traversable=mask)
        self.assertEqual(r.termination_reason, TerminationReason.ROUTE_FAILURE)
        self.assertEqual(r.completed_sweeps, 0)

    def test_obstacle_lazy_updates(self):
        # Obstacles do not require full posterior materialization.
        mask = np.ones((4,4), bool); mask[0,1] = False
        with patch.object(BeliefMap, 'normalized_map', side_effect=AssertionError):
            r = self.run_episode(traversable=mask, snapshot_after_sweep=False,
                                 policy=AdaptiveGreedyStrategy(), budget=8)
        self.assertGreater(r.bayesian_update_count, 0)
        self.assertEqual(r.belief_history, ())

    def test_obstacle_impossible_final_miss(self):
        # A zero-likelihood miss on the final required cell retains incomplete status.
        mask = np.array([[1,1],[0,0]], bool)
        prior = np.array([[0.,1.],[0.,0.]])
        r = self.run_episode(prior=prior, traversable=mask, target=(1,1),
                             m=1, budget=1, pd=1)
        self.assertEqual(r.termination_reason, TerminationReason.IMPOSSIBLE_OBSERVATION)
        self.assertEqual(r.observation_count, 2)
        self.assertEqual(r.completed_sweeps, 0)
        np.testing.assert_array_equal(r.final_belief, prior)

    def test_obstacle_transit_budget_and_initial_sensing(self):
        # A* transit stops before an unaffordable step and senses initial occupancy once.
        mask = np.ones((4,4), bool); mask[:3,1] = False
        r = self.run_episode(traversable=mask, start=(0,0), target=(0,3),
                             policy=RecordingStrategy((1,)), budget=2.5)
        self.assertEqual(r.termination_reason, TerminationReason.BUDGET_EXHAUSTED)
        self.assertEqual(r.trajectory, [(0,0),(1,0),(2,0)])
        self.assertEqual([o.position for o in r.observations], r.trajectory)
        self.assertTrue(all(o.phase == 'transit' for o in r.observations))
        self.assertEqual(r.completed_sweeps, 0)

    def test_effective_obstacles_from_target_mask(self):
        # Configured invalid cells block flight, independently of zero prior elsewhere.
        mask = np.ones((4,4), bool); mask[0,1] = False
        r = self.run_episode(prior=mask/mask.sum(), mask=mask,
                             invalid_cells_as_obstacles=True, budget=2, pd=0)
        self.assertNotIn((0,1), r.trajectory)
        self.assertEqual(r.regions_completed, (0,))
        self.assertEqual(r.observation_count, 3)

    def test_hidden_target_independence(self):
        # With detection disabled, changing hidden truth cannot change decisions.
        mask = np.ones((4,4), bool); mask[:,1] = False
        a = self.run_episode(traversable=mask, target=(0,1), pd=0, budget=9,
                             policy=AdaptiveGreedyStrategy())
        b = self.run_episode(traversable=mask, target=(3,3), pd=0, budget=9,
                             policy=AdaptiveGreedyStrategy())
        self.assertEqual(a.movements, b.movements)
        self.assertEqual(a.regions_started, b.regions_started)
        np.testing.assert_array_equal(a.final_belief, b.final_belief)

    def test_outside_detour_hit_incomplete(self):
        # A hit outside the selected region interrupts rather than completes it.
        mask = np.ones((6,6), bool); mask[:3,1] = False
        r = self.run_episode(prior=np.full((6,6),1/36), traversable=mask,
                             target=(3,0), budget=20, pd=1)
        self.assertTrue(r.success)
        self.assertEqual(r.observations[-1].phase, 'sweep')
        self.assertEqual(r.completed_sweeps, 0)
        self.assertEqual(r.interrupted_region, 0)


if __name__ == '__main__':
    unittest.main()
