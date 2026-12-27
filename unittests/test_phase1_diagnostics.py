"""Checks for compact matched decision diagnostics."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.game_plan_3.controls import make_control
from adaptive_uav_sar.game_plan_3.decision_diagnostics import (
    DecisionRecorder, PAIRS, first_divergence, summarize_flight)
from adaptive_uav_sar.search_strategies.adaptive_greedy import AdaptiveGreedyStrategy
from adaptive_uav_sar.search_strategies.fixed_rank import FixedRankedStrategy
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.simulation.simulator import Simulator


def grid(masses):
    return np.kron(np.array(masses).reshape(2, 2), np.ones((2, 2)) / 4)


def run(policy, name, *, prior=None, budget=45, target=(3, 3), seed=1017, mask=None):
    cfg = SimulationConfig(regions_per_axis=2, start_position=(0, 0),
                           search_budget=budget, random_seed=seed, snapshot_after_sweep=False)
    if prior is None:
        prior = grid([.4, .3, .2, .1])
    return Simulator(cfg, DetectionModel(.8), policy, name).run(
        prior, target, uav_traversable_mask=mask)


def trace(name, **kwargs):
    recorder = DecisionRecorder(name)
    return summarize_flight('example', recorder, run(recorder, name, **kwargs))


class TestRecording(unittest.TestCase):
    def test_physical_parity_all_five(self):
        for name in ('S2', 'S3', 'C-A', 'C-B', 'C-C'):
            for args in ({}, dict(budget=2), dict(seed=42, target=(1, 1), budget=2)):
                with self.subTest(policy=name, options=args):
                    original = (FixedRankedStrategy() if name == 'S2' else
                                AdaptiveGreedyStrategy() if name == 'S3' else make_control(name))
                    before = run(original, name, **args)
                    rec = DecisionRecorder(name)
                    after = run(rec, name, **args)
                    for field in ('regions_started', 'regions_completed', 'movements',
                                  'observations', 'termination_reason', 'distance_traveled',
                                  'region_history', 'belief_checkpoints', 'bayesian_update_count'):
                        self.assertEqual(getattr(before, field), getattr(after, field))
                    self.assertEqual(len(rec.decisions), len(after.regions_started))
                    self.assertEqual(rec.updates_belief, original.updates_belief)

    def test_one_call_per_query_and_reset(self):
        rec = DecisionRecorder('C-A')
        with patch.object(rec.policy, 'select_region', wraps=rec.policy.select_region) as spy:
            flight = run(rec, 'C-A')
            self.assertEqual(spy.call_count, len(flight.regions_started))
        run(rec, 'C-A', budget=2)
        self.assertEqual(len(rec.decisions), 1)
        view, selected = rec.decisions[0]
        self.assertEqual(rec.select_region(view), selected)
        self.assertEqual(len(rec.decisions), 1)
        self.assertFalse(hasattr(view, 'target_position'))

    def test_launch_and_zero_cost_repeat(self):
        t = trace('C-C', prior=np.array([[.7, .2], [.1, 0]]), target=(1, 1))
        self.assertEqual(t.terminal[1], 'no_progress')
        self.assertEqual([p[2] for p in t.prefixes], [0, 1])
        self.assertEqual(len(t.decisions), 2)

    def test_no_full_result_retained(self):
        t = trace('C-B')
        self.assertFalse(hasattr(t, 'observations'))
        self.assertFalse(hasattr(t, 'movements'))
        self.assertEqual(len(t.prefixes), len(t.decisions))
        self.assertTrue(all(len(v.region_probabilities) == 4 for v, _ in t.decisions))

    def test_reject_unknown_policy(self):
        with self.assertRaises(ValueError):
            DecisionRecorder('C-D')


class TestComparisons(unittest.TestCase):
    def test_all_planned_pairs_json(self):
        self.assertEqual(len(set(PAIRS)), 5)
        flights = {n: trace(n) for pair in PAIRS for n in pair}
        for a, b in PAIRS:
            row = first_divergence(flights[a], flights[b])
            self.assertNotEqual(row['status'], 'physical_mismatch')
            json.dumps(row, allow_nan=False)

    def test_cycle_prevents_immediate_repeat(self):
        row = first_divergence(trace('C-C'), trace('C-A'))
        self.assertEqual(row['decision'], 2)
        self.assertEqual(row['completed_by_region'], [1, 0, 0, 0])
        self.assertEqual(row['observation_count'], 4)
        self.assertEqual(row['movement_count'], 3)
        self.assertEqual(row['distance_used'], 3)
        self.assertEqual(row['remaining_budget'], 42)
        self.assertEqual(row['left_choice']['selected'], 0)
        self.assertEqual(row['right_choice']['deciding_field'], 'eligibility')
        self.assertEqual(row['right_choice']['eligible'], [1, 2, 3])

    def test_bayesian_revisit(self):
        p = grid([.9, .05, .03, .02])
        row = first_divergence(trace('S3', prior=p), trace('C-B', prior=p))
        self.assertEqual(row['decision'], 2)
        self.assertEqual(row['left_choice']['scores'], row['right_choice']['scores'])
        self.assertEqual(row['right_choice']['deciding_field'], 'eligibility')

    def test_s2_uses_launch_position(self):
        p = grid([.5, .2, .2, .1])
        row = first_divergence(trace('C-A', prior=p), trace('S2', prior=p))
        self.assertEqual(row['decision'], 2)
        self.assertEqual(row['left_choice']['ranking_position'], (1, 0))
        self.assertEqual(row['left_choice']['deciding_field'], 'entry_distance')
        self.assertEqual(row['right_choice']['ranking_position'], (0, 0))
        self.assertEqual(row['right_choice']['deciding_field'], 'region_id')

    def test_close_masses_are_flagged_without_rounding(self):
        p = grid([.4, .39999999999999, .15, .05000000000001])
        row = first_divergence(trace('S3', prior=p), trace('C-C', prior=p))
        self.assertEqual(row['right_choice']['selected'], 0)
        self.assertEqual(row['right_choice']['deciding_field'], 'regional_mass')
        self.assertTrue(row['right_choice']['near_tie'])

    def test_s2_ranking_restarts_after_complete_cycle(self):
        # The launch position favors 0. From the end of the last
        # sweep, 3 is closer. Both must be eligible again at decision 5.
        p = grid([.35, .1, .2, .35])
        row = first_divergence(trace('C-A', prior=p), trace('S2', prior=p))
        self.assertEqual(row['decision'], 5)
        self.assertEqual(row['completed_by_region'], [1, 1, 1, 1])
        self.assertEqual(row['left_choice']['eligible'], [0, 1, 2, 3])
        self.assertEqual(row['left_choice']['selected'], 3)
        self.assertEqual(row['right_choice']['selected'], 0)

    def test_transit_changes_mass(self):
        p = np.zeros((4, 4))
        p[0, 0] = p[1, 1] = .125
        p[0, 2], p[2, 0], p[2, 2] = .2, .1, .45
        row = first_divergence(trace('C-B', prior=p), trace('C-A', prior=p))
        self.assertEqual(row['decision'], 2)
        self.assertEqual(row['observation_count'], 6)
        self.assertEqual(row['left_choice']['selected'], 1)
        self.assertEqual(row['right_choice']['selected'], 0)
        self.assertEqual(row['left_choice']['deciding_field'], 'regional_mass')

    def test_same_until_hit_or_partial_sweep(self):
        for args in [dict(target=(0, 0), seed=42), dict(budget=2)]:
            row = first_divergence(trace('C-C', **args), trace('C-A', **args))
            self.assertEqual(row['status'], 'identical_through_termination')
            self.assertEqual(row['shared_choices'], 1)

    def test_inaccessible_regions_still_have_scores(self):
        mask = np.ones((4, 4), dtype=bool)
        mask[:, 2:] = False
        args = dict(mask=mask, target=(3, 1))
        row = first_divergence(trace('C-C', **args), trace('C-A', **args))
        self.assertEqual(row['right_choice']['eligible'], [2])
        self.assertEqual(len(row['right_choice']['scores']), 4)

    def test_mismatched_inputs_rejected(self):
        a = trace('S2')
        for b in (trace('S3', seed=42), trace('S3', target=(1, 1)),
                  trace('S3', prior=grid([.1, .2, .3, .4])), replace(a, map_id='other')):
            with self.assertRaises(ValueError):
                first_divergence(a, b)

    def test_corrupted_prefix_preempts_policy_explanation(self):
        rec = DecisionRecorder('C-C')
        r = run(rec, 'C-C')
        bad_move = replace(r.movements[0], phase='transit')
        bad_obs = replace(r.observations[0], detected=True)
        for altered in (replace(r, movements=(bad_move,) + r.movements[1:]),
                        replace(r, observations=(bad_obs,) + r.observations[1:])):
            row = first_divergence(summarize_flight('example', rec, altered), trace('C-A'))
            self.assertEqual(row['status'], 'physical_mismatch')

    def test_unequal_stops_are_flagged(self):
        t = trace('S2')
        for other in (replace(t, decisions=t.decisions[:-1]), replace(t, terminal=())):
            self.assertEqual(first_divergence(t, other)['status'], 'physical_mismatch')


if __name__ == '__main__':
    unittest.main()
