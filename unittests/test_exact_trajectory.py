"""Step 2.3 integration checks using the unmodified production simulator."""

from dataclasses import replace
from math import sqrt
import unittest

import numpy as np

from adaptive_uav_sar.exact_evaluation.trajectory import (
    AllMissTrajectory, build_all_miss_trajectory,
)
from adaptive_uav_sar.game_plan_3.controls import make_control
from adaptive_uav_sar.search_strategies.adaptive_greedy import AdaptiveGreedyStrategy
from adaptive_uav_sar.search_strategies.conventional_coverage import ConventionalCoverageStrategy
from adaptive_uav_sar.search_strategies.fixed_rank import FixedRankedStrategy
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.simulation.results import TerminationReason
from adaptive_uav_sar.simulation.simulator import Simulator


POLICIES = {"S2": FixedRankedStrategy, "S6": ConventionalCoverageStrategy,
            "S3": AdaptiveGreedyStrategy, "C-B": lambda: make_control("C-B")}
PRIOR = np.kron([[.4, .3], [.2, .1]], np.ones((2, 2)) / 4)
CONFIG = SimulationConfig(regions_per_axis=2, start_position=(0, 0),
                          search_budget=120, random_seed=1017,
                          belief_snapshot_interval=1, snapshot_after_sweep=False)


def route(name="S3", config=CONFIG, target=(0, 0), prior=PRIOR, p=.8, **masks):
    return build_all_miss_trajectory(name, config, prior, p_assumed=p,
                                     placeholder_target=target, **masks)


def ordinary(name, config, target):
    return Simulator(config, DetectionModel(.8), POLICIES[name](), name).run(PRIOR, target)


def physical(result):
    # Omit target-specific metadata and the final hit flag.
    return [(o.index, o.position, o.phase, o.total_distance) for o in result.observations]


def snapshots(result):
    return {s.observation_count: s.belief for s in result.belief_history
            if s.reason == "interval"}


class TestAllMissTrajectory(unittest.TestCase):
    def test_seed_1017_prefix_through_fourth_attempt(self):
        for name in POLICIES:
            with self.subTest(policy=name):
                flight = ordinary(name, CONFIG, (0, 0))
                diagnostic = route(name)
                full = diagnostic.result
                self.assertTrue(flight.success)
                self.assertEqual(flight.target_cell_observation_count, 4)
                self.assertEqual(flight.distance_traveled, diagnostic.distances((0, 0))[3])
                self.assertEqual(flight.movements, full.movements[:len(flight.movements)])
                self.assertEqual(physical(flight), physical(full)[:len(flight.observations)])
                self.assertEqual(flight.regions_started,
                                 full.regions_started[:len(flight.regions_started)])
                for a, b in zip(flight.region_history, full.region_history):
                    self.assertEqual(a.probability_at_selection, b.probability_at_selection)
                    self.assertEqual(a.selection_distance, b.selection_distance)
                sampled, forced = snapshots(flight), snapshots(full)
                # The hit itself must NOT receive a negative update in ordinary flight.
                self.assertGreater(len(sampled), 3)
                for i in range(1, len(flight.observations)):
                    np.testing.assert_array_equal(sampled[i], forced[i])

    def test_placeholder_independence(self):
        for name in POLICIES:
            with self.subTest(policy=name):
                a = route(name).result
                b = route(name, target=(3, 3)).result
                self.assertNotEqual(a.observations[0].detection_probability,
                                    b.observations[0].detection_probability)
                self.assertEqual(a.movements, b.movements)
                self.assertEqual(physical(a), physical(b))
                self.assertEqual(a.region_history, b.region_history)
                self.assertEqual(a.bayesian_update_count, b.bayesian_update_count)
                self.assertGreater(len(a.belief_history), 1)
                self.assertEqual(len(a.belief_history), len(b.belief_history))
                for x, y in zip(a.belief_history, b.belief_history):
                    np.testing.assert_array_equal(x.belief, y.belief)

    def test_seed_independence(self):
        for name in POLICIES:
            a = route(name).result
            b = route(name, replace(CONFIG, random_seed=1000)).result
            self.assertEqual(a.region_history, b.region_history)
            self.assertEqual(a.observations, b.observations)

    def test_negative_likelihood_at_empty_launch_cell(self):
        for name in ("S3", "C-B"):
            r = route(name, target=(3, 3)).result
            self.assertEqual(r.sensor.P_D, .8)
            self.assertFalse(any(o.detected for o in r.observations))
            self.assertEqual(r.bayesian_update_count, len(r.observations))
            expected = PRIOR.copy()
            expected[0, 0] *= .2
            np.testing.assert_allclose(snapshots(r)[1], expected / expected.sum())

    def test_frozen_policies_stay_frozen(self):
        for name in ("S2", "S6"):
            r = route(name).result
            self.assertEqual(r.bayesian_update_count, 0)
            np.testing.assert_allclose(r.belief_history[-1].belief, PRIOR)

    def test_normal_sensor_unchanged(self):
        config = replace(CONFIG, random_seed=1000)
        a = ordinary("S3", config, (0, 0))
        self.assertTrue(a.success)
        self.assertEqual(a.distance_traveled, 0)
        self.assertFalse(route(config=config).result.success)
        self.assertEqual(a.observations, ordinary("S3", config, (0, 0)).observations)

    def test_transit_entry_and_budget_endpoint(self):
        c = replace(CONFIG, start_position=(2, 2), search_budget=sqrt(8))
        t = route(config=c)
        self.assertEqual([o.phase for o in t.result.observations],
                         ["transit", "transit", "sweep"])
        self.assertEqual(t.distances((2, 2)), (0.,))
        self.assertEqual(t.distances((1, 1)), (sqrt(2),))
        self.assertEqual(t.distances((0, 0)), (c.search_budget,))
        r = t.evaluate((0, 0), p_true=.8, checkpoints=[2, c.search_budget])
        self.assertEqual(r.detection_by, ((2, 0), (c.search_budget, .8)))
        self.assertAlmostEqual(r.expected_penalized_distance, c.search_budget)

    def test_transit_controls(self):
        c = replace(CONFIG, start_position=(2, 2), search_budget=sqrt(8),
                    update_belief_during_transit=False)
        enabled = route(config=c)
        disabled = route(config=replace(c, detect_during_transit=False))
        self.assertEqual(enabled.result.bayesian_update_count, 1)
        self.assertEqual(len(enabled.result.observations), 3)
        self.assertEqual(disabled.distances((1, 1)), ())
        self.assertEqual(len(disabled.result.observations), 1)
        self.assertEqual(enabled.result.movements, disabled.result.movements)

    def test_unaffordable_step_and_unobserved_cell(self):
        c = replace(CONFIG, search_budget=1.5)
        t = route(config=c)
        self.assertEqual(t.result.distance_traveled, 1)
        self.assertEqual(t.result.regions_completed, ())
        self.assertEqual(t.result.interrupted_region, 0)
        self.assertEqual(t.distances((3, 3)), ())
        self.assertEqual(t.evaluate((3, 3), p_true=.8).expected_penalized_distance, 1.5)
        self.assertEqual(ordinary("S3", c, (3, 3)).movements, t.result.movements)

    def test_every_schedule_matches_logged_events(self):
        t = route()
        for cell in np.ndindex(PRIOR.shape):
            self.assertEqual(t.distances(cell), tuple(o.total_distance
                             for o in t.result.observations if o.position == cell))
        self.assertGreater(len(t.distances((0, 0))), 1)

    def test_scoring_does_not_change_likelihood(self):
        t = route()
        self.assertEqual(t.evaluate((0, 0), p_true=0).detection_probability, 0)
        self.assertEqual(t.evaluate((0, 0), p_true=1).expected_penalized_distance, 0)
        self.assertEqual(t.result.sensor.P_D, .8)

    def test_zero_support_still_observable(self):
        prior = PRIOR.copy()
        prior[0, 0] = 0
        prior /= prior.sum()
        t = route("S6", prior=prior)
        self.assertEqual(t.distances((0, 0))[0], 0)
        self.assertGreater(t.evaluate((0, 0), p_true=.8).detection_probability, 0)

    def test_masks_and_invalid_cells(self):
        valid = np.ones_like(PRIOR, dtype=bool)
        valid[0, 1] = False
        accessible = np.ones_like(valid)
        accessible[:, 2:] = False
        prior = PRIOR * valid
        t = route("C-B", prior=prior / prior.sum(), target_valid_mask=valid,
                  uav_traversable_mask=accessible)
        self.assertEqual(set(t.result.regions_started), {0, 2})
        self.assertEqual(t.distances((3, 3)), ())
        for cell in ((0, 1), (-1, 0), (0, 4), (True, 1), (1,)):
            with self.assertRaises(ValueError):
                t.distances(cell)

    def test_reject_unverified_policy(self):
        with self.assertRaises(ValueError):
            route("unknown")

    def test_reject_forced_certain_miss(self):
        with self.assertRaisesRegex(ValueError, "perfect"):
            route(p=1)

    def test_no_progress_is_not_a_complete_schedule(self):
        with self.assertRaisesRegex(RuntimeError, "no_progress"):
            route("S6", replace(CONFIG, regions_per_axis=1), prior=np.ones((1, 1)))

    def test_reject_sampled_history_even_if_unsuccessful(self):
        flight = ordinary("S2", replace(CONFIG, search_budget=1), (3, 3))
        self.assertFalse(flight.success)
        with self.assertRaises(ValueError):
            AllMissTrajectory(flight)

    def test_reject_abnormal_termination(self):
        full = route().result
        for reason in (TerminationReason.ROUTE_FAILURE, TerminationReason.IMPOSSIBLE_OBSERVATION):
            with self.assertRaisesRegex(RuntimeError, reason.value):
                AllMissTrajectory(replace(full, termination_reason=reason))
