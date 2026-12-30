"""Step 2.4 tests. Only small synthetic fixtures, no historical files required."""
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.exact_evaluation.trajectory import build_all_miss_trajectory
from scripts.game_plan_3 import phase2_sampling as mc
from scripts.game_plan_3 import phase2_validation as v


class SensorSamples(unittest.TestCase):
    def test_philox_trial_frequencies(self):
        # Reproduce the same rounds with individual stream identities.
        rng = np.random.Generator(np.random.Philox(17))
        active = list(range(300))
        actual = {}
        j = 0
        while active:
            j += 1
            remaining = []
            for i in active:
                if rng.random() >= .8:
                    remaining.append(i)
            actual[j] = len(active) - len(remaining)
            active = remaining
        self.assertEqual(actual, mc.sample_histogram(300, 17))
        self.assertEqual(sum(actual.values()), 300)

    def test_reject_empty_sample(self):
        with self.assertRaises(ValueError):
            mc.sample_histogram(0)

    def test_historical_rng(self):
        self.assertEqual([mc.first_hit(i) for i in (1000, 1025, 1028, 1029, 1017)],
                         [1, 2, 2, 3, 4])

    def test_bounds(self):
        self.assertAlmostEqual(mc.bound(1000000), .0016276236307187293)
        self.assertAlmostEqual(mc.bound(200, 8), np.sqrt(np.log(1600)/400))
        self.assertGreater(mc.bound(200, 8), mc.bound(200))

    def test_missing_attempt_inside_support(self):
        self.assertAlmostEqual(mc.cdf_error({1: 80, 3: 20}), .16)

    def test_failure_penalty(self):
        self.assertEqual(mc.predict((5, 12), 3), (False, 2, 20000))
        self.assertEqual(mc.predict((), 1), (False, 0, 20000))

    def test_empirical_means_by_hand(self):
        r = mc.empirical((0, 5000), {1: 4, 2: 3, 4: 3})
        self.assertEqual(r["distance"], 7500)
        self.assertEqual(r["by_5000"], .7)
        self.assertEqual(r["first"], .4)
        self.assertEqual(r["later"], .3)
        self.assertAlmostEqual(r["attempts"], 1.6)
        self.assertEqual(r["auc"], .625)

    def test_hit_at_budget_preserves_success(self):
        r = mc.empirical((20000,), {1: 1, 2: 1})
        self.assertEqual(r["distance"], 20000)
        self.assertEqual(r["by_20000"], .5)
        self.assertEqual(r["by_15000"], 0)

    def test_exactly_weighted_fixture(self):
        times = (2000, 7000, 12000)
        sample = mc.empirical(times, {1: 100, 2: 20, 3: 4, 4: 1})
        checks = list(mc.compare(times, sample, 1e-12))
        self.assertEqual(len(checks), 11)
        self.assertTrue(all(r["passed"] for r in checks))

    def test_reject_miscalibrated_stream(self):
        checks = list(mc.compare((5000,), {"detection": .5}, .001))
        self.assertFalse(checks[0]["passed"])

    def test_simultaneous_metric_limits(self):
        times = (10, 20, 30, 40)
        checks = {r["metric"]:r["limit"] for r in mc.compare(times, mc.analytical(times), .01)}
        self.assertEqual(checks["distance"], 200)
        self.assertEqual(checks["attempts"], .03)
        self.assertEqual(checks["later"], .02)

    def test_case_selection_and_independent_blocks(self):
        cases = {}
        for name, pairs in {"S2": [(1, 2), (1, 2, 3)], "S6": [(3,), (4,)],
                            "C-B": [(5, 6), (10,)], "S3": [(), (15000,)]}.items():
            for i, times in enumerate(pairs):
                cases["C0", name, (i, i)] = dict(times=times, phase="transit", zero=i == 0)
        result = mc.select_cases(cases)
        self.assertEqual(result, mc.select_cases(dict(reversed(list(cases.items())))))
        self.assertEqual(len({c["key"] for c in result}), 8)
        seeds = {s for c in result for s in range(c["start"], c["start"] + c["n"])}
        self.assertEqual(len(seeds), 1600)
        self.assertFalse(seeds.intersection(v.SEEDS + (mc.SAMPLE_SEED,)))

    def test_missing_role_fails(self):
        with self.assertRaises(ValueError):
            mc.select_cases({})


class HistoricalChecks(unittest.TestCase):
    def setUp(self):
        self.schedule = dict(times=(0., 50.), indices=[1, 51], end=19999.8, observations=19000)
        self.row = dict(success="True", termination_reason="detected",
                        target_cell_observation_count="2", observation_count="51",
                        distance_traveled="50", distance_to_detection="50",
                        first_target_cell_observation_distance="0", penalized_distance="50")
        self.checks = {d: "True" for d in mc.DEADLINES}

    def test_successful_replay(self):
        self.assertEqual(v.replay(self.schedule, 2, self.row, self.checks, "test"), 0)

    def test_stopping_distance_and_penalty_differ(self):
        row = dict(self.row, success="False", termination_reason="budget_exhausted",
                   observation_count="19000", distance_traveled="19999.8",
                   distance_to_detection="", penalized_distance="20000")
        self.assertEqual(v.replay(self.schedule, 3, row, None, "test"), 0)
        with self.assertRaises(ValueError):
            v.replay(self.schedule, 3, dict(row, penalized_distance=19999.8), None, "test")

    def test_checkpoint_mismatch(self):
        self.checks[5000] = "False"
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            v.replay(self.schedule, 2, self.row, self.checks, "test")

    def test_wrong_attempt_count(self):
        with self.assertRaisesRegex(ValueError, "target_cell"):
            v.replay(self.schedule, 2, dict(self.row, target_cell_observation_count=1),
                     None, "test")

    def test_distance_tolerance_is_absolute(self):
        self.assertTrue(v.close(20000, 20000-1e-9))
        self.assertFalse(v.close(20000, 20000-1e-7))

    def test_s6_alias_requires_identity_and_values(self):
        row = dict(self.row, result_available="True", execution_status="completed",
                   source_episode_id="a")
        refs = {}
        self.assertEqual(v.add_s6(refs, "key", row), 0)
        self.assertEqual(v.add_s6(refs, "key", row), 1)
        for change in [dict(source_episode_id="b"), dict(distance_traveled=21)]:
            with self.assertRaises(ValueError):
                v.add_s6(refs, "key", dict(row, **change))

    def test_changed_archive_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "summary.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "summary"):
                v.archive(root, root)


class PhysicalChecks(unittest.TestCase):
    def setUp(self):
        self.config = SimulationConfig(regions_per_axis=2, search_budget=80,
                                       start_position=(0, 0), random_seed=1017)
        self.prior = np.full((4, 4), 1/16)
        self.arrays = self.prior, None, None

    def test_placeholders(self):
        cells = {(0, 0), (0, 1), (1, 0), (1, 1)}
        a = np.array([[.2, .3], [.5, 0.]])
        self.assertEqual(v.placeholders(a, cells), [(1, 0), (0, 0), (1, 1)])
        self.assertEqual(len(set(v.placeholders(self.prior, cells))), 3)

    def pair(self, name):
        return (v.fly(self.config, self.arrays, name, (0, 0), v._AllMissSensor(.8), 1017),
                v.fly(self.config, self.arrays, name, (0, 0), DetectionModel(.8), 1017))

    def test_all_six_prefixes(self):
        for name in v.INITIAL + v.EXTEND:
            (r, views), (flight, public) = self.pair(name)
            v.prefix(r, flight, views, public, name)

    def test_new_controls_match_diagnostic_builder(self):
        for name in v.EXTEND:
            (r, views), _ = self.pair(name)
            t = build_all_miss_trajectory(name, self.config, self.prior, p_assumed=.8,
                                           placeholder_target=(3, 3))
            v.prefix(t.result, r, views, None, name)
            self.assertEqual(r.bayesian_update_count, 0)

    def test_changed_observation_is_detected(self):
        (r, views), (f, public) = self.pair("S3")
        altered = replace(f.observations[0], position=(2, 2))
        with self.assertRaisesRegex(ValueError, "observation 0"):
            v.prefix(r, replace(f, observations=(altered,) + f.observations[1:]),
                     views, public, "S3")

    def test_wrong_public_mass_is_detected(self):
        (r, views), (f, public) = self.pair("C-B")
        public[0] = replace(public[0], region_probabilities={0: 1.})
        with self.assertRaisesRegex(ValueError, "belief"):
            v.prefix(r, f, views, public, "C-B")
