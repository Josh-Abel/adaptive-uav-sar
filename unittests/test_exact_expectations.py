"""Independent checks for Game Plan 3 Step 2.2. No simulator or RNG required."""

from itertools import product
from math import inf, nan, nextafter
import unittest

from adaptive_uav_sar.exact_evaluation import evaluate_schedule


def score(times, p=0.8, checkpoints=()):
    return evaluate_schedule(times, p_true=p, budget=20000, checkpoints=checkpoints)


class TestExactExpectations(unittest.TestCase):
    def close(self, actual, expected):
        self.assertAlmostEqual(actual, expected, delta=1e-12)

    def test_hand_calculations(self):
        for times, prob, cost in [
            ([], 0, 20000),
            ([0], .8, 4000),
            ([2000], .8, 5600),
            ([2000, 7000], .96, 3520),
            ([2000, 7000, 12000], .992, 3264),
            ([12000, 15000, 18000], .992, 12736),
            ([20000], .8, 20000),
        ]:
            with self.subTest(times=times):
                result = score(times)
                self.close(result.detection_probability, prob)
                self.assertAlmostEqual(result.expected_penalized_distance, cost, delta=1e-8)
                self.close(result.normalized_auc, 1 - cost / 20000)

    def test_no_opportunities(self):
        for p in (0, .8, 1):
            r = score([], p, [0, 20000])
            self.assertEqual(r.failure_probability, 1)
            self.assertEqual(r.expected_attempts, 0)
            self.assertEqual(r.first_hit_probability, 0)
            self.assertEqual(r.later_hit_probability, 0)
            self.assertEqual(r.detection_by, ((0, 0), (20000, 0)))

    def test_zero_probability(self):
        r = score([0, 30, 20000], 0)
        self.assertEqual(r.expected_attempts, 3)
        self.assertEqual(r.expected_penalized_distance, 20000)
        self.assertEqual(r.detection_probability, 0)

    def test_perfect_sensor(self):
        r = score([12, 15], 1, [11, 12])
        self.assertEqual(r.expected_penalized_distance, 12)
        self.assertEqual(r.expected_attempts, 1)
        self.assertEqual(r.detection_by, ((11, 0), (12, 1)))

    def test_first_and_later_hits(self):
        r = score([1, 2, 3])
        self.close(r.first_hit_probability, .8)
        self.close(r.later_hit_probability, .192)
        self.close(r.failure_probability, .008)

    def test_available_vs_realized(self):
        r = score([1, 2, 3, 4])
        self.assertEqual(r.available_attempts, 4)
        self.close(r.expected_attempts, 1.248)

    def test_phase1_deadlines(self):
        r = score([2000, 7000, 12000], checkpoints=range(5000, 20001, 5000))
        self.assertEqual(len(r.detection_by), 4)
        for (_, prob), expected in zip(r.detection_by, [.8, .96, .992, .992]):
            self.close(prob, expected)

    def test_inclusive_deadlines_and_order(self):
        before = nextafter(20000., 0.)
        r = score(iter([0, 20000]), .5, iter([20000, before, 0, 0]))
        self.assertEqual(r.detection_by, ((20000, .75), (before, .5), (0, .5), (0, .5)))
        self.close(r.normalized_auc, .5)

    def test_distinct_trials_at_equal_distance(self):
        r = score([5, 5], .5, [4, 5])
        self.assertEqual(r.detection_by, ((4, 0), (5, .75)))

    def test_tiny_probability(self):
        r = score([1, 2], 1e-20)
        self.assertAlmostEqual(r.detection_probability, 2e-20, delta=1e-34)
        self.assertAlmostEqual(r.later_hit_probability, 1e-20, delta=1e-34)

    def test_long_schedule(self):
        r = score(range(20001))
        self.close(r.expected_attempts, 1.25)
        self.close(r.expected_penalized_distance, .25)
        self.close(r.detection_probability, 1)

    def test_small_failure_tail(self):
        self.assertAlmostEqual(score(range(30)).failure_probability, .2**30, delta=1e-33)

    def test_enumerate_independent_trials(self):
        # Enumerate even the unused outcomes after a hit. Each complete
        # sequence contributes its probability to the first stopping event.
        for k, p in product(range(7), [0., .125, .5, .8, 1.]):
            times = (0, 1.25, 3, 7, 8, 10)[:k]
            r = evaluate_schedule(times, p_true=p, budget=10, checkpoints=[3])
            success = attempts = cost = first = later = by_three = 0.
            for bits in product((False, True), repeat=k):
                weight = 1.
                for bit in bits:
                    weight *= p if bit else 1 - p
                if any(bits):
                    j = bits.index(True)
                    success += weight
                    attempts += weight * (j + 1)
                    cost += weight * times[j]
                    first += weight * (j == 0)
                    later += weight * (j > 0)
                    by_three += weight * (times[j] <= 3)
                else:
                    cost += weight * 10
                    attempts += weight * k
            with self.subTest(k=k, p=p):
                self.close(r.detection_probability, success)
                self.close(r.failure_probability, 1 - success)
                self.close(r.expected_attempts, attempts)
                self.close(r.expected_penalized_distance, cost)
                self.close(r.normalized_auc, 1 - cost / 10)
                self.close(r.first_hit_probability, first)
                self.close(r.later_hit_probability, later)
                self.close(r.detection_by[0][1], by_three)

    def test_invalid_probability(self):
        for p in [-.01, 1.01, nan, inf]:
            with self.assertRaises(ValueError):
                score([], p)

    def test_invalid_budget(self):
        for b in [0, -1, inf, nan]:
            with self.assertRaises(ValueError):
                evaluate_schedule([], p_true=.8, budget=b)

    def test_out_of_order(self):
        with self.assertRaises(ValueError):
            score([8, 7])

    def test_invalid_distances(self):
        for d in [-1, nextafter(20000., inf), inf, nan]:
            with self.assertRaises(ValueError):
                score([d])
            with self.assertRaises(ValueError):
                score([], checkpoints=[d])

    def test_non_numeric_and_boolean_inputs(self):
        for value in [True, False, None, '0.8', 1j]:
            with self.assertRaises(TypeError):
                score([value])
            with self.assertRaises(TypeError):
                score([], value)
