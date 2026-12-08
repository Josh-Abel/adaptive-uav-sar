import unittest
import numpy as np
from adaptive_uav_sar.simulation.probability_support import (
    normalize_prior, apply_probability_cutoff, apply_probability_floor,
    preprocess_prior,
)


class ProbabilitySupportTests(unittest.TestCase):
    def test_normalize_and_mask(self):
        # Tests that invalid cells are zeroed before valid mass is normalized.
        result = normalize_prior([[2, 6], [4, 9]], [[True, False], [True, False]])
        np.testing.assert_allclose(result, [[1/3, 0], [2/3, 0]])

    def test_cutoff_example(self):
        # Tests the documented cutoff example and equal mass redistribution.
        result = apply_probability_cutoff([[.01, .09], [.30, .60]], .10)
        np.testing.assert_allclose(result, [[0, 0], [.35, .65]])
        self.assertAlmostEqual(result.sum(), 1)

    def test_cutoff_boundary(self):
        # Tests that cells exactly at tau survive and existing zeros stay zero.
        result = apply_probability_cutoff([[0, .05], [.20, .75]], .20)
        np.testing.assert_allclose(result, [[0, 0], [.225, .775]])

    def test_cutoff_all_removed(self):
        # Tests that a cutoff eliminating all positive support raises an error.
        with self.assertRaises(ValueError):
            apply_probability_cutoff([[.5, .5]], .6)

    def test_floor_example(self):
        # Tests uniform allocation of epsilon and proportional positive scaling.
        result = apply_probability_floor([[0, 0], [.35, .65]], .01)
        np.testing.assert_allclose(result, [[.005, .005], [.3465, .6435]])
        self.assertAlmostEqual(result.sum(), 1)

    def test_floor_mask(self):
        # Tests that valid zero cells receive mass but invalid cells remain zero.
        result = apply_probability_floor([[0, 0], [.25, .75]], .1,
                                         [[True, False], [True, True]])
        np.testing.assert_allclose(result, [[.1, 0], [.225, .675]])

    def test_floor_no_zeros(self):
        # Tests that no floor is applied when all valid cells are positive.
        prior = np.array([[0, .25], [.25, .5]])
        result = apply_probability_floor(prior, .2, [[False, True], [True, True]])
        np.testing.assert_array_equal(result, prior)

    def test_tiny_positive(self):
        # Tests that tiny positive cells are scaled rather than treated as zero.
        result = apply_probability_floor([[0, 1e-12, 1-1e-12]], .1)
        self.assertAlmostEqual(result[0, 0], .1)
        np.testing.assert_allclose(result[0, 1], 9e-13, atol=0)

    def test_disabled_and_no_removal(self):
        # Tests that disabled preprocessing and a cutoff removing nothing are no-ops.
        prior = np.array([[0, .25], [.25, .5]])
        np.testing.assert_array_equal(preprocess_prior(prior), prior)
        np.testing.assert_array_equal(apply_probability_cutoff(prior, .1), prior)

    def test_preprocessing_order(self):
        # Tests that cutoff then floor restores support and reverse order does not.
        prior = [[.01, .09], [.30, .60]]
        np.testing.assert_allclose(preprocess_prior(prior, tau=.1, epsilon=.01),
                                   [[.005, .005], [.3465, .6435]])
        np.testing.assert_allclose(preprocess_prior(prior, tau=.1, epsilon=.01,
                                                   order=('floor', 'cutoff')),
                                   [[0, 0], [.35, .65]])

    def test_input_not_mutated(self):
        # Tests that preprocessing returns an independent array without mutating inputs.
        prior = np.array([[.01, .09], [.30, .60]])
        original = prior.copy()
        result = preprocess_prior(prior, tau=.1, epsilon=.01)
        np.testing.assert_array_equal(prior, original)
        self.assertFalse(np.shares_memory(result, prior))

    def test_validation(self):
        # Tests rejection of invalid priors, masks, parameters and operation orders.
        for prior in ([1, 2], [[0, 0]], [[-1, 2]], [[np.nan, 1]], [[np.inf, 1]]):
            with self.subTest(prior=prior), self.assertRaises(ValueError):
                normalize_prior(prior)
        for mask in ([[False, False]], [[True]], [[1, 0]]):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                normalize_prior([[.5, .5]], mask)
        for tau in (-.1, 1.1, np.nan):
            with self.subTest(tau=tau), self.assertRaises(ValueError):
                apply_probability_cutoff([[.5, .5]], tau)
        for epsilon in (-.1, 1, np.inf):
            with self.subTest(epsilon=epsilon), self.assertRaises(ValueError):
                apply_probability_floor([[.5, .5]], epsilon)
        with self.assertRaises(ValueError):
            preprocess_prior([[.5, .5]], order=('floor', 'floor'))

    def test_random_mass_conservation(self):
        # Tests normalization, nonnegativity and mask preservation on random maps.
        rng = np.random.default_rng(42)
        for _ in range(100):
            prior = rng.random((8, 9))
            mask = rng.random(prior.shape) > .2
            normalized = normalize_prior(prior, mask)
            result = preprocess_prior(prior, mask, tau=normalized.max() / 2,
                                      epsilon=.05)
            self.assertAlmostEqual(result.sum(), 1)
            self.assertTrue(np.all(result[mask] > 0))
            self.assertTrue(np.all(result[~mask] == 0))


if __name__ == '__main__':
    unittest.main()
