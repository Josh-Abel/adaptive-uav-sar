import unittest
import numpy as np
# from detection_model import BeliefMap, DetectionModel, ImpossibleObservationError, explicit_update
from adaptive_uav_sar.simulation.detection_model import (
    BeliefMap,
    DetectionModel,
    ImpossibleObservationError,
    explicit_update
)


class DetectionTests(unittest.TestCase):
    def test_sensor(self):
        rng = np.random.default_rng(42)
        self.assertTrue(DetectionModel(1).detect((0, 0), (0, 0), rng))
        self.assertFalse(DetectionModel(1).detect((0, 0), (0, 1), rng))
        self.assertFalse(DetectionModel(0).detect((0, 0), (0, 0), rng))
        self.assertAlmostEqual(DetectionModel(.8).negative_likelihood((0, 0), (0, 0)), .2)
        self.assertEqual(DetectionModel(.8).negative_likelihood((0, 0), (0, 1)), 1)

    def test_example(self):
        b = BeliefMap([[.1,.2,.1],[.15,.3,.15]])
        self.assertAlmostEqual(b.update_failure((1,1), .8), .76)
        self.assertAlmostEqual(b.total_mass, .76)
        self.assertAlmostEqual(b.update_failure((1,1), .8), .712/.76)
        self.assertAlmostEqual(b.total_mass, .712)
        self.assertAlmostEqual(b.probability((1,1)), .012/.712)
        self.assertAlmostEqual(b.normalized_map().sum(), 1)

    def test_random_equivalence_and_regions(self):
        rng = np.random.default_rng(5)
        prior = rng.random((8, 9)); prior[0, 0] = 0
        mask = np.ones(prior.shape, bool); mask[0,0] = False
        ids = np.indices(prior.shape)[0] // 2 * 10
        b = BeliefMap(prior, mask, ids, reconcile_every=17)
        ref = prior / prior.sum()
        for _ in range(300):
            cell = tuple(np.argwhere(mask)[rng.integers(mask.sum())])
            pd = rng.uniform(0, .95)
            b.update_failure(cell, pd)
            ref = explicit_update(ref, cell, pd, mask)
            np.testing.assert_allclose(b.normalized_map(), ref, atol=1e-13, rtol=1e-11)
            self.assertAlmostEqual(b.total_mass, b.weights.sum())
            for label, mass in b.region_probabilities().items():
                self.assertAlmostEqual(mass, ref[ids == label].sum())
        self.assertEqual(b.probability((0,0)), 0)
        with self.assertRaises(ValueError): b.update_failure((0,0), .8)

    def test_pd_edges_and_zero_support(self):
        b = BeliefMap([[.5,.5,0]])
        b.update_failure((0,0), 0)
        np.testing.assert_allclose(b.normalized_map(), [[.5,.5,0]])
        b.update_failure((0,2), 1)
        b.update_failure((0,0), 1)
        np.testing.assert_allclose(b.normalized_map(), [[0,1,0]])

    def test_impossible_atomic(self):
        b = BeliefMap([[1.,0]], region_ids=[[0,1]])
        with self.assertRaises(ImpossibleObservationError): b.update_failure((0,0), 1)
        np.testing.assert_array_equal(b.normalized_map(), [[1,0]])
        self.assertEqual(b.observations, 0)
        self.assertEqual(b.region_probabilities(), {0:1,1:0})
        with self.assertRaises(ImpossibleObservationError): explicit_update([[1,0]], (0,0), 1)

    def test_cancellation(self):
        b = BeliefMap([[1.,1e-20]], region_ids=[[0,1]])
        b.update_failure((0,0), 1)
        np.testing.assert_array_equal(b.normalized_map(), [[0,1]])
        self.assertEqual(b.region_probabilities(), {0:0,1:1})

    def test_rescale(self):
        b = BeliefMap([[.5,.5]], region_ids=[[0,1]], rescale_threshold=.1)
        for _ in range(10):
            b.update_failure((0,0), .9); b.update_failure((0,1), .9)
        np.testing.assert_allclose(b.normalized_map(), [[.5,.5]], atol=1e-12)
        self.assertAlmostEqual(sum(b.region_probabilities().values()), 1)

    def test_validation_and_copy(self):
        prior = np.array([[.5,.5]])
        b = BeliefMap(prior); prior[:] = 0
        b.weights[:] = 0
        np.testing.assert_array_equal(b.normalized_map(), [[.5,.5]])
        for bad in ([[0,0]], [[-1,2]], [[np.nan,1]]):
            with self.assertRaises(ValueError): BeliefMap(bad)
        with self.assertRaises(ValueError): BeliefMap([[1,1]], [[True,False]])
        with self.assertRaises(ValueError): b.update_failure((-1,0), .8)
        with self.assertRaises(ValueError): b.update_failure((0,0), 1.1)


if __name__ == '__main__':
    unittest.main()
