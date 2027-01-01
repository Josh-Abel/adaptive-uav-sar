"""Small hand-calculated cases independent of the archived experiment."""
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.game_plan_3 import phase2_exploration as e


class SpatialTests(unittest.TestCase):
    def test_distribution(self):
        e.distribution(np.array([0., 1.]))
        for values in ([.1], [-1., 2.], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                e.distribution(np.array(values))

    def test_counts(self):
        np.testing.assert_allclose(e.gain(np.arange(4)), [0, .8, .96, .992])
        for counts in ([-1], [1.5]):
            with self.assertRaises(ValueError):
                e.gain(np.array(counts))

    def test_region_layout(self):
        np.testing.assert_array_equal(e.region_totals(np.arange(16).reshape(4, 4), 2),
                                      [[10, 18], [42, 50]])

    def test_bad_grid(self):
        with self.assertRaises(ValueError):
            e.region_totals(np.ones((3, 4)), 2)
        with self.assertRaises(ValueError):
            e.coverage(np.ones((2, 2)), np.ones((1, 2)), np.zeros((2, 2)), 2)

    def test_structural_zeros(self):
        q = np.full((4, 4), 1/16)
        p = np.zeros_like(q)
        p[0, 2], p[3, 3] = 1e-24, 1.
        k = np.zeros_like(p, dtype=int)
        k[0, 0] = 1
        d = e.coverage(q, p, k, 2)
        self.assertEqual(d['unseen_cells'], 15)
        self.assertEqual(d['zero_region_reference_mass'], 8/16)
        self.assertEqual(d['unseen_zero_region'], 7/16)
        self.assertEqual(d['unseen_zero_cell_in_positive_region'], 6/16)
        self.assertEqual(d['unseen_positive_cell'], 2/16)
        self.assertAlmostEqual(d['residual_sensor_failure'], .2/16)

    def test_mass_vs_cell_fraction(self):
        q = np.array([[.9, .1]])
        d = e.coverage(q, q, np.array([[0, 2]]), 1)
        self.assertEqual(d['unseen_fraction'], .5)
        self.assertAlmostEqual(d['fixed_route_ceiling'], .1)
        self.assertAlmostEqual(d['residual_sensor_failure'], .004)

    def test_partition(self):
        d = e.contributions(np.array([.2, .3, .5]), np.array([0, 2, 1]), np.array([1, 1, 2]))
        self.assertAlmostEqual(d['s3_unobserved_pp'], -16)
        self.assertAlmostEqual(d['s3_observed_net_pp'], -3.2)
        self.assertAlmostEqual(d['gap_pp'], -19.2)

    def test_both_miss(self):
        self.assertEqual(e.contributions(np.ones(1), np.array([0]), np.array([0]))['gap_pp'], 0)


class WeightTests(unittest.TestCase):
    def test_conditioning_order(self):
        w, mass = e.normalized(np.array([[.1, .6, .3]]), [(0, 2), (0, 0)])
        self.assertAlmostEqual(mass, .4)
        np.testing.assert_allclose(w, [.75, .25])

    def test_invalid_selections(self):
        for coords in ([], [(0, 0)], [(0, 1)] * 2):
            with self.assertRaises(ValueError):
                e.normalized(np.array([[0., 1.]]), coords)

    def test_average(self):
        group = [dict(detection=.8, distance=5, observed=1),
                 dict(detection=0, distance=20, observed=0)]
        d = e.selected_average(group, [.75, .25])
        self.assertAlmostEqual(d['conditional_detection'], .6)
        self.assertEqual(d['equal_detection'], .4)
        self.assertEqual(d['conditional_observed'], .75)
        self.assertEqual(d['conditional_distance'], 8.75)
        with self.assertRaises(ValueError):
            e.selected_average(group, [1.])

    def test_pool(self):
        rows = [dict(x=i) for i in range(6)]
        self.assertEqual(e.pool(rows, ['x']), dict(x=2.5))
        with self.assertRaises(ValueError):
            e.pool(rows + [dict(x=99)], ['x'])


class CurveTests(unittest.TestCase):
    def test_simultaneous(self):
        _, changes, d = e.compare_curves({0: 0, 1: .3, 2: .6}, {0: 0, 1: .4, 2: .7}, 2)
        self.assertEqual(len(changes), 1)
        self.assertEqual(d['lead_reversals'], 0)
        self.assertIsNone(d['last_s3_leading_event'])

    def test_tie_between_leaders(self):
        _, changes, d = e.compare_curves({0: .2, 3: .2}, {0: 0, 1: .2, 3: .4}, 3)
        self.assertEqual([r['distance'] for r in changes], [0, 3])
        self.assertEqual(d['last_s3_lead_ends_at'], 1)
        self.assertEqual(d['lead_reversals'], 1)

    def test_roundoff(self):
        _, changes, d = e.compare_curves({0: 0, 1: .1+.2}, {0: 0, 1: .3}, 1)
        self.assertEqual(changes, [])
        self.assertEqual(d['final_leader'], 'tie')

    def test_union_and_budget(self):
        pts, _, d = e.compare_curves({0: 0, 1: .5, 3: 1}, {0: 0, 2: .8, 3: .8}, 3)
        self.assertEqual([r['distance'] for r in pts], [0, 1, 2, 3])
        self.assertEqual(d['lead_reversals'], 2)
        self.assertEqual(d['maximum_at'], 1)
        self.assertAlmostEqual(d['minimum_gap_pp'], -30)
        self.assertIsNone(d['last_s3_lead_ends_at'])

    def test_invalid_curves(self):
        for bad in ({0: 0}, {1: 0}, {0: .5, 1: .4}, {0: 0, 1: 1.1}, {0: 0, 1: np.nan}):
            with self.assertRaises(ValueError):
                e.compare_curves(bad, {0: 0, 1: 1}, 1)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / 'input'
        self.folder.mkdir()
        self.out = self.folder.parent / 'new'

    def test_manifest(self):
        for files in ({}, e.EXPECTED):
            e.dump(self.folder / 'summary.json', dict(status='passed', routes=42,
                                                       conditions=1890, files=files))
            with self.assertRaises(ValueError):
                e.verify(self.folder)

    def test_protect_inputs(self):
        with self.assertRaises(ValueError):
            e.run(self.folder, self.folder / 'child')
        self.assertFalse(list(self.folder.iterdir()))

    def test_existing_archive(self):
        archive = self.out.with_name('new_review.zip')
        archive.write_bytes(b'original')
        with self.assertRaises(ValueError):
            e.run(self.folder, self.out)
        self.assertEqual(archive.read_bytes(), b'original')
        self.assertFalse(self.out.exists())

    def test_failure_evidence(self):
        (self.folder / 'summary.json').write_text('{')
        with self.assertRaises(json.JSONDecodeError):
            e.run(self.folder, self.out)
        with ZipFile(self.out.with_name('new_review.zip')) as z:
            self.assertIn(b'JSONDecodeError', z.read('failure.txt'))
        self.assertFalse((self.out / 'summary.json').exists())
