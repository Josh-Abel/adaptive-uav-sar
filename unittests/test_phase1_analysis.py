"""Synthetic checks only. No flight or full archive needed."""
import unittest
import tempfile
from pathlib import Path

import numpy as np

from scripts.game_plan_3 import phase1_analysis as a


class AnalysisTests(unittest.TestCase):
    def test_reference_separate(self):
        self.assertEqual(a.scopes('C0'), ('C0',))
        self.assertEqual(a.scopes('C6'), ('C1-C6','C6'))

    def test_interaction_and_gap(self):
        x = dict(zip(a.POL,[95,95,94,85,20]))
        d = a.contrasts(x)
        self.assertEqual(d['interaction'],66)
        self.assertEqual(d['S3 minus S2'],-10)
        self.assertEqual(d['S3 minus C-B'],-9)
        self.assertEqual(d['C-B minus C-A'],-1)

    def test_distance_sign(self):
        x = dict(zip(a.POL,[4,6,5,11,13]))
        self.assertEqual(a.contrasts(x)['S3 minus S2'],7)

    def test_complete_seed_draws(self):
        w = a.weights(30)
        self.assertEqual(w.shape,(10000,30))
        self.assertTrue((w.sum(axis=1)==30).all())
        np.testing.assert_array_equal(w,a.weights(30))

    def test_shared_draws(self):
        avg,lo,hi = a.estimate(np.array([[1.,2.],[3.,6.]]),np.array([[2,0],[0,2]]))
        np.testing.assert_allclose(avg,[2,4])
        np.testing.assert_allclose(lo,[1.05,2.1])
        np.testing.assert_allclose(hi,[2.95,5.9])

    def test_missing_seed(self):
        with self.assertRaisesRegex(ValueError,'Unbalanced'):
            a.paired('toy',['C1_test_1000'],{},None)

    def test_different_coordinates(self):
        keys = [f'C1_test_{i}' for i in range(1000,1030)]
        keys[-1]='C1_other_1029'
        with self.assertRaisesRegex(ValueError,'Unbalanced'):
            a.paired('toy',keys,{},None)

    def test_undefined_rate(self):
        self.assertIsNone(a.ratio(0,0))
        self.assertIsNone(a.mean([]))
        self.assertEqual(a.ratio(0,2),0)

    def test_failure_in_denominator(self):
        row = dict(success='True',ever_observed='True',first_hit='True',later_hit='False',
                   first_target_cell_observation_distance='0',target_cell_observation_count='1',
                   penalized_distance='0',first_target_region_selection_distance='0',
                   first_target_region_entry_distance='0',failure_class='success')
        miss = dict(row,success='False',first_hit='False',first_miss='True',
                    penalized_distance='20000',failure_class='sensor_failure')
        r=a.summarize('toy','S2',[row,miss])
        self.assertEqual(r['success'],.5)
        self.assertEqual(r['penalized_distance'],10000)
        self.assertEqual(r['missed_all'],1)
        self.assertEqual(r['mean_first_distance_if_observed'],0)

    def test_wrong_archive_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'summary.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'Step 1.6'):
                a.validate(Path(d))

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'fresh'):
                a.main(['--out',d])
