"""Focused checks of pilot analysis semantics."""
import unittest
import pandas as pd
from analysis.analyze_pilot import metrics, paired, unique_conditions

class PilotAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(dict(corruption_id=['C1','C1'],row=[1,1],col=[2,2],sensor_seed=[1000,1001],strategy=['S2','S2'],epsilon_id=['E0','E0'],source_episode_id=['a','b'],success=[True,False],distance_to_detection=[2000.,float('nan')],search_budget=[20000.,20000.],coverage_fraction=[.1,.9]))
    def test_failures_remain_in_denominator(self):
        m=metrics(self.data)
        self.assertEqual(m['success_rate'],.5)
        self.assertEqual(m['successful_mean'],2000)
        self.assertEqual(m['penalized_mean'],11000)
        self.assertAlmostEqual(m['auc'],.45)
        self.assertEqual(m['detected_by_5000'],.5)
    def test_deduplicate_requests(self):
        self.assertEqual(len(unique_conditions(pd.concat([self.data,self.data]))),2)
    def test_reject_conflicting_aliases(self):
        other=self.data.copy();other['source_episode_id']='different'
        with self.assertRaises(ValueError): unique_conditions(pd.concat([self.data,other]))
    def test_pairing_and_sign(self):
        other=self.data.copy();other['success']=True;other['distance_to_detection']=[1000.,3000.]
        self.assertEqual(paired(self.data,other).gain.tolist(),[1000.,17000.])
    def test_incomplete_pair(self):
        with self.assertRaises(ValueError): paired(self.data,self.data.iloc[:1])
if __name__=='__main__': unittest.main()
