"""Small independent fixtures for Step 2.5. No historical data required."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from scripts.game_plan_3 import phase2_experiment as e
from scripts.game_plan_3 import phase2_tables as t


def case(target, times):
    return dict(target=target, map="C1", k=len(times), times=times,
                observed=int(bool(times)), first_distance=times[0] if times else None,
                **e.mc.analytical(times))


def mini():
    prior = np.array([[.7,.2],[.08,.02]])
    events = [SimpleNamespace(position=x,total_distance=d)
              for x,d in [((0,0),0),((0,1),100),((0,0),200),((1,0),20000)]]
    result = SimpleNamespace(target_valid_mask=np.ones((2,2),dtype=bool), observations=events)
    return SimpleNamespace(result=result, distances=lambda x: tuple(
        item.total_distance for item in events if item.position==x)), prior


class ReferenceGrid(unittest.TestCase):
    def test_weighted_detection(self):
        route,q = mini()
        r,counts = e.full_grid(route,q)
        self.assertAlmostEqual(r["detection"],.7*.96+.28*.8)
        self.assertAlmostEqual(r["first"],.98*.8)
        self.assertAlmostEqual(r["later"],.7*.16)
        self.assertAlmostEqual(r["unobserved"],.02)
        np.testing.assert_array_equal(counts,[[2,1],[1,0]])

    def test_weighted_distance(self):
        route,q = mini()
        r,_ = e.full_grid(route,q)
        expected = .7*(.16*200+.04*20000)+.2*(.8*100+.2*20000)+.1*20000
        self.assertAlmostEqual(r["distance"],expected)
        self.assertAlmostEqual(r["auc"],1-expected/20000)

    def test_weights_affect_only_scoring(self):
        route,q = mini()
        other = np.array([[0.,0.],[0.,1.]])
        first,k = e.full_grid(route,q)
        second,l = e.full_grid(route,other)
        np.testing.assert_array_equal(k,l)
        self.assertGreater(first["detection"],second["detection"])
        self.assertEqual(second["distance"],20000)

    def test_missing_valid_cell(self):
        route,q = mini()
        route.result.target_valid_mask[0,1] = False
        with self.assertRaises(ValueError):
            e.full_grid(route,q)

    def test_invalid_weight_total(self):
        route,q = mini()
        with self.assertRaises(ValueError):
            e.full_grid(route,q*.9)

    def test_inconsistent_event_index(self):
        route,q = mini()
        route.distances = lambda x: ()
        with self.assertRaisesRegex(ValueError,"event check"):
            e.full_grid(route,q)

    def test_reference_identity(self):
        _,q = mini()
        ids = {m:dict(ground_truth="q",corrupted_prior=m) for m in e.MAPS}
        ids["C0"]["corrupted_prior"] = "q"
        study = SimpleNamespace(maps={"C0":(q,np.ones_like(q,bool),None)},
                                provenance={"arrays":ids})
        self.assertIs(e.reference_weights(study),q)
        ids["C5"]["ground_truth"]="changed"
        with self.assertRaises(ValueError):
            e.reference_weights(study)

    def test_support_partition(self):
        q = np.array([[0.,.5],[0.,.5]])
        regions = np.array([[0.,.5],[.2,.8]])
        self.assertEqual(e.support(q,regions,(0,0)),"zero_region")
        self.assertEqual(e.support(q,regions,(1,0)),"zero_cell")
        self.assertEqual(e.support(q,regions,(0,1)),"positive")


class MatchedTables(unittest.TestCase):
    def test_equal_denominators(self):
        r=t.selected([case("x",()),case("y",(5,10))])
        self.assertAlmostEqual(r["detection"],.48)
        self.assertEqual(r["observed"],.5)
        self.assertEqual(r["mean_first_if_observed"],5)

    def test_no_observations(self):
        r=t.selected([case("x",())])
        self.assertIsNone(r["mean_first_if_observed"])
        self.assertEqual(r["distance"],20000)

    def test_historical_means(self):
        r=t.sampled([dict(historical_hits=10,historical_distance=2000),
                     dict(historical_hits=20,historical_distance=4000)])
        self.assertEqual(r,dict(detection=.5,distance=3000))

    def test_all_six_categories(self):
        pairs = [(0,2),(1,0),(1,2),(2,2),(4,3),(0,0)]
        self.assertEqual([t.category(*ab) for ab in pairs],list(t.CATEGORIES))

    def test_paired_contributions_use_all_targets(self):
        a,b = [case("x",()),case("y",(1,2))],[case("y",(2,)),case("x",(1,2))]
        rows = {r["category"]:r for r in t.paired(a,b)}
        self.assertAlmostEqual(rows["lost coverage"]["contribution_detection_pp"],-48)
        self.assertAlmostEqual(rows["more"]["contribution_detection_pp"],8)
        self.assertIsNone(rows["neither"]["mean_distance"])

    def test_timing_matters_at_equal_count(self):
        row = list(t.paired([case("x",(10,))],[case("x",(5,))]))[3]
        self.assertEqual(row["mean_detection_pp"],0)
        self.assertAlmostEqual(row["mean_distance"],4)

    def test_duplicate_case_rejected(self):
        x=case("x",())
        with self.assertRaises(ValueError):
            list(t.paired([x,x],[x]))

    def test_unmatched_case_rejected(self):
        with self.assertRaises(ValueError):
            list(t.paired([case("x",())],[case("y",())]))

    def test_interaction_sign(self):
        self.assertAlmostEqual(t.interaction({"S2":.9,"C-A":.85,"C-B":.95,
                                              "S3":.8,"C-C":.2}),.5)

    def test_inclusive_curve(self):
        g=[case("x",(0,5000)),case("y",(20000,))]
        r={p["distance"]:p for p in t.cumulative(g)}
        self.assertAlmostEqual(r[0]["detection"],.4)
        self.assertAlmostEqual(r[5000]["detection"],.48)
        self.assertAlmostEqual(r[20000]["detection"],.88)
        self.assertEqual(r[20000]["coverage"],1.)

    def test_coincident_observations(self):
        r=list(t.cumulative([case("x",(100,100)),case("y",(100,))]))
        points=[p for p in r if p["distance"]==100]
        self.assertEqual(len(points),1)
        self.assertAlmostEqual(points[0]["detection"],.88)

    def test_curve_audit(self):
        r=case("x",(100,))
        r["auc"]=0
        with self.assertRaises(ValueError):
            list(t.cumulative([r]))

    def test_probability_audit(self):
        a=e.mc.analytical((10,))
        a["later"]=.1
        with self.assertRaises(ValueError):
            e.verify_metrics(a)

    def test_review_uses_unrounded_data(self):
        data={"S2":dict(detection=.9675325,distance=100),
              "S3":dict(detection=.8441124,distance=1531.86)}
        self.assertTrue(all(r["agrees_at_two_decimals"] for r in t.advisor(data,data)))
        data["S3"]["detection"]=.841
        self.assertFalse(list(t.advisor(data,data))[1]["agrees_at_two_decimals"])

    def test_invalid_evidence(self):
        with TemporaryDirectory() as d:
            path=Path(d)
            (path/"summary.json").write_text(json.dumps(dict(status="failed")))
            with self.assertRaises(ValueError):
                e.evidence(path)
