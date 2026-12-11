"""Verify manifest serialization and direct execution links."""
from collections import Counter
from dataclasses import dataclass, replace
import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from adaptive_uav_sar.experiments.episode_identity import _assemble, build_episode_plan
from adaptive_uav_sar.experiments.experiment_matrix import build_experiment_matrix
from adaptive_uav_sar.experiments.manifest import export_manifest, workload_summary, _validate
import test_episode_identity as fixtures


@dataclass(frozen=True)
class FixtureMetrics:
    """Minimal serialization fixture, not actual map measurements."""
    diagnostic: float = float('inf')


def read_rows(path):
    """Read an exported CSV with its header."""
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


class TestManifest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.TestEpisodePlanAssembly()
        self.fixture.setUp()
        self.matrix, inputs, graph, witnesses = self.fixture.prepare()
        self.plan = _assemble(self.matrix, 'compat', inputs, graph, witnesses)
        self.reports = self.fixture.fixture.fixture.reports
        for report in self.reports:
            report.metrics = FixtureMetrics()
            report.scenario.metadata = {'test': True}
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def export(self, name='plan', matrix=None, plan=None, reports=None):
        """Use real matrix generation with the existing synthetic regional fixtures."""
        regions = self.fixture.fixture.fixture.regions
        with patch('adaptive_uav_sar.experiments.target_selection.analyze_regions',
                   side_effect=lambda scenario, config: regions[id(scenario)]):
            return export_manifest(matrix or self.matrix, plan or self.plan,
                                   self.reports if reports is None else reports, self.root/name)

    def test_files_and_counts(self):
        # All nine files preserve the original relations and planned episodes.
        p = self.export()
        self.assertEqual(len(list(p.iterdir())), 9)
        for filename, expected in [('target_registry.csv',len(self.matrix.registry.targets)),
                                   ('target_provenance.csv',len(self.matrix.registry.provenance)),
                                   ('matched_targets.csv',len(self.matrix.registry.matched)),
                                   ('manifest.csv',len(self.matrix.requests)),
                                   ('episode_plan.csv',len(self.plan.episodes))]:
            self.assertEqual(len(read_rows(p/filename)), expected)

    def test_direct_links(self):
        # Every requested row links directly to its canonical physical episode.
        p = self.export(); requests = read_rows(p/'manifest.csv'); episodes = read_rows(p/'episode_plan.csv')
        by_id = {r['request_id']:r for r in requests}
        counts = Counter(r['source_episode_id'] for r in requests)
        self.assertEqual(set(counts), {e['episode_id'] for e in episodes})
        for e in episodes:
            source = by_id[e['source_request_id']]
            self.assertEqual(source['source_episode_id'],e['episode_id'])
            self.assertEqual(source['planned_reuse'],'False')
            self.assertEqual(counts[e['episode_id']],int(e['request_count']))
        self.assertTrue(all(r['status']=='planned' for r in requests+episodes))

    def test_labels_and_metadata(self):
        # Unlabeled and overlapping requests retain actual label context and E0 controls.
        rows = read_rows(self.export()/'manifest.csv')
        self.assertTrue(any(r['requested_label']=='unlabeled' and not r['eligibility_labels'] for r in rows))
        self.assertTrue(any(r['eligibility_labels']=='T1;T2' and r['requested_label']=='T2' for r in rows))
        self.assertFalse(any(r['requested_label']=='T2' and r['epsilon_id'] in ('E2','E3') for r in rows))
        self.assertTrue(any(r['strategy']=='S5' and r['epsilon_id']=='E0' and r['planned_reuse']=='True' for r in rows))

    def test_config_checksums(self):
        # Reproducibility metadata hashes every other artifact and uses strict JSON.
        p = self.export(); config = json.loads((p/'experiment_config.json').read_text())
        self.assertEqual(config['experiment_id'],self.matrix.experiment_id)
        self.assertEqual(config['execution_status'],'not_started')
        self.assertEqual(len(config['file_sha256']),8)
        for filename,digest in config['file_sha256'].items():
            self.assertEqual(sha256((p/filename).read_bytes()).hexdigest(),digest)
        self.assertEqual(config['prepared_maps']['C0']['metrics']['diagnostic'],'inf')

    def test_deterministic(self):
        # Reordered input reports and different output directories do not change bytes.
        a = self.export('a'); b = self.export('b',reports=reversed(self.reports))
        self.assertEqual({p.name:p.read_bytes() for p in a.iterdir()},
                         {p.name:p.read_bytes() for p in b.iterdir()})

    def test_existing_directory(self):
        # Never overwrite existing artifacts, even if the same experiment is exported.
        p = self.export(); before = (p/'manifest.csv').read_bytes()
        with self.assertRaises(FileExistsError): self.export()
        self.assertEqual(before,(p/'manifest.csv').read_bytes())

    def test_cleanup(self):
        # A write failure must not leave a partial plan in the destination.
        with patch('adaptive_uav_sar.experiments.manifest._write_json',side_effect=OSError('test')):
            with self.assertRaises(OSError): self.export()
        self.assertFalse((self.root/'plan').exists())

    def test_invalid_links(self):
        # Invalid references, counts and scope are rejected before export.
        p = self.plan; a = p.assignments[0]; e = p.episodes[0]
        variants = [replace(p,experiment_id='wrong'),replace(p,assignments=p.assignments[:-1]),
                    replace(p,assignments=(replace(a,source_episode_id='missing'),)+p.assignments[1:]),
                    replace(p,episodes=(replace(e,request_count=e.request_count+1),)+p.episodes[1:])]
        for variant in variants:
            with self.subTest(variant=variant.experiment_id), self.assertRaises(ValueError): self.export(plan=variant)
        self.assertFalse((self.root/'plan').exists())

    def test_missing_evidence(self):
        # A fabricated plan without the required witnesses cannot be published.
        rules = tuple(replace(r,witnesses=()) if r.rule=='R1' else r for r in self.plan.rules)
        with self.assertRaises(ValueError): _validate(self.matrix,replace(self.plan,rules=rules))

    def test_workload(self):
        # Savings reconcile; other scopes are explicitly projections and no results exist.
        w = workload_summary(self.matrix,self.plan)
        self.assertEqual(w['eliminated_requests'],sum(w['per_rule_savings'].values()))
        self.assertEqual(w['completed_pilot_episodes'],0)
        self.assertIsNone(w['runtime_estimate_seconds'])
        self.assertEqual(w['projected_scopes']['controlled']['physical_episodes'],10*w['physical_episodes'])
        self.assertEqual(w['projected_scopes']['controlled']['status'],'projected_not_verified')


class TestRealManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Regenerate real Phase 6 maps and run only the required equivalence witnesses.
        from adaptive_uav_sar.experiments.preparation_diagnostics import prepare_diagnostics
        cls.reports = prepare_diagnostics()
        cls.matrix = build_experiment_matrix(cls.reports)
        cls.plan = build_episode_plan(cls.matrix,cls.reports)

    def test_real_exports(self):
        # Actual Phase 6 pilot exports match the locally verified counts and relationships.
        with tempfile.TemporaryDirectory() as tmp:
            p = export_manifest(self.matrix,self.plan,self.reports,Path(tmp)/'plan')
            for name,count in [('target_registry',45),('target_provenance',63),('matched_targets',315),
                               ('manifest',22380),('episode_plan',6654),('skipped_scenarios',21)]:
                self.assertEqual(len(read_rows(p/(name+'.csv'))),count)
            w = json.loads((p/'workload_summary.json').read_text())
            self.assertEqual(w['verification_runs'],28)
            self.assertEqual(w['eliminated_requests'],15726)
            self.assertEqual(w['projected_scopes']['controlled']['physical_episodes'],66540)
            self.assertEqual(w['completed_pilot_episodes'],0)


if __name__ == '__main__':
    unittest.main()
