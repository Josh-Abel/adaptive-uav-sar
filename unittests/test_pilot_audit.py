"""Test final audit invariants and digest verification without a full replay."""
import copy
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from adaptive_uav_sar.experiments.pilot_audit import (
    check_metrics, check_benchmark, subset_digest, digest_file, audit_pilot, require)


class TestPilotAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.row = dict(summary=dict(distance_traveled=10.,search_budget=20.,
            transit_distance=3.,sweep_distance=7.,remaining_budget=10.,coverage_fraction=.5,
            distance_to_detection=10.,success=True,initial_target_probability=.1,
            final_target_probability=.5,initial_target_region_probability=.2,
            final_target_region_probability=.8,observation_count=11,bayesian_update_count=10,
            completed_sweeps=1,target_cell_observation_count=1,target_region_selection_count=1),
            belief_checkpoints=[dict(observation_count=0,completed_sweeps=0,total_distance=0.,bayesian_update_count=0),
                                dict(observation_count=11,completed_sweeps=1,total_distance=10.,bayesian_update_count=10)])
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.executescript('''CREATE TABLE episode_results(episode_id TEXT,summary_json TEXT);
            CREATE TABLE belief_diagnostics(episode_id TEXT,ordinal INTEGER,record_json TEXT);
            CREATE TABLE region_history(episode_id TEXT,ordinal INTEGER,record_json TEXT);
            INSERT INTO episode_results VALUES('a','{}'),('b','{}');
            INSERT INTO belief_diagnostics VALUES('a',0,'{}'),('b',0,'{}');
            INSERT INTO region_history VALUES('a',0,'{}');''')

    def test_valid_metrics(self) -> None:
        # A consistent successful episode passes without changing the record.
        before = copy.deepcopy(self.row)
        check_metrics(self.row)
        self.assertEqual(before,self.row)

    def test_bad_distance(self) -> None:
        # Reject excessive distance and inconsistent components or budget.
        for key,value in [('distance_traveled',21.),('transit_distance',2.),('remaining_budget',9.)]:
            row = copy.deepcopy(self.row)
            row['summary'][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError): check_metrics(row)

    def test_bad_probability_or_outcome(self) -> None:
        # Detect impossible probabilities, counters and detection status.
        for key,value in [('initial_target_probability',-1.),('coverage_fraction',2.),('distance_to_detection',None),('bayesian_update_count',12)]:
            row = copy.deepcopy(self.row)
            row['summary'][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError): check_metrics(row)

    def test_bad_checkpoint(self) -> None:
        # Reject decreasing counters and incorrect final distance.
        for key,value in [('observation_count',-1),('total_distance',9.),('bayesian_update_count',9)]:
            row = copy.deepcopy(self.row)
            row['belief_checkpoints'][-1][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError): check_metrics(row)

    def test_subset_digest(self) -> None:
        # Changes outside the requested subset cannot affect its digest.
        before = subset_digest(self.db,{'a'})
        full = subset_digest(self.db)
        self.db.execute("UPDATE episode_results SET summary_json='changed' WHERE episode_id='b'")
        self.assertEqual(before,subset_digest(self.db,{'a'}))
        self.assertNotEqual(full,subset_digest(self.db))
        self.db.execute("UPDATE region_history SET record_json='changed' WHERE episode_id='a'")
        self.assertNotEqual(before,subset_digest(self.db,{'a'}))

    def test_benchmark_match_and_mismatch(self) -> None:
        # All earlier worker configurations must agree with the pilot subset.
        report = dict(experiment_id='exp',manifest_digest='digest',scopes={'1':['a']},
            records=[dict(size=1,scientific_sha256=subset_digest(self.db,{'a'})) for _ in range(3)])
        self.assertEqual(check_benchmark(self.db,report,'exp','digest',{'a','b'})['1']['configurations'],3)
        report['records'][1]['scientific_sha256']='wrong'
        with self.assertRaises(ValueError): check_benchmark(self.db,report,'exp','digest',{'a','b'})

    def test_benchmark_identity_and_scope(self) -> None:
        # Reject incompatible reports or scopes containing unknown IDs.
        report = dict(experiment_id='exp',manifest_digest='digest',scopes={'1':['unknown']},records=[])
        with self.assertRaises(ValueError): check_benchmark(self.db,report,'other','digest',{'a'})
        with self.assertRaises(ValueError): check_benchmark(self.db,report,'exp','digest',{'a'})

    def test_file_digest(self) -> None:
        # File checksums must reflect actual content, including large files.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'file'
            path.write_bytes(b'a'*1200000)
            before = digest_file(path)
            path.write_bytes(b'b'*1200000)
            self.assertNotEqual(before,digest_file(path))


class TestPilotAuditIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Use the existing authentic manifest fixture, not a new full pilot.
        from test_episode_executor import TestEpisodeExecutor
        TestEpisodeExecutor.setUpClass()
        cls.validated = TestEpisodeExecutor.validated

    def test_reject_validation_directory(self) -> None:
        # A completed validation batch cannot be certified as the full pilot.
        from adaptive_uav_sar.experiments.batch_runner import run_serial
        from adaptive_uav_sar.experiments.episode_executor import EpisodeExecutor
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'validation'
            run_serial(self.validated,path,limit=1)
            before = digest_file(path/'execution.sqlite3')
            with patch.object(EpisodeExecutor,'execute') as execute, self.assertRaisesRegex(ValueError,'Expected full pilot'):
                audit_pilot(path)
            execute.assert_not_called()
            self.assertEqual(before,digest_file(path/'execution.sqlite3'))


if __name__ == '__main__':
    unittest.main()
