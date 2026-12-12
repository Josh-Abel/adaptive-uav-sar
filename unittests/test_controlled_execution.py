"""Bounded tests for controlled authorization and exact pilot reproducibility."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from adaptive_uav_sar.experiments.batch_runner import execution_purpose, select_scope
from adaptive_uav_sar.experiments.controlled_audit import audit_controlled, main as audit_main
from adaptive_uav_sar.experiments.pilot_audit import check_pilot_overlap, subset_digest
from adaptive_uav_sar.run_experiments import main


def fixture(schedule: str, seeds: tuple[int, ...]) -> NS:
    """Minimal validated-manifest-shaped fixture; no real experiment is executed."""
    episodes = [NS(episode_id=f'ep-{seed}', condition_key=('C0',(1,2),'S2','E0',seed))
                for seed in seeds]
    requests = [NS(request_id=f'req-{seed}', sensor_seed=seed) for seed in seeds]
    assignments = [NS(request_id=r.request_id, source_episode_id=e.episode_id, reuse_rules=())
                   for r,e in zip(requests,episodes)]
    return NS(matrix=NS(config=NS(seed_schedule=schedule,sensor_seeds=seeds),
                         protocol_id='protocol',experiment_id=f'exp-{schedule}',requests=requests),
              plan=NS(episodes=episodes,assignments=assignments,compatibility_id='compat'),
              manifest_digest=f'digest-{schedule}')


class TestControlledExecution(unittest.TestCase):
    def test_full_and_subset_purpose(self) -> None:
        # Full controlled is distinct from validation and full extended remains blocked.
        validated = fixture('controlled',(1000,1001,1002,1003))
        scope = select_scope(validated,all_episodes=True)
        self.assertEqual(execution_purpose(validated,scope),'full_controlled')
        self.assertEqual(execution_purpose(validated,select_scope(validated,limit=1)),'validation_only')
        with self.assertRaises(ValueError):
            select_scope(validated,episode_ids=scope)
        validated.matrix.config.seed_schedule = 'extended'
        with self.assertRaises(ValueError):
            select_scope(validated,all_episodes=True)

    def test_archived_controlled_scope(self) -> None:
        # Reopening a full run verifies schedule, scope and ordering before execution.
        from hashlib import sha256
        import numpy as np
        from adaptive_uav_sar.experiments.batch_runner import _open_execution, SCHEMA_VERSION
        validated = fixture('controlled',(1000,1001,1002,1003))
        scope = select_scope(validated,all_episodes=True)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory/'scenarios').mkdir()
            archive = directory/'scenarios/shared_maps.npz'
            np.savez_compressed(archive)
            config = dict(schema_version=SCHEMA_VERSION,purpose='full_controlled',workers=1,
                          experiment_id=validated.matrix.experiment_id,
                          manifest_digest=validated.manifest_digest,
                          compatibility_id=validated.plan.compatibility_id,episode_ids=list(scope),
                          maps=dict(file='scenarios/shared_maps.npz',sha256=sha256(archive.read_bytes()).hexdigest(),
                                    unique_arrays=0,maps={}))
            path = directory/'execution_config.json'
            with patch('adaptive_uav_sar.experiments.batch_runner.load_manifest',return_value=validated), \
                 patch('adaptive_uav_sar.experiments.batch_runner._map_inventory',return_value=({},{})):
                path.write_text(json.dumps(config))
                self.assertEqual(_open_execution(directory),(validated,scope))
                for change in ({'purpose':'full_pilot'},{'purpose':'validation_only'},
                               {'episode_ids':list(reversed(scope))},{'episode_ids':list(scope[:1])}):
                    with self.subTest(change=change), self.assertRaises(ValueError):
                        path.write_text(json.dumps(dict(config,**change)))
                        _open_execution(directory)

    def test_cli_controlled_label(self) -> None:
        # Forward explicit authorization, report purpose and never launch a real run.
        validated = fixture('controlled',(1000,1001,1002,1003))
        with patch('adaptive_uav_sar.run_experiments.load_manifest',return_value=validated), \
             patch('adaptive_uav_sar.run_experiments.run_serial',return_value={
                 'purpose':'full_controlled','completed':4,'selected':4,'error':0}) as run, \
             redirect_stdout(StringIO()) as output:
            self.assertEqual(main(['run','--manifest-dir','unused','--output-dir','unused','--all']),0)
        self.assertIs(run.call_args.kwargs['all_episodes'],True)
        self.assertIn('Full controlled: 4/4 completed; 0 errors',output.getvalue())

    def test_controlled_audit_dispatch(self) -> None:
        # The wrapper must explicitly require the controlled purpose and pilot inputs.
        with patch('adaptive_uav_sar.experiments.controlled_audit._audit_full',return_value={}) as audit:
            audit_controlled(Path('run'),Path('pilot'),Path('audit.json'))
        audit.assert_called_once_with(Path('run'),purpose='full_controlled',
                                      pilot_manifest_dir=Path('pilot'),pilot_audit_report=Path('audit.json'))

    def test_audit_cli_does_not_publish_on_failure(self) -> None:
        # A failed comparison must not create a success report.
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp)/'report.json'
            with patch('adaptive_uav_sar.experiments.controlled_audit.audit_controlled',side_effect=ValueError('mismatch')):
                with self.assertRaises(ValueError):
                    audit_main(['--output-dir',str(Path(tmp)/'run'),
                                '--pilot-manifest-dir',str(Path(tmp)/'pilot'),
                                '--pilot-audit-report',str(Path(tmp)/'old.json'),'--report',str(report)])
            self.assertFalse(report.exists())


class TestPilotOverlap(unittest.TestCase):
    def setUp(self) -> None:
        self.pilot = fixture('pilot',(1000,1001,1002))
        self.controlled = fixture('controlled',(1000,1001,1002,1003))
        self.scope = {e.episode_id for e in self.controlled.plan.episodes}
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.executescript("""CREATE TABLE episode_results(episode_id TEXT, summary_json TEXT);
            CREATE TABLE belief_diagnostics(episode_id TEXT, ordinal INTEGER, record_json TEXT);
            CREATE TABLE region_history(episode_id TEXT, ordinal INTEGER, record_json TEXT);""")
        for eid in self.scope:
            self.db.execute('INSERT INTO episode_results VALUES (?,?)',(eid,'{"success":true}'))
            for table in ('belief_diagnostics','region_history'):
                self.db.execute(f'INSERT INTO {table} VALUES (?,?,?)',(eid,0,'{}'))
        self.expected = subset_digest(self.db,{e.episode_id for e in self.pilot.plan.episodes})
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.report = Path(tmp.name)/'audit.json'
        self.data = dict(schema_version='phase6-pilot-audit-v1',status='passed',simulations_executed=0,
                         experiment_id='exp-pilot',manifest_digest='digest-pilot',compatibility_id='compat',
                         physical_episodes=3,analysis_requests=3,scientific_sha256=self.expected)

    def check(self) -> dict:
        self.report.write_text(json.dumps(self.data))
        with patch('adaptive_uav_sar.experiments.pilot_audit.load_manifest',return_value=self.pilot):
            return check_pilot_overlap(self.db,self.controlled,self.scope,Path('pilot'),self.report)

    def test_exact_overlap(self) -> None:
        # Unexamined controlled seeds must not affect the original pilot digest.
        self.db.execute("UPDATE episode_results SET summary_json='new' WHERE episode_id='ep-1003'")
        report = self.check()
        self.assertEqual(report['physical_episodes'],3)
        self.assertEqual(report['analysis_requests'],3)
        self.assertEqual(report['scientific_sha256'],self.expected)

    def test_scientific_mismatch(self) -> None:
        # Even a history-only change in an overlapping episode must fail.
        self.db.execute("UPDATE region_history SET record_json='changed' WHERE episode_id='ep-1000'")
        with self.assertRaisesRegex(ValueError,'scientific overlap mismatch'):
            self.check()

    def test_pilot_identity_mismatch(self) -> None:
        # Reject an unrelated audit report before interpreting its digest.
        self.data['manifest_digest'] = 'other'
        with self.assertRaisesRegex(ValueError,'identity or count mismatch'):
            self.check()

    def test_protocol_mismatch(self) -> None:
        # The same seed schedule cannot legitimize different scientific controls.
        self.controlled.matrix.protocol_id = 'other'
        with self.assertRaisesRegex(ValueError,'protocol mismatch'):
            self.check()

    def test_missing_physical_overlap(self) -> None:
        # Require the complete nested physical inventory, not only some common IDs.
        self.controlled.plan.episodes.pop(0)
        with self.assertRaisesRegex(ValueError,'canonical overlap mismatch'):
            self.check()

    def test_request_overlap_mismatch(self) -> None:
        # Requested populations must match independently of physical IDs.
        self.controlled.matrix.requests.pop(0)
        with self.assertRaisesRegex(ValueError,'request overlap mismatch'):
            self.check()

    def test_reuse_mismatch(self) -> None:
        # The same physical results cannot silently acquire different aliases.
        self.controlled.plan.assignments[0].source_episode_id = 'ep-1001'
        with self.assertRaisesRegex(ValueError,'reuse assignment mismatch'):
            self.check()


if __name__ == '__main__':
    unittest.main()
