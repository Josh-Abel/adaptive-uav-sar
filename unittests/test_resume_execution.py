"""Validate interruption recovery, explicit retries and coordinator exclusivity."""
from contextlib import redirect_stdout
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.experiments.batch_runner import (
    execution_status, resume_serial, run_serial,
)
from adaptive_uav_sar.experiments.coordinator_lock import (
    CoordinatorBusyError, coordinator_lock,
)
from adaptive_uav_sar.experiments.episode_executor import EpisodeExecutor
from adaptive_uav_sar.experiments.result_store import ResultStore, ResultStoreError
from adaptive_uav_sar.run_experiments import main
import test_episode_executor as fixtures


class TestResumeExecution(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Use the actual manifest/runner fixture, not an unvalidated episode list.
        fixture = fixtures.TestEpisodeExecutor
        fixture.setUpClass()
        cls.validated = fixture.validated
        cls.scope = tuple(fixture.examples[s].episode_id for s in ('S1','S6','S3'))

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / 'run'
        self.executor = EpisodeExecutor(self.validated)

    def fresh(self, **kwargs: object) -> dict:
        """Create an isolated validation run in a new directory."""
        return run_serial(self.validated, self.output, episode_ids=self.scope, **kwargs)

    def interrupt_second(self) -> None:
        """Commit the first episode, then interrupt the second before commit."""
        execute = self.executor.execute
        def interrupted(eid: str):
            if eid == self.scope[1]:
                raise KeyboardInterrupt
            return execute(eid)
        with patch('adaptive_uav_sar.experiments.batch_runner.EpisodeExecutor.execute', side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.fresh()

    def attempt_rows(self) -> list[tuple]:
        """Read the durable attempt audit trail in deterministic order."""
        with sqlite3.connect(self.output / 'execution.sqlite3') as db:
            return db.execute('SELECT episode_id,attempt,outcome FROM execution_attempts ORDER BY episode_id,attempt').fetchall()

    def test_resume_after_interrupt(self) -> None:
        # Preserve committed bytes and execute only unfinished canonical IDs.
        self.interrupt_second()
        with ResultStore(self.output/'execution.sqlite3', self.validated, self.scope) as store:
            first = store.read_result(self.scope[0])
        with patch('adaptive_uav_sar.experiments.batch_runner.EpisodeExecutor.execute', wraps=self.executor.execute) as execute:
            result = resume_serial(self.output)
        self.assertEqual([x.args[0] for x in execute.call_args_list], list(self.scope[1:]))
        self.assertEqual((result['completed'],result['previously_completed'],result['newly_completed']), (3,1,2))
        self.assertIn((self.scope[1],1,'interrupted'),self.attempt_rows())
        self.assertIn((self.scope[1],2,'completed'),self.attempt_rows())
        with ResultStore(self.output/'execution.sqlite3',self.validated,self.scope) as store:
            self.assertEqual(store.read_result(self.scope[0]),first)
            expected = self.executor.execute(self.scope[1])
            resumed = store.read_result(self.scope[1])
            self.assertEqual(resumed['summary'], expected.summary_dict())
            self.assertEqual(resumed['belief_checkpoints'], [asdict(x) for x in expected.belief_checkpoints])
            self.assertEqual(resumed['region_history'], [asdict(x) for x in expected.region_history])
            self.assertEqual(store.committed_timings(),(result['simulation_seconds'],result['extraction_seconds']))

    def test_resume_after_persistence_failure(self) -> None:
        # A failed commit leaves an orphaned running attempt; it can be replayed.
        original = ResultStore.commit_episode
        def fail_second(store: ResultStore, payload, attempt: int) -> float:
            if payload.episode.episode_id == self.scope[1]:
                raise OSError('injected persistence failure')
            return original(store,payload,attempt)
        with patch.object(ResultStore,'commit_episode',new=fail_second):
            with self.assertRaises(OSError): self.fresh()
        self.assertEqual(execution_status(self.output)['running'],1)
        state = resume_serial(self.output)
        self.assertEqual((state['completed'],state['newly_completed']),(3,2))
        self.assertIn((self.scope[1],1,'interrupted'),self.attempt_rows())
        self.assertIn((self.scope[1],2,'completed'),self.attempt_rows())

    def test_completed_noop(self) -> None:
        # Reopening a completed validation run cannot create another attempt.
        self.fresh(); before = self.attempt_rows()
        # A Step 6.10.5 directory has no persistent lock file yet.
        (self.output/'coordinator.lock').unlink()
        with patch('adaptive_uav_sar.experiments.batch_runner.EpisodeExecutor.execute') as execute:
            result = resume_serial(self.output)
            execute.assert_not_called()
        self.assertEqual(result['newly_completed'],0)
        self.assertEqual(result['completed_per_second'],0)
        self.assertEqual(self.attempt_rows(),before)

    def test_retry_errors(self) -> None:
        # Existing errors are skipped unless explicitly requested, and retained in history.
        with patch('adaptive_uav_sar.experiments.batch_runner.EpisodeExecutor.execute',side_effect=RuntimeError('injected')):
            with self.assertRaises(RuntimeError): self.fresh()
        state = resume_serial(self.output)
        self.assertEqual((state['completed'],state['error']),(2,1))
        with patch('adaptive_uav_sar.experiments.batch_runner.EpisodeExecutor.execute',wraps=self.executor.execute) as execute:
            state = resume_serial(self.output,retry_errors=True)
        self.assertEqual([x.args[0] for x in execute.call_args_list],[self.scope[0]])
        self.assertEqual(state['completed'],3)
        self.assertIn((self.scope[0],1,'error'),self.attempt_rows())
        with sqlite3.connect(self.output/'execution.sqlite3') as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM execution_errors').fetchone()[0],1)

    def test_retry_once_per_invocation(self) -> None:
        # Continuing after errors never creates an automatic retry loop.
        with patch('adaptive_uav_sar.experiments.batch_runner.EpisodeExecutor.execute',side_effect=RuntimeError('injected')) as execute:
            self.fresh(continue_on_error=True)
            execute.reset_mock()
            result = resume_serial(self.output,retry_errors=True,continue_on_error=True)
            self.assertEqual(execute.call_count,3)
        self.assertEqual(result['error'],3)
        self.assertEqual(len(self.attempt_rows()),6)

    def test_stale_attempt_after_recovery(self) -> None:
        # An old worker payload cannot finish a new attempt after recovery.
        self.interrupt_second(); eid = self.scope[1]
        payload = self.executor.execute(eid)
        with coordinator_lock(self.output), ResultStore(self.output/'execution.sqlite3',self.validated,self.scope) as store:
            self.assertEqual(store.recover_running(),(eid,))
            self.assertEqual(store.recover_running(),())
            attempt = store.begin_episode(eid)
            self.assertEqual(attempt,2)
            with self.assertRaises(ResultStoreError): store.commit_episode(payload,1)
            store.commit_episode(payload,attempt)

    def test_status_without_recovery(self) -> None:
        # Status uses durable SQLite state, not the derived summary or log.
        self.interrupt_second(); before = self.attempt_rows()
        (self.output/'execution_summary.json').write_text('{}')
        with patch('adaptive_uav_sar.experiments.batch_runner.EpisodeExecutor.execute') as execute:
            state = execution_status(self.output)
            execute.assert_not_called()
        self.assertEqual((state['completed'],state['running'],state['pending']),(1,1,1))
        self.assertEqual(self.attempt_rows(),before)

    def test_locked_resume_and_status(self) -> None:
        # A second coordinator cannot recover a currently owned directory.
        self.interrupt_second(); before = self.attempt_rows()
        with coordinator_lock(self.output):
            for operation in (resume_serial,execution_status):
                with self.assertRaises(CoordinatorBusyError): operation(self.output)
        self.assertEqual(self.attempt_rows(),before)

    def test_cross_process_lock_release(self) -> None:
        # The OS releases flock after abrupt process death without deleting the file.
        self.output.mkdir()
        script = ('import fcntl,sys; f=open(sys.argv[1],"a+b"); '
                  'fcntl.flock(f,fcntl.LOCK_EX); print("locked",flush=True); sys.stdin.read()')
        child = subprocess.Popen([sys.executable,'-c',script,str(self.output/'coordinator.lock')],
                                 stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        try:
            self.assertEqual(child.stdout.readline().strip(),'locked')
            with self.assertRaises(CoordinatorBusyError):
                with coordinator_lock(self.output): pass
        finally:
            child.kill(); child.communicate(timeout=10)
        self.assertTrue((self.output/'coordinator.lock').exists())
        with coordinator_lock(self.output): pass

    def test_map_tampering_with_new_checksum(self) -> None:
        # Even recalculating the archive checksum cannot hide changed array bytes.
        self.interrupt_second(); before = self.attempt_rows()
        path = self.output/'scenarios/shared_maps.npz'
        with np.load(path,allow_pickle=False) as archive:
            arrays = {key:archive[key].copy() for key in archive.files}
        key = next(iter(arrays)); arrays[key].flat[0] = not bool(arrays[key].flat[0])
        np.savez_compressed(path,**arrays)
        config_path = self.output/'execution_config.json'; config = json.loads(config_path.read_text())
        config['maps']['sha256'] = sha256(path.read_bytes()).hexdigest()
        config_path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError,'map content mismatch'): resume_serial(self.output)
        self.assertEqual(self.attempt_rows(),before)

    def test_scope_tampering(self) -> None:
        # A different archived selection must not silently open the old database.
        self.interrupt_second(); before = self.attempt_rows()
        path = self.output/'execution_config.json'; config = json.loads(path.read_text())
        config['episode_ids'] = config['episode_ids'][:1]; path.write_text(json.dumps(config))
        with self.assertRaises(ResultStoreError): resume_serial(self.output)
        self.assertEqual(self.attempt_rows(),before)

    def test_result_tampering(self) -> None:
        # Reopening audits saved controls and refuses to proceed on corruption.
        self.interrupt_second(); before = self.attempt_rows()
        with sqlite3.connect(self.output/'execution.sqlite3') as db:
            row = json.loads(db.execute('SELECT summary_json FROM episode_results').fetchone()[0])
            row['random_seed'] = -1
            db.execute('UPDATE episode_results SET summary_json=?',(json.dumps(row),))
        with self.assertRaises(ResultStoreError): resume_serial(self.output)
        self.assertEqual(self.attempt_rows(),before)

    def test_cli_status_and_resume(self) -> None:
        # CLI requires only the original execution directory; no new scope is accepted.
        self.interrupt_second()
        with redirect_stdout(StringIO()) as stream:
            self.assertEqual(main(['status','--output-dir',str(self.output)]),0)
        self.assertEqual(json.loads(stream.getvalue())['running'],1)
        with redirect_stdout(StringIO()):
            self.assertEqual(main(['resume','--output-dir',str(self.output),'--workers','1']),0)
        self.assertEqual(execution_status(self.output)['completed'],3)

    def test_missing_archived_input(self) -> None:
        # Never use the original source directory to repair missing archived inputs.
        self.interrupt_second(); before = self.attempt_rows()
        (self.output/'inputs/manifest.csv').unlink()
        with self.assertRaises(ValueError): resume_serial(self.output)
        self.assertEqual(self.attempt_rows(),before)


if __name__ == '__main__':
    unittest.main()
