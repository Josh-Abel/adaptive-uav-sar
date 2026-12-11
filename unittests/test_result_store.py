"""Exercise the result store with actual canonical simulator payloads."""
from dataclasses import asdict, replace
from pathlib import Path
import sqlite3
import tempfile
import unittest

from adaptive_uav_sar.experiments.result_store import ResultStore, ResultStoreError
import test_episode_executor as fixtures


class TestResultStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Reuse the existing authentic manifest and execute one validation episode.
        fixture = fixtures.TestEpisodeExecutor
        fixture.setUpClass()
        cls.validated = fixture.validated
        cls.payload = fixture.executor.execute(fixture.examples['S1'].episode_id)
        cls.other = fixture.examples['S6'].episode_id
        cls.eid = cls.payload.episode.episode_id
        cls.scope = (cls.eid, cls.other)

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'execution.sqlite3'
        self.store = ResultStore(self.path, self.validated, self.scope, create=True)
        self.addCleanup(self.store.close)

    def test_initial_scope(self) -> None:
        # Explicit scope starts pending and never includes aliases.
        self.assertEqual(self.store.statuses(), dict.fromkeys(self.scope,'pending'))
        with self.assertRaises(ResultStoreError):
            self.store.begin_episode(self.validated.matrix.requests[0].request_id)

    def test_round_trip(self) -> None:
        # Persist all scalar and compact history data without changing their values.
        attempt = self.store.begin_episode(self.eid)
        self.assertGreaterEqual(self.store.commit_episode(self.payload,attempt),0)
        row = self.store.read_result(self.eid)
        self.assertEqual(row['summary'],self.payload.summary_dict())
        self.assertEqual(row['belief_checkpoints'],[asdict(x) for x in self.payload.belief_checkpoints])
        self.assertEqual(row['region_history'],[asdict(x) for x in self.payload.region_history])
        self.assertEqual(row['simulation_seconds'],self.payload.simulation_seconds)
        self.assertEqual(self.store.statuses()[self.eid],'completed')

    def test_reopen(self) -> None:
        # Committed results survive closing and reopening the connection.
        self.store.commit_episode(self.payload,self.store.begin_episode(self.eid))
        self.store.close()
        with ResultStore(self.path,self.validated,self.scope) as reopened:
            self.assertEqual(reopened.read_result(self.eid)['summary'],self.payload.summary_dict())
            self.assertEqual(reopened.statuses()[self.other],'pending')

    def test_duplicate(self) -> None:
        # A running or completed episode cannot be claimed twice or overwritten.
        attempt = self.store.begin_episode(self.eid)
        with self.assertRaises(ResultStoreError): self.store.begin_episode(self.eid)
        self.store.commit_episode(self.payload,attempt)
        with self.assertRaises(ResultStoreError): self.store.commit_episode(self.payload,attempt)
        with self.assertRaises(ResultStoreError): self.store.begin_episode(self.eid)

    def test_rollback(self) -> None:
        # Force a late write failure after results and histories have been inserted.
        attempt = self.store.begin_episode(self.eid)
        with sqlite3.connect(self.path) as db:
            db.execute("CREATE TRIGGER fail_completion BEFORE UPDATE ON episode_status WHEN NEW.status='completed' BEGIN SELECT RAISE(ABORT,'injected failure'); END")
        with self.assertRaises(sqlite3.IntegrityError): self.store.commit_episode(self.payload,attempt)
        with sqlite3.connect(self.path) as db:
            for table in ('episode_results','belief_diagnostics','region_history'):
                self.assertEqual(db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0],0)
            db.execute('DROP TRIGGER fail_completion')
        self.assertEqual(self.store.statuses()[self.eid],'running')
        self.store.commit_episode(self.payload,attempt)

    def test_wrong_identity(self) -> None:
        # A payload from another manifest or modified canonical record is rejected.
        attempt = self.store.begin_episode(self.eid)
        for p in (replace(self.payload,manifest_digest='wrong'),replace(self.payload,experiment_id='wrong'),replace(self.payload,episode=replace(self.payload.episode,request_count=999))):
            with self.assertRaises(ResultStoreError): self.store.commit_episode(p,attempt)
        self.assertEqual(self.store.statuses()[self.eid],'running')

    def test_stale_attempt(self) -> None:
        # Late or misidentified worker results cannot finish another attempt.
        attempt = self.store.begin_episode(self.eid)
        with self.assertRaises(ResultStoreError): self.store.commit_episode(self.payload,attempt+1)

    def test_error(self) -> None:
        # Infrastructure errors remain separate from simulation failures.
        self.store.record_error(self.eid,self.store.begin_episode(self.eid),'example error')
        self.assertEqual(self.store.statuses()[self.eid],'error')
        with self.assertRaises(ResultStoreError): self.store.read_result(self.eid)
        with sqlite3.connect(self.path) as db:
            self.assertEqual(db.execute('SELECT message FROM execution_errors').fetchone()[0],'example error')

    def test_existing_file(self) -> None:
        # Creation is exclusive and opening must not create missing files.
        with self.assertRaises(FileExistsError): ResultStore(self.path,self.validated,self.scope,create=True)
        with self.assertRaises(sqlite3.OperationalError): ResultStore(self.path.with_name('missing.db'),self.validated,self.scope)
        self.assertFalse(self.path.with_name('missing.db').exists())

    def test_scope_mismatch(self) -> None:
        # A different execution subset cannot silently reuse this store.
        with self.assertRaises(ResultStoreError): ResultStore(self.path,self.validated,(self.eid,))

    def test_corrupt_history(self) -> None:
        # A missing checkpoint in a completed result prevents reopening.
        self.store.commit_episode(self.payload,self.store.begin_episode(self.eid))
        self.store.close()
        with sqlite3.connect(self.path) as db:
            db.execute('DELETE FROM belief_diagnostics WHERE ordinal=0')
        with self.assertRaises(ResultStoreError): ResultStore(self.path,self.validated,self.scope)

    def test_bad_summary(self) -> None:
        # A contradictory canonical seed is rejected before any result is written.
        attempt = self.store.begin_episode(self.eid)
        row = self.payload.summary_dict(); row['random_seed'] = -1
        with self.assertRaises(ResultStoreError):
            self.store.commit_episode(replace(self.payload,summary=tuple(row.items())),attempt)
        self.assertEqual(self.store.statuses()[self.eid],'running')


if __name__ == '__main__':
    unittest.main()
