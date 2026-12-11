"""Test process scheduling and exact scientific equivalence across worker counts."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import json
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from contextlib import closing, redirect_stdout
from io import StringIO

from adaptive_uav_sar.experiments import parallel_execution as parallel
from adaptive_uav_sar.experiments.batch_runner import run_serial, resume_serial, execution_status
from adaptive_uav_sar.experiments.result_store import ResultStore
from adaptive_uav_sar.run_experiments import main
import test_episode_executor as fixtures


class TestScheduler(unittest.TestCase):
    """Exercise the scheduling contract independently of map preparation."""

    def test_invalid_workers(self) -> None:
        # Reject nonpositive and noninteger worker counts, including bool.
        for workers in (0, -1, True, 1.5, '2'):
            with self.subTest(workers=workers), self.assertRaises(ValueError):
                parallel.validate_workers(workers)
        parallel.validate_workers(1)
        parallel.validate_workers(4)

    def test_bounded_scheduler(self) -> None:
        # Use a thread-backed test double to observe submission and delivery.
        from types import SimpleNamespace
        validated = SimpleNamespace(matrix=SimpleNamespace(experiment_id='exp'),
                                    manifest_digest='digest', plan=SimpleNamespace(compatibility_id='compat'))
        ids = tuple(str(i) for i in range(10))
        claimed = []
        returned = []
        def begin(eid: str) -> int:
            claimed.append(eid)
            self.assertLessEqual(len(claimed)-len(returned), 2)
            return 1
        def pool(**kwargs):
            self.assertEqual(kwargs['mp_context'].get_start_method(), 'spawn')
            return ThreadPoolExecutor(max_workers=kwargs['max_workers'])
        with patch.object(parallel,'ProcessPoolExecutor',side_effect=pool), \
                patch.object(parallel,'execute_worker',side_effect=lambda eid: parallel.WorkerOutcome(eid)):
            for eid, attempt, outcome in parallel.parallel_results(Path('unused'),validated,ids,2,begin):
                self.assertEqual((attempt,outcome.payload),(1,eid))
                returned.append(eid)
        self.assertCountEqual(returned,ids)
        self.assertEqual(claimed,list(ids))

    def test_close_stops_submission(self) -> None:
        # Abandoning the iterator must not claim additional work after failure.
        from types import SimpleNamespace
        validated = SimpleNamespace(matrix=SimpleNamespace(experiment_id='exp'),
                                    manifest_digest='digest',plan=SimpleNamespace(compatibility_id='compat'))
        claimed = []
        def begin(eid: str) -> int:
            claimed.append(eid)
            return 1
        with patch.object(parallel,'ProcessPoolExecutor',side_effect=lambda **kw: ThreadPoolExecutor(max_workers=kw['max_workers'])), \
                patch.object(parallel,'execute_worker',return_value=parallel.WorkerOutcome(None,'error','trace')):
            with closing(parallel.parallel_results(Path('unused'),validated,('a','b','c','d'),2,begin)) as results:
                self.assertEqual(next(results)[2].error,'error')
        self.assertEqual(claimed,['a','b'])

    def test_worker_exception(self) -> None:
        # Ordinary simulator exceptions become error envelopes, not scientific results.
        from unittest.mock import Mock
        executor = Mock()
        executor.execute.side_effect = ValueError('injected')
        with patch.object(parallel,'_executor',executor):
            outcome = parallel.execute_worker('ep')
        self.assertIsNone(outcome.payload)
        self.assertEqual(outcome.error,'ValueError: injected')
        self.assertIn('ValueError: injected',outcome.traceback)


class TestParallelIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Authentic fixture includes all seven strategies and a validated manifest.
        fixture = fixtures.TestEpisodeExecutor
        fixture.setUpClass()
        cls.validated = fixture.validated
        cls.scope = tuple(fixture.examples[s].episode_id for s in ('S1','S2','S3','S4','S5','S6','S7'))

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def scientific(self, directory: Path, scope: tuple[str, ...]) -> dict:
        """Compare science only, excluding runtime and attempt bookkeeping."""
        with ResultStore(directory/'execution.sqlite3',self.validated,scope) as store:
            rows = {}
            for eid in scope:
                record = store.read_result(eid)
                rows[eid] = tuple(record[k] for k in ('summary','belief_checkpoints','region_history'))
            return rows

    def test_spawn_equivalence(self) -> None:
        # Run real spawned processes, comparing every strategy with serial execution.
        serial = self.root/'serial'; concurrent = self.root/'parallel'
        run_serial(self.validated,serial,episode_ids=self.scope,workers=1)
        result = run_serial(self.validated,concurrent,episode_ids=self.scope,workers=2)
        self.assertEqual((result['completed'],result['error'],result['workers']),(7,0,2))
        self.assertEqual(self.scientific(serial,self.scope),self.scientific(concurrent,self.scope))
        self.assertEqual(execution_status(concurrent)['completed'],7)

    def test_resume_with_changed_workers(self) -> None:
        # Force a commit-boundary interruption in a real parallel batch, then resume serially.
        directory = self.root/'parallel'; scope = self.scope[:4]
        def interrupt(message: str) -> None:
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            run_serial(self.validated,directory,episode_ids=scope,workers=2,progress=interrupt)
        self.assertEqual(execution_status(directory)['completed'],1)
        with ResultStore(directory/'execution.sqlite3',self.validated,scope) as store:
            first = next(eid for eid,status in store.statuses().items() if status=='completed')
            before = store.read_result(first)
        result = resume_serial(directory,workers=1)
        self.assertEqual((result['completed'],result['newly_completed']),(4,3))
        with ResultStore(directory/'execution.sqlite3',self.validated,scope) as store:
            self.assertEqual(store.read_result(first),before)
        reference = self.root/'reference'
        run_serial(self.validated,reference,episode_ids=scope)
        self.assertEqual(self.scientific(directory,scope),self.scientific(reference,scope))

    def test_parallel_resume_noop(self) -> None:
        # A completed batch needs no pool or new attempts even with many workers.
        directory = self.root/'serial'; scope = self.scope[:2]
        run_serial(self.validated,directory,episode_ids=scope)
        with patch.object(parallel,'ProcessPoolExecutor') as pool:
            result = resume_serial(directory,workers=4)
        pool.assert_not_called()
        self.assertEqual(result['newly_completed'],0)

    def test_cli_parallel(self) -> None:
        # CLI accepts multiple workers and forwards the count to the runner.
        with patch('adaptive_uav_sar.run_experiments.load_manifest',return_value=self.validated), \
                patch('adaptive_uav_sar.run_experiments.run_serial',return_value={'completed':2,'selected':2,'error':0}) as run, \
                redirect_stdout(StringIO()):
            self.assertEqual(main(['run','--manifest-dir','unused','--output-dir',str(self.root/'run'),'--limit','2','--workers','4']),0)
        self.assertEqual(run.call_args.kwargs['workers'],4)


if __name__ == '__main__':
    unittest.main()
