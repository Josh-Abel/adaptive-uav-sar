"""Validate serial orchestration, durable progress and scope isolation."""
from contextlib import redirect_stdout, redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.experiments.batch_runner import MAP_FIELDS, run_serial, select_scope
from adaptive_uav_sar.experiments.result_store import ResultStore
from adaptive_uav_sar.run_experiments import main
import test_episode_executor as fixtures


class TestBatchRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Reuse the real manifest and canonical runner fixture from Step 6.10.3.
        fixture = fixtures.TestEpisodeExecutor
        fixture.setUpClass()
        cls.validated = fixture.validated
        cls.scope = tuple(fixture.examples[s].episode_id for s in ('S1','S6','S3'))

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / 'run'

    def run_batch(self, **kwargs: object) -> dict:
        """Execute the selected subset in a new validation directory."""
        return run_serial(self.validated, self.output, episode_ids=self.scope, **kwargs)

    def test_scope_order(self) -> None:
        # Limits are reproducible and explicit IDs preserve the requested order.
        expected = tuple(sorted(e.episode_id for e in self.validated.plan.episodes)[:2])
        self.assertEqual(select_scope(self.validated, limit=2), expected)
        self.assertEqual(select_scope(self.validated, episode_ids=self.scope), self.scope)

    def test_invalid_scope(self) -> None:
        # Missing, conflicting, duplicate, alias and full scopes are refused.
        total = len(self.validated.plan.episodes)
        variants = ({}, {'limit':0}, {'limit':True}, {'limit':total},
                    {'episode_ids':()}, {'episode_ids':(self.scope[0],)*2},
                    {'episode_ids':(self.validated.matrix.requests[0].request_id,)},
                    {'episode_ids':tuple(e.episode_id for e in self.validated.plan.episodes)},
                    {'limit':1,'episode_ids':self.scope})
        for options in variants:
            with self.subTest(options=list(options)), self.assertRaises(ValueError):
                select_scope(self.validated, **options)

    def test_end_to_end(self) -> None:
        # Real canonical payloads survive persistence and progress is reported after commit.
        messages = []
        state = self.run_batch(progress=messages.append)
        self.assertEqual(state['completed'],3)
        self.assertEqual(state['error'],0)
        self.assertEqual(len(messages),3)
        self.assertIn('Completed 3/3',messages[-1])
        with ResultStore(self.output/'execution.sqlite3',self.validated,self.scope) as store:
            self.assertEqual(store.statuses(),dict.fromkeys(self.scope,'completed'))
            self.assertEqual(store.read_result(self.scope[0])['summary']['strategy_name'],'S1')
        self.assertEqual(json.loads((self.output/'execution_summary.json').read_text()),state)

    def test_artifacts_and_maps(self) -> None:
        # Copy exact input bytes and store each distinct map array only once.
        run_serial(self.validated,self.output,limit=1)
        config = json.loads((self.output/'execution_config.json').read_text())
        self.assertEqual(config['purpose'],'validation_only')
        self.assertEqual(config['manifest_digest'],self.validated.manifest_digest)
        for name, data in self.validated.artifacts.items():
            self.assertEqual((self.output/'inputs'/name).read_bytes(),data)
        path = self.output/config['maps']['file']
        self.assertEqual(sha256(path.read_bytes()).hexdigest(),config['maps']['sha256'])
        with np.load(path,allow_pickle=False) as archive:
            self.assertEqual(len(archive.files),config['maps']['unique_arrays'])
            self.assertLess(len(archive.files),len(MAP_FIELDS)*len(self.validated.scenarios))
            for name, scenario in self.validated.scenarios.items():
                for field in MAP_FIELDS:
                    np.testing.assert_array_equal(archive[config['maps']['maps'][name][field]],getattr(scenario,field))

    def test_existing_directory(self) -> None:
        # No existing execution directory is overwritten or reused.
        self.output.mkdir()
        marker = self.output/'marker'; marker.write_text('keep')
        with self.assertRaises(FileExistsError): self.run_batch()
        self.assertEqual(marker.read_text(),'keep')

    def test_fail_fast(self) -> None:
        # Stop after an unexpected simulator exception; later episodes remain pending.
        with patch('adaptive_uav_sar.experiments.batch_runner.EpisodeExecutor.execute',side_effect=RuntimeError('test failure')) as execute:
            with self.assertRaisesRegex(RuntimeError,'test failure'): self.run_batch()
        self.assertEqual(execute.call_count,1)
        with ResultStore(self.output/'execution.sqlite3',self.validated,self.scope) as store:
            self.assertEqual(store.statuses()[self.scope[0]],'error')
            self.assertEqual(store.statuses()[self.scope[1]],'pending')
        self.assertEqual(json.loads((self.output/'execution_summary.json').read_text())['error'],1)

    def test_continue_on_error(self) -> None:
        # Explicit continuation records errors but still runs remaining selected episodes.
        from adaptive_uav_sar.experiments.episode_executor import EpisodeExecutor
        execute = EpisodeExecutor(self.validated).execute
        def fail_first(eid: str):
            if eid == self.scope[0]: raise RuntimeError('first failure')
            return execute(eid)
        with patch('adaptive_uav_sar.experiments.batch_runner.EpisodeExecutor.execute',side_effect=fail_first):
            state = self.run_batch(continue_on_error=True)
        self.assertEqual((state['completed'],state['error']),(2,1))

    def test_persistence_failure(self) -> None:
        # Do not classify a database failure as a failed search or keep scheduling.
        with patch.object(ResultStore,'commit_episode',side_effect=OSError('disk failure')):
            with self.assertRaisesRegex(OSError,'disk failure'): self.run_batch(continue_on_error=True)
        with ResultStore(self.output/'execution.sqlite3',self.validated,self.scope) as store:
            self.assertEqual(store.statuses()[self.scope[0]],'running')
            self.assertEqual(store.statuses()[self.scope[1]],'pending')

    def test_interrupt(self) -> None:
        # KeyboardInterrupt remains an unfinished attempt for Step 6.10.6.
        with patch('adaptive_uav_sar.experiments.batch_runner.EpisodeExecutor.execute',side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt): self.run_batch()
        state = json.loads((self.output/'execution_summary.json').read_text())
        self.assertEqual((state['running'],state['error'],state['pending']),(1,0,2))

    def test_cli_requires_scope(self) -> None:
        # Reject implicit execution, conflicting scope flags and invalid worker counts before loading.
        base = ['run','--manifest-dir','unused','--output-dir',str(self.output)]
        with patch('adaptive_uav_sar.run_experiments.load_manifest') as loader, redirect_stderr(StringIO()):
            for extra in ([],['--all','--limit','1'],['--limit','1','--workers','0']):
                with self.assertRaises(SystemExit): main(base+extra)
            loader.assert_not_called()

    def test_cli_validate(self) -> None:
        # Validation subcommand must not execute searches.
        with patch('adaptive_uav_sar.run_experiments.load_manifest',return_value=self.validated), \
                patch('adaptive_uav_sar.run_experiments.run_serial') as run, redirect_stdout(StringIO()):
            self.assertEqual(main(['validate','--manifest-dir','unused']),0)
            run.assert_not_called()

    def test_cli_run(self) -> None:
        # CLI forwards an explicit limit and reports success for a completed subset.
        with patch('adaptive_uav_sar.run_experiments.load_manifest',return_value=self.validated), redirect_stdout(StringIO()):
            self.assertEqual(main(['run','--manifest-dir','unused','--output-dir',str(self.output),'--limit','1']),0)
        self.assertEqual(json.loads((self.output/'execution_summary.json').read_text())['completed'],1)


if __name__ == '__main__':
    unittest.main()
