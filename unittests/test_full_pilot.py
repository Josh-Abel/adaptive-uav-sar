"""Test explicit full-pilot authorization without running the actual pilot."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from adaptive_uav_sar.experiments.batch_runner import (
    execution_purpose, execution_status, resume_serial, run_serial, select_scope,
)
from adaptive_uav_sar.run_experiments import main


class TestFullPilotScope(unittest.TestCase):
    def setUp(self) -> None:
        self.validated = SimpleNamespace(
            plan=SimpleNamespace(episodes=[SimpleNamespace(episode_id=e) for e in ('c','a','b')]),
            matrix=SimpleNamespace(config=SimpleNamespace(seed_schedule='pilot')))

    def test_explicit_full_scope(self) -> None:
        # Only the explicit all flag can select the entire canonical inventory.
        scope = select_scope(self.validated, all_episodes=True)
        self.assertEqual(scope, ('a','b','c'))
        self.assertEqual(execution_purpose(self.validated, scope), 'full_pilot')
        self.assertEqual(execution_purpose(self.validated, select_scope(self.validated,limit=2)), 'validation_only')
        for options in ({'limit':3}, {'episode_ids':scope}, {'all_episodes':1},
                        {'all_episodes':True,'limit':1}, {'all_episodes':True,'episode_ids':('a',)}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                select_scope(self.validated, **options)

    def test_nonpilot_full_scope(self) -> None:
        # Controlled is now permitted; extended remains validation-only.
        self.validated.matrix.config.seed_schedule = 'controlled'
        scope = select_scope(self.validated, all_episodes=True)
        self.assertEqual(scope, ('a','b','c'))
        self.assertEqual(execution_purpose(self.validated, scope), 'full_controlled')
        self.validated.matrix.config.seed_schedule = 'extended'
        with self.assertRaises(ValueError):
            select_scope(self.validated, all_episodes=True)
        self.assertEqual(select_scope(self.validated, limit=1), ('a',))

    def test_cli_full_flag(self) -> None:
        # The CLI explicitly forwards the full flag; no real execution here.
        args = ['run','--manifest-dir','unused','--output-dir','unused','--all','--workers','1']
        with patch('adaptive_uav_sar.run_experiments.load_manifest', return_value=self.validated), \
                patch('adaptive_uav_sar.run_experiments.run_serial', return_value={
                    'purpose':'full_pilot','completed':3,'selected':3,'error':0}) as run, \
                redirect_stdout(StringIO()) as output:
            self.assertEqual(main(args), 0)
        self.assertIs(run.call_args.kwargs['all_episodes'], True)
        self.assertIn('Full pilot: 3/3 completed; 0 errors', output.getvalue())

    def test_cli_conflicting_scope(self) -> None:
        # Conflicting authorization fails before manifest loading or execution.
        base = ['run','--manifest-dir','unused','--output-dir','unused','--all']
        with patch('adaptive_uav_sar.run_experiments.load_manifest') as load, redirect_stderr(StringIO()):
            for extra in (['--limit','1'], ['--episode-id','a']):
                with self.assertRaises(SystemExit): main(base+extra)
            load.assert_not_called()


class TestFullPilotIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Authentic manifest fixture; every full-scope test is bounded below.
        from test_episode_executor import TestEpisodeExecutor
        TestEpisodeExecutor.setUpClass()
        cls.validated = TestEpisodeExecutor.validated
        cls.scope = select_scope(cls.validated, all_episodes=True)

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)/'pilot'

    def test_interrupted_full_scope_resume_export(self) -> None:
        # Commit one genuine episode then deliberately interrupt. Resume the
        # next one with the same ID and seed, interrupt again, and export only
        # the two committed physical results and all planned request rows.
        from adaptive_uav_sar.experiments.episode_executor import EpisodeExecutor
        from adaptive_uav_sar.experiments.batch_exports import export_batch
        from adaptive_uav_sar.experiments.result_store import ResultStore
        execute = EpisodeExecutor(self.validated).execute
        first, second, third = self.scope[:3]
        def first_only(eid: str):
            if eid != first:
                raise KeyboardInterrupt
            return execute(eid)
        with patch.object(EpisodeExecutor,'execute',side_effect=first_only) as calls:
            with self.assertRaises(KeyboardInterrupt):
                run_serial(self.validated,self.output,all_episodes=True)
        self.assertEqual([c.args[0] for c in calls.call_args_list],[first,second])
        state = execution_status(self.output)
        self.assertEqual((state['purpose'],state['selected'],state['completed'],state['running']),
                         ('full_pilot',len(self.scope),1,1))
        with ResultStore(self.output/'execution.sqlite3',self.validated,self.scope) as store:
            original = store.read_result(first)
        def second_only(eid: str):
            if eid != second:
                raise KeyboardInterrupt
            return execute(eid)
        with patch.object(EpisodeExecutor,'execute',side_effect=second_only) as calls:
            with self.assertRaises(KeyboardInterrupt): resume_serial(self.output)
        self.assertEqual([c.args[0] for c in calls.call_args_list],[second,third])
        with ResultStore(self.output/'execution.sqlite3',self.validated,self.scope) as store:
            self.assertEqual(store.read_result(first),original)
        with sqlite3.connect(self.output/'execution.sqlite3') as db:
            self.assertEqual(db.execute('SELECT outcome FROM execution_attempts WHERE episode_id=? ORDER BY attempt',(second,)).fetchall(), [('interrupted',),('completed',)])
        with patch.object(EpisodeExecutor,'execute') as replay:
            exported = export_batch(self.output)
            replay.assert_not_called()
        self.assertEqual(exported['purpose'],'full_pilot')
        self.assertEqual(exported['selected_physical_episodes'],len(self.scope))
        self.assertEqual(exported['completed_physical_episodes'],2)
        self.assertEqual(exported['selected_analysis_requests'],len(self.validated.matrix.requests))
        self.assertLess(exported['completed_analysis_requests'],exported['selected_analysis_requests'])

    def test_scope_and_purpose_tampering(self) -> None:
        # Do not relabel a validation directory as a pilot or shrink a pilot.
        from adaptive_uav_sar.experiments.episode_executor import EpisodeExecutor
        with patch.object(EpisodeExecutor,'execute',side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                run_serial(self.validated,self.output,all_episodes=True)
        path = self.output/'execution_config.json'
        config = json.loads(path.read_text())
        for change in ({'purpose':'validation_only'}, {'purpose':'full_controlled'},
                       {'episode_ids':list(self.scope[:1])},
                       {'episode_ids':list(reversed(self.scope))}):
            path.write_text(json.dumps(dict(config,**change)))
            with patch.object(EpisodeExecutor,'execute') as execute, self.assertRaises(ValueError):
                resume_serial(self.output)
            execute.assert_not_called()
        path.write_text(json.dumps(config))
        self.assertEqual(execution_status(self.output)['purpose'],'full_pilot')


if __name__ == '__main__':
    unittest.main()
