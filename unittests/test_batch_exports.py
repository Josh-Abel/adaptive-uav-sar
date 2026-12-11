"""Verify requested labels, missing outcomes and canonical-only history exports."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout, closing
from io import StringIO

from adaptive_uav_sar.experiments.analysis_reconstruction import (
    MAP_METRICS, SUMMARY_FIELDS, PHYSICAL_FIELDS, archive_rows, reconstruct)


class TestReconstruction(unittest.TestCase):
    def setUp(self) -> None:
        # The canonical S3 is reused by a named S5 E0 condition.
        self.episode = dict(episode_id='ep',source_request_id='r1',corruption_id='C0',
            strategy='S3',epsilon_id='E0',epsilon='0.0',row='2',col='3',sensor_seed='1000',request_count='2')
        self.request = dict(request_id='r1',source_episode_id='ep',source_request_id='r1',
            corruption_id='C0',strategy='S3',epsilon_id='E0',epsilon='0.0',row='2',col='3',
            sensor_seed='1000',reference_probability='0.1',corrupted_probability='0.1',
            reference_region_mass='0.3',corrupted_region_mass='0.3',requested_label='T1')
        self.requests = [self.request, dict(self.request,request_id='r2',strategy='S5',
            corruption_id='C1',corrupted_probability='0.0',corrupted_region_mass='0.0',requested_label='T3a')]
        self.maps = {key:dict(metadata=dict(whole_map_tv=tv,corruption_seed=43,
            pre_floor_zero_support_count=n),metrics=dict.fromkeys(MAP_METRICS,tv))
            for key,tv,n in (('C0',0.0,1),('C1',0.6,9))}
        self.summary = dict.fromkeys(SUMMARY_FIELDS)
        self.summary.update(strategy_name='S3',belief_is_operational=True,success=False,
                            distance_traveled=12.0,initial_target_probability=0.0,
                            initial_zero_support_count=2,termination_reason='budget_exhausted')

    def rows(self, status: str = 'completed') -> list[dict]:
        """Reconstruct the tiny fixture for the requested execution state."""
        return reconstruct(self.requests,[self.episode],{'ep':status},
                           {'ep':self.summary} if status=='completed' else {},self.maps)

    def test_requested_metadata(self) -> None:
        # Requested scenario metadata must not be inherited from the source.
        a,b = self.rows()
        self.assertEqual((b['strategy'],b['canonical_strategy']),('S5','S3'))
        self.assertEqual((b['corruption_id'],b['canonical_corruption_id']),('C1','C0'))
        self.assertEqual((b['pre_floor_zero_support_count'],b['pre_floor_target_probability']),(9,0.0))
        self.assertEqual(b['scenario_whole_map_tv'],0.6)
        self.assertEqual(b['cell_probability_ratio'],0.0)
        self.assertEqual(b['requested_label'],'T3a')
        self.assertEqual(a['source_episode_id'],b['source_episode_id'])
        self.assertEqual({k:a[k] for k in PHYSICAL_FIELDS},{k:b[k] for k in PHYSICAL_FIELDS})
        self.assertIs(b['success'],False)

    def test_missing_results(self) -> None:
        # Missing execution is not equivalent to an unsuccessful search.
        for status in ('pending','running','interrupted','error'):
            for row in self.rows(status):
                self.assertFalse(row['result_available'])
                self.assertEqual(row['execution_status'],status)
                self.assertIsNone(row['success'])
                self.assertIsNone(row['distance_traveled'])
                self.assertIsNotNone(row['scenario_whole_map_tv'])

    def test_fanout_and_links(self) -> None:
        # Broken links, fanout and unexpected summary schemas fail explicitly.
        for requests in (self.requests[:1], [self.request,self.request],
                         [self.request,dict(self.requests[1],sensor_seed='1001')]):
            with self.assertRaises(ValueError):
                reconstruct(requests,[self.episode],{'ep':'completed'},{'ep':self.summary},self.maps)
        with self.assertRaises(ValueError):
            reconstruct(self.requests,[self.episode],{'ep':'pending'},{'ep':self.summary},self.maps)

    def test_placeholder(self) -> None:
        # S6 placeholder belief retains its nonoperational flag across aliases.
        self.episode['strategy']='S6'
        self.summary['strategy_name']='S6'
        self.summary['belief_is_operational']=False
        for request in self.requests:
            request['strategy']='S6'
        rows=self.rows()
        self.assertTrue(all(not row['belief_is_operational'] for row in rows))
        self.assertEqual(rows[1]['pre_floor_zero_support_count'],2)
        self.assertEqual(rows[1]['prior_type'],'uniform_placeholder')

    def test_no_selected_episodes(self) -> None:
        # Unselected requests are outside this export, not pending or failed.
        self.assertEqual(reconstruct(self.requests,[self.episode],{}, {},self.maps),[])

    def test_undefined_ratio_and_schema(self) -> None:
        # A zero denominator stays undefined; duplicate or ragged CSVs fail.
        self.requests[1]['reference_probability']='0'
        self.assertIsNone(self.rows()[1]['cell_probability_ratio'])
        for raw in (b'a,a\n1,2\n', b'a,b\n1\n', b'a\n1,2\n'):
            with self.assertRaises(ValueError): archive_rows(raw)
        self.summary.pop('success')
        with self.assertRaises(ValueError): self.rows()


class TestBatchExports(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Build the existing authentic manifest, including verified reuse rules.
        import test_episode_executor as fixtures
        fixture=fixtures.TestEpisodeExecutor
        fixture.setUpClass()
        cls.validated=fixture.validated
        cls.requests=archive_rows(cls.validated.artifacts['manifest.csv'])[1]
        cls.scope=tuple(fixture.examples[s].episode_id for s in ('S1','S6','S3'))

    def setUp(self) -> None:
        from adaptive_uav_sar.experiments.batch_runner import run_serial
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory=Path(tmp.name)/'run'
        run_serial(self.validated,self.directory,episode_ids=self.scope)

    def read(self, name: str, folder: str='exports') -> list[dict[str,str]]:
        """Read the emitted CSV with its ordinary consumer interface."""
        with (self.directory/folder/name).open(newline='') as f:
            return list(csv.DictReader(f))

    def test_exports_and_checksums(self) -> None:
        # Physical histories exist once; all selected aliases link to the result.
        from adaptive_uav_sar.experiments.batch_exports import export_batch
        summary=export_batch(self.directory)
        expected=[r for r in self.requests if r['source_episode_id'] in self.scope]
        self.assertEqual(summary['completed_physical_episodes'],3)
        self.assertEqual(summary['completed_analysis_requests'],len(expected))
        actual=self.read('analysis_results.csv')
        self.assertEqual([r['request_id'] for r in actual],[r['request_id'] for r in expected])
        self.assertEqual(len(self.read('episode_results.csv')),3)
        self.assertEqual(len(self.read('execution_status.csv')),3)
        with closing(sqlite3.connect(self.directory/'execution.sqlite3')) as db:
            for file,table in (('belief_diagnostics.csv','belief_diagnostics'),('region_history.csv','region_history')):
                rows=self.read('histories/'+file)
                self.assertEqual(len(rows),db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0])
                self.assertEqual(len({(r['episode_id'],r['ordinal']) for r in rows}),len(rows))
        for filename,digest in summary['file_sha256'].items():
            self.assertEqual(sha256((self.directory/'exports'/filename).read_bytes()).hexdigest(),digest)

    def test_deterministic_no_replay(self) -> None:
        # Export twice with no new simulation and no changes to the database.
        from adaptive_uav_sar.experiments.batch_exports import export_batch
        before=(self.directory/'execution.sqlite3').read_bytes()
        with patch('adaptive_uav_sar.experiments.episode_executor.EpisodeExecutor.execute',side_effect=AssertionError('replay')):
            a=export_batch(self.directory)
            b=export_batch(self.directory,export_dir=self.directory/'exports2')
        self.assertEqual(a,b)
        self.assertEqual(before,(self.directory/'execution.sqlite3').read_bytes())
        with self.assertRaises(FileExistsError): export_batch(self.directory)

    def test_partial_export(self) -> None:
        # Export a failed attempt without inventing a scientific failure.
        from adaptive_uav_sar.experiments.batch_runner import run_serial
        from adaptive_uav_sar.experiments.batch_exports import export_batch
        partial=self.directory.parent/'partial'
        with patch('adaptive_uav_sar.experiments.batch_runner.EpisodeExecutor.execute',side_effect=RuntimeError('injected')):
            with self.assertRaisesRegex(RuntimeError,'injected'):
                run_serial(self.validated,partial,episode_ids=self.scope)
        summary=export_batch(partial)
        self.assertEqual(summary['completed_physical_episodes'],0)
        self.assertEqual(summary['completed_analysis_requests'],0)
        self.assertEqual(summary['status_counts']['error'],1)
        with (partial/'exports'/'analysis_results.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        self.assertTrue(rows)
        self.assertTrue(all(r['success']=='' and r['result_available']=='False' for r in rows))
        self.assertEqual({r['execution_status'] for r in rows},{'error','pending'})

    def test_named_alias_equivalence(self) -> None:
        # Compare reconstructed fields with direct named simulations, including
        # pre-floor metadata which intentionally differs from canonical labels.
        from adaptive_uav_sar.experiments.episode_executor import EpisodeExecutor
        from adaptive_uav_sar.experiments.analysis_reconstruction import POLICY_FIELDS
        from adaptive_uav_sar.run_simulation import run_prepared_trial, summary_rows
        episodes=archive_rows(self.validated.artifacts['episode_plan.csv'])[1]
        config=json.loads(self.validated.artifacts['experiment_config.json'])
        executor=EpisodeExecutor(self.validated)
        settings=self.validated.matrix.config
        # R8 may have no eligible aliases in the current pilot. Test every
        # present nontrivial rule using an actual request in the archive.
        rules=sorted({rule for r in self.requests for rule in r['reuse_rules'].split(';')
                      if rule and rule!='R1'})
        self.assertTrue(set(('R2','R3','R4','R5','R6','R7')) <= set(rules))
        chosen=[next(r for r in self.requests if rule in r['reuse_rules'].split(';')) for rule in rules]
        ids={r['source_episode_id'] for r in chosen}
        summaries={eid:executor.execute(eid).summary_dict() for eid in sorted(ids)}
        rows={r['request_id']:r for r in reconstruct(self.requests,episodes,
            dict.fromkeys(ids,'completed'),summaries,config['prepared_maps'])}
        for rule,request in zip(rules,chosen):
            with self.subTest(rule=rule):
                trial=run_prepared_trial(self.validated.scenarios[request['corruption_id']],
                    settings.simulation_config(int(request['sensor_seed'])),settings.sensor(),
                    strategies=(request['strategy'],),target_position=(int(request['row']),int(request['col'])),
                    floor_epsilon=float(request['epsilon']))
                expected=summary_rows(trial)[0]
                row=rows[request['request_id']]
                for field in (*PHYSICAL_FIELDS,*POLICY_FIELDS,'scenario_whole_map_tv',
                              'corruption_seed','pre_floor_zero_support_count','pre_floor_target_probability'):
                    self.assertEqual(row[field],expected[field],field)
                self.assertEqual(row['strategy'],expected['strategy_name'])
                self.assertEqual(float(row['epsilon']),expected['probability_floor'])

    def test_cli_and_lock(self) -> None:
        # Export is an idle, lock-protected operation and refuses immutable locations.
        from adaptive_uav_sar.experiments.batch_exports import export_batch
        from adaptive_uav_sar.experiments.coordinator_lock import coordinator_lock,CoordinatorBusyError
        from adaptive_uav_sar.run_experiments import main
        with coordinator_lock(self.directory), self.assertRaises(CoordinatorBusyError):
            export_batch(self.directory)
        with self.assertRaises(ValueError): export_batch(self.directory,export_dir=self.directory/'inputs'/'exports')
        with redirect_stdout(StringIO()):
            self.assertEqual(main(['export','--output-dir',str(self.directory)]),0)
        self.assertTrue((self.directory/'exports'/'export_summary.json').exists())


if __name__ == '__main__':
    unittest.main()
