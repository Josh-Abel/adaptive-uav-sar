"""Test deterministic validation selection, measurement and scientific comparison."""
from pathlib import Path
import json
import sqlite3
import sys
import tempfile
import unittest

from adaptive_uav_sar.experiments.benchmark import (
    benchmark, select_benchmark_scope, stratum, scientific_digest,
    quantile95, timed_command, inspect_run,
)


class TestBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.episodes = [dict(episode_id=f'e{i}',strategy=f'S{i%3}',
                              corruption_id=f'C{(i//3)%2}',epsilon_id='E0')
                         for i in range(24)]

    def test_nested_selection(self) -> None:
        # Scope ordering is invariant to input ordering and nested by size.
        short = select_benchmark_scope(self.episodes,6)
        long = select_benchmark_scope(list(reversed(self.episodes)),12)
        self.assertEqual(short,long[:6])
        self.assertEqual(len(set(long)),12)

    def test_stratum_coverage(self) -> None:
        # Every populated stratum is represented before proportional fill.
        selected = set(select_benchmark_scope(self.episodes,6))
        self.assertEqual({stratum(r) for r in self.episodes if r['episode_id'] in selected},
                         {stratum(r) for r in self.episodes})

    def test_reject_full_and_duplicate_scope(self) -> None:
        # Full workload and malformed episode inventories cannot be selected.
        for n in (0,24,25,True):
            with self.assertRaises(ValueError): select_benchmark_scope(self.episodes,n)
        with self.assertRaises(ValueError): select_benchmark_scope(self.episodes+[self.episodes[0]],3)

    def test_benchmark_bounds(self) -> None:
        # Reject excessive sizes and invalid worker grids before manifest access.
        for sizes,workers in (((201,),(1,)),((21,),(2,)),((21,21),(1,)),((21,),(1,9))):
            with self.assertRaises(ValueError): benchmark(Path('missing'),self.directory,sizes,workers)

    def test_quantile(self) -> None:
        # Nearest-rank p95 remains meaningful for very small validation batches.
        self.assertEqual(quantile95(range(1,101)),95)
        self.assertEqual(quantile95([3]),3)
        with self.assertRaises(ValueError): quantile95([])

    def make_database(self) -> Path:
        """Build a minimal SQLite fixture with the actual scientific column names."""
        path = self.directory/'execution.sqlite3'
        with sqlite3.connect(path) as db:
            db.executescript('''CREATE TABLE episode_results(episode_id TEXT, summary_json TEXT, simulation_seconds REAL, extraction_seconds REAL);
                CREATE TABLE belief_diagnostics(episode_id TEXT, ordinal INTEGER, record_json TEXT);
                CREATE TABLE region_history(episode_id TEXT, ordinal INTEGER, record_json TEXT);
                CREATE TABLE episode_status(episode_id TEXT, status TEXT);
                CREATE TABLE execution_attempts(episode_id TEXT);''')
            db.execute('INSERT INTO episode_results VALUES (?,?,?,?)',('e0','{}',2.,.1))
            db.execute('INSERT INTO belief_diagnostics VALUES (?,?,?)',('e0',0,'{}'))
            db.execute('INSERT INTO episode_status VALUES (?,?)',('e0','completed'))
            db.execute('INSERT INTO execution_attempts VALUES (?)',('e0',))
        return path

    def test_scientific_digest(self) -> None:
        # Timing variation does not change the scientific digest; history does.
        path = self.make_database()
        initial = scientific_digest(path)
        with sqlite3.connect(path) as db: db.execute('UPDATE episode_results SET simulation_seconds=10')
        self.assertEqual(initial,scientific_digest(path))
        with sqlite3.connect(path) as db: db.execute("UPDATE belief_diagnostics SET record_json='null'")
        self.assertNotEqual(initial,scientific_digest(path))

    def test_inspection(self) -> None:
        # Incomplete stratum coverage must not yield a weighted runtime estimate.
        self.make_database()
        (self.directory/'execution_summary.json').write_text(json.dumps(dict(completed=1,error=0,selected=1,elapsed_seconds=3)))
        result = inspect_run(self.directory,('e0',),self.episodes)
        self.assertIsNone(result['rough_projected_batch_seconds'])
        self.assertEqual(result['simulation_p95_seconds'],2.)
        with self.assertRaises(ValueError): inspect_run(self.directory,('e1',),self.episodes)

    def test_timed_command(self) -> None:
        # Real subprocess output and nonzero exit status are captured separately.
        log = self.directory/'ok.log'
        result = timed_command([sys.executable,'-c','print(123)'],log)
        self.assertEqual(log.read_text().strip(),'123')
        self.assertGreater(result['wall_seconds'],0)
        with self.assertRaises(RuntimeError):
            timed_command([sys.executable,'-c','raise SystemExit(2)'],self.directory/'error.log')


class TestBenchmarkIntegration(unittest.TestCase):
    def test_real_matched_runs(self) -> None:
        # Real simulator, spawned workers, export and completed no-op resume.
        from test_episode_executor import TestEpisodeExecutor
        TestEpisodeExecutor.setUpClass()
        validated = TestEpisodeExecutor.validated
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root/'manifest'
            manifest.mkdir()
            for name, data in validated.artifacts.items():
                (manifest/name).write_bytes(data)
            report = benchmark(manifest,root/'benchmark',(3,),(1,2))
            self.assertEqual(len(report['records']),2)
            a,b = report['records']
            self.assertEqual(a['scientific_sha256'],b['scientific_sha256'])
            self.assertEqual(a['expected_requests'],b['expected_requests'])
            self.assertEqual(a['attempt_count'],3)
            self.assertEqual(b['attempt_count'],3)
            self.assertEqual(json.loads((root/'benchmark/benchmark_report.json').read_text())['total_physical_episodes'],len(validated.plan.episodes))


if __name__ == '__main__':
    unittest.main()
