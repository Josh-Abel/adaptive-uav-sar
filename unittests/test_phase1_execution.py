"""Step 1.4 tests. Only tiny synthetic flights, no historical archive needed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.game_plan_3 import phase1 as runner
from adaptive_uav_sar.game_plan_3.phase1_inputs import (
    Case, MAPS, Study, _baselines, _cases, _maps, load_study, rows)
from adaptive_uav_sar.game_plan_3.controls import make_control
from adaptive_uav_sar.search_strategies.fixed_rank import FixedRankedStrategy
from adaptive_uav_sar.search_strategies.adaptive_greedy import AdaptiveGreedyStrategy
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.simulation.simulator import Simulator


def small_study():
    cfg = SimulationConfig(regions_per_axis=2, start_position=(0, 0), random_seed=1017,
                           search_budget=25, snapshot_after_sweep=False)
    sensor = DetectionModel(.8)
    prior = np.kron([[.4, .3], [.2, .1]], np.ones((2, 2)) / 4)
    mask = np.ones_like(prior, dtype=bool)
    c = Case('C0', 'test', 3, 3, 1017)
    refs = {}
    for name, p in [('S2', FixedRankedStrategy()), ('S3', AdaptiveGreedyStrategy())]:
        result = Simulator(cfg, sensor, p, name).run(prior, (3, 3))
        summary = result.summary()
        refs[c.case_id, name] = dict(source_episode_id='mock_' + name, **{
            k: '' if summary[k] is None else str(summary[k]) for k in (
                'termination_reason', 'success', 'distance_traveled', 'target_cell_observation_count',
                'first_target_cell_observation_distance', 'observation_count', 'completed_sweeps',
                'failure_class')})
    return Study(cfg, sensor, {'C0': (prior, mask, mask)}, (c,), refs, {})


def flight(seed=1017, target=(0, 0), budget=25):
    config = SimulationConfig(regions_per_axis=2, start_position=(0, 0),
                              search_budget=budget, random_seed=seed)
    return Simulator(config, DetectionModel(.8), make_control('C-C')).run(
        np.kron([[.4, .3], [.2, .1]], np.ones((2, 2)) / 4), target)


class TestInputs(unittest.TestCase):
    def test_pair_grid(self):
        registry = [dict(target_id=str(i), row=0, col=i) for i in range(45)]
        pairs = [dict(t, corruption_id=m) for t in registry for m in MAPS]
        cases = _cases(registry, pairs)
        self.assertEqual(len({c.case_id for c in cases}), 9450)
        self.assertEqual(sum(c.map_id != 'C0' for c in cases), 8100)
        for bad in (pairs[:-1], pairs + pairs[:1], [dict(pairs[0], col=2)] + pairs[1:]):
            with self.assertRaises(ValueError):
                _cases(registry, bad)

    def test_aliases(self):
        study = small_study()
        case = study.cases[0]
        data = [dict(group='B', epsilon_id='E0', strategy=s, corruption_id='C0', target_id='test',
                     sensor_seed='1017', row='3', col='3', result_available='True',
                     execution_status='completed', **study.baselines[case.case_id, s])
                for s in ('S2', 'S3')]
        self.assertEqual(_baselines(data + [dict(data[0], requested_label='other')], (case,)),
                         study.baselines)
        for bad in (data[:1], data + [dict(data[0], source_episode_id='different')]):
            with self.assertRaises(ValueError):
                _baselines(bad, (case,))

    def test_modified_config(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'phase6_controlled_execution/inputs'
            path.mkdir(parents=True)
            (path / 'experiment_config.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Historical file differs'):
                load_study(Path(d))

    def test_invalid_map(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'maps.npz'
            np.savez(path, wrong=np.zeros((100, 100)))
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                _maps(path, {})


class TestMetrics(unittest.TestCase):
    def test_first_and_later(self):
        for seed, attempts in [(42, 1), (1017, 4)]:
            r = runner.outcome(flight(seed))
            self.assertEqual(r['target_cell_observation_count'], attempts)
            self.assertEqual(r['first_hit'], attempts == 1)
            self.assertEqual(r['later_hit'], attempts > 1)
            self.assertEqual(r['repeat_opportunity'], attempts > 1)
            self.assertEqual(r['first_hit'] + r['later_hit'], r['success'])

    def test_miss_vs_never_observed(self):
        missed = runner.outcome(flight(budget=2))
        unseen = runner.outcome(flight(target=(3, 3), budget=2))
        self.assertTrue(missed['observed_without_detection'])
        self.assertTrue(missed['first_miss'])
        self.assertFalse(missed['repeat_opportunity'])
        self.assertFalse(unseen['ever_observed'])
        self.assertIsNone(unseen['first_target_cell_observation_distance'])
        self.assertEqual(unseen['penalized_distance'], 2)

    def test_exact_deadline(self):
        r = flight(42, (1, 1), 2)
        a, b = runner.checkpoints(r, (1, 2))
        self.assertTrue(a['still_searching'])
        self.assertFalse(a['detected_by'])
        self.assertTrue(b['detected_by'])
        self.assertFalse(b['still_searching'])
        self.assertEqual(b['unique_cells'], 3)

    def test_revisit_counts(self):
        r = flight(target=(3, 3))
        end, = runner.checkpoints(r, (25,))
        self.assertEqual(end['region_revisits'], r.region_revisits)
        self.assertGreater(end['region_revisits'], 0)
        self.assertEqual(end['unique_cells'], r.unique_valid_cells_observed)
        self.assertFalse(end['still_searching'])

    def test_distance_tolerance(self):
        self.assertFalse(runner.differences({'distance_traveled': 1.}, {'distance_traveled': '1.000000001'}))
        self.assertTrue(runner.differences({'distance_traveled': 1.}, {'distance_traveled': '1.001'}))


class TestRunner(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.plan = self.root / 'plan'
        self.out = self.root / 'out'
        self.study = small_study()
        self.ids = [self.study.cases[0].case_id]
        with patch.object(Simulator, 'run', side_effect=AssertionError('Unexpected flight')):
            self.report = runner.prepare(self.study, self.plan)

    def execute(self, ids=None):
        return runner.execute(self.study, self.plan, self.out, self.ids if ids is None else ids)

    def test_no_flights_in_preparation(self):
        self.assertEqual(self.report['simulations_executed'], 0)
        self.assertEqual(self.report['planned_outcomes'], 5)
        self.assertEqual(len(list(rows(self.plan / 'cases.csv'))), 1)

    def test_export_bundle(self):
        report = self.execute()
        self.assertEqual(report['historical_checks'], 2)
        self.assertEqual(report['simulations_executed'], 5)
        records = list(rows(self.out / 'outcomes.csv'))
        self.assertEqual([r['strategy_name'] for r in records], list(runner.POLICIES))
        self.assertEqual(len(list(rows(self.out / 'checkpoints.csv'))), 20)
        pairs = [json.loads(line) for line in (self.out / 'divergences.jsonl').read_text().splitlines()]
        self.assertEqual([(p['left'], p['right']) for p in pairs], list(runner.PAIRS))
        for name, checksum in report['sha256'].items():
            self.assertEqual(runner.digest(self.out / name), checksum)

    def test_refuse_overwrite(self):
        with self.assertRaises(FileExistsError):
            runner.prepare(self.study, self.plan)
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            self.execute()

    def test_historical_output_blocked(self):
        with self.assertRaisesRegex(ValueError, 'historical directories'):
            runner.main(['prepare', '--results', str(self.root), '--out',
                         str(self.root / 'phase6_controlled_execution/new')])

    def test_invalid_scope(self):
        for ids in ([], ['bad'], self.ids * 2):
            with self.assertRaises(ValueError):
                self.execute(ids)
        self.assertFalse(self.out.exists())

    def test_plan_changed(self):
        (self.plan / 'cases.csv').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Plan changed'):
            self.execute()

    def test_source_changed(self):
        with patch.object(runner, '_environment', return_value={}):
            with self.assertRaisesRegex(ValueError, 'runtime changed'):
                self.execute()

    def test_stop_on_baseline_difference(self):
        self.study.baselines[self.ids[0], 'S2']['distance_traveled'] = '-1'
        with self.assertRaisesRegex(ValueError, 'historical mismatch'):
            self.execute()
        self.assertFalse((self.out / 'summary.json').exists())
        self.assertIn('distance_traveled', next(rows(self.out / 'outcomes.csv'))['mismatched_fields'])

    def test_stop_on_physical_mismatch(self):
        with patch.object(runner, 'first_divergence', return_value={'status': 'physical_mismatch'}):
            with self.assertRaisesRegex(ValueError, 'Physical mismatch'):
                self.execute()
        self.assertFalse((self.out / 'summary.json').exists())


if __name__ == '__main__':
    unittest.main()
