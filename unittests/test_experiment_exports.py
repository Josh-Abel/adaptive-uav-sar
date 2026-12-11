"""Tests for compact history serialization and matched trial integration."""
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.experiment_exports import (
    BELIEF_FIELDS, REGION_FIELDS, belief_diagnostic_rows, region_history_rows,
    save_trial_histories, write_history_csv,
)
from adaptive_uav_sar.simulation.belief_diagnostics import BeliefCheckpoint
from adaptive_uav_sar.simulation.region_history import RegionVisit


def read_csv(path):
    """Return the header and rows without coercing missing values into zeros."""
    with Path(path).open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        return tuple(reader.fieldnames), list(reader)


def csv_values(row):
    """Reference representation for ordinary CSV scalar serialization."""
    return {key: '' if value is None else str(value) for key, value in row.items()}


def sample_trial():
    """Small serialization fixture with two strategies and coincident checkpoints."""
    cp = BeliefCheckpoint('initial', 0, 0, 0., 0, .1, .25, 2, None)
    visit = RegionVisit(0, 1, 0., None, 0., False, .25)
    return SimpleNamespace(
        results=(SimpleNamespace(strategy_name='S3',
                                 belief_checkpoints=(cp, replace(cp, reason='final')),
                                 region_history=(visit,)),
                 SimpleNamespace(strategy_name='S6', belief_checkpoints=(cp,),
                                 region_history=(replace(visit, entry_distance=0., completed=True),))),
        metadata={'strategy_metadata': {'S3': {'belief_is_operational': True},
                                       'S6': {'belief_is_operational': False}}})


class TestHistorySerialization(unittest.TestCase):
    def test_belief_schema(self):
        # Pin the public column ordering, even when no checkpoints are available.
        self.assertEqual(BELIEF_FIELDS, ('strategy_name', 'belief_is_operational', 'reason',
            'observation_count', 'completed_sweeps', 'total_distance', 'bayesian_update_count',
            'target_cell_probability', 'target_region_probability', 'target_region_rank', 'entropy_bits'))

    def test_region_schema(self):
        # Pin the public region schema independently of the belief schema.
        self.assertEqual(REGION_FIELDS, ('strategy_name', 'belief_is_operational', 'selection_index',
            'region_id', 'selection_distance', 'entry_distance', 'end_distance', 'completed',
            'probability_at_selection'))

    def test_belief_rows(self):
        # All checkpoint fields survive, including distinct coincident initial and final records.
        trial = sample_trial(); rows = list(belief_diagnostic_rows(trial))
        self.assertEqual([r['reason'] for r in rows], ['initial', 'final', 'initial'])
        self.assertEqual(rows[0], dict(strategy_name='S3', belief_is_operational=True,
                                       **asdict(trial.results[0].belief_checkpoints[0])))

    def test_region_rows(self):
        # Every region field is preserved, even for incomplete visits.
        trial = sample_trial(); rows = list(region_history_rows(trial))
        self.assertEqual(rows[0], dict(strategy_name='S3', belief_is_operational=True,
                                       **asdict(trial.results[0].region_history[0])))
        self.assertEqual(len(rows), 2)

    def test_s6_operational_flag(self):
        # S6 numerical placeholder records must remain identifiable in both exports.
        trial = sample_trial()
        for generate in (belief_diagnostic_rows, region_history_rows):
            for row in generate(trial):
                self.assertEqual(row['belief_is_operational'], row['strategy_name'] != 'S6')

    def test_round_trip(self):
        # CSV serialization preserves every dataclass field with the expected text encoding.
        trial = sample_trial()
        with tempfile.TemporaryDirectory() as directory:
            save_trial_histories(trial, directory)
            for name, fields, generate in (('belief_diagnostics.csv', BELIEF_FIELDS, belief_diagnostic_rows),
                                           ('region_history.csv', REGION_FIELDS, region_history_rows)):
                header, rows = read_csv(Path(directory) / name)
                self.assertEqual(header, fields)
                self.assertEqual(rows, [csv_values(r) for r in generate(trial)])

    def test_null_zero_bool(self):
        # A missing entry is not a zero-distance entry; False is not a missing flag.
        with tempfile.TemporaryDirectory() as directory:
            save_trial_histories(sample_trial(), directory)
            _, rows = read_csv(Path(directory) / 'region_history.csv')
            self.assertEqual((rows[0]['entry_distance'], rows[1]['entry_distance']), ('', '0.0'))
            self.assertEqual((rows[0]['completed'], rows[1]['completed']), ('False', 'True'))
            _, checkpoints = read_csv(Path(directory) / 'belief_diagnostics.csv')
            self.assertEqual(checkpoints[0]['entropy_bits'], '')
            self.assertEqual(checkpoints[0]['observation_count'], '0')

    def test_empty_histories(self):
        # Header-only files remain machine-readable when neither history has records.
        trial = sample_trial()
        for result in trial.results:
            result.belief_checkpoints = (); result.region_history = ()
        with tempfile.TemporaryDirectory() as directory:
            save_trial_histories(trial, directory)
            self.assertEqual(read_csv(Path(directory) / 'belief_diagnostics.csv'), (BELIEF_FIELDS, []))
            self.assertEqual(read_csv(Path(directory) / 'region_history.csv'), (REGION_FIELDS, []))

    def test_no_overwrite(self):
        # The standalone writer must not replace an existing file.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'history.csv'; path.write_text('original')
            with self.assertRaises(FileExistsError):
                write_history_csv(path, REGION_FIELDS, ())
            self.assertEqual(path.read_text(), 'original')

    def test_no_mutation(self):
        # Mutating generated row dictionaries must not modify immutable source records.
        trial = sample_trial(); row = next(region_history_rows(trial)); row['region_id'] = 999
        self.assertEqual(trial.results[0].region_history[0].region_id, 1)


class TestExportIntegration(unittest.TestCase):
    def setUp(self):
        from adaptive_uav_sar import run_simulation as runner
        from adaptive_uav_sar.simulation.config import SimulationConfig
        from adaptive_uav_sar.simulation.detection_model import DetectionModel
        self.runner = runner
        self.config = SimulationConfig(regions_per_axis=2, start_position=(0, 0),
                                       search_budget=20, snapshot_after_sweep=False)
        self.sensor = DetectionModel(0.)
        self.truth = np.arange(1., 17.).reshape(4, 4); self.truth /= self.truth.sum()

    def trial(self, **kwargs):
        options = dict(strategies=('S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7'),
                       target_position=(3, 3), alpha=0.)
        options.update(kwargs)
        return self.runner.run_trial(self.truth, self.config, self.sensor, **options)

    def check_exports(self, trial, path):
        self.runner.save_trial(trial, path, export_histories=True)
        for name, fields, generate in (('belief_diagnostics.csv', BELIEF_FIELDS, belief_diagnostic_rows),
                                       ('region_history.csv', REGION_FIELDS, region_history_rows)):
            self.assertEqual(read_csv(path / name), (fields, [csv_values(r) for r in generate(trial)]))

    def test_default_files(self):
        # Existing callers still get precisely the original three output files.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trial'; self.runner.save_trial(self.trial(), path)
            self.assertEqual({p.name for p in path.iterdir()}, {'summary.csv', 'metadata.json', 'scenario_maps.npz'})

    def test_all_strategies_and_corruptions(self):
        # Exercise actual simulations and round-trip histories across all corruption families.
        for family in ('spatial_displacement', 'incorrect_confidence', 'incorrect_relative_weighting'):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as directory:
                trial = self.trial(corruption=family, alpha=.25, weighting_m=2, weighting_k=2)
                path = Path(directory) / 'trial'; self.check_exports(trial, path)
                self.assertEqual({r.strategy_name for r in trial.results}, set(f'S{i}' for i in range(1, 8)))
                _, rows = read_csv(path / 'summary.csv')
                self.assertEqual(len(rows), 7)
                self.assertEqual([r['failure_class'] for r in rows], [r.failure_class for r in trial.results])

    def test_prepared_reuse(self):
        # Reuse one scenario for different targets and seeds without regenerating maps.
        scenario = self.runner.prepare_scenario(self.truth, self.config, alpha=.25)
        with tempfile.TemporaryDirectory() as directory:
            for i, target in enumerate(((0, 0), (3, 3))):
                trial = self.runner.run_prepared_trial(scenario, replace(self.config, random_seed=i),
                    self.sensor, strategies=('S2', 'S3', 'S6'), target_position=target)
                self.check_exports(trial, Path(directory) / str(i))
                self.assertIs(trial.corrupted_prior, scenario.corrupted_prior)

    def test_logging_combinations(self):
        # Full snapshots and compact histories are independent; entropy requires compact logging to be useful.
        for full in (False, True):
            for compact, entropy in ((False, False), (True, False), (True, True)):
                with self.subTest(full=full, compact=compact, entropy=entropy), tempfile.TemporaryDirectory() as directory:
                    self.config = replace(self.config, snapshot_after_sweep=full,
                        log_belief_checkpoints=compact, log_belief_entropy=entropy)
                    trial = self.trial(strategies=('S3',)); path = Path(directory) / 'trial'
                    self.check_exports(trial, path)
                    result = trial.results[0]
                    self.assertEqual(bool(result.belief_history), full)
                    self.assertEqual(bool(result.belief_checkpoints), compact)
                    self.assertTrue(result.region_history)
                    self.assertTrue(all((c.entropy_bits is not None) == entropy for c in result.belief_checkpoints))

    def test_no_reexecution_or_materialization(self):
        # Export already computed records without calling the simulator or posterior materializer.
        from adaptive_uav_sar.simulation.detection_model import BeliefMap
        trial = self.trial()
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(self.runner.Simulator, 'run', side_effect=AssertionError('rerun')), \
             patch.object(BeliefMap, 'normalized_map', side_effect=AssertionError('materialization')):
            self.check_exports(trial, Path(directory) / 'trial')

    def test_existing_directory(self):
        # Adding histories must not weaken the existing no-overwrite rule.
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                self.runner.save_trial(self.trial(), Path(directory), export_histories=True)

    def test_invalid_export_flag(self):
        # Reject non-Boolean API arguments before creating the destination.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trial'
            with self.assertRaises(ValueError):
                self.runner.save_trial(self.trial(), path, export_histories='yes')
            self.assertFalse(path.exists())

    def test_cli_requires_output(self):
        # Validate missing output before the runner can execute.
        with patch('sys.argv', ['runner', '--export-histories']), \
             patch.object(self.runner, 'run_trial', side_effect=AssertionError('ran')):
            with self.assertRaises(SystemExit) as error:
                self.runner.main()
            self.assertEqual(error.exception.code, 2)

    def test_cli_conflicting_flags(self):
        # Reject entropy when compact logging is explicitly disabled.
        with patch('sys.argv', ['runner', '--no-belief-checkpoints', '--log-belief-entropy']), \
             patch.object(self.runner, 'run_trial', side_effect=AssertionError('ran')):
            with self.assertRaises(SystemExit) as error:
                self.runner.main()
            self.assertEqual(error.exception.code, 2)

    def test_cli_real_export(self):
        # Run the CLI end to end and inspect its actual files and recorded settings.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trial'
            args = ['runner', '--size', '8', '--regions', '2', '--budget', '15', '--strategies', 'S3', 'S6',
                    '--target-position', '7', '7', '--no-sweep-snapshots', '--log-belief-entropy',
                    '--export-histories', '--output-dir', str(path)]
            with patch('sys.argv', args): self.runner.main()
            metadata = json.loads((path / 'metadata.json').read_text())
            self.assertTrue(metadata['config']['log_belief_entropy'])
            self.assertFalse(metadata['config']['snapshot_after_sweep'])
            _, rows = read_csv(path / 'belief_diagnostics.csv')
            self.assertTrue(rows and all(row['entropy_bits'] != '' for row in rows))

    def test_cli_disabled_checkpoints(self):
        # A real CLI run produces header-only belief CSV and nonempty region CSV.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trial'
            args = ['runner', '--size', '8', '--regions', '2', '--budget', '15', '--strategies', 'S6',
                    '--no-belief-checkpoints', '--export-histories', '--output-dir', str(path)]
            with patch('sys.argv', args): self.runner.main()
            self.assertEqual(read_csv(path / 'belief_diagnostics.csv'), (BELIEF_FIELDS, []))
            self.assertTrue(read_csv(path / 'region_history.csv')[1])

    def test_failure_classes(self):
        # Exercise real outcomes, including zero-distance success and abnormal termination.
        cases = [((4, 4), (0, 0), 1., 20., 'success'),
                 ((4, 4), (3, 3), 0., .5, 'region_coverage_failure'),
                 ((4, 4), (1, 1), 0., .5, 'cell_coverage_failure'),
                 ((4, 4), (0, 0), 0., .5, 'sensor_failure'),
                 ((1, 1), (0, 0), 0., 20., 'abnormal_termination')]
        for shape, target, pd, budget, expected in cases:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as directory:
                truth = np.full(shape, 1 / np.prod(shape))
                config = replace(self.config, regions_per_axis=1 if shape == (1, 1) else 2,
                                 search_budget=budget)
                trial = self.runner.run_trial(truth, config, replace(self.sensor, P_D=pd),
                    strategies=('S6',), target_position=target, alpha=0.)
                path = Path(directory) / 'trial'; self.check_exports(trial, path)
                self.assertEqual(read_csv(path / 'summary.csv')[1][0]['failure_class'], expected)


if __name__ == '__main__':
    unittest.main()
