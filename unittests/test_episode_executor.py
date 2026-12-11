"""Test canonical execution and compact result extraction on real Phase 6 maps."""
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

from adaptive_uav_sar.experiments.episode_executor import EpisodeExecutor
from adaptive_uav_sar.experiments.episode_executor import _scalar


class TestScalarExtraction(unittest.TestCase):
    def test_native_values(self):
        # Preserve null, zero, Boolean and other native scalar types.
        for value in (None, False, True, 0, 0.0, 1.25, 'detected'):
            self.assertIs(type(_scalar(value)), type(value))
            self.assertEqual(_scalar(value), value)

    def test_numpy_scalars(self):
        # Convert NumPy scalar values to portable native Python values.
        import numpy as np
        self.assertIs(type(_scalar(np.int64(2))), int)
        self.assertIs(type(_scalar(np.float64(.5))), float)
        self.assertIs(type(_scalar(np.bool_(True))), bool)

    def test_invalid_values(self):
        # Reject nonfinite values and unintended arrays or containers.
        import numpy as np
        for value in (float('nan'), float('inf'), [], {}, np.ones(2)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _scalar(value)



class TestEpisodeExecutor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Generate a compatible authentic manifest with existing witness checks.
        global run_prepared_trial, summary_rows, StrategyConfig
        from adaptive_uav_sar.experiments.manifest_loader import load_manifest
        from adaptive_uav_sar.experiments.preparation_diagnostics import prepare_diagnostics
        from adaptive_uav_sar.experiments.experiment_matrix import build_experiment_matrix
        from adaptive_uav_sar.experiments.episode_identity import build_episode_plan
        from adaptive_uav_sar.experiments.manifest import export_manifest
        from adaptive_uav_sar.experiments.experiment_config import StrategyConfig
        from adaptive_uav_sar.run_simulation import run_prepared_trial, summary_rows
        reports = prepare_diagnostics()
        matrix = build_experiment_matrix(reports)
        plan = build_episode_plan(matrix, reports)
        with tempfile.TemporaryDirectory() as tmp:
            path = export_manifest(matrix, plan, reports, Path(tmp) / 'plan')
            cls.validated = load_manifest(path)
        cls.executor = EpisodeExecutor(cls.validated)
        cls.examples = {s: next(e for e in plan.episodes if e.condition_key[2] == s)
                        for s in ('S1','S2','S3','S4','S5','S6','S7')}

    def direct(self, episode):
        m, t, s, e, seed = episode.condition_key
        c = self.validated.matrix.config
        return run_prepared_trial(self.validated.scenarios[m], c.simulation_config(seed),
                                  c.sensor(), strategies=(s,), target_position=t,
                                  floor_epsilon=StrategyConfig(s,e).epsilon)

    def test_all_strategies(self):
        # Every policy returns exactly the existing runner's scientific records.
        for strategy, episode in self.examples.items():
            with self.subTest(strategy=strategy):
                payload = self.executor.execute(episode.episode_id)
                direct = self.direct(episode)
                self.assertEqual(payload.summary_dict(), summary_rows(direct)[0])
                self.assertEqual(payload.belief_checkpoints, direct.results[0].belief_checkpoints)
                self.assertEqual(payload.region_history, direct.results[0].region_history)
                self.assertEqual(payload.episode, episode)
                self.assertEqual(payload.experiment_id, self.validated.matrix.experiment_id)
                self.assertEqual(payload.manifest_digest, self.validated.manifest_digest)
                self.assertGreaterEqual(payload.simulation_seconds, 0)
                self.assertGreaterEqual(payload.extraction_seconds, 0)

    def test_unknown_id(self):
        # Neither arbitrary IDs nor analysis request IDs authorize a simulation.
        with patch('adaptive_uav_sar.run_simulation.run_prepared_trial') as run:
            for value in ('missing', self.validated.matrix.requests[0].request_id):
                with self.assertRaisesRegex(ValueError, 'Unknown canonical'):
                    self.executor.execute(value)
            run.assert_not_called()

    def test_incompatible_executor(self):
        # Detect a changed runtime before accepting work.
        with patch('adaptive_uav_sar.experiments.episode_identity.simulator_compatibility_id',
                   return_value='incompatible'):
            with self.assertRaisesRegex(ValueError, 'compatibility'):
                EpisodeExecutor(self.validated)

    def test_exact_call(self):
        # Pass canonical map, target, seed and floor directly to the existing runner.
        episode = self.examples['S5']
        m, t, s, e, seed = episode.condition_key
        with patch('adaptive_uav_sar.run_simulation.run_prepared_trial',
                   return_value=self.direct(episode)) as run:
            self.executor.execute(episode.episode_id)
            args, kwargs = run.call_args
            self.assertIs(args[0], self.validated.scenarios[m])
            self.assertEqual(args[1], self.validated.matrix.config.simulation_config(seed))
            self.assertEqual(args[2], self.validated.matrix.config.sensor())
            self.assertEqual(kwargs, dict(strategies=(s,), target_position=t,
                                         floor_epsilon=StrategyConfig(s,e).epsilon))
            self.assertEqual(run.call_count, 1)

    def test_repeatability(self):
        # Repeated executions reproduce the outcome, excluding measured durations.
        episode = self.examples['S3']
        a = self.executor.execute(episode.episode_id)
        b = self.executor.execute(episode.episode_id)
        self.assertEqual(a.summary, b.summary)
        self.assertEqual(a.belief_checkpoints, b.belief_checkpoints)
        self.assertEqual(a.region_history, b.region_history)

    def test_portability(self):
        # Payload contains no arrays or full result objects and can cross processes.
        payload = self.executor.execute(self.examples['S6'].episode_id)
        self.assertEqual(pickle.loads(pickle.dumps(payload)), payload)
        json.dumps(asdict(payload), allow_nan=False)
        self.assertFalse(payload.summary_dict()['belief_is_operational'])
        self.assertFalse(hasattr(payload, 'movements'))
        self.assertFalse(hasattr(payload, 'belief_history'))
        copy = payload.summary_dict()
        copy.clear()
        self.assertTrue(payload.summary)

    def test_exception_propagates(self):
        # Infrastructure failures must never become unsuccessful search results.
        with patch('adaptive_uav_sar.run_simulation.run_prepared_trial',
                   side_effect=RuntimeError('injected error')):
            with self.assertRaisesRegex(RuntimeError, 'injected error'):
                self.executor.execute(self.examples['S2'].episode_id)

    def test_reject_unvalidated(self):
        # A raw plan alone is not a valid input to the executor.
        with self.assertRaises(TypeError):
            EpisodeExecutor(self.validated.plan)


if __name__ == '__main__':
    unittest.main()
