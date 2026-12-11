"""Tests for the approved Phase 6 request expansion and shared controls."""
from dataclasses import FrozenInstanceError, asdict
import unittest

from adaptive_uav_sar.experiments.experiment_config import (
    EXPERIMENT_GROUPS, EPSILON_VALUES, FULL_EPSILON_IDS, PARTIAL_EPSILON_IDS,
    PHASE6_PROBABILITY_CUTOFF, SCENARIO_EPSILON_IDS, SENSOR_REPETITIONS,
    ExperimentConfig, StrategyConfig, epsilon_ids_for_label,
    epsilon_ids_for_labels, strategy_configurations,
)


class TestExperimentConfig(unittest.TestCase):
    def test_epsilon_values(self) -> None:
        # The numeric floor values and their ordering are the approved protocol.
        self.assertEqual(tuple(EPSILON_VALUES.items()),
                         (('E0', 0.0), ('E1', .01), ('E2', .05), ('E3', .10)))
        self.assertEqual(PHASE6_PROBABILITY_CUTOFF, 0.0)

    def test_label_specific_grids(self) -> None:
        # Each requested scenario retains its own grid, even with overlapping eligibility.
        for label in ('T1', 'T3a', 'T3b'):
            self.assertEqual(epsilon_ids_for_label(label), FULL_EPSILON_IDS)
        for label in ('T2', 'T4', 'T5', None):
            self.assertEqual(epsilon_ids_for_label(label), PARTIAL_EPSILON_IDS)

    def test_unlabeled_targets(self) -> None:
        # An eligible matched target with no scenario is not discarded.
        self.assertEqual(epsilon_ids_for_labels(()), ('E0', 'E1'))
        self.assertEqual(epsilon_ids_for_labels(iter(())), ('E0', 'E1'))

    def test_union_grid(self) -> None:
        # Multiple labels use a deterministic union, without duplicate levels.
        self.assertEqual(epsilon_ids_for_labels(('T2', 'T1', 'T2')), FULL_EPSILON_IDS)
        self.assertEqual(epsilon_ids_for_labels(('T1', 'T2')), FULL_EPSILON_IDS)
        self.assertEqual(epsilon_ids_for_labels(('T4', 'T5')), PARTIAL_EPSILON_IDS)
        self.assertEqual(epsilon_ids_for_label('T2'), PARTIAL_EPSILON_IDS)

    def test_invalid_labels(self) -> None:
        # Reject typos and distinguish an empty set from an invalid None member.
        with self.assertRaises(ValueError):
            epsilon_ids_for_label('T3')
        with self.assertRaises(ValueError):
            epsilon_ids_for_labels(('T1', 'unknown'))
        with self.assertRaises(ValueError):
            epsilon_ids_for_labels((None,))

    def test_groups_ab_full_grid(self) -> None:
        # All seven E0 requests and six nonzero-floor requests remain distinct.
        expected = [('S1', 'E0'), ('S2', 'E0'), ('S3', 'E0'), ('S4', 'E0'),
                    ('S5', 'E0'), ('S5', 'E1'), ('S5', 'E2'), ('S5', 'E3'),
                    ('S6', 'E0'), ('S7', 'E0'), ('S7', 'E1'), ('S7', 'E2'), ('S7', 'E3')]
        for group in ('A', 'B'):
            configs = strategy_configurations(group, FULL_EPSILON_IDS)
            self.assertEqual([(c.strategy, c.epsilon_id) for c in configs], expected)
            self.assertEqual(len(set(configs)), 13)

    def test_groups_ab_partial_grid(self) -> None:
        # The smaller grid retains S5/S7 at E0 and E1, with all five controls.
        for group in ('A', 'B'):
            configs = strategy_configurations(group, PARTIAL_EPSILON_IDS)
            self.assertEqual(len(configs), 9)
            self.assertEqual({c.strategy for c in configs if c.epsilon == 0},
                             {f'S{i}' for i in range(1, 8)})
            self.assertEqual({(c.strategy, c.epsilon) for c in configs if c.epsilon > 0},
                             {('S5', .01), ('S7', .01)})

    def test_group_c(self) -> None:
        # Sensitivity requests include only S2/S3 controls and S5/S7 variants.
        for grid, count in ((FULL_EPSILON_IDS, 10), (PARTIAL_EPSILON_IDS, 6)):
            with self.subTest(grid=grid):
                configs = strategy_configurations('C', grid)
                self.assertEqual(len(configs), count)
                self.assertEqual({c.strategy for c in configs}, {'S2', 'S3', 'S5', 'S7'})
                for strategy in ('S5', 'S7'):
                    self.assertEqual(tuple(c.epsilon_id for c in configs if c.strategy == strategy), grid)
                self.assertEqual(tuple(c.epsilon_id for c in configs if c.strategy == 'S2'), ('E0',))
                self.assertEqual(tuple(c.epsilon_id for c in configs if c.strategy == 'S3'), ('E0',))
                # Every C request is already present in B for the same grid.
                self.assertLessEqual(set(configs), set(strategy_configurations('B', grid)))

    def test_expansion_order(self) -> None:
        # Input grid order and repeated IDs cannot affect request order or count.
        self.assertEqual(strategy_configurations('B', ('E3', 'E1', 'E0', 'E2', 'E0')),
                         strategy_configurations('B', FULL_EPSILON_IDS))
        self.assertEqual(EXPERIMENT_GROUPS, ('A', 'B', 'C'))

    def test_invalid_expansion(self) -> None:
        # Missing controls or unapproved grid variants must fail before expansion.
        for grid in ((), ('E0',), ('E1',), ('E0', 'E2'), ('E0', 'E1', 'E9')):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                strategy_configurations('A', grid)
        with self.assertRaises(ValueError):
            strategy_configurations('D', FULL_EPSILON_IDS)

    def test_strategy_validation(self) -> None:
        # Only support-corrected strategies may request nonzero epsilon.
        for strategy in ('S1', 'S2', 'S3', 'S4', 'S6'):
            with self.subTest(strategy=strategy), self.assertRaises(ValueError):
                StrategyConfig(strategy, 'E1')
        with self.assertRaises(ValueError):
            StrategyConfig('S8')
        with self.assertRaises(ValueError):
            StrategyConfig('S5', 'E4')
        self.assertEqual(StrategyConfig('S5', 'E3').epsilon, .10)
        self.assertEqual(StrategyConfig('S7').epsilon, 0.0)

    def test_nested_seed_schedules(self) -> None:
        # A larger experiment extends the original seed list without renumbering.
        pilot = ExperimentConfig().sensor_seeds
        controlled = ExperimentConfig('controlled').sensor_seeds
        extended = ExperimentConfig('extended').sensor_seeds
        self.assertEqual(pilot, tuple(range(1000, 1003)))
        self.assertEqual(controlled, tuple(range(1000, 1030)))
        self.assertEqual(extended, tuple(range(1000, 1100)))
        self.assertEqual(controlled[:len(pilot)], pilot)
        self.assertEqual(extended[:len(controlled)], controlled)

    def test_invalid_settings(self) -> None:
        # Reject undefined schedules and non-Boolean logging flags.
        with self.assertRaises(ValueError):
            ExperimentConfig('full')
        with self.assertRaises(ValueError):
            ExperimentConfig(log_belief_entropy=1)

    def test_immutable_settings(self) -> None:
        # Prevent mutations to shared grids, schedules and individual requests.
        for mapping, key in ((EPSILON_VALUES, 'E0'), (SENSOR_REPETITIONS, 'pilot'),
                             (SCENARIO_EPSILON_IDS, 'T1')):
            with self.subTest(key=key), self.assertRaises(TypeError):
                mapping[key] = None
        with self.assertRaises(FrozenInstanceError):
            ExperimentConfig().seed_schedule = 'extended'
        with self.assertRaises(FrozenInstanceError):
            StrategyConfig('S5').epsilon_id = 'E2'


class TestExperimentConfigIntegration(unittest.TestCase):
    def test_common_simulation_controls(self) -> None:
        # Reuse actual simulator settings, changing only approved batch logging and seed.
        from adaptive_uav_sar.experiments.corruption_configs import phase6_simulation_config
        from adaptive_uav_sar.simulation.config import SimulationConfig

        original = phase6_simulation_config()
        config = ExperimentConfig('controlled').simulation_config(1029)
        self.assertIsInstance(config, SimulationConfig)
        expected = asdict(original)
        expected.update(random_seed=1029, snapshot_after_sweep=False,
                        belief_snapshot_interval=None, log_belief_checkpoints=True,
                        log_belief_entropy=False)
        self.assertEqual(asdict(config), expected)
        self.assertEqual(config.search_budget, 20_000.0)
        self.assertEqual(config.regions_per_axis, 5)
        self.assertEqual(config.start_position, (50, 50))
        self.assertEqual(config.probability_floor, 0.0)
        self.assertTrue(original.snapshot_after_sweep)
        self.assertEqual(ExperimentConfig().simulation_config().random_seed, 1000)

    def test_entropy_and_seed_matching(self) -> None:
        # Pilot and controlled overlapping seeds produce identical configs; entropy is explicit.
        pilot = ExperimentConfig(log_belief_entropy=True).simulation_config(1001)
        controlled = ExperimentConfig('controlled', True).simulation_config(1001)
        self.assertEqual(pilot, controlled)
        self.assertTrue(pilot.log_belief_entropy)
        self.assertTrue(pilot.log_belief_checkpoints)
        self.assertFalse(pilot.snapshot_after_sweep)

    def test_invalid_sensor_seed(self) -> None:
        # Reject out-of-schedule seeds and Python bool/float lookalikes.
        config = ExperimentConfig()
        for seed in (999, 1003, -1, True, 1000.0, '1000'):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                config.simulation_config(seed)

    def test_sensor(self) -> None:
        # Use the existing sensor model, rather than a second sensor implementation.
        from adaptive_uav_sar.simulation.detection_model import DetectionModel

        sensor = ExperimentConfig().sensor()
        self.assertIsInstance(sensor, DetectionModel)
        self.assertEqual(sensor.P_D, .8)
        self.assertEqual(sensor.negative_likelihood((0, 0), (1, 1)), 1.0)
        self.assertAlmostEqual(sensor.negative_likelihood((0, 0), (0, 0)), .2)

    def test_preparation_label_consistency(self) -> None:
        # Every actual scenario predicate has one shared epsilon grid, with None separate.
        from adaptive_uav_sar.experiments.target_selection import SCENARIO_LABELS

        self.assertEqual(set(SCENARIO_EPSILON_IDS), set(SCENARIO_LABELS) | {None})


if __name__ == '__main__':
    unittest.main()
