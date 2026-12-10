"""Unit tests for the closed-loop simulator configuration."""

import unittest
from dataclasses import FrozenInstanceError

from adaptive_uav_sar.simulation.config import SimulationConfig


class TestSimulationConfig(unittest.TestCase):
    def test_defaults(self):
        # Check that all default settings match the simulation design.
        config = SimulationConfig()
        self.assertEqual(config.search_budget, 20_000.0)
        self.assertIsNone(config.start_position)
        self.assertEqual(config.regions_per_axis, 10)
        self.assertEqual(config.sweep_pattern, "lawnmower")
        self.assertTrue(config.detect_during_transit)
        self.assertTrue(config.update_belief_during_transit)
        self.assertFalse(config.invalid_cells_as_obstacles)
        self.assertEqual(config.probability_floor, 0.0)
        self.assertEqual(config.random_seed, 42)
        self.assertIsNone(config.belief_snapshot_interval)
        self.assertTrue(config.snapshot_after_sweep)

    def test_custom_settings(self):
        # Check that valid custom settings override the defaults.
        config = SimulationConfig(
            search_budget=500.5, start_position=(2, 3), regions_per_axis=4,
            invalid_cells_as_obstacles=True, probability_floor=0.01,
            random_seed=0,
        )
        self.assertEqual(config.search_budget, 500.5)
        self.assertEqual(config.start_position, (2, 3))
        self.assertEqual(config.regions_per_axis, 4)
        self.assertTrue(config.invalid_cells_as_obstacles)
        self.assertEqual(config.probability_floor, 0.01)
        self.assertEqual(config.random_seed, 0)
        config.validate_for_map((8, 12))

    def test_config_is_immutable(self):
        # Check that settings cannot be changed after initialization.
        config = SimulationConfig()
        with self.assertRaises(FrozenInstanceError):
            config.search_budget = 100

    def test_invalid_search_budget(self):
        # Reject nonpositive and nonfinite travel budgets.
        for budget in (0, -1, float('inf'), -float('inf'), float('nan')):
            with self.subTest(budget=budget):
                with self.assertRaisesRegex(ValueError, 'search_budget'):
                    SimulationConfig(search_budget=budget)

    def test_invalid_regions_per_axis(self):
        # Reject region counts that are not positive integers.
        for count in (0, -1, 2.5, True):
            with self.subTest(count=count):
                with self.assertRaisesRegex(ValueError, 'regions_per_axis'):
                    SimulationConfig(regions_per_axis=count)

    def test_invalid_start_position(self):
        # Reject malformed, negative or noninteger starting coordinates.
        for position in ((-1, 0), (0, -1), (1,), (1, 2, 3),
                         (1.5, 2), (True, 2), [1, 2], '1,2'):
            with self.subTest(position=position):
                with self.assertRaisesRegex(ValueError, 'start_position'):
                    SimulationConfig(start_position=position)

    def test_invalid_sweep_pattern(self):
        # Reject sweep patterns that are not currently supported.
        with self.assertRaisesRegex(ValueError, 'lawnmower'):
            SimulationConfig(sweep_pattern='spiral')

    def test_valid_transit_settings(self):
        # Check all three valid combinations of transit detection and updating.
        for detect, update in ((False, False), (True, False), (True, True)):
            with self.subTest(detect=detect, update=update):
                config = SimulationConfig(detect_during_transit=detect,
                                          update_belief_during_transit=update)
                self.assertEqual(config.detect_during_transit, detect)
                self.assertEqual(config.update_belief_during_transit, update)

    def test_invalid_transit_settings(self):
        # Reject belief updates during transit when detection is disabled.
        with self.assertRaisesRegex(ValueError, 'Transit belief updates'):
            SimulationConfig(detect_during_transit=False,
                             update_belief_during_transit=True)

    def test_valid_probability_floor(self):
        # Accept zero and positive probability floors strictly below one.
        for floor in (0.0, 0.01, 0.999):
            with self.subTest(floor=floor):
                self.assertEqual(SimulationConfig(probability_floor=floor).probability_floor, floor)

    def test_invalid_probability_floor(self):
        # Reject floors outside [0, 1) and nonfinite values.
        for floor in (-0.01, 1.0, 1.1, float('inf'), -float('inf'), float('nan')):
            with self.subTest(floor=floor):
                with self.assertRaisesRegex(ValueError, 'probability_floor'):
                    SimulationConfig(probability_floor=floor)

    def test_invalid_random_seed(self):
        # Reject negative seeds and seeds that are not integers.
        for seed in (-1, 1.5, True):
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(ValueError, 'random_seed'):
                    SimulationConfig(random_seed=seed)

    def test_snapshot_settings(self):
        # Check interval-only, sweep-only, combined and disabled logging.
        for interval in (None, 1, 100):
            for sweep in (True, False):
                with self.subTest(interval=interval, sweep=sweep):
                    config = SimulationConfig(belief_snapshot_interval=interval,
                                              snapshot_after_sweep=sweep)
                    self.assertEqual(config.belief_snapshot_interval, interval)
                    self.assertEqual(config.snapshot_after_sweep, sweep)

    def test_invalid_snapshot_settings(self):
        # Reject nonpositive or noninteger intervals and non-Boolean sweep settings.
        for interval in (0, -1, 1.5, True, '10'):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                SimulationConfig(belief_snapshot_interval=interval)
        for sweep in (0, 1, None, 'true'):
            with self.subTest(sweep=sweep), self.assertRaises(ValueError):
                SimulationConfig(snapshot_after_sweep=sweep)

    def test_valid_map_shapes(self):
        # Accept square and rectangular maps, including one-cell regions.
        for shape, count in (((10, 10), 10), ((10, 20), 10), ((1, 1), 1)):
            with self.subTest(shape=shape, count=count):
                SimulationConfig(regions_per_axis=count).validate_for_map(shape)

    def test_invalid_map_dimensions(self):
        # Reject maps with zero or negative dimensions.
        for shape in ((0, 10), (10, 0), (-1, 10), (10, -1)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, 'Map dimensions'):
                    SimulationConfig().validate_for_map(shape)

    def test_too_many_regions_for_map(self):
        # Reject partitions that would create empty regions along either axis.
        for shape in ((9, 20), (20, 9)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, 'regions_per_axis'):
                    SimulationConfig().validate_for_map(shape)

    def test_start_position_outside_map(self):
        # Reject starting cells outside the row or column boundaries.
        for position in ((10, 0), (0, 20)):
            with self.subTest(position=position):
                with self.assertRaisesRegex(ValueError, 'outside the map'):
                    SimulationConfig(start_position=position).validate_for_map((10, 20))

    def test_default_start_position(self):
        # Check the center-cell convention for even, odd and rectangular maps.
        for shape, expected in (((200, 200), (100, 100)),
                                ((201, 201), (100, 100)),
                                ((10, 21), (5, 10)), ((1, 1), (0, 0))):
            with self.subTest(shape=shape):
                config = SimulationConfig(regions_per_axis=1)
                self.assertEqual(config.resolve_start_position(shape), expected)

    def test_explicit_start_position(self):
        # Check that explicit starting cells, including corners, are preserved.
        for position in ((2, 3), (0, 0), (9, 19)):
            with self.subTest(position=position):
                config = SimulationConfig(start_position=position)
                self.assertEqual(config.resolve_start_position((10, 20)), position)

    def test_resolve_start_position_validates_map(self):
        # Check that resolving the start also rejects incompatible map settings.
        with self.assertRaisesRegex(ValueError, 'regions_per_axis'):
            SimulationConfig().resolve_start_position((5, 5))
        with self.assertRaisesRegex(ValueError, 'outside the map'):
            SimulationConfig(start_position=(10, 0)).resolve_start_position((10, 10))


if __name__ == '__main__':
    unittest.main()
