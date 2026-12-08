"""Unit tests for region partitioning and lawnmower coverage."""

import unittest
import numpy as np

from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.state import SimulationState
from adaptive_uav_sar.simulation.movement import execute_step, iter_transit_steps
from adaptive_uav_sar.simulation.region_sweep import (
    Region, partition_regions, region_probability_masses,
    iter_sweep_cells, generate_sweep_path, iter_sweep_steps,
)


class TestRegionSweep(unittest.TestCase):
    def make_state(self, shape=(6, 6), start=(0, 0), budget=20, **kwargs):
        config = SimulationConfig(regions_per_axis=2, start_position=start,
                                  search_budget=budget)
        return SimulationState(config, np.full(shape, 1 / np.prod(shape)),
                               (0, 0), **kwargs)

    def test_even_partition(self):
        # Check equal-sized regions and row-major IDs on a divisible map.
        regions = partition_regions((6, 8), 2)
        self.assertEqual([r.id for r in regions], [0, 1, 2, 3])
        self.assertEqual([r.entry for r in regions], [(0, 0), (0, 4), (3, 0), (3, 4)])
        self.assertTrue(all(r.shape == (3, 4) for r in regions))

    def test_uneven_partition(self):
        # Check that remainder cells are distributed without losing map cells.
        regions = partition_regions((5, 7), 2)
        self.assertEqual([r.shape for r in regions], [(3, 4), (3, 3), (2, 4), (2, 3)])
        coverage = np.zeros((5, 7), dtype=int)
        for region in regions:
            coverage[region.slices] += 1
        np.testing.assert_array_equal(coverage, np.ones((5, 7)))

    def test_all_small_partitions(self):
        # Check exact, nonoverlapping coverage for many rectangular map sizes.
        for rows in range(1, 9):
            for cols in range(1, 9):
                for m in range(1, min(rows, cols) + 1):
                    coverage = np.zeros((rows, cols), dtype=int)
                    regions = partition_regions((rows, cols), m)
                    for region in regions:
                        coverage[region.slices] += 1
                    self.assertEqual(len(regions), m*m)
                    np.testing.assert_array_equal(coverage, 1)

    def test_invalid_partition(self):
        # Reject empty maps and region counts that would produce empty regions.
        for shape, m in [((0, 5), 1), ((2, 5), 3), ((5, 5), 0), ((5, 5), 2.5)]:
            with self.subTest(shape=shape, m=m), self.assertRaises(ValueError):
                partition_regions(shape, m)

    def test_invalid_region(self):
        # Reject empty or negative rectangular bounds.
        for bounds in [(0, 0, 0, 2), (-1, 2, 0, 2), (0, 2, 3, 2)]:
            with self.assertRaises(ValueError):
                Region(0, *bounds)

    def test_probability_masses(self):
        # Check regional sums against a hand-calculated nonuniform belief.
        belief = np.arange(1, 17, dtype=float).reshape(4, 4) / 136
        masses = region_probability_masses(belief, partition_regions((4, 4), 2))
        np.testing.assert_allclose(masses, np.array([14, 22, 46, 54]) / 136)
        self.assertAlmostEqual(masses.sum(), 1)

    def test_unequal_region_mass(self):
        # Check that larger regions have more mass under a uniform belief.
        masses = region_probability_masses(np.full((5, 7), 1/35), partition_regions((5, 7), 2))
        np.testing.assert_allclose(masses, np.array([12, 9, 8, 6])/35)

    def test_mass_not_renormalized(self):
        # Check that selecting only one region preserves its original mass.
        region = partition_regions((4, 4), 2)[0]
        np.testing.assert_allclose(region_probability_masses(np.full((4, 4), 1/16), [region]), [.25])

    def test_invalid_beliefs(self):
        # Reject negative, nonfinite, non-2D maps and out-of-bounds regions.
        region = Region(0, 0, 2, 0, 2)
        for belief in [np.ones(4), np.ones((1, 1)), np.full((2, 2), -1), np.full((2, 2), np.nan)]:
            with self.assertRaises(ValueError):
                region_probability_masses(belief, [region])

    def test_lawnmower(self):
        # Check alternating horizontal directions and top-left entry.
        region = Region(0, 1, 4, 2, 5)
        self.assertEqual(generate_sweep_path(region), [(1,2),(1,3),(1,4),(2,4),(2,3),(2,2),(3,2),(3,3),(3,4)])

    def test_single_row_column_cell(self):
        # Check coverage when a region has only one row, column or cell.
        for region in [Region(0,0,1,0,4), Region(0,0,4,0,1), Region(0,0,1,0,1)]:
            path = list(iter_sweep_cells(region))
            self.assertEqual(len(path), region.cell_count)
            self.assertEqual(len(set(path)), region.cell_count)
            self.assertEqual(path[0], region.entry)

    def test_sweep_steps(self):
        # Check that sweep moves exclude entry, cover all other cells and cost one each.
        state = self.make_state()
        region = partition_regions((6,6),2)[0]
        steps = list(iter_sweep_steps(state, region))
        self.assertEqual([s.end for s in steps], generate_sweep_path(region)[1:])
        self.assertEqual(sum(s.distance for s in steps), region.cell_count - 1)
        self.assertEqual(state.position, region.entry)
        self.assertEqual(state.distance_traveled, 0)

    def test_single_cell_no_movement(self):
        # Check that a single-cell sweep needs an observation but no movement.
        state = self.make_state()
        self.assertEqual(list(iter_sweep_steps(state, Region(0,0,1,0,1))), [])

    def test_wrong_entry(self):
        # Reject sweeping before reaching the top-left entry.
        state = self.make_state(start=(1,1))
        with self.assertRaises(ValueError):
            list(iter_sweep_steps(state, Region(0,0,3,0,3)))

    def test_out_of_bounds_sweep(self):
        # Reject a region extending beyond the map.
        with self.assertRaises(ValueError):
            list(iter_sweep_steps(self.make_state(), Region(0,0,7,0,3)))

    def test_obstacles_rejected(self):
        # Check that unsupported obstacle-aware coverage fails explicitly.
        mask = np.ones((6,6), dtype=bool)
        mask[1,1] = False
        with self.assertRaises(NotImplementedError):
            list(iter_sweep_steps(self.make_state(uav_traversable_mask=mask), Region(0,0,3,0,3)))

    def test_transit_then_sweep(self):
        # Check integration with movement execution and continuous transit cost.
        state = self.make_state(start=(3,3))
        region = partition_regions((6,6),2)[0]
        state.start_region(region.id)
        for step in iter_transit_steps(state, region.entry):
            self.assertTrue(execute_step(state, step, 'transit'))
        for step in iter_sweep_steps(state, region):
            self.assertTrue(execute_step(state, step, 'sweep'))
        state.complete_region()
        self.assertEqual(state.trajectory[-region.cell_count:], generate_sweep_path(region))
        self.assertAlmostEqual(state.distance_traveled, np.sqrt(18)+8)
        self.assertEqual(state.regions_completed, [0])

    def test_budget_interruption(self):
        # Check that an incomplete sweep stops at the last affordable cell.
        state = self.make_state(budget=2.5)
        region = partition_regions((6,6),2)[0]
        state.start_region(0)
        for step in iter_sweep_steps(state, region):
            if not execute_step(state, step, 'sweep'):
                break
        self.assertEqual(state.trajectory, [(0,0),(0,1),(0,2)])
        self.assertAlmostEqual(state.remaining_budget, .5)
        self.assertEqual(state.regions_completed, [])

    def test_invalid_target_cell_still_traversable(self):
        # Check that target-invalid cells do not automatically block flight.
        belief = np.ones((6,6)); belief[0,1] = 0; belief /= belief.sum()
        mask = belief > 0
        state = SimulationState(SimulationConfig(regions_per_axis=2, start_position=(0,0)), belief, (0,0), target_valid_mask=mask)
        steps = iter_sweep_steps(state, Region(0,0,3,0,3))
        self.assertTrue(execute_step(state, next(steps), 'sweep'))
        self.assertEqual(state.position, (0,1))


if __name__ == '__main__':
    unittest.main()
