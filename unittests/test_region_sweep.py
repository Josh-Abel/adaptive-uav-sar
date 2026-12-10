"""Unit tests for region partitioning and lawnmower coverage."""

import unittest
from unittest.mock import patch
import numpy as np

from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.state import SimulationState
from adaptive_uav_sar.simulation.movement import execute_step, iter_transit_steps
from adaptive_uav_sar.simulation.region_sweep import (
    Region, partition_regions, region_probability_masses,
    iter_sweep_cells, generate_sweep_path, iter_sweep_steps,
    iter_reachable_sweep_cells, reachable_region_entry,
    iter_obstacle_sweep_steps, SweepRouteError,
)

from adaptive_uav_sar.simulation.pathfinding import reachable_cells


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

    def test_open_grid_obstacle_flag(self):
        # Legacy coverage is legal when the effective mask is entirely open.
        state = SimulationState(SimulationConfig(regions_per_axis=1,
                                start_position=(0,0), invalid_cells_as_obstacles=True),
                                np.full((2,2), .25), (1,1))
        region = Region(0,0,2,0,2)
        self.assertEqual([s.end for s in iter_sweep_steps(state, region)],
                         generate_sweep_path(region)[1:])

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


class TestObstacleSweep(unittest.TestCase):
    def plan(self, mask, region, start=(0, 0)):
        reachable = reachable_cells(start, mask)
        entry = reachable_region_entry(region, reachable)
        steps = list(iter_obstacle_sweep_steps(entry, region, mask, reachable))
        return entry, steps, reachable

    def test_open_grid_matches_original(self):
        # An unobstructed regional sweep retains the original order and unit costs.
        region = Region(0, 1, 4, 1, 5)
        entry, steps, _ = self.plan(np.ones((5, 6), bool), region)
        self.assertEqual(entry, region.entry)
        self.assertEqual([entry] + [s.end for s in steps], generate_sweep_path(region))
        self.assertTrue(all(s.distance == 1 for s in steps))

    def test_blocked_entry(self):
        # Choose the first reachable lawnmower cell when top-left is blocked.
        mask = np.ones((3, 4), bool); mask[0, 0] = False
        region = Region(0, 0, 3, 0, 4)
        entry, _, _ = self.plan(mask, region, (1, 0))
        self.assertEqual(entry, (0, 1))

    def test_disconnected_entry(self):
        # A traversable but disconnected top-left cell is also skipped.
        mask = np.ones((3, 4), bool); mask[:, 1] = False
        region = Region(0, 0, 3, 0, 4)
        entry, steps, reachable = self.plan(mask, region, (0, 2))
        self.assertEqual(entry, (0, 2))
        self.assertEqual(set([entry] + [s.end for s in steps]), set(zip(*np.where(reachable))))

    def test_inaccessible_region(self):
        # Fully blocked and disconnected regions have no entry or sweep.
        mask = np.ones((3, 4), bool); mask[:, 1] = False
        reachable = reachable_cells((0, 0), mask)
        for region in [Region(0, 0, 3, 1, 2), Region(1, 0, 3, 2, 4)]:
            self.assertIsNone(reachable_region_entry(region, reachable))
            with self.assertRaises(ValueError):
                list(iter_obstacle_sweep_steps((0, 0), region, mask, reachable))

    def test_detour_outside_region(self):
        # A wall inside a region can be bypassed through the rest of the map.
        mask = np.ones((3, 5), bool); mask[1:, 2] = False
        region = Region(0, 1, 3, 0, 5)
        entry, steps, _ = self.plan(mask, region)
        self.assertTrue(any(s.end[0] == 0 for s in steps))
        visited = {entry} | {s.end for s in steps}
        self.assertTrue(all(cell in visited for cell in iter_sweep_cells(region) if mask[cell]))

    def test_detour_covers_future_cells(self):
        # Future lawnmower cells visited on a detour need no separate return trip.
        mask = np.array([[1, 0, 1], [1, 1, 1]], dtype=bool)
        region = Region(0, 0, 2, 0, 3)
        entry, steps, _ = self.plan(mask, region)
        self.assertEqual([entry] + [s.end for s in steps],
                         [(0,0), (1,0), (1,1), (1,2), (0,2)])

    def test_physical_revisits_retained(self):
        # A required detour through a previously covered cell still yields a move.
        mask = np.array([[1, 1, 1], [1, 0, 1]], dtype=bool)
        region = Region(0, 0, 2, 0, 3)
        entry, steps, _ = self.plan(mask, region)
        path = [entry] + [s.end for s in steps]
        self.assertGreater(path.count((0, 1)), 1)
        self.assertTrue(all(a != b for a, b in zip(path, path[1:])))

    def test_effective_single_cell(self):
        # A region with one reachable cell requires entry sensing but no movement.
        mask = np.eye(3, dtype=bool)
        entry, steps, _ = self.plan(mask, Region(0, 0, 3, 0, 3))
        self.assertEqual(entry, (0, 0))
        self.assertEqual(steps, [])

    def test_invalid_inputs(self):
        # Reject invalid masks, wrong entries and inconsistent blocked support.
        mask = np.ones((3, 3), bool)
        region = Region(0, 0, 3, 0, 3)
        for bad in [np.ones((3, 3)), np.ones(3, bool), np.ones((2, 2), bool)]:
            with self.assertRaises(ValueError):
                list(iter_obstacle_sweep_steps((0, 0), region, mask, bad))
        with self.assertRaises(ValueError):
            list(iter_obstacle_sweep_steps((1, 0), region, mask, mask))
        mask[1, 1] = False
        with self.assertRaises(ValueError):
            list(iter_obstacle_sweep_steps((0, 0), region, mask, np.ones_like(mask)))
        with self.assertRaises(ValueError):
            reachable_region_entry(Region(0, 0, 4, 0, 3), mask)

    def test_route_failure(self):
        # Unexpected routing failure must not silently omit a required cell.
        mask = np.ones((2, 2), bool)
        with patch('adaptive_uav_sar.simulation.region_sweep.astar_path', return_value=None):
            with self.assertRaises(SweepRouteError):
                list(iter_obstacle_sweep_steps((0, 0), Region(0, 0, 2, 0, 2), mask, mask))

    def test_partial_execution(self):
        # An unaffordable step stops execution without marking the sweep complete.
        mask = np.ones((3, 3), bool); mask[0, 1] = False
        state = SimulationState(SimulationConfig(regions_per_axis=1, start_position=(0,0),
                                search_budget=1.5), np.full((3,3), 1/9), (0,1),
                                uav_traversable_mask=mask)
        state.start_region(0)
        reachable = reachable_cells(state.position, mask)
        for step in iter_obstacle_sweep_steps(state.position, Region(0,0,3,0,3), mask, reachable):
            if not execute_step(state, step, 'sweep'):
                break
        self.assertEqual(state.distance_traveled, 1)
        self.assertEqual(state.regions_completed, [])
        self.assertEqual(state.current_region, 0)
        self.assertEqual(state.observation_count, 0)
        self.assertAlmostEqual(state.belief_map.probability((0,1)), 1/9)

    def test_random_coverage(self):
        # Across random masks, check complete reachable coverage and legal movement.
        rng = np.random.default_rng(42)
        region = Region(0, 1, 5, 1, 6)
        for _ in range(50):
            mask = rng.random((6, 7)) > .3
            mask[1, 1] = True
            entry, steps, reachable = self.plan(mask, region, (1, 1))
            visited = {entry}
            current = entry
            for step in steps:
                self.assertEqual(step.start, current)
                r, c = step.end
                sr, sc = current
                self.assertTrue(all(mask[x] for x in [(r,c), (sr,c), (r,sc)]))
                self.assertAlmostEqual(step.distance, np.hypot(r-sr,c-sc))
                visited.add(step.end)
                current = step.end
            expected = set(iter_reachable_sweep_cells(region, reachable))
            self.assertEqual(visited.intersection(iter_sweep_cells(region)), expected)

    def test_planning_preserves_masks_and_belief(self):
        # Planning uses only traversability, not target validity or probability.
        mask = np.ones((2, 3), bool); mask[0, 2] = False
        valid = np.ones_like(mask); valid[0, 1] = False
        belief = np.zeros((2, 3)); belief[0, 2] = 1
        state = SimulationState(SimulationConfig(regions_per_axis=1, start_position=(0,0)),
                                belief, (0,2), valid, mask)
        before = state.current_region_probabilities()
        reachable = reachable_cells(state.position, state.uav_traversable_mask)
        steps = list(iter_obstacle_sweep_steps(state.position, Region(0,0,2,0,3),
                                             state.uav_traversable_mask, reachable))
        self.assertIn((0,1), [s.end for s in steps])
        self.assertNotIn((0,2), [s.end for s in steps])
        self.assertEqual(state.position, (0,0))
        self.assertEqual(state.movements, [])
        self.assertEqual(state.observations, [])
        self.assertEqual(state.distance_traveled, 0)
        self.assertEqual(state.current_region_probabilities(), before)
        np.testing.assert_array_equal(state.current_belief, belief)
        np.testing.assert_array_equal(state.uav_traversable_mask, mask)
        np.testing.assert_array_equal(state.target_valid_mask, valid)


if __name__ == '__main__':
    unittest.main()
