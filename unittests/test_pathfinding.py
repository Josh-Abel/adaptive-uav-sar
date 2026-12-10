"""Unit tests for standalone obstacle-aware A* planning."""

import heapq
import math
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.movement import MovementStep, execute_step
from adaptive_uav_sar.simulation.pathfinding import astar_path, octile_distance, reachable_cells
from adaptive_uav_sar.simulation.state import SimulationState


class TestPathfinding(unittest.TestCase):
    def assert_valid_route(self, steps, start, goal, mask):
        self.assertIsNotNone(steps)
        position = start
        visited = {start}
        for step in steps:
            self.assertIsInstance(step, MovementStep)
            self.assertEqual(step.start, position)
            r, c = position
            nr, nc = step.end
            self.assertTrue(0 <= nr < mask.shape[0] and 0 <= nc < mask.shape[1])
            self.assertTrue(mask[nr, nc] and mask[r, nc] and mask[nr, c])
            self.assertEqual(max(abs(nr-r), abs(nc-c)), 1)
            self.assertAlmostEqual(step.distance, math.hypot(nr-r, nc-c))
            self.assertNotIn(step.end, visited)
            visited.add(step.end)
            position = step.end
        self.assertEqual(position, goal)

    def test_octile_distance(self):
        # Check axial, diagonal, mixed and zero heuristic distances.
        for goal, expected in [((0, 4), 4), ((3, 0), 3), ((3, 3), 3*math.sqrt(2)),
                               ((2, 4), 2+2*math.sqrt(2)), ((0, 0), 0)]:
            self.assertAlmostEqual(octile_distance((0, 0), goal), expected)

    def test_open_rectangular_grid(self):
        # Check all endpoint pairs on a rectangular map against octile distance.
        mask = np.ones((4, 6), dtype=bool)
        for start in np.ndindex(mask.shape):
            for goal in np.ndindex(mask.shape):
                steps = astar_path(start, goal, mask)
                self.assert_valid_route(steps, start, goal, mask)
                self.assertAlmostEqual(math.fsum(s.distance for s in steps),
                                       octile_distance(start, goal))

    def test_wall_detour(self):
        # A wall with one opening forces a known shortest detour.
        mask = np.ones((3, 5), dtype=bool)
        mask[:2, 2] = False
        steps = astar_path((0, 0), (0, 4), mask)
        self.assert_valid_route(steps, (0, 0), (0, 4), mask)
        self.assertAlmostEqual(math.fsum(s.distance for s in steps), 4+2*math.sqrt(2))
        self.assertIn((2, 2), [s.end for s in steps])

    def test_one_blocked_corner(self):
        # One blocked side cell is enough to prohibit the direct diagonal.
        for obstacle in [(0, 1), (1, 0)]:
            mask = np.ones((2, 2), dtype=bool)
            mask[obstacle] = False
            steps = astar_path((0, 0), (1, 1), mask)
            self.assert_valid_route(steps, (0, 0), (1, 1), mask)
            self.assertEqual(len(steps), 2)

    def test_two_blocked_corners(self):
        # Two diagonally adjacent free cells may be disconnected.
        mask = np.array([[True, False], [False, True]])
        self.assertIsNone(astar_path((0, 0), (1, 1), mask))

    def test_disconnected_goal(self):
        # A complete wall makes an otherwise traversable goal unreachable.
        mask = np.ones((4, 6), dtype=bool)
        mask[:, 2] = False
        self.assertIsNone(astar_path((0, 0), (3, 5), mask))

    def test_blocked_goal(self):
        # A blocked destination returns route failure, not an empty route.
        mask = np.ones((2, 3), dtype=bool)
        mask[1, 2] = False
        self.assertIsNone(astar_path((0, 0), (1, 2), mask))

    def test_blocked_start(self):
        # Reject blocked starts even when start and goal coincide.
        mask = np.zeros((2, 2), dtype=bool)
        for goal in [(0, 0), (1, 1)]:
            with self.assertRaises(ValueError):
                astar_path((0, 0), goal, mask)

    def test_same_cell(self):
        # A valid zero-distance route succeeds without a movement step.
        self.assertEqual(astar_path((0, 0), (0, 0), np.ones((1, 1), bool)), [])

    def test_invalid_cells(self):
        # Reject malformed, negative and out-of-bounds endpoints.
        mask = np.ones((2, 3), bool)
        for cell in [(-1, 0), (2, 0), (0, 3), (0.0, 1), (True, 0), [0, 1], (0,)]:
            with self.subTest(cell=cell):
                with self.assertRaises(ValueError):
                    astar_path(cell, (0, 0), mask)
                with self.assertRaises(ValueError):
                    astar_path((0, 0), cell, mask)

    def test_invalid_masks(self):
        # Reject numeric masks and empty or incorrectly shaped arrays.
        for mask in [np.ones((2, 2)), np.ones(3, bool), np.ones((2, 2, 1), bool),
                     np.ones((0, 2), bool), None]:
            with self.assertRaises(ValueError):
                astar_path((0, 0), (0, 0), mask)

    def test_narrow_grid(self):
        # Check single-row and single-column corridors in reverse direction.
        for shape, start in [((1, 5), (0, 4)), ((5, 1), (4, 0))]:
            mask = np.ones(shape, bool)
            steps = astar_path(start, (0, 0), mask)
            self.assert_valid_route(steps, start, (0, 0), mask)
            self.assertEqual(len(steps), 4)

    def test_determinism(self):
        # Equally short detours must produce reproducible movement steps.
        mask = np.ones((5, 5), bool)
        mask[2, 2] = False
        first = astar_path((2, 0), (2, 4), mask)
        self.assert_valid_route(first, (2, 0), (2, 4), mask)
        for _ in range(10):
            self.assertEqual(astar_path((2, 0), (2, 4), mask), first)

    def test_state_and_mask_unchanged(self):
        # Planning ignores budget and target validity, and preserves all belief mass.
        valid = np.ones((3, 4), bool)
        valid[0, 1] = False
        prior = np.zeros((3, 4)); prior[2, 3] = 1
        mask = np.ones((3, 4), bool); mask[2, 3] = False
        state = SimulationState(SimulationConfig(regions_per_axis=1,
                                start_position=(0, 0), search_budget=.5),
                                prior, (2, 3), valid, mask)
        before = state.current_region_probabilities()
        steps = astar_path(state.position, (0, 3), state.uav_traversable_mask)
        self.assertEqual([s.end for s in steps], [(0, 1), (0, 2), (0, 3)])
        self.assertIsNone(astar_path(state.position, (2, 3), state.uav_traversable_mask))
        self.assertEqual(state.position, (0, 0))
        self.assertEqual(state.remaining_budget, .5)
        self.assertEqual(state.movements, [])
        self.assertEqual(state.observations, [])
        self.assertEqual(state.belief_map.observations, 0)
        self.assertEqual(state.current_region_probabilities(), before)
        self.assertEqual(len(state.belief_history), 1)
        np.testing.assert_array_equal(state.current_belief, prior)
        np.testing.assert_array_equal(state.uav_traversable_mask, mask)
        np.testing.assert_array_equal(state.target_valid_mask, valid)

    def test_executor_compatibility(self):
        # Existing local collision checks accept A* steps with an explicit mask.
        mask = np.ones((3, 5), bool); mask[:2, 2] = False
        state = SimulationState(SimulationConfig(regions_per_axis=1, start_position=(0, 0)),
                                np.full(mask.shape, 1/mask.size), (0, 0),
                                uav_traversable_mask=mask)
        steps = astar_path(state.position, (0, 4), state.uav_traversable_mask)
        for step in steps:
            self.assertTrue(execute_step(state, step, 'transit'))
        self.assertEqual(state.position, (0, 4))
        self.assertAlmostEqual(state.distance_traveled, 4+2*math.sqrt(2))
        self.assertEqual(state.observation_count, 0)

    def test_random_grids_against_dijkstra(self):
        # Compare reachability and optimal cost to an independent zero-heuristic search.
        def reference(mask, start, goal):
            queue = [(0.0, start)]
            settled = set()
            while queue:
                cost, (r, c) = heapq.heappop(queue)
                if (r, c) in settled:
                    continue
                settled.add((r, c))
                if (r, c) == goal:
                    return cost
                for nr in range(max(0, r-1), min(mask.shape[0], r+2)):
                    for nc in range(max(0, c-1), min(mask.shape[1], c+2)):
                        if (nr, nc) not in settled and all(mask[p] for p in
                                                           [(nr, nc), (r, nc), (nr, c)]):
                            heapq.heappush(queue, (cost+math.hypot(nr-r, nc-c), (nr, nc)))
            return None

        rng = np.random.default_rng(42)
        for i in range(150):
            mask = rng.random((7, 9)) > .3
            start, goal = (0, 0), (6, 8)
            mask[start] = mask[goal] = True
            original = mask.copy()
            steps = astar_path(start, goal, mask)
            expected = reference(mask, start, goal)
            with self.subTest(grid=i):
                if expected is None:
                    self.assertIsNone(steps)
                else:
                    self.assert_valid_route(steps, start, goal, mask)
                    self.assertAlmostEqual(math.fsum(s.distance for s in steps), expected)
                np.testing.assert_array_equal(mask, original)


class TestReachability(unittest.TestCase):
    def test_open_grid(self):
        # Every cell on an open rectangular grid is reachable.
        mask = np.ones((4, 7), bool)
        np.testing.assert_array_equal(reachable_cells((2, 3), mask), mask)

    def test_disconnected_wall(self):
        # Free cells on the other side of a complete wall are unreachable.
        mask = np.ones((4, 7), bool)
        mask[:, 3] = False
        expected = np.zeros_like(mask)
        expected[:, :3] = True
        np.testing.assert_array_equal(reachable_cells((0, 0), mask), expected)

    def test_wall_opening(self):
        # A route around a wall connects all free cells.
        mask = np.ones((5, 7), bool)
        mask[:4, 3] = False
        np.testing.assert_array_equal(reachable_cells((0, 0), mask), mask)

    def test_corner_cutting(self):
        # Diagonal-only contact is not a valid connection.
        mask = np.array([[True, False], [False, True]])
        np.testing.assert_array_equal(reachable_cells((0, 0), mask),
                                      [[True, False], [False, False]])

    def test_isolated_start(self):
        # The start itself remains reachable even when no move is possible.
        mask = np.zeros((3, 3), bool)
        mask[1, 1] = True
        np.testing.assert_array_equal(reachable_cells((1, 1), mask), mask)

    def test_invalid_inputs(self):
        # Reject invalid starts and malformed masks consistently with A*.
        for start, mask in [((0, 0), np.zeros((2, 2), bool)),
                            ((2, 0), np.ones((2, 2), bool)),
                            ((True, 0), np.ones((2, 2), bool)),
                            ((0, 0), np.ones((2, 2))),
                            ((0, 0), np.ones((0, 2), bool)),
                            ((0, 0), np.ones(3, bool))]:
            with self.subTest(start=start, shape=mask.shape):
                with self.assertRaises(ValueError):
                    reachable_cells(start, mask)

    def test_mask_unchanged(self):
        # Return an independent read-only mask without changing the input.
        mask = np.ones((3, 3), bool)
        mask[0, 1] = False
        before = mask.copy()
        result = reachable_cells((0, 0), mask)
        np.testing.assert_array_equal(mask, before)
        self.assertFalse(np.shares_memory(result, mask))
        self.assertFalse(result.flags.writeable)
        self.assertTrue(mask.flags.writeable)

    def test_state_unchanged(self):
        # Reachability ignores zero belief and target validity, preserving caches.
        mask = np.ones((3, 4), bool); mask[:, 2] = False
        valid = np.ones_like(mask); valid[0, 1] = False
        prior = np.zeros(mask.shape); prior[2, 3] = 1
        state = SimulationState(SimulationConfig(regions_per_axis=1,
                                start_position=(0, 0)), prior, (2, 3), valid, mask)
        before = state.current_region_probabilities()
        result = reachable_cells(state.position, state.uav_traversable_mask)
        self.assertTrue(result[0, 1])
        self.assertFalse(result[2, 3])
        np.testing.assert_array_equal(state.current_belief, prior)
        self.assertEqual(state.current_region_probabilities(), before)
        self.assertEqual(state.position, (0, 0))
        self.assertEqual(state.distance_traveled, 0)
        self.assertEqual(state.movements, [])
        self.assertEqual(state.observations, [])
        self.assertEqual(state.belief_map.observations, 0)

    def test_random_grids_match_astar(self):
        # Compare BFS membership with A* route existence for every destination.
        rng = np.random.default_rng(42)
        for _ in range(25):
            mask = rng.random((5, 7)) > .35
            mask[0, 0] = True
            result = reachable_cells((0, 0), mask)
            for goal in np.ndindex(mask.shape):
                self.assertEqual(bool(result[goal]),
                                 astar_path((0, 0), goal, mask) is not None)

    def test_adjacent_fast_path(self):
        # Legal neighboring moves do not enter the A* heap search.
        mask = np.ones((3, 3), bool)
        with patch('adaptive_uav_sar.simulation.pathfinding.heappop',
                   side_effect=AssertionError('Heap search should not run')):
            for goal, cost in [((0, 1), 1), ((1, 1), math.sqrt(2))]:
                self.assertEqual(astar_path((0, 0), goal, mask),
                                 [MovementStep((0, 0), goal, cost)])


if __name__ == '__main__':
    unittest.main()
