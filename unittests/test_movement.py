"""Unit tests for SAR movement and transit geometry."""

import math
import unittest

import numpy as np

from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.state import SimulationState
from adaptive_uav_sar.simulation.movement import (
    MovementStep, segment_length, path_to_entry, iter_transit_steps,
    execute_step, require_obstacle_free, has_obstacles, TransitRouteError,
)


class TestMovement(unittest.TestCase):
    def make_state(self, mask=None, **settings):
        return SimulationState(
            SimulationConfig(regions_per_axis=2, **settings),
            np.full((6, 6), 1 / 36), (0, 0),
            uav_traversable_mask=mask,
        )

    def test_segment_length(self):
        # Check horizontal, vertical, diagonal and zero Euclidean distances.
        for end, expected in [((0, 4), 4), ((3, 0), 3), ((3, 4), 5), ((0, 0), 0)]:
            with self.subTest(end=end):
                self.assertAlmostEqual(segment_length((0, 0), end), expected)

    def test_horizontal_path(self):
        # Check horizontal sampling in both travel directions.
        self.assertEqual(path_to_entry((1, 1), (1, 4), (6, 6)), [(1, 2), (1, 3), (1, 4)])
        self.assertEqual(path_to_entry((1, 4), (1, 1), (6, 6)), [(1, 3), (1, 2), (1, 1)])

    def test_vertical_path(self):
        # Check vertical sampling in both travel directions.
        self.assertEqual(path_to_entry((1, 2), (4, 2), (6, 6)), [(2, 2), (3, 2), (4, 2)])
        self.assertEqual(path_to_entry((4, 2), (1, 2), (6, 6)), [(3, 2), (2, 2), (1, 2)])

    def test_diagonal_path(self):
        # Check an exact diagonal without extra intermediate cells.
        self.assertEqual(path_to_entry((0, 0), (3, 3), (6, 6)), [(1, 1), (2, 2), (3, 3)])

    def test_ceiling_shallow_line(self):
        # Check the agreed ceiling rule when the column is the dominant axis.
        self.assertEqual(path_to_entry((0, 0), (2, 4), (6, 6)),
                         [(1, 1), (1, 2), (2, 3), (2, 4)])

    def test_ceiling_steep_line(self):
        # Check the ceiling rule when the row is the dominant axis.
        self.assertEqual(path_to_entry((0, 0), (4, 2), (6, 6)),
                         [(1, 1), (2, 1), (3, 2), (4, 2)])

    def test_ceiling_reverse_and_negative_slope(self):
        # Check ceiling rounding for decreasing and mixed-direction coordinates.
        self.assertEqual(path_to_entry((2, 4), (0, 0), (6, 6)),
                         [(2, 3), (1, 2), (1, 1), (0, 0)])
        self.assertEqual(path_to_entry((0, 4), (2, 0), (6, 6)),
                         [(1, 3), (1, 2), (2, 1), (2, 0)])

    def test_zero_length(self):
        # Check that traveling to the current cell produces no movement steps.
        state = self.make_state()
        self.assertEqual(path_to_entry(state.position, state.position, (6, 6)), [])
        self.assertEqual(list(iter_transit_steps(state, state.position)), [])
        self.assertEqual(state.distance_traveled, 0)

    def test_invalid_coordinates(self):
        # Reject out-of-bounds cells, noninteger coordinates and malformed shapes.
        for start, end, shape in [((-1, 0), (0, 0), (6, 6)),
                                  ((0, 0), (6, 0), (6, 6)),
                                  ((0, 0), (1.5, 1), (6, 6)),
                                  ((0, 0), (0, 0), (0, 6)),
                                  ((0, 0), (0, 0), (6,))]:
            with self.subTest(start=start, end=end, shape=shape):
                with self.assertRaises(ValueError):
                    path_to_entry(start, end, shape)

    def test_all_paths_on_rectangular_map(self):
        # Check all endpoint pairs for bounds, uniqueness, adjacency and endpoints.
        shape = (4, 6)
        cells = [(r, c) for r in range(shape[0]) for c in range(shape[1])]
        for start in cells:
            for end in cells:
                with self.subTest(start=start, end=end):
                    path = path_to_entry(start, end, shape)
                    self.assertEqual(len(path), max(abs(a - b) for a, b in zip(start, end)))
                    self.assertEqual(len(set([start] + path)), len(path) + 1)
                    self.assertEqual(([start] + path)[-1], end)
                    for a, b in zip([start] + path, path):
                        self.assertIn(b, cells)
                        self.assertEqual(max(abs(x - y) for x, y in zip(a, b)), 1)

    def test_invalid_step(self):
        # Reject zero-length, nonneighboring and invalid-cost movement steps.
        for end, distance in [((0, 0), 1), ((2, 0), 1), ((1, 0), 0),
                              ((1, 0), -1), ((1, 0), math.inf), ((1, 0), math.nan)]:
            with self.subTest(end=end, distance=distance):
                with self.assertRaises(ValueError):
                    MovementStep((0, 0), end, distance)

    def test_planning_does_not_move_state(self):
        # Check that planning alone does not change the UAV or consume budget.
        state = self.make_state()
        steps = list(iter_transit_steps(state, (0, 1)))
        self.assertEqual(state.position, (3, 3))
        self.assertEqual(state.distance_traveled, 0)
        self.assertEqual(state.movements, [])
        self.assertEqual(steps[0].start, (3, 3))
        self.assertEqual(steps[-1].end, (0, 1))

    def test_continuous_cost(self):
        # Check that transit costs the straight line rather than the snapped staircase.
        state = self.make_state(start_position=(0, 0))
        steps = list(iter_transit_steps(state, (2, 4)))
        self.assertAlmostEqual(sum(s.distance for s in steps), math.sqrt(20))
        staircase = sum(segment_length(s.start, s.end) for s in steps)
        self.assertGreater(staircase, sum(s.distance for s in steps))
        for step in steps:
            self.assertTrue(execute_step(state, step, 'transit'))
        self.assertAlmostEqual(state.distance_traveled, math.sqrt(20))
        self.assertEqual(state.position, (2, 4))

    def test_execute_sweep_step(self):
        # Check that a sweep movement updates the state and logs the correct phase.
        state = self.make_state()
        self.assertTrue(execute_step(state, MovementStep((3, 3), (3, 4), 1), 'sweep'))
        self.assertEqual(state.position, (3, 4))
        self.assertEqual(state.movements[-1].phase, 'sweep')
        self.assertEqual(state.remaining_budget, 19_999)
        self.assertEqual(state.observation_count, 0)

    def test_insufficient_budget(self):
        # Check that an unaffordable step leaves position, budget and log unchanged.
        state = self.make_state(search_budget=1.5)
        steps = list(iter_transit_steps(state, (3, 5)))
        self.assertTrue(execute_step(state, steps[0], 'transit'))
        self.assertFalse(execute_step(state, steps[1], 'transit'))
        self.assertEqual(state.position, (3, 4))
        self.assertEqual(state.remaining_budget, 0.5)
        self.assertEqual(len(state.movements), 1)

    def test_exact_budget(self):
        # Check that a route costing exactly the budget reaches the destination.
        state = self.make_state(start_position=(0, 0), search_budget=math.sqrt(20))
        for step in iter_transit_steps(state, (2, 4)):
            self.assertTrue(execute_step(state, step, 'transit'))
        self.assertEqual(state.position, (2, 4))
        self.assertAlmostEqual(state.remaining_budget, 0)
        self.assertFalse(execute_step(state, MovementStep((2, 4), (2, 5), 1), 'sweep'))

    def test_detection_interrupts_route(self):
        # Check that detection during transit prevents executing further steps.
        state = self.make_state()
        steps = iter_transit_steps(state, (3, 5))
        self.assertTrue(execute_step(state, next(steps), 'transit'))
        state.record_observation(1.0, True, 'transit')
        self.assertFalse(execute_step(state, next(steps), 'transit'))
        self.assertEqual(state.position, (3, 4))

    def test_stale_step_and_invalid_phase(self):
        # Reject a step that does not start at the UAV or has an invalid phase.
        state = self.make_state()
        with self.assertRaises(ValueError):
            execute_step(state, MovementStep((0, 0), (0, 1), 1), 'transit')
        with self.assertRaises(ValueError):
            execute_step(state, MovementStep((3, 3), (3, 4), 1), 'other')
        self.assertEqual(state.movements, [])

    def test_obstacle_config_open_grid(self):
        # An all-free effective mask retains the original continuous route and cost.
        a = self.make_state(start_position=(0, 0))
        b = self.make_state(start_position=(0, 0), invalid_cells_as_obstacles=True)
        self.assertFalse(has_obstacles(b))
        require_obstacle_free(b)  # An enabled flag alone is not an obstacle.
        steps = list(iter_transit_steps(b, (2, 4)))
        self.assertEqual(steps, list(iter_transit_steps(a, (2, 4))))
        for step in steps:
            self.assertTrue(execute_step(b, step, 'transit'))
        self.assertAlmostEqual(b.distance_traveled, math.sqrt(20))

    def test_explicit_traversability_mask(self):
        # Route around one blocked diagonal side and reject direct corner cutting.
        mask = np.ones((6, 6), dtype=bool)
        mask[3, 4] = False
        state = self.make_state(mask=mask)
        self.assertTrue(has_obstacles(state))
        with self.assertRaises(NotImplementedError):
            require_obstacle_free(state)  # Legacy caller guard remains until 14.5.
        steps = list(iter_transit_steps(state, (4, 4)))
        self.assertEqual([s.end for s in steps], [(4, 3), (4, 4)])
        with self.assertRaises(ValueError):
            execute_step(state, MovementStep((3, 3), (4, 4), math.sqrt(2)), 'sweep')
        self.assertEqual(state.movements, [])
        for step in steps:
            self.assertTrue(execute_step(state, step, 'transit'))
        self.assertEqual(state.distance_traveled, 2)

    def test_wall_detour(self):
        # Transit uses the same shortest grid route as A* on a blocked map.
        from adaptive_uav_sar.simulation.pathfinding import astar_path
        mask = np.ones((6, 6), dtype=bool)
        mask[:5, 2] = False
        state = self.make_state(mask, start_position=(1, 1))
        steps = list(iter_transit_steps(state, (1, 3)))
        self.assertEqual(steps, astar_path((1, 1), (1, 3), mask))
        self.assertEqual(state.position, (1, 1))
        self.assertEqual(state.distance_traveled, 0)
        for step in steps:
            self.assertTrue(execute_step(state, step, 'transit'))
        self.assertEqual(state.position, (1, 3))
        self.assertAlmostEqual(state.distance_traveled, 10)
        self.assertEqual(state.observations, [])

    def test_blocked_or_disconnected_destination(self):
        # No route is an explicit failure, not a successful empty route.
        mask = np.ones((6, 6), dtype=bool)
        mask[:, 2] = False
        state = self.make_state(mask, start_position=(1, 1))
        for goal in [(1, 2), (1, 3)]:
            with self.subTest(goal=goal), self.assertRaises(TransitRouteError):
                list(iter_transit_steps(state, goal))
        self.assertEqual(list(iter_transit_steps(state, state.position)), [])
        self.assertEqual(state.movements, [])

    def test_obstacle_budget_and_detection(self):
        # An A* route can be interrupted by budget or a hit without further motion.
        mask = np.ones((6, 6), dtype=bool)
        mask[3, 4] = False
        for hit in (False, True):
            state = self.make_state(mask, search_budget=10 if hit else 1.5)
            steps = iter_transit_steps(state, (4, 4))
            self.assertTrue(execute_step(state, next(steps), 'transit'))
            if hit:
                state.record_observation(1., True, 'transit')
            self.assertFalse(execute_step(state, next(steps), 'transit'))
            self.assertEqual(state.position, (4, 3))
            self.assertEqual(state.distance_traveled, 1)

    def test_effective_target_obstacle_mask(self):
        # Configured invalid target cells become obstacles through state, not planner inference.
        mask = np.ones((6, 6), dtype=bool)
        mask[3, 4] = False
        state = SimulationState(SimulationConfig(regions_per_axis=2,
                                invalid_cells_as_obstacles=True), mask / mask.sum(),
                                (0, 0), target_valid_mask=mask)
        steps = list(iter_transit_steps(state, (4, 4)))
        for step in steps:
            self.assertTrue(execute_step(state, step, 'transit'))
        self.assertEqual(state.distance_traveled, 2)
        self.assertEqual(state.position, (4, 4))

    def test_blocked_destination_execution(self):
        # Executor independently rejects a movement into a blocked cell.
        mask = np.ones((6, 6), dtype=bool)
        mask[3, 4] = False
        state = self.make_state(mask, invalid_cells_as_obstacles=True)
        with self.assertRaises(ValueError):
            execute_step(state, MovementStep((3, 3), (3, 4), 1), 'sweep')
        self.assertEqual(state.movements, [])

    def test_obstacle_planning_preserves_belief(self):
        # Positive belief in blocked cells is retained and zero belief does not block flight.
        mask = np.ones((6, 6), dtype=bool)
        mask[3, 4] = False
        prior = np.zeros((6, 6)); prior[3, 4] = 1
        state = SimulationState(SimulationConfig(regions_per_axis=2), prior, (3, 4),
                                uav_traversable_mask=mask)
        before = state.current_region_probabilities()
        for step in iter_transit_steps(state, (4, 4)):
            self.assertTrue(execute_step(state, step, 'transit'))
        np.testing.assert_array_equal(state.current_belief, prior)
        self.assertEqual(state.current_region_probabilities(), before)
        self.assertEqual(state.observation_count, 0)

    def test_target_mask_is_not_obstacle_mask(self):
        # Check that an invalid target cell remains traversable when obstacles are disabled.
        mask = np.ones((6, 6), dtype=bool)
        mask[3, 4] = False
        belief = mask.astype(float) / mask.sum()
        state = SimulationState(SimulationConfig(regions_per_axis=2), belief, (0, 0),
                                target_valid_mask=mask)
        step = next(iter_transit_steps(state, (3, 4)))
        self.assertTrue(execute_step(state, step, 'transit'))
        self.assertEqual(state.position, (3, 4))


if __name__ == '__main__':
    unittest.main()
