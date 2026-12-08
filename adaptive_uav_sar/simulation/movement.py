"""Straight-line or obstacle-aware transit and movement execution for SAR."""

from dataclasses import dataclass
from math import hypot, isfinite, isclose
from typing import Iterator

import numpy as np

from .state import Cell, Phase, SimulationState


@dataclass(frozen=True)
class MovementStep:
    """A move between neighboring observation cells and its physical distance."""

    start: Cell
    end: Cell
    distance: float

    def __post_init__(self) -> None:
        # A single step must reach a new neighboring cell (including diagonals).
        if not all(isinstance(cell, tuple) and len(cell) == 2
                   and all(type(v) is int and v >= 0 for v in cell)
                   for cell in (self.start, self.end)):
            raise ValueError('Step coordinates must be nonnegative integer pairs.')
        if max(abs(a - b) for a, b in zip(self.start, self.end)) != 1:
            raise ValueError('A movement step must connect neighboring cells.')
        if not isfinite(self.distance) or self.distance <= 0:
            raise ValueError('Step distance must be finite and positive.')


def segment_length(start: Cell, end: Cell) -> float:
    """Return the Euclidean distance between two coordinates in cell units."""
    return hypot(end[0] - start[0], end[1] - start[1])


def path_to_entry(start: Cell, destination: Cell,
                  map_shape: tuple[int, int]) -> list[Cell]:
    """Sample a straight line, excluding the start and including the destination."""
    if len(map_shape) != 2 or any(n <= 0 for n in map_shape):
        raise ValueError('Map shape must have two positive dimensions.')
    for cell in (start, destination):
        if (not isinstance(cell, tuple) or len(cell) != 2
                or any(type(v) is not int for v in cell)
                or not all(0 <= v < n for v, n in zip(cell, map_shape))):
            raise ValueError('Cell must be inside the map.')

    dr = destination[0] - start[0]
    dc = destination[1] - start[1]
    # Sample once per unit along the axis with the largest displacement.
    # This gives neighboring observation cells with no duplicates.
    count = max(abs(dr), abs(dc))
    if count == 0:
        return []

    def sample_axis(origin: int, delta: int, i: int, limit: int) -> int:
        # Compute ceil(origin + i * delta / count) using exact integer
        # arithmetic, avoiding floating-point errors near integer boundaries.
        numerator = origin * count + i * delta
        upper = (numerator + count - 1) // count
        # Use the lower cell if the upper cell is beyond the map boundary.
        return upper if upper < limit else numerator // count

    return [
        (sample_axis(start[0], dr, i, map_shape[0]),
         sample_axis(start[1], dc, i, map_shape[1]))
        for i in range(1, count + 1)
    ]


class TransitRouteError(RuntimeError):
    """A blocked or disconnected transit destination has no legal route."""


def has_obstacles(state: SimulationState) -> bool:
    """Check the effective UAV mask, not belief or target validity."""
    return not bool(np.all(state.uav_traversable_mask))


def require_obstacle_free(state: SimulationState) -> None:
    """Reject actual blocked cells for callers requiring an open grid."""
    if has_obstacles(state):
        raise NotImplementedError('This caller does not yet support obstacle-aware routing.')


def iter_transit_steps(state: SimulationState, destination: Cell) -> Iterator[MovementStep]:
    """Plan transit without modifying state; raise TransitRouteError on no route.

    Use grid routing when any UAV cell is blocked; otherwise preserve
    continuous straight-line transit, even when obstacle configuration is on.
    """
    start = state.position
    if has_obstacles(state):
        # Local import: pathfinding itself imports MovementStep and segment_length.
        from .pathfinding import astar_path

        route = astar_path(start, destination, state.uav_traversable_mask)
        if route is None:
            raise TransitRouteError(f'No transit route from {start} to {destination}.')
        yield from route
        return

    # Preserve the original continuous-line sampling and distance exactly.
    cells = path_to_entry(start, destination, state.initial_belief.shape)
    if not cells:
        return

    # The UAV follows the continuous straight line. Snapped cells are sensor
    # locations, so charging the staircase length would overestimate travel.
    total = segment_length(start, destination)
    previous_cell = start
    previous_distance = 0.0
    for i, cell in enumerate(cells, start=1):
        # Differences between cumulative distances partition the full line cost.
        cumulative = total * (i / len(cells))
        yield MovementStep(previous_cell, cell, cumulative - previous_distance)
        previous_cell = cell
        previous_distance = cumulative


def execute_step(state: SimulationState, step: MovementStep, phase: Phase) -> bool:
    """Move one step if permitted; return False on detection or insufficient budget."""
    if phase not in ('transit', 'sweep'):
        raise ValueError('Unknown movement phase.')
    if step.start != state.position:
        raise ValueError('Movement step must begin at the current UAV position.')
    if state.detected or state.remaining_budget == 0:
        return False

    # Validate local collision constraints for either planner. Do not infer
    # movement legality or cost from belief, target validity or config alone.
    rows, cols = state.initial_belief.shape
    r, c = step.end
    if not (0 <= r < rows and 0 <= c < cols):
        raise ValueError('Movement destination is outside the map.')
    sr, sc = step.start
    if not all(state.uav_traversable_mask[cell]
               for cell in ((sr, sc), (r, c), (sr, c), (r, sc))):
        raise ValueError('Movement segment intersects a blocked cell.')

    # Do not move partially toward an unaffordable next observation cell.
    # Allow only a tiny floating-point discrepancy when the budget fits exactly.
    remaining = state.remaining_budget
    distance = step.distance
    if distance > remaining:
        if not isclose(distance, remaining, rel_tol=0.0, abs_tol=1e-9):
            return False
        distance = remaining

    # State owns the position, budget and event log. No sensing occurs here.
    state.record_movement(step.end, distance, phase)
    return True


if __name__ == '__main__':
    from .config import SimulationConfig

    # Demonstrate an obstacle-free transit with a continuous straight-line cost.
    config = SimulationConfig(regions_per_axis=2, search_budget=20)
    state = SimulationState(config, np.full((6, 6), 1 / 36), (0, 0))
    destination = (0, 1)
    print('Start:', state.position)
    for step in iter_transit_steps(state, destination):
        if not execute_step(state, step, 'transit'):
            break
        print(f'Visited {state.position}; distance = {state.distance_traveled:.4f}')
        # The future simulator will attempt detection and update belief here.
    print('Trajectory:', state.trajectory)
    print(f'Remaining budget: {state.remaining_budget:.4f}')

    # Same executor, now with a blocked wall and a shortest grid detour.
    mask = np.ones((6, 6), dtype=bool)
    mask[:5, 2] = False
    state = SimulationState(SimulationConfig(regions_per_axis=2, start_position=(1, 1),
                                             search_budget=20),
                            np.full((6, 6), 1 / 36), (0, 0),
                            uav_traversable_mask=mask)
    print('Obstacle-aware transit:')
    for step in iter_transit_steps(state, (1, 3)):
        if not execute_step(state, step, 'transit'):
            break
    print('Trajectory:', state.trajectory)
    print(f'Distance traveled: {state.distance_traveled:.4f}')
