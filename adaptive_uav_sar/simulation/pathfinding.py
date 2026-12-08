"""Deterministic A* routing on a static UAV traversability grid."""

from heapq import heappop, heappush
from math import sqrt

import numpy as np

from .movement import MovementStep, segment_length
from .state import Cell, _check_cell


_DIAGONAL = sqrt(2)
# Fixed ordering, together with heap tie-breaking, makes routes reproducible.
_NEIGHBORS = ((-1, 0), (0, -1), (0, 1), (1, 0),
              (-1, -1), (-1, 1), (1, -1), (1, 1))


def octile_distance(start: Cell, destination: Cell) -> float:
    """Shortest eight-connected grid distance in the absence of obstacles."""
    dr = abs(start[0] - destination[0])
    dc = abs(start[1] - destination[1])
    # Use as many diagonal moves as possible, then axial moves for the rest.
    return max(dr, dc) + (_DIAGONAL - 1) * min(dr, dc)


def astar_path(start: Cell, destination: Cell,
               uav_traversable_mask: np.ndarray) -> list[MovementStep] | None:
    """Plan a shortest grid route, excluding initial occupancy.

    True mask entries permit flight. Return [] for a valid zero-length route,
    None for a blocked or unreachable destination, and raise ValueError for
    malformed inputs or a blocked start. The mask must remain static during
    planning. No movement, sensing, belief updates or budget checks occur here.
    """
    mask = np.asarray(uav_traversable_mask)
    if mask.ndim != 2 or not mask.size or mask.dtype != np.bool_:
        raise ValueError('Traversability mask must be a nonempty 2D Boolean array.')
    rows, cols = mask.shape
    # Reuse the state's coordinate validator so Cell conventions agree.
    _check_cell(start, mask.shape)
    _check_cell(destination, mask.shape)
    if not mask[start]:
        raise ValueError('UAV starting cell is blocked.')
    if not mask[destination]:
        return None
    if start == destination:
        return []

    # g_score stores the best known distance from start to each discovered cell.
    # Parents let us reconstruct only the chosen route, not every candidate path.
    g_score: dict[Cell, float] = {start: 0.0}
    parent: dict[Cell, Cell] = {}
    h = octile_distance(start, destination)
    # Heap priority: lowest f=g+h, then lowest h, then row/column order.
    # Store g as well to recognize outdated entries after a cheaper route is found.
    frontier = [(h, h, start, 0.0)]

    while frontier:
        _, _, current, g = heappop(frontier)
        if g != g_score[current]:
            continue
        if current == destination:
            # Walk backward through parents, then reverse into travel order.
            steps = []
            while current != start:
                previous = parent[current]
                steps.append(MovementStep(previous, current,
                                          segment_length(previous, current)))
                current = previous
            steps.reverse()
            return steps

        r, c = current
        for dr, dc in _NEIGHBORS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or not mask[nr, nc]:
                continue
            # Match execute_step: both side cells must be free for a diagonal.
            if dr and dc and not (mask[r, nc] and mask[nr, c]):
                continue
            neighbor = (nr, nc)
            candidate = g + (_DIAGONAL if dr and dc else 1.0)
            if candidate >= g_score.get(neighbor, float('inf')):
                continue
            # A cheaper route replaces the old parent and priority. Old heap
            # entries are discarded when popped, avoiding costly heap searches.
            g_score[neighbor] = candidate
            parent[neighbor] = current
            h = octile_distance(neighbor, destination)
            heappush(frontier, (candidate + h, h, neighbor, candidate))

    # The reachable component was exhausted without reaching the goal.
    return None


if __name__ == '__main__':
    from math import fsum

    mask = np.ones((5, 7), dtype=bool)
    mask[:4, 3] = False
    start, goal = (1, 1), (1, 5)
    steps = astar_path(start, goal, mask)
    if steps is None:
        print('No route found.')
    else:
        canvas = np.where(mask, '.', '#')
        for step in steps:
            canvas[step.end] = '*'
        canvas[start], canvas[goal] = 'S', 'G'
        print('S = start, G = goal, # = blocked, * = path')
        for row in canvas:
            print(' '.join(row))
        print('Trajectory:', [start] + [step.end for step in steps])
        print(f'Grid distance: {fsum(step.distance for step in steps):.4f}')
