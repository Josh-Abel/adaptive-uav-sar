"""Region geometry, regional probability mass, and lawnmower coverage."""

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np

from .movement import MovementStep, execute_step, iter_transit_steps, require_obstacle_free
from .state import Cell, SimulationState
from .pathfinding import astar_path, reachable_cells


@dataclass(frozen=True)
class Region:
    """A rectangular region with exclusive upper bounds, like NumPy slices."""

    id: int
    r0: int
    r1: int
    c0: int
    c1: int

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 0 for v in
               (self.id, self.r0, self.r1, self.c0, self.c1)):
            raise ValueError('Region ID and bounds must be nonnegative integers.')
        if self.r0 >= self.r1 or self.c0 >= self.c1:
            raise ValueError('Region must have positive height and width.')

    @property
    def entry(self) -> Cell:
        return self.r0, self.c0

    @property
    def shape(self) -> tuple[int, int]:
        return self.r1 - self.r0, self.c1 - self.c0

    @property
    def cell_count(self) -> int:
        return self.shape[0] * self.shape[1]

    @property
    def slices(self) -> tuple[slice, slice]:
        return slice(self.r0, self.r1), slice(self.c0, self.c1)


def partition_regions(map_shape: tuple[int, int], regions_per_axis: int) -> list[Region]:
    """Partition a map into m x m nonoverlapping rectangular regions."""
    if len(map_shape) != 2 or any(type(n) is not int or n <= 0 for n in map_shape):
        raise ValueError('Map shape must contain two positive integers.')
    m = regions_per_axis
    if type(m) is not int or not 1 <= m <= min(map_shape):
        raise ValueError('regions_per_axis must be between 1 and the smaller map dimension.')

    def boundaries(length: int) -> list[int]:
        # length = m*q + remainder. Give the first remainder regions one
        # extra cell, so sizes differ by at most one and no cells are lost.
        q, remainder = divmod(length, m)
        return [i * q + min(i, remainder) for i in range(m + 1)]

    rows, cols = map_shape
    rb, cb = boundaries(rows), boundaries(cols)
    # Row-major IDs: region (i, j) has ID i*m + j.
    return [Region(i * m + j, rb[i], rb[i + 1], cb[j], cb[j + 1])
            for i in range(m) for j in range(m)]


def region_probability_masses(belief: np.ndarray, regions: Sequence[Region]) -> np.ndarray:
    """Return probability mass in each region, in the supplied region order."""
    belief = np.asarray(belief)
    if belief.ndim != 2 or not np.all(np.isfinite(belief)) or np.any(belief < 0):
        raise ValueError('Belief must be a finite, nonnegative 2D array.')
    rows, cols = belief.shape
    if any(r.r1 > rows or r.c1 > cols for r in regions):
        raise ValueError('Region lies outside the belief map.')
    # P(region) = sum of b(row, col) over all cells in the region.
    # Do not divide by region size or normalize again. For a normalized map
    # and a complete partition, the regional masses already sum to one.
    return np.array([belief[r.slices].sum(dtype=float) for r in regions], dtype=float)


def iter_sweep_cells(region: Region) -> Iterator[Cell]:
    """Yield lawnmower observation cells, including the top-left entry."""
    for row in range(region.r0, region.r1):
        # Alternate direction using the row's LOCAL index, not global parity.
        if (row - region.r0) % 2 == 0:
            columns = range(region.c0, region.c1)
        else:
            columns = range(region.c1 - 1, region.c0 - 1, -1)
        for col in columns:
            yield row, col


def generate_sweep_path(region: Region) -> list[Cell]:
    """Materialize coverage cells for inspection, plotting, or testing."""
    return list(iter_sweep_cells(region))


def iter_sweep_steps(state: SimulationState, region: Region) -> Iterator[MovementStep]:
    """Generate movement after arrival at the entry, without moving the UAV."""
    require_obstacle_free(state)
    rows, cols = state.initial_belief.shape
    if region.r1 > rows or region.c1 > cols:
        raise ValueError('Region lies outside the map.')
    if state.position != region.entry:
        raise ValueError('UAV must be at the region entry before sweeping.')

    # The entry is already reached by transit (or the UAV started there).
    # The simulator observes it once as a sweep observation, before this loop.
    # Every subsequent lawnmower move is horizontal or vertical, costing 1.
    cells = iter_sweep_cells(region)
    previous = next(cells)
    for cell in cells:
        yield MovementStep(previous, cell, 1.0)
        previous = cell


class SweepRouteError(RuntimeError):
    """A required sweep destination could not be reached by the planner."""


def iter_reachable_sweep_cells(region: Region,
                               reachable_mask: np.ndarray) -> Iterator[Cell]:
    """Yield reachable regional cells in the original lawnmower order.

    Supply the episode-wide mask returned by pathfinding.reachable_cells(),
    not the belief map or the target-validity mask.
    """
    mask = np.asarray(reachable_mask)
    if mask.ndim != 2 or not mask.size or mask.dtype != np.bool_:
        raise ValueError('Reachability mask must be a nonempty 2D Boolean array.')
    if region.r1 > mask.shape[0] or region.c1 > mask.shape[1]:
        raise ValueError('Region lies outside the reachability map.')
    for cell in iter_sweep_cells(region):
        if mask[cell]:
            yield cell


def reachable_region_entry(region: Region, reachable_mask: np.ndarray) -> Cell | None:
    """Return the first reachable lawnmower cell, or None for an inaccessible region."""
    return next(iter_reachable_sweep_cells(region, reachable_mask), None)


def iter_obstacle_sweep_steps(start: Cell, region: Region,
                              uav_traversable_mask: np.ndarray,
                              reachable_mask: np.ndarray) -> Iterator[MovementStep]:
    """Plan a sweep from its reachable entry, excluding initial occupancy.

    Masks are static: reachable_mask must be the component of the episode's
    starting position, computed once by reachable_cells(). Routes may leave
    the region. Every yielded destination is intended to be sensed once per
    physical visit. The caller must sense the entry first, execute and sense
    each step, and stop consuming on detection, budget exhaustion or error.
    Planning does not record actual coverage or complete a region in state.
    """
    mask = np.asarray(uav_traversable_mask)
    reachable = np.asarray(reachable_mask)
    if mask.ndim != 2 or not mask.size or mask.dtype != np.bool_:
        raise ValueError('Traversability mask must be a nonempty 2D Boolean array.')
    if reachable.shape != mask.shape:
        raise ValueError('Reachability and traversability shapes must match.')
    cells = iter_reachable_sweep_cells(region, reachable)
    entry = next(cells, None)
    if entry is None:
        raise ValueError('Region has no reachable entry.')
    if start != entry:
        raise ValueError('UAV must be at the reachable region entry before sweeping.')
    # Check local consistency without rescanning the full map on every sweep.
    if np.any(reachable[region.slices] & ~mask[region.slices]):
        raise ValueError('Reachability mask includes blocked regional cells.')

    # This is planned coverage, not a log of executed observations. Under the
    # caller contract, each yielded step is executed and sensed before resuming.
    covered = {entry}
    current = entry
    for destination in cells:
        if destination in covered:
            continue
        # A* already handles legal adjacent moves directly, avoiding heap search.
        # Use the full traversability grid so detours can leave the region.
        route = astar_path(current, destination, mask)
        if route is None:
            # A correctly computed static reachable mask makes this unexpected.
            # Never silently skip a required cell or report an incomplete sweep.
            raise SweepRouteError(f'No route from {current} to {destination}.')
        for step in route:
            yield step
            current = step.end
            # A detour can cover a future lawnmower destination. Skip it later,
            # but still yield physical revisits when a route requires them.
            r, c = current
            if region.r0 <= r < region.r1 and region.c0 <= c < region.c1:
                covered.add(current)


if __name__ == '__main__':
    from .config import SimulationConfig

    config = SimulationConfig(regions_per_axis=2, search_budget=20)
    state = SimulationState(config, np.full((6, 6), 1 / 36), (0, 0))
    regions = partition_regions(state.initial_belief.shape, config.regions_per_axis)
    print('Regional masses:', region_probability_masses(state.current_belief, regions))
    region = regions[0]
    state.start_region(region.id)
    for step in iter_transit_steps(state, region.entry):
        if not execute_step(state, step, 'transit'):
            raise RuntimeError('Demo budget exhausted during transit.')
    print('Sweep path:', generate_sweep_path(region))
    # Geometry-only demonstration: no sensor or Bayesian updates yet.
    for step in iter_sweep_steps(state, region):
        if not execute_step(state, step, 'sweep'):
            break
    else:
        state.complete_region()
    print('Final position:', state.position)
    print(f'Distance traveled: {state.distance_traveled:.4f}')
    print('Completed regions:', state.regions_completed)

    # Obstacle-aware planning demo: no state changes or observations here.
    mask = np.ones((3, 5), dtype=bool)
    mask[0, 2] = False
    region = Region(0, 0, 3, 0, 5)
    reachable = reachable_cells((0, 0), mask)
    entry = reachable_region_entry(region, reachable)
    steps = list(iter_obstacle_sweep_steps(entry, region, mask, reachable))
    print('Obstacle-aware entry:', entry)
    print('Planned sweep:', [entry] + [step.end for step in steps])
    print('Reachable regional cells:', np.count_nonzero(reachable[region.slices]))
    print('Planned sweep distance:', sum(step.distance for step in steps))
