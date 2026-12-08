"""Shared probability-based ranking rules for the SAR strategies."""

from math import fsum, isqrt
from typing import Callable

from .base_strategy import StrategyView
from ..simulation.region_sweep import Region
from ..simulation.movement import segment_length


def region_ranking_key(view: StrategyView) -> Callable[[Region], tuple[float, float, float, int]]:
    """Return a sorting key using the probabilities and position in this view."""
    masses = view.region_probabilities
    count = len(view.regions)
    m = isqrt(count)
    # The canonical partition has m x m regions with row-major IDs.
    # Validate once, rather than repeating this check for each candidate.
    if not count or m * m != count or set(masses) != set(range(count)) or {
        region.id for region in view.regions
    } != set(range(count)):
        raise ValueError('Expected a complete square region partition.')

    def key(region: Region) -> tuple[float, float, float, int]:
        # Region ID = row*m + col. Include up to eight adjacent regions,
        # excluding the candidate itself and preventing wraparound at edges.
        row, col = divmod(region.id, m)
        surrounding_mass = fsum(
            masses[r * m + c]
            for r in range(max(0, row - 1), min(m, row + 2))
            for c in range(max(0, col - 1), min(m, col + 2))
            if (r, c) != (row, col)
        )
        # Lexicographic comparison: highest mass, nearest entry, highest
        # surrounding mass, then smallest ID. Negative signs reverse mass order.
        return (-masses[region.id], segment_length(view.position, region.entry),
                -surrounding_mass, region.id)

    return key
