"""Compact records of accepted region selections and their outcomes."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RegionVisit:
    """One accepted selection, with distances in cumulative cell units.

    Entry means arrival at the planned sweep entry, not incidental occupancy
    of any cell in the region. None means the entry was never reached (or a
    low-level caller did not record it). End is completion or interruption.
    """

    selection_index: int
    region_id: int
    selection_distance: float
    entry_distance: float | None
    end_distance: float
    completed: bool
    probability_at_selection: float
