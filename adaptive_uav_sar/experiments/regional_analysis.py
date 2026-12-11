"""Research-only regional probability classifications and ranks."""
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Iterable, Literal, Mapping

import numpy as np

if TYPE_CHECKING:
    from ..scenario_preparation import PreparedScenario
    from ..simulation.config import SimulationConfig
    from ..simulation.region_sweep import Region

RegionClass = Literal['high', 'medium', 'low', 'zero']


@dataclass(frozen=True)
class RegionalAnalysis:
    """Pre-floor statistics for one canonical region; None means inaccessible."""

    region: 'Region'
    accessible: bool
    reference_mass: float
    corrupted_mass: float
    reference_class: RegionClass | None
    corrupted_class: RegionClass | None
    reference_rank: int
    corrupted_rank: int

    @property
    def region_id(self) -> int:
        """Return the canonical simulator region identifier."""
        return self.region.id


def classify_regions(
    masses: Mapping[int, float], accessible_region_ids: Iterable[int]
) -> dict[int, RegionClass | None]:
    """Classify accessible positive masses by the top/bottom 20% of regions.

    Sort descending by mass, then ascending ID. Take the first and last
    ceil(N/5) entries; the high group takes precedence for a single positive
    region. Zero masses are separate, and inaccessible regions are unclassified.
    No tolerance, probability cutoff, or normalization is applied.
    """
    accessible = set(accessible_region_ids)
    if not accessible.issubset(masses):
        raise ValueError('Accessible region IDs must belong to the partition.')
    if any(not isfinite(mass) or mass < 0 for mass in masses.values()):
        raise ValueError('Regional masses must be finite and nonnegative.')
    classes: dict[int, RegionClass | None] = {
        i: ('zero' if mass == 0 else 'medium') if i in accessible else None
        for i, mass in masses.items()
    }
    positive = sorted((i for i in accessible if masses[i] > 0),
                      key=lambda i: (-masses[i], i))
    # Integer ceiling avoids floating-point rounding at exact fifths.
    k = (len(positive) + 4) // 5
    for i in positive[:k]:
        classes[i] = 'high'
    for i in positive[len(positive) - k:]:
        if classes[i] != 'high':
            classes[i] = 'low'
    return classes


def analyze_regions(
    scenario: 'PreparedScenario', config: 'SimulationConfig'
) -> tuple[RegionalAnalysis, ...]:
    """Analyze both prepared maps on the same canonical simulator partition.

    Classifications use accessible regions only. Mass and minimum competition
    rank use the entire partition, including unreachable probability. A region
    is accessible when at least one of its cells is physically reachable,
    independently of target validity and probability support. Prepared maps
    remain unchanged; no flooring, target sampling or search is performed.
    """
    from ..simulation.region_sweep import partition_regions, region_probability_masses
    from ..simulation.belief_diagnostics import regional_rank

    scenario.validate_config(config)
    regions = partition_regions(scenario.ground_truth.shape, config.regions_per_axis)
    reference = dict(zip((r.id for r in regions),
                         map(float, region_probability_masses(scenario.ground_truth, regions))))
    corrupted = dict(zip((r.id for r in regions),
                         map(float, region_probability_masses(scenario.corrupted_prior, regions))))
    accessible = {r.id for r in regions if np.any(scenario.reachable_mask[r.slices])}
    reference_classes = classify_regions(reference, accessible)
    corrupted_classes = classify_regions(corrupted, accessible)
    return tuple(
        RegionalAnalysis(
            region=r,
            accessible=r.id in accessible,
            reference_mass=reference[r.id],
            corrupted_mass=corrupted[r.id],
            reference_class=reference_classes[r.id],
            corrupted_class=corrupted_classes[r.id],
            reference_rank=regional_rank(reference, r.id),
            corrupted_rank=regional_rank(corrupted, r.id),
        )
        for r in regions
    )
