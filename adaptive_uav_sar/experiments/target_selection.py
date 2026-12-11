"""Research-only target eligibility and deterministic distance-stratum selection."""
from dataclasses import dataclass
from math import hypot
from typing import TYPE_CHECKING, Literal

import numpy as np

from .regional_analysis import RegionalAnalysis, analyze_regions

if TYPE_CHECKING:
    from ..scenario_preparation import PreparedScenario
    from ..simulation.config import SimulationConfig

ScenarioLabel = Literal['T1', 'T2', 'T3a', 'T3b', 'T4', 'T5']
SCENARIO_LABELS: tuple[ScenarioLabel, ...] = ('T1', 'T2', 'T3a', 'T3b', 'T4', 'T5')
Cell = tuple[int, int]


@dataclass(frozen=True)
class TargetCandidate:
    """Pre-floor diagnostics of an eligible cell, including all matching labels."""
    position: Cell
    distance: float
    reference_probability: float
    corrupted_probability: float
    regional: RegionalAnalysis
    eligibility_labels: tuple[ScenarioLabel, ...]

    @property
    def region_id(self) -> int:
        """Canonical simulator region ID."""
        return self.regional.region_id


@dataclass(frozen=True)
class TargetSelection:
    """One selection occurrence; eligibility and selection labels are distinct."""
    candidate: TargetCandidate
    scenario_label: ScenarioLabel
    percentile: int
    requested_distance: float

    @property
    def distance_deviation(self) -> float:
        """Absolute deviation from the desired percentile in cell units."""
        return abs(self.candidate.distance - self.requested_distance)


@dataclass(frozen=True)
class ScenarioSelection:
    """Result for one scenario, including unavailable scenarios and shortfalls."""
    scenario_label: ScenarioLabel
    candidate_count: int
    selections: tuple[TargetSelection, ...]

    @property
    def shortfall(self) -> int:
        """Number of unfilled slots out of three requested targets."""
        return 3 - len(self.selections)

    @property
    def unavailable_reason(self) -> str | None:
        """Explain why a scenario is unavailable without relaxing its rules."""
        return 'No eligible cells satisfy the scenario predicates.' if not self.candidate_count else None


def eligibility_labels(region: RegionalAnalysis, corrupted_probability: float) -> tuple[ScenarioLabel, ...]:
    """Evaluate all six predicates for an otherwise eligible target cell."""
    p, q = region.reference_mass, region.corrupted_mass
    high = region.reference_class == 'high'
    low = region.reference_class == 'low'
    supported = corrupted_probability > 0
    tests = (
        high and region.corrupted_class == 'high' and supported,
        high and 0 < q <= 0.5 * p and supported,
        high and q == 0 and corrupted_probability == 0,
        high and q > 0 and corrupted_probability == 0,
        low and region.corrupted_class == 'low' and supported,
        low and region.corrupted_class == 'high' and q >= 2 * p and supported,
    )
    return tuple(label for label, matches in zip(SCENARIO_LABELS, tests) if matches)


def enumerate_candidates(scenario: 'PreparedScenario', config: 'SimulationConfig') -> tuple[TargetCandidate, ...]:
    """Enumerate all eligible cells, including cells matching no scenario label.

    Reuse the canonical partition and pre-floor regional analysis. Eligibility
    requires valid, reachable, positive reference probability and not the start.
    No random draws, floor application or search outcomes are involved.
    """
    regions = analyze_regions(scenario, config)
    p, q = scenario.ground_truth, scenario.corrupted_prior
    eligible = scenario.target_valid_mask & scenario.reachable_mask & (p > 0)
    eligible[scenario.start_position] = False
    sr, sc = scenario.start_position
    candidates = []
    for regional in regions:
        region = regional.region
        # Local indices are translated using the actual partition geometry.
        for local_row, local_col in np.argwhere(eligible[region.slices]):
            row, col = int(local_row) + region.r0, int(local_col) + region.c0
            cell = (row, col)
            corrupted = float(q[cell])
            candidates.append(TargetCandidate(
                cell, hypot(row - sr, col - sc), float(p[cell]), corrupted,
                regional, eligibility_labels(regional, corrupted),
            ))
    return tuple(sorted(candidates, key=lambda c: c.position))


def describe_target(scenario: 'PreparedScenario', config: 'SimulationConfig', position: Cell) -> TargetCandidate:
    """Return diagnostics for an eligible coordinate, even if it has no labels.

    This supports later matched-corruption comparisons. Ineligible coordinates
    raise ValueError; generic simulator explicit-target behavior is unchanged.
    """
    if (not isinstance(position, tuple) or len(position) != 2
            or any(type(v) is not int for v in position)):
        raise ValueError('Position must be a tuple of two integer coordinates.')
    for candidate in enumerate_candidates(scenario, config):
        if candidate.position == position:
            return candidate
    raise ValueError('Position is not eligible under the controlled target protocol.')


def select_scenario_targets(candidates: tuple[TargetCandidate, ...], label: ScenarioLabel) -> ScenarioSelection:
    """Select at most three distinct cells using approved percentile rules.

    Compute linear percentiles over all matching cells before any selections.
    Prefer unused regions, then minimize deviation, then row/column order.
    One candidate fills the middle; two fill near and far by distance order.
    """
    if label not in SCENARIO_LABELS:
        raise ValueError('Unknown target scenario label.')
    pool = [c for c in candidates if label in c.eligibility_labels]
    count = len(pool)
    if len({c.position for c in pool}) != count:
        raise ValueError('Candidate coordinates must be unique within a map.')
    if not count:
        return ScenarioSelection(label, 0, ())
    percentiles = (50,) if count == 1 else (10, 90) if count == 2 else (10, 50, 90)
    desired = np.percentile([c.distance for c in pool], percentiles, method='linear')
    remaining = list(pool)
    used_regions: set[int] = set()
    selections = []
    for percentile, distance in zip(percentiles, desired):
        if count <= 2:
            chosen = min(remaining, key=lambda c: (c.distance, c.position))
        else:
            # Diversity takes precedence over closeness to the distance quantile.
            chosen = min(remaining, key=lambda c: (
                c.region_id in used_regions, abs(c.distance - distance), c.position,
            ))
        selections.append(TargetSelection(chosen, label, percentile, float(distance)))
        remaining.remove(chosen)
        used_regions.add(chosen.region_id)
    return ScenarioSelection(label, count, tuple(selections))


def select_targets(scenario: 'PreparedScenario', config: 'SimulationConfig') -> tuple[ScenarioSelection, ...]:
    """Return all six scenario results in protocol order for one prepared map.

    Keep repeated coordinates across labels as separate selection occurrences;
    the caller associates these results with the corruption ID. Step 6.9 will
    combine occurrences into physical episodes, not this selection routine.
    """
    candidates = enumerate_candidates(scenario, config)
    return tuple(select_scenario_targets(candidates, label) for label in SCENARIO_LABELS)
