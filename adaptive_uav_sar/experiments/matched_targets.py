"""Build the physical target registry and matched pre-floor target conditions.

Selection provenance belongs to the original map; eligibility is recomputed
on each destination map. No strategy requests, flooring or episodes are run.
"""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

import numpy as np

from .corruption_configs import PHASE6_CORRUPTIONS, phase6_simulation_config
from .experiment_config import EpsilonId, epsilon_ids_for_label, epsilon_ids_for_labels
from .target_selection import (
    Cell, SCENARIO_LABELS, ScenarioLabel, TargetCandidate, TargetSelection,
    enumerate_candidates,
)

if TYPE_CHECKING:
    from .preparation_diagnostics import PreparationReport
    from ..simulation.config import SimulationConfig


def target_id(position: Cell) -> str:
    """Return a stable coordinate ID, independent of map, label and input order."""
    if (not isinstance(position, tuple) or len(position) != 2
            or any(type(value) is not int or value < 0 for value in position)):
        raise ValueError('Expected a nonnegative integer (row, column) tuple.')
    row, col = position
    return f'R{row:03d}_C{col:03d}'


@dataclass(frozen=True)
class PhysicalTarget:
    """One coordinate in the union of all Group A selections."""
    position: Cell

    @property
    def target_id(self) -> str:
        return target_id(self.position)


@dataclass(frozen=True)
class SelectionProvenance:
    """One original selection occurrence, retaining its distance stratum."""
    corruption_id: str
    selection: TargetSelection

    @property
    def target_id(self) -> str:
        return target_id(self.selection.candidate.position)


@dataclass(frozen=True)
class MatchedTarget:
    """One physical target evaluated against one pre-floor corruption map."""
    corruption_id: str
    target: PhysicalTarget
    candidate: TargetCandidate

    @property
    def target_id(self) -> str:
        return self.target.target_id

    @property
    def eligibility_labels(self) -> tuple[ScenarioLabel, ...]:
        return self.candidate.eligibility_labels

    @property
    def epsilon_ids(self) -> tuple[EpsilonId, ...]:
        """Union grid for the map-coordinate pair, including unlabeled cases."""
        return epsilon_ids_for_labels(self.eligibility_labels)

    @property
    def requested_labels(self) -> tuple[ScenarioLabel | None, ...]:
        """Label-specific B/C requests; None represents an empty eligibility set."""
        return self.eligibility_labels or (None,)

    def epsilon_ids_for_label(self, label: ScenarioLabel | None) -> tuple[EpsilonId, ...]:
        """Keep a scenario-specific grid separate from the pair's union grid."""
        if label not in self.requested_labels:
            raise ValueError('Requested label does not match this target under this map.')
        return epsilon_ids_for_label(label)


@dataclass(frozen=True)
class MatchedTargetRegistry:
    """Immutable registry and its two separate provenance/condition relations."""
    targets: tuple[PhysicalTarget, ...]
    provenance: tuple[SelectionProvenance, ...]
    matched: tuple[MatchedTarget, ...]


def build_matched_targets(
    reports: Iterable['PreparationReport'], config: 'SimulationConfig | None' = None,
) -> MatchedTargetRegistry:
    """Match the union of selected coordinates against all C0-C6 reports.

    Enumerate eligible candidates once per map and index by coordinate. Reject
    missing/duplicate maps, inconsistent environments and stale selections.
    Keep all selection occurrences and use canonical ordering for reproducibility.
    An eligible coordinate with no scenario predicate is not an error.
    """
    config = phase6_simulation_config() if config is None else config
    expected_ids = tuple(c.corruption_id for c in PHASE6_CORRUPTIONS)
    by_id: dict[str, 'PreparationReport'] = {}
    for report in reports:
        if report.corruption_id in by_id:
            raise ValueError(f'Duplicate corruption report: {report.corruption_id}.')
        by_id[report.corruption_id] = report
    if set(by_id) != set(expected_ids):
        raise ValueError('Expected exactly one preparation report for each C0-C6.')

    reference = by_id['C0'].scenario
    provenance: list[SelectionProvenance] = []
    seen_occurrences: set[tuple[str, ScenarioLabel, int]] = set()
    for corruption_id in expected_ids:
        report = by_id[corruption_id]
        scenario = report.scenario
        # Physical coordinate identity is meaningful only in a common environment.
        if (scenario.start_position != reference.start_position
                or scenario.invalid_cells_as_obstacles != reference.invalid_cells_as_obstacles
                or any(not np.array_equal(getattr(scenario, field), getattr(reference, field))
                       for field in ('ground_truth', 'target_valid_mask',
                                     'uav_traversable_mask', 'reachable_mask'))):
            raise ValueError(f'Inconsistent matched environment: {corruption_id}.')
        for result in report.selections:
            if result.scenario_label not in SCENARIO_LABELS:
                raise ValueError('Unknown selection scenario label.')
            for selection in result.selections:
                if (selection.scenario_label != result.scenario_label
                        or selection.percentile not in (10, 50, 90)
                        or selection.scenario_label not in selection.candidate.eligibility_labels):
                    raise ValueError('Inconsistent selection provenance.')
                key = (corruption_id, selection.scenario_label, selection.percentile)
                if key in seen_occurrences:
                    raise ValueError(f'Duplicate selection occurrence: {key}.')
                seen_occurrences.add(key)
                provenance.append(SelectionProvenance(corruption_id, selection))

    provenance.sort(key=lambda p: (expected_ids.index(p.corruption_id),
                                    SCENARIO_LABELS.index(p.selection.scenario_label),
                                    p.selection.percentile))
    targets = tuple(PhysicalTarget(position) for position in sorted({
        p.selection.candidate.position for p in provenance
    }))
    matched: list[MatchedTarget] = []
    for corruption_id in expected_ids:
        scenario = by_id[corruption_id].scenario
        candidates = enumerate_candidates(scenario, config)
        indexed = {candidate.position: candidate for candidate in candidates}
        if len(indexed) != len(candidates):
            raise ValueError(f'Duplicate candidate coordinates: {corruption_id}.')
        # Compare original selected diagnostics against fresh pre-floor analysis.
        # This catches reports paired with different prepared maps/configurations.
        for p in provenance:
            if p.corruption_id == corruption_id:
                candidate = p.selection.candidate
                if indexed.get(candidate.position) != candidate:
                    raise ValueError(f'Stale selection diagnostics: {corruption_id}, {candidate.position}.')
        for target in targets:
            candidate = indexed.get(target.position)
            if candidate is None:
                raise ValueError(f'Target {target.target_id} is ineligible under {corruption_id}.')
            matched.append(MatchedTarget(corruption_id, target, candidate))
    return MatchedTargetRegistry(targets, tuple(provenance), tuple(matched))


def main() -> None:
    """Inspect matched-target counts without creating any simulation requests."""
    from collections import Counter
    from .preparation_diagnostics import prepare_diagnostics

    registry = build_matched_targets(prepare_diagnostics())
    print(f'Physical targets: {len(registry.targets)}')
    print(f'Selection occurrences: {len(registry.provenance)}')
    print(f'Matched map-target pairs: {len(registry.matched)}')
    print('Map  Matched  Unlabeled  Multi-label  Full grid  Partial grid')
    for corruption in PHASE6_CORRUPTIONS:
        records = [r for r in registry.matched if r.corruption_id == corruption.corruption_id]
        grids = Counter(len(r.epsilon_ids) for r in records)
        print(f'{corruption.corruption_id:3}  {len(records):7}  '
              f'{sum(not r.eligibility_labels for r in records):9}  '
              f'{sum(len(r.eligibility_labels) > 1 for r in records):11}  '
              f'{grids[4]:9}  {grids[2]:12}')
    counts = Counter(label for r in registry.matched for label in r.requested_labels)
    print('Eligibility counts (overlaps counted under each label):')
    for label in (*SCENARIO_LABELS, None):
        print(f'  {label or "Unlabeled"}: {counts[label]}')


if __name__ == '__main__':
    main()
