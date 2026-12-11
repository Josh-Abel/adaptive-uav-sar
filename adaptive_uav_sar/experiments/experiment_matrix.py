"""Expand the approved Phase 6 requests without claiming episode equivalence."""
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from typing import TYPE_CHECKING, Iterable

import numpy as np

from .corruption_configs import PHASE6_CORRUPTIONS
from .experiment_config import (
    EXPERIMENT_GROUPS, EPSILON_VALUES, PHASE6_SENSOR_PD, PHASE6_PROBABILITY_CUTOFF,
    ExperimentConfig, ExperimentGroup, StrategyConfig, SCENARIO_EPSILON_IDS,
    strategy_configurations,
)
from .matched_targets import MatchedTarget, MatchedTargetRegistry, build_matched_targets
from .target_selection import Cell, ScenarioLabel

if TYPE_CHECKING:
    from .preparation_diagnostics import PreparationReport


IDENTITY_VERSION = 'phase6-request-v1'


def content_id(prefix: str, payload: object) -> str:
    """Hash canonical JSON, rejecting non-finite values and retaining full digest."""
    data = json.dumps(payload, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('utf-8')
    return f'{prefix}_{sha256(data).hexdigest()}'


def array_fingerprint(array: np.ndarray) -> str:
    """Hash array shape, dtype and exact C-order bytes (not rounded values)."""
    a = np.asarray(array)
    header = json.dumps([a.dtype.str, a.shape], separators=(',', ':')).encode()
    return sha256(header + b'\0' + a.tobytes(order='C')).hexdigest()


@dataclass(frozen=True)
class ExperimentRequest:
    """One analysis request; no physical episode or completed result is implied."""
    request_id: str
    group: ExperimentGroup
    corruption_id: str
    target_id: str
    position: Cell
    requested_label: ScenarioLabel | None
    eligibility_labels: tuple[ScenarioLabel, ...]
    selection_percentile: int | None
    strategy_config: StrategyConfig
    sensor_seed: int

    @property
    def condition_key(self) -> tuple[str, Cell, str, str, int]:
        """Exact named condition, ignoring analysis grouping and selection labels.

        This is a counting key only. Effective-input verification comes later.
        """
        return (self.corruption_id, self.position, self.strategy_config.strategy,
                self.strategy_config.epsilon_id, self.sensor_seed)


@dataclass(frozen=True)
class ExperimentMatrix:
    """Requested scope and its deterministic identity, before deduplication."""
    experiment_id: str
    protocol_id: str
    config: ExperimentConfig
    registry: MatchedTargetRegistry
    requests: tuple[ExperimentRequest, ...]

    @property
    def unique_named_conditions(self) -> int:
        """Count distinct named inputs, without asserting equivalent execution."""
        return len({r.condition_key for r in self.requests})


def build_experiment_matrix(
    reports: Iterable['PreparationReport'], config: ExperimentConfig | None = None,
) -> ExperimentMatrix:
    """Build the registry once and expand A by provenance, B/C by actual label.

    The protocol fingerprint includes actual prepared map bytes and shared
    controls. Seed schedule is scope, not protocol: overlapping request IDs
    remain stable when moving from pilot to controlled. Full request IDs include
    group, requested label and selection stratum, even if inputs are identical.
    No floor application, simulator execution or episode reuse occurs here.
    """
    config = ExperimentConfig() if config is None else config
    reports = tuple(reports)
    registry = build_matched_targets(reports)
    controls = asdict(config.simulation_config())
    # Individual seeds are in request identity; schedule length is in scope.
    del controls['random_seed']
    maps = {
        r.corruption_id: {
            'arrays': {name: array_fingerprint(getattr(r.scenario, name)) for name in (
                'ground_truth', 'corrupted_prior', 'uniform_prior', 'target_valid_mask',
                'uav_traversable_mask', 'reachable_mask')},
            'start': r.scenario.start_position,
            'obstacles': r.scenario.invalid_cells_as_obstacles,
        } for r in reports
    }
    protocol_id = content_id('protocol', {
        'version': IDENTITY_VERSION, 'controls': controls, 'maps': maps,
        'corruptions': [asdict(c) for c in PHASE6_CORRUPTIONS],
        'epsilon_values': dict(EPSILON_VALUES), 'sensor_pd': PHASE6_SENSOR_PD, 'cutoff': PHASE6_PROBABILITY_CUTOFF,
        'strategy_rules': {group: {str(label): [asdict(s) for s in
            strategy_configurations(group, levels)] for label, levels in
            SCENARIO_EPSILON_IDS.items()} for group in EXPERIMENT_GROUPS},
    })
    indexed = {(m.corruption_id, m.target_id): m for m in registry.matched}
    requests: list[ExperimentRequest] = []

    def expand(group: ExperimentGroup, matched: MatchedTarget, label: ScenarioLabel | None,
               percentile: int | None) -> None:
        """Use each label's own grid, never the broader union for a narrow label."""
        for strategy in strategy_configurations(group, matched.epsilon_ids_for_label(label)):
            for seed in config.sensor_seeds:
                fields = dict(group=group, corruption_id=matched.corruption_id,
                              target_id=matched.target_id, position=matched.target.position,
                              requested_label=label, eligibility_labels=matched.eligibility_labels,
                              selection_percentile=percentile, sensor_seed=seed)
                identifier = content_id('req', dict(protocol_id=protocol_id,
                                        strategy_config=asdict(strategy), **fields))
                requests.append(ExperimentRequest(identifier, strategy_config=strategy, **fields))

    for p in registry.provenance:
        expand('A', indexed[p.corruption_id, p.target_id],
               p.selection.scenario_label, p.selection.percentile)
    for group in ('B', 'C'):
        for matched in registry.matched:
            for label in matched.requested_labels:
                expand(group, matched, label, None)
    ids = [r.request_id for r in requests]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate request identities; check selection provenance.')
    experiment_id = content_id('exp', {
        'protocol_id': protocol_id, 'config': asdict(config), 'requests': sorted(ids),
        'selection_scope': [dict(corruption_id=p.corruption_id, target_id=p.target_id,
                                 label=p.selection.scenario_label,
                                 percentile=p.selection.percentile,
                                 requested_distance=p.selection.requested_distance)
                            for p in registry.provenance],
    })
    return ExperimentMatrix(experiment_id, protocol_id, config, registry, tuple(requests))


def main() -> None:
    """Print request counts only; no simulator execution or exports."""
    import argparse
    from .preparation_diagnostics import prepare_diagnostics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed-schedule', choices=('pilot', 'controlled', 'extended'), default='pilot')
    parser.add_argument('--log-belief-entropy', action='store_true')
    args = parser.parse_args()
    matrix = build_experiment_matrix(prepare_diagnostics(),
        ExperimentConfig(args.seed_schedule, args.log_belief_entropy))
    counts = Counter(r.group for r in matrix.requests)
    print(f'Experiment ID: {matrix.experiment_id}')
    print(f'Protocol ID: {matrix.protocol_id}')
    print(f'Sensor seeds: {len(matrix.config.sensor_seeds)}')
    for group in EXPERIMENT_GROUPS:
        print(f'Group {group}: {counts[group]} requests')
    print(f'Total analysis requests: {len(matrix.requests)}')
    print(f'Unique named conditions: {matrix.unique_named_conditions}')
    print('Physical episode equivalence: not yet verified')


if __name__ == '__main__':
    main()
