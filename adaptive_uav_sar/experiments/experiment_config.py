"""Approved Phase 6 experiment settings and requested strategy configurations.

This module describes requests, not physical episode equivalence. It never
prepares a map, applies a floor or runs a simulation.
"""
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Iterable, Literal, Mapping

if TYPE_CHECKING:
    from .target_selection import ScenarioLabel
    from ..simulation.config import SimulationConfig
    from ..simulation.detection_model import DetectionModel

ExperimentGroup = Literal['A', 'B', 'C']
EpsilonId = Literal['E0', 'E1', 'E2', 'E3']
StrategyId = Literal['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7']
SeedSchedule = Literal['pilot', 'controlled', 'extended']

EXPERIMENT_GROUPS: tuple[ExperimentGroup, ...] = ('A', 'B', 'C')
STRATEGY_IDS: tuple[StrategyId, ...] = ('S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7')
# Group C includes the original un-floored controls and both floor variants.
SENSITIVITY_STRATEGIES: tuple[StrategyId, ...] = ('S2', 'S3', 'S5', 'S7')
FLOOR_STRATEGIES: tuple[StrategyId, ...] = ('S5', 'S7')
EPSILON_VALUES: Mapping[EpsilonId, float] = MappingProxyType({
    'E0': 0.0, 'E1': 0.01, 'E2': 0.05, 'E3': 0.10,
})
FULL_EPSILON_IDS: tuple[EpsilonId, ...] = ('E0', 'E1', 'E2', 'E3')
PARTIAL_EPSILON_IDS: tuple[EpsilonId, ...] = ('E0', 'E1')
# None is the requested label for an eligible matched target with no scenario.
SCENARIO_EPSILON_IDS: Mapping['ScenarioLabel | None', tuple[EpsilonId, ...]] = MappingProxyType({
    'T1': FULL_EPSILON_IDS,
    'T2': PARTIAL_EPSILON_IDS,
    'T3a': FULL_EPSILON_IDS,
    'T3b': FULL_EPSILON_IDS,
    'T4': PARTIAL_EPSILON_IDS,
    'T5': PARTIAL_EPSILON_IDS,
    None: PARTIAL_EPSILON_IDS,
})
FIRST_SENSOR_SEED = 1000
SENSOR_REPETITIONS: Mapping[SeedSchedule, int] = MappingProxyType({
    'pilot': 3, 'controlled': 30, 'extended': 100,
})
PHASE6_SENSOR_PD = 0.8
PHASE6_PROBABILITY_CUTOFF = 0.0  # Not applied by the current simulator.


def epsilon_ids_for_label(label: 'ScenarioLabel | None') -> tuple[EpsilonId, ...]:
    """Return the approved grid for one requested label, or None if unlabeled."""
    if label not in SCENARIO_EPSILON_IDS:
        raise ValueError(f'Unknown target scenario label: {label!r}.')
    return SCENARIO_EPSILON_IDS[label]


def epsilon_ids_for_labels(labels: Iterable['ScenarioLabel']) -> tuple[EpsilonId, ...]:
    """Return the ordered union of applicable grids for actual eligibility labels.

    An empty eligibility set receives E0/E1. Use epsilon_ids_for_label when
    generating individual scenario requests so that union levels do not leak
    into a label-specific analysis. None is not an actual eligibility label.
    """
    applicable: set[EpsilonId] = set()
    for label in labels:
        if label is None:
            raise ValueError('Use an empty iterable for an unlabeled target.')
        applicable.update(epsilon_ids_for_label(label))
    if not applicable:
        return PARTIAL_EPSILON_IDS
    # Preserve protocol order, regardless of label order or duplicates.
    return tuple(level for level in FULL_EPSILON_IDS if level in applicable)


@dataclass(frozen=True)
class StrategyConfig:
    """Requested policy label and epsilon ID, before equivalence checking."""
    strategy: StrategyId
    epsilon_id: EpsilonId = 'E0'

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGY_IDS:
            raise ValueError(f'Unknown strategy: {self.strategy!r}.')
        if self.epsilon_id not in EPSILON_VALUES:
            raise ValueError(f'Unknown epsilon ID: {self.epsilon_id!r}.')
        if self.epsilon_id != 'E0' and self.strategy not in FLOOR_STRATEGIES:
            raise ValueError('Only S5 and S7 may request nonzero epsilon.')

    @property
    def epsilon(self) -> float:
        """Numeric requested floor mass for run_prepared_trial(floor_epsilon=...)."""
        return EPSILON_VALUES[self.epsilon_id]


def strategy_configurations(
    group: ExperimentGroup, epsilon_ids: Iterable[EpsilonId]
) -> tuple[StrategyConfig, ...]:
    """Expand a label-specific or union grid into ordered strategy requests.

    A/B include all seven labels. C includes S2/S3 as sensitivity controls
    and S5/S7 at every applicable level, including E0. No equivalence is
    assumed here. The approved grids are partial or full; reject other grids
    to avoid silently dropping a control or adding an unapproved treatment.
    """
    if group not in EXPERIMENT_GROUPS:
        raise ValueError(f'Unknown experiment group: {group!r}.')
    requested = set(epsilon_ids)
    if requested not in (set(PARTIAL_EPSILON_IDS), set(FULL_EPSILON_IDS)):
        raise ValueError('Expected the approved partial or full epsilon grid.')
    levels = tuple(level for level in FULL_EPSILON_IDS if level in requested)
    strategies = SENSITIVITY_STRATEGIES if group == 'C' else STRATEGY_IDS
    return tuple(
        StrategyConfig(strategy, level)
        for strategy in strategies
        for level in (levels if strategy in FLOOR_STRATEGIES else ('E0',))
    )


@dataclass(frozen=True)
class ExperimentConfig:
    """Execution-independent settings for the controlled Phase 6 protocol.

    All groups use the same sensor and common motion/environment controls.
    Seed schedules are nested, so the pilot and controlled suites share the
    same seeds for overlapping physical conditions. Full snapshots stay off;
    compact checkpoints are required and optional entropy is configurable.
    """
    seed_schedule: SeedSchedule = 'pilot'
    log_belief_entropy: bool = False

    def __post_init__(self) -> None:
        if self.seed_schedule not in SENSOR_REPETITIONS:
            raise ValueError(f'Unknown sensor seed schedule: {self.seed_schedule!r}.')
        if type(self.log_belief_entropy) is not bool:
            raise ValueError('log_belief_entropy must be a Boolean.')

    @property
    def sensor_seeds(self) -> tuple[int, ...]:
        """The approved sensor seeds in ascending order."""
        return tuple(range(FIRST_SENSOR_SEED,
                           FIRST_SENSOR_SEED + SENSOR_REPETITIONS[self.seed_schedule]))

    def simulation_config(self, sensor_seed: int | None = None) -> 'SimulationConfig':
        """Reuse the common simulator config, with compact experiment logging.

        The base floor remains zero; the existing runner assigns the requested
        floor to S5/S7 and state applies it once. A supplied seed must belong
        to this schedule; None selects its first seed without sampling.
        """
        from .corruption_configs import phase6_simulation_config

        seed = self.sensor_seeds[0] if sensor_seed is None else sensor_seed
        if type(seed) is not int or seed not in self.sensor_seeds:
            raise ValueError('sensor_seed must belong to the selected schedule.')
        return replace(phase6_simulation_config(),
                       random_seed=seed,
                       belief_snapshot_interval=None,
                       snapshot_after_sweep=False,
                       log_belief_checkpoints=True,
                       log_belief_entropy=self.log_belief_entropy)

    def sensor(self) -> 'DetectionModel':
        """Construct the existing single-cell sensor with the approved P_D."""
        from ..simulation.detection_model import DetectionModel

        return DetectionModel(P_D=PHASE6_SENSOR_PD)
