"""Post-episode SAR results. Never expose these records to search policies."""
from dataclasses import dataclass, field
from enum import Enum
from math import fsum
from functools import cached_property

import numpy as np

from .config import SimulationConfig
from .belief_diagnostics import BeliefCheckpoint
from .detection_model import DetectionModel
from .region_history import RegionVisit
from .region_sweep import Region, partition_regions
from .state import Cell, MovementEvent, ObservationEvent, BeliefSnapshot, SimulationState


class TerminationReason(str, Enum):
    DETECTED = 'detected'
    BUDGET_EXHAUSTED = 'budget_exhausted'
    IMPOSSIBLE_OBSERVATION = 'impossible_observation'
    NO_PROGRESS = 'no_progress'
    ROUTE_FAILURE = 'route_failure'


@dataclass(frozen=True, eq=False)
class SimulationResult:
    """Finished episode; histories share existing immutable records.

    Arrays are shared read-only references, not a security boundary.
    Construct through from_state after the simulator records its final snapshot.
    """
    strategy_name: str
    config: SimulationConfig
    sensor: DetectionModel
    termination_reason: TerminationReason
    target_position: Cell
    final_position: Cell
    distance_traveled: float
    interrupted_region: int | None
    bayesian_update_count: int
    final_target_probability: float
    initial_belief: np.ndarray = field(repr=False)
    target_valid_mask: np.ndarray = field(repr=False)
    uav_traversable_mask: np.ndarray = field(repr=False)
    movements: tuple[MovementEvent, ...] = field(repr=False)
    observations: tuple[ObservationEvent, ...] = field(repr=False)
    regions_started: tuple[int, ...]
    regions_completed: tuple[int, ...]
    belief_history: tuple[BeliefSnapshot, ...] = field(repr=False)

    belief_checkpoints: tuple[BeliefCheckpoint, ...] = field(default=(), repr=False)

    region_history: tuple[RegionVisit, ...] = field(default=(), repr=False)

    @classmethod
    def from_state(cls, state: SimulationState, termination_reason: TerminationReason,
                   *, strategy_name: str, sensor: DetectionModel) -> 'SimulationResult':
        """Capture a terminated mission without mutating state or normalizing a map."""
        reason = TerminationReason(termination_reason)
        if (reason == TerminationReason.DETECTED) != state.detected:
            raise ValueError('Termination reason contradicts detection flag.')
        if state.belief_logging_enabled and (
            not state.belief_history or state.belief_history[-1].reason != 'final'
        ):
            raise ValueError('Record the final belief before collecting results.')
        if state.config.log_belief_checkpoints and (
            not state.belief_checkpoints or state.belief_checkpoints[-1].reason != 'final'
        ):
            raise ValueError('Record the final belief checkpoint before collecting results.')
        # Copy only list containers. Events and saved belief arrays already exist.
        return cls(strategy_name, state.config, sensor, reason, state.target_position,
                   state.position, state.distance_traveled, state.current_region,
                   state.belief_map.observations,
                   state.belief_map.probability(state.target_position),
                   state.initial_belief, state.target_valid_mask, state.uav_traversable_mask,
                   tuple(state.movements), tuple(state.observations),
                   tuple(state.regions_started), tuple(state.regions_completed),
                   tuple(state.belief_history), tuple(state.belief_checkpoints),
                   state.region_visit_history())

    @property
    def success(self) -> bool:
        return self.termination_reason == TerminationReason.DETECTED

    @property
    def distance_to_detection(self) -> float | None:
        # A hit stops movement, so terminal distance equals detection distance.
        return self.distance_traveled if self.success else None

    @property
    def remaining_budget(self) -> float:
        return max(0.0, self.config.search_budget - self.distance_traveled)

    @property
    def transit_distance(self) -> float:
        # Use recorded physical costs, not distances between snapped cell centers.
        return fsum(e.distance for e in self.movements if e.phase == 'transit')

    @property
    def sweep_distance(self) -> float:
        return fsum(e.distance for e in self.movements if e.phase == 'sweep')

    @property
    def observation_count(self) -> int:
        return len(self.observations)

    @property
    def trajectory(self) -> list[Cell]:
        return [self.config.resolve_start_position(self.initial_belief.shape)] + [
            e.end for e in self.movements]

    @property
    def completed_sweeps(self) -> int:
        return len(self.regions_completed)

    @property
    def region_revisits(self) -> int:
        # Count repeated selections, including an interrupted final selection.
        return len(self.regions_started) - len(set(self.regions_started))

    @property
    def immediate_revisits(self) -> int:
        return sum(a == b for a, b in zip(self.regions_started, self.regions_started[1:]))

    @property
    def unique_regions_completed(self) -> int:
        return len(set(self.regions_completed))

    @property
    def unique_valid_cells_observed(self) -> int:
        # Single-cell sensor: only actual observations of valid cells count.
        return len({e.position for e in self.observations if self.target_valid_mask[e.position]})

    @property
    def coverage_fraction(self) -> float:
        # State guarantees at least one valid cell (the target).
        return self.unique_valid_cells_observed / int(np.count_nonzero(self.target_valid_mask))

    @property
    def initial_target_probability(self) -> float:
        return float(self.initial_belief[self.target_position])

    @property
    def initial_zero_support_count(self) -> int:
        # Operational prior AFTER the optional probability floor.
        return int(np.count_nonzero(self.target_valid_mask & (self.initial_belief == 0)))

    @property
    def target_probability_history(self) -> tuple[tuple[int, float, float], ...]:
        """(Observation count, distance, target mass) at existing snapshots only."""
        return tuple((s.observation_count, s.total_distance,
                      float(s.belief[self.target_position])) for s in self.belief_history)

    @property
    def final_belief(self) -> np.ndarray | None:
        """Reuse final snapshot; None when belief logging was disabled."""
        return self.belief_history[-1].belief if self.belief_history else None

    @cached_property
    def _target_region(self) -> Region:
        """Resolve using the same canonical partition as the simulator."""
        row, col = self.target_position
        return next(region for region in partition_regions(
            self.initial_belief.shape, self.config.regions_per_axis)
            if region.r0 <= row < region.r1 and region.c0 <= col < region.c1)

    @property
    def target_region_id(self) -> int:
        return self._target_region.id

    @property
    def first_target_region_selection_distance(self) -> float | None:
        return next((v.selection_distance for v in self.region_history
                     if v.region_id == self.target_region_id), None)

    @cached_property
    def first_target_region_entry_distance(self) -> float | None:
        """Physical occupancy includes the start, transit and sweep detours."""
        region = self._target_region

        def inside(cell: Cell) -> bool:
            row, col = cell
            return region.r0 <= row < region.r1 and region.c0 <= col < region.c1

        if inside(self.config.resolve_start_position(self.initial_belief.shape)):
            return 0.0
        return next((event.total_distance for event in self.movements
                     if inside(event.end)), None)

    @cached_property
    def _target_observation_metrics(self) -> tuple[float | None, int]:
        """Scan once; count only actual sensor events, including the final hit."""
        first = None
        count = 0
        for event in self.observations:
            if event.position == self.target_position:
                if count == 0:
                    first = event.total_distance
                count += 1
        return first, count

    @property
    def first_target_cell_observation_distance(self) -> float | None:
        return self._target_observation_metrics[0]

    @property
    def target_cell_observation_count(self) -> int:
        return self._target_observation_metrics[1]

    @property
    def target_region_selection_count(self) -> int:
        return self.regions_started.count(self.target_region_id)

    @property
    def initial_target_region_probability(self) -> float | None:
        return (self.belief_checkpoints[0].target_region_probability
                if self.belief_checkpoints else None)

    @property
    def final_target_region_probability(self) -> float | None:
        return (self.belief_checkpoints[-1].target_region_probability
                if self.belief_checkpoints else None)

    @property
    def initial_target_region_rank(self) -> int | None:
        return (self.belief_checkpoints[0].target_region_rank
                if self.belief_checkpoints else None)

    @property
    def final_target_region_rank(self) -> int | None:
        return (self.belief_checkpoints[-1].target_region_rank
                if self.belief_checkpoints else None)

    @property
    def failure_class(self) -> str:
        """Classify completed episodes, with abnormal termination taking precedence."""
        if self.success:
            return 'success'
        if self.termination_reason != TerminationReason.BUDGET_EXHAUSTED:
            return 'abnormal_termination'
        if self.first_target_region_entry_distance is None:
            return 'region_coverage_failure'
        if self.target_cell_observation_count == 0:
            return 'cell_coverage_failure'
        return 'sensor_failure'

    def summary(self) -> dict:
        """Flat scalar metrics suitable for a future CSV or experiment table."""
        return dict(strategy_name=self.strategy_name,
                    termination_reason=self.termination_reason.value,
                    success=self.success, search_budget=self.config.search_budget,
                    random_seed=self.config.random_seed, P_D=self.sensor.P_D,
                    probability_floor=self.config.probability_floor,
                    distance_traveled=self.distance_traveled,
                    distance_to_detection=self.distance_to_detection,
                    remaining_budget=self.remaining_budget,
                    transit_distance=self.transit_distance, sweep_distance=self.sweep_distance,
                    observation_count=self.observation_count,
                    bayesian_update_count=self.bayesian_update_count,
                    completed_sweeps=self.completed_sweeps,
                    interrupted_region=self.interrupted_region,
                    region_revisits=self.region_revisits,
                    immediate_revisits=self.immediate_revisits,
                    unique_regions_completed=self.unique_regions_completed,
                    unique_valid_cells_observed=self.unique_valid_cells_observed,
                    coverage_fraction=self.coverage_fraction,
                    initial_target_probability=self.initial_target_probability,
                    final_target_probability=self.final_target_probability,
                    initial_zero_support_count=self.initial_zero_support_count,
                    target_region_id=self.target_region_id,
                    first_target_region_selection_distance=self.first_target_region_selection_distance,
                    first_target_region_entry_distance=self.first_target_region_entry_distance,
                    first_target_cell_observation_distance=self.first_target_cell_observation_distance,
                    target_cell_observation_count=self.target_cell_observation_count,
                    target_region_selection_count=self.target_region_selection_count,
                    initial_target_region_probability=self.initial_target_region_probability,
                    final_target_region_probability=self.final_target_region_probability,
                    initial_target_region_rank=self.initial_target_region_rank,
                    final_target_region_rank=self.final_target_region_rank,
                    failure_class=self.failure_class)


if __name__ == '__main__':
    from pprint import pprint
    from .observation import observe
    from .movement import MovementStep, execute_step

    # Demonstrate collecting a real sensor hit, not a full search simulator.
    config = SimulationConfig(regions_per_axis=1, start_position=(0, 0), search_budget=2)
    state = SimulationState(config, np.full((2, 2), .25), (0, 1))
    sensor = DetectionModel(1)
    rng = np.random.default_rng(config.random_seed)
    state.start_region(0)
    observe(state, sensor, rng, 'sweep')
    execute_step(state, MovementStep((0, 0), (0, 1), 1), 'sweep')
    observe(state, sensor, rng, 'sweep')
    state.record_final_belief()
    result = SimulationResult.from_state(state, TerminationReason.DETECTED,
                                         strategy_name='demo', sensor=sensor)
    pprint(result.summary())
