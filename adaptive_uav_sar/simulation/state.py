"""Mutable state for one closed-loop SAR mission."""

from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Literal

import numpy as np

from .config import SimulationConfig
from .belief_diagnostics import (BeliefCheckpoint, CheckpointReason,
                                 regional_rank, posterior_entropy_bits)
from .detection_model import BeliefMap
from .region_history import RegionVisit
from .probability_support import apply_probability_floor

Cell = tuple[int, int]  # (row, column)
Phase = Literal['transit', 'sweep']


@dataclass(frozen=True)
class MovementEvent:
    """One movement segment and its cumulative cost."""

    start: Cell
    end: Cell
    distance: float
    total_distance: float
    phase: Phase


@dataclass(frozen=True)
class ObservationEvent:
    """One sensor attempt; the true detection probability is private to the simulator."""

    index: int
    position: Cell
    phase: Phase
    detection_probability: float
    detected: bool
    total_distance: float


@dataclass(frozen=True, eq=False)
class BeliefSnapshot:
    """A read-only belief map and the mission progress when it was captured."""

    observation_count: int
    position: Cell
    total_distance: float
    region_id: int | None
    completed_sweeps: int
    reason: Literal['initial', 'interval', 'sweep', 'final']
    belief: np.ndarray = field(repr=False)


def _check_cell(cell: Cell, shape: tuple[int, int]) -> None:
    """Check that a cell is an integer coordinate inside the map."""
    if (not isinstance(cell, tuple) or len(cell) != 2
            or any(type(v) is not int for v in cell)
            or not all(0 <= v < n for v, n in zip(cell, shape))):
        raise ValueError('Cell must be a valid (row, column) inside the map.')


@dataclass
class SimulationState:
    """Track one mission; never pass this full object to a search strategy."""

    config: SimulationConfig
    initial_belief: np.ndarray
    target_position: Cell  # Hidden ground truth, used only for detection.

    # Optional environment masks. Zero belief alone does not imply an obstacle.
    target_valid_mask: np.ndarray | None = None
    uav_traversable_mask: np.ndarray | None = None

    # Initialized automatically, rather than supplied by the caller.
    position: Cell = field(init=False)
    belief_map: BeliefMap = field(init=False, repr=False)
    distance_traveled: float = field(default=0.0, init=False)
    detected: bool = field(default=False, init=False)
    current_region: int | None = field(default=None, init=False)
    regions_started: list[int] = field(default_factory=list, init=False)
    regions_completed: list[int] = field(default_factory=list, init=False)
    movements: list[MovementEvent] = field(default_factory=list, init=False)
    observations: list[ObservationEvent] = field(default_factory=list, init=False)

    belief_history: list[BeliefSnapshot] = field(default_factory=list, init=False, repr=False)

    belief_checkpoints: list[BeliefCheckpoint] = field(default_factory=list, init=False, repr=False)
    _target_region_id: int = field(init=False, repr=False)
    region_history: list[RegionVisit] = field(default_factory=list, init=False, repr=False)
    _active_visit: RegionVisit | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # Expect a normalized, masked prior; apply the configured floor once below.
        # Copy it so neither the caller nor future updates can change the prior.
        belief = np.array(self.initial_belief, dtype=float, copy=True)
        if (belief.ndim != 2 or not np.all(np.isfinite(belief))
                or np.any(belief < 0) or not np.isclose(belief.sum(), 1.0,
                                                       rtol=0, atol=1e-8)):
            raise ValueError('Initial belief must be a normalized, nonnegative 2D map.')
        self.position = self.config.resolve_start_position(belief.shape)
        _check_cell(self.target_position, belief.shape)

        self.target_valid_mask = self._prepare_mask(self.target_valid_mask, belief.shape)
        self.uav_traversable_mask = self._prepare_mask(self.uav_traversable_mask, belief.shape)
        if self.config.invalid_cells_as_obstacles:
            self.uav_traversable_mask &= self.target_valid_mask
        if np.any(belief[~self.target_valid_mask] != 0):
            raise ValueError('Invalid target cells must have zero belief.')
        if not self.target_valid_mask[self.target_position]:
            raise ValueError('Target must be in a valid cell.')
        if not self.uav_traversable_mask[self.position]:
            raise ValueError('UAV starting cell is blocked.')

        # The configured epsilon is total mass allocated to valid zero cells.
        # Reuse probability_support rather than implement another floor.
        if self.config.probability_floor > 0:
            belief = apply_probability_floor(belief, self.config.probability_floor,
                                             self.target_valid_mask)

        # The initial map and masks are fixed throughout the mission.
        belief.setflags(write=False)
        self.target_valid_mask.setflags(write=False)
        self.uav_traversable_mask.setflags(write=False)
        self.initial_belief = belief
        # Import locally because region_sweep imports SimulationState itself.
        from .region_sweep import partition_regions

        # Build region labels once, using the same partition as movement/coverage.
        # BeliefMap caches regional weight sums using these integer labels.
        labels = np.empty(belief.shape, dtype=int)
        for region in partition_regions(belief.shape, self.config.regions_per_axis):
            labels[region.slices] = region.id
        self._target_region_id = int(labels[self.target_position])
        self.belief_map = BeliefMap(belief, self.target_valid_mask, labels)
        if self.config.log_belief_checkpoints:
            self._save_belief_checkpoint('initial')
        if self.belief_logging_enabled:
            self._save_belief_snapshot('initial')

    @staticmethod
    def _prepare_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
        if mask is None:
            return np.ones(shape, dtype=bool)
        mask = np.asarray(mask)
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError('Masks must be Boolean arrays matching the belief shape.')
        return mask.copy()

    @property
    def current_belief(self) -> np.ndarray:
        """Materialize a normalized posterior; do not use for every update."""
        # BeliefMap is the only mutable source of posterior probabilities.
        # This returns a new array; editing it cannot change the actual belief.
        return self.belief_map.normalized_map()

    def current_region_probabilities(self) -> dict[int, float]:
        """Return cached posterior masses for every region, including empty support."""
        # BeliefMap omits labels with no target-valid cells. Preserve the complete
        # partition so strategies can still reason about every physical region.
        masses = self.belief_map.region_probabilities()
        return {i: float(masses.get(i, 0.0))
                for i in range(self.config.regions_per_axis ** 2)}

    @property
    def remaining_budget(self) -> float:
        # Derive the remaining budget instead of maintaining two counters.
        return max(0.0, self.config.search_budget - self.distance_traveled)

    @property
    def observation_count(self) -> int:
        return len(self.observations)

    @property
    def trajectory(self) -> list[Cell]:
        # Derive the trajectory from movement events to avoid duplicate logs.
        return [self.config.resolve_start_position(self.initial_belief.shape)] + [
            event.end for event in self.movements
        ]

    def record_movement(self, destination: Cell, distance: float, phase: Phase) -> None:
        """Record a segment already calculated and validated by the movement module."""
        _check_cell(destination, self.initial_belief.shape)
        if self.detected or self.remaining_budget == 0:
            raise ValueError('Cannot move after detection or budget exhaustion.')
        if phase not in ('transit', 'sweep'):
            raise ValueError('Unknown movement phase.')
        if not self.uav_traversable_mask[destination]:
            raise ValueError('Destination is blocked.')
        if not isfinite(distance) or distance <= 0 or distance > self.remaining_budget:
            raise ValueError('Movement distance must be positive and within budget.')
        if destination == self.position:
            raise ValueError('Movement must change the UAV cell.')
        self.distance_traveled += distance
        self.movements.append(MovementEvent(self.position, destination, distance,
                                            self.distance_traveled, phase))
        self.position = destination

    def record_observation(self, detection_probability: float, detected: bool,
                           phase: Phase) -> None:
        """Record a sensor result; belief updating is handled elsewhere."""
        if self.detected:
            raise ValueError('Cannot observe after successful detection.')
        if phase not in ('transit', 'sweep'):
            raise ValueError('Unknown observation phase.')
        if phase == 'transit' and not self.config.detect_during_transit:
            raise ValueError('Transit detection is disabled.')
        if not 0 <= detection_probability <= 1:
            raise ValueError('Detection probability must be in [0, 1].')
        if (detected and detection_probability == 0) or (not detected and detection_probability == 1):
            raise ValueError('Observation contradicts a deterministic sensor probability.')
        # Allow sensing at the final reachable cell even if movement used the budget.
        self.observations.append(ObservationEvent(self.observation_count, self.position,
                                                   phase, detection_probability, detected,
                                                   self.distance_traveled))
        self.detected = detected

    @property
    def belief_logging_enabled(self) -> bool:
        return (self.config.belief_snapshot_interval is not None
                or self.config.snapshot_after_sweep)

    def _save_belief_checkpoint(self, reason: CheckpointReason) -> None:
        """Read cached probabilities without changing belief or consuming RNG."""
        masses = self.current_region_probabilities()
        region_id = self._target_region_id
        entropy = (posterior_entropy_bits(self.current_belief)
                   if self.config.log_belief_entropy else None)
        self.belief_checkpoints.append(BeliefCheckpoint(
            reason=reason,
            observation_count=self.observation_count,
            completed_sweeps=len(self.regions_completed),
            total_distance=self.distance_traveled,
            bayesian_update_count=self.belief_map.observations,
            target_cell_probability=self.belief_map.probability(self.target_position),
            target_region_probability=masses[region_id],
            target_region_rank=regional_rank(masses, region_id),
            entropy_bits=entropy,
        ))

    def _save_belief_snapshot(self, reason: Literal['initial', 'interval', 'sweep', 'final']) -> None:
        # normalized_map already allocates an independent normalized array.
        belief = self.current_belief
        belief.setflags(write=False)
        self.belief_history.append(BeliefSnapshot(
            self.observation_count, self.position, self.distance_traveled,
            self.current_region, len(self.regions_completed), reason, belief,
        ))

    def record_belief_after_observation(self) -> None:
        """Call once after recording an observation and applying any belief update."""
        interval = self.config.belief_snapshot_interval
        count = self.observation_count
        if interval is None or count == 0 or count % interval != 0:
            return
        # Avoid duplicate interval snapshots if the caller repeats this hook.
        for snapshot in reversed(self.belief_history):
            if snapshot.observation_count < count:
                break
            if snapshot.reason == 'interval' and snapshot.observation_count == count:
                return
        self._save_belief_snapshot('interval')

    def record_final_belief(self) -> None:
        """Finalize histories at termination, even midway through a sweep."""
        # Retain current_region for the existing interrupted-region result field.
        if self._active_visit is not None:
            self._finish_region_visit(completed=False)
        if self.belief_logging_enabled and (
            not self.belief_history or self.belief_history[-1].reason != 'final'
        ):
            self._save_belief_snapshot('final')
        if self.config.log_belief_checkpoints and (
            not self.belief_checkpoints or self.belief_checkpoints[-1].reason != 'final'
        ):
            self._save_belief_checkpoint('final')

    def start_region(self, region_id: int) -> None:
        """Record selection of a region before traveling to it."""
        if self.current_region is not None or self.detected or self.remaining_budget == 0:
            raise ValueError('Cannot start another region now.')
        if type(region_id) is not int or not 0 <= region_id < self.config.regions_per_axis ** 2:
            raise ValueError('Invalid region ID.')
        # Capture the mass before any transit sensing changes the posterior.
        self._active_visit = RegionVisit(
            selection_index=len(self.regions_started), region_id=region_id,
            selection_distance=self.distance_traveled, entry_distance=None,
            end_distance=self.distance_traveled, completed=False,
            probability_at_selection=self.current_region_probabilities()[region_id],
        )
        self.current_region = region_id
        self.regions_started.append(region_id)

    def record_region_entry(self) -> None:
        """Record arrival at the planned entry before its first sweep observation."""
        if self._active_visit is None:
            raise ValueError('No active region visit to enter.')
        if self._active_visit.entry_distance is not None:
            raise ValueError('Region entry already recorded.')
        self._active_visit = replace(self._active_visit,
                                     entry_distance=self.distance_traveled)

    def _finish_region_visit(self, *, completed: bool) -> None:
        """Close the active visit without changing the existing region lifecycle."""
        if self._active_visit is None:
            return
        self.region_history.append(replace(self._active_visit,
                                           end_distance=self.distance_traveled,
                                           completed=completed))
        self._active_visit = None

    def region_visit_history(self) -> tuple[RegionVisit, ...]:
        """Snapshot visit records; support low-level callers without final logging."""
        records = tuple(self.region_history)
        if self._active_visit is not None:
            # Result capture stays read-only even when a caller bypasses finalization.
            records += (replace(self._active_visit, end_distance=self.distance_traveled),)
        return records

    def complete_region(self) -> None:
        """Record a fully completed sweep, including legitimate revisits."""
        if self.current_region is None:
            raise ValueError('No active region to complete.')
        self.regions_completed.append(self.current_region)
        self._finish_region_visit(completed=True)
        # Capture before clearing the active region so its ID is retained.
        if self.config.snapshot_after_sweep:
            self._save_belief_snapshot('sweep')
        if self.config.log_belief_checkpoints:
            self._save_belief_checkpoint('sweep')
        self.current_region = None


if __name__ == '__main__':
    # Small demonstration; no actual path planning or sensor sampling happens here.
    state = SimulationState(SimulationConfig(regions_per_axis=2),
                            np.full((4, 4), 1 / 16), (0, 0))
    state.start_region(0)
    state.record_movement((2, 1), 1.0, 'transit')
    state.record_observation(0.2, False, 'transit')
    state.record_belief_after_observation()
    state.record_final_belief()  # End this illustrative run.
    print('UAV position:', state.position)
    print('Remaining budget:', state.remaining_budget)
    print('Observations:', state.observation_count)
    print('Trajectory:', state.trajectory)
    print('Belief snapshots:', len(state.belief_history))
    print("Belief snapshot end:", state.belief_history[-1])
