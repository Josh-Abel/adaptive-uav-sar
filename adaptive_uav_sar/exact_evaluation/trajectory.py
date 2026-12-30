"""Diagnostic flights for Game Plan 3. Never supply a trajectory to a policy."""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Iterable, Mapping

import numpy as np

from ..game_plan_3.controls import make_control
from ..search_strategies.adaptive_greedy import AdaptiveGreedyStrategy
from ..search_strategies.conventional_coverage import ConventionalCoverageStrategy
from ..search_strategies.fixed_rank import FixedRankedStrategy
from ..simulation.config import SimulationConfig
from ..simulation.detection_model import DetectionModel
from ..simulation.results import SimulationResult, TerminationReason
from ..simulation.simulator import Simulator
from ..simulation.state import Cell
from .expectations import SensorExpectations, evaluate_schedule


class _AllMissSensor(DetectionModel):
    """Override the outcome alone. ObservationResult still carries P_D."""

    def detect(self, observed_cell, target_cell, rng):
        return False


@dataclass(frozen=True, eq=False)
class AllMissTrajectory:
    """One diagnostic result plus a per-cell index for repeated scoring.

    The result contains placeholder-specific metadata for debugging. Its
    target summaries and recorded true-cell probabilities must never be
    used to score other cells or to compare target-independent routes.
    """

    result: SimulationResult = field(repr=False)
    _schedules: Mapping[Cell, tuple[float, ...]] = field(init=False, repr=False)

    def __post_init__(self):
        r = self.result
        if not isinstance(r.sensor, _AllMissSensor):
            raise ValueError("Expected a diagnostic all-miss sensor")
        if r.termination_reason != TerminationReason.BUDGET_EXHAUSTED:
            raise RuntimeError(f"Incomplete diagnostic route: {r.termination_reason.value}")
        visits: dict[Cell, list[float]] = {}
        for event in r.observations:
            if event.detected:
                raise RuntimeError("Unexpected hit in all-miss history")
            if r.target_valid_mask[event.position]:
                visits.setdefault(event.position, []).append(event.total_distance)
        index = {cell: tuple(times) for cell, times in visits.items()}
        object.__setattr__(self, "_schedules", MappingProxyType(index))

    def distances(self, cell: Cell) -> tuple[float, ...]:
        """Return actual sensor opportunities, including transit and repeats."""
        mask = self.result.target_valid_mask
        if (not isinstance(cell, tuple) or len(cell) != 2
                or any(type(i) is not int or not 0 <= i < n
                       for i, n in zip(cell, mask.shape))
                or not mask[cell]):
            raise ValueError("Expected a valid target cell (row, column)")
        return self._schedules.get(cell, ())

    def evaluate(self, cell: Cell, *, p_true: float,
                 checkpoints: Iterable[float] = ()) -> SensorExpectations:
        """Use the physical sensor rate and the full failure penalty."""
        return evaluate_schedule(self.distances(cell), p_true=p_true,
                                 budget=self.result.config.search_budget,
                                 checkpoints=checkpoints)


def build_all_miss_trajectory(
    policy: str, config: SimulationConfig, initial_belief: np.ndarray, *,
    p_assumed: float, placeholder_target: Cell,
    target_valid_mask: np.ndarray | None = None,
    uav_traversable_mask: np.ndarray | None = None,
) -> AllMissTrajectory:
    """Run the existing simulator with a fresh, deterministic policy.

    Supply the same prepared prior, masks and config as the sampled flight.
    The simulator requires a valid placeholder for its private diagnostics.
    Reuse only with identical planner inputs and verified prefix behavior.
    The sensor RNG is unused. No policy here shares or needs its stream.
    """
    factories = {"S2": FixedRankedStrategy, "S6": ConventionalCoverageStrategy,
                 "S3": AdaptiveGreedyStrategy, "C-B": lambda: make_control("C-B"),
                 "C-A": lambda: make_control("C-A"), "C-C": lambda: make_control("C-C")}
    if policy not in factories:
        raise ValueError(f"Unsupported diagnostic policy: {policy}")
    sensor = _AllMissSensor(p_assumed)
    # SimulationState rejects a forced miss at a certain detection. Also,
    # an updating policy could otherwise condition on an impossible miss.
    if sensor.P_D == 1:
        raise ValueError("Cannot force misses with a perfect assumed sensor")
    simulator = Simulator(config, sensor, factories[policy](), policy)
    result = simulator.run(initial_belief, placeholder_target,
                           target_valid_mask=target_valid_mask,
                           uav_traversable_mask=uav_traversable_mask)
    return AllMissTrajectory(result)
