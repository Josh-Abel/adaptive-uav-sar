"""Orchestrate one closed-loop SAR episode using the existing components."""
from dataclasses import dataclass

import numpy as np

from .config import SimulationConfig
from .detection_model import DetectionModel, ImpossibleObservationError
from .movement import execute_step, iter_transit_steps, require_obstacle_free
from .region_sweep import Region, partition_regions, iter_sweep_steps
from .results import SimulationResult, TerminationReason
from .state import Cell, Phase, SimulationState
from ..belief_map_updating.belief_integration import observe_and_update
from ..search_strategies.base_strategy import BaseStrategy, build_strategy_view


@dataclass(frozen=True)
class Simulator:
    """Reusable episode configuration; each run creates fresh state and RNG."""

    config: SimulationConfig
    sensor: DetectionModel
    strategy: BaseStrategy
    strategy_name: str | None = None

    def run(self, initial_belief: np.ndarray, target_position: Cell, *,
            target_valid_mask: np.ndarray | None = None,
            uav_traversable_mask: np.ndarray | None = None) -> SimulationResult:
        """Run one stationary-target episode with an already normalized prior.

        Target sampling and prior corruption belong to the experiment runner.
        The config seed controls sensor randomness; reset the policy each run.
        """
        state = SimulationState(self.config, initial_belief, target_position,
                                target_valid_mask, uav_traversable_mask)
        require_obstacle_free(state)
        regions = partition_regions(state.initial_belief.shape,
                                    self.config.regions_per_axis)
        rng = np.random.default_rng(self.config.random_seed)
        view = build_strategy_view(state, regions)
        self.strategy.reset(view)

        while state.remaining_budget > 0:
            # Only select at a decision boundary, with no active region.
            region_id = self.strategy.select_region(view)
            if type(region_id) is not int or not 0 <= region_id < len(regions):
                raise ValueError('Strategy returned an invalid region ID.')
            region = regions[region_id]

            # A one-cell sweep at the current pose costs no distance. Allow
            # its first observation, but do not repeatedly sense the same
            # continuous occupancy for free. If the policy selects it again,
            # terminate explicitly rather than forcing a different choice.
            if (region.cell_count == 1 and state.position == region.entry
                    and state.observations
                    and state.observations[-1].position == state.position
                    and state.observations[-1].total_distance == state.distance_traveled):
                reason = TerminationReason.NO_PROGRESS
                break

            state.start_region(region_id)
            try:
                reason = self._search_region(state, region, rng)
            except ImpossibleObservationError:
                # The physical miss remains logged; BeliefMap preserves its last
                # consistent posterior. Do not replace it with an invented prior.
                reason = TerminationReason.IMPOSSIBLE_OBSERVATION
            if reason is not None:
                break
            if state.remaining_budget == 0:
                reason = TerminationReason.BUDGET_EXHAUSTED
                break
            # Cached regional masses reflect every eligible miss so far.
            view = build_strategy_view(state, regions)
        else:
            reason = TerminationReason.BUDGET_EXHAUSTED

        state.record_final_belief()
        return SimulationResult.from_state(
            state, reason, strategy_name=self.strategy_name or type(self.strategy).__name__,
            sensor=self.sensor)

    def _sense(self, state: SimulationState, rng: np.random.Generator,
               phase: Phase) -> bool:
        """Sense once and apply any eligible negative update; return hit flag."""
        result = observe_and_update(state, self.sensor, rng, phase,
                                    updates_belief=self.strategy.updates_belief)
        return result is not None and result.detected

    def _search_region(self, state: SimulationState, region: Region,
                       rng: np.random.Generator) -> TerminationReason | None:
        """Execute committed transit and sweep; None means a completed miss sweep."""
        # Initial occupancy is sensed once, after initial selection. If the UAV
        # starts at the entry, the sweep-entry observation below handles it.
        if not state.movements and not state.observations and len(state.regions_started) == 1:
            if state.position != region.entry and self._sense(state, rng, 'transit'):
                return TerminationReason.DETECTED

        for step in iter_transit_steps(state, region.entry):
            if not execute_step(state, step, 'transit'):
                return TerminationReason.BUDGET_EXHAUSTED
            # Shared entry belongs to the sweep, even if transit sensing is off.
            if state.position != region.entry and self._sense(state, rng, 'transit'):
                return TerminationReason.DETECTED

        # Observe entry even if arrival used the last unit of movement budget.
        # Count completed coverage on a hit at the final sweep cell (including
        # a one-cell region); no additional movement or sensing follows a hit.
        if self._sense(state, rng, 'sweep'):
            if region.cell_count == 1:
                state.complete_region()
            return TerminationReason.DETECTED

        for index, step in enumerate(iter_sweep_steps(state, region), start=1):
            if not execute_step(state, step, 'sweep'):
                return TerminationReason.BUDGET_EXHAUSTED
            if self._sense(state, rng, 'sweep'):
                if index == region.cell_count - 1:
                    state.complete_region()
                return TerminationReason.DETECTED

        state.complete_region()
        return None


if __name__ == '__main__':
    from pprint import pprint
    from ..search_strategies.fixed_rank import FixedRankedStrategy
    from ..search_strategies.adaptive_greedy import AdaptiveGreedyStrategy

    # Small paired demonstration: same prior, target, budget and sensor seed.
    prior = np.full((4, 4), 1 / 16)
    config = SimulationConfig(regions_per_axis=2, search_budget=20)
    sensor = DetectionModel(.8)
    for name, strategy in [('S2', FixedRankedStrategy()), ('S3', AdaptiveGreedyStrategy())]:
        result = Simulator(config, sensor, strategy, name).run(prior, (0, 0))
        pprint(result.summary())
