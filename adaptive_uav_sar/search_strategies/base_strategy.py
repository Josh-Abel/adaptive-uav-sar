"""Public decision information and common interface for SAR search strategies."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

from ..simulation.region_sweep import Region, partition_regions
from ..simulation.state import Cell, SimulationState


@dataclass(frozen=True)
class StrategyView:
    """Read-only information available at a region-selection boundary."""

    position: Cell
    regions: tuple[Region, ...]
    region_probabilities: Mapping[int, float]
    remaining_budget: float
    completed_sweeps: int
    # None preserves the original all-regions default for obstacle-free callers.
    accessible_region_ids: frozenset[int] | None = None

    def __post_init__(self) -> None:
        # Copy the small regional mapping so neither the caller nor the policy
        # can change this snapshot. Region objects are already frozen.
        object.__setattr__(self, 'regions', tuple(self.regions))
        object.__setattr__(self, 'region_probabilities',
                           MappingProxyType(dict(self.region_probabilities)))
        object.__setattr__(self, 'position', tuple(self.position))
        # Keep the complete partition for ranking and surrounding-mass ties.
        # Only eligibility changes. Copy mutable input into an immutable set.
        all_ids = frozenset(region.id for region in self.regions)
        accessible = (all_ids if self.accessible_region_ids is None
                      else frozenset(self.accessible_region_ids))
        if any(type(region_id) is not int for region_id in accessible):
            raise ValueError('Accessible region IDs must be integers.')
        if not accessible or not accessible <= all_ids:
            raise ValueError('Accessible regions must be a nonempty subset of the partition.')
        object.__setattr__(self, 'accessible_region_ids', accessible)


def build_strategy_view(state: SimulationState,
                        regions: Sequence[Region], *,
                        accessible_region_ids: frozenset[int] | None = None) -> StrategyView:
    """Simulator-side adapter; never pass the privileged state to a policy.

    regions: the canonical partition created once per episode using
    partition_regions(state.initial_belief.shape, state.config.regions_per_axis).
    Call before the first selection and after each completed sweep.
    For obstacle-aware episodes, the simulator must supply the accessible IDs
    computed once from the starting cell's reachable component. None is the
    legacy all-regions default for obstacle-free callers. No BFS is run here.
    """
    if state.current_region is not None or state.detected or state.remaining_budget == 0:
        raise ValueError('Region selection is not allowed at this point in the mission.')

    # Reuse the cached masses, including regions with zero target support.
    # No access to current_belief or normalized_map is needed.
    masses = state.current_region_probabilities()
    # Validate geometry against the same partition used to build the cache.
    # This costs O(number of regions), not O(number of cells).
    canonical = partition_regions(state.initial_belief.shape, state.config.regions_per_axis)
    if tuple(regions) != tuple(canonical):
        raise ValueError('Regions must match the canonical simulation partition.')

    return StrategyView(position=state.position, regions=tuple(regions),
                        region_probabilities=masses,
                        remaining_budget=state.remaining_budget,
                        completed_sweeps=len(state.regions_completed),
                        accessible_region_ids=accessible_region_ids)


class BaseStrategy(ABC):
    """Common region-selection contract; policies receive only StrategyView."""

    @property
    @abstractmethod
    def updates_belief(self) -> bool:
        """Whether the simulator should apply Bayesian updates after misses."""
        raise NotImplementedError

    def reset(self, initial_view: StrategyView) -> None:
        """Initialize a new episode before sensing or movement.

        Stateful strategies override this to clear old state and prepare their
        schedule. Stateless strategies need no initialization.
        """

    @abstractmethod
    def select_region(self, view: StrategyView) -> int:
        """Return an accessible region ID without executing any actions.

        Called after reset and only at decision boundaries. Repeated calls with
        the same view must not advance a fixed schedule. A fixed policy can
        index its ranking using view.completed_sweeps modulo accessible region count.
        The simulator validates the returned ID and owns sweep completion.
        """
        raise NotImplementedError


if __name__ == '__main__':
    import numpy as np
    from ..simulation.config import SimulationConfig

    # Demonstrate the interface without implementing either search policy.
    state = SimulationState(SimulationConfig(regions_per_axis=2,
                                            snapshot_after_sweep=False),
                            np.full((4, 4), 1 / 16), (0, 0))
    regions = partition_regions(state.initial_belief.shape, state.config.regions_per_axis)
    view = build_strategy_view(state, regions)
    print('Public decision information:', view)
    print('Region IDs:', [region.id for region in view.regions])
