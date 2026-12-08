"""Fixed ranked-region coverage (S2 and S7)."""

from .base_strategy import BaseStrategy, StrategyView
from .region_ranking import region_ranking_key


class FixedRankedStrategy(BaseStrategy):
    """Rank accessible regions once per episode and repeat the same coverage cycle."""

    def __init__(self) -> None:
        self._ranking: tuple[int, ...] = ()

    @property
    def updates_belief(self) -> bool:
        # The simulator still attempts detection, but never updates the belief.
        return False

    @property
    def ranking(self) -> tuple[int, ...]:
        """Read-only region IDs in their fixed search order."""
        return self._ranking

    def reset(self, initial_view: StrategyView) -> None:
        """Build the fixed ranking from the episode's initial public view."""
        if initial_view.completed_sweeps != 0:
            raise ValueError('Reset requires an initial episode view.')

        # Freeze the shared ranking using the initial position and probabilities.
        # Filter candidates, not the view: the ranking key still needs the
        # complete partition and all regional masses for its tie-breaks.
        accessible = (region for region in initial_view.regions
                      if region.id in initial_view.accessible_region_ids)
        ranked = sorted(accessible, key=region_ranking_key(initial_view))
        self._ranking = tuple(region.id for region in ranked)

    def select_region(self, view: StrategyView) -> int:
        """Return the next region without changing the ranking or a counter."""
        if not self._ranking:
            raise RuntimeError('Call reset() before selecting a region.')
        # Accessibility is fixed for the episode (static obstacles).
        # After K accessible sweeps, modulo K returns to the first region.
        # Repeated calls and incomplete sweeps cannot advance the schedule.
        selected = self._ranking[view.completed_sweeps % len(self._ranking)]
        if selected not in view.accessible_region_ids:
            raise ValueError('Fixed ranking is inconsistent with accessible regions.')
        return selected


if __name__ == '__main__':
    import numpy as np
    from .base_strategy import build_strategy_view
    from ..simulation.config import SimulationConfig
    from ..simulation.state import SimulationState
    from ..simulation.region_sweep import partition_regions

    # Scheduling demonstration only; no physical flight or sensing occurs.
    prior = np.array([[.25, .10], [.50, .15]])
    state = SimulationState(SimulationConfig(regions_per_axis=2,
                                             snapshot_after_sweep=False),
                            prior, (0, 0))
    regions = partition_regions(prior.shape, 2)
    strategy = FixedRankedStrategy()
    strategy.reset(build_strategy_view(state, regions))
    print('Initial regional probabilities:', state.current_region_probabilities())
    print('Fixed ranking:', strategy.ranking)
    print('Updates belief:', strategy.updates_belief)
    for _ in range(2 * len(regions)):
        region_id = strategy.select_region(build_strategy_view(state, regions))
        print(f'Sweep {len(state.regions_completed) + 1}: region {region_id}')
        state.start_region(region_id)
        state.complete_region()
