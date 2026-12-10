"""Conventional fixed boustrophedon region coverage (S6)."""

from math import isqrt

from .base_strategy import BaseStrategy, StrategyView


class ConventionalCoverageStrategy(BaseStrategy):
    """Cycle through accessible regions in a fixed geometric order.

    Neither the initial prior nor subsequent observations influence selection.
    The simulator owns all movement, sensing and sweep completion. Any belief
    required by the simulator is a non-operational placeholder for this policy.
    """

    def __init__(self) -> None:
        self._coverage_order: tuple[int, ...] = ()

    @property
    def updates_belief(self) -> bool:
        """Disable Bayesian updates while retaining normal sensor observations."""
        return False

    @property
    def coverage_order(self) -> tuple[int, ...]:
        """Read-only region IDs in their fixed coverage order."""
        return self._coverage_order

    def reset(self, initial_view: StrategyView) -> None:
        """Prepare the geometric coverage cycle for a new episode."""
        if initial_view.completed_sweeps != 0:
            raise ValueError('Reset requires an initial episode view.')

        # The canonical partition contains m*m regions with row-major IDs.
        # Infer m from the full partition, not the accessible subset.
        count = len(initial_view.regions)
        m = isqrt(count)
        if (not count or m * m != count or
                {region.id for region in initial_view.regions} != set(range(count))):
            raise ValueError('Expected a complete square region partition.')

        # Even rows run left to right; odd rows run right to left. Filter
        # unreachable regions without changing the remaining relative order.
        order = []
        for row in range(m):
            columns = range(m) if row % 2 == 0 else range(m - 1, -1, -1)
            for col in columns:
                region_id = row * m + col
                if region_id in initial_view.accessible_region_ids:
                    order.append(region_id)
        self._coverage_order = tuple(order)

    def select_region(self, view: StrategyView) -> int:
        """Return the next region without advancing an independent counter."""
        if not self._coverage_order:
            raise RuntimeError('Call reset() before selecting a region.')

        # Only completed sweeps advance the schedule. Modulo restarts the
        # exact same sequence after every complete accessible coverage cycle.
        selected = self._coverage_order[view.completed_sweeps % len(self._coverage_order)]
        if selected not in view.accessible_region_ids:
            raise ValueError('Coverage order is inconsistent with accessible regions.')
        return selected


if __name__ == '__main__':
    import numpy as np
    from .base_strategy import build_strategy_view
    from ..simulation.config import SimulationConfig
    from ..simulation.state import SimulationState
    from ..simulation.region_sweep import partition_regions

    # Scheduling demonstration only: no movement or sensing is simulated.
    prior = np.full((6, 6), 1 / 36)
    state = SimulationState(SimulationConfig(regions_per_axis=3,
                            snapshot_after_sweep=False), prior, (0, 0))
    regions = partition_regions(prior.shape, 3)
    strategy = ConventionalCoverageStrategy()
    strategy.reset(build_strategy_view(state, regions))
    print('Coverage order:', strategy.coverage_order)
    print('Updates belief:', strategy.updates_belief)
    for _ in range(2 * len(strategy.coverage_order)):
        region_id = strategy.select_region(build_strategy_view(state, regions))
        print(f'Sweep {len(state.regions_completed) + 1}: region {region_id}')
        state.start_region(region_id)
        state.complete_region()
