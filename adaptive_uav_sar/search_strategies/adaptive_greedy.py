"""Adaptive greedy region selection using the current belief (S1/S3/S4/S5)."""

from .base_strategy import BaseStrategy, StrategyView
from .region_ranking import region_ranking_key


class AdaptiveGreedyStrategy(BaseStrategy):
    """Select the highest-current-probability accessible region at each decision boundary."""

    @property
    def updates_belief(self) -> bool:
        # The simulator applies sequential Bayesian updates after eligible misses.
        return True

    def select_region(self, view: StrategyView) -> int:
        """Return the next region ID using only the current public decision view."""
        # Consider all accessible regions, including the one just completed.
        # Keep full regional masses: inaccessible cells retain their belief.
        # min() uses the shared ranking key, whose negative mass makes the
        # largest probability the preferred choice. Unlike sorting, this is O(K).
        accessible = (region for region in view.regions
                      if region.id in view.accessible_region_ids)
        return min(accessible, key=region_ranking_key(view)).id


if __name__ == '__main__':
    import numpy as np
    from .base_strategy import build_strategy_view
    from ..simulation.config import SimulationConfig
    from ..simulation.state import SimulationState
    from ..simulation.region_sweep import partition_regions
    from ..simulation.detection_model import DetectionModel
    from ..belief_map_updating.belief_integration import observe_and_update

    # One-cell regions make the effect of a single failed sweep easy to see.
    prior = np.array([[.50, .30], [.10, .10]])
    state = SimulationState(SimulationConfig(regions_per_axis=2,
                            start_position=(0, 0), snapshot_after_sweep=False),
                            prior, (1, 1))
    regions = partition_regions(prior.shape, 2)
    strategy = AdaptiveGreedyStrategy()
    view = build_strategy_view(state, regions)
    strategy.reset(view)  # Inherited no-op: this policy has no episode state.
    selected = strategy.select_region(view)
    print('Initial masses:', dict(view.region_probabilities))
    print('Selected region:', selected)
    # The UAV is already at the selected single-cell region's entry.
    state.start_region(selected)
    observe_and_update(state, DetectionModel(.8), np.random.default_rng(42),
                       'sweep', updates_belief=strategy.updates_belief)
    state.complete_region()
    view = build_strategy_view(state, regions)
    print('Masses after miss:', {i: round(p, 4) for i, p in view.region_probabilities.items()})
    print('Next region:', strategy.select_region(view))
