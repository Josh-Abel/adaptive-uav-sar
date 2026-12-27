"""Matched greedy controls for Phase 1. The simulator owns sensing and updates."""
from ..search_strategies.base_strategy import BaseStrategy, StrategyView
from ..search_strategies.region_ranking import region_ranking_key


class ControlledGreedyStrategy(BaseStrategy):
    """Rank the public belief, optionally excluding completed sweeps this cycle."""

    def __init__(self, *, updates_belief: bool, require_full_cycle: bool) -> None:
        if type(updates_belief) is not bool or type(require_full_cycle) is not bool:
            raise TypeError('Both control settings must be booleans.')
        self._updates = updates_belief
        self._cycle = require_full_cycle
        self._accessible: frozenset[int] | None = None
        self._completed: set[int] = set()
        self._count = 0
        self._pending: int | None = None

    @property
    def updates_belief(self) -> bool:
        return self._updates

    def reset(self, initial_view: StrategyView) -> None:
        if initial_view.completed_sweeps != 0:
            raise ValueError('Reset requires an initial episode view.')
        self._accessible = initial_view.accessible_region_ids
        self._completed.clear()
        self._count = 0
        self._pending = None

    def select_region(self, view: StrategyView) -> int:
        if self._accessible is None:
            raise RuntimeError('Call reset() before selecting a region.')
        if view.accessible_region_ids != self._accessible:
            raise ValueError('Accessibility changed during a static episode.')

        # Only a new completion count confirms the previous selection.
        delta = view.completed_sweeps - self._count
        if delta == 0 and self._pending is not None:
            return self._pending
        if delta == 1 and self._pending is not None:
            if self._cycle:
                self._completed.add(self._pending)
                if self._completed == self._accessible:
                    self._completed.clear()
            self._count = view.completed_sweeps
            self._pending = None
        elif delta != 0:
            raise ValueError('Expected one confirmed sweep per decision boundary.')

        # Filter candidates only. The ranking key needs every neighbor's mass.
        eligible = self._accessible - self._completed
        candidates = (region for region in view.regions if region.id in eligible)
        self._pending = min(candidates, key=region_ranking_key(view)).id
        return self._pending


def make_control(name: str) -> ControlledGreedyStrategy:
    """Return a fresh Phase 1 policy. S2 and S3 retain their original classes."""
    if name not in ('C-A', 'C-B', 'C-C'):
        raise ValueError(f'Unknown Phase 1 control: {name!r}')
    return ControlledGreedyStrategy(updates_belief=name == 'C-B',
                                    require_full_cycle=name != 'C-C')
