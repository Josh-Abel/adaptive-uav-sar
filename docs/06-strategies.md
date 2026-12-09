# 06 - Search strategies

[Documentation home](README.md)

A policy decides which region to search next. It does not fly the UAV, sample detections or update the map itself. The simulator executes these operations on behalf of the policy.

## Implemented experimental conditions

| ID | Initial prior | Policy class | Bayesian updates | Floor |
| --- | --- | --- | --- | --- |
| S1 | Correct ground truth distribution | AdaptiveGreedyStrategy | Yes | No |
| S2 | Corrupted | FixedRankedStrategy | No | No |
| S3 | Corrupted | AdaptiveGreedyStrategy | Yes | No |
| S4 | Uniform over target-valid cells | AdaptiveGreedyStrategy | Yes | No |
| S5 | Corrupted | AdaptiveGreedyStrategy | Yes | Configurable |
| S7 | Corrupted | FixedRankedStrategy | No | Configurable |

S6 is not implemented or accepted by the runner. S1 knows the distribution, not the sampled target. S5/S7 use `floor_epsilon` (default .01), which may do nothing if there are no valid zero cells. The six conditions reuse two policy classes rather than six different algorithms.

## Fixed versus adaptive

`fixed_rank.py`: `FixedRankedStrategy.reset` sorts accessible regions once using initial masses and initial position. `select_region` indexes the frozen ranking by completed sweep count modulo the number of accessible regions. It repeats the cycle and never changes belief. Repeated calls with the same view do not advance the schedule.

`adaptive_greedy.py`: `AdaptiveGreedyStrategy.select_region` chooses the region with the highest current mass using the common ranking key. It is stateless and may immediately revisit the last region. No separate revisit threshold is implemented. It does not replan mid-sweep or optimize probability per travel cost.

## Tie-breaking

`region_ranking.py` compares, in order:

1. Highest regional probability mass.
2. Shortest Euclidean distance from current position to the nominal top-left entry (not obstacle route distance or alternative entry).
3. Highest sum of probability in up to eight surrounding regions, excluding the candidate and without wrapping.
4. Lowest integer region ID.

Only accessible regions may be selected, but their masses include inaccessible target-valid cells, and neighboring masses use the complete partition.

## Policy interface and information boundary

`base_strategy.py` provides `BaseStrategy` and `StrategyView`. The view contains position, regions, cached regional probabilities, remaining budget, completed sweeps and accessible region IDs. It is a frozen snapshot with a read-only probability mapping. `build_strategy_view` is simulator-side and validates canonical geometry and the decision boundary. Do not give a policy the privileged state, target position, private observation probabilities or result records. This is a design boundary, not a sandbox against malicious Python code.

## Run comparisons

```bash
python -m adaptive_uav_sar.run_simulation --strategies S2 S3 --size 40 --regions 4 --budget 1500
python -m adaptive_uav_sar.run_simulation --strategies S2 S3 S5 S7 --floor-epsilon 0.01
python -m adaptive_uav_sar.search_strategies.fixed_rank
python -m adaptive_uav_sar.search_strategies.adaptive_greedy
```

S2 versus S3 isolates updating under the current policy implementations. S3 versus S5 and S2 versus S7 investigate flooring, and S1/S4 provide reference conditions. All comparisons must account for early termination and unreachable targets.

## Add a policy

For a simple example, choose the lowest accessible region ID every time. This is intentionally a minimal interface demonstration, not a recommended research baseline.

```python
from adaptive_uav_sar.search_strategies.base_strategy import BaseStrategy

class LowestIDStrategy(BaseStrategy):
    @property
    def updates_belief(self):
        return True

    def select_region(self, view):
        return min(view.accessible_region_ids)
```

Use the class with `Simulator(config, sensor, LowestIDStrategy())`. A stateful policy should override `reset` to clear its episode state. To expose it through the runner, extend the supported strategy identifiers and mapping in `run_trial`, document the new experimental condition and add tests. RL/HRL remains a potential extension rather than existing functionality.
