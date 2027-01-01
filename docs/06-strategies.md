# 06 - Search strategies

[Documentation home](README.md)

A search policy chooses which region to visit next. The simulator handles movement, sensing, updates and termination. The seven original experimental conditions use three concrete policy classes. A separate [Game Plan 3 runner](17-phase1-controls.md) adds C-A, C-B and C-C through ControlledGreedyStrategy. C-D is test-only. All retain the same movement and sensor implementation.

## Implemented conditions

| ID | Initial map | Policy | Updates | Floor |
|---|---|---|---|---|
| S1 | Correct truth distribution | AdaptiveGreedyStrategy | Yes | No |
| S2 | Corrupted | FixedRankedStrategy | No | No |
| S3 | Corrupted | AdaptiveGreedyStrategy | Yes | No |
| S4 | Uniform over valid target cells | AdaptiveGreedyStrategy | Yes | No |
| S5 | Corrupted | AdaptiveGreedyStrategy | Yes | Configurable |
| S6 | Uniform placeholder | ConventionalCoverageStrategy | No | No |
| S7 | Corrupted | FixedRankedStrategy | No | Configurable |

S1 knows the distribution, not the sampled target. It is a correct-prior reference, not an optimal upper bound. S5/S7 receive `floor_epsilon` (default .01); it may do nothing if no valid zero cells exist. S6 is a prior-independent physical coverage baseline. Its uniform placeholder is marked `belief_is_operational=False` in trial metadata and exports.

## How the policies choose regions

**Fixed ranked (`fixed_rank.py`):** At reset, sort accessible regions using initial masses and initial UAV pose. Select in this frozen order, cycling after all accessible regions are completed. Repeated selection calls at the same completed-sweep count do not advance the policy.

**Adaptive greedy (`adaptive_greedy.py`):** At each decision boundary, select the accessible region with highest current mass using the common ranking key. It may immediately revisit a region. No separate revisit threshold or cost-aware ranking is currently implemented. It never reselects mid-sweep.

**Conventional coverage (`conventional_coverage.py`):** Visit regions in a fixed top-left serpentine order, ignoring probabilities and starting pose. For a 3 by 3 region grid, the full order is:

```text
0 -> 1 -> 2
          |
3 <- 4 <- 5
|
6 -> 7 -> 8
```

Filter inaccessible IDs while keeping relative order. Cycle using the completed-sweep count modulo the accessible list length. The same physical inputs and sensor seed produce the same S6 search irrespective of the corrupted prior.

## Probability-based tie-breaking

`region_ranking.py` compares candidates in this order:

1. Highest regional probability mass.
2. Shortest Euclidean distance to nominal top-left entry (not actual A* route cost).
3. Highest summed mass of up to eight surrounding regions without wrapping.
4. Lowest integer region ID.

Only accessible regions are candidates. Their masses still include unreachable target-valid cells, and neighboring masses use the complete partition. Diagnostic regional rank is separate and uses mass alone.

## Policy interface

`BaseStrategy` exposes `updates_belief`, `reset(initial_view)` and `select_region(view)`. `StrategyView` is frozen and uses a read-only probability mapping. It contains current position, canonical regions, cached regional masses, remaining budget, completed sweeps and accessible IDs. `build_strategy_view` validates geometry and the decision boundary. The hidden target and post-episode records must never be policy inputs.

## Run comparisons

```bash
python -m adaptive_uav_sar.run_simulation --size 40 --regions 4 --budget 1500 --strategies S2 S3
python -m adaptive_uav_sar.run_simulation --strategies S2 S3 S5 S7 --floor-epsilon 0.01
python -m adaptive_uav_sar.run_simulation --strategies S1 S2 S3 S4 S5 S6 S7
python -m adaptive_uav_sar.search_strategies.conventional_coverage
```

S2/S3 compare fixed and adaptive behavior under a common corrupted prior. S3/S5 and S2/S7 compare probability flooring. S4 tests adaptation without a location preference, S6 offers prior-independent coverage, and S1 supplies a correct-prior reference. Account for detection, early termination and unreachable targets when interpreting outcomes.

## Add a policy

A minimal interface example (not a research recommendation):

```python
from adaptive_uav_sar.search_strategies.base_strategy import BaseStrategy

class LowestIDStrategy(BaseStrategy):
    @property
    def updates_belief(self):
        return True

    def select_region(self, view):
        return min(view.accessible_region_ids)
```

Use `Simulator(config, sensor, LowestIDStrategy())` after preparing config and sensor as in [simulation](04-simulation.md). Stateful policies override `reset` to clear their state. To register a new experimental condition, update the runner's validation, policy construction and `strategy_metadata`, then add tests and document its information use. RL/HRL remains future work.

## Matched research controls

C-A and C-B enforce a complete cycle before repeating a sweep. C-C and S3 permit immediate repeats. C-A and C-C score a frozen prior. C-B and S3 use updated beliefs. Passing through a region can detect the target without completing a sweep. The [control definitions](17-phase1-controls.md) belong to the study scripts. They do not add new strategy names to the original CLI. [Exact scoring](18-exact-evaluation.md) also covers S2 and S6.
