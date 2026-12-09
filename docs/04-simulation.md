# 04 - Simulation engine

[Documentation home](README.md)

## Configuration and state

`simulation/config.py` defines the frozen `SimulationConfig`. Its defaults are budget 20,000 cell units, center start, 10 regions per axis, lawnmower sweep, transit sensing and transit updates enabled, invalid cells not automatically obstacles, floor 0, sensor seed 42, no interval snapshots, and sweep snapshots enabled. CLI defaults differ for region count (5) and sensor seed (44).

`simulation/state.py` creates a fresh mutable `SimulationState` for each episode. It requires a finite nonnegative normalized 2D prior, a valid target position and shape-compatible Boolean masks. It copies the arrays, applies the configured floor once, makes initial maps and masks read-only, and initializes cached regional probabilities. Coordinates are `(row, column)`, with row 0 at the top.

| State member | Meaning |
| --- | --- |
| `position` | Current UAV cell |
| `distance_traveled`, `remaining_budget` | Recorded physical cost and derived unspent budget |
| `current_region` | Selected region, or None at decision boundaries |
| `regions_started`, `regions_completed` | Selection and completed coverage history |
| `movements`, `observations` | Actual events, not planned routes |
| `belief_map` | Mutable lazy posterior |
| `current_belief` | Newly materialized normalized array; editing it does not modify state |
| `belief_history` | Optional read-only normalized snapshots |

## Regions and sweeps

`region_sweep.py` partitions a grid into m by m rectangular regions with row-major IDs. Bounds are half-open, like NumPy slices. Remainder cells go to the first regions along each axis; sizes can differ by one. Regional probability is a sum, not a mean.

```python
from adaptive_uav_sar.simulation.region_sweep import partition_regions, generate_sweep_path
regions = partition_regions((5, 7), 2)
print(regions[0].shape)  # (3, 4)
print(generate_sweep_path(regions[0]))
```

The lawnmower path traverses alternating rows, starting at the top-left cell. Entry sensing is separate from movement. Subsequent open-grid sweep steps cost one cell unit each.

## Transit and pathfinding

`movement.py` plans and executes steps. Open-grid transit uses a continuous Euclidean straight line with sampled neighboring observation cells (ceiling discretization, falling back to the lower cell at the boundary). Costs are portions of the continuous line length, not the length of the snapped staircase. The start is excluded and destination included in the planned route.

`pathfinding.py` supplies BFS reachability and deterministic A* routing when any UAV cell is blocked. Eight-connected movement costs 1 axially and sqrt(2) diagonally. Diagonal corner cutting is prohibited; both side cells must be traversable. A* uses octile distance, returns an empty list when already at destination and None when no route exists. The planner does not mutate state.

```python
import numpy as np
from adaptive_uav_sar.simulation.pathfinding import astar_path, reachable_cells
mask = np.ones((5, 7), dtype=bool)
mask[:4, 3] = False
steps = astar_path((1, 1), (1, 5), mask)
print([step.end for step in steps])
print(reachable_cells((1, 1), mask).sum())
```

`execute_step` checks adjacency through `MovementStep`, current position, boundaries, collisions, budget and detection status. It refuses unaffordable steps rather than moving partially. No sensing occurs inside movement execution.

## Obstacles and coverage

The simulator computes the reachable component once. Regions with no reachable cells are ineligible. A blocked nominal entry is replaced by the first reachable cell in lawnmower order. During obstacle-aware sweeping, A* routes between required cells and may leave the region. Cells observed incidentally within the region count toward coverage, and planned destinations already covered can be skipped. Physical revisits still generate observations. All detour movement counts toward the budget.

A sweep completes only after every required reachable cell in the region was actually observed. An observation on a target-invalid but reachable cell still counts toward physical sweep completion, but not target-valid coverage metrics.

## Simulator lifecycle

`simulator.py` creates state, regions, reachability and a seeded sensor RNG; resets the policy; then selects, transits and sweeps repeatedly. A first occupancy observation may occur before transit. Entry is sensed once as a sweep observation even if the last transit step exhausted the budget. A hit on the last required cell completes the region before termination. The policy is consulted only at decision boundaries, not after every miss.

| Termination | Meaning |
| --- | --- |
| `detected` | Sensor found the target |
| `budget_exhausted` | Budget is zero or next required move cannot be afforded |
| `impossible_observation` | A miss has zero likelihood under current belief; last consistent posterior retained |
| `no_progress` | Repeated one-cell sweep at the same already-sensed occupancy would cost no distance |
| `route_failure` | Transit/sweep route fails or actual coverage is incomplete |

Invalid API inputs and invalid policy decisions generally raise exceptions rather than producing a termination result. Final snapshots are saved if belief logging is enabled.

## Minimal direct episode

```python
import numpy as np
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.simulation.simulator import Simulator
from adaptive_uav_sar.search_strategies.adaptive_greedy import AdaptiveGreedyStrategy

prior = np.full((4, 4), 1 / 16)
config = SimulationConfig(regions_per_axis=2, search_budget=20)
result = Simulator(config, DetectionModel(0.8), AdaptiveGreedyStrategy()).run(prior, (0, 0))
print(result.summary())
```

Unlike `run_trial`, this API accepts an explicit target and does not generate corruption. Use it for controlled debugging.
