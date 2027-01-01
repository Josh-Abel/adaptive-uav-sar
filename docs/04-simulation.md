# 04 - Simulation engine

[Documentation home](README.md)

The engine runs one episode. It accepts a normalized prior and explicit target, and returns a finished result. It does not create corruptions or select experimental targets.

## Configuration

`simulation/config.py` defines the frozen `SimulationConfig`.

| Setting | Python default | Meaning |
|---|---|---|
| `search_budget` | 20000.0 | Travel budget in cell units |
| `start_position` | None | Center cell unless explicitly set |
| `regions_per_axis` | 10 | Number of regions along each axis |
| `sweep_pattern` | lawnmower | Supported local coverage pattern |
| `detect_during_transit` | True | Sense along transit |
| `update_belief_during_transit` | True | Allow eligible transit updates |
| `invalid_cells_as_obstacles` | False | Intersect flight mask with target-valid mask |
| `probability_floor` | 0.0 | Total mass assigned to zero support at initialization |
| `random_seed` | 42 | Sensor RNG seed |
| `belief_snapshot_interval` | None | Full snapshot every k observations, if set |
| `snapshot_after_sweep` | True | Full map after every completed sweep |
| `log_belief_checkpoints` | True | Compact initial/sweep/final records |
| `log_belief_entropy` | False | Calculate Shannon entropy at compact checkpoints |

The CLI uses five regions per axis and sensor seed 44 by default. Transit updating requires transit sensing. The runner requires the config floor to be zero and sets it separately for S5/S7.

## State

`SimulationState` is created anew for each episode. Coordinates are zero-based `(row, column)` pairs. State validates a finite nonnegative normalized 2D prior and independent Boolean masks. The actual target must be target-valid, but may be unreachable or have zero prior mass. The UAV start must be traversable. The initial prior and masks are copied, the optional floor is applied once, and cached region probabilities are initialized.

| Member | Purpose |
|---|---|
| `position`, `distance_traveled`, `remaining_budget` | Current physical state and budget |
| `current_region` | Active selected region or None |
| `regions_started`, `regions_completed` | Ordered selection and completion IDs |
| `movements`, `observations` | Actual physical events |
| `belief_map`, `current_belief` | Lazy posterior and materialized normalized copy |
| `belief_history`, `belief_checkpoints` | Full snapshots and independent compact records |
| `region_history` | Completed/interrupted region visit records |

Do not pass state to a search policy. The policy receives only a restricted `StrategyView`.

## Regions and local sweeps

`partition_regions` divides a map into m by m regions with row-major IDs and half-open NumPy-style bounds. The first regions on each axis receive remainder cells, so sizes can differ by one. Probability mass is a sum over the region, not a mean.

```python
from adaptive_uav_sar.simulation.region_sweep import partition_regions, generate_sweep_path
regions = partition_regions((5, 7), 2)
print(regions[0].shape)  # (3, 4)
print(generate_sweep_path(regions[0]))
```

The open-grid lawnmower alternates direction each row. It starts at the top-left entry, senses there, then takes unit-cost axial steps. Sensing the entry does not require an extra movement.

## Transit and obstacles

Open-grid transit follows a continuous Euclidean straight line with discretized observation cells. The ceiling rule chooses the upper indexed cell when possible, falling back at the boundary. Recorded costs are portions of the continuous line length, not the length of a snapped staircase. The path excludes the start and includes the destination.

When obstacles exist, `pathfinding.py` uses BFS reachability and deterministic A*. Axial movement costs 1, diagonal movement costs sqrt(2), and diagonal corner cutting is prohibited. The octile heuristic matches this movement model. A* returns an empty path for an identical start/end or None for no route.

```python
import numpy as np
from adaptive_uav_sar.simulation.pathfinding import astar_path, reachable_cells
mask = np.ones((5, 7), dtype=bool)
mask[:4, 3] = False
steps = astar_path((1, 1), (1, 5), mask)
print([step.end for step in steps])
print(reachable_cells((1, 1), mask).sum())
```

The simulator computes accessible regions from the reachable component. If a nominal entry is blocked or disconnected, it uses the first reachable lawnmower cell. A* may detour outside a region during its sweep. All actual travel consumes budget; incidental observations within the region count toward coverage. Observations of target-invalid but traversable cells count toward physical coverage, not target-valid coverage metrics. A sweep completes only when all required reachable cells have been observed.

`execute_step` refuses unaffordable steps rather than moving partially. Movement execution never samples the sensor itself.

## Lifecycle and region visits

The simulator resets the policy, obtains the next accessible region and calls `state.start_region`. This records the zero-based selection index, current distance and cached regional mass. Transit may stop early. After reaching the planned sweep entry, `state.record_region_entry()` records arrival before sensing. `complete_region()` finalizes a fully observed sweep. `record_final_belief()` finalizes an interrupted visit as well as any required final belief logging.

A visit's entry distance is None if planned entry was not reached. Incidental physical entry into a region is a different event, derived from actual movement and initial occupancy. For example, a UAV may traverse the target region without selecting it.

Initial occupancy may be sensed before transit. A shared transit/sweep entry is sensed once, even if arrival uses the remaining budget. A hit on the final required cell can complete a sweep. The no-progress guard prevents repeated free sensing at the same already-observed one-cell occupancy; a rejected selection is not a started visit.

| Termination | Meaning |
|---|---|
| `detected` | Sensor found the target |
| `budget_exhausted` | Zero remaining budget or unaffordable next movement |
| `impossible_observation` | Miss has zero likelihood; previous consistent posterior retained |
| `no_progress` | Repeated free sensing would prevent progress |
| `route_failure` | Route planning/execution or required coverage failed |

Invalid inputs and invalid policy selections generally raise exceptions rather than producing a simulated termination. [Results](09-results.md) distinguishes termination reasons from research failure classes.

## Run the engine directly

```python
import numpy as np
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.simulation.simulator import Simulator
from adaptive_uav_sar.search_strategies.adaptive_greedy import AdaptiveGreedyStrategy

prior = np.full((4, 4), 1 / 16)
config = SimulationConfig(regions_per_axis=2, search_budget=20)
result = Simulator(config, DetectionModel(.8), AdaptiveGreedyStrategy()).run(prior, (0, 0))
print(result.summary())
for visit in result.region_history:
    print(visit)
```

Use this for debugging a single policy. For matched experimental conditions, use the [runner](08-runner.md).

## Reconstructing a route for exact evaluation

The [Phase 2 trajectory builder](../adaptive_uav_sar/exact_evaluation/trajectory.py) runs the simulator with successful detection suppressed. It preserves normal movement, transit observations, sweep boundaries and eligible negative updates. An ordinary run ends at its first hit and must match the corresponding route prefix through that event. See the [checks and limits](18-exact-evaluation.md).
