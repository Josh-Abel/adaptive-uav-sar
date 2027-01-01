# 05 - Sensing and belief updating

[Documentation home](README.md)

## What a sensor observation means

The sensor observes one cell at a time. If that cell contains the hidden target, detection succeeds with probability `P_D` (default .8); otherwise the sensor always misses. There are no false positives. Actual observations are recorded by `observation.py` as immutable events. The belief update receives the sensor's configured P_D, not the privileged location-dependent probability of that event.

## Bayesian update after a miss

Suppose the current probability of the observed cell c is b(c). The likelihood of a miss is `1 - P_D` at c and 1 everywhere else. The normalization constant is `Z = 1 - P_D * b(c)`.

- Observed cell: `b_new(c) = b(c) * (1 - P_D) / Z`.
- All other cells: `b_new(x) = b(x) / Z`.

Example: a two-cell map `[0.6, 0.4]` with a miss in the first cell and P_D=.8 becomes unnormalized `[0.12, 0.4]`. Dividing by .52 gives approximately `[0.230769, 0.769231]`. The second cell's relative probability increases without being observed directly.

## Lazy normalization

`BeliefMap` in `simulation/detection_model.py` avoids normalizing the entire map after every observation. It stores weights `w`, total mass `S`, and cached regional sums `W`.

```text
old = w[c]
w[c] = old * (1 - P_D)
removed = old - w[c]
S = S - removed
W(region_of_c) = W(region_of_c) - removed
```

Cell and regional probabilities are their weights divided by S. Ordinary updates and single-cell probability reads cost O(1); reading all R regional masses costs O(R). Full normalization costs O(N) for N cells. Reconciliation defaults to every 4096 updates, also on fragile subtraction; tiny total weights may be rescaled (default threshold 1e-100). These safeguards mean not every update is constant-time. An impossible miss raises `ImpossibleObservationError` without replacing the preceding consistent posterior.

```python
import numpy as np
from adaptive_uav_sar.simulation.detection_model import BeliefMap, explicit_update
prior = np.array([[.6, .4]])
belief = BeliefMap(prior, region_ids=np.array([[0, 1]]))
belief.update_failure((0, 0), .8)
print(belief.normalized_map(), belief.region_probabilities())
np.testing.assert_allclose(belief.normalized_map(), explicit_update(prior, (0, 0), .8))
```

`observe_and_update` in `belief_map_updating/belief_integration.py` performs one sensor attempt, then an eligible miss update and any due interval snapshot. Updates require an adaptive policy, target-valid cell and permitted phase. Do not call `observe` immediately before this wrapper; that would sample twice. Fixed and conventional policies still sense. A hit stops the episode; it does not collapse the operational belief to a point mass. A physically recorded impossible miss is retained even though no successful update is made.

## Probability support

Negative observations cannot turn a mathematically zero prior weight into positive mass. `apply_probability_floor` assigns total epsilon to valid zero cells, dividing equally and scaling existing positive mass by `1-epsilon`. If no valid zero cells exist, it does nothing. Invalid cells remain zero. Floor is applied once at state initialization for S5/S7 in the runner.

The separate cutoff utility removes strictly positive probabilities below tau and distributes that mass equally among surviving positive cells. `preprocess_prior` defaults to cutoff then floor, with both disabled by default. Cutoff is not currently a CLI runner option.

```python
import numpy as np
from adaptive_uav_sar.simulation.probability_support import preprocess_prior
prior = np.array([[.01, .09], [.30, .60]])
print(preprocess_prior(prior, tau=.10, epsilon=.01))
```

## Two independent kinds of belief logging

| Type | Content | Timing |
|---|---|---|
| `belief_history` | Full normalized arrays plus progress | Initial, after enabled sweeps/intervals, final |
| `belief_checkpoints` | Scalar target probability, regional mass/rank, progress and optional entropy | Initial after flooring, completed sweeps, final |

`BeliefCheckpoint` is frozen. It stores `reason`, `observation_count`, `completed_sweeps`, `total_distance`, `bayesian_update_count`, `target_cell_probability`, `target_region_probability`, `target_region_rank`, and `entropy_bits`. Separate initial, sweep and final records are retained even when distances coincide. Compact logging does not add interval checkpoints.

Regional rank is `1 + number of regions with strictly higher mass`. Ties get the same minimum rank, e.g. 1, 2, 2, 4. All regions, including inaccessible and zero-mass regions, participate. This is a diagnostic ranking, not the policy's tie-breaking order.

Entropy is Shannon entropy in bits: `-sum(p * log2(p))` over positive probabilities. It requires O(N) posterior processing, so it is off by default. Without entropy, compact diagnostics read cached masses and the target cell without materializing another full map. With checkpoints disabled, no entropy checkpoints are calculated. A 100 by 100 float64 snapshot holds 80,000 bytes of array data alone; compact records avoid this per-snapshot array allocation.

```python
from adaptive_uav_sar.simulation.config import SimulationConfig
config = SimulationConfig(regions_per_axis=5, snapshot_after_sweep=False,
                          belief_snapshot_interval=None, log_belief_checkpoints=True,
                          log_belief_entropy=False)
```

S6's uniform belief is an implementation placeholder, not information used in decisions. Its recorded belief measurements are marked non-operational by the runner and should be excluded from belief-learning analyses.

## Earlier regional experiment

`belief_map_updating/bayesian_updating.py` is a standalone exploratory experiment with region-level negative observations, greedy/manual/sequential schedules and CSV/GIF output. It has no physical UAV trajectory, sampled hits or distance budget. Its tuple region IDs differ from the main engine's integer IDs.

```bash
python -m adaptive_uav_sar.belief_map_updating.bayesian_updating
```

Check its `main()` settings before running; it can open a plot and save results. The current closed-loop engine uses `BeliefMap` and `observe_and_update`, not this older region-level script.

## Two probabilities in exact evaluation

The planner uses the assumed detection likelihood to update after a miss. The evaluator uses the true likelihood to assign probability to first hits along the resulting route. Both were 0.8 in Phase 2. Setting the planner likelihood to zero to force a failed search would also remove the negative evidence that changes later choices. The [exact evaluator](18-exact-evaluation.md) suppresses hits separately.
