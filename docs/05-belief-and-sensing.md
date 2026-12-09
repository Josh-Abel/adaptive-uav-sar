# 05 - Sensing and belief updating

[Documentation home](README.md)

## Detection model

`simulation/detection_model.py` contains `DetectionModel`, `BeliefMap`, and `explicit_update`. The sensor observes one cell at a time, has no false positives, and independently detects with probability P_D only when the UAV occupies the true target cell. A different cell always produces a miss. The default P_D is 0.8, an illustrative setting.

`observation.py` calls the sensor and records an `ObservationEvent` in state. It returns `ObservationResult` containing the sensor's P_D, not the true location-dependent probability recorded privately for evaluation. This distinction prevents hidden target information from leaking into belief updates.

## Bayesian update after a miss

For a normalized belief b and observation at cell c, the likelihood is 1-P_D at c and 1 elsewhere. The normalization constant is Z = 1 - P_D*b(c). The posterior is:

- b_new(c) = b(c)*(1-P_D)/Z
- b_new(x) = b(x)/Z for x != c

For example, starting with `[0.6, 0.4]` and observing the first cell without detection at P_D=0.8 gives weights `[0.12, 0.4]`, total 0.52 and posterior `[0.230769, 0.769231]`. This does not mean the other cell was directly observed; its relative probability increased.

## Lazy normalization

A naive implementation normalizes the whole grid after every miss. `explicit_update` provides that reference implementation. `BeliefMap` instead stores unnormalized weights w, a running sum S and optional cached region sums W(R). Initially S is approximately 1.

```text
old = w[c]
w[c] = old * (1 - P_D)
removed = old - w[c]
S = S - removed
W(region_of_c) = W(region_of_c) - removed
```

A cell probability is w[c]/S; region probability is W(R)/S. Ordinary updates are O(1), full-map materialization and reconciliation are O(N), and reading all cached regional probabilities is O(K) for K regions. Reconciliation occurs by default every 4096 updates, also on fragile subtraction; very small total weights are rescaled (default threshold 1e-100). These safeguards mean not every update is constant-time. Impossible misses raise `ImpossibleObservationError` and preserve the preceding consistent posterior.

```python
import numpy as np
from adaptive_uav_sar.simulation.detection_model import BeliefMap, explicit_update
prior = np.array([[0.6, 0.4]])
belief = BeliefMap(prior, region_ids=np.array([[0, 1]]))
z = belief.update_failure((0, 0), 0.8)
print(z, belief.normalized_map(), belief.region_probabilities())
np.testing.assert_allclose(belief.normalized_map(), explicit_update(prior, (0, 0), 0.8))
```

## Integration and snapshot timing

`belief_map_updating/belief_integration.py` exposes `observe_and_update`. It performs exactly one sensor attempt, updates if the observation is negative, the policy enables updates, the cell is target-valid and the phase permits updating, then records any due interval snapshot. Do not call `observe` separately before this wrapper or the sensor will be sampled twice. Fixed strategies still sense. A hit terminates the mission without collapsing the operational belief to a point mass. An impossible miss remains in the observation log but does not produce a successful update.

## Probability support

`simulation/probability_support.py` masks and normalizes a copy of the prior. Cutoff removes strictly positive probabilities below tau and distributes the removed mass equally among surviving positive cells. Floor assigns a total epsilon to valid zero cells, divided equally, and scales existing positive probabilities by 1-epsilon. Invalid cells remain zero. If no zero cells exist, floor does nothing. Cutoff and floor are off by default in `preprocess_prior`; its default order is cutoff then floor. The simulator only integrates the floor, once at initialization; cutoff is a separate utility, not a runner option.

```python
import numpy as np
from adaptive_uav_sar.simulation.probability_support import preprocess_prior
prior = np.array([[.01, .09], [.30, .60]])
print(preprocess_prior(prior, tau=.10, epsilon=.01))
```

## Earlier regional experiment

`belief_map_updating/bayesian_updating.py` is a separate exploratory script. It applies region-level negative observations, supports greedy/manual/sequential schedules and generates history, CSV, configuration and GIF files. It has no physical UAV motion, sampled hits or distance budget. Its region IDs are tuple coordinates, unlike the integer IDs in the main simulator. Do not use it as the current simulation belief engine.

```bash
python -m adaptive_uav_sar.belief_map_updating.bayesian_updating
```

Configure its `main()` before running; defaults save into its adjacent `results/` folder and open a plot. Its Gaussian helper differs from the runner's fixed two-hotspot map.
