# 07 - Scenarios, corruption and environment masks

[Documentation home](README.md)

A scenario describes shared maps and physical conditions before choosing a target. A trial uses that scenario to compare strategies. This separation lets us reuse expensive preparation across repeated targets or sensor seeds.

## Prepare maps once

The default runner uses `gaussian_mixture_heatmap` from `heatmap_corruption/spatial_displacement.py`: two fixed Gaussian hotspots, cutoff below .012, then normalization. Alternatively load a custom `.npy` array. `prepare_scenario` normalizes truth on target-valid cells, resolves start and effective traversability, computes reachability, corrupts truth, masks and renormalizes the corruption, prepares a uniform prior, and saves target-independent diagnostics. No target is sampled and no simulation is run during preparation.

`PreparedScenario` owns read-only arrays for truth, corrupted prior (before floor), uniform prior, target-valid, UAV-traversable and reachable masks. Metadata is returned as a deep copy. The resolved starting position and obstacle policy must remain compatible across reuse; other episode settings such as sensor seed, budget, logging and valid region counts may change. The simulator still computes its own routing reachability; preparation avoids repeating the runner-side work.

```python
from adaptive_uav_sar.scenario_preparation import prepare_scenario
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.heatmap_corruption.spatial_displacement import gaussian_mixture_heatmap

config = SimulationConfig(regions_per_axis=4, search_budget=1500)
scenario = prepare_scenario(gaussian_mixture_heatmap(40), config,
                            corruption='spatial_displacement', alpha=.5,
                            mode='wrap', corruption_seed=43)
print(scenario.ground_truth.shape, scenario.metadata['whole_map_tv'])
```

See [runner](08-runner.md) for execution using this object. `run_trial` is still a convenient wrapper when reuse is unnecessary.

## Corruption families

All three functions return a corrupted map and diagnostic metadata. Alpha describes a family-specific severity; equal alpha does not imply equal map error.

### Spatial displacement

Alpha in [0, 1] requests a fraction of maximum feasible displacement distance. A seeded integer shift is selected near that distance, so achieved alpha may differ.

| Mode | Behavior |
|---|---|
| `wrap` (default) | Periodic translation preserves mass |
| `crop` | Zero-filled translation discards out-of-grid mass; runner renormalizes |
| `support` | Restricts shift to keep all positive support inside the grid |

Wrap/crop use half-grid displacement limits; support uses the positive-support bounding box. Full positive support can prevent nonzero support-mode shifts. Metadata contains shift, achieved severity and mass loss.

```python
from adaptive_uav_sar.heatmap_corruption.spatial_displacement import (
    gaussian_mixture_heatmap, spatial_displacement, display_heatmaps,
)
truth = gaussian_mixture_heatmap(40)
corrupted, info = spatial_displacement(truth, .5, mode='crop', seed=43)
print(info)
display_heatmaps(truth, corrupted, info)
```

### Incorrect confidence

Alpha in [-1, 1]. Positive alpha sharpens the map; negative alpha flattens it. For interior alpha, positive probabilities are power-scaled with exponent `(1+alpha)/(1-alpha)` and renormalized. At +1 only exact global maxima retain mass. At -1 the map is uniform over positive support, or over an explicit valid mask when provided. A negative alpha with an explicit valid mask can introduce positive mass into originally zero valid cells through a uniform blend. Extreme powers can underflow numerically. This family is deterministic and has no selectable mode.

```bash
python -m adaptive_uav_sar.run_simulation --corruption incorrect_confidence --alpha -0.5
```

Add `--confidence-include-zero-cells` to pass the target-valid mask to this function.

### Incorrect relative weighting

Alpha in [0, 1]. Partition the map using m regions per axis, choose the k largest positive-mass regions (seeded tie-breaking), and interpolate their relative weights toward a selected endpoint. Total selected mass and within-region conditional probabilities are preserved unless a region receives zero mass. The modes are `max_tv` (default), `flip`, `random_extreme`, `random_weights`. The weighting partition is independent of the search partition; its integer edges may differ for non-divisible maps. At least k positive-mass regions are required.

```bash
python -m adaptive_uav_sar.run_simulation --corruption incorrect_relative_weighting \
  --alpha 0.5 --weighting-m 4 --weighting-k 2 --mode max_tv
```

## Target selection and masks

By default the runner samples a target from normalized truth using `target_seed`, never from the corrupted map. Use `--target-position ROW COL` or `target_position=(row, col)` to override sampling; metadata records `target_selection_mode='explicit'` and null `target_seed`. Any in-bounds target-valid cell is permitted, including zero truth mass and unreachable cells. The research-specific selector in [experiment preparation](12-experiment-preparation.md) applies stricter eligibility separately: valid, reachable, positive reference mass, and not the starting cell.

| Mask | Meaning |
|---|---|
| Target valid | A target may exist in these cells |
| UAV traversable | The UAV may occupy these cells |
| Reachable | The UAV can reach these cells from its start |

Masks default to all True. If invalid cells are configured as obstacles, effective flight traversability is intersected with target validity. Reachability does not remove target-valid mass from belief. A blocked start is rejected. If corruption leaves no positive mass on valid cells, preparation raises an error rather than inventing a replacement prior.

Create input arrays:

```python
import numpy as np
from pathlib import Path
from adaptive_uav_sar.heatmap_corruption.spatial_displacement import gaussian_mixture_heatmap
p = Path('scenario_inputs')
p.mkdir(exist_ok=True)
truth = gaussian_mixture_heatmap(40)
valid = np.ones(truth.shape, dtype=bool)
valid[:5, :5] = False
fly = np.ones(truth.shape, dtype=bool)
fly[:30, 10] = False
np.save(p / 'truth.npy', truth)
np.save(p / 'target_valid.npy', valid)
np.save(p / 'uav_traversable.npy', fly)
```

```bash
python -m adaptive_uav_sar.run_simulation --truth-npy scenario_inputs/truth.npy \
  --target-valid-mask-npy scenario_inputs/target_valid.npy \
  --uav-traversable-mask-npy scenario_inputs/uav_traversable.npy \
  --regions 4 --strategies S2 S3 --output-dir results/masked_trial
```

## Measuring map error

Total variation is `0.5 * sum(abs(p-q))` for normalized maps. Preparation records `pre_mask_tv` and `whole_map_tv` (after masking and renormalization, before flooring). It also records masked mass, unreachable truth/corrupted mass, mask counts and pre-floor zero support. Per-trial metadata adds the target coordinate, reachability and pre-floor target probability. Do not confuse pre-floor corruption diagnostics with the operational floored prior. The expanded information metrics and deterministic target scenarios are now implemented in the research preparation layer. See [experiment preparation](12-experiment-preparation.md) and [experiment manifest](13-experiment-manifest.md).

The standalone corruption modules may use SAREnv datasets in their demonstrations. The synthetic runner does not require those datasets.
