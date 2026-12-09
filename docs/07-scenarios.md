# 07 - Ground truth, corruption and environment masks

[Documentation home](README.md)

## Preparing a scenario

`run_simulation.py` uses `gaussian_mixture_heatmap` from `heatmap_corruption/spatial_displacement.py` by default. This generates two fixed Gaussian hotspots, sets values below .012 to zero, and normalizes the result. The CLI can instead load a custom 2D NumPy `.npy` truth map. The runner masks and normalizes truth, then samples one stationary target from that distribution using `target_seed`. It never samples from the corrupted map.

The corruption family transforms the truth into an inaccurate prior. The runner normalizes this output, removes target-invalid mass and normalizes again. It raises an error if no positive mass survives. Floor is applied later by state for S5/S7 only.

## Spatial displacement (verified implementation)

`spatial_displacement(heatmap, alpha, mode='wrap', seed=None, renormalize=True)` returns a map and metadata. Alpha is in [0,1] and specifies the desired fraction of the maximum feasible displacement distance. The function samples reproducibly among integer shifts closest to the requested distance; achieved alpha can differ because of discretization.

| Mode | Behavior |
| --- | --- |
| `wrap` | Periodic translation; probability values wrap across edges and mass is preserved |
| `crop` | Zero-filled translation, dropping out-of-grid mass; optional renormalization restores original mass |
| `support` | Restricts shifts to keep strictly positive support inside the grid; no wrap or mass loss |

Wrap and crop use half-grid displacement limits; support uses the positive support's bounding box. Full support can make nonzero support displacement impossible. The runner always requests crop renormalization. Metadata includes dx/dy, displacement distance, maximum distance, achieved alpha and mass loss before normalization.

```python
from adaptive_uav_sar.heatmap_corruption.spatial_displacement import (
    gaussian_mixture_heatmap, spatial_displacement, display_heatmaps,
)
truth = gaussian_mixture_heatmap(40)
corrupted, info = spatial_displacement(truth, .5, mode='crop', seed=43)
print(info)
display_heatmaps(truth, corrupted, info)
```

```bash
python -m adaptive_uav_sar.run_simulation --corruption spatial_displacement --mode wrap --alpha 0.5
python -m adaptive_uav_sar.run_simulation --corruption spatial_displacement --mode support --alpha 0.5
```

The standalone spatial module's `main()` defaults to a SAREnv dataset and needs that external dataset or editing to select the synthetic helper. The runner does not need SAREnv data for synthetic trials.

## Other corruption families (runner contract only)

| Family | Purpose | Runner call |
| --- | --- | --- |
| `incorrect_confidence` | Change confidence of a probability map | `incorrect_confidence(truth, alpha, valid_mask=mask)` |
| `incorrect_relative_weighting` | Change relative regional weights | `incorrect_relative_weighting(truth, alpha, m=weighting_m, k=weighting_k, mode=mode or 'max_tv', seed=corruption_seed)` |

Both implementation files were not supplied. Exact formulas, severity ranges, additional supported modes and edge cases must be checked against their source. Confidence accepts no CLI mode; by default the runner passes None for its validity mask, or passes the target-valid mask with `--confidence-include-zero-cells`. Relative weighting uses m=4 and k=2 by default; its partition is separate from the search partition.

## Three distinct concepts

| Concept | Meaning |
| --- | --- |
| Target-valid mask | True where a target is allowed to exist |
| UAV-traversable mask | True where the UAV is physically allowed to fly |
| Reachable mask | True where the UAV can get from its start given routing rules |

Masks default to all True. With `invalid_cells_as_obstacles=True`, the effective traversable mask is intersected with target validity. Otherwise the two inputs are independent. The target may be valid but blocked or disconnected; this is retained as a legitimate failed-search scenario. Unreachable target-valid belief is not discarded. Valid cells with zero initial probability remain distinct from target-invalid cells.

Create a custom map and two masks from the repository root:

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

## Severity measurement

Total variation (TV) is half the sum of absolute differences between two normalized maps. The runner records `pre_mask_tv` before masking corruption output and `whole_map_tv` after masking and renormalization, before flooring. Alpha is the requested family-specific severity, not necessarily TV. Metadata also records removed invalid mass, unreachable truth and corrupted-prior mass, target reachability and pre-floor zero support. Compare achieved severity and not just alpha across corruption families.
