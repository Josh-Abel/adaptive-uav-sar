# 08 - Experiment runner

[Documentation home](README.md)

`adaptive_uav_sar/run_simulation.py` is the main entry point. A trial consists of multiple episodes sharing truth, target, corruption, masks, sensor parameters and initial sensor seed. Each episode starts with fresh state and a fresh policy. It does not run a batch of independent targets or aggregate multiple trials automatically.

## Command reference

```bash
python -m adaptive_uav_sar.run_simulation --help
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--size` | 100 | Synthetic square grid size |
| `--truth-npy` | None | Custom truth array; overrides size |
| `--target-valid-mask-npy` | None | Boolean target-validity array |
| `--uav-traversable-mask-npy` | None | Boolean traversability array |
| `--invalid-cells-as-obstacles` | Off | Intersect target validity with flight mask |
| `--strategies` | S1 S2 S3 | Distinct IDs from S1 S2 S3 S4 S5 S7 |
| `--corruption` | spatial_displacement | Also incorrect_confidence or incorrect_relative_weighting |
| `--alpha` | .5 | Requested corruption severity |
| `--mode` | Family default | wrap for spatial, max_tv for weighting; not accepted for confidence |
| `--weighting-m` | 4 | Weighting partition per axis |
| `--weighting-k` | 2 | Weighting parameter passed to corruption function |
| `--confidence-include-zero-cells` | Off | Pass target-valid mask to confidence function |
| `--regions` | 5 | Search regions per axis |
| `--budget` | 20000 | Travel budget, cell units |
| `--pd` | .8 | Detection probability at target cell |
| `--target-seed` | 42 | Target sampling seed |
| `--corruption-seed` | 43 | Corruption seed |
| `--sensor-seed` | 44 | Episode sensor seed |
| `--floor-epsilon` | .01 | Total floor mass for S5/S7 only |
| `--no-transit-sensing` | Off | Disable sensing and updates in transit |
| `--no-transit-updates` | Off | Keep transit sensing but disable its belief updates |
| `--no-sweep-snapshots` | Off | Disable post-sweep snapshots |
| `--snapshot-interval` | None | Save every k observations |
| `--output-dir` | None | New directory for exports |
| `--plots` | None | overview, belief-evolution, diagnostics, comparison, animation, all |
| `--animation-frames` | 500 | Maximum frames (at least 2) |
| `--animation-fps` | 20 | Positive playback FPS |
| `--animation-format` | gif | gif or mp4 (FFmpeg required) |

`--plots` requires `--output-dir`. With both snapshot triggers disabled, initial/final full belief history is unavailable, though scalar metrics are still recorded. No CLI start-position flag exists; use the Python API. The runner requires `config.probability_floor=0`, because it sets the floor separately for S5/S7.

## Python API

```python
from adaptive_uav_sar.run_simulation import run_trial, save_trial, save_trial_plots
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.heatmap_corruption.spatial_displacement import gaussian_mixture_heatmap
from pathlib import Path

config = SimulationConfig(regions_per_axis=4, search_budget=1500, random_seed=44,
                          belief_snapshot_interval=100)
trial = run_trial(gaussian_mixture_heatmap(40), config, DetectionModel(.8),
                  strategies=('S2', 'S3'), alpha=.5, target_seed=42,
                  corruption_seed=43)
for result in trial.results:
    print(result.strategy_name, result.success, result.distance_to_detection)
out = Path('results/python_trial')
save_trial(trial, out)
save_trial_plots(trial, out, plots=('overview', 'comparison'))
```

`TrialResult` holds ground truth, the common corrupted prior before flooring, metadata and a tuple of `SimulationResult` objects. Metadata includes scenario configuration, seeds, target coordinates, corruption diagnostics and mask/reachability counts. `summary_rows` attaches scenario identifiers to each episode's scalar metrics.

## Saved outputs

```text
results/python_trial/
    summary.csv
    metadata.json
    scenario_maps.npz
    plots/
        S2_overview.png
        S3_overview.png
        strategy_comparison.png
        strategy_metrics.png
```

Other plot types use `<strategy>_belief_evolution.png`, `<strategy>_diagnostics.png` and `<strategy>_animation.gif` (or mp4). The NPZ includes `ground_truth`, `corrupted_prior`, `target_valid_mask`, `uav_traversable_mask` (effective). The JSON converts nonfinite diagnostics to strings rather than invalid JSON values. The CSV stores one scalar summary per episode. Full movement/observation/snapshot histories and strategy-specific floored maps are not serialized by `save_trial`; retain the live result if you need arbitrary later plots. Saving requires a new directory; `save_trial_plots` requires a new `plots/` subdirectory.

```python
import numpy as np
with np.load('results/python_trial/scenario_maps.npz') as maps:
    print(maps.files)
    print(maps['ground_truth'].shape)
```

## Reproducibility

Keep truth inputs, masks, all seeds, config, strategy IDs and code version fixed. Matched sensor seeds align the sequence of random draws at the target, but policies may visit it at different times and numbers of times. For repeated experiments, vary the target seed (and corruption/sensor seeds according to a documented design), use distinct output directories and compare paired outcomes. This is a suggested next workflow, not a built-in batch runner.
