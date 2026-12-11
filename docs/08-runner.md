# 08 - Experiment runner

[Documentation home](README.md)

The runner compares independent strategy episodes with shared truth, target, corruption, masks, sensor parameters and initial sensor seed. A trial is one such comparison. Reusing a `PreparedScenario` avoids repeating map preparation. Step 6.9 adds deterministic content-based experiment and episode identities in a separate planning layer; the batch execution runner now consumes verified manifests through `run_experiments.py`. This page covers the single-trial interface; see [batch execution](14-batch-execution.md) for the study-wide workflow.

## Command-line reference

```bash
python -m adaptive_uav_sar.run_simulation --help
```

| Option | Default | Meaning |
|---|---|---|
| `--size` | 100 | Synthetic square grid size |
| `--truth-npy` | None | Load a custom truth array instead |
| `--target-valid-mask-npy` | None | Boolean target-validity mask |
| `--uav-traversable-mask-npy` | None | Boolean flight mask |
| `--invalid-cells-as-obstacles` | Off | Intersect flight and target masks |
| `--strategies` | S1 S2 S3 | Distinct IDs from S1 through S7 |
| `--corruption` | spatial_displacement | Also incorrect_confidence or incorrect_relative_weighting |
| `--alpha` | .5 | Family-specific requested severity |
| `--mode` | Family default | wrap or max_tv by default; not allowed for confidence |
| `--weighting-m` | 4 | Weighting partition per axis |
| `--weighting-k` | 2 | Number of selected positive-mass weighting regions |
| `--confidence-include-zero-cells` | Off | Pass valid mask to confidence transform |
| `--regions` | 5 | Search regions per axis |
| `--budget` | 20000 | Travel budget, cell units |
| `--pd` | .8 | Detection probability at target cell |
| `--target-seed` | 42 | Seed for sampling target |
| `--target-position ROW COL` | None | Explicit zero-based target; overrides sampling |
| `--corruption-seed` | 43 | Seed for corruption |
| `--sensor-seed` | 44 | Initial sensor RNG seed per episode |
| `--floor-epsilon` | .01 | Total floor mass for S5/S7 |
| `--no-transit-sensing` | Off | Disable transit sensing and updates |
| `--no-transit-updates` | Off | Keep transit sensing; disable its Bayesian updates |
| `--no-sweep-snapshots` | Off | Disable full snapshots at sweeps |
| `--snapshot-interval` | None | Full snapshot every k observations |
| `--no-belief-checkpoints` | Off | Disable compact belief diagnostics |
| `--log-belief-entropy` | Off | Compute entropy at compact checkpoints |
| `--export-histories` | Off | Export both compact history CSV files |
| `--output-dir` | None | New directory for saved files |
| `--plots` | None | overview, belief-evolution, diagnostics, comparison, animation, all |
| `--animation-frames` | 500 | Maximum frames (at least 2) |
| `--animation-fps` | 20 | Positive playback frames per second |
| `--animation-format` | gif | gif or mp4 (FFmpeg needed for mp4) |

`--export-histories` and `--plots` require `--output-dir`. Combining `--no-belief-checkpoints` with `--log-belief-entropy` is invalid. No CLI start-position option exists; set it through `SimulationConfig`. The runner requires `config.probability_floor=0`, because it configures the floor per strategy.

## Python API: a single matched trial

```python
from pathlib import Path
from adaptive_uav_sar.run_simulation import run_trial, save_trial, save_trial_plots
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.heatmap_corruption.spatial_displacement import gaussian_mixture_heatmap

config = SimulationConfig(regions_per_axis=4, search_budget=1500, random_seed=44,
                          belief_snapshot_interval=100)
trial = run_trial(gaussian_mixture_heatmap(40), config, DetectionModel(.8),
                  strategies=('S2', 'S3'), alpha=.5,
                  target_position=(30, 30), corruption_seed=43)
for result in trial.results:
    print(result.strategy_name, result.success, result.distance_to_detection)
out = Path('results/python_trial')
save_trial(trial, out, export_histories=True)
save_trial_plots(trial, out, plots=('overview', 'comparison'))
```

Omit `target_position` and supply `target_seed` to sample from truth instead. `TrialResult` contains the reference and common corrupted maps, trial metadata and the tuple of completed episode results.

## Python API: reuse scenario preparation

This example prepares the maps once, then runs three sensor seeds with the same target. It is a small repeated-trial example, not the manifest-driven batch execution framework.

```python
from dataclasses import replace
from pathlib import Path
from adaptive_uav_sar.scenario_preparation import prepare_scenario
from adaptive_uav_sar.run_simulation import run_prepared_trial, save_trial
from adaptive_uav_sar.simulation.config import SimulationConfig
from adaptive_uav_sar.simulation.detection_model import DetectionModel
from adaptive_uav_sar.heatmap_corruption.spatial_displacement import gaussian_mixture_heatmap

config = SimulationConfig(regions_per_axis=4, search_budget=1500,
                          snapshot_after_sweep=False,
                          log_belief_checkpoints=True)
scenario = prepare_scenario(gaussian_mixture_heatmap(40), config, alpha=.5,
                            corruption_seed=43)
sensor = DetectionModel(.8)
for seed in (1000, 1001, 1002):
    trial = run_prepared_trial(scenario, replace(config, random_seed=seed), sensor,
                               strategies=('S2', 'S3', 'S6'),
                               target_position=(30, 30))
    save_trial(trial, Path(f'results/reuse_{seed}'), export_histories=True)
```

Each iteration creates new episode state and policy instances. Scenario maps remain immutable. The resolved start and obstacle policy must match the prepared scenario. For repeated runs, change output directory names to avoid collisions.

## Saved files

```text
results/python_trial/
    summary.csv
    metadata.json
    scenario_maps.npz
    belief_diagnostics.csv     # if export_histories=True
    region_history.csv         # if export_histories=True
    plots/                     # if plots requested
        S2_overview.png
        S3_overview.png
        strategy_comparison.png
        strategy_metrics.png
```

`summary_rows(trial)` attaches policy information and shared scenario identifiers to each episode summary. Metadata includes seeds, explicit or sampled target mode, configuration, corruption diagnostics and strategy information. The CSV summaries include recovery metrics. JSON encodes nonfinite diagnostics as strings rather than invalid JSON numbers. Missing values in CSV are empty fields, not zero. The NPZ contains `ground_truth`, `corrupted_prior`, `target_valid_mask` and effective `uav_traversable_mask`. It does not contain strategy-specific floored maps.

`experiment_exports.py` streams existing dataclass records into both history CSVs. Headers are stable and retained even for empty histories. Every row contains `strategy_name` and `belief_is_operational`, so strategy name identifies the episode within one trial. These single-trial exports do not attach the global episode IDs from the research manifest. There is no additional simulation, posterior replay or materialization for history export. `save_trial` requires a new directory, and history writing refuses to overwrite existing CSVs. Exports are not a transactional batch/resume mechanism.

```python
import numpy as np
with np.load('results/python_trial/scenario_maps.npz') as maps:
    print(maps.files)
    print(maps['ground_truth'].shape)
```

Complete trajectories, observation logs and full snapshot arrays are not serialized by `save_trial`. Retain the live result if later plots need them. Requested plots are generated from existing results, not rerun episodes. `save_trial_plots` requires a new `plots/` subdirectory and closes figures it creates.

## Reproducibility

Keep maps, masks, target, configuration, seeds and code version fixed. Matched sensor seeds align random draws at the target, but strategies may observe the target at different distances or different numbers of times. Changing corruption or target selection should be deliberate. Preserve the reference and corrupted maps and metadata along with results.

## How the trial runner connects to the research plan

`resolve_episode_inputs(scenario, config, name, floor_epsilon)` returns the prior array, episode-specific configuration and a fresh concrete policy for the requested strategy. It is shared by `run_prepared_trial()` and the episode-identity planner. The floor remains part of initialization in `SimulationState`; the resolver does not apply it to the array. This is how the planner fingerprints the same inputs the real runner uses.

The [manifest guide](13-experiment-manifest.md) explains how analysis requests are mapped to canonical physical episodes. Planning uses representative `run_prepared_trial()` calls to verify reuse, but does not execute the full pilot. The batch runner consumes the validated canonical plan and retains `manifest.csv` for request-specific metadata and analysis joins. `EpisodeExecutor` calls `run_prepared_trial()` with one strategy, explicit target, canonical floor and sensor seed. Do not interpret the example trials or plan counts as research findings.

[Results and CSV schemas](09-results.md) | [API reference](11-api-reference.md)
