# 09 - Results, recovery metrics and visualization

[Documentation home](README.md)

The frozen `SimulationResult` is a record of one completed episode. It contains actual movements, observations, region selections/completions, read-only initial maps and requested belief histories. It is analysis-only data. It must not be passed to a policy.

## Start with the outcome

| Metric | Meaning |
|---|---|
| `success`, `termination_reason` | Detection outcome and exact reason for stopping |
| `failure_class` | Mutually exclusive research classification (including success) |
| `distance_traveled` | Actual cumulative transit and sweep cost |
| `distance_to_detection` | Terminal distance on success; None otherwise |
| `remaining_budget` | Unspent distance budget |
| `transit_distance`, `sweep_distance` | Costs by movement phase |
| `observation_count` | Actual sensor attempts, including revisits |
| `bayesian_update_count` | Successful eligible negative update calls |
| `completed_sweeps` | Completed sweeps, including revisits |
| `interrupted_region` | Active region at termination or None |
| `region_revisits`, `immediate_revisits` | Repeated selections, or consecutive equal selections |
| `unique_regions_completed` | Distinct completed regions |
| `unique_valid_cells_observed` | Distinct observed target-valid cells |
| `coverage_fraction` | Observed valid cells / all target-valid cells, including unreachable cells in denominator |
| `initial_zero_support_count` | Valid zero cells in operational prior after floor |

A failed episode has no detection distance. Its travel distance can be less than the budget. Zero detection distance is possible on success at the start. Coverage counts actual observations, not just movement.

## Understand recovery

| Metric | Meaning |
|---|---|
| `target_region_id` | Canonical region containing the hidden target |
| `first_target_region_selection_distance` | Distance when policy first selected that region |
| `first_target_region_entry_distance` | Distance when UAV first physically occupied a cell in the target region, including initial occupancy or transit/detours |
| `first_target_cell_observation_distance` | Distance of first sensor attempt at target cell |
| `target_cell_observation_count` | Every actual attempt at target cell, including hit |
| `target_region_selection_count` | Accepted selections of target region |
| `initial_target_probability`, `final_target_probability` | Operational cell probability at target, after floor and at termination |
| `initial_target_region_probability`, `final_target_region_probability` | Regional mass from initial/final compact checkpoints |
| `initial_target_region_rank`, `final_target_region_rank` | Mass-only rank at those checkpoints |

The last four metrics are None when compact checkpoints are disabled. Cell probability summaries remain available without full snapshots. Missing events have None distances; counts are zero if no events occurred. A physical entry need not follow a selection. For instance, the drone may fly through the target region while traveling somewhere else. An observation is different from movement, particularly when transit sensing is disabled.

## Classify the result

```mermaid
flowchart TD
    A[Terminated episode] --> B{Detected?}
    B -->|Yes| S[success]
    B -->|No| C{Route failure, impossible observation, or no progress?}
    C -->|Yes| AB[abnormal_termination]
    C -->|No| D{Ever physically in target region?}
    D -->|No| R[region_coverage_failure]
    D -->|Yes| E{Ever observed target cell?}
    E -->|No| F[cell_coverage_failure]
    E -->|Yes| G[sensor_failure]
```

These are descriptive classifications, not proof of a causal explanation. For example, an unreachable target can produce a coverage failure. A sensor failure means the target cell was observed without successful detection, not that hardware malfunctioned. Abnormal termination takes precedence over ordinary failures. Execution exceptions are not simulated failure classes.

## Read the compact history files

`belief_diagnostics.csv` contains one row per compact checkpoint, in episode and checkpoint order. Its columns are:

```text
strategy_name, belief_is_operational, reason, observation_count,
completed_sweeps, total_distance, bayesian_update_count, target_cell_probability,
target_region_probability, target_region_rank, entropy_bits
```

Reasons are initial, sweep and final. Entropy is optional. Rank 1 is highest mass; ties share their minimum rank. A final checkpoint can coincide with a sweep. Both remain in the output.

`region_history.csv` contains one row per accepted visit, including repeated and interrupted visits:

```text
strategy_name, belief_is_operational, selection_index, region_id,
selection_distance, entry_distance, end_distance, completed, probability_at_selection
```

Indices start at zero for each episode. Entry means arrival at the planned sweep entry, not the first incidental physical entry. A visit interrupted before arrival has an empty entry field. Selection probability is the cached regional mass at the moment of selection, before transit. `completed=False` can also occur on successful detection during a partial sweep.

S6 retains numerical placeholder belief data, but `belief_is_operational=False` identifies it. Exclude it from belief recovery and entropy comparisons; retain its valid physical outcomes.

Example: inspect the compact CSVs with the standard library (after running the compact example in the quickstart):

```python
import csv
from pathlib import Path
p = Path('results/first_compact_trial')
with (p / 'summary.csv').open(newline='') as f:
    for row in csv.DictReader(f):
        print(row['strategy_name'], row['failure_class'], row['distance_to_detection'])
with (p / 'belief_diagnostics.csv').open(newline='') as f:
    for row in csv.DictReader(f):
        if row['strategy_name'] == 'S3':
            print(row['reason'], row['total_distance'], row['target_region_rank'])
```

CSV values are read as strings by `DictReader`; convert numerical fields as needed and handle empty values explicitly. Do not convert missing distances to zero.

## Visualization functions

`plots/plot_simulation.py` reads existing results without replaying updates.

| Function | What it shows |
|---|---|
| `plot_simulation` | Ground truth, initial/final belief, path, observations, completed sweeps |
| `plot_belief_evolution` | Selected full belief snapshots |
| `plot_search_diagnostics` | Coverage, belief and region selection diagnostics |
| `plot_trial_comparison` | Matched maps and separate metrics figure |
| `animate_simulation` | Distance-sampled replay with latest saved belief snapshot |

Orange dashed transit and blue solid sweep paths have direction arrows. S1/E1 mark sweep start/end (not strategy IDs in this context); an asterisk marks interrupted sweeps. The target marker can be hidden. Obstacle and unreachable-cell overlays help distinguish restrictions. Hiding the target marker does not hide an explicitly supplied ground truth distribution.

### Choose logging for your task

Full snapshots are saved at initialization, enabled sweep/interval checkpoints and termination. `belief_snapshot_interval=k` adds an observation-based snapshot. Disable both snapshot triggers for compact experiments. Plots use saved full maps, not compact records to reconstruct a posterior. Without full snapshots, the available initial map can still be used, but belief evolution is limited. Animation holds the latest saved map until another is available.

```bash
MPLBACKEND=Agg python -m adaptive_uav_sar.run_simulation --size 40 --regions 4 \
  --strategies S2 S3 --budget 1500 --snapshot-interval 100 \
  --output-dir results/visual_trial --plots all --animation-frames 60 --animation-fps 10
```

For the standalone visualization demo:

```bash
python -m adaptive_uav_sar.plots.plot_simulation --belief-evolution --diagnostics --comparison
```

The demo runs S2/S3 first. Use `--no-show --output-dir results/plot_demo` for noninteractive export; choose a fresh path to avoid overwriting demo files.

After the single Python trial in [runner](08-runner.md), use:

```python
from adaptive_uav_sar.plots.plot_simulation import (
    plot_simulation, plot_belief_evolution, plot_search_diagnostics,
    plot_trial_comparison, animate_simulation,
)
import matplotlib.pyplot as plt
r = trial.results[0]
fig = plot_simulation(r, ground_truth=trial.ground_truth, show_unreachable=True, show=False)
fig2 = plot_belief_evolution(r, max_snapshots=6, show=False)
fig3 = plot_search_diagnostics(r, max_regions=4, show=False)
spatial, metrics = plot_trial_comparison(trial, show=False)
ani = animate_simulation(r, fps=10, max_frames=60, save_path='replay.gif', show=False)
plt.close('all')
```

Keep the animation object alive until export finishes. Explicit snapshot indices are zero-based; `sweep_numbers=[0,1]` requests initial/first completed sweep if available. Do not combine both selection options. Comparison requires matched scenario settings, target and masks, while allowing different floors and priors.

## Physical results versus analysis records

The result interfaces above describe one executed episode or a small matched trial. Step 6.9 exports a study plan, not results. `episode_plan.csv` identifies each canonical physical execution; `manifest.csv` contains the requested strategy, corruption, epsilon, target scenario and group for every analysis condition.

The batch runner in Step 6.10 persists the physical outcome under `episode_id`. For analysis, join the manifest's `source_episode_id` to that result. A shared result can serve several requested labels or strategies. Do not copy the canonical trial's scenario metadata over the request's own map diagnostics or label. Preserve the distinction between a legitimate unsuccessful search and an infrastructure error or missing execution.

The completed pilot contains 6,654 physical results for 22,380 analysis requests. Repeated rows after joining are not independent statistical observations. See [experiment manifest](13-experiment-manifest.md) for identity, provenance and reuse rules. The audited batch tables now exist. See [batch results and audit](15-batch-results-and-audit.md) for their exact ownership, join keys and missing-value handling.

[API reference](11-api-reference.md) contains plotting signatures.

## Aggregate controlled results

The controlled dataset contains 66,540 physical episodes and 223,800 reconstructed requests. Use `analysis/analyze_controlled.py` on the audited exports. Group B provides balanced matched strategy comparisons, Group A provides scenario-specific comparisons, and Group C provides matched flooring comparisons. Reused canonical results do not add independent observations.

Failures remain in the cumulative detection denominator and receive the full budget for the derived penalized distance. Never substitute that penalty for actual travel or raw detection distance. Successful-only distance is a secondary metric. Belief recovery, region selection, physical entry, observation and detection are distinct events. Exclude nonoperational belief values and do not extend posterior trajectories past termination. See [statistical analysis](16-statistical-analysis.md) for uncertainty, paired effects, recovery diagnostics and generated plots.

## Exact research outputs

An exact condition is a map, policy and coordinate with the sensor outcomes averaged analytically. A historical episode is one sampled realization. Avoid pooling these rows. The [Phase 2 output guide](18-exact-evaluation.md) distinguishes opportunity counts from realized attempts, percentage points from fractions and selected-target results from full-grid results.
