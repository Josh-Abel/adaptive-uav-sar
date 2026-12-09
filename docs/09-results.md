# 09 - Results and visualization

[Documentation home](README.md)

## Interpreting the result object

`simulation/results.py` defines a frozen `SimulationResult` collected after termination. It retains immutable event records and references to read-only maps, plus scalar values even when snapshot logging is off. It is post-episode information and must not be passed to a policy.

| Metric | Meaning |
| --- | --- |
| `success`, `termination_reason` | Detection outcome and reason for stopping |
| `distance_traveled` | Total actual transit and sweep cost |
| `distance_to_detection` | Terminal distance on success; None otherwise |
| `remaining_budget` | Budget minus distance, clamped at zero |
| `transit_distance`, `sweep_distance` | Costs by recorded movement phase |
| `observation_count` | All actual sensor attempts, including misses and revisits |
| `bayesian_update_count` | Number of successful eligible update calls, even if probability is unchanged |
| `completed_sweeps` | All completed regional sweeps, including revisits |
| `interrupted_region` | Active region at termination, or None |
| `region_revisits` | Repeated region selections, including an interrupted selection |
| `immediate_revisits` | Consecutive selections of the same region |
| `unique_regions_completed` | Number of distinct completed regions |
| `unique_valid_cells_observed` | Distinct observed target-valid cells |
| `coverage_fraction` | Unique target-valid cells observed / all target-valid cells, including unreachable ones in denominator |
| `initial_target_probability`, `final_target_probability` | Operational probability at the hidden target, for evaluation only |
| `initial_zero_support_count` | Number of target-valid zero cells after any floor |

Do not treat a failed episode as a zero distance-to-detection. A mission can stop before consuming its entire budget. A hit does not collapse belief to a point mass. Coverage counts observations, not simply cells traveled through.

## Visualization functions

`plots/plot_simulation.py` consumes recorded results. These functions return Matplotlib figures (comparison returns two figures, animation returns a `FuncAnimation`). They do not rerun the search or reconstruct Bayesian updates.

| Function | What it shows |
| --- | --- |
| `plot_simulation` | Ground truth, initial and final belief, trajectory, sensor counts, completed sweeps per region |
| `plot_belief_evolution` | Saved belief snapshots selected by distance, explicit indices or sweep numbers |
| `plot_search_diagnostics` | Coverage vs distance, target and regional mass, selection order, belief difference, budget/detection diagnostics |
| `plot_trial_comparison` | Matched spatial maps and a separate metrics figure |
| `animate_simulation` | Distance-sampled replay of movements and latest available belief snapshot |

In the trajectory panel, orange dashed lines are transit, blue solid lines are sweeps. An arrow marks the middle of nonempty transit and the beginning of nonempty sweep movement. S1/E1 denote the start/end of sweep 1 (not strategy IDs in this context); an asterisk marks an interrupted sweep. Hollow markers indicate start/end and a red cross marks true target when enabled. Blocked, target-invalid and unreachable traversable cells can be distinguished through overlays.

## Snapshot settings

By default, state saves initial, after-sweep and final snapshots. `belief_snapshot_interval=k` adds interval snapshots after every k sensor observations. Both triggers can be disabled. Saved arrays are full maps; frequent snapshots increase memory. Belief evolution uses recorded snapshots only, and animation holds the most recent saved map until the next snapshot. Neither interpolates a posterior. `show_target=False` hides relevant target markers/diagnostics; for overview plots it does not hide a supplied ground truth map.

## Export from CLI

```bash
MPLBACKEND=Agg python -m adaptive_uav_sar.run_simulation --size 40 --regions 4 \
  --strategies S2 S3 --budget 1500 --snapshot-interval 100 \
  --output-dir results/visual_trial --plots all --animation-frames 60 --animation-fps 10
```

For a standalone visualization demonstration:

```bash
python -m adaptive_uav_sar.plots.plot_simulation --belief-evolution --diagnostics --comparison
```

This demonstration runs S2/S3 before plotting. Use `--no-show --output-dir results/plot_demo` to export without opening windows. Unlike the main runner's trial export, the demo permits an existing output directory; choose a fresh one to avoid overwrites.

## Python examples

After creating `trial` as in [runner](08-runner.md):

```python
from adaptive_uav_sar.plots.plot_simulation import (
    plot_simulation, plot_belief_evolution, plot_search_diagnostics,
    plot_trial_comparison, animate_simulation,
)
r = trial.results[0]
fig = plot_simulation(r, ground_truth=trial.ground_truth, show_unreachable=True)
fig = plot_belief_evolution(r, max_snapshots=6)
fig = plot_search_diagnostics(r, max_regions=4)
spatial, metrics = plot_trial_comparison(trial)
ani = animate_simulation(r, fps=10, max_frames=60, save_path='replay.gif', show=False)
```

Explicit snapshot indices are zero-based; `sweep_numbers=[0,1]` requests the initial and first completed sweep snapshots if both exist. Do not supply both selection options. Use `show=False` for exports, and close figures with `matplotlib.pyplot.close` when finished. Keep the animation object alive. Comparison requires matched scenario settings, target and masks; distinct floors and priors are allowed.

See [API reference](11-api-reference.md) for all public plotting parameters.
