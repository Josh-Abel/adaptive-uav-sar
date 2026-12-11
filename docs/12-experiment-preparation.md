# 12 - Experiment preparation

The controlled study asks how search policies respond to inaccurate initial probability maps. Before running the drone, we need to create those maps and choose target locations in a reproducible way. This page explains the research-only preparation layer added in Step 6.8. It does not change the generic simulator or its explicit-target rules.

## Generate and inspect the study inputs

From the repository root, in your existing Python environment:

```bash
MPLBACKEND=Agg python -m adaptive_uav_sar.experiments.preparation_diagnostics \
  --output-dir results/step6_8_preparation
```

Choose a new output directory each time. Use `--no-plots` if you only want the tables and metadata. The command does not execute a search mission. A failed export may leave partial files; use a fresh directory when retrying.

The output contains:

| File | Contents |
|---|---|
| `map_metrics.csv` | One row per corruption, with pre-floor information metrics |
| `regional_analysis.csv` | Geometry, accessibility, mass, class and rank for every region |
| `candidate_counts.csv` | All 42 corruption/scenario pairs, including unavailable ones |
| `selected_targets.csv` | One row per selected occurrence, with coordinate, percentile and probability diagnostics |
| `floor_diagnostics.csv` | Hypothetical pre/post-floor measurements for each selected occurrence and approved epsilon |
| `corruption_metadata.json` | Requested settings and actual corruption/environment metadata |
| `C0_preparation.png` through `C6_preparation.png` | Reference and corrupted classifications, then six separate target panels per map |

The PNGs use a common linear color scale within each figure, not across different corruptions. The scale is chosen from the larger of the reference and corrupted peak probabilities. H/M/L/Z represent high, medium, low and zero; a dash indicates an inaccessible region. A white plus marks the UAV start; orange circles and P10/P50/P90 identify selected targets. Coordinates are `(row, column)`: horizontal axis is column, vertical axis is row, increasing downwards. Unavailable scenarios are explicitly marked. A very sharp corrupted peak can make the shared-scale reference look faint, so consult the numeric regional table too.

## How the maps and targets are prepared

`corruption_configs.py` defines C0-C6. The reference is the existing 100x100 synthetic Gaussian mixture with two hotspots. The UAV starts at (50, 50); the search partition contains 25 regions. Preparation uses immutable `PreparedScenario` objects. No floor is applied at this point.

`regional_analysis.py` sums all cell probabilities within each region. The top and bottom 20% (rounded up) of accessible positive-mass regions are called high and low; remaining positive regions are medium. Exact zeros are separate. Classes are assigned independently in each map, with deterministic ID tie-breaking. Probability rank uses minimum competition ranking over all regions, including inaccessible ones.

`target_selection.py` considers only valid, reachable cells with positive reference mass that are not the starting cell. The six target scenarios distinguish preserved high probability (T1), reduced high-region mass (T2), complete regional support loss (T3a), individual cell support loss within a positive-mass high-reference region (T3b), low probability in both maps (T4), and misleadingly promoted low-reference regions (T5). See the research design for exact thresholds. A cell may qualify for several scenarios or none.

Within each pair of corruption and scenario, select near, middle and far targets using the linear 10th, 50th and 90th percentiles of eligible distances. Prefer unused regions, then closest distance to the requested percentile, then row/column order. If fewer than three candidates exist, record the shortfall instead of relaxing eligibility. The percentile is a requested stratum, not a guarantee of actual distance ordering. The same coordinate can appear in more than one scenario or corruption; the preparation layer retains occurrences and does not deduplicate physical episodes.

## What the metrics mean

`map_metrics.py` measures normalized pre-floor maps. TV is half the L1 difference. Jensen-Shannon divergence and Shannon entropy use base-2 logs. Lost reference mass sums reference probability at cells where the corrupted prior is exactly zero. Regional Spearman uses average tied ranks across the full partition; undefined correlations are None. Cell and regional ratios are corrupted/reference, with None for zero reference denominators. CSV uses empty fields for None and keeps actual zeros.

The floor allocates total epsilon uniformly to valid zero-probability cells, proportionally scaling existing positive probabilities. Diagnostic floor calculations use separate arrays; the simulator applies its own operational floor once. The diagnostic exporter evaluates E0/E1/E2/E3 (0, .01, .05, .10) for T1/T3a/T3b and E0/E1 for T2/T4/T5. These are hypothetical calculations, not strategy scheduling. Overlapping labels retain their own occurrence-level diagnostics. Step 6.9 now centralizes the shared epsilon rules in `experiment_config.py`; its matched-target and manifest layers expand the actual requested conditions separately.

## Python interface

```python
from adaptive_uav_sar.experiments.corruption_configs import (
    prepare_corruption_scenarios, phase6_simulation_config,
)
from adaptive_uav_sar.experiments.regional_analysis import analyze_regions
from adaptive_uav_sar.experiments.target_selection import select_targets, describe_target
from adaptive_uav_sar.experiments.map_metrics import (
    analyze_map_information, analyze_target_probabilities, analyze_probability_floor,
)

maps = prepare_corruption_scenarios()
config = phase6_simulation_config()
scenario = maps['C6']
regions = analyze_regions(scenario, config)
selections = select_targets(scenario, config)
metrics = analyze_map_information(scenario, config)
cell = (33, 37)
candidate = describe_target(scenario, config, cell)
probabilities = analyze_target_probabilities(scenario, config, cell)
floor = analyze_probability_floor(scenario, config, cell, .10)
```

For the entire protocol, call `prepare_diagnostics()` to receive a tuple of `PreparationReport` objects, one per corruption. Each holds the immutable prepared scenario, regional analysis, all six scenario selection records, map metrics and hypothetical floor diagnostics. `availability_rows()`, `selection_rows()` and `floor_rows()` provide flattened tables. `plot_preparation(report)` returns a Matplotlib figure (caller closes it). `export_diagnostics(reports, output_dir, plots=True)` writes the outputs to a new directory. These APIs live in `adaptive_uav_sar.experiments.preparation_diagnostics`.

## Current preparation results and limitations

The local Step 6.8.3 run found 21 available pairs of 42 and selected 63 occurrences. T5 is available only under C2, in a single region. The local Step 6.8.4 results show that similar TV distances can correspond to very different rank and support disruption. In the C6 T3a example, all three positive floors restore missing cell support but leave the target-region rank at 16. This is an initial-map measurement, not evidence of improved detection.

Step 6.8.5 completed with 627 passing regression tests and real preparation exports. Step 6.9 then deduplicated the 63 original selection occurrences by coordinate, yielding 45 physical targets. Matching them against every map gives 315 map-target pairs; actual eligibility is recomputed under each map. The preparation report still preserves the original occurrences and hypothetical floor diagnostics.

The [experiment manifest guide](13-experiment-manifest.md) follows these reports through the shared strategy/epsilon configuration, full request matrix and verified physical plan. The current pilot has 22,380 analysis requests and 6,654 physical episodes; 711 regression tests and 18 independent manifest archive checks passed by the end of Step 6.9. The subsequent pilot execution and audit are complete; see [batch results and audit](15-batch-results-and-audit.md). Preparation diagnostics remain pre-search measurements.

```bash
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_experiment_preparation.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v
```
