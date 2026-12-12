# 02 - Quickstart

[Documentation home](README.md) | [Overview](01-overview.md)

## 1. Set up the environment

Open a terminal in the repository directory. Python 3.10 or newer is required by `pyproject.toml`.

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1` instead of `source`. If the environment was created with Python 3.9, recreate it with a newer installed Python (for example `python3.11 -m venv .venv` after moving the old environment aside). The base dependencies are NumPy and Matplotlib. `python -m pip install -e ".[analysis]"` adds pandas, Pillow and SciPy. GIFs need Pillow; MP4 export needs FFmpeg.

## 2. Run your first simulation

```bash
python -m adaptive_uav_sar.run_simulation --help
python -m adaptive_uav_sar.run_simulation \
  --size 40 --regions 4 --budget 1500 --strategies S2 S3 --alpha 0.5
```

This creates a 40 by 40 grid with 16 regions, samples one target from the truth and compares fixed and adaptive policies. No files are saved unless an output directory is requested. The printed table contains termination, distance, observations, completed sweeps and coverage.

## 3. Visualize a run

```bash
MPLBACKEND=Agg python -m adaptive_uav_sar.run_simulation \
  --size 40 --regions 4 --budget 1500 \
  --strategies S1 S2 S3 S4 S5 S6 S7 \
  --output-dir results/first_visual_trial \
  --plots overview belief-evolution diagnostics comparison
```

`MPLBACKEND=Agg` is useful for headless exports on macOS/Linux. Include `animation` in the plot list, and optionally `--animation-frames 60 --animation-fps 10`, for a small GIF. Keep sweep snapshots enabled if you want posterior evolution plots.

## 4. Run a compact research trial

```bash
python -m adaptive_uav_sar.run_simulation \
  --size 40 --regions 4 --budget 1500 \
  --strategies S1 S2 S3 S4 S5 S6 S7 \
  --target-position 30 30 --sensor-seed 1000 \
  --no-sweep-snapshots --export-histories \
  --output-dir results/first_compact_trial
```

The explicit target is a zero-based `(row, column)` coordinate. It overrides target sampling. Compact checkpoints are on by default, and entropy is off. `--log-belief-entropy` enables entropy calculations; `--no-belief-checkpoints` turns compact logging off. These two flags cannot be combined. Region visits are always recorded.

Open `summary.csv` first, then `belief_diagnostics.csv` and `region_history.csv`. The [results guide](09-results.md) explains the columns. Every output directory must be new; choose a different name for each example run.

## 5. Prepare and plan the pilot experiment

```bash
MPLBACKEND=Agg python -m adaptive_uav_sar.experiments.preparation_diagnostics \
  --output-dir results/step6_8_preparation

python -m adaptive_uav_sar.experiments.manifest \
  --seed-schedule pilot \
  --output-dir results/phase6_pilot_manifest
```

The first command exports map and target diagnostics (use `--no-plots` to omit the PNGs). The second independently prepares the required maps, verifies approved equivalences and writes the nine-file plan. You do not need to run the first command to generate the manifest. Use fresh output directories. Expected pilot counts: 22,380 analysis requests, 11,109 unique named conditions, 6,654 physical episodes and 28 validation-only simulations. This planning command does not execute the full pilot.

Read [experiment preparation](12-experiment-preparation.md) to understand the maps and selected targets, then [experiment manifest](13-experiment-manifest.md) to understand the plan and result reuse.

## 6. Run a small batch

If the original pilot manifest already exists, reuse it rather than regenerating it.

```bash
python -m adaptive_uav_sar.run_experiments validate --manifest-dir results/phase6_pilot_manifest
python -m adaptive_uav_sar.run_experiments run \
  --manifest-dir results/phase6_pilot_manifest \
  --output-dir results/quickstart_batch --limit 21 --workers 1
python -m adaptive_uav_sar.run_experiments status --output-dir results/quickstart_batch
python -m adaptive_uav_sar.run_experiments export --output-dir results/quickstart_batch
```

The example executes 21 canonical episodes, not 21 analysis requests. `--limit` selects a deterministic proper subset. Exports are under `exports/`. If interrupted, use `resume --output-dir results/quickstart_batch --workers 1` with the same module. See [batch execution](14-batch-execution.md) for recovery and the explicit full-pilot command. The existing audited pilot should not be rerun for this tutorial.

## 7. Run component demonstrations

These commands execute module-level examples, not the complete trial runner unless stated otherwise.

```bash
python -m adaptive_uav_sar.simulation.detection_model --pd 0.8 --attempts 3
python -m adaptive_uav_sar.simulation.probability_support
python -m adaptive_uav_sar.simulation.movement
python -m adaptive_uav_sar.simulation.pathfinding
python -m adaptive_uav_sar.simulation.region_sweep
python -m adaptive_uav_sar.simulation.observation
python -m adaptive_uav_sar.simulation.state
python -m adaptive_uav_sar.belief_map_updating.belief_integration
python -m adaptive_uav_sar.search_strategies.fixed_rank
python -m adaptive_uav_sar.search_strategies.adaptive_greedy
python -m adaptive_uav_sar.search_strategies.conventional_coverage
python -m adaptive_uav_sar.simulation.simulator
python -m adaptive_uav_sar.simulation.results
```

Use `python -m` so relative imports work. Some standalone exploratory scripts require external datasets or open plots; they are not needed for the synthetic runner.

## 8. Run the tests

```bash
python -m unittest discover -s unittests -p 'test_*.py' -v
```

The last reported full regression is 834 passing tests (Step 6.12); all 14 additional focused controlled-analysis tests passed locally in Step 6.13. See [development](10-development.md).

## Troubleshooting

| Problem | What to check |
|---|---|
| Python version error | Create the environment with Python 3.10+ |
| Relative import error | Use `python -m` from the repository root |
| Missing module | Activate the environment and install the package |
| Output directory already exists | Pick a new directory for a fresh run; use resume for an existing batch |
| Batch compatibility mismatch | Restore the recorded software environment and simulator source; do not bypass checks |
| Batch coordinator busy | Allow the active process to finish before status, resume or export |
| No history files | Add `--export-histories` and `--output-dir` |
| Empty belief CSV | Compact checkpoints may be disabled |
| No posterior evolution plot | Enable sweep or interval full snapshots |
| Blocked start | The center must be traversable, or use the Python API to set another start |
| Invalid region count | Regions per axis cannot exceed either map dimension |
| No surviving mass | Check masks and corruption parameters |
| MP4 export unavailable | Install FFmpeg or use GIF |

[Complete CLI and Python runner reference](08-runner.md)

## 9. Analyze the completed controlled experiment

Do not rerun the audited experiment to generate analysis plots. From the repository root, with the existing environment active:

```bash
python -m unittest discover -s unittests -p 'test_controlled_analysis.py' -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python analysis/analyze_controlled.py \
  --inputs results/phase6_controlled_execution/inputs \
  --exports results/phase6_controlled_execution/exports \
  --audit results/phase6_controlled_audit.json \
  --output results/phase6_controlled_analysis
```

Choose a new output directory if the original exists. Check `analysis_summary.json` for completion and warnings, then inspect `aggregated/`, `diagnostics/` and `plots/`. See [statistical analysis](16-statistical-analysis.md).
