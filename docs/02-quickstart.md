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

## 5. Run component demonstrations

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

## 6. Run the tests

```bash
python -m unittest discover -s unittests -p 'test_*.py' -v
```

The verified Step 6.7.5 baseline is 547 passing tests. See [development](10-development.md).

## Troubleshooting

| Problem | What to check |
|---|---|
| Python version error | Create the environment with Python 3.10+ |
| Relative import error | Use `python -m` from the repository root |
| Missing module | Activate the environment and install the package |
| Output directory already exists | Pick a new directory |
| No history files | Add `--export-histories` and `--output-dir` |
| Empty belief CSV | Compact checkpoints may be disabled |
| No posterior evolution plot | Enable sweep or interval full snapshots |
| Blocked start | The center must be traversable, or use the Python API to set another start |
| Invalid region count | Regions per axis cannot exceed either map dimension |
| No surviving mass | Check masks and corruption parameters |
| MP4 export unavailable | Install FFmpeg or use GIF |

[Complete CLI and Python runner reference](08-runner.md)
