# 02 - Quickstart

[Documentation home](README.md)

## Setup

Open a terminal at the repository root. On the original development machine:

```bash
cd /Users/joshabel/Desktop/thesis-project/adaptive-uav-sar
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Use Python 3.10 or newer for the source's union type annotations (3.11 is a sensible starting point). The actual package requirements in `pyproject.toml` were not supplied; check that file for authoritative versions. NumPy and Matplotlib are imported by the supplied code; GIF export uses Pillow and MP4 requires FFmpeg. If these are missing, install `numpy matplotlib pillow` in the environment. An existing environment can be reused.

## First run

```bash
python -m adaptive_uav_sar.run_simulation --help
python -m adaptive_uav_sar.run_simulation --size 40 --regions 4 --budget 1500 --strategies S2 S3 --alpha 0.5
```

This creates a 40 by 40 grid split into 16 regions, samples one target and compares fixed and adaptive search under the same conditions. The terminal prints target, corruption severity and one metrics row per strategy. No output files are saved unless requested.

## Save an experiment and plots

```bash
MPLBACKEND=Agg python -m adaptive_uav_sar.run_simulation \
  --size 40 --regions 4 --budget 1500 --strategies S1 S2 S3 S4 S5 S7 \
  --alpha 0.5 --output-dir results/first_trial \
  --plots overview belief-evolution diagnostics comparison
```

Use a fresh output directory each time. `MPLBACKEND=Agg` is useful for headless exports on macOS/Linux. Add `--plots animation --animation-frames 60 --animation-fps 10` for a small animation (or include `animation` in the existing plot list).

## Run component demonstrations

Each command below runs the example embedded in its module, not a full experimental trial unless stated otherwise.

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
python -m adaptive_uav_sar.simulation.simulator
python -m adaptive_uav_sar.simulation.results
```

Use module execution (`python -m`) rather than running internal files by path: relative imports require package context.

## Run tests

```bash
python -m unittest discover -s unittests -p 'test_*.py' -v
```

See [development](10-development.md) for test selection. Test bodies were not supplied, so the exact suite outcome is not claimed here.

## Common problems

| Symptom | What to check |
| --- | --- |
| Relative import error | Run from repository root with `python -m` |
| Missing package | Activate the environment and install project dependencies |
| Output directory exists | Choose a new path for each trial |
| Blocked starting cell | Default start is the center; make it traversable or use Python API to set another start |
| No probability mass | Check masks and corruption; lower severity or change the seed |
| Invalid region count | Regions per axis cannot exceed the smaller map dimension |
| Missing final belief plot | Enable sweep snapshots or observation interval snapshots |
| MP4 unavailable | Install FFmpeg or use GIF |

[Full CLI reference](08-runner.md)
