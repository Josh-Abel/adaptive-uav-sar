# Adaptive UAV Search and Rescue

`adaptive-uav-sar` is a modular Python simulation system for comparing UAV
search strategies under uncertain and corrupted prior belief maps. It currently
includes fixed-rank and adaptive-greedy strategies, Bayesian belief updates,
configurable sensing and movement, synthetic heatmap corruption, pathfinding,
result export, and a unit-test suite.

This project was separated from experiments originally developed alongside
[SAREnv](https://github.com/namurproject/SAREnv). The core synthetic simulator
is standalone; the optional environment-inspection helper integrates with
SAREnv datasets.

## Setup

Python 3.10 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

For analysis helpers, install the additional packages:

```bash
python -m pip install -e ".[analysis]"
```

## Run a simulation

```bash
adaptive-uav-sar \
  --size 100 \
  --strategies S1 S2 S3 \
  --corruption spatial_displacement \
  --alpha 0.5 \
  --output-dir results/demo
```

The output directory must not already exist. You can also invoke the module
directly:

```bash
python -m adaptive_uav_sar.run_simulation --size 100
```

## Run the tests

```bash
python -m unittest discover -s tests -v
```

## Project layout

- `adaptive_uav_sar/simulation/`: state, movement, sensing, pathfinding, and orchestration
- `adaptive_uav_sar/search_strategies/`: pluggable search policies
- `adaptive_uav_sar/belief_map_updating/`: Bayesian belief integration
- `adaptive_uav_sar/heatmap_corruption/`: controlled prior-map perturbations
- `adaptive_uav_sar/benchmarks/`: performance experiments
- `tests/`: unit and integration tests

Generated experiment results and plots are intentionally excluded from Git.

## License

No license has been selected yet.

