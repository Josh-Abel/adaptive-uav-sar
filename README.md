# Adaptive UAV Search and Rescue

A modular Python simulator for investigating how UAV search strategies recover
from inaccurate prior probability maps in wilderness search and rescue (SAR).

The central research question is whether sequential Bayesian belief updating
can improve search performance when the initial estimate of a missing person's
location is wrong.

The project originated from experiments developed alongside
[SAREnv](https://github.com/namurproject/SAREnv). The core synthetic simulator
runs independently; the optional environment-inspection helper integrates
with SAREnv datasets.

## How it works

The environment is a two-dimensional grid containing a stationary hidden target.
The UAV searches regions using a configurable distance budget and an imperfect
single-cell detection model.

```mermaid
flowchart TD
    A[Ground truth and environment masks] --> B[Sample hidden target]
    A --> C[Prepare initial belief]
    B --> D[Initialize simulator]
    C --> D
    D --> E[Select region]
    E --> F[Transit and sweep]
    F --> G[Observe and update belief if enabled]
    G --> H{Episode finished?}
    H -->|No, sweep complete| E
    H -->|Yes| I[Results and visualizations]
```

Observations and eligible belief updates occur throughout movement and coverage.
The strategy selects a new region only after completing a sweep. The search
ends on detection, budget exhaustion, or another explicit termination condition.
Search policies receive a restricted view of the simulation, without access to
the hidden target.

For the complete module dependency diagram, UML class diagram and episode
sequence diagram, see [System architecture](docs/03-architecture.md).

## Current capabilities

- Single-UAV closed-loop search with lawnmower region coverage.
- Fixed-ranked and adaptive-greedy region selection.
- Sequential Bayesian updates with lazy normalization and cached regional masses.
- Spatial displacement, incorrect confidence and incorrect relative weighting
  of prior probability maps.
- Optional probability flooring for valid cells with zero initial probability.
- Independent target-validity and UAV-traversability masks, A* routing and
  obstacle-aware coverage.
- Reproducible matched trials, scalar metrics, diagnostic plots and animations.

### Implemented experimental strategies

| Strategy | Initial belief | Region selection | Bayesian updates |
|---|---|---|---|
| S1 | Ground truth distribution | Adaptive greedy | Yes |
| S2 | Corrupted prior | Fixed ranked | No |
| S3 | Corrupted prior | Adaptive greedy | Yes |
| S4 | Uniform over target-valid cells | Adaptive greedy | Yes |
| S5 | Corrupted prior with flooring | Adaptive greedy | Yes |
| S7 | Corrupted prior with flooring | Fixed ranked | No |

S1 uses the correct distribution, not knowledge of the sampled target location.
S6 is not implemented in the current runner.

See [Search strategies](docs/06-strategies.md) for the policy definitions and
comparison rationale.

## Getting started

Python 3.10 or newer is required. Run the following commands from the repository
root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

For optional analysis helpers:

```bash
python -m pip install -e ".[analysis]"
```

### Run a simulation

Compare S1, S2 and S3 under the same sampled target, environment and sensor settings:

```bash
python -m adaptive_uav_sar.run_simulation \
  --size 100 \
  --strategies S1 S2 S3 \
  --corruption spatial_displacement \
  --alpha 0.5 \
  --output-dir results/demo
```

The installed `adaptive-uav-sar` command can also be used in place of
`python -m adaptive_uav_sar.run_simulation`.

### Generate plots

```bash
python -m adaptive_uav_sar.run_simulation \
  --size 100 \
  --strategies S1 S2 S3 S4 S5 S7 \
  --output-dir results/comparison \
  --plots overview belief-evolution diagnostics comparison
```

Each output directory must be new. The runner saves `summary.csv`,
`metadata.json` and `scenario_maps.npz`, plus requested plots in a `plots/`
subdirectory. Add `animation` to `--plots` to export GIFs.

To see all available settings:

```bash
python -m adaptive_uav_sar.run_simulation --help
```

See the [quickstart](docs/02-quickstart.md) and
[runner reference](docs/08-runner.md) for more examples.

### Run the tests

```bash
python -m unittest discover -s unittests -v
```

## Documentation

Start with the project overview if you are new to the codebase.

| Document | Description |
|---|---|
| [Project overview](docs/01-overview.md) | Beginner-friendly explanation of the complete system |
| [Quickstart](docs/02-quickstart.md) | Setup and runnable examples |
| [System architecture](docs/03-architecture.md) | Module connections, UML and sequence diagrams |
| [Simulation engine](docs/04-simulation.md) | State, movement, coverage and pathfinding |
| [Belief and sensing](docs/05-belief-and-sensing.md) | Detection, Bayesian updates and probability support |
| [Search strategies](docs/06-strategies.md) | Policy interfaces and experimental strategies |
| [Scenarios and corruption](docs/07-scenarios.md) | Ground truth, corruption and environment masks |
| [Experiment runner](docs/08-runner.md) | Command-line options and trial preparation |
| [Results and visualization](docs/09-results.md) | Metrics, plots and animations |
| [Development](docs/10-development.md) | Testing, limitations and extensions |
| [API reference](docs/11-api-reference.md) | Classes and functions |

[Full documentation index](docs/README.md)

## Repository structure

```text
adaptive-uav-sar/
├── README.md
├── pyproject.toml
├── docs/
├── SAR-research-gameplans/
│   ├── GamePlan1/
│   └── GamePlan2/
├── adaptive_uav_sar/
│   ├── run_simulation.py
│   ├── inspect_environment.py
│   ├── plot_my_results.py
│   ├── simulation/
│   ├── search_strategies/
│   ├── belief_map_updating/
│   ├── heatmap_corruption/
│   ├── plots/
│   └── benchmarks/
└── unittests/
```

The `docs/` directory describes the software. The `SAR-research-gameplans/`
directory contains research plans, assumptions, methodology and implementation
progress. Generated experiment results and plots are intended to remain outside Git.

## Research status

Phase 4 of Game Plan 2 (closed-loop simulator implementation) is complete.
The current system provides a foundation for controlled comparisons of search
strategies under different prior-map errors and sensing conditions. The simulator
currently uses a single UAV and heuristic region-selection policies. Reinforcement
learning, hierarchical reinforcement learning and multi-UAV coordination are
potential extensions, rather than implemented capabilities.

See [implementation progress](SAR-research-gameplans/GamePlan2/implementation_progress.md)
and [simulation assumptions](SAR-research-gameplans/GamePlan2/simulation_assumptions.md)
for the research context.

## License

No license has been selected yet.
