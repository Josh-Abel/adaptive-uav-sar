# Adaptive UAV Search and Rescue

A modular Python simulator for studying how drone search strategies recover from inaccurate initial probability maps in wilderness search and rescue (SAR). This research is conducted with Prof. Franz Kurfess.

Imagine a drone receives a map of likely locations for a missing person. The map may be wrong. Can updating it after unsuccessful searches help the drone find the person within its travel budget?

## How it works

```mermaid
flowchart LR
    T[Ground truth and masks] --> P[Prepare scenario]
    P --> H[Choose hidden target]
    P --> B[Choose initial belief]
    H --> S[Simulator]
    B --> S
    S --> R[Select region]
    R --> M[Fly and sweep]
    M --> O[Sense and update if enabled]
    O -->|Completed sweep| R
    O -->|Termination| X[Results and exports]
```

The grid contains one stationary target. The UAV selects a region, travels there and sweeps it. Adaptive policies update their probability map after eligible misses; policies choose the next region only at sweep boundaries. The hidden target is available to the simulator and evaluation code, not the search policy.

## Get started

Use Python 3.10 or newer. From the repository root (macOS/Linux):

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If `python3` is older than 3.10, use an installed newer interpreter, such as `python3.11`, to create the environment. For additional analysis dependencies use `python -m pip install -e ".[analysis]"`.

### Run a small comparison

```bash
python -m adaptive_uav_sar.run_simulation \
  --size 40 --regions 4 --budget 1500 \
  --strategies S2 S3 --alpha 0.5
```

S2 and S3 start from the same corrupted map and search for the same target. S2 keeps its prior fixed, while S3 updates it. The terminal shows each episode's outcome.

### Save plots for a detailed inspection

```bash
python -m adaptive_uav_sar.run_simulation \
  --size 40 --regions 4 --budget 1500 \
  --strategies S1 S2 S3 S4 S5 S6 S7 \
  --output-dir results/visual_trial \
  --plots overview belief-evolution diagnostics comparison
```

### Save compact research data

```bash
python -m adaptive_uav_sar.run_simulation \
  --size 40 --regions 4 --budget 1500 \
  --strategies S1 S2 S3 S4 S5 S6 S7 \
  --target-position 30 30 --sensor-seed 1000 \
  --no-sweep-snapshots --export-histories \
  --output-dir results/compact_trial
```

The compact run retains scalar checkpoints and region visits without saving full posterior snapshots. Output directories must be new. Default exports are `summary.csv`, `metadata.json` and `scenario_maps.npz`. `--export-histories` adds `belief_diagnostics.csv` and `region_history.csv`. The installed `adaptive-uav-sar` command is equivalent to the module command.

### Prepare the synthetic pilot experiment

```bash
python -m adaptive_uav_sar.experiments.manifest \
  --seed-schedule pilot \
  --output-dir results/phase6_pilot_manifest
```

This creates the nine-file experiment plan, with 22,380 requested analysis conditions and 6,654 verified physical episodes in the current pilot. The command runs representative equivalence checks, not the pilot itself. See [experiment preparation](docs/12-experiment-preparation.md) and the [manifest guide](docs/13-experiment-manifest.md). Use a new output directory.

## Implemented strategies

| ID | Initial belief | Region selection | Updates |
|---|---|---|---|
| S1 | Correct distribution | Adaptive greedy | Yes |
| S2 | Corrupted | Fixed ranked | No |
| S3 | Corrupted | Adaptive greedy | Yes |
| S4 | Uniform | Adaptive greedy | Yes |
| S5 | Corrupted, optional floor | Adaptive greedy | Yes |
| S6 | Uniform placeholder | Geometric coverage | No |
| S7 | Corrupted, optional floor | Fixed ranked | No |

S1 does not know the actual target location and is not a globally optimal policy. S6 ignores the placeholder map when selecting regions. See [strategies](docs/06-strategies.md).

## Documentation

Start with the [overview](docs/01-overview.md), then follow the [quickstart](docs/02-quickstart.md).

| Page | Contents |
|---|---|
| [01 - Overview](docs/01-overview.md) | Entire system in plain language |
| [02 - Quickstart](docs/02-quickstart.md) | Installation and runnable examples |
| [03 - Architecture](docs/03-architecture.md) | Module connections, UML and sequence diagrams |
| [04 - Simulation](docs/04-simulation.md) | State, movement, sensing and coverage |
| [05 - Belief and sensing](docs/05-belief-and-sensing.md) | Bayesian updates, floor and checkpoints |
| [06 - Strategies](docs/06-strategies.md) | Seven experimental conditions |
| [07 - Scenarios](docs/07-scenarios.md) | Maps, corruption, masks and reusable preparation |
| [08 - Runner](docs/08-runner.md) | CLI, Python API and saved files |
| [09 - Results](docs/09-results.md) | Recovery metrics, failure classes and plots |
| [10 - Development](docs/10-development.md) | Tests and extension points |
| [11 - API reference](docs/11-api-reference.md) | Classes, functions and signatures |
| [12 - Experiment preparation](docs/12-experiment-preparation.md) | Corruption maps, target selection and information metrics |
| [13 - Experiment manifest](docs/13-experiment-manifest.md) | Matched targets, matrix, verified deduplication and exported plan |

[Documentation index](docs/README.md)

## Repository structure

```text
adaptive-uav-sar/
    README.md
    pyproject.toml
    docs/
    SAR-research-gameplans/GamePlan1/
    SAR-research-gameplans/GamePlan2/
    adaptive_uav_sar/
        run_simulation.py
        scenario_preparation.py
        experiment_exports.py
        experiments/
        simulation/
        search_strategies/
        belief_map_updating/
        heatmap_corruption/
        plots/
        benchmarks/
        inspect_environment.py
        plot_my_results.py
    unittests/
```

The synthetic simulator runs independently of [SAREnv](https://github.com/namurproject/SAREnv), which was used in earlier exploratory work. Optional environment inspection may need SAREnv data. Keep generated results outside Git.

## Tests and research status

```bash
python -m unittest discover -s unittests -p 'test_*.py' -v
```

At the end of Game Plan 2 Step 6.9, the full local suite passed **711 tests in 30.803 seconds** (zero failures or errors). The preparation layer and verified experiment manifest are complete. The pilot contains 45 distinct target coordinates across seven corruption maps and three sensor seeds. Deduplication reduces 22,380 analysis requests to 6,654 planned physical episodes (70.27% fewer executions). All 18 independent archive consistency checks passed.

The full pilot has not been executed. Batch execution, persistence, resumption, parallel workers and statistical analysis are still ahead. No trained RL/HRL policy or multi-UAV coordination is implemented. Test results and plan sizes are software and workload validation, not evidence of improved search performance.

Research decisions: [experimental design](SAR-research-gameplans/GamePlan2/experimental_design.md), [implementation progress](SAR-research-gameplans/GamePlan2/implementation_progress.md), [simulation assumptions](SAR-research-gameplans/GamePlan2/simulation_assumptions.md).

## License

No license has been selected yet.
