# Adaptive UAV Search and Rescue

A modular Python simulator for studying how drone search strategies recover from inaccurate initial probability maps in wilderness search and rescue (SAR). This research is conducted with Prof. Franz Kurfess.

**How should a UAV divide a limited flight budget between searching new regions and revisiting earlier ones when the initial probability map is wrong and the sensor can miss the target?**

[Game Plan 3](SAR-research-gameplans/GamePlan3/README.md) · [Phase 1 findings](SAR-research-gameplans/GamePlan3/phase1_experimental_findings.md) · [Phase 2 report](SAR-research-gameplans/GamePlan3/phase2_experimental_findings.md) · [Run the study](scripts/game_plan_3/README.md)

On the same 45 selected target locations across six corrupted versions of one synthetic landscape, full-cycle Bayesian search (C-B) achieved 96.43% exact detection by the deadline. Unrestricted revisits (S3) achieved 84.41%. The original sampled estimates were 94.33% and 84.59%. Both policies update their beliefs.

When all cells receive their reference probabilities, S3 wins on the reference map and four of six corrupted maps. Two large losses leave it 4.20 percentage points behind C-B on average across the corruptions. See [how the evaluation works](docs/18-exact-evaluation.md) before comparing these populations.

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

This creates the nine-file experiment plan, with 22,380 requested analysis conditions and 6,654 verified physical episodes in the Game Plan 2 pilot. The command runs representative equivalence checks, not the pilot itself. See [experiment preparation](docs/12-experiment-preparation.md) and the [manifest guide](docs/13-experiment-manifest.md). Use a new output directory.

### Execute a validation batch

Once the manifest exists, validate its archived inputs and run a small subset:

```bash
python -m adaptive_uav_sar.run_experiments validate \
  --manifest-dir results/phase6_pilot_manifest

python -m adaptive_uav_sar.run_experiments run \
  --manifest-dir results/phase6_pilot_manifest \
  --output-dir results/validation_batch \
  --limit 21 --workers 1
```

The batch runner executes canonical physical episodes and commits each completed result to SQLite. The original manifest stays unchanged. Use a new execution directory for each independent run. Multiple workers are supported, but one worker was selected for the initial pilot after benchmarking.

### Execute, resume and export the full pilot

To reproduce the complete pilot in a compatible environment, use an explicit `--all` flag and a fresh output directory. Skip the run command if the pilot already exists.

```bash
python -m adaptive_uav_sar.run_experiments run \
  --manifest-dir results/phase6_pilot_manifest \
  --output-dir results/phase6_pilot_execution \
  --all --workers 1
```

If execution is interrupted, resume the existing directory instead of starting over:

```bash
python -m adaptive_uav_sar.run_experiments resume \
  --output-dir results/phase6_pilot_execution --workers 1
```

Inspect completion and generate the analysis tables without replaying simulations:

```bash
python -m adaptive_uav_sar.run_experiments status \
  --output-dir results/phase6_pilot_execution

python -m adaptive_uav_sar.run_experiments export \
  --output-dir results/phase6_pilot_execution
```

The export creates physical episode results, reconstructed analysis requests, execution statuses and compact history CSVs under `exports/`. Each analysis request retains its own experimental metadata and references its canonical physical episode. Shared physical outcomes are not independent repetitions. Existing export directories are not overwritten; use `--export-dir` for a new export destination.

See [batch execution](docs/14-batch-execution.md) for compatibility checks, persistence, error recovery and parallel workers, and [batch results and audit](docs/15-batch-results-and-audit.md) for data schemas, benchmarking and verification.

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
| [14 - Batch execution](docs/14-batch-execution.md) | Manifest validation, SQLite persistence, parallel workers and resume |
| [15 - Batch results and audit](docs/15-batch-results-and-audit.md) | Analysis reconstruction, benchmark measurements and data integrity |

[Documentation index](docs/README.md)

## Repository structure

```text
adaptive-uav-sar/
    README.md
    pyproject.toml
    docs/
    SAR-research-gameplans/GamePlan1/
    SAR-research-gameplans/GamePlan2/
    SAR-research-gameplans/GamePlan3/
    scripts/game_plan_3/
    analysis/
    adaptive_uav_sar/
        game_plan_3/
        run_simulation.py
        run_experiments.py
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

Game Plan 3 Phases 1 and 2 are complete. The Phase 2 Mac regression passed 1,027 tests. The [Phase 1 study](docs/17-phase1-controls.md) ran 47,250 flights and reproduced 18,900 historical S2/S3 outcomes on eight fields. [Phase 2](SAR-research-gameplans/GamePlan3/phase2_experimental_findings.md) verified 56,700 archived outcomes across six policies and computed exact expectations on 42 routes. [Phase 3](SAR-research-gameplans/GamePlan3/game_plan_3.md) will compare the research question with prior work.

### Historical Game Plan 2 study

Phase 6 of Game Plan 2 has completed the controlled experiment, audit and analysis. See [experimental findings](SAR-research-gameplans/GamePlan2/experimental_findings.md) for the scientific interpretation and [controlled analysis guide](analysis/CONTROLLED_ANALYSIS.md) for reproduction instructions.

The controlled run completed 66,540 physical episodes (223,800 reconstructed requests), with 62,378 detections, 4,162 budget-exhausted searches and no infrastructure errors. The audit passed; all 6,654 overlapping pilot episodes reproduced exactly. The 14 focused controlled-analysis tests passed locally. The full regression at that checkpoint was 834 tests, before these new analysis tests were added.

### Historical pilot milestone

The initial synthetic pilot passed its final consistency audit at Step 6.10. At that milestone the full local regression passed 817 tests in 265.406 seconds.

| Pilot milestone | Result |
|---|---:|
| Distinct target coordinates | 45 |
| Corruption maps | 7 |
| Sensor seeds per condition | 3 |
| Original analysis requests | 22,380 |
| Completed physical episodes | 6,654 |
| Redundant executions eliminated | 15,726 (70.27%) |
| Infrastructure execution errors | 0 |
| Batch runtime (one worker) | 146.83 seconds |
| Final data integrity audit | Passed |

The audit verified the saved scientific records and exports, and confirmed exact scientific agreement with all nine earlier benchmark configurations covering 200 distinct physical episodes. The canonical physical workload recorded 6,492 detections and 162 budget-exhausted searches. This pooled detection rate is descriptive of the deduplicated workload, not a strategy comparison or an estimate of real-world SAR success.

Manifest validation, transactional persistence, safe resumption, parallel execution, analysis reconstruction, auditing and controlled statistical analysis are implemented. The findings are conditional on the selected synthetic maps and targets. No trained RL/HRL policy or multi-UAV coordination is implemented. The audit establishes consistency within its scope, not independent replay of every episode or real-world validity.

Research decisions: [experimental design](SAR-research-gameplans/GamePlan2/experimental_design.md), [implementation progress](SAR-research-gameplans/GamePlan2/implementation_progress.md), [simulation assumptions](SAR-research-gameplans/GamePlan2/simulation_assumptions.md), [pilot audit report](SAR-research-gameplans/GamePlan2/pilot_audit_report.md).

## License

No license has been selected yet.
