# 10 - Testing and development

[Documentation home](README.md)

## Run tests

Run from the repository root with the environment active. The repository uses `unittests/` and standard-library unittest discovery.

```bash
python -m unittest discover -s unittests -p 'test_*.py' -v
python -m unittest discover -s unittests -p 'test_simulator.py' -v
python -m unittest discover -s unittests -p 'test_run_simulation.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_plot_simulation.py' -v
```

To save a regression log (macOS/Linux):

```bash
python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression.txt
```

Inspect the unittest summary for `OK` and the expected count; a shell pipeline may otherwise report tee's exit status rather than Python's. For a changed component, run focused tests first, then the full suite.

## Find the relevant tests

| Area | Test modules under `unittests/` |
|---|---|
| Config and state | `test_config.py`, `test_state.py` |
| Sensor and belief | `test_detection_model.py`, `test_observation.py`, `test_belief_integration.py`, `test_probability_support.py` |
| Movement | `test_movement.py`, `test_pathfinding.py`, `test_region_sweep.py` |
| Policies | `test_base_strategy.py`, `test_fixed_rank.py`, `test_adaptive_greedy.py`, `test_accessible_strategies.py`, `test_conventional_coverage.py` |
| Scenario preparation | `test_scenario_preparation.py` |
| Compact diagnostics | `test_belief_diagnostics.py` |
| Visits and recovery | `test_recovery_metrics.py` |
| Integration and output | `test_simulator.py`, `test_results.py`, `test_run_simulation.py`, `test_experiment_exports.py`, `test_plot_simulation.py` |

## Verified development milestone

| Step | Local regression tests passed |
|---|---:|
| 6.6 | 411 |
| 6.7.1 | 430 |
| 6.7.2 | 455 |
| 6.7.3 | 483 |
| 6.7.4 | 525 |
| 6.7.5 | 547 |

The final local regression (`regression_step6_7_5.txt`) ran 547 tests in 7.074 seconds, including all 22 new export tests. There were no failures or errors. Expected CLI argument rejection messages and Matplotlib pending deprecation warnings appeared in the log, but the tests passed. Timing is specific to that development machine and is not an experiment benchmark.

## Extending the code

| Change | Where to start |
|---|---|
| Region selection policy | Implement `BaseStrategy`, consume only `StrategyView`, register runner condition and metadata |
| Sweep pattern | Config and region planning; preserve observation and completion semantics |
| Sensor footprint | Detection model, observation integration and Bayesian likelihood together; O(1) miss update currently relies on one cell |
| Environment | Prepare truth and independent masks; test unreachable targets and blocked starts |
| New diagnostic | Collect at an existing lifecycle boundary, preserve policy information boundary, expose via results |
| New export | Stream existing result data; avoid rerunning the simulator |
| Experimental batch | Reuse `prepare_scenario` / `run_prepared_trial`; global manifest, resume and parallel execution come later |

Use clear type hints, docstrings and a comment in each unittest explaining the assertion's purpose. Important invariants: probabilities normalize, invalid target cells stay zero, cached regional masses agree with explicit sums, movement respects obstacles and budget, observations are not duplicated at shared entries, policies never see target coordinates, and instrumentation doesn't alter search decisions. Include seeded reproducibility, zero support, zero-distance events, interrupted visits and impossible observation tests. Compare physical outputs with logging on and off, allowing diagnostic fields to differ when disabled.

## Current limits

The simulator has one UAV, a stationary target, static grid obstacles, single-cell Bernoulli sensing, no false positives, a distance rather than time/energy budget, lawnmower local coverage and no mid-sweep reselection. S6 is implemented; trained RL/HRL and multi-UAV coordination are not. Probability-based tie-breaking uses nominal entry distance, not obstacle path cost. Zero prior support cannot recover through negative updates alone. Flooring is optional. The no-progress guard prevents unlimited free sensing at unchanged occupancy.

Compact histories can be exported, but full trajectories/snapshots are not persisted by the trial exporter. Deterministic experimental target selection, broader map information metrics, manifests, deduplication, parallel batch execution, resume and statistical aggregation remain future steps. Do not interpret the software test count as evidence of research effectiveness.

## Auxiliary modules

The benchmark, environment inspection and older plotting helpers are not required for the main synthetic trial. Consult their sources for exact invocation and external dataset requirements. `bayesian_updating.py` is the older standalone regional experiment, described in [belief and sensing](05-belief-and-sensing.md). For installation requirements see `pyproject.toml`. Research plans and implementation status are maintained separately in `SAR-research-gameplans/GamePlan2/`.
