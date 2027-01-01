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
| Experimental preparation | `test_corruption_configs.py`, `test_regional_analysis.py`, `test_target_selection.py`, `test_map_metrics.py`, `test_experiment_preparation.py` |
| Shared protocol and matrix | `test_experiment_config.py`, `test_matched_targets.py`, `test_experiment_matrix.py` |
| Verified deduplication and manifest | `test_episode_identity.py`, `test_manifest.py` |
| Saved manifest and canonical execution | `test_manifest_loader.py`, `test_episode_executor.py` |
| Transactional persistence and batch execution | `test_result_store.py`, `test_batch_runner.py`, `test_resume_execution.py` |
| Parallel execution and reconstruction | `test_parallel_execution.py`, `test_batch_exports.py` |
| Benchmarks, full pilot and final audit | `test_benchmark.py`, `test_full_pilot.py`, `test_pilot_audit.py` |

## Verified development milestone

| Step | Local regression tests passed |
|---|---:|
| 6.6 | 411 |
| 6.7.1 | 430 |
| 6.7.2 | 455 |
| 6.7.3 | 483 |
| 6.7.4 | 525 |
| 6.7.5 | 547 |

The Step 6.7.5 regression was followed by the research preparation and planning milestones:

| Step | Local regression tests passed |
|---|---:|
| 6.8.5 | 627 |
| 6.9.1 | 646 |
| 6.9.2 | 663 |
| 6.9.3 | 679 |
| 6.9.4 | 700 |
| 6.9.5 | 711 |
| 6.9.6 | 711 (documentation and archive audit only) |

Step 6.9.5 ran 711 tests in 30.803 seconds. The subsequent execution milestones were:

| Step | Local regression tests passed |
|---|---:|
| 6.10.2 | 725 |
| 6.10.3 | 736 |
| 6.10.4 | 748 |
| 6.10.5 | 760 |
| 6.10.6 | 774 |
| 6.10.7 | 782 |
| 6.10.8 | 793 |
| 6.10.9 | 802 |
| 6.10.10 | 808 |
| 6.10.11 | 817 |

The final local regression (`regression_step6_10_11.txt`) ran 817 tests in 265.406 seconds with no failures or errors. Expected CLI argument rejection messages and Matplotlib pending deprecation warnings appeared in the log, but the tests passed. Timing is specific to that development machine and is not an experiment benchmark.

The 6.9 tests cover strategy/epsilon expansion, matched target eligibility, stable IDs, exact fingerprints, approved reuse, rejection of unsafe reuse and deterministic manifest exports. The real pilot manifest was also audited independently: 18 consistency checks passed, including every request-to-episode link and all eight stored file checksums. See the [audit record](../SAR-research-gameplans/GamePlan2/manifest_audit_step6_9_6.txt).

For focused tests of the planning layer:

```bash
python -m unittest discover -s unittests -p 'test_episode_identity.py' -v
python -m unittest discover -s unittests -p 'test_manifest.py' -v
```

These tests include representative simulation comparisons. They do not run the full pilot.

## Extending the code

| Change | Where to start |
|---|---|
| Region selection policy | Implement `BaseStrategy`, consume only `StrategyView`, register runner condition and metadata |
| Sweep pattern | Config and region planning; preserve observation and completion semantics |
| Sensor footprint | Detection model, observation integration and Bayesian likelihood together; O(1) miss update currently relies on one cell |
| Environment | Prepare truth and independent masks; test unreachable targets and blocked starts |
| New diagnostic | Collect at an existing lifecycle boundary, preserve policy information boundary, expose via results |
| New export | Stream existing result data; avoid rerunning the simulator |
| Experimental batch | Use the verified manifest and `episode_plan.csv`; reuse `prepare_scenario` / `run_prepared_trial`; use the existing batch runner, persistence and resume APIs |

Use clear type hints, docstrings and a comment in each unittest explaining the assertion's purpose. Important invariants: probabilities normalize, invalid target cells stay zero, cached regional masses agree with explicit sums, movement respects obstacles and budget, observations are not duplicated at shared entries, policies never see target coordinates, and instrumentation doesn't alter search decisions. Include seeded reproducibility, zero support, zero-distance events, interrupted visits and impossible observation tests. Compare physical outputs with logging on and off, allowing diagnostic fields to differ when disabled.

## Current limits

The simulator has one UAV, a stationary target, static grid obstacles, single-cell Bernoulli sensing, no false positives, a distance rather than time/energy budget, lawnmower local coverage and no mid-sweep reselection. S6 is implemented; trained RL/HRL and multi-UAV coordination are not. Probability-based tie-breaking uses nominal entry distance, not obstacle path cost. Zero prior support cannot recover through negative updates alone. Flooring is optional. The no-progress guard prevents unlimited free sensing at unchanged occupancy.

Compact histories can be exported, but full trajectories/snapshots are not persisted by the trial exporter. Deterministic experimental target selection, broader map information metrics, verified deduplication and manifest exports are complete. Saved-manifest consumption, durable batch persistence, parallel execution, resume and reconstruction are implemented. The pilot and controlled experiment completed and passed their final audits. Statistical aggregation and research interpretation are documented in [statistical analysis](16-statistical-analysis.md). See [batch results and audit](15-batch-results-and-audit.md) for actual measurements. Do not interpret the software test count as evidence of research effectiveness.

## Auxiliary modules

The older lazy-normalization benchmark, environment inspection and older plotting helpers are not required for the main synthetic trial. Consult their sources for exact invocation and external dataset requirements. `bayesian_updating.py` is the older standalone regional experiment, described in [belief and sensing](05-belief-and-sensing.md). For installation requirements see `pyproject.toml`. Research plans and implementation status are maintained separately in `SAR-research-gameplans/GamePlan2/`.

## Batch development safeguards

Run focused tests before the complete regression. Keep validation runs in new directories and do not reuse them as pilot results. A change to fingerprinted source or numerical environment can invalidate the archived manifest; regenerate and verify a new plan for a deliberately changed experiment. Do not edit checksums to bypass validation. Keep the existing audited pilot intact. The batch lock uses POSIX `fcntl`, so batch coordination is supported on macOS/Linux, not native Windows without a compatible locking implementation.

```bash
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_pilot_audit.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v
```

The final audit checks all saved physical records and regenerated exports, and independently repeated benchmark results for 200 distinct episodes. It is not an independent replay of every episode or a real-world validity study.

## Controlled analysis validation

The last reported full local regression passed 834 tests during Step 6.12. Step 6.13 added 14 focused tests, all of which passed locally in 5.969 seconds. A combined full regression of 848 tests has not been confirmed. The 817-test result above is the historical pilot milestone.

```bash
python -m unittest discover -s unittests -p 'test_pilot_analysis.py' -v
python -m unittest discover -s unittests -p 'test_controlled_analysis.py' -v
```

The controlled tests check seed-block and crossed resampling, reuse, balanced populations, failure denominators, Wilson intervals, common flooring cohorts, operational beliefs, termination, sensor diagnostics, checksum rejection, synthetic CSV validation and a synthetic analysis pipeline. They do not execute the real controlled experiment. The real controlled analysis was run locally and reviewed separately. Keep analysis code separate from simulation behavior; do not rerun audited experiments merely to update tables or documentation.

## Phase 2 regression

The 1 January 2027 Mac regression passed all 1,027 tests in 288.174 seconds, including 21 new exploratory tests. Run the full discovery command above for the current count. The [study commands](../scripts/game_plan_3/README.md) cover focused tests and optional archive-dependent reproduction. A passing unit suite alone does not verify archived flights.
