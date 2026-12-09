# 10 - Testing and development

[Documentation home](README.md)

## Test commands

From the repository root with the environment active:

```bash
python -m unittest discover -s unittests -p 'test_*.py' -v
python -m unittest discover -s unittests -p 'test_simulator.py' -v
python -m unittest discover -s unittests -p 'test_run_simulation.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_plot_simulation.py' -v
```

Test files were listed but not supplied. The following is a navigation guide based on filenames, not a claim about individual assertions or test counts.

| Area | Test files (under `unittests/`) |
| --- | --- |
| Configuration/state | test_config.py, test_state.py |
| Sensor and belief | test_detection_model.py, test_observation.py, test_belief_integration.py, test_probability_support.py |
| Physical movement | test_movement.py, test_pathfinding.py, test_region_sweep.py |
| Policies | test_base_strategy.py, test_fixed_rank.py, test_adaptive_greedy.py, test_accessible_strategies.py |
| Integration/export | test_simulator.py, test_results.py, test_run_simulation.py, test_plot_simulation.py |

## Extending the project

- New region selection policy: implement BaseStrategy, consume StrategyView only, and leave execution in Simulator. Register a runner condition when needed.
- New sweep pattern: extend configuration and region geometry/planning; preserve physical observations and completion semantics.
- New sensor footprint: adapt DetectionModel, observation integration and Bayesian likelihood calculations together. Existing constant-time update relies on a single-cell miss.
- New environment: provide normalized-compatible truth and independent Boolean masks; test unreachable targets and blocked starts.
- Batch evaluation: call run_trial repeatedly, preserve scenario metadata, pair strategies within trials and aggregate success and effort appropriately.

Recommended invariants for new tests: probability sums stay normalized; target-invalid cells stay at zero; cached regional masses agree with explicit sums; trajectories respect masks and corner constraints; budgets never overspend; policy decisions never see hidden target; completed sweeps reflect actual observations; results and plots agree with logs. Include deterministic seed tests and impossible-observation cases.

## Current limitations and boundaries

One UAV and stationary target; static grid obstacles; single-cell Bernoulli sensor; no false positives; distance budget rather than physical time/energy; lawnmower coverage only; no mid-sweep policy reselection; no S6 or trained RL/HRL; no built-in batch aggregation; no serialized complete trajectory/snapshot history in trial exports. Ranking uses full region mass and nominal entry distance, even with inaccessible cells. An initially zero target probability cannot become positive through negative updates alone; flooring is the optional intervention. The no-progress guard prevents repeated free sensing at unchanged one-cell occupancy.

## Auxiliary files and review scope

`benchmarks/benchmark_lazy_normalization.py`, `inspect_environment.py`, `plot_my_results.py`, package `__init__.py` files and `pyproject.toml` are present in the provided tree but not reviewed. Consult those sources before documenting their exact commands or options. The legacy `bayesian_updating.py` experiment is covered separately in [belief and sensing](05-belief-and-sensing.md). Generated `__pycache__` directories are not source or API. The existing research plan documents remain the place for design decisions and research milestones.
