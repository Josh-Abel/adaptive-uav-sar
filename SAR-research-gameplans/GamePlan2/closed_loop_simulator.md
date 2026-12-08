# Phase 4: Closed-Loop Search Simulator - Architecture Proposal

**Status:** Revised design draft: sweep cadence, lawnmower pattern and transit detection agreed; transit belief updating and obstacle defaults proposed for confirmation.

## 1. Objective

Build a reproducible, single-UAV, grid-based search-and-rescue simulator to compare search strategies under erroneous initial belief maps. The UAV follows a selected region strategy, travels through the grid, generates sensor observations against a hidden true target location, and updates its belief **sequentially after each observation** when the selected strategy permits Bayesian updating. Evaluate detection success and search effort under the same simulation assumptions.

The simulator is **closed-loop** because sensor observations alter the belief that determines later region selection. Fixed-prior strategies can use the same simulator but intentionally never update their decision-making map.

## 2. Agreed design decisions

| Aspect | Decision |
|---|---|
| Initial implementation | Single UAV, stationary missing person |
| Initial UAV position | Center of map |
| Initial effort budget | 20,000 distance units (cell-coordinate units) |
| Budget consumption | Total Euclidean travel distance, including inter-region travel and sweep travel |
| Decision times | Choose next region after a completed region sweep |
| Regions | Partition map into `m x m` regions (definition of `m` and edge handling configurable) |
| Revisit | Allowed, no hard limit |
| Belief update | Sequential Bayesian update after **each observation**; no batch update |
| Default probability floor | Disabled; optionally introduce configurable epsilon via existing support module |
| Ground truth | One predefined, parameterized Gaussian-mixture distribution for first controlled experiment |
| Initial corruption | Spatial displacement |
| Tie-breaker | Nearest region's top-left entry point, then larger mass in surrounding regions; final deterministic fallback needed |
| First strategies | Fixed ranked region coverage and adaptive current-belief greedy region selection |
| Initial transit | From map center to top-left corner of chosen region |
| Geometry convention | Existing discussed coordinate discretization: use cell >= continuous line point where available, otherwise cell < it |

**Important clarifications:** Separate *true target location* (sampled once per episode from ground truth), *ground-truth probability distribution*, *initial corrupted belief*, and *current operational belief*. They must not be used interchangeably. Grid coordinates and continuous travel geometry must use an explicit, consistent convention.

## 3. Episode logic

1. Load or construct ground-truth target distribution and valid-cell mask; normalize on valid cells.
2. Generate a corrupted initial belief using the selected corruption and support settings.
3. Sample **one stationary true target cell** from the ground-truth distribution using a reproducible episode RNG (or set it explicitly for deterministic testing).
4. Place UAV at map center; instantiate strategy; initialize metrics, budget, and event log.
5. Strategy chooses next region based on its permitted map (fixed initial belief or current Bayesian belief).
6. Generate travel to its entry point and the deterministic sweep trajectory through the region.
7. Execute trajectory step by step. Charge movement cost, observe at defined observation points, sample detection from the existing detection model, and after every **negative** observation perform a sequential Bayesian update for updating strategies. A positive observation ends the episode.
8. If region sweep completes and budget remains, select the next region. Repeats are allowed. If budget is exhausted mid-transit or mid-sweep, terminate with incomplete path status.
9. Return results and event history; optionally produce plots using the existing plots folder.

Pseudocode:

```text
initialize episode and strategy
while not detected and budget remains:
    region = strategy.select_region(state)
    path = transit_to_region(state.position, region.entry) + sweep(region)
    for step in path:
        if next step cost > remaining budget:
            end episode (budget exhausted)
        move UAV; account for travel distance
        if step is an observation opportunity:
            observation = sensor.sample(target_cell, UAV pose, detection model, RNG)
            record observation
            if observation == detection:
                mark found; terminate
            if strategy.updates_belief and (step.is_sweep or config.update_belief_during_transit):
                belief = sequential_negative_update(belief, observation_footprint)
        if detected: break
    if region fully swept:
        strategy.on_region_completed(state)
finalize results
```

**Design caution:** Even fixed-prior strategies must receive physically identical detections, movement, budgets, and sensor assumptions. They simply do not change their route-selection belief in response to negative evidence.

## 4. File map

Root: `my_experiments/`.

| File | Status | Single responsibility | Main proposed interfaces |
|---|---|---|---|
| `simulation/detection_model.py` | Existing | Sensor footprint / detection probability logic | Adapt existing API to `p_detect(target_cell, uav_pose, environment)` |
| `simulation/probability_support.py` | Existing | Valid-support handling and optional probability floor | Reuse existing normalization and epsilon logic |
| `simulation/config.py` | New | Typed, validated simulation and sensor parameters | `SimulationConfig`, `SensorConfig`, `RegionConfig` dataclasses |
| `simulation/state.py` | New | Mutable episode state and immutable event payloads | `SimulationState`, `ObservationEvent`, `MovementEvent` |
| `simulation/movement.py` | New | Coordinate conventions, transit path generation and distances | `path_to_entry(...)`, `segment_length(...)`, `iter_transit_steps(...)` |
| `simulation/pathfinding.py` | Proposed extension | Obstacle-aware transit and connecting sweep segments | A* with explicit connectivity and no corner cutting |
| `simulation/region_sweep.py` | New | Partition grid into regions and generate coverage path | `partition_regions(...)`, `generate_sweep_path(region, ...)` |
| `simulation/observation.py` | New | Sample positive/negative sensor outcomes using detection model | `sample_observation(target_cell, pose, rng, model)` |
| `simulation/simulator.py` | New | Orchestrate episode loop, budget, strategy and belief updates | `run_episode(config, target_map, initial_belief, strategy, seed)` |
| `simulation/results.py` | New | Store episode metrics / logs and export CSV or JSON | `EpisodeResult`, `summarize_episode(...)` |
| `search_strategies/base_strategy.py` | New | Shared strategy interface and deterministic tie-breaking | `select_region(state, regions)`, `on_region_completed(state)` |
| `search_strategies/fixed_ranked.py` | New | Fixed ordering by initial regional probability; cycle after full list | `FixedRankedStrategy` |
| `search_strategies/adaptive_greedy.py` | New | Choose largest current belief mass after each sweep, revisits allowed | `AdaptiveGreedyStrategy` |
| `belief_map_updating/` | Existing | Sequential negative-observation Bayesian updating | Provide adapter if existing function signatures differ |
| `heatmap_corruption/` | Existing | Construct incorrectly specified initial beliefs | Start with spatial displacement |
| `unittests/test_movement.py` | New | Validate paths, distances, discretization, bounds | Pytest tests |
| `unittests/test_region_sweep.py` | New | Validate partition coverage and sweep paths | Pytest tests |
| `unittests/test_observation.py` | New | Validate sensor sampling and zero/one probability cases | Pytest tests |
| `unittests/test_simulator.py` | New | Validate loop, budgets, target detection, belief update sequence | Pytest tests |
| `unittests/test_search_strategies.py` | New | Validate rankings, tie-breaks, revisits and map usage | Pytest tests |
| `unittests/test_results.py` | Optional | Validate metrics, log consistency and serialization | Pytest tests |
| `closed_loop_simulator.md` | This document | Design decisions, responsibilities, contracts, tests | Update before or during implementation |

A CLI runner such as `run_simulation.py`, experiment sweeps, plots, multi-UAV support, and RL/HRL policy interfaces can be added **after** the first deterministic end-to-end episode works.

## 5. Proposed core data contracts

- **Grid cell:** `(row, col)` with 0-based integer indices. Array access is `[row, col]`; world position maps consistently to these indices.
- **Probability map:** `numpy.ndarray` shape `(H, W)`, floating-point, finite, nonnegative, zero outside valid support, normalized to 1 on valid cells unless a documented existing helper uses lazy normalization internally.
- **Region:** immutable record of `id`, bounds (`r0:r1`, `c0:c1`), valid cells, and entry point. Ensure regions partition the intended search area without overlaps.
- **Episode state:** UAV position; remaining and consumed travel budget; current belief; initial belief; true target cell (internal to simulator, never exposed to strategy); current region; detection flag; event counts and logs.
- **Observation event:** observation position; footprint; detection probability under the true target location; detected flag; monotonically increasing sequence index; traveled distance at event.
- **Strategy view:** expose UAV position, initial/current **permitted** belief, region geometry and visit history; never expose true target location or ground-truth distribution.
- **Episode result:** detected; distance-to-detection or budget-used; regions started/completed; observation count; route; optional belief snapshots; termination reason.

**Encapsulation rule:** Do not pass the entire omniscient simulation state to a strategy if it contains hidden truth; use a restricted `StrategyObservation` / read-only view. This avoids target-information leakage, which is especially important for future RL experiments.

## 6. Sensor and Bayesian update

At each observation event, define `P_D(x | a_t)` as the probability of detecting a target at cell `x` given UAV action/pose `a_t`, including footprint and terrain-specific detectability if available. A detection is sampled as Bernoulli with probability `P_D(x_true | a_t)`.

For a negative observation, update **every cell that is affected by that observation**:

\[
\tilde b_{t+1}(x) = b_t(x) [1 - P_D(x \mid a_t)],\qquad
b_{t+1}(x) = \frac{\tilde b_{t+1}(x)}{\sum_z \tilde b_{t+1}(z)}.
\]

All unaffected cells have `P_D=0` for that event, so their unnormalized weight remains unchanged. Use the existing Bayesian updating and lazy normalization implementation where applicable. Deal explicitly with a zero normalizer instead of silently dividing by zero. Probability support epsilon is a *pre-episode initial-belief choice* unless an additional support-recovery model is explicitly introduced later.

## 7. Geometry, sweeps and budgeting

- Use Euclidean distance between successive *continuous path coordinates* for budget consumption; do not charge a second cost merely because a sampled observation occurs.
- The requested discretization rule applies when mapping continuous line samples into cells. Define a deterministic mapping in `movement.py` and unit test it. Avoid accidentally charging both the Euclidean segment length and the full length of its discretized cell path.
- Choose a reproducible region sweep pattern, initially a serpentine/boustrophedon pattern across valid search rows; define cell spacing and observation cadence explicitly.
- Travel to a region and travel through it both consume the budget. A mission may terminate **mid-travel or mid-sweep**.
- Maintain distinct target-valid and UAV-traversable masks. When invalid_cells_as_obstacles is enabled, invalid target cells also block travel. Never silently ignore blocked cells.
- Do not assume each path cell is a fully independent observation unless sensor cadence explicitly says so.

## 8. Strategy definitions for the first simulator

**Fixed ranked region coverage** (`fixed_ranked.py`): Sum the *initial* belief over each region, sort descending, resolve ties deterministically using geometric proximity and surrounding mass, visit all regions in that ordering, then cycle again. The fixed strategy may still record negative observations and detects the target, but route choice remains fixed and never uses updated belief.

**Adaptive greedy region selection** (`adaptive_greedy.py`): Upon completion of each region sweep, sum the *current posterior* across each region and choose the highest probability region. Immediately revisiting a region is permitted, as agreed. Tie-breaking favors nearest top-left entry and then surrounding regional mass. This can intentionally resweep high-probability regions, making it a meaningful contrast to fixed cycling.

Keep future S1-S7 policies, revisit-threshold heuristics, and RL/HRL policies out of the minimal first build. They can implement the common strategy interface after the baseline is tested.

## 9. Validation / acceptance tests

1. **Deterministic sensor:** `P_D=1` detects a target when its footprint contains that cell, `P_D=0` never detects, with controlled RNG.
2. **Bayesian update:** One negative observation matches a hand-calculated posterior; unaffected cells preserve *unnormalized* weights and all posterior weights sum to 1.
3. **No impossible observations:** The target is not detected outside the footprint; observations use the true target cell, not the highest-belief cell.
4. **Spatial support:** Invalid cells are excluded as target hypotheses. A support-zero true target is possible under a corrupted belief; this case must not crash the simulator.
5. **Region coverage:** Every intended valid cell belongs to exactly one region; edge regions do not go out of bounds.
6. **Pathing:** Start at center, use deterministic discretization and reach the selected entry; exact distances match simple manually computed examples.
7. **Budget:** All movement is counted once; travel is never allowed to overshoot the budget; mid-sweep termination is logged.
8. **Strategy correctness:** Fixed policy retains its original order; adaptive policy uses the updated posterior; strategy cannot inspect hidden truth.
9. **Revisits:** Multiple visits to same region work without fixed maximum; fixed policy cycles after full coverage.
10. **Reproducibility:** Same config, sampled target and RNG seed yield same event trace and metrics.
11. **No-free-progress:** No nonterminating loop when movement or observations do not advance state; handle degenerate zero-length paths.
12. **End-to-end smoke test:** Small 4x4 or 8x8 grid, deterministic target and observations, known path, correct expected termination.

## 10. Implementation sequence

**Milestone A: Deterministic geometry (no sensor yet).** Implement `config.py`, minimal `state.py`, `movement.py`, `region_sweep.py`, and their tests. Validate one route and the budget.

**Milestone B: Physical observations.** Integrate `detection_model.py`, implement `observation.py`, test hit/miss on a known stationary target.

**Milestone C: Simulator loop and result trace.** Implement `simulator.py`, `results.py` and tests using a trivial deterministic region-selection stub.

**Milestone D: Policies and belief.** Implement common strategy interface, fixed ranked, adaptive greedy. Connect existing sequential Bayesian updating and support helper. Compare policies on the same seeded episode.

**Milestone E: Experiment readiness.** Integrate one synthetic Gaussian-mixture ground truth and spatial displacement corruption. Add a small runner and inspect a full execution log before scaling to many seeds.

## 11. Decisions to resolve before implementation

| Decision | Suggested initial default | Why it matters |
|---|---|---|
| Observation cadence | One observation per visited sweep cell and per visited transit cell | Avoid duplicate sensing at transit/sweep boundaries |
| Sensor footprint | Reuse existing detection model footprint | Prevent conflicting definitions of detection |
| Sweep style | Row-wise lawnmower (serpentine), starting at accessible top-left entry | Simple, reproducible first baseline |
| Invalid cells | Separate target-valid and UAV-traversable masks; configurable invalid_cells_as_obstacles (proposed default False) | Masking search probabilities must not implicitly define UAV obstacles |
| Region partition interpretation | `m` rows x `m` columns of regions | Clarifies earlier `m x m` statement |
| Physical movement representation | Euclidean segments with deterministic cell-coordinate samples | Reconciles continuous distance and discrete sensing |
| Belief updates for fixed policy | No updates needed for route decisions; optionally log a shadow posterior separately | Ensures fair and interpretable comparisons |
| Detection on transit | Enabled by default; proposed default also updates belief during transit for adaptive strategies | Use all negative evidence while keeping region selection at sweep boundaries |
| Belief snapshots | Save at region completions, plus optional per-observation tracing | Avoid massive memory / output files |
| Zero-likelihood posterior | Explicit failure status / model inconsistency, not silent reset | Protect mathematical correctness |

## 12. Scope boundary

Phase 4 ends when one complete search episode runs with reproducible movement, sensing, optional sequential Bayesian belief updates, strategy-driven region selection, budget handling, and a result log. Large experiment grids, visualization dashboards, performance optimization, trained RL policies and multi-UAV coordination are follow-on phases.

## 13. Revised observation and obstacle contracts

- `detect_during_transit=True` by default (agreed transit sensing).
- `update_belief_during_transit=True` proposed default; can be disabled independently. Reject updating on transit when transit sensing is disabled. Fixed-prior policies never update their operational belief.
- Observe once per visit during lawnmower coverage and, when enabled, during transit. The entry cell shared by both path segments receives only one observation; classify it as sweep so it is always eligible for updating. Re-entering a cell later is a new visit. Do not observe twice just because a path segment changes.
- Keep the selected region until sweep completion, detection, budget exhaustion or an explicit routing failure. Transit observations do not trigger replanning in the first experiment.
- `invalid_cells_as_obstacles=False` is a proposed default. Separate target validity from UAV traversability. Never infer obstacles solely from zero belief values.
- Obstacle-free routing is implemented first. Obstacle mode must explicitly reject unsupported configurations until obstacle-aware pathfinding and coverage are implemented and tested. A* is proposed for detours; region entry may change if the top-left cell is blocked. Handle unreachable regions without deleting their target probability mass.
- Add tests for transit hit, transit miss with updates enabled/disabled, fixed-policy invariance, shared entry observation, blocked routes, detour cost, unreachable entry, and inaccessible map center. Specify behavior for a blocked center before enabling obstacle mode.
- Assumption for the initial sensor model: repeated observations are conditionally independent given target location and UAV pose.
