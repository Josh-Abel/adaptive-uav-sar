# SAR closed-loop simulator: implementation checkpoint

**Project:** Research with Prof. Franz Kurfess, Game Plan 2, Phase 6, Step 6.12 complete.
**Checkpoint:** 2026-12-12. All 834 local regression tests passed; full controlled execution and final audit passed. Step 6.13 next.

This is a handoff for a fresh chat. The actual Python files are authoritative for implemented interfaces; this document supersedes older proposals in `closed_loop_simulator.md` when they conflict. Proposed decisions are distinguished from implemented behavior. Do not assume the local repository is identical to the attached files.


## Current handoff (Phase 6 Part 4)

The current repository is `adaptive-uav-sar`, with package `adaptive_uav_sar/` and root `unittests/`. Historical `my_experiments` and SAREnv commands below are retained as historical evidence, not current commands. Use `python -m adaptive_uav_sar.run_simulation` and `python -m unittest discover -s unittests -p 'test_*.py' -v` from the repository root, in a Python >=3.10 environment. See Section 12 and [experimental_design.md](experimental_design.md) for the approved protocol; they supersede earlier experimental defaults and the historical next-task/attachment guidance. Actual current source is authoritative for implemented interfaces. Phase 5 is treated as closed for workflow progression by the move to Phase 6; the current standalone repository has a verified 646-test local regression. See the final Step 6.8 validation and Step 6.9 handoff at the end of this file. Historical checkpoints below are preserved as historical records.

## 1. Research objective and agreed design

Investigate whether sequential Bayesian search can recover from a misspecified initial probability map, compared with fixed-prior search under equal sensor and movement assumptions. Start with one UAV and a stationary missing person. Multi-UAV and RL/HRL are possible extensions, not requirements for the first simulator.

- Distinguish ground-truth distribution P*, sampled true target cell, corrupted initial belief b0, and evolving belief bt. Sample the stationary target once per episode from P*; do not sample from the corrupted prior.
- First controlled experiment: parameterized Gaussian mixture as truth, spatial displacement as initial corruption. Other existing corruption families: incorrect confidence and incorrect relative weighting. SAREnv maps later.
- Coordinates are zero-based `(row, column)`, NumPy `[row, col]`; shape `(height, width)`.
- UAV starts at map center `(H//2, W//2)` unless configured otherwise. Initial budget 20,000 cell-distance units, including transit and sweep. No observation cost in the initial distance-only model.
- Partition into m x m rectangular regions; top-left entry; horizontal lawnmower sweep. Select a region only after a complete sweep; remain committed during transit. Revisits allowed without a fixed cap (guard against zero-cost infinite loops).
- One sensor observation at each visited sweep cell; transit sensing enabled by default. Transit negative updates configurable, currently default True. Fixed-prior strategies never update their operational belief. Do not double-observe shared entry: classify the entry observation as sweep. Returning later is a new visit. Initial occupancy is sensed after the first region selection, as transit unless already at the selected entry (then sweep); transit sensing settings apply.
- Sequential Bayesian negative updates only; no batch updates. Given pose/action a and target cell x, P_D(x|a) is sensor likelihood. Sample hit with P_D(x_true|a). On miss, unnormalized weight w'(x)=w(x)(1-P_D(x|a)); normalized belief b'(x)=w'(x)/sum(w'). Unaffected cells have P_D=0. Repeated observations assumed conditionally independent given target and pose. Hit terminates search. Explicitly handle zero normalizer using existing implementation contract; do not silently invent a fallback.
- Probability floor epsilon is total mass assigned to initially unsupported valid cells, not mass per cell; default 0 (off). Applied once inside state initialization through the existing probability support code. The runner supplies a normalized, masked prior and must not independently reapply the configured floor. Do not infer invalidity from zero prior; distinguish target validity and UAV traversability.
- Obstacles configurable; A*, reachability, obstacle-aware lawnmower, accessible-region strategies and movement execution are implemented. Closed-loop integration is implemented in Step 14.5. Unreachable target mass must not be erased.
- Search strategies: fixed ranked coverage (initial regional masses, cycle after full list) and adaptive greedy (current regional masses, choose again after each sweep, revisits allowed). Tie-break: nearest top-left entry then larger surrounding regional mass, then deterministic fallback (implemented convention: eight neighbors, exact equality, smallest ID fallback; provisional research choices). Keep hidden target and true-target detection probability away from ALL policies, including non-RL. User prefers deferring a separate AgentState until useful; implemented a restricted immutable StrategyView, with no reference to privileged state.

## 2. Files and implementation order

Root: `SAREnv/my_experiments/`. Use Python >=3.10, NumPy, standard-library unittest. Run modules with `python -m my_experiments.simulation.<module>` from SAREnv. Keep tests in `unittests/`, not simulation. Add readable comments (especially mathematical logic), type hints, concise docstrings, and a brief comment in each test explaining what it tests. Avoid redundant state or needless abstraction.

| Step | File | Status |
|---|---|---|
| 1 | simulation/config.py | Implemented |
| 2 | simulation/state.py | Implemented |
| 3 | simulation/movement.py | Implemented |
| 4 | simulation/region_sweep.py | Implemented; milestone 1 |
| 5 | simulation/observation.py | Implemented |
| 6 | belief_map_updating/belief_integration.py | Implemented; milestone 2 |
| 7 | search_strategies/base_strategy.py | Implemented |
| 8 | search_strategies/fixed_rank.py | Implemented; uses shared region_ranking.py |
| 9 | search_strategies/adaptive_greedy.py | Implemented; milestone 3 |
| 10 | simulation/results.py | Implemented |
| 11 | simulation/simulator.py | Implemented |
| 12 | run_simulation.py | Implemented for obstacle-free and obstacle-aware experiments; optional visualization exports |
| 13 | simulation/pathfinding.py | Implemented and tested |
| 14.1 | simulation/pathfinding.py reachability | Implemented and tested |
| 14.2 | simulation/region_sweep.py obstacle extension | Implemented and tested |
| 14.3 | search_strategies/base_strategy.py, fixed_rank.py, adaptive_greedy.py | Implemented and tested |
| 14.4 | simulation/movement.py integration | Implemented and tested |
| 14.5 | simulation/simulator.py, results.py, movement.py and integration tests | Implemented; 117 available tests passed |
| 15 | plots/plot_simulation.py; unittests/test_plot_simulation.py | Implemented (15.1-15.5); 46 visualization tests passed |
| 16 | unittests/test_simulator.py; unittests/test_plot_simulation.py | Complete (16.1-16.6); 50 simulator and 47 visualization tests; 365 full local tests passed |
| 17 | initial sanity-check experiment | 17.1-17.5 complete; 17.6 complete; 381 local tests passed |

Phase 3 existing files: `simulation/detection_model.py`, `simulation/probability_support.py`, sequential Bayesian updating and lazy normalization code, their tests and `benchmarks/` benchmark. The detection and probability support APIs were inspected and reused in Part 2; see section 4. Reuse existing functionality, not duplicate it. Heatmap corruption code lives in `heatmap_corruption/`.

## 3. Implemented interfaces (verified against attached source)

### config.py

Frozen dataclass `SimulationConfig`:

| Field | Default |
|---|---|
| search_budget | 20_000.0 |
| start_position | None |
| regions_per_axis | 10 |
| sweep_pattern | 'lawnmower' |
| detect_during_transit | True |
| update_belief_during_transit | True |
| invalid_cells_as_obstacles | False |
| probability_floor | 0.0 |
| random_seed | 42 |
| belief_snapshot_interval | None |
| snapshot_after_sweep | True |

`__post_init__()` validates settings, including transit updating requires transit detection, probability floor in [0,1), snapshot interval positive integer or None. `validate_for_map(map_shape)` checks dimensions, region count and starting position. `resolve_start_position(map_shape) -> tuple[int,int]` returns configured start or center. Sensor footprint/P_D settings intentionally remain with detection model, not duplicated in config. Small demo maps require explicitly reducing regions_per_axis.

### state.py

Aliases: `Cell = tuple[int,int]`; `Phase = Literal['transit','sweep']`.

`SimulationState(config, initial_belief, target_position, target_valid_mask=None, uav_traversable_mask=None)` mutable dataclass. Initial belief must be finite, nonnegative, normalized 2D map (sum tolerance 1e-8), with exact zero outside target-valid cells. Both masks Boolean matching shape; default all True; invalid_cells_as_obstacles intersects traversability with target validity. Target must be valid, start traversable. Prior and masks are copied and read-only. The configured probability floor is applied once after validating the input prior and masks, before storing initial_belief and creating BeliefMap. Region labels are built once using partition_regions (local import avoids circular imports).

Dynamic attributes: `position`, `belief_map` (BeliefMap, sole mutable posterior representation), `distance_traveled`, `detected`, `current_region`, `regions_started`, `regions_completed`, `movements`, `observations`, `belief_history`. Derived properties: `remaining_budget`, `observation_count`, `trajectory`, `belief_logging_enabled`, `current_belief` (property returning a newly materialized normalized ndarray; no setter).

Methods:
- `current_region_probabilities() -> dict[int, float]`: uses cached regional masses, includes all region IDs, zero for regions with no valid target cells. O(m²), no full-map materialization.
- `record_movement(destination, distance, phase) -> None`: updates position and distance, appends event; validates budget and destination. Path geometry is movement module's responsibility.
- `record_observation(detection_probability, detected, phase) -> None`: appends event and sets detected flag. Probability is the true-target detection probability, private to simulator. Rejects impossible deterministic outcomes, disabled transit observations, observations after detection. Allows sensing at final reachable cell even with zero remaining budget. No Bayesian update here.
- `start_region(region_id)`: called before transit; sets active region and logs selection; rejects another active region, detected or exhausted mission.
- `complete_region()`: called only after full coverage; logs completion, saves sweep snapshot if enabled, clears active region. Does not itself verify physical completion.
- `record_belief_after_observation()`: call after recording observation AND applying any appropriate Bayesian update. Captures interval snapshots every k observations (including transit); does not count movements. Avoids duplicate interval snapshot at same count.
- `record_final_belief()`: call at termination, even if partial sweep. Idempotent when final is last snapshot.

Immutable event dataclasses:
- `MovementEvent(start, end, distance, total_distance, phase)`.
- `ObservationEvent(index, position, phase, detection_probability, detected, total_distance)`; index zero-based, no footprint currently stored.
- `BeliefSnapshot(observation_count, position, total_distance, region_id, completed_sweeps, reason, belief)`; reason initial/interval/sweep/final. Read-only independent ndarray copy. Initial/final snapshots when either logging trigger enabled. Coincident sweep and interval snapshots retained separately. No full map copied after every observation unless configured.

Lazy normalization is connected. Materialize normalized map only for snapshots or consumers that require it. Do not mutate or assign current_belief; use BeliefMap.update_failure for actual updates. Snapshot lookup now stops when it reaches older observation counts. 200x200 float64 map = 320 KB; 20,000 snapshots = 6.4 GB, so default sweep-only logging is sensible.

### movement.py

`MovementStep(start: Cell, end: Cell, distance: float)` frozen dataclass; neighboring cells (8-connectivity), positive finite distance.

- `segment_length(start, end) -> float`: Euclidean distance via hypot.
- `path_to_entry(start, destination, map_shape) -> list[Cell]`: excludes start, includes destination; identical endpoints return empty list. Let n=max(abs(dr),abs(dc)); sample continuous segment at i/n for i=1..n. Snap each coordinate upward using exact integer ceiling; fallback lower if out of bounds. Example (0,0) -> (2,4): [(1,1),(1,2),(2,3),(2,4)].
- `has_obstacles(state) -> bool`: checks effective UAV mask via not np.all(mask), not configuration flag or belief. `require_obstacle_free(state)` now rejects only actual blocked cells. Used by the legacy sweep planner, not the simulator. All-True effective masks are accepted regardless of the configuration flag.
- `iter_transit_steps(state, destination) -> Iterator[MovementStep]`: if has_obstacles(state), locally imports astar_path (avoids circular import), yields its grid steps, raises TransitRouteError(RuntimeError) on None. Otherwise calls path_to_entry, then lazily yields movement objects. For unobstructed maps, cost for each sample interval is difference of cumulative continuous distances, total hypot(dr,dc), NOT staircase length. Example above: four steps of sqrt(20)/4. Does not modify state. Generator begins execution on first iteration.
- `execute_step(state, step, phase) -> bool`: executes ONE step, validates phase, expected start, budget, bounds and local traversability; returns False on detected/insufficient budget (no partial movement), raises for invalid inputs; allows 1e-9 tolerance on budget equality, delegates recording to state. No sensing here. Step 14.4 removed the obstacle-config rejection; existing local collision checks validate start, end and both side cells for diagonals. The executor trusts planner-supplied positive distance because continuous transit costs differ from grid edge lengths.

Design reason: transit, sweep and A* produce a common MovementStep consumed by shared executor; simulator can interrupt after any observation. Transit currently materializes an O(n) cell list then yields steps (linear time, extra list memory). User noted overhead; optional future lazy transit generator, preserve path_to_entry for debugging. Sweep already lazy.

### region_sweep.py

`Region(id, r0, r1, c0, c1)` frozen dataclass, positive dimensions, nonnegative integer bounds. Upper bounds EXCLUSIVE. Properties `entry=(r0,c0)`, `shape=(r1-r0,c1-c0)`, `cell_count=height*width`, `slices=(slice(r0,r1),slice(c0,c1))`. Single cell example Region(0,0,1,0,1) has shape (1,1), cell_count 1. Verified source formula is correct; confirm local copy if different.

- `partition_regions(map_shape, regions_per_axis) -> list[Region]`: m<=min(H,W), row-major ID i*m+j. For axis length L, q,remainder=divmod(L,m); boundary i*q+min(i,remainder). First remainder groups get extra cell; complete nonoverlapping partition.
- `region_probability_masses(belief, regions) -> np.ndarray`: sums `belief[region.slices]` in supplied region order, validates finite nonnegative 2D map and bounds; does not normalize. Complete partition of normalized map sums to 1. Current implementation scans full array for validation then sums all regions; both implemented strategies use cached state.current_region_probabilities() via the restricted view instead.
- `iter_sweep_cells(region) -> Iterator[Cell]`: yields all cells including entry; alternates horizontal direction based on local row parity.
- `generate_sweep_path(region) -> list[Cell]`: list wrapper for debug/plotting/tests, not needed in live simulation.
- `iter_sweep_steps(state, region) -> Iterator[MovementStep]`: requires obstacle-free map and current position at entry. Excludes entry (already reached), yields unit-distance horizontal/vertical movements. Sweep distance h*w-1; no full path list. Single-cell region yields no movement, still needs entry observation.

Obstacle-aware additions (Step 14.2):
- `iter_reachable_sweep_cells(region, reachable_mask) -> Iterator[Cell]`: filters original lawnmower order using episode-wide BFS reachability, validates Boolean nonempty 2D mask and region bounds.
- `reachable_region_entry(region, reachable_mask) -> Cell | None`: first reachable lawnmower cell, None if no reachable cells.
- `iter_obstacle_sweep_steps(start, region, uav_traversable_mask, reachable_mask) -> Iterator[MovementStep]`: requires start at reachable entry, excludes entry, validates masks/shape and regional consistency. Local planned coverage set starts with entry. For each not-yet-covered reachable destination, call astar_path on full traversability grid (adjacent fast path included). Yield each movement, then mark in-region endpoints covered when generator resumes. Detour visits to future destinations avoid redundant scheduled trips; real revisits still yielded. Only one detour is materialized at a time. Caller MUST execute and sense entry and each yielded step before resuming; stop on detection, unaffordable movement or error. Planned coverage is not actual observation history. `SweepRouteError(RuntimeError)` on unexpected None route; invalid arguments raise ValueError.
- Original obstacle-free functions unchanged; legacy iter_sweep_steps still calls require_obstacle_free. Step 14.5 implements actual coverage accounting in the simulator.

Python for/else in demos: else runs if loop exhausts normally without break, including empty loop. `complete_region()` must only follow actual full coverage including entry sensing. A successful detection on the final sweep cell counts as completed in the current simulator. Demo currently geometry-only, not an actual search.

## 4. Part 2 implemented interfaces

### detection_model.py and probability_support.py (unchanged)

- `DetectionModel(P_D=0.8)` frozen dataclass, validates P_D in [0,1]. Single-cell footprint; no false positives. `detect(observed_cell, target_cell, rng)` samples only when cells coincide, including P_D=0 or 1 (one RNG draw at target, none elsewhere). `negative_likelihood(observed_cell, candidate_cell)` returns 1-P_D at observed cell and 1 elsewhere.
- `BeliefMap(prior, valid_mask=None, region_ids=None, *, reconcile_every=4096, rescale_threshold=1e-100)` maintains weights, cached total and optional regional sums. `update_failure(cell, P_D)` returns conditional likelihood Z; ordinary update O(1), occasional full-map reconciliation/rescaling. Invalid target cells rejected. `ImpossibleObservationError` leaves posterior unchanged. `probability(cell)` O(1), `normalized_map()` O(HW), `region_probabilities()` returns dict of valid-support labels. No need to rewrite these methods.
- `explicit_update(belief, cell, P_D, valid_mask=None)` full-map reference for tests.
- `apply_probability_floor(prior, epsilon=0.0, valid_mask=None)` allocates total epsilon across valid zero cells. `preprocess_prior` also supports optional cutoff; state only applies configured floor, not cutoff.

### simulation/observation.py

- Frozen `ObservationResult(cell: Cell, phase: Phase, detected: bool, P_D: float)` contains sensor likelihood parameter, NOT actual hidden-target hit probability.
- `observe(state, sensor, rng, phase) -> ObservationResult | None`: validates phase and rejects sensing after detection before consuming RNG. Returns None for disabled transit sensing. Calls existing sensor.detect and logs exactly once using state.record_observation(true_pd, detected, phase). true_pd is sensor.P_D at target, zero elsewhere; private event data. Returned P_D is always sensor.P_D. Allows sensing at zero remaining movement budget. No Bayesian update, snapshots or movement. Caller owns cadence and RNG (one generator per episode).

### belief_map_updating/belief_integration.py

- `observe_and_update(state, sensor, rng, phase, *, updates_belief: bool) -> ObservationResult | None`: calls observe once, returns None if no sensing. On miss, updates only if strategy permits, phase is sweep or transit updating enabled, and observed cell is target-valid. Calls `state.belief_map.update_failure(result.cell, result.P_D)`; no full map allocation in ordinary update. Calls state.record_belief_after_observation after eligible update (also for hits and fixed-prior observations). No snapshot hook if observation disabled or update raises. ImpossibleObservationError propagates; physical event remains recorded, posterior unchanged. Simulator catches this explicitly and terminates with IMPOSSIBLE_OBSERVATION.
- Use observe_and_update instead of observe in simulator, not both. Fixed strategies set updates_belief=False. Valid cells with zero belief remain valid; target-invalid traversable cells still receive physical observations but updates are skipped because their likelihood is uninformative.
- Tests: test_observation.py and test_belief_integration.py. Updated test_state.py replaces direct ndarray mutations with real BeliefMap updates in three tests (belief independence, interval snapshots, snapshot independence).

## 5. Part 3 implemented interfaces (verified against generated source)

### search_strategies/base_strategy.py

- Frozen `StrategyView(position: Cell, regions: tuple[Region, ...], region_probabilities: Mapping[int, float], remaining_budget: float, completed_sweeps: int, accessible_region_ids: frozenset[int] | None = None)`. Copies the probability dictionary into a MappingProxyType; geometry is a tuple of frozen Region objects; position is a tuple. Accessibility becomes a nonempty immutable frozenset subset of canonical integer IDs; None defaults to all regions. No full belief, masks, observation events, RNG, target or SimulationState reference. This is an information boundary for normal policy code, not a Python security sandbox.
- `build_strategy_view(state, regions: Sequence[Region], *, accessible_region_ids: frozenset[int] | None = None) -> StrategyView`: simulator-side adapter. Rejects an active region, successful detection or zero remaining budget. Uses cached normalized regional masses, including zero-support regions. Checks supplied geometry/order against canonical partition_regions. O(K) for K=m² regions; no full-map normalization. Derives completed_sweeps from len(state.regions_completed). Geometry validation currently reconstructs the canonical partition per decision. Simulator must explicitly pass precomputed accessible IDs for obstacle-aware runs; adapter does not run BFS.
- `BaseStrategy(ABC)`: abstract property `updates_belief -> bool`, abstract `select_region(view) -> int`, default no-op `reset(initial_view) -> None`. Reset once per episode before sensing/movement; simulator validates returned region ID. No completion callback or duplicate counter. Repeated selection from identical views must not advance the fixed schedule.

### search_strategies/region_ranking.py

- `region_ranking_key(view) -> Callable[[Region], tuple[float, float, float, int]]`: validates complete square partition IDs 0..K-1, uses row-major coordinates via divmod(id,m). Key is (-regional_mass, Euclidean distance to entry, -surrounding_mass, region_id). Surrounding mass uses math.fsum of up to eight neighbors (including diagonals, excluding candidate, no wraparound). Reuses movement.segment_length.
- Exact floating-point comparison, no tie tolerance. These implemented defaults are provisional, not a new research assumption to silently change. Fixed ties evaluated at initial position/masses; adaptive ties at current position/masses. All accessible regions remain eligible regardless of zero probability; ranking still uses full partition and full regional masses, including inaccessible neighbors. Distance tie-break still uses geometric top-left, not alternative entry. No distance penalty except tie-breaking.

### search_strategies/fixed_rank.py (actual filename, not fixed_ranked.py)

- `FixedRankedStrategy(BaseStrategy)`: updates_belief=False; read-only `ranking` tuple of IDs. `reset(initial_view)` requires completed_sweeps == 0, filters to accessible IDs then sorts once using shared key, overwrites old ranking. `select_region(view)` raises RuntimeError if not reset; otherwise returns ranking[completed_sweeps % len(ranking)]. Defensive check rejects selection if selected ID is no longer accessible. O(K + A log A) initialization, O(1) selection, O(A) persistent ranking for A accessible regions. S2 and S7 share this policy; state/runner determines initial support. Use the latest refactored fixed_rank.py from the adaptive greedy step, not the older version with duplicated ranking code.

### search_strategies/adaptive_greedy.py

- `AdaptiveGreedyStrategy(BaseStrategy)`: updates_belief=True; inherited no-op reset. `select_region(view)` returns minimum shared ranking key over accessible regions only. O(K) decision, O(1) persistent policy state. All accessible regions considered, including last completed; no revisit cap, threshold or travel-cost objective. S1/S3/S4/S5 use the same policy with different initial beliefs. The strategy itself never performs Bayesian updates.
- At the Phase 4 checkpoint, S6 conventional coverage and optional threshold/RL policies were not implemented (S6 strategy subsequently authored in Step 6.6; see Section 13). The baseline comparison can begin with S2/S3. Simulator orchestration is now implemented (section 6).

## 6. Part 4 implemented interfaces (verified against generated source)

### simulation/results.py

- `TerminationReason(str, Enum)`: DETECTED, BUDGET_EXHAUSTED, IMPOSSIBLE_OBSERVATION, NO_PROGRESS, ROUTE_FAILURE (lowercase string values). ROUTE_FAILURE = 'route_failure'.
- Frozen `SimulationResult.from_state(state, termination_reason, *, strategy_name, sensor)` validates consistency with detection flag and requires final snapshot when logging enabled. Does not mutate state or normalize a full map. Copies history containers into tuples, shares existing frozen events and read-only arrays; no mutable state reference.
- Stores strategy_name, config, sensor, termination_reason, target_position, final_position, distance_traveled, interrupted_region, bayesian_update_count, final_target_probability, initial_belief, target_valid_mask, uav_traversable_mask, movements, observations, regions_started, regions_completed, belief_history.
- Derived properties: success, distance_to_detection (None on failure), remaining_budget, transit_distance, sweep_distance, observation_count, trajectory, completed_sweeps, region_revisits, immediate_revisits, unique_regions_completed, unique_valid_cells_observed, coverage_fraction, initial_target_probability, initial_zero_support_count, target_probability_history, final_belief. Coverage is unique observed target-valid cells divided by all target-valid cells, not traversed cells. Revisit metrics count region selections, not necessarily completed sweeps. Target probability history uses existing snapshots (observation count, distance, probability). Final belief is None when logging disabled; final target probability still available through O(1) BeliefMap.probability. Zero support is measured after flooring.
- `summary() -> dict` provides scalar metrics for exports. Hidden target and result records are analysis-only; never expose to policies. Unsuccessful distance-to-detection is not imputed at budget; distinguish budget censoring from abnormal termination.

### simulation/simulator.py

- Frozen `Simulator(config, sensor, strategy, strategy_name=None)`; public `run(initial_belief, target_position, *, target_valid_mask=None, uav_traversable_mask=None) -> SimulationResult` unchanged. Creates fresh state and seeded RNG. Computes BFS once only for genuinely blocked maps; `reachable=None` on open maps. Precomputes dictionaries `entries` and `counts` for accessible regions and `accessible=frozenset(entries)`. Passes accessible IDs to initial and subsequent restricted views. Validates Python integer ID, range and accessibility; invalid custom selection raises ValueError.
- `_search_region(state, region, rng, entry, required_count, reachable) -> TerminationReason | None`: uses effective entry for transit, checks arrival, senses initial occupancy once and shared entry once as sweep. Chooses legacy `iter_sweep_steps` for open maps and `iter_obstacle_sweep_steps` otherwise. Executes each movement through existing executor. Local `covered` set and nested `sense_sweep()` count only observed reachable cells within selected region, after sensing/updating succeeds. Out-of-region detours still sensed and classified sweep; physical revisits update belief but do not increase unique coverage. Detection on final required cell completes region before returning DETECTED. Normal generator exhaustion with incomplete coverage raises SweepRouteError. No persistent new coverage state.
- `_sense(state, rng, phase) -> bool` delegates to observe_and_update with strategy.updates_belief. ImpossibleObservationError caught in run; logged miss and last consistent posterior retained, region incomplete even on final cell. TransitRouteError and SweepRouteError caught as ROUTE_FAILURE, preserving partial history and final snapshot. Other errors propagate.
- Zero-distance guard before start_region uses effective reachable cell count and entry; same last observed position and cumulative distance triggers NO_PROGRESS for one-cell sweep. No forced alternative selection.
- After complete sweep, stop on zero remaining budget or rebuild restricted view from cached masses. Final snapshot before result. Detection takes precedence over exhaustion. No full-map materialization during search with snapshots disabled. No public result metric definitions changed.

### my_experiments/run_simulation.py

- Frozen `TrialResult(ground_truth, corrupted_prior, metadata, results)` holds shared read-only maps and tuple of SimulationResult objects; metadata dict is not deeply immutable.
- `run_trial(ground_truth, config, sensor, *, strategies=('S1','S2','S3'), corruption='spatial_displacement', alpha=.5, mode=None, target_seed=42, corruption_seed=43, weighting_m=4, weighting_k=2, floor_epsilon=.01, confidence_include_zero_cells=False, target_valid_mask=None, uav_traversable_mask=None) -> TrialResult` supports S1/S2/S3/S4/S5/S7, rejects duplicate/unknown strategies and nonzero base config floor. Masks and normalizes truth using target validity only, samples one flattened categorical index from truth and converts to row/col, corrupts once, normalizes corrupted map. S1 gets truth, S4 uniform over target-valid cells, others shared masked corrupted map; S2/S7 fixed, others adaptive; only S5/S7 use replace(config, probability_floor=floor_epsilon). State applies floor once. Each policy gets same target, sensor seed, budget, geometry and other config. Sensor draws only at true target visits, so equal seed pairs draws by target-visit order, not arbitrary path steps.
- Reuses all three heatmap corruption APIs: spatial_displacement(truth, alpha, mode or 'wrap', corruption_seed, renormalize=True); incorrect_confidence(truth, alpha, valid_mask=target-validity mask if confidence_include_zero_cells else None); incorrect_relative_weighting(truth, alpha, m=weighting_m, k=weighting_k, mode=mode or 'max_tv', seed=corruption_seed). Confidence has no mode. Metadata retains corruption_info, seeds, target, map shape, config, sensor, floor epsilon, pre-floor zero count and target probability, whole-map TV = .5*sum(abs(truth-corrupted)). Alpha not comparable across families. Relative weighting uses floor-spaced grid edges, different from simulator partition for uneven dimensions; treat as distinct partitions.
- `summary_rows(trial) -> list[dict]` combines result summaries with scenario identifiers and pre-floor support metrics, marks uses_corrupted_prior. Scenario TV describes shared corrupted map even for S1/S4; not their own operational prior TV.
- `save_trial(trial, output_dir)` requires a new directory, writes summary.csv, metadata.json (nonfinite diagnostics represented as strings), scenario_maps.npz (truth, corrupted prior, target_valid_mask, effective uav_traversable_mask). Full histories and snapshots remain in memory; no disk export of those yet.
- CLI `python -m my_experiments.run_simulation`: defaults 100x100, 5 regions per axis, budget 20,000, P_D=.8, S1/S2/S3, spatial displacement wrap alpha=.5, target/corruption/sensor seeds 42/43/44. Uses existing two truncated Gaussian hotspots, not the proposed configurable three-component mixture. `--truth-npy` or Python API supplies custom truth. Other flags: --strategies, --corruption, --alpha, --mode, --weighting-m, --weighting-k, --confidence-include-zero-cells, --size, --regions, --budget, --pd, --target-seed, --corruption-seed, --sensor-seed, --floor-epsilon, --no-transit-sensing, --no-transit-updates, --no-sweep-snapshots, --snapshot-interval, --output-dir. Additional CLI flags: --target-valid-mask-npy, --uav-traversable-mask-npy, --invalid-cells-as-obstacles, --plots, --animation-frames, --animation-fps, --animation-format. Runner supports independent masks and optional visualization exports. Batch experiments and SAREnv dataset integration remain deferred.

## 7. Part 5 obstacle handling: implemented components and next task

### Steps 13 and 14.1: simulation/pathfinding.py (implemented)

- `octile_distance(start, destination) -> float`: max(dr,dc) + (sqrt(2)-1)*min(dr,dc), admissible and consistent on eight-connected grid with axial cost 1 and diagonal sqrt(2).
- `astar_path(start, destination, uav_traversable_mask) -> list[MovementStep] | None`: [] for valid identical endpoints, None for blocked or disconnected destination, ValueError for malformed mask, invalid coordinates or blocked start. Deterministic heap priority (f, h, cell, g), stale entries skipped, parent reconstruction. Legal adjacent moves returned without heap search. No state, sensing, budget or probability access.
- `_validate_start` reuses state._check_cell; `_iter_neighbors` shared by BFS and A*, permits diagonal only when both orthogonal side cells are traversable, matching executor. No map copy for planning.
- `reachable_cells(start, uav_traversable_mask) -> np.ndarray`: BFS with deque, marks at enqueue, read-only Boolean mask of start component, O(HW) worst case. Static undirected motion means component is invariant throughout episode. Compute once per obstacle-aware episode, not per region or route. No hidden information.
- Steps 14.2-14.4 implemented interfaces are documented in sections 3 and 5 above. Step 14.5 subsequently changed simulator, results and movement guard; config, state, ranking helper, sensor and belief integration remain unchanged.

### Agreed obstacle rules and current design conventions

- Skip fully unreachable regions. Fixed rank cycles through the original ordering restricted to accessible IDs; adaptive selects highest full regional mass among accessible IDs. Preserve the full partition, all masses and original tie-breaking. Never erase or renormalize away inaccessible target probability. Accessible regions may contain inaccessible target mass. Zero probability does not imply an obstacle.
- Alternative entry: first globally reachable cell in original lawnmower order. Blocked initial UAV start still rejected by state; no automatic relocation.
- Sweep all reachable traversable cells within selected region, including target-invalid but traversable cells (physical observation, no Bayesian update on invalid cell). Use A* for next appropriate destination, with direct legal adjacent fast path. Allow detours across whole map; no separate disconnected-region algorithm. Skip later scheduled destinations already observed within current sweep. Reset coverage each sweep. Legitimate physical revisits after leaving a cell remain observations. Classify committed sweep detours, including outside region, as sweep (implemented convention). Out-of-region observations update belief normally but do not count toward selected region coverage. Transit observations before entry do not substitute for sweep coverage.
- Completion means every reachable cell in selected region actually observed during sweep, not every geometric cell or number of steps. Detection at final required cell counts as completed; impossible-observation exception retains incomplete status as before.
- Immediate revisits with movement remain unrestricted. User wants stationary resampling to be possible eventually (especially RL); current distance-only budget permits infinite free observations, so keep existing NO_PROGRESS guard for now, generalize to effective single-cell coverage at current pose with same last observation distance. Future time/sensing cost or observation budget requires explicit research decision, not introduced here.
- Actual blocked mask triggers A* transit for entire map, even if a route does not encounter obstacles. All-True effective mask retains original continuous transit even with config flag enabled. Preserve obstacle-free paths/costs/observations; grid vs continuous transit is a documented modeling difference across obstacle conditions.

### Step 14.5: closed-loop integration (implemented)

Updated six files: simulation/simulator.py, results.py, movement.py; unittests/test_simulator.py, test_movement.py, test_region_sweep.py. Public simulator/result interfaces and metrics preserved except new ROUTE_FAILURE enum member. See section 6 for implementation details. Tests cover BFS once, accessible views, custom selection rejection, alternative entry, detour sensing/revisits, final required-cell detection, partial sweeps/transit, route failures, impossible observations, lazy normalization, unreachable mass retention, and open-grid equivalence. Restored an accidentally merged impossible-observation test as its own method without changing assertions. No runner or plotting changes.

## 8. Validation checkpoint

Part 2 regression: 126 tests across seven suites passed against the generated/attached source in a temporary SAREnv-like package layout on 2026-12-07, not the user's actual repository. The user reported only the original test_state failed locally before the revised tests were provided. That historical uncertainty is superseded by the successful Step 16 full local regressions.

| Suite | Tests |
|---|---:|
| test_config | 21 |
| test_state (revised) | 26 |
| test_movement | 21 |
| test_region_sweep | 19 |
| test_detection_model | 8 |
| test_observation | 14 |
| test_belief_integration | 17 |
| Total | 126 |

Part 3 final regression: 106 tests across six available suites passed (0 failures/errors), as recorded in adaptive_greedy_test_log.txt (0.056 s). This is a previous execution, not a new rerun or confirmation of the local repository. The Part 2 total above is historical and overlaps these suites; do not add the totals.

| Suite | Tests |
|---|---:|
| test_base_strategy | 15 |
| test_fixed_rank | 15 |
| test_adaptive_greedy | 14 |
| test_state | 26 |
| test_region_sweep | 19 |
| test_belief_integration | 17 |
| Total | 106 |

Part 3 tests cover restricted views, cache-only queries, fixed cycles/reset, adaptive response to actual misses, revisits and deterministic tie-breaking. At that checkpoint full simulator integration was untested. Part 4 tests now exercise shared-entry observation exactly once, final-cell detection, partial transit/sweep, positive residual but unaffordable move, zero-distance revisit guard, impossible observations, fixed/adaptive behavior and paired reproducibility.

Part 4 historical execution logs (verified against saved log files; not rerun for this handoff): results step 111 tests passed; simulator step 138 passed; runner step 151 passed, all with zero failures/errors. Counts overlap; do not sum.

| Latest available suite | Tests |
|---|---:|
| test_run_simulation | 13 |
| test_simulator | 27 |
| test_results | 13 |
| test_state | 26 |
| test_movement | 21 |
| test_region_sweep | 19 |
| test_belief_integration | 17 |
| test_base_strategy | 15 |
| Total | 151 |

Latest log: run_simulation_test_log.txt (0.081 s). Tests used temporary SAREnv package layout, not user's local repository. Other suites not available in this historical run. Obstacle tests were added subsequently.

Default matched demo (run_simulation_demo.txt): target (55,67), 100x100, 25 regions, wrap alpha=.5, TV=.7194, budget 20,000. S1 detected at 2481.32 (5 sweeps, 23.68% coverage), S2 at 7946.93 (17 sweeps, 71.93%), S3 budget exhausted at 19999.99 (44 sweeps, 66.90%). Single trial only. Step 15.3 subsequently diagnosed the S3 failure in this specific scenario (see section 9); no general research conclusion.

Run from SAREnv:
```bash
python -m my_experiments.simulation.results
python -m my_experiments.simulation.simulator
python -m my_experiments.run_simulation --help
python -m my_experiments.run_simulation --strategies S2 S3
python -m unittest discover -s my_experiments/unittests -p 'test_*.py' -v
```

### Part 5 validation (historical runs, not rerun for this handoff)

| Milestone | Tests passed | Log / evidence |
|---|---:|---|
| 13 A* | 83 | pathfinding_test_log.txt |
| 14.1 BFS and fast path | 93 | pathfinding_reachability_test_log.txt |
| 14.2 sweep | 106 | region_sweep_test_log.txt |
| 14.3 strategies | 119 | accessible_strategies_test_log.txt |
| Base-strategy assertion correction | 134 | Previous chat execution report |
| 14.4 movement | 140 | movement_integration_test_log.txt (0.174 s, OK) |

Latest reconstructed-package regression comprises 27 movement, 32 region sweep, 26 pathfinding, 27 simulator, 15 base strategy and 13 accessible strategy tests. Counts overlap; do not sum milestone totals. An earlier local log supplied by user showed 288 tests run, 287 passed, one failure in test_base_strategy.test_no_private_fields (old five-field whitelist). Corrected test_base_strategy.py adds accessible_region_ids; no production change. No immediate rerun was supplied at that historical checkpoint; Step 16 later verified the full local suite. After six new movement tests, expected local count is 294 if no other changes; not a confirmed pass. Step 14.5 tests subsequently passed in the reconstructed package (see below).

### Step 14.5 validation (saved log inspected for this handoff, not rerun)

| Suite | Tests passed |
|---|---:|
| test_simulator | 44 |
| test_movement | 27 |
| test_region_sweep | 33 |
| test_accessible_strategies | 13 |
| Total | 117 |

Saved `step_14_5/test_log.txt`: Ran 117 tests in 0.067s, OK. Previous response also reported simulator demo success. Full local regression was not verified at that milestone (now verified in Step 16). If the previous expected local total of 294 was accurate, the updated simulator suite adds 17 tests (27 to 44) and region sweep adds one (32 to 33), giving an estimated 312 tests; verify locally rather than treating this as a confirmed count. Movement count unchanged. Historical milestone totals overlap.

## 9. Part 6: validation and visualization (Steps 15-17 implemented and locally validated)

### Step 15: plots/plot_simulation.py (implemented)

Latest complete module and tests: `step_15_5/plot_simulation.py` and `step_15_5/test_plot_simulation.py` from the visualization chat, to be installed at `my_experiments/plots/plot_simulation.py` and `my_experiments/unittests/test_plot_simulation.py`. The following interfaces were checked against the actual latest generated source during this handoff. Earlier versions are superseded. No simulator, state, policy, belief, or experiment-runner production files were changed in Step 15.

All plots consume completed SimulationResult or TrialResult objects. The standalone plotting demo runs an experiment, but the visualization functions themselves never rerun the search, reconstruct Bayesian updates or mutate results. Ground truth and sampled target diagnostics are post-episode only. Preserve lazy normalization, read-only maps, canonical partition geometry and x=column/y=row with upper origin. Do not infer obstacles from zero belief. Target validity, UAV traversability, reachability and probability are independent concepts. Blocked but target-valid probability is retained. Coverage remains unique observed target-valid cells divided by all target-valid cells. Observation counts include repeated attempts and traversable target-invalid cells. Movement costs come from events, not plotted segment lengths. Final operational belief is not collapsed to a point mass after detection.

#### 15.1 Static overview

- `plot_simulation(result, *, ground_truth=None, shared_scale=True, show_target=True, show_regions=True, show_obstacles=True, show_unreachable=False, probability_overlays=False, trajectory_background=False, observation_phase=None, show_trajectory_order=True, save_path=None, show=True) -> Figure`.
- Six panels: ground truth, initial operational belief, final operational belief, actual trajectory, sensor observation frequency, completed sweep count per region. Missing ground truth/final snapshot gets a placeholder. Shared probability normalization by default; separate count scales. Optional target markers and environment overlays. Summary uses result metrics.
- User explicitly rejected variable-width trajectories and sampled move numbering. Final accepted design uses constant-width/opacity lines, orange dashed transit and blue solid sweep. One orange direction arrow at the midpoint by recorded distance of each nonempty transit; one blue arrow at the first movement of each nonempty sweep. Chronological sweep starts/ends labelled S1/E1, S2/E2, etc., not region IDs. Repeated endpoint labels grouped, interrupted end labelled En*. No transit arrow for zero-distance transit; single-cell sweep has S/E labels but no sweep arrow; interrupted transit before sweep has no sweep labels. `show_trajectory_order=False` hides arrows and sweep labels. Old `trajectory_order_markers` parameter is obsolete.
- `_sweep_boundaries(result, regions, reachable=None)` reconstructs boundaries from ordered selected regions and actual sweep observations, counting unique reachable in-region cells; uses recorded completion status (including impossible-observation behavior). Does not simply group consecutive same-phase events. Used by static plot and animation. BFS may be required for obstacle-aware sweep labeling even when unreachable shading is disabled. No persistent region event log added. Exact selection timestamps are not recorded; do not imply they are. Dense revisits still overlap in static view.
- Common helpers include `_draw_heatmap`, `_setup_map`, `_draw_region_boundaries`, `_draw_environment_masks`, `_draw_position_markers`, `_draw_trajectory`, `_observation_count_map`, `_region_sweep_counts`, `_metric_text`.

#### 15.2 Belief evolution

- `plot_belief_evolution(result, *, max_snapshots=6, snapshot_indices=None, sweep_numbers=None, shared_scale=True, show_target=True, show_regions=True, show_uav=True, show_obstacles=False, show_unreachable=False, save_path=None, show=True) -> Figure`.
- `_select_snapshots` returns references to saved records. Automatic selection preserves initial/final and chooses up to four intermediate records near evenly spaced distance milestones by default; coincident intermediate interval/sweep snapshots prefer sweep metadata; terminal duplicates omitted from automatic intermediates. Explicit zero-based snapshot indices or completed sweep numbers (0=initial) override automatic selection, mutually exclusive, sorted/deduplicated, no implicit endpoints. Requested sweep snapshots must actually exist. `max_snapshots` integer >=2.
- Shared color scale across selected maps, optional individual scales; labels include saved distance, observation count, completed sweeps, UAV position and reason. Disabled logging displays initial map with notice. Never interpolate maps or stack entire history. Default sweep-only logging remains recommended; interval 100 for more detailed replay, interval 1 only for small/debug cases.

#### 15.3 Search diagnostics

- `plot_search_diagnostics(result, *, max_regions=5, region_ids=None, show_target=True, show_regions=True, save_path=None, show=True) -> Figure`.
- Six panels: cumulative valid-cell coverage versus recorded distance (step function); true-target probability at actual snapshots and target observation markers; regional probability traces; region selection sequence with completed/interrupted status; final-minus-initial belief difference with symmetric diverging scale; movement budget/detection diagnostics.
- `_coverage_history` keeps coverage change points and terminal distance, includes initial observations at zero distance. `_target_diagnostics` derives attempts, misses, first distance and reachability from recorded observations/masks. `_regional_probability_history` reuses region_probability_masses for all canonical regions; retains inaccessible probability. Default up to five relevant regions (including target region when visible, high initial mass and frequently selected regions); explicit IDs override limit. No posterior interpolation. Without history, scalar initial/final target probabilities remain available, regional history only has initial masses, delta unavailable. Region selection order uses selection index, not invented timestamps.

#### 15.4 Matched strategy comparison

- `plot_trial_comparison(trial, *, strategies=None, show_target=True, show_regions=True, save_path=None, metrics_save_path=None, show=True) -> (spatial_figure, metrics_figure)`.
- Spatial rows per strategy, columns ground truth, operational initial belief, final belief, observation counts. One common probability normalization across selected strategies; separate shared observation-count normalization. Ground truth repeated for clarity. Metrics: coverage versus distance, true-target probability at snapshots, selection order and transit/sweep/remaining budget. Coverage stops at actual termination, not extended to budget. Counts are absolute attempts, not per-distance rates.
- Validates common shape, sampled target, masks, configuration (except probability floor), sensor; permits intentional operational-prior differences. Supports all implemented strategies, not just S2/S3. This is a matched single-trial comparison, not an aggregate statistical analysis.

#### 15.5 Animation

- `animate_simulation(result, *, fps=20, max_frames=500, trail_length=250, show_target=True, show_regions=True, show_obstacles=True, show_unreachable=False, save_path=None, show=True) -> FuncAnimation`. Retain returned object for interactive display. fps positive integer; max_frames integer >=2; trail_length positive integer or None (all movements highlighted). GIF requires Pillow, MP4 requires FFmpeg; invalid extensions rejected.
- Two synchronized panels: latest saved belief and actual movement trajectory, current UAV markers and optional true target. Constant-width phase-colored paths; old movements faint, recent movements highlighted. Footer shows distance, remaining budget, observations, completed sweeps and coverage. No static Sn/En labels in replay. Uses `_sweep_boundaries` for completion counts.
- `_animation_frames(result, max_frames)` returns tuples `(distance, movement_count, observation_count, snapshot_index, terminal)`. Initial pre-sensing and terminal frames distinct even for zero-distance mission. Intermediate frames sampled near uniform cumulative recorded-distance milestones. Same-distance observations grouped; observation count and history order resolve snapshot ties. No future snapshots. Hold latest saved belief until a newer one is available, explicitly label saved distance/count. Missing logging shows initial map with notice. Frame sampling does not omit intervening segments from displayed path. Playback distance is not physical time. Artists reused; phase-index arrays allow prefix slicing; no persistent simulation changes or history-wide map stacking.
- Preview MP4s produced for S2/S3 with interval 100 and sweep snapshots, 40 frames at 5 fps (8 seconds). Initial 120-frame export exceeded execution time limit; shorter exports succeeded as reported in the visualization chat. Export speed and memory can be significant for longer missions.

#### Step 15 validation and demo findings

The latest saved `step_15_5/test_log.txt` was inspected for this handoff: 46 tests in 7.459s, OK. This was a reconstructed-package regression, not a local full-suite run. Test source contains 46 test methods. Historical visualization counts overlap:

| Milestone | Visualization tests passed |
|---|---:|
| 15.1 initial overview | 15 |
| 15.1 sampled labels/arrows (superseded) | 17 |
| 15.1 final sweep labels | 20 |
| 15.2 belief evolution | 27 |
| 15.3 diagnostics | 34 |
| 15.4 comparison | 40 |
| 15.5 animation | 46 |

Latest suite covers coordinates, masks, canonical regions, event trajectories, actual sweep boundaries, zero-distance and interrupted missions, fixed/adaptive beliefs, coincident/missing snapshots, diagnostic coverage/masses/target attempts, shared scales, matched validation, replay frames/artists, route failure, GIF export and input integrity. The historical estimate of 358 was subsequently confirmed by the Step 16 baseline local regression; the final count is now 365. Do not add overlapping historical totals.

Matched demo: synthetic 100x100 two-hotspot truth, 5 regions per axis, budget 20,000, P_D=.8, wrap displacement alpha=.5, target/corruption/sensor seeds 42/43/44. Sampled target (55,67). Earlier S1 reference described in section 8. S2/S3 repeated during visualization development:

| Metric | S2 fixed | S3 adaptive |
|---|---:|---:|
| Termination | detected | budget_exhausted |
| Distance traveled | 7946.93 | 19999.99 |
| Coverage | 71.93% | 66.90% |
| Completed sweeps | 17 | 44 |
| Region revisits | 0 | 29 |
| Immediate revisits | 0 | 0 |
| Target reachable | Yes | Yes |
| Target observations | 1 | 0 |
| Failed target observations | 0 | 0 |
| Initial/final target probability | 0 / 0 | 0 / 0 |

These are reported results of the existing matched demo, not a new execution during this handoff. The diagnostics showed zero initial probability in the target region, no target observations by S3, and repeated region visits. Negative Bayesian updates cannot restore zero support. S2 eventually searches zero-probability regions through its fixed schedule. S3's failure in this scenario is consistent with zero support and repeated exploitation, not a stochastic miss at the target or physical unreachability. This motivates S5 probability-flooring checks; do not generalize from one trial or claim flooring guarantees success.

Run from SAREnv:
```bash
python -m unittest my_experiments.unittests.test_plot_simulation -v
python -m my_experiments.plots.plot_simulation --belief-evolution --diagnostics --comparison --output-dir results/visualization_demo --no-show
python -m my_experiments.plots.plot_simulation --animate --animation-format mp4 --animation-frames 500 --animation-fps 20 --snapshot-interval 100 --output-dir results/visualization_demo --no-show
```
The plotting demo CLI currently always generates overview figures for S2/S3, with optional `--belief-evolution`, `--diagnostics`, `--comparison`, `--animate`, `--snapshot-interval`, `--animation-frames`, `--animation-fps`, `--animation-format`, `--output-dir`, `--no-show`. Animation with no-show requires output-dir. It is separate from `run_simulation.py`, whose CLI remains unchanged. Full result histories still not serialized.

### Step 16: integration validation (COMPLETE)

No production modules or public interfaces changed. Seven new test methods were added, preserving all 358 original tests. Latest files are `step16_4/test_simulator.py` (install at `my_experiments/unittests/test_simulator.py`, 50 tests) and `step16_5/test_plot_simulation.py` (install at `my_experiments/unittests/test_plot_simulation.py`, 47 tests). Use latest local copies.

| Substep | Added validation | New tests |
|---|---|---:|
| 16.1 | Complete mission invariants and result integrity; movement/observation consistency, budget, region lifecycle, coverage and terminal outcomes | 2 |
| 16.2 | Full-mission posterior replay using explicit_update; cached regional masses at decision boundaries, floor, masks, transit options and terminal observations | 2 |
| 16.3 | Exact reproducibility of both policies on obstacle-aware maps, A-B-A reuse versus fresh simulator, including stochastic detection and snapshot arrays | 1 |
| 16.4 | Identical mission events, public decision views and metrics across disabled, sweep-only, interval-only and combined logging | 1 |
| 16.5 | Outside-region detour visualization, sweep boundaries, labels/arrows, counts and animation compatibility with and without logging | 1 |
| 16.6 | Final full local regression | 0 |

Test helpers added in TestSimulator: `assert_mission_consistency`, `assert_bayesian_replay`, `run_with_recorded_decisions`, `assert_reproducible_results`. Reference replay is test-only; do not add full-map normalization or privileged information to live policies. Snapshot independence verifies actual decision views and metrics even without a final saved map. These tests cover representative deterministic scenarios, not a proof over all missions or hardware/library versions.

Verified local logs supplied by user: `regression_step16.txt`: 358 tests in 3.222s, OK; `regression_step16_final.txt`: 365 tests in 3.787s, OK. All seven new methods individually passed. The earlier reconstructed-package combined run reported 91 tests passed (50 simulator + 41 visualization); six comparison tests were excluded because corruption modules were absent. The final local run includes all six. No need to repeat Step 16 unless new changes require regression.

| Final local suite | Tests passed |
|---|---:|
| test_accessible_strategies | 13 |
| test_adaptive_greedy | 14 |
| test_base_strategy | 15 |
| test_belief_integration | 17 |
| test_config | 21 |
| test_detection_model | 8 |
| test_fixed_rank | 15 |
| test_movement | 27 |
| test_observation | 14 |
| test_pathfinding | 26 |
| test_plot_simulation | 47 |
| test_probability_support | 13 |
| test_region_sweep | 33 |
| test_results | 13 |
| test_run_simulation | 13 |
| test_simulator | 50 |
| test_state | 26 |
| **Total** | **365** |

Known nonblocking warning: Matplotlib `PendingDeprecationWarning` at `plots/plot_simulation.py:54` for `colors.set_bad(...)`. Consider replacing the copy/set_bad pair with `plt.get_cmap(cmap).with_extremes(bad='#d1d5db')` when modifying plotting, after checking supported Matplotlib versions. No warning fix has been implemented.

Final regression command (from SAREnv):
```bash
python -m unittest discover -s my_experiments/unittests -p 'test_*.py' -v 2>&1 | tee regression_step16_final.txt
```

### Step 17: initial sanity-check experiments and runner integration

17.1-17.5 completed. Step 17.6 completed; full local regression passed. Latest runner and tests are the Step 17.5 versions; no Python changes in 17.6.

- 17.1: reproduced historical S2/S3 experiment, target (55,67), target region 13, zero initial target and region probability; S2 detected, S3 exhausted budget without observing target.
- 17.2: added S1/S5/S7, epsilon=.01, alpha=0 and .1 controls alongside .5. These are controlled single trials, not statistical conclusions. S1/S3 coincide at alpha=0; positive target support at .1; zero target support at .5. Flooring increased S3 coverage from 66.90% to 85.42% at .5 but neither detected.
- 17.3: optional `save_trial_plots(trial, output_dir, *, plots, animation_frames=500, animation_fps=20, animation_format='gif')`; choices overview, belief-evolution, diagnostics, comparison, animation, all. CLI requires output directory for plotting; new plots directory, no overwrites, figures closed including on error; no simulation replay or additional snapshots. Comparison creates two PNGs. Seven runner tests added (20 total). Small GIF export tested; full-size animation and MP4 not validated.
- 17.4: all eight decisions explicitly approved by user. Keep target validity and UAV traversability independent; optionally intersect via invalid_cells_as_obstacles. Normalize truth over target-valid cells only; sample unreachable targets legitimately. Corrupt masked truth once; mask and normalize the corrupted map; confidence support expansion uses validity mask. Record pre-mask TV, post-mask TV and mass removed; no alpha adjustment/resampling. Reject zero surviving mass. S4 uniform over all target-valid cells. Floor once in state for S5/S7; preserve unreachable probability and existing ranking rules. Share masks and export scenario diagnostics.
- 17.5: implemented above in runner, nine additional tests (29 total). Metadata includes target_valid_cell_count, target_invalid_cell_count, uav_traversable_cell_count, uav_blocked_cell_count, reachable_cell_count, target_reachable, ground_truth_unreachable_mass, corrupted_prior_unreachable_mass, corruption_masked_mass, pre_mask_tv, whole_map_tv (post-mask, pre-floor). Pre-floor zero count excludes invalid cells. Effective masks exported in NPZ from first result; no extra persistent mask state. Runner BFS for diagnostics is independent of simulator routing BFS.

#### Step 17.6 actual validation (2026-12-09)

Reconstructed package from all 20 production modules (latest runner from 17.5) and latest runner test file. `MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v`: 29 tests, 7.140s, OK. Only runner tests available; not full repository regression. Expected local count 381 = 365 + 7 + 9. Subsequent local log confirms the expected 381 tests passed in 7.404s, OK.

All three obstacle-free CLI runs reproduced Step 17.2 CSVs byte-for-byte. Shared configuration: 100x100 Gaussian mixture, 5x5 regions, budget 20000, P_D=.8, wrap spatial displacement, seeds 42/43/44, epsilon=.01, target (55,67). Distances (D=detected, B=budget exhausted):

| Strategy | alpha=0 | alpha=.1 | alpha=.5 |
|---|---:|---:|---:|
| S1 | 2481.32 D | 2481.32 D | 2481.32 D |
| S2 | 2481.32 D | 3787.52 D | 7946.93 D |
| S3 | 2481.32 D | 4618.31 D | 19999.99 B |
| S5 | 2481.32 D | 4618.31 D | 19999.73 B |
| S7 | 2481.32 D | 3787.52 D | 7946.93 D |

Obstacle scenario rerun with same settings at alpha=.5, all six strategies, target-invalid [:20,:20], blocked [:,70] and [30:45,40], independent masks. Target (55,67) reachable. 9600 valid cells, 6985 reachable cells. Eight PNG exports generated and verified readable. All saved scenario arrays and parsed metadata identical to Step 17.5; CSV fields identical except search_budget textual representation 20000 versus 20000.0 (numerically equal).

| Strategy | Distance | Observations | Sweeps | Coverage | Outcome |
|---|---:|---:|---:|---:|---|
| S1 | 2116.51 | 2091 | 5 | 20.78% | D |
| S2 | 5092.52 | 5026 | 12 | 47.65% | D |
| S3 | 19999.04 | 19894 | 47 | 33.78% | B |
| S4 | 5245.36 | 5195 | 12 | 51.44% | D |
| S5 | 19999.25 | 19888 | 47 | 33.59% | B |
| S7 | 5092.52 | 5026 | 12 | 47.65% | D |

Additional deliberate unreachable-target API control: 8x8, point-mass truth at (2,6), invalid (0,0), blocked column 4, start (4,2), 2x2 regions, budget 100, P_D=.8, alpha=0, sensor seed 44, default target/corruption seeds 42/43 and epsilon=.01. All six strategies exhausted budget at 100 with 101 observations each. Ground truth and corrupted prior unreachable mass both 1.0. Assertions passed: no detection, all trajectory and observation cells reachable, invalid probabilities zero in initial/final beliefs, budget respected, positive final target probability for all. S1/S3 target probability remained 1; S5 changed .99 to .9948975972. This is an intentional edge-case check, not an estimate of performance.

Total 27 fresh strategy episodes across five scenarios in 17.6, plus test episodes. No new production code or tests modified. Full local validation subsequently passed (381 tests, 7.404s, OK). Run from SAREnv: `python -m unittest discover -s unittests -p "test_*.py" -v 2>&1 | tee regression_step17_6.txt`.

#### Remaining research questions and limitations

Zero initial support cannot recover through current multiplicative Bayesian updates alone; flooring restores support but does not guarantee detection. Greedy selection can repeatedly search partially reachable regions containing inaccessible probability; causal analysis and alternative policies remain future work. Coverage denominator remains all target-valid cells, not reachable-only. Distinct mask scenarios change both prior and movement, so do not interpret their differences as isolated obstacle effects. Single seed trials cannot establish general superiority. Systematic matched multi-seed evaluation, severity/floor sweeps, uncertainty estimates, SAREnv terrain datasets, full history serialization, reachability-aware policies, RL/HRL and multi-UAV extensions remain future work. Existing Matplotlib set_bad warning nonblocking and unchanged.

## 10. Context handoff and development preferences

Historical attachment list for Step 17 (adapt for next task) (paths relative to my_experiments except checkpoint; latest local versions):

1. implementation_progress.md (this checkpoint)
2. run_simulation.py
3. plots/plot_simulation.py
4. heatmap_corruption/spatial_displacement.py
5. heatmap_corruption/incorrect_confidence.py
6. heatmap_corruption/incorrect_relative_weighting.py
7. simulation/config.py
8. simulation/state.py
9. simulation/movement.py
10. simulation/pathfinding.py
11. simulation/region_sweep.py
12. simulation/detection_model.py
13. simulation/probability_support.py
14. simulation/observation.py
15. simulation/results.py
16. simulation/simulator.py
17. belief_map_updating/belief_integration.py
18. search_strategies/base_strategy.py
19. search_strategies/fixed_rank.py
20. search_strategies/adaptive_greedy.py

The cap prevents including every production dependency plus the checkpoint. Paste the complete current `search_strategies/region_ranking.py` in the initial message (small shared dependency); without it the reconstructed package cannot run. Also paste the current `unittests/test_run_simulation.py` before runner edits, and `unittests/test_plot_simulation.py` (47 tests) if modifying visualization. The latest `unittests/test_simulator.py` (50 tests) is optional for runner-only work; preserve it locally. If archive attachments are supported, an archive of the actual source/tests can avoid this tradeoff, but do not assume support. Inspect corruption imports for additional dependencies; never stub missing code or claim a full regression from an incomplete package. The full 381-test local regression has passed; rerun after subsequent code changes. Do not overwrite omitted tests.

Use readable comments especially math, minimal redundancy, brief explanations, type hints, standard-library unittest with a brief comment in each test explaining what it tests, downloadable Python files and commands runnable from SAREnv. Inspect actual files before implementation. Reuse working functionality and preserve architecture. Discuss unresolved research decisions before silently choosing defaults. Report actual execution and limitations, proposed decisions and qualitative context health; exact live context utilization is unavailable. Update checkpoint after subsequent research milestones.

## 11. Phase 5 validation closeout (2026-12-10)

Phase 4 implementation and its recorded local regression are complete. The Phase 5 review found substantial overlap with Steps 14-17: physical mission consistency, explicit Bayesian replay, strategy information boundaries, matched trials, seed reproducibility, obstacle handling and controlled sanity checks. See [validation_report.md](validation_report.md) for the evidence and remaining limitations.

Recommendation: close Phase 5 without additional production code or duplicate tests and proceed to Phase 6 synthetic pilot experiments, subject to researcher acceptance. The regression log is from the earlier `my_experiments` package layout; a clean regression under the current `adaptive_uav_sar` layout has not been independently verified in this review. Keep the regression log as evidence and rerun after package migration or code changes.

Phase 6 priorities: matched multi-seed trials, batch execution and aggregation, severity and support-floor comparisons, and uncertainty estimates. Start with S1/S2/S3; S6 was unimplemented at the Phase 5 closeout; see Section 13 for subsequent work. Single-trial sanity results are not evidence of general policy superiority.


## 12. Phase 6 Part 1 - experimental design closeout (2026-12-10)

**Status at Part 1 closeout:** Steps 6.1-6.5 approved, 61/61 decisions. Step 6.6 was next at that checkpoint; see Section 13 for implementation status. The authoritative protocol is [experimental_design.md](experimental_design.md); this checkpoint summarizes it rather than replacing it.

| Step | Approved design | Status |
|---|---|---|
| 6.1 | Seven corruption maps, one mode per family | Complete (10 decisions) |
| 6.2 | Six target scenarios, deterministic selection, matched coordinates | Complete (12 decisions) |
| 6.3 | Epsilon sensitivity and support controls | Complete (10 decisions) |
| 6.4 | Fixed controls, matched seeds, repetitions and execution groups | Complete (13 decisions) |
| 6.5 | Metrics, uncertainty, output schemas and plots | Complete (16 decisions) |

### 12.1 Approved experimental configuration

- Existing two-hotspot truncated Gaussian mixture, 100x100, all cells valid/traversable, 5x5 search regions, start (50,50), stationary target, single UAV, budget 20,000 cell units including transit, single-cell sensor P_D=.8, transit sensing and adaptive transit updates enabled, existing lawnmower sweeps, decisions after complete sweeps, no global revisit cap. No obstacles or probability cutoff in initial suite.
- C0 identity; C1/C2 spatial displacement wrap alpha .10/.50; C3/C4 confidence power scaling alpha .25/.75 (overconfidence only, no support expansion); C5/C6 relative weighting max_tv alpha .50/1.00, m=5, k=2. Corruption seed 43. Record actual corruption metadata; alpha is not comparable across families. Recompute map statistics and candidate counts from source; do not rely on previous conversational numbers.
- Positive regional masses classified independently per map: top/bottom 20% rounded up, zeros separate. Eligible targets valid, reachable, positive reference cell mass, not start. T1 high/high with positive corrupted cell; T2 high reference, positive corrupted cell, regional mass reduced at least 50%; T3a high reference, entire corrupted region zero; T3b high reference, corrupted region positive but target cell zero; T4 low positive/low positive with positive corrupted cell; T5 low reference/high corrupted, at least doubled regional mass, positive corrupted cell. Select up to three distinct cells around distance percentiles 10/50/90, preferring distinct regions. Select before flooring. Record unavailable scenarios and all overlapping labels.
- E0/E1/E2/E3 = 0/.01/.05/.10; full sensitivity for T1/T3a/T3b, E0/E1 for T2/T4/T5. Only S5/S7 get nonzero floor; existing state applies it once. Verify S5(E0)=S3 and S7(E0)=S2 before reuse. Cutoff tau=0. Keep identical target, map and seeds across epsilon levels.
- A: scenario-based performance; B: union of unique A target coordinates across all seven maps, reclassifying targets; C: support sensitivity. Match sensor seeds across strategies/maps/epsilon for each target; pilot 1000-1002, controlled 1000-1029, extension 1000-1099 if needed. Sensor draws only at true target observations; matching couples visit-index outcomes. Deduplicate only verified equivalent effective inputs; preserve requested labels/source episode IDs and avoid treating reused episodes as independent. Configurable parallel and resumable execution. Diagnostic versus lightweight batch logging.

### 12.2 Metrics and output contracts

Primary: success rate and empirical cumulative detection versus distance (all trials in denominator). Report successful-only mean/median detection distance, explicit budget-penalized distance and normalized detection AUC = 1 - mean penalized distance / budget. Individual fixed-condition rates: 95% Wilson intervals; paired strategy effects and grouped paired bootstrap intervals, conditional on selected targets. Preserve shared-seed dependencies and report exploratory scope. Abnormal simulated termination is distinct from budget exhaustion and execution errors; classify remaining failures as region never entered, cell never observed, or sensor failure after observation.

Retain existing scalar efficiency metrics; add target-region selection/physical entry/target-cell observation distances and counts, pre/post-floor cell and regional mass/rank, allocated support mass. Compact belief checkpoints at initial, completed sweep and final; rank = 1 + number of strictly higher regional masses, ties share minimum rank. Entropy logging configurable. Map diagnostics: TV, Jensen-Shannon divergence, entropy/change, zero-support counts, lost reference support, cell/region ratios and Spearman regional rank correlation. Undefined metrics/null distances stay null, not zero. Analysis-only target-derived diagnostics must never enter policy inputs.

Outputs under `results/experiments/<experiment_id>/`: experiment_config.json, manifest.csv (requested labels/status/source IDs), episode_results.csv (one row per physical execution), skipped_scenarios.csv, shared scenario maps and metadata, histories/region_history.csv, histories/belief_diagnostics.csv, diagnostics/, aggregated/{scenario_summary,strategy_comparisons,epsilon_summary,corruption_summary}.csv, plots/, execution.log. Preserve provenance including Git revision, configuration, seeds and versions. Eight plot categories: success with intervals, cumulative detection, performance heatmaps, epsilon sensitivity, failure breakdown, belief recovery, corruption versus performance, transit/sweep effort. See protocol for schemas and statistical safeguards.

### 12.3 Remaining roadmap

| Step | Task | Status |
|---|---|---|
| 6.6 | Implement S6 conventional coverage and tests | Complete; 411 local tests passed |
| 6.7 | Extend runner for explicit targets, S6, reusable map preparation and required diagnostics | Next after 6.6 validation |
| 6.8 | Deterministic target selection and map metrics | Pending |
| 6.9 | Configuration matrix, manifest and verified deduplication | Pending |
| 6.10 | Batch runner, parallel/resume, exports and tests | Pending |
| 6.11 | Pilot analysis and experimental refinement (execution already completed in 6.10) | Complete |
| 6.12 | Execute controlled suite | Complete; final audit passed |
| 6.13 | Aggregate and plot | Next |
| 6.14 | Analyze and document findings | Pending |

Suggested experiment package `adaptive_uav_sar/experiments/` and CLI `adaptive_uav_sar/run_experiments.py`; exact module boundaries not fixed. S6 must follow fixed row-wise boustrophedon region order, filter inaccessible regions, cycle after a complete pass, never update belief or use probability to select regions, and use existing simulator transit/sweep/sensor mechanics. Its uniform target-valid placeholder prior and non-operational diagnostic interpretation are approved in Step 6.6; runner integration remains pending. Inspect current BaseStrategy/StrategyView and fixed policy first. Test order, cycling, accessibility, reset, independence from belief and repeated calls at the same completed-sweep count. Preserve existing tests. Runner currently supports S1/S2/S3/S4/S5/S7 and randomly samples target; explicit target and S6 integration belong to 6.7. Some compact diagnostics require simulator instrumentation, not just summary postprocessing. Verify that logging does not change missions.

Open implementation details: deterministic percentile and rank-boundary ties, distinct-region preference, overlapping labels and unlabeled B-target epsilon expansion (protocol suggests union for overlaps and E0/E1 for unlabeled, not approved), aggregation weighting/bootstrap implementation, serialization and atomic resume mechanics. Resolve at relevant steps before coding; do not change approved research design silently.

### 12.4 New chat attachment priority (20-file limit)

For Part 2 starting at 6.6, attach latest local copies (paths relative to repository root):

1. SAR-research-gameplans/GamePlan2/implementation_progress.md
2. SAR-research-gameplans/GamePlan2/experimental_design.md
3. SAR-research-gameplans/GamePlan2/search_strategies.md
4. adaptive_uav_sar/search_strategies/base_strategy.py
5. adaptive_uav_sar/search_strategies/fixed_rank.py
6. adaptive_uav_sar/search_strategies/adaptive_greedy.py
7. adaptive_uav_sar/search_strategies/region_ranking.py
8. adaptive_uav_sar/simulation/region_sweep.py
9. adaptive_uav_sar/simulation/simulator.py
10. adaptive_uav_sar/simulation/state.py
11. adaptive_uav_sar/simulation/config.py
12. adaptive_uav_sar/simulation/results.py
13. adaptive_uav_sar/run_simulation.py
14. adaptive_uav_sar/simulation/probability_support.py
15. adaptive_uav_sar/heatmap_corruption/spatial_displacement.py
16. adaptive_uav_sar/heatmap_corruption/incorrect_confidence.py
17. adaptive_uav_sar/heatmap_corruption/incorrect_relative_weighting.py
18. unittests/test_base_strategy.py
19. unittests/test_fixed_rank.py
20. unittests/test_run_simulation.py

Verify filenames against actual repository tree. This is a prioritized reading set, not a complete runnable package. Missing runtime dependencies include movement, pathfinding, observation, detection_model, belief integration and possibly other modules; request actual sources as needed or use the complete local repository for regression. Do not replace missing modules with stubs or overwrite omitted tests. For full integration testing, obtain current test_simulator.py and other affected tests when needed. If supported, a source/test archive can supplement or replace individual attachments. Preserve historical regression evidence; no new regression is claimed. Use readable comments, brief explanations, standard-library unittest with comments per test, downloadable changed files and commands from the standalone repository root. Work one step at a time, verify locally, update checkpoint before further chat handoffs.


## 13. Phase 6 Part 2 - Step 6.6 conventional coverage (2026-12-10)

**Status:** Six design decisions approved; implementation and tests authored, pending runtime and local regression verification. No changes to existing production Python modules.

### 13.1 Approved decisions

1. Start at the top-left region, or the first accessible region in fixed horizontal boustrophedon order; do not rotate for UAV start.
2. Repeat the same order after every complete accessible-region cycle.
3. Use a uniform placeholder over target-valid cells (not only reachable cells), constructed by the trial runner in 6.7. No floor.
4. Retain numeric placeholder diagnostics but mark them non-operational and exclude S6 from belief-learning analyses. Include S6 normally in physical search comparisons.
5. Filter inaccessible regions at reset; preserve relative order and include partially accessible or zero-probability regions if physically accessible.
6. Inherit directly from BaseStrategy; no new fixed-cycle abstraction or refactor of S2/S7.

### 13.2 Implementation

- New `adaptive_uav_sar/search_strategies/conventional_coverage.py`: `ConventionalCoverageStrategy`, immutable `coverage_order` tuple, `updates_belief=False`, `reset(initial_view)` and `select_region(view)`. Validate square region count and canonical row-major ID set; simulator adapter already validates canonical geometry. Construct order with alternating horizontal rows, filter by accessible IDs, select using `completed_sweeps % len(coverage_order)`. No independent counter, probability ranking, target access or movement implementation. O(N) initialization for N regions, O(1) selection, O(K) retained schedule for K accessible regions. Existing simulator remains unchanged, including no-progress guard.
- New `unittests/test_conventional_coverage.py`: 23 strategy tests and 7 direct simulator integration tests (30 test methods). Cover geometric order, cycles, reset, accessibility, probability independence, unchanged belief, detection, transit, budget termination, obstacles and no-progress behavior.
- `experimental_design.md` updated with the six approved details. Runner still rejects S6 intentionally until 6.7; existing rejection test remains valid. Uniform placeholder generation, explicit targets, provenance/diagnostics and runner tests are deferred to 6.7.

### 13.3 Validation and next action

- Both new Python files passed `python -m py_compile` under Python 3.13.5.
- Actual unittest discovery attempted in a reconstructed package containing supplied sources. It failed at import with `ModuleNotFoundError: No module named 'adaptive_uav_sar.simulation.movement'`. No S6 test method ran. Other missing runtime sources include pathfinding, detection_model, observation and belief_integration; additional imports may be needed. No stubs used.
- Last recorded full regression: 381 passing tests before repository migration; current standalone regression unverified. If the current baseline remains 381, adding 30 tests should yield 411 test methods in a full run; this is a conditional expectation, not a result.
- From repository root, after installing files and activating Python >=3.10 environment:

```bash
python -m adaptive_uav_sar.search_strategies.conventional_coverage
python -m unittest discover -s unittests -p 'test_conventional_coverage.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v
```

Step 6.6 runtime validation subsequently passed locally (411 tests in 6.597s, zero failures/errors; regression_step6_6.txt). Step 6.6 is closed; do not enable cross-corruption episode reuse before 6.9 equivalence tests. A source/test archive of the current standalone package would enable independent runtime validation.


## 14. Step 6.7.1 - Explicit target and S6 runner integration

Eight decisions approved: explicit coordinates override sampling and unused seed is null; valid zero-truth and unreachable targets are allowed in the generic runner; strict zero-based Python integer tuples and `--target-position ROW COL`; sampled/explicit metadata; retain S1/S2/S3 defaults; explicit strategy metadata including non-operational S6 placeholder; retain corruption preparation even for S6-only trials. Phase 6 target eligibility remains in Step 6.8.

Implemented in `run_simulation.py`: uniform input shared numerically by S4/S6 with independent simulator states, S6 policy construction, no S6 floor, selection mode and strategy metadata in JSON and CSV. CSV null seed is an empty field. No core simulator changes. Existing S6 rejection test now rejects S8. Added 19 runner test methods (48 total). Both Python files compile; actual unittest discovery blocked by missing `simulation/detection_model.py` in supplied sources. No runtime tests passed in this environment. Local full regression subsequently passed: 430 tests in 6.491s, zero failures/errors (`regression_step6_7_1.txt`). Step 6.7.1 is closed.


## 15. Step 6.7.2 - Reusable map and scenario preparation

Nine decisions approved on 2026-12-10:

1. Separate target-independent preparation into package-root `scenario_preparation.py`; keep execution in `run_simulation.py`.
2. Preserve the original `run_trial()` signature and delegate to `prepare_scenario()` and `run_prepared_trial()`.
3. Freeze the scenario dataclass; store independent read-only NumPy arrays and protect metadata through defensive deep copies. Each episode owns its mutable simulation state.
4. Prepare the uniform prior once over all target-valid cells, regardless of requested strategies.
5. Allow changing budget, sensor, sensor seed, region partition and other episode settings; validate partition against stored map dimensions and require unchanged resolved start and obstacle policy.
6. Leave probability flooring in SimulationState, exactly once per applicable episode. Prepared corrupted maps remain pre-floor.
7. Explicit scenario reuse only; no global cache, disk cache or automatic hashing.
8. Preserve TrialResult, metadata fields, CSV/NPZ/JSON exports and existing CLI.
9. Reuse prepared reachability for runner diagnostics, not internal routing; Simulator independently computes routing data as before.

Implementation: `PreparedScenario` stores truth, corrupted and uniform priors, target-valid, effective UAV-traversable and reachable masks, resolved start, obstacle-policy flag and target-independent diagnostics. Its arrays use immutable bytes backing; public metadata access returns a defensive copy, preserving nested list/tuple/dict structures. `prepare_scenario()` normalizes truth, validates environment, invokes one existing corruption function, masks/normalizes corruption and calculates static diagnostics. `run_prepared_trial()` validates compatible configuration, resolves sampled or explicit target, builds target-specific diagnostics, and runs fresh policies and Simulator states. `run_trial()` is the backward-compatible wrapper. S4/S6 reuse numerical uniform input; S5/S7 floor only in state. No target, sensor or trial-specific floor is included in the prepared scenario. No changes to core simulator or strategy modules.

Example (from the package API):

```python
from dataclasses import replace
from adaptive_uav_sar.scenario_preparation import prepare_scenario
from adaptive_uav_sar.run_simulation import run_prepared_trial

scenario = prepare_scenario(ground_truth, config, alpha=.5, corruption_seed=43)
for seed in range(1000, 1030):
    trial = run_prepared_trial(scenario, replace(config, random_seed=seed), sensor,
                               strategies=('S2', 'S3', 'S5'),
                               target_position=(35, 42), floor_epsilon=.01)
```

The coordinates are illustrative, not a verified Phase 6 target scenario.

Validation: 13 new preparation tests and 12 new runner integration tests (25 total) passed in a reconstructed execution package. All imported production simulator dependencies used in these runs were matched to current GitHub blob hashes; original runner and test runner baselines also matched GitHub. Existing corruption mocks were moved to the new module import location. An additional comparison against the unmodified Step 6.7.1 runner verified equality of maps, metadata, summary rows, physical histories and belief snapshots across 24 matched trials (168 episodes per runner). In the 60-test runner module attempt, 57 passed and 3 existing plotting tests errored due to the absent `plots/plot_simulation.py`. The complete repository could not be cloned because container DNS could not resolve GitHub; no complete regression was run here. Local full regression expected count is 455 (430 + 25), pending verification. No experimental performance results are claimed.

Local commands from repository root after placing the updated files and activating the Python environment:

```bash
python -m unittest discover -s unittests -p 'test_scenario_preparation.py' -v
python -m unittest discover -s unittests -p 'test_run_simulation.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_7_2.txt
```

Next: verify full regression, then discuss compact belief diagnostics (6.7.3). The user retains commit/push control; GitHub is read-only for assistant retrieval. The GitHub documentation was at the Step 6.6 checkpoint when inspected; these documents carry forward the approved 6.7.1 changes from the previously supplied versions.


## 16. Step 6.7.2 validation closure

User's local `regression_step6_7_2.txt`: 455 tests passed in 6.745 seconds, zero failures/errors. Existing Matplotlib pending deprecation warnings were non-blocking. Step 6.7.2 complete; baseline 455.


## Step 6.7.3 - Compact belief diagnostics

All nine decisions approved on 2026-12-10. Store immutable scalar `BeliefCheckpoint` records (reason, observation count, completed sweeps, total distance, Bayesian update count, target-cell probability, target-region probability, target-region rank, optional entropy in bits). Enable `log_belief_checkpoints=True` and disable `log_belief_entropy=False` by default; both require Boolean values. The entropy flag has no effect when compact logging is disabled. Full-map snapshot settings and histories remain independent and unchanged.

Capture the initial checkpoint after probability flooring and BeliefMap construction, a checkpoint after every completed sweep, and a final checkpoint on every handled simulator termination. Preserve distinct initial/sweep/final events even at identical distances; repeated final-hook calls are idempotent. Partial sweeps do not generate completed-sweep checkpoints. Successful detection does not apply a negative update; an impossible observation retains the last consistent posterior.

Use the existing canonical region labels to resolve the target region once. Read cached regional probabilities for the entire partition (including inaccessible and empty-support regions). Rank equals one plus the number of strictly greater masses, with exact floating-point comparisons and minimum competition rank for ties. No strategy distance tie-break is used. Target-cell lookup is O(1); region lookup/ranking is O(R); optional Shannon entropy over positive normalized probabilities is O(N). Compact records contain only scalar fields; entropy disabled avoids full-map materialization for diagnostics. No RNG use or belief mutation. When entropy and full snapshots are both enabled, separate temporary map calculations are possible; no additional optimization introduced. Hidden target information stays within state/results, never policy views.

`SimulationResult.belief_checkpoints` exposes an immutable tuple. Result collection requires a terminal checkpoint if logging is enabled, consistent with existing full-snapshot finalization. Existing `belief_history`, `target_probability_history`, `final_belief` and scalar summary behavior are unchanged. S6 records its constant placeholder diagnostics and retains non-operational metadata. Dedicated checkpoint exports are deferred to 6.7.5. Existing CLI commands remain usable; new settings are available through the Python configuration API. No changes to Simulator, BeliefMap, strategy implementations or trial runner.


### Implementation and validation

New `simulation/belief_diagnostics.py`; updated `simulation/config.py`, `simulation/state.py`, `simulation/results.py`. All new tests consolidated in `unittests/test_belief_diagnostics.py` rather than modifying three separate existing test modules. 28 new test methods (22 unit and 6 integration) passed using the real reconstructed simulator package from Step 6.7.2. Partial regression across six available test modules: 161 tests attempted, 158 passed, zero assertion failures, three pre-existing plotting test import errors because `plots/plot_simulation.py` is absent from that execution package. Full regression not run here. No substitutes used for production dependencies. The source baseline for the three modified production files is the previously GitHub-verified Step 6.7.2 execution package. No GitHub writes performed.

Expected local regression: 483 tests (455 + 28), pending verification. Run from repository root:

```bash
python -m unittest discover -s unittests -p 'test_belief_diagnostics.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_7_3.txt
```

Next: validate local full regression, commit/push, discuss Step 6.7.4 region histories and recovery metrics. No experimental performance results claimed.


## Step 6.7.3 validation closure

User local regression `regression_step6_7_3.txt`: 483 tests passed in 7.100 seconds, zero failures/errors. Non-blocking Matplotlib warnings unchanged. Step 6.7.3 complete.


## Step 6.7.4 - Region histories and recovery metrics

All twelve decisions approved on 2026-12-10. This step adds observational instrumentation, without changing any search decisions, movement, sensor draws, Bayesian updates, scenario preparation or probability flooring.

### Region visit records

`simulation/region_history.py` defines immutable `RegionVisit` records: `selection_index` (zero-based), `region_id`, `selection_distance`, `entry_distance` (optional), `end_distance`, `completed`, and `probability_at_selection`. Distances are cumulative physical costs in cell units. State captures current cached regional mass before transit or sensing, retains a private active record, and closes it at completion or terminal interruption. `Simulator._search_region()` records planned sweep-entry arrival before entry sensing, including arrival at exact budget exhaustion or alternative obstacle-aware entry. Initial detection during transit or any interrupted transit before the entry leaves entry distance null. The no-progress guard still runs before `start_region()`; rejected selections are not counted as visits. Region histories are always recorded, regardless of belief logging. Existing `regions_started`, `regions_completed` and `interrupted_region` semantics are unchanged. Each accepted revisit has its own record. State finalization retains the interrupted-region ID and is idempotent. Legacy low-level callers can complete regions without reporting planned entry (null entry); result capture without the final hook when both belief logging mechanisms are disabled creates a read-only incomplete record without mutating state.

### Recovery metrics and interpretation

`SimulationResult.region_history` is an immutable tuple. Its scalar `summary()` retains existing fields and adds:

- `target_region_id`, using the canonical region partition.
- `first_target_region_selection_distance` and `target_region_selection_count`, based on accepted region selections.
- `first_target_region_entry_distance`, based on initial occupancy and actual sampled movement endpoints, regardless of selected region or phase. This is separate from planned sweep-entry arrival.
- `first_target_cell_observation_distance` and `target_cell_observation_count`, based on actual sensor events at the target cell, including transit, repeated misses and a hit. Unsensed movement is not a detection opportunity.
- `initial_target_region_probability`, `final_target_region_probability`, `initial_target_region_rank`, `final_target_region_rank`, read from post-floor initial and final compact checkpoints. All four are null when compact checkpoint logging is disabled, even if full snapshots are available. Existing target-cell probability metrics remain available.
- `failure_class`: `success` if detected; otherwise `abnormal_termination` for route failure, impossible observation or no progress; otherwise (budget exhaustion) `region_coverage_failure` if never physically entered the target region, `cell_coverage_failure` if entered but never observed the target cell, and `sensor_failure` if observed the target cell without detection. Execution exceptions are distinct from handled simulator terminations. Classes are mutually exclusive and do not prove causal effects of strategy on their own.

Missing event distances are null; zero distance is a legitimate event. Counts are zero when no events occurred. Physical entry and observation metrics are cached from existing event histories on the result (no duplicate trajectory log), and region geometry is resolved using the existing partition function. Selection mass uses cached regional probabilities, not a full-map calculation. S6 remains a non-operational belief placeholder for downstream filtering. The existing runner automatically includes these scalar metrics in summary CSV rows. Dedicated visit/checkpoint history exports remain deferred to Step 6.7.5.

### Implementation and validation

New `adaptive_uav_sar/simulation/region_history.py` and `unittests/test_recovery_metrics.py`; updated `simulation/state.py`, `simulation/simulator.py`, `simulation/results.py`, and `unittests/test_belief_diagnostics.py`. The latter existing test now compares all summary fields except the four intentionally nullable checkpoint-dependent fields, asserts their expected availability, and additionally compares region visit records. No existing test methods removed or added in that module. The new test file adds 42 methods (29 unit/state/result tests and 13 real simulator/runner integration tests). No changes to search strategies, config, sensor, movement, belief diagnostics, probability preparation or runner APIs. Verified GitHub blob hashes of modified production/test baselines against the local source copies.

- All 42 new tests passed in the reconstructed package. The 28 Step 6.7.3 diagnostic tests passed after the targeted assertion update.
- Partial regression: 203 tests attempted, 200 passed, zero assertion failures, three import errors from existing plotting tests because `plots/plot_simulation.py` is absent in the reconstructed execution package. Full repository regression not executed here.
- Additional direct comparison of the unmodified Step 6.7.3 runner and updated Step 6.7.4 runner across 24 matched trials (168 episode pairs; all seven strategies, three displacement severities, two sensor seeds, four target/obstacle settings) yielded identical legacy summary fields, movement and observation histories, existing region ID histories, full belief snapshot arrays, compact belief checkpoints, initial belief maps and final positions. These are regression checks, not research performance results.
- All six supplied Python files passed `python -m py_compile`. Local full regression expectation: 525 tests (483 + 42), pending user verification.

From repository root after placing files and activating the environment:

```bash
python -m unittest discover -s unittests -p 'test_recovery_metrics.py' -v
python -m unittest discover -s unittests -p 'test_belief_diagnostics.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_7_4.txt
```

Next: validate local full regression, then user commits/pushes. Discuss Step 6.7.5 runner exports, integration validation and regression. No repository writes by assistant.


## Step 6.7.4 local regression closure

User-supplied `regression_step6_7_4.txt` reports 525 passing tests in 7.638 seconds, zero failures and errors. Step 6.7.4 validated and closed. Existing Matplotlib pending deprecation warnings remain nonblocking.

## Step 6.7.5 - Compact history exports and CLI integration

Status: implemented, standalone serialization validated; real simulator integration and full local regression pending. All twelve approved decisions are recorded in the appended Step 6.7.5 section of `experimental_design.md`.

### Files and implementation

- New `adaptive_uav_sar/experiment_exports.py`: stable field names derived from existing immutable dataclasses; generator functions `belief_diagnostic_rows`, `region_history_rows`; exclusive-create streaming `write_history_csv`; `save_trial_histories` writes both files. Identifiers come from each result and existing strategy metadata. No import-time dependency on the trial runner (type-only import).
- Updated `adaptive_uav_sar/run_simulation.py`: keyword-only `export_histories=False` for `save_trial`, with Boolean validation before directory creation. Three CLI flags, early validation and configuration forwarding. Existing default `save_trial` call form preserved. No changes to core simulator or policy behavior.
- New `unittests/test_experiment_exports.py`: 22 methods (10 serialization unit tests and 12 real simulator/runner integration tests). Covers stable columns, ordered records, S6 provenance, null/zero/Boolean encoding, header-only CSVs, no-overwrite, source record immutability, default files, all strategies and corruption families, scenario reuse, logging, no rerun or materialization, CLI validation/forwarding and five failure classes.
- Both research documents updated. Original runner and documents matched GitHub blob hashes 128ca23459cca1f3eba0d6ff9887068c3a86d96b, 6e158e92784076a8d59ce346bbbf190e94ef8e75 and 7bcad0832c43ebc3fb7900f131467bd9c710731d respectively before editing. No repository writes.

### Validation performed

All delivered Python files compile. All 10 standalone serialization tests passed in a temporary package containing actual `BeliefCheckpoint` and `RegionVisit` definitions and the new exporter. These tests intentionally use small fixture records rather than simulate episodes. Git cloning failed with `Could not resolve host: github.com`; several necessary simulator source modules are not mounted. The 12 integration tests and full regression remain unexecuted here. Expected local total: 547 tests. See `test_results.txt` for the standalone test output. No pilot results claimed.

From repository root after placing files:

```bash
source .venv/bin/activate
python -m unittest discover -s unittests -p 'test_experiment_exports.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_7_5.txt
python -m adaptive_uav_sar.run_simulation --size 20 --regions 5 --budget 200 --strategies S1 S2 S3 S4 S5 S6 S7 --target-position 15 15 --sensor-seed 1000 --no-sweep-snapshots --export-histories --output-dir results/step6_7_5
```

The smoke trial is for export verification, not a research experiment. Verify the five files, summary rows for all seven strategies, checkpoint and region schemas, and S6 non-operational flags. After local regression passes, user commits/pushes, closes Step 6.7 and proceeds to Step 6.8 (deterministic target selection and map metrics). No batch runner or global identifiers yet.


## Step 6.7.5 local regression closure and Step 6.8 handoff (2026-12-11)

User-provided `regression_step6_7_5.txt` confirms 547 passing tests in 7.074 seconds, zero failures/errors, including all 22 new export tests (10 serialization and 12 simulator/runner integration). Expected argparse rejection messages and Matplotlib warnings did not cause failures. Baseline progression: 411 (6.6), 430 (6.7.1), 455 (6.7.2), 483 (6.7.3), 525 (6.7.4), 547 (6.7.5). Real small CLI exports are exercised by the suite; the separate manual seven-strategy smoke-trial artifacts were not supplied. No research pilot results claimed.

Step 6.7 is closed. Use the current GitHub repository `https://github.com/Josh-Abel/adaptive-uav-sar` (main) as authoritative source; verify the current commit and required files before changing code. The assistant reads only, and the user installs, tests, commits and pushes changes. Start Step 6.8 by reviewing approved corruption configurations, target predicates and map-information metrics in `experimental_design.md` Sections 2, 3 and 6.2. Propose a concrete implementation plan and remaining decisions before coding, particularly deterministic percentile selection and tie/region-preference behavior, overlapping labels, missing scenarios, and undefined ratios/correlation. Keep generic runner explicit-target eligibility unchanged; experimental restrictions belong in the selector. Reuse PreparedScenario, existing map normalization, partition and corruption functions; metrics are pre-floor unless expressly labeled post-floor. Do not implement global identifiers, manifest/deduplication or batch runner before their designated steps. Use standard-library unittest with descriptive comments and run the full 547-test baseline plus new tests. Update documentation to reflect the verified milestone.


## Step 6.8 - Decisions approved; Step 6.8.1 implementation (2026-12-11)

All 12 proposed Step 6.8 conventions approved by the user. See the appended section of `experimental_design.md` for the precise classification, percentile, tie, regional diversity, shortfall, overlapping-label, map metric and floor-diagnostic rules. The user also requested a simple explanation of regional classification: it is used to select representative target locations under different map-guidance conditions, not to change the probability-driven search policies.

### Files delivered

- `adaptive_uav_sar/experiments/__init__.py`: new research-only package.
- `adaptive_uav_sar/experiments/corruption_configs.py`: immutable `CorruptionConfig`, fixed tuple `PHASE6_CORRUPTIONS`, `phase6_simulation_config()`, and `prepare_corruption_scenarios() -> dict[str, PreparedScenario]`.
- `unittests/test_corruption_configs.py`: 14 new tests (4 protocol/configuration checks and 10 real-map tests). Includes exact C0 identity, shared reference, masks, normalized finite maps, actual displacement metadata, confidence support, weighting support loss, existing TV metadata, immutable arrays/metadata, deterministic generation and one preparation call per map.
- `SAR-research-gameplans/GamePlan2/experimental_design.md` and `implementation_progress.md`: append approved conventions and this checkpoint.

The fixed experiment helper generates the existing 100x100 Gaussian mixture once and delegates seven times to `prepare_scenario()` with the approved C0-C6 settings. Each return value is an existing immutable scenario. C0 uses zero-alpha wrap, confidence uses `mode=None` with no support expansion, and weighting uses m=5/k=2. IDs are dictionary keys and configuration fields; original metadata is unchanged. Common simulator configuration uses (50,50), 5 regions per axis, budget 20,000, floor off, no obstacles, transit sensing and updates enabled. The initial sensor seed 1000 is only a replaceable config default, not used during map generation. Logging defaults remain unchanged. No simulator/runner edits, no target or sensor execution, no manifest or deduplication, no new dependencies.

### Source verification and validation

Read the main-branch source through GitHub. Relevant source blobs matched the reviewed versions: `scenario_preparation.py` c85d460c031cf8072b3bcb141f607319a5b30023; `simulation/config.py` c90c1008db23b0e6ad89f4d713cf1506eddfbc4a; `simulation/probability_support.py` 1215b09db21791f63ad81a11aea4940a5b097abd; `heatmap_corruption/spatial_displacement.py` 24aa74e2acad40940a7c4e6e3f20c183ffa073c7; `incorrect_confidence.py` 3752373753917c37661d0a35c0bcf76e192642b2; `incorrect_relative_weighting.py` 3c689f71eb92fa972fb415418c06af7b6ff88678. The two attached research docs matched GitHub blobs a6962850f11a537253f4661eba296f82951d3d84 and 700b073f087bce4ce1213edfa3f7bceb86cd500a, respectively, before appending. No writes to GitHub.

All three Python files compiled. Four protocol/configuration tests passed in a temporary package using a hash-matched actual `SimulationConfig` (0.004 seconds). Full new-module discovery in the same partial package reran those four tests successfully, then failed at `TestPreparedCorruptions.setUpClass` because `adaptive_uav_sar.heatmap_corruption` was not present. Cloning the repository failed with DNS resolution error; no stubs were used. Ten map tests remain unexecuted, not failed assertions. Full 547-test baseline not rerun here. Expected local total: 561 if all 14 new tests pass. See supplied `test_results.txt` for actual output. No numerical map diagnostics or research pilot results claimed.

Run locally from repository root:

```bash
source .venv/bin/activate
python -m unittest discover -s unittests -p 'test_corruption_configs.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_8_1.txt
```

Next: confirm local regression, then 6.8.2 regional analysis. Remaining implementation: 6.8.3 deterministic target selection, 6.8.4 map information and floor diagnostics, 6.8.5 integration and final documentation. Context remains adequate for the current step; exact live context utilization is unavailable. Do not claim the Step 6.8.1 maps have been verified until the local real-map tests pass.

## Step 6.8.1 validation closure and Step 6.8.2 regional analysis (2026-12-11)

User-provided `regression_step6_8_1.txt` confirms 561 tests passed in 6.877 seconds, including all 14 new configuration and real-map tests. Step 6.8.1 is closed. No new pilot results are claimed.

Step 6.8.2 adds `adaptive_uav_sar/experiments/regional_analysis.py`. `analyze_regions(scenario, config)` returns a tuple of frozen `RegionalAnalysis` records in canonical region ID order. Each record stores the existing Region geometry, accessibility, reference/corrupted mass, class and rank. It validates the prepared scenario's configuration, uses existing `partition_regions`, `region_probability_masses` and `regional_rank`, and never floors or modifies the maps. Full regional masses and minimum competition ranks include inaccessible cells and regions; accessibility means at least one physically reachable cell, independent of target validity. Unreachable regions are unclassified (`None`), not labeled zero. Accessible zero-mass regions are classified `zero`.

`classify_regions(masses, accessible_region_ids)` independently classifies each map. Sort positive accessible masses descending, breaking ties by ascending ID; take the first and last ceil(N/5) entries as high and low, respectively, with high precedence for N=1. Remaining positive regions are medium. In a tied group the last entries of the ordering have larger IDs; this is the deterministic boundary convention. No cutoff or numerical tie tolerance is used. A region's numerical rank may differ from its classification ordering because tied masses share the minimum competition rank over the entire partition. These labels are research-only and do not affect policies. No target selection, floor diagnostics, manifest, or simulator changes.

Validation: added 16 tests in `unittests/test_regional_analysis.py` (8 standalone classification tests and 8 prepared-map integration tests). Both Python files compile. All 8 standalone tests passed in this environment. Full new-module discovery encountered missing `adaptive_uav_sar.scenario_preparation` at setup of the 8 integration tests; these remain unverified, not failed assertions. Git clone failed due to DNS resolution. No stubs or replacement implementations used. Expected full local regression count is 577 (561 + 16). Source interfaces retrieved from main; previous delivered document bytes matched current GitHub blob hashes 90a54748fcabecbc83f255dfb7937b49d5b65576 and 6f55d8343d27ce58553b4246f5ec610739ff4c35 before updating. No remote writes.

Run from repository root:

```bash
python -m unittest discover -s unittests -p 'test_regional_analysis.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_8_2.txt
```

Next: validate locally, then implement 6.8.3 target eligibility, scenario predicates and deterministic percentile selection. Technical documentation updates remain grouped for 6.8.5.


## Step 6.8.2 validation closure and Step 6.8.3 target selection (2026-12-11)

The user-provided regression_step6_8_2.txt confirms 577 tests passed in 6.687 seconds, including all 16 regional analysis tests. Step 6.8.2 is closed.

Step 6.8.3 adds `adaptive_uav_sar/experiments/target_selection.py`. The module reuses `analyze_regions()` and the immutable prepared maps. `enumerate_candidates(scenario, config)` returns eligible cells in row/column order, including cells with no matching labels. Eligibility requires physical target validity, UAV reachability, positive reference probability and a coordinate other than the start. All predicates use pre-floor probabilities. `eligibility_labels()` implements the six approved predicates in protocol order, retaining overlaps. `describe_target()` returns the diagnostics for an arbitrary eligible coordinate, raising ValueError for an ineligible coordinate. This is research-only; the generic runner remains unchanged.

`select_scenario_targets(candidates, label)` calculates linear distance percentiles over all matching cells, equally weighted. For three or more candidates, process 10, 50, 90 in order, preferring unused regions, then minimum absolute deviation from the desired distance, then ascending row and column. Reuse a region only if no unused region remains. For one candidate use the 50th percentile; for two assign near/far by distance then coordinate, recording the actual linear 10th/90th percentile distances. Empty scenarios have a reason and shortfall of three. Shortfall is three minus the number selected. Diversity can cause actual distances to depart from percentile order; the requested percentile, actual distance and absolute deviation are retained.

`select_targets(scenario, config)` returns all six `ScenarioSelection` records, including unavailable pairs. Each selection has a `TargetCandidate` containing coordinate, distance, both cell probabilities, regional mass/class/rank and all eligibility labels; the selection occurrence separately stores the scenario and percentile. The caller retains the corruption ID from the prepared-map dictionary. Overlapping coordinates remain separate occurrences until Step 6.9, where physical episode deduplication belongs. No matched expansion, floor metrics, manifest, simulations, or global IDs are added. `describe_target()` enumerates the map on each call for simplicity; bulk callers can reuse `enumerate_candidates()` to build a coordinate lookup if needed.

Validation: 18 new unittest methods (13 isolated predicate/selection tests with small explicit region fixtures, 5 real-map integration tests). Both Python files compile. All 13 isolated tests passed in 0.009 seconds using the actual regional-analysis module from the previous delivery, whose blob hash matches main (d6a880fca088c1dc08157a1409dc1781545b4b9a). Full new-module discovery reran the 13 successfully but encountered a missing heatmap_corruption module during integration class setup. Git clone failed due to DNS. The five integration tests remain unexecuted; no assertion failure was observed in them. Full regression not rerun here. Expected local total: 595 (577 + 18). No actual C0-C6 selection counts or search results are claimed. No remote writes. Previous delivered research documents matched main hashes 60f90e83dcc941242b7cd012a9ee00e63b213fdc and 2da32b4d634c570ae713360886c423d48f1885fe before update.

Run locally from repository root:

```bash
python -m unittest discover -s unittests -p 'test_target_selection.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_8_3.txt
```

Next: confirm local regression, then Step 6.8.4 map information metrics and floor diagnostics. Technical documentation and full diagnostic plots remain grouped for 6.8.5.


## Step 6.8.3 validation closure and Step 6.8.4 map information metrics (2026-12-11)

The user-provided `regression_step6_8_3.txt` reports 595 tests passed in 7.277 seconds, including all 18 target-selection tests. The user also supplied the actual target-selection output. There are 21 available corruption/scenario pairs out of 42, each with three selected cells, for 63 selection occurrences out of 126 requested slots. The remaining 21 pairs have no candidates. These are preparation results, not mission outcomes. Do not relax eligibility thresholds to fill unavailable pairs.

Candidate counts (before selection, including overlaps):

| Corruption | T1 | T2 | T3a | T3b | T4 | T5 |
|---|---:|---:|---:|---:|---:|---:|
| C0 | 1550 | 0 | 0 | 0 | 85 | 0 |
| C1 | 800 | 246 | 0 | 220 | 0 | 0 |
| C2 | 390 | 449 | 371 | 340 | 0 | 8 |
| C3 | 1550 | 0 | 0 | 0 | 85 | 0 |
| C4 | 1179 | 750 | 0 | 0 | 46 | 0 |
| C5 | 1550 | 400 | 0 | 0 | 85 | 0 |
| C6 | 1150 | 0 | 400 | 0 | 46 | 0 |

T5 is available only for C2 (eight cells in region 0), limiting generalization. C2 and C6 provide complete regional support loss; C1 and C2 provide cell support loss in positive-mass regions. C4 and C5 demonstrate overlapping T1/T2 eligibility. These imbalances should be retained and reported when comparing performance. Step 6.8.3 is closed.

### Step 6.8.4 implementation

New `adaptive_uav_sar/experiments/map_metrics.py` implements the approved information metrics. Frozen `MapInformationMetrics` stores TV, base-2 Jensen-Shannon divergence (not square root), reference and corrupted entropy in bits, entropy change (corrupted minus reference), both valid zero-cell counts, reference probability mass on cells where q is zero, and full-partition Spearman correlation. `analyze_map_information(scenario, config)` uses the existing regional analysis and entropy helper. It does not normalize or floor maps again. Its caller retains the corruption ID and existing `scenario.metadata`, including actual corruption parameters; the metadata is not duplicated in the metric record.

`jensen_shannon_divergence(p, q)` validates matching normalized finite nonnegative maps (absolute mass tolerance 1e-12). It computes the mixture in log space to avoid underflow for very small positive values, omits zero terms, returns exact zero for identical arrays, and bounds roundoff to [0,1]. No support cutoff is introduced. `spearman_correlation(p, q)` uses average tied ranks and their Pearson correlation, without SciPy; constant vectors return None, identical nonconstant rank vectors return 1. All regions, including zero and inaccessible regions, enter the map-level correlation. `probability_ratio(reference, corrupted)` returns corrupted/reference, or None for a zero reference denominator. This is separate from minimum competition ranks used for target diagnostics.

`analyze_target_probabilities(scenario, config, position)` returns frozen `TargetProbabilityMetrics` with the coordinate, region ID, reference and corrupted cell probabilities, their ratio, reference and corrupted regional masses, their ratio, and both minimum competition ranks. It uses the existing controlled eligibility check, including eligible coordinates with no scenario labels. The generic simulator's explicit target rules remain unchanged. `analyze_probability_floor(scenario, config, position, epsilon)` returns frozen `FloorDiagnostics` containing epsilon, actual mass allocated to previously zero valid cells, valid zero counts before/after, and the target probability metrics before/after. It calls the existing `apply_probability_floor` once per analysis call and recalculates adjusted regional masses and ranks across the full partition. Reference data is unchanged. The adjusted array is local, not returned or inserted into the prepared scenario. When there are no zero valid cells, allocated mass is zero. E0 is a no-op on the prepared maps. It accepts the existing floor function's epsilon range, while E0-E3 remain the approved experimental choices. Strategy-specific epsilon scheduling and matched expansion belong to 6.9. No search episode, manifest, new dependency, simulator or runner modification is introduced. The target diagnostic helpers currently recompute regional analysis and eligibility for each call for clarity; bulk caching is deferred if needed.

### Validation

18 new unittest methods in `unittests/test_map_metrics.py` (10 standalone mathematics tests and 8 prepared-map integration tests). Both Python files passed compilation. All 10 math tests passed in 0.002 seconds. During development the hand-computed tied-rank test expectation was corrected from 5/6 to 8/9 (Pearson correlation of average ranks [1.5,1.5,3,4] and [1,2,3.5,3.5]); the Spearman implementation did not require a fix for that test. Full new-module discovery in a partial package reran all ten successfully, but failed integration class setup because `adaptive_uav_sar.heatmap_corruption` was unavailable. Repository cloning failed due to DNS. Prior experiment modules in the partial package matched main blobs 1f5d6ce5d66334d3ea3a5350b0a345f4dc51b660, d6a880fca088c1dc08157a1409dc1781545b4b9a and b7d212bcb52d83a945e02f910d518bad537dadeb. Reviewed main source interfaces for probability support and belief diagnostics; no stubs or replacement implementations used. The eight prepared-map tests and full regression remain unexecuted here. No actual new metric values or pilot outcomes are claimed. Expected local total: 613 tests (595 + 18). Previous documents matched main blobs 8fcc55ccd4337335be1243c299be5d62eb8997f9 and 7096a60733695e03bd65fd0ba362837de1ef56a7. No remote writes.

Run from the repository root:

```bash
python -m unittest discover -s unittests -p 'test_map_metrics.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_8_4.txt
```

Next: confirm local validation, then 6.8.5 integration, actual diagnostic heatmaps, full target and map checks, and technical documentation updates. Context remains adequate; exact context utilization is unavailable.


## Step 6.8.4 validation closure and Step 6.8.5 integration (2026-12-11)

The user-provided regression_step6_8_4.txt reports 613 tests in 7.340 seconds, OK, including all 18 new map-metric tests. Step 6.8.4 is closed. The user also supplied the following numerical preparation results (rounded here to six decimals; reference entropy is 10.879213 bits and reference zero count is 6819 for all maps).

| Corruption | TV | JSD (bits) | Corrupted entropy (bits) | Entropy change (bits) | Lost reference mass | Corrupted zeros | Regional Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 | 0 | 0 | 10.879213 | 0 | 0 | 6819 | 1 |
| C1 | .330803 | .130465 | 10.879213 | 0 | .028870 | 6819 | .857258 |
| C2 | .719391 | .612463 | 10.879213 | 0 | .339608 | 6819 | .234193 |
| C3 | .184927 | .041339 | 10.204093 | -.675120 | 0 | 6819 | .999194 |
| C4 | .668222 | .454512 | 7.742862 | -3.136351 | 0 | 6819 | .995968 |
| C5 | .140724 | .030371 | 10.801137 | -.078077 | 0 | 6819 | .999194 |
| C6 | .281448 | .183295 | 10.356469 | -.522744 | .281448 | 7219 | .838285 |

C2 and C4 have similar TV distances but differ sharply in support loss and rank correlation. C6 loses 28.1448% of reference mass despite a lower TV than C4. These observations motivate retaining multiple map metrics; they are not search performance findings.

For the C6 T3a target (33,37), region 6 has 400 zero-probability cells before flooring. User-reported diagnostics:

| Epsilon | Allocated mass | Valid zeros after | Cell probability after | Region mass after | Rank after |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 7219 | 0 | 0 | 16 |
| .01 | .01 | 0 | .00000139 | .000554 | 16 |
| .05 | .05 | 0 | .00000693 | .002770 | 16 |
| .10 | .10 | 0 | .00001385 | .005541 | 16 |

All nonzero floors restore support, but the initial regional rank remains unchanged in this example. Bayesian negative observations preserve exact zeros without flooring. Flooring enables a relative probability increase as unsuccessful searches downweight other cells, but whether it improves detection remains an experimental question. No protocol changes are made based on these preparation results.

### Step 6.8.5 implementation

New `adaptive_uav_sar/experiments/preparation_diagnostics.py` provides `prepare_diagnostics()` returning frozen `PreparationReport` objects. Prepare C0-C6 once per call, reuse existing region analysis, target selection and information/floor functions, and retain the prepared maps. Report records include all six scenario selections per map, including unavailable pairs. No simulated episodes, manifests, global IDs, matched-corruption expansion or deduplication. Selected target occurrence rows retain both selection and eligibility labels. Floor diagnostics use approved epsilon levels per selected occurrence: all four for T1/T3a/T3b, E0/E1 for T2/T4/T5. This is hypothetical analysis only; overlapping occurrences retain their respective measurements and no strategy-specific operational floor is assigned. Expected counts from the prior local run: 7 maps, 175 regions, 42 candidate-count rows, 63 selected occurrences, 192 floor rows.

`export_diagnostics()` writes map_metrics.csv, regional_analysis.csv, candidate_counts.csv, selected_targets.csv, floor_diagnostics.csv, corruption_metadata.json and optionally seven PNG files, into a new directory. No overwrite; partial output can remain after failure. Metadata retains requested and actual settings. CSV preserves zeros and uses blank for None; eligibility labels are semicolon-separated. Plot panels use a shared linear color scale within each corruption, not a global scale. The first two panels show reference/corrupted classes with canonical IDs and region boundaries; six panels show target coordinates on the corrupted map, including explicitly unavailable combinations. Plus marks start and circles mark selected targets. Row/column geometry follows the existing partition. `docs/12-experiment-preparation.md` explains the pipeline, outputs and APIs in readable terms; `docs/README.md` links it and identifies earlier references to planned Step 6.8 functionality as superseded. Existing simulator and runner modules are unchanged.

Validation: 14 new unittest methods (7 isolated report/export/plot tests and 7 real protocol integration tests). All seven isolated tests passed in the container, including actual PNG rendering using explicit small fixture data. Full discovery stops at the integration class setup due to missing adaptive_uav_sar.simulation; git ls-remote failed to resolve github.com. Prior experiment module files were hash-verified against main, no stubs used to substitute for actual simulation dependencies. The seven real integration tests are not executed, and the actual C0-C6 plots and new complete pipeline output have not been generated in this environment. Expected local full regression is 627 tests (613 + 14). Tests lock observed local candidate counts and rounded TV/lost mass, and check actual target and floor consistency. No remote writes. Existing research documents matched main hashes 500a0774dd60631d0b6bb6fbef991387df30fcd0 and 59e75870f3d68bb989bc2502b09d413db36cbf02 before updating. Technical docs are updated through a new dedicated page and index rather than rewriting all prior pages.

Run locally from repository root:

```bash
MPLBACKEND=Agg python -m adaptive_uav_sar.experiments.preparation_diagnostics --output-dir results/step6_8_preparation
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_experiment_preparation.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_8_5.txt
```

Next: confirm full local regression and inspect actual diagnostic outputs, then close Step 6.8. Step 6.9 will address experiment manifest, matched targets, epsilon assignment and physical episode deduplication. Step 6.10 will handle batch execution. No pilot performance results yet.


## Step 6.8.5 local validation closure and Step 6.9 handoff (2026-12-11)

Step 6.8 is complete. User-provided `regression_step6_8_5.txt` reports 627 tests in 11.713 seconds, OK, including all 14 new diagnostic tests and all seven real integration tests. CLI argument-validation errors are expected; existing Matplotlib pending deprecation warnings are non-blocking. This supersedes the pending local-validation statements in the preceding implementation record.

### Verified preparation outputs

The user supplied `step6_8_preparation.zip` from the actual diagnostic CLI run. The archive contains 13 substantive files (excluding directory entries and macOS archive metadata). All expected CSV row counts were confirmed directly from the archive:

| Output | Actual count |
|---|---:|
| map_metrics.csv | 7 |
| regional_analysis.csv | 175 |
| candidate_counts.csv | 42 |
| selected_targets.csv | 63 |
| floor_diagnostics.csv | 192 |
| corruption_metadata.json | 1 file |
| C0-C6 preparation PNGs | 7 files |

There are 21 available map-scenario combinations, all with three selected cells; the other 21 have no candidates. There are 63 distinct (corruption ID, row, column) pairs, and 45 distinct physical coordinates across corruptions. Thus Group B has 45 x 7 = 315 matched corruption-target combinations before strategy, epsilon, seed expansion and episode deduplication. The 18 repeated coordinate occurrences across maps are not additional independent physical locations. Candidate labels can overlap even though no coordinate was selected twice within the same corruption in this run. Recalculate actual eligibility labels under every destination corruption for Group B, including empty label sets. Do not assume selection labels transfer across maps.

Additional direct CSV checks: regional masses sum to one for every reference and corrupted map (floating-point precision); selected region IDs agree with the canonical 20x20 region geometry; recorded distances agree with Euclidean distance from (50,50) to within 7.2e-15 cell units; all recorded allocated floor masses equal their requested epsilon for this protocol. The previous visual review reported overlapping C2/T5 labels and a dark C4 reference panel under the shared scale; these are non-blocking presentation limitations. T5 remains limited to eight candidates in one region of C2. Keep scenario imbalance and overlap explicit in downstream analyses. The numerical map metrics and C6 floor example are documented immediately above. No search performance outcomes are implied.

### Next task: Step 6.9

Read Sections 3, 4, 5.2, 5.3 and 6 of `experimental_design.md` and the actual main-branch source before proposing implementation. Reuse Step 6.8 preparation objects and existing runner APIs; do not reimplement the corruption or selection mathematics. Group A uses the selected map-specific targets; Group B uses the union of unique A coordinates on every map; Group C tests support sensitivity with matched target/map/seed and applicable epsilon levels. Preserve selection provenance, actual eligibility labels, requested condition metadata and physical episode mapping separately.

Resolve the still-open epsilon rule for unlabeled and multiply labeled matched targets before coding. E0/E1 for unlabeled targets and the union of applicable epsilon sets for multiply labeled targets are suggestions, not approved decisions. E0-E3 are 0, .01, .05, .10; only S5/S7 use nonzero epsilon. Use pilot seeds 1000-1002 and controlled seeds 1000-1029, with identical effective inputs across paired comparisons. Full and partial sensitivity require 11 and 7 unique strategy configurations respectively before cross-map reuse, subject to verified equivalence.

Design deterministic stable IDs, a requested-condition manifest and physical episode records with explicit source IDs and verified effective-input deduplication. Approved candidate equivalences: S5(E0)=S3, S7(E0)=S2, S3(C0)=S1, S1/S4/S6 across corruptions when effective inputs match, and nonzero-floor variants with no valid zero cells versus their un-floored equivalents. Test equivalence before enabling reuse; preserve requested metadata rather than copying it blindly from the physical source. S6 placeholder belief is non-operational. Reused results are not independent samples. Resolve the exact manifest schema, identity fields, ordering, compatibility/fingerprint rules and verification plan with the user before implementation. Small equivalence-validation episodes are permitted for testing; full batch execution, parallelism/resumability machinery and actual pilot runs belong to Step 6.10. Do not claim final episode counts until the manifest is constructed and validated.

### Handoff and repository status

GitHub repository: https://github.com/Josh-Abel/adaptive-uav-sar (main, read-only for the assistant). At handoff creation main's implementation_progress.md was still the Step 6.8.4 implementation revision (blob 59e75870f3d68bb989bc2502b09d413db36cbf02). This checkpoint uses the newer delivered Step 6.8.5 ZIP as its base, preserving all implementation history, and appends the actual validation closure. Verify local changes have been committed and pushed before using main as the authoritative source for the next coding task. The experimental design and technical docs delivered in Step 6.8.5 still need the user to install/commit them if not already done; historical status headings may lag this closure. No remote writes were performed.

Current local regression command (Python >=3.10):

```bash
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v
```

Next workflow: review sources and propose Step 6.9 substeps/decisions without coding; obtain approval; implement and validate one substep at a time. Update research documentation at each delivery, distinguish actual container tests from local user validation, and provide downloadable files with repository-relative destinations.


## Step 6.9 design approvals and Step 6.9.1 implementation (2026-12-11)

The user approved all twelve Step 6.9 decisions before implementation:

1. E0/E1 for matched targets with empty actual eligibility labels.
2. Ordered union of applicable grids for overlapping labels, without adding unapproved epsilon levels to an individual scenario analysis.
3. Group A uses selected occurrences; B uses all matched targets; C uses B conditions with S2/S3 controls and S5/S7 sensitivity variants.
4. Preserve original selection provenance, actual eligibility and requested scenario labels separately.
5. Retain explicit S5/S7 E0 requests; nonzero epsilon is exclusive to S5/S7.
6. Use nested pilot/controlled/extended seed schedules; episode IDs are stable for shared effective inputs and seeds, never merge distinct seeds.
7. Coordinate-based target IDs; deterministic content-based experiment, request and episode IDs using canonical serialization and SHA-256.
8. Limit deduplication to approved candidate equivalences and identical requests; never merge merely because observed trajectories happen to match.
9. Compare exact effective initialized priors, policy implementations, masks, target, sensor, seed, geometry, budget, logging and simulation compatibility. Check the actual state initialization path, including normalization in positive-epsilon floor calls even when no valid zeros exist.
10. Verify effective inputs and actual small simulation behavior before enabling reuse; fail closed when verification is absent or fails. Compare movement, observations, region histories, belief diagnostics, outcomes and scalar metrics, excluding intentional request-label differences only.
11. Separate target registry/provenance, matched-target diagnostics, requested manifest and physical episode plan. Direct source episode references; no alias chains. Distinguish planned reuse from completed result reuse. Reused episodes are not independent samples.
12. Use compact checkpoints and region histories, disable full snapshots and individual plots/animations, keep entropy optional (off by default). Report requested rows, distinct configurations, unique physical episodes, and savings. Runtime/storage measurements belong to the pilot.

### Implementation roadmap

| Substep | Task | Status |
|---|---|---|
| 6.9.1 | Shared experiment configuration | Complete; 646 local tests passed |
| 6.9.2 | Target registry, provenance and matched eligibility | Implemented; 11 fixture tests passed; 6 real-map tests and local regression pending |
| 6.9.3 | Requested configuration matrix and deterministic IDs | Pending |
| 6.9.4 | Effective episode identity and equivalence verification | Pending |
| 6.9.5 | Manifest, physical episode plan, exports and workload reports | Pending |
| 6.9.6 | Integration, actual manifests, regression and documentation | Pending |

### Step 6.9.1 interfaces

New `adaptive_uav_sar/experiments/experiment_config.py` is a configuration-only module. It defines immutable protocol mappings for E0-E3, scenario-specific grids, groups, strategies and sensor schedules. `epsilon_ids_for_label(label)` returns the specific approved grid, including E0/E1 for `None`; `epsilon_ids_for_labels(labels)` returns the ordered union, including E0/E1 for an empty iterable. A None member of actual eligibility labels is invalid; use an empty tuple instead. Unknown labels are rejected. Keep union calculations separate from label-specific requests.

Frozen `StrategyConfig(strategy, epsilon_id='E0')` retains requested labels and exposes numeric `.epsilon`. It rejects unsupported strategy/epsilon IDs and nonzero floors on S1/S2/S3/S4/S6. `strategy_configurations(group, epsilon_ids)` returns an immutable ordered tuple, strategy first and then epsilon in protocol order. It accepts the two approved grids only, canonicalizes input order and repeated epsilon IDs, and performs no equivalence mapping.

| Group | Full grid requests | Partial grid requests |
|---|---:|---:|
| A | 13 | 9 |
| B | 13 | 9 |
| C | 10 | 6 |

A/B counts contain all seven E0 labels and six or two nonzero S5/S7 variants. C contains S2/S3 at E0 and all applicable S5/S7 levels. The two E0 pairs would reduce A/B counts to 11 or 7 and C to 8 or 4 only after verification in 6.9.4. Cross-corruption reuse is also deferred. Counts here are per map-target-label condition before sensor-seed expansion, not final workload counts.

Frozen `ExperimentConfig(seed_schedule='pilot', log_belief_entropy=False)` exposes `.sensor_seeds` (pilot 1000-1002, controlled 1000-1029, extended 1000-1099). `.simulation_config(sensor_seed=None)` uses the first selected seed if omitted, rejects other seeds outside the schedule, and delegates to `phase6_simulation_config()` with only seed and approved compact logging overrides: no full-map snapshots, compact checkpoints enabled, entropy configurable. Base probability floor remains zero; `.sensor()` returns the existing `DetectionModel(P_D=0.8)`. Region history capture is already unconditional. No cutoff, plotting, simulator execution or file export occurs in the configuration module. Existing generic simulator defaults remain unchanged. The current protocol does not allow arbitrary epsilon grids or seed schedules; this is a deliberate validation choice for the controlled suite.

`adaptive_uav_sar/experiments/preparation_diagnostics.py` now imports the shared epsilon mapping and label-specific helper. Only the duplicate hardcoded grid is replaced. Hypothetical preparation flooring and all previous CSV schemas remain unchanged. No changes to corruption, target selection, state, strategy, movement, sensing or Bayesian code.

### Validation

Main branch accessed read-only. Both supplied research documents matched the current GitHub blob hashes before updating (`e4c91a4a3936ebdc55165f00afa1cb4462a5cfe7`, `b9b0ac4db45654c7eb037662ca276abfb0f9e8d8`). The original preparation module was reconstructed and verified against blob `2fa21a1a9bb58caf48987da701e7bc12e828a15c` before the minimal edit. New and updated Python files compile. All 19 tests in `test_experiment_config.py` passed in 0.011 seconds against reconstructed main-branch dependencies. The five actual production dependency files (config, corruption_configs, detection_model, target_selection, regional_analysis) were individually matched to their GitHub blob hashes. No replacement implementations or stubs were used. The tests exercise the actual simulator config and detection model but do not run a full episode.

The existing Step 6.8 preparation archive independently confirms that all 192 floor-diagnostic rows, keyed by map, selection label, percentile and coordinate, match the new shared epsilon grids exactly. Applying the new Group A strategy expansion to the 63 existing selected records gives 699 requested strategy configurations before seed expansion (2,097 at three seeds; 20,970 at 30 seeds). These are partial request counts, not final manifest or deduplicated workload counts. No search performance results were generated.

The complete repository cannot be cloned into the container because GitHub DNS resolution fails; the full 627-test baseline and real preparation pipeline have not been rerun here. Expected local full regression after installation: 646 tests (627 + 19), pending confirmation. Run from the repository root:

```bash
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_experiment_config.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_experiment_preparation.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_9_1.txt
```

Next: validate locally, then implement 6.9.2 (the 45-coordinate registry, selection provenance and 315 recalculated map-target records). Reuse one candidate enumeration per map and index by coordinate. All twelve decisions are approved, but global IDs, actual matched-label counts, equivalence verification, manifest exports and final workload are not yet implemented. Batch execution remains in Step 6.10. No remote writes.


## Step 6.9.1 local validation closure and Step 6.9.2 matched-target preparation

The user-supplied `regression_step6_9_1.txt` reports 646 tests passed in 11.683 seconds, zero failures/errors, including the new configuration and existing preparation tests. Step 6.9.1 is closed.

### Implementation

New `adaptive_uav_sar/experiments/matched_targets.py` consumes the existing seven `PreparationReport` objects. `build_matched_targets(reports, config=None)` defaults to `phase6_simulation_config()` and returns a frozen `MatchedTargetRegistry` containing three tuples: `targets` (`PhysicalTarget`), `provenance` (`SelectionProvenance`), and `matched` (`MatchedTarget`). `target_id(position)` validates a nonnegative Python integer coordinate tuple and formats `R033_C037` for (33,37). Physical target records are sorted by coordinate; provenance by corruption protocol order, scenario protocol order and percentile; matched records by corruption then coordinate. Original `TargetSelection` records, including all selection diagnostics and distance strata, are preserved by reference. `MatchedTarget.candidate` stores freshly evaluated pre-floor `TargetCandidate` records, including probabilities, regional classes/masses/ranks and distance. Target-specific probability ratios can be derived from these values with the existing helper at export time.

The builder requires exactly one report for each C0-C6, a shared reference map, target-valid/traversable/reachable masks, start and obstacle policy. It rejects duplicate selection occurrence keys (corruption, selection label, percentile), inconsistent labels, stale selected candidate diagnostics and ineligible matched coordinates. It calls the existing `enumerate_candidates()` once per map within this builder, indexes by coordinate, and does not reselect targets. `prepare_diagnostics()` itself retains its prior preparation behavior. A matched eligible cell with no scenario predicate is retained. `MatchedTarget.eligibility_labels` is the actual tuple; `.requested_labels` returns that tuple or `(None,)` for unlabeled requests. `.epsilon_ids` uses the approved union rule; `.epsilon_ids_for_label(label)` validates membership and returns only that label's grid. The separate provenance relation supplies Group A selection labels; matched records supply Groups B/C. No strategy or sensor-seed expansion, floor application, simulation, deduplication or CSV export occurs in the builder. The module CLI prints registry and per-map eligibility/grid counts; it calls the existing preparation pipeline first, whose hypothetical floor diagnostics are unchanged.

### Verification

Main branch still exposes the Step 6.8 source tree; the Step 6.9.1 delivered files and successful local regression are used for the new shared configuration dependency and document baseline. No remote writes. Both new Python files compile. Eleven fixture-based unittest methods passed in 0.077 seconds in a reconstructed package using the actual `enumerate_candidates`, selection predicates, `RegionalAnalysis`, simulator config and delivered shared epsilon module. Tests deliberately supply synthetic regional diagnostics through a mock of `target_selection.analyze_regions`; they are not real-map integration tests. The main-branch target_selection, regional_analysis, corruption_configs and config source hashes were checked against their retrieved blob hashes. Full discovery encountered a missing `map_metrics` dependency during the real-map class setup; GitHub clone remains blocked by DNS. Six real-map integration tests are authored but unexecuted here. Expected local regression: 663 tests (646 + 17), pending local confirmation.

Independent archive cross-check: read all 63 selected coordinates and the 175 archived regional analysis records from Step 6.8; reconstructed exact support from the current two-hotspot generator formula, recorded wrap shifts, confidence support preservation and zeroed weighting regions. Reconstructed zero counts match all seven archived pre-floor counts, and the existing eligibility predicate reproduces all 63 original selection labels sets. Across 315 matched pairs, the resulting expected counts are:

| Map | Unlabeled | Multiple labels | Full epsilon grid | Partial grid |
|---|---:|---:|---:|---:|
| C0 | 0 | 0 | 36 | 9 |
| C1 | 12 | 0 | 25 | 20 |
| C2 | 5 | 0 | 20 | 25 |
| C3 | 0 | 0 | 36 | 9 |
| C4 | 1 | 10 | 28 | 17 |
| C5 | 0 | 10 | 36 | 9 |
| C6 | 1 | 0 | 36 | 9 |
| Total | 19 | 20 | 217 | 98 |

These are archive-derived expectations, not output from the full new builder on regenerated Phase 6 maps. The new real-map integration tests check these counts locally. Label memberships (overlap counted in each label): T1=187, T2=52, T3a=18, T3b=12, T4=43, T5=4; unlabeled=19. There are 335 label-specific matched conditions including the unlabeled rows, but only 315 physical map-target pairs. No search performance results or final workload claims.

Run from the repository root:

```bash
python -m unittest discover -s unittests -p 'test_matched_targets.py' -v
python -m adaptive_uav_sar.experiments.matched_targets
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_9_2.txt
```

Next: Step 6.9.3, expand Group A using selection provenance and Groups B/C using current requested labels and label-specific grids, across strategies and seed schedules; generate deterministic request/experiment IDs. Keep physical episode equivalence in 6.9.4, manifest exports in 6.9.5 and batch execution in 6.10.


## Step 6.9.2 local closure and Step 6.9.3 requested experiment matrix

The local regression log `regression_step6_9_2.txt` confirms 663 passing tests in 13.376 seconds, including all six previously pending real-map integration tests. The CLI output supplied by the user reproduces all expected matched-target counts from Step 6.9.2. That step is closed.

### Reading the matched-target table

| Column | Meaning |
|---|---|
| Map | Corruption configuration C0-C6. |
| Matched | Unique physical target coordinates evaluated under that corruption. |
| Unlabeled | Matched targets satisfying none of the six scenario predicates. |
| Multi-label | Matched targets satisfying more than one predicate. |
| Full grid | Targets whose union grid is E0/E1/E2/E3. |
| Partial grid | Targets whose union grid is E0/E1 only, including unlabeled targets. |

Eligibility counts are the number of matched map-target pairs satisfying each pre-floor scenario predicate, with overlaps counted in every applicable label. Unlabeled counts record pairs with no matching predicate.

### Implementation

New `adaptive_uav_sar/experiments/experiment_matrix.py` implements `build_experiment_matrix(reports, config=None)`. It builds the existing registry once and expands A from original selection occurrences and B/C from each matched record's requested labels, including None for unlabeled. It uses the label-specific grid, not the union grid for every label. A retains the original selection percentile; B/C have no assigned selection percentile. All provenance remains in `matrix.registry` and can be joined by target ID (and source corruption for local selections). The immutable `ExperimentRequest` contains request ID, group, corruption, target ID and coordinate, requested label, actual eligibility labels, selection percentile, `StrategyConfig`, and sensor seed. The immutable `ExperimentMatrix` contains experiment ID, protocol ID, experiment configuration, registry and ordered requests. No physical episodes are created or deduplicated.

`content_id` uses full SHA-256 over canonical JSON with sorted keys, compact separators and nonfinite values rejected. Protocol ID includes an explicit identity schema version, exact fingerprints of the six prepared arrays per map (dtype, shape and C-order bytes), start/obstacle policy, requested corruption configurations, simulator controls excluding individual seed, sensor probability, cutoff and strategy/epsilon rules. The request ID includes the protocol ID and all requested row fields. The experiment ID includes the protocol ID, selected configuration, sorted request IDs and original selection scope including requested distance. The seed schedule affects the experiment ID but not a request ID for an otherwise unchanged overlapping seed. This is an implementation decision to facilitate comparisons across nested schedules; it does not establish physical episode reuse. The actual simulator compatibility fingerprint and effective initialized arrays will be addressed in 6.9.4. The request identity version must change if request-generation semantics change. The conservative protocol hash can invalidate requests across all maps when any prepared map changes; this is intentional and is not the future effective episode identity.

`condition_key` is (corruption ID, coordinate, requested strategy, epsilon ID, sensor seed). `unique_named_conditions` counts these keys without declaring physical equivalence. No request is dropped. All A/C keys are present in B under the approved rules. Exports are deferred to 6.9.5 and execution to 6.10.

### Expected counts from locally validated inputs

The full-grid label memberships number 217 (187 T1 + 18 T3a + 12 T3b); partial-grid label memberships number 118 (52 T2 + 43 T4 + 4 T5 + 19 unlabeled). The 20 overlap memberships are additional partial label rows. A has 699 configurations from 63 original selection occurrences. B has 217*13 + 118*9 = 3883 requests per seed; C has 217*10 + 118*6 = 2878. Distinct named conditions across all groups number 217*13 + 98*9 = 3703 per seed.

| Scope | A | B | C | Total requests | Distinct named conditions |
|---|---:|---:|---:|---:|---:|
| One seed | 699 | 3883 | 2878 | 7460 | 3703 |
| Pilot | 2097 | 11649 | 8634 | 22380 | 11109 |
| Controlled | 20970 | 116490 | 86340 | 223800 | 111090 |
| Extended | 69900 | 388300 | 287800 | 746000 | 370300 |

These are arithmetic expectations from validated inputs, not the output of the full matrix builder on regenerated maps, physical episode counts, or search results.

### Validation and next step

Read-only main branch tree `b17f4b26acc82e5ab83c67e56238cd323118a88c` now contains Steps 6.9.1 and 6.9.2. Local delivered experiment_config.py, matched_targets.py and both previous research documents match the remote Git blob hashes. No remote writes. Thirteen fixture-based tests passed in 0.572 seconds in the reconstructed package using the existing real config, registry and target enumeration with mocked synthetic regional diagnostics. Three real-map integration tests were authored; their class setup could not run here because the reconstructed package lacks map_metrics.py and the complete preparation stack. Both delivered Python files compile. Expected local full regression: 679 tests (663 + 16). No simulation episodes executed.

```bash
python -m unittest discover -s unittests -p 'test_experiment_matrix.py' -v
python -m adaptive_uav_sar.experiments.experiment_matrix --seed-schedule pilot
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_9_3.txt
```

Next: verify local matrix counts and full regression, then Step 6.9.4 effective-input fingerprints, restricted equivalence rules and fail-closed verification. No physical episode identity or reuse has been established yet.

## Step 6.9.3 local closure and Step 6.9.4 physical episode identity

The supplied `regression_step6_9_3.txt` confirms 679 passing tests in 15.072 seconds, including the three previously pending real-map matrix integration tests. The user's CLI output reports 2,097 Group A requests, 11,649 Group B requests, 8,634 Group C requests, 22,380 total requests and 11,109 unique named conditions. Both deterministic matrix IDs were generated. Step 6.9.3 is closed.

### Step 6.9.4 implementation

- New `adaptive_uav_sar/experiments/episode_identity.py`: effective input fingerprints, simulator compatibility fingerprint, exact-rule graph, fail-closed representative verification, physical episode IDs, immutable physical episode and request-assignment records, direct source links, and CLI workload reporting.
- Updated `adaptive_uav_sar/run_simulation.py`: extract `resolve_episode_inputs` so the actual runner and planner use identical prior selection, floor assignment and fresh policy construction. No simulator, sensor, motion, or Bayesian update algorithm is changed. The complete original file was reconstructed and its Git blob verified as `38fdfab21560c755e0ea232638e8f7c2ac46083f` before applying this minimal refactor. The delivered file is the full replacement; no patch is required.
- New `unittests/test_episode_identity.py`: 21 tests, 15 graph/assembly and six real-map or tiny real-run integration tests. Every test has a comment explaining its purpose.

The builder validates the matrix against the supplied reports, initializes real state once per map/strategy/epsilon, and fingerprints exact initialized prior and lazy weights, masks, layout, policy, target, sensor, seed, controls and numerical/source compatibility. Only R1-R8 are authorized; required exact-input differences abort the plan. Zero-free optional floor mismatches remain independent. Explicit canonical scope prevents unapproved merges, even when equal fingerprints exist. The internal graph stores transitive explanations; output links are direct. The compact runner is repeated with diagnostic initial/final snapshots for each representative verification pair, comparing all execution results and summary metrics except intentional metadata and snapshot-only differences. Results are not included in the pilot. See the matching section in `experimental_design.md` for full rule and verification details.

Expected physical counts are 2,218 per seed, 6,654 pilot, 66,540 controlled, 221,800 extended. Expected pilot savings by rule: R1=11271, R2=945, R3=945, R4=810, R5=810, R6=810, R7=135, R8=0, totaling 15,726 eliminated requests (70.27%). The counts remain conditional until the new real-map planner succeeds. All 22,380 requests remain represented in the pilot plan. The real pilot verification should run 28 validation-only simulations, seven representative pairs with compact and full-belief variants. The six real integration tests include the extra tiny R8 cases, which are not part of the actual pilot plan.

### Validation status and local commands

Read-only GitHub main tree `b17f4b26acc82e5ab83c67e56238cd323118a88c` contained Step 6.9.2 at the time of review; the user-supplied local Step 6.9.3 ZIP and passing regression were used as the newer baseline. No remote writes. All three delivered Python files compile. All 15 graph/assembly tests executed in the reconstructed package passed in 0.513 seconds. These use explicit synthetic effective-input records for graph tests and the existing real matrix expansion over synthetic regional fixtures; synthetic witness records test private assembly only, not physical equivalence. GitHub cloning was blocked by DNS. Six real integration tests were authored, but not executed here because the complete preparation and simulator dependencies are absent. Physical reuse is not yet verified by this environment; the actual local CLI must pass. Expected full regression count: 700 (679 + 21).

```bash
python -m unittest discover -s unittests -p 'test_episode_identity.py' -v
python -m adaptive_uav_sar.experiments.episode_identity --seed-schedule pilot
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_9_4.txt
```

Next: validate the real plan output and complete regression, then Step 6.9.5 manifest and workload exports. Do not start the pilot or claim detection performance during this step. Step 6.10 owns full batch execution.

## Step 6.9.4 local closure and Step 6.9.5 manifest generation

The supplied `regression_step6_9_4.txt` confirms 700 passing tests in 22.656 seconds. The local CLI reports 22,380 requests, 11,109 named conditions, 6,654 physical episodes and 28 validation-only executions. R1-R7 passed with savings 11271, 945, 945, 810, 810, 810 and 135 respectively; R8 is not applicable. Zero exact mismatches were retained. Experiment ID: `exp_295946fda1057eda8627c1c89cd3321fb364cf64c13835576e26a5abab349b75`. Local compatibility ID: `compat_059e64227b60014c656235a5868151147afad08f846b0fb589b217134a9e703a`. Step 6.9.4 is closed; no pilot episodes have run.

Added `adaptive_uav_sar/experiments/manifest.py` and `unittests/test_manifest.py`. Export nine approved files from a trusted verified plan, with explicit headers, deterministic rows, direct foreign keys, canonical versus requested metadata, per-rule evidence, configuration and array fingerprints, checksums, and planned status. Validate links and accounting before writing; rebuild matrix from reports to reject stale inputs. No overwrite; remove partial new directory if writing fails. Controlled/extended workload counts are projections; runtime and storage estimates remain null. See experimental_design.md for schemas and future runner requirements. No existing Python modules modified.

Read-only main tree `903d14c261cabbc0e5ace8ba207d2a38b4f9880f` contains Step 6.9.4. Local copies of the four experiment dependencies, runner and both research documents match remote Git blob hashes. No remote writes. Ten fixture-based tests passed in 0.861 seconds; they use the existing synthetic regional and effective-input fixtures and synthetic witness records solely to test serialization, not physical equivalence. One real-map integration test is authored but its setup failed here because the reconstructed package lacks map_metrics.py and the full preparation stack. Full real export and regression pending locally. Expected regression count 711 (700 + 11). No simulations were run by the new tests in this environment.

```bash
python -m unittest discover -s unittests -p 'test_manifest.py' -v
python -m adaptive_uav_sar.experiments.manifest --seed-schedule pilot --output-dir results/phase6_pilot_manifest
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_9_5.txt
```

Next: validate actual nine-file export and regression; Step 6.9.6 final integrated manifest checks, documentation and handoff to Step 6.10. Do not run the pilot yet.

## Step 6.9.6: Final integration and manifest audit

Step 6.9.5 is locally validated: `regression_step6_9_5.txt` reports 711 passing tests in 30.803 seconds, including all eleven manifest tests. The local CLI exported nine files, 22,380 analysis requests and 6,654 planned physical episodes after 28 verification-only simulations. The supplied `phase6_pilot_manifest.zip` was independently inspected using Python's standard library, without running the simulator or modifying the archive. macOS ZIP metadata was ignored.

The audit passed 18 checks: nine intended files and eight SHA-256 checksums; six CSV row counts; primary key uniqueness; full map-target Cartesian product; coordinate identity; direct request links and canonical sources; no cross-target or cross-seed reuse; exact episode request counts; planned status and reuse flags; request diagnostics; provenance eligibility; complete group expansion and label-specific epsilon rules; numeric epsilon mapping; unavailable scenario accounting; group and named-condition counts; per-seed counts; rule evidence and savings; and consistent experiment and compatibility IDs. The audit reconstructed the expected request set from the exported target tables and strategy rules and compared it with every manifest row. Unlabeled requests are explicitly encoded as `unlabeled` while empty eligibility lists remain empty.

| Pilot metric | Verified count |
|---|---:|
| Physical targets | 45 |
| Original selections | 63 |
| Matched map-target pairs | 315 |
| Unavailable Group A scenarios | 21 |
| Group A requests | 2097 |
| Group B requests | 11649 |
| Group C requests | 8634 |
| Total requests | 22380 |
| Named conditions | 11109 |
| Planned physical episodes | 6654 |
| Physical episodes per seed | 2218 |
| Eliminated requests | 15726 |
| Validation-only runs in exported plan | 28 |
| Completed pilot episodes | 0 |

The exported CSV/JSON files total 15,175,352 bytes (about 15.18 MB), excluding ZIP metadata. This is planning-artifact size, not simulation-result storage. Each physical episode serves between 2 and 17 analysis requests; the average is approximately 3.36. Canonical physical episode counts by strategy are S1=135, S2=945, S3=810, S4=135, S5=2247, S6=135, S7=2247. These counts describe canonical executions, not requested strategy sample sizes. The 70.27% reduction is in execution count, not measured elapsed time. Controlled and extended scopes remain projections (66,540 and 221,800 episodes).

Verified local identifiers:

- Experiment: `exp_295946fda1057eda8627c1c89cd3321fb364cf64c13835576e26a5abab349b75`
- Protocol: `protocol_f86645d70d1e37731158b6c88f93a3f1bed81087e7380360475a39c954e1b983`
- Compatibility: `compat_059e64227b60014c656235a5868151147afad08f846b0fb589b217134a9e703a`

The audit establishes exported structural consistency and checksums, not a new independent simulation-equivalence proof or regeneration of map fingerprints. Runtime equivalence evidence comes from the user's local Step 6.9.4/6.9.5 runs. Checksums are not authentication. No new simulator code or tests were needed for this documentation-only closure; the 711-test baseline remains unchanged. No pilot performance results exist.

Step 6.9 is complete. Step 6.10 should begin by discussing batch execution design: input/schema/checksum and compatibility validation, regenerated map and effective-input checks, canonical episode execution, compact durable results, failure handling, resume semantics, parallelism, and measured pilot runtime/storage. Keep the manifest immutable, preserve requested metadata when joining results, and never treat aliases as independent observations. Do not begin the full pilot before the batch runner is validated.


## Step 6.10.1: Approved batch execution architecture

All 25 design decisions were approved by the user. The original experimental protocol and manifest are unchanged. Execute only canonical physical episodes with `run_prepared_trial()`, using fresh state, exact sensor seeds and reusable immutable prepared scenarios. Validate the nine input artifacts, runtime compatibility, regenerated maps and initialized inputs before any search. Retain the original witness evidence rather than rerunning it on every startup. Save exact copies of inputs and shared maps. Use SQLite with atomic episode transactions, compact scalar and history records, a single coordinator writer, exclusive coordinator locking and bounded process-based workers using spawn. Default to one worker; stop on unexpected errors unless explicitly configured otherwise. Separate handled simulator termination from infrastructure failures. Resume at episode boundaries, preserve committed results and require explicit retry policy for errors. Restore requested metadata explicitly when joining canonical results; store histories once and preserve matched dependencies. Require explicit CLI scope, isolate repeated validation batches, and obtain approval after measured resource benchmarks before the full pilot. No implicit import of validation results into the pilot.

| Step | Work |
|---|---|
| 6.10.1 | Architecture and design decisions (approved) |
| 6.10.2 | Manifest loading and compatibility validation |
| 6.10.3 | Single physical episode execution |
| 6.10.4 | Transactional result persistence |
| 6.10.5 | Serial batch execution and progress |
| 6.10.6 | Safe interruption and resumption |
| 6.10.7 | Parallel execution |
| 6.10.8 | Analysis reconstruction and batch exports |
| 6.10.9 | Integrated validation and computational benchmarking |
| 6.10.10 | Full pilot execution, subject to approval |
| 6.10.11 | Final execution audit and documentation |

This refinement incorporates the initial pilot into Step 6.10; do not mark the older Step 6.11 pilot milestone complete until actual validation and execution have been reconciled. Controlled execution and statistical analysis remain future work.

## Step 6.10.2: Manifest loader and compatibility validation

Added `adaptive_uav_sar/experiments/manifest_loader.py` and `unittests/test_manifest_loader.py`. No fingerprinted source file was modified. `read_artifacts()` captures the nine required files as bytes, rejects unsupported schemas, invalid JSON and mismatched SHA-256 digests. This preliminary check alone does not authorize execution. `load_manifest()` checks the exact current simulator compatibility ID, recreates the approved experiment configuration, regenerates preparation reports and the request matrix, then checks the experiment/protocol identities. It reuses the existing private initialization, effective-input, approved graph and assembly helpers from `episode_identity.py` without running `verify_pair()`. The target-independent initialization cache follows the existing planner. Every named condition is checked, including aliases, rather than checking only canonical rows.

Archived witness conditions and run counts must match the required graph witnesses. The deterministic v1 exporter writes an expected plan to a temporary directory. Comparing all nine expected files byte-for-byte with the captured originals checks schemas, values, map fingerprints, request/provenance links, canonical IDs, effective input fingerprints, savings and workload metadata. Rehashed alterations still fail. Noncanonical formatting is intentionally rejected as well. The source directory is never modified; unrelated entries such as `.DS_Store` are ignored. The loader returns a frozen `ValidatedManifest` containing the typed matrix, canonical plan, read-only scenario and artifact mappings, and SHA-256 digest of the configuration (which records the other eight digests). Use the captured bytes for future execution input copies, not a fresh read of the original directory.

This validates trusted previously generated evidence and exact current inputs; it is not an independent repeat of the 28 witness simulations, nor does it authenticate the origin of the manifest. A changed runtime or fingerprinted source requires a new compatible plan; do not bypass the check. The private helper coupling is intentional to avoid changing the existing compatibility ID and duplicating deduplication rules; future changes to the v1 identity/export interfaces require corresponding loader tests.

Validation-only command:

```bash
python -m adaptive_uav_sar.experiments.manifest_loader --manifest-dir results/phase6_pilot_manifest
```

No pilot episode execution, result persistence, parallelism or resume logic was added. The next implementation step is 6.10.3, after local validation.

### Validation status

Both new Python files compile. Seven standalone artifact-integrity tests passed (0.021 seconds). The actual uploaded pilot ZIP passed the new reader's nine-file and eight-checksum validation. Seven additional real-map integration tests were authored but not run here: the complete GitHub repository cannot be cloned into the execution container because DNS resolution fails. Relevant source files and tests were read using the GitHub connector. The 711-test local regression remains the latest verified full baseline. Expected new total is 725 tests (711 + 14), pending local validation. No pilot episodes or new equivalence witnesses were executed here. The real-map test class generates an authentic test manifest with the existing validation-only witnesses once, then explicitly guards against simulation execution during loading.

```bash
python -m unittest discover -s unittests -p 'test_manifest_loader.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_2.txt
```


## Step 6.10.2 validation closure and Step 6.10.3 single episode execution

The local regression log confirms 725 tests passed in 51.636 seconds (all 14 loader tests included). The original pilot manifest validated successfully: 22,380 requests, 6,654 canonical episodes, 28 archived validation-only simulations and zero simulations executed by the loader. Step 6.10.2 is closed.

Step 6.10.3 adds `experiments/episode_executor.py` and `unittests/test_episode_executor.py`. `EpisodeExecutor(validated)` indexes canonical episode IDs from a `ValidatedManifest` and checks current simulator compatibility once at construction. `execute(episode_id)` accepts only a canonical ID, uses the prepared map and existing `ExperimentConfig`/`StrategyConfig` controls, and invokes `run_prepared_trial()` once for the explicit target and one strategy. It checks the returned strategy, target, seed, sensor, floor and compact logging contract. `EpisodePayload` contains the experiment ID, manifest digest, canonical `PhysicalEpisode`, immutable scalar summary pairs from `summary_rows()`, existing immutable belief checkpoints and region visits, and separate elapsed simulation and extraction times. Summary fields are canonical, not requested analysis labels; reconstruct requested metadata later in 6.10.8. No full snapshots, trajectory, map arrays or mutable state are returned. S6 retains its non-operational belief flag. Unexpected errors propagate; handled simulated abnormal terminations remain results. No persistence, retry, scheduling or parallel workers are implemented. Compatibility is checked on executor construction; the future coordinator must prevent code/environment changes during a run.

Both new Python files compile. Three scalar extraction tests passed in this environment; eight integration test methods require the complete repository locally (container GitHub DNS failed). Integration tests use a fresh authentic test manifest, and include real simulations, direct runner comparisons, reproducibility and serialization; these are validation runs, not pilot data. Expected full regression: 736 tests (725 + 11), pending local verification. No pilot episodes were executed here. No existing fingerprinted source was modified. Next: 6.10.4 after validation.


## Step 6.10.3 validation closure and Step 6.10.4 transactional persistence

The local regression passed all 736 tests in 61.360 seconds, including the 11 executor tests. Step 6.10.3 is closed. No pilot execution has started.

Step 6.10.4 adds `adaptive_uav_sar/experiments/result_store.py` and `unittests/test_result_store.py`. `ResultStore(path, validated, episode_ids, create=True)` creates a new SQLite database exclusively for an explicit nonempty subset of canonical IDs. The parent directory must exist. Reopening with `create=False` requires the same validated manifest and scope; a missing database is not created. Store metadata records schema version, experiment ID, manifest digest, compatibility ID and sorted scope. Each episode also retains its canonical identity. No analysis aliases are scheduled or stored as separate results.

The seven tables are `run_metadata`, `episode_status`, `execution_attempts`, `execution_errors`, `episode_results`, `belief_diagnostics` and `region_history`. SQLite foreign keys, unique keys, explicit `BEGIN IMMEDIATE` transactions and FULL synchronous mode protect the database. The scalar summary and individual history records are strict JSON in relational rows; this preserves native null/Boolean/numeric types and avoids duplicating the scientific field schema. History rows have an explicit zero-based ordinal. This is a deliberate schema choice; the later CSV exporter will flatten JSON. No full maps or event trajectories are stored here.

`begin_episode(id)` changes pending to running and returns an attempt number. `commit_episode(payload, attempt)` checks canonical identity, key controls, termination, required checkpoints, history counts and runtime values. It inserts the summary and both histories and marks the attempt and episode completed in one transaction. It returns elapsed persistence time (including validation and serialization); storing aggregate persistence timings is deferred to the coordinator. If any insertion or completion update fails, the whole result transaction rolls back and the previously committed running attempt remains. A legitimate unsuccessful search still receives completed execution status. `record_error(id, attempt, message)` writes a separate infrastructure error without any scientific result. `statuses()` and `read_result(id)` read the persisted records without replay. The store checks scope, foreign keys, result counts and attempt consistency on open; this is not a cryptographic integrity guarantee for arbitrary database edits. It does not authenticate simulator outputs or recalculate scientific metrics.

Retry and interrupted-attempt transitions are intentionally deferred to Step 6.10.6. Coordinator process locking, immutable input copies, shared map exports, execution directory metadata and scheduling will be integrated in subsequent steps. This module alone does not launch searches. It does not change any fingerprinted simulation code.

Validation: both new Python files compile. All 12 delivered database test methods passed in an isolated harness (0.226 s) using synthetic configuration, episode and history fixtures in place of the real simulator setup; this exercised actual SQLite writes, reopening, duplicate prevention, and late failure rollback. The complete real-map test fixture and full regression have not been run in this environment. The actual test file reuses the existing executor integration fixture, which generates an authentic manifest and a validation episode. Expected full regression: 748 tests (736 + 12). No pilot results have been generated. Step 6.10.4 remains pending local integration validation.

```bash
python -m unittest discover -s unittests -p 'test_result_store.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_4.txt
```


## Step 6.10.4 validation closure and Step 6.10.5 serial batch execution

The local Step 6.10.4 regression passed all 748 tests in 71.424 seconds, including all 12 result store tests. Step 6.10.4 is closed. No pilot execution has started.

Step 6.10.5 adds `adaptive_uav_sar/experiments/batch_runner.py`, `adaptive_uav_sar/run_experiments.py` and `unittests/test_batch_runner.py`. The coordinator accepts a validated manifest and either an explicit ordered tuple of distinct canonical episode IDs or a positive limit smaller than the full plan. Limit selection sorts canonical IDs lexicographically; it is deterministic but not necessarily scientifically representative. Full scope is refused, and no `--all` or resume command is enabled. The CLI supports `validate` and `run`, with `--workers 1` only. Explicit validation runs remain separate from the future pilot.

`run_serial()` creates an exclusive new output directory, copies the exact nine captured input files into `inputs/`, and saves distinct prepared arrays into `scenarios/shared_maps.npz`. Array fingerprints serve as archive keys; `execution_config.json` maps each corruption and field to its array key, records the archive checksum, experiment/manifest/compatibility IDs, ordered scope, runtime and Git provenance, and validation-only purpose. Common arrays are stored only once even when used by multiple scenarios. Git information is null if unavailable. No new map generation is performed by the coordinator beyond the initial manifest validation. Existing directories are never reused. A setup error can leave an incomplete directory for inspection; use a fresh directory for another validation run.

The runner constructs one executor and one SQLite store, claims each episode, executes it, commits the complete payload and reports progress. Each completed scientific result is durable before the next episode starts. Unexpected executor errors are recorded in the database and stop execution by default; `--continue-on-error` explicitly allows subsequent episodes after such errors and returns nonzero CLI status if errors remain. Persistence or reporting failures always stop. KeyboardInterrupt propagates; a running attempt may remain until recovery is implemented. The SQLite database is authoritative, and the JSON-lines `execution.log` and atomic-replacement `execution_summary.json` are derived bookkeeping. The summary contains durable status counts, elapsed time and aggregate simulation/extraction/persistence timings for successful commits; these timing totals and the log are not transactionally durable with the scientific result. A hard crash or filesystem failure can leave the summary missing or stale. The elapsed time includes directory setup but not manifest loading; benchmarking will measure validation separately. A fresh exclusive directory and store prevent reuse at this stage; a coordinator lock for reopening and retry transitions belongs to Step 6.10.6. No parallelism, reconstruction, CSV exports or full pilot execution have been added.

Testing: all three new Python files compile. All 12 delivered test methods passed in an isolated harness (0.243 s), exercising real batch orchestration, SQLite, archive writing, CLI parsing and injected failures using synthetic maps and simulator payloads. Authentic simulator integration and the full regression remain pending locally. Expected regression count is 760 (748 + 12). The supplied test file uses the actual executor fixture, not the synthetic harness. No actual pilot results have been produced here. No fingerprinted source files were changed.

```bash
python -m unittest discover -s unittests -p 'test_batch_runner.py' -v
python -m adaptive_uav_sar.run_experiments run --manifest-dir results/phase6_pilot_manifest --output-dir results/step6_10_5_validation --limit 3 --workers 1
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_5.txt
```

After the local checks, close Step 6.10.5 and continue to 6.10.6 (interruption and resumption), preferably in a new chat. Full pilot still requires separate approval after benchmarking.


## Step 6.10.5 validation closure and Step 6.10.6 interruption and resumption

The local Step 6.10.5 regression passed all 760 tests in 84.547 seconds, including the 12 batch runner tests. The actual serial validation run completed 3 of 3 episodes with zero errors, pending, running or interrupted episodes. Elapsed batch time (excluding manifest loading) was 0.085029 s, simulation time 0.038346 s, extraction 0.002300 s and persistence 0.001996 s. Measured throughput was 35.282 episodes/s for this tiny subset, which is not a representative estimate of the full pilot. Step 6.10.5 is closed. The three results are validation-only and do not count toward pilot execution.

### Recovery behavior

Step 6.10.6 adds `experiments/coordinator_lock.py` and `unittests/test_resume_execution.py`, and updates `experiments/result_store.py`, `experiments/batch_runner.py` and `run_experiments.py`. No schema migration is needed. A fresh run and any resume/status operation acquire a nonblocking exclusive POSIX flock on `coordinator.lock` inside the execution directory. The lock file remains permanently in place and the OS releases the lock when its owner exits or dies. Never remove the lock file while any process might own it. This is cooperative locking for a local macOS/Linux filesystem; Windows and distributed/network-filesystem coordination are not implemented. Direct ResultStore callers must respect the coordinator lock when recovering attempts.

Resume validates the nine archived inputs from `inputs/` using `load_manifest`, not the original source directory. It checks execution configuration identity, the original proper validation scope, shared archive checksum and exact regenerated array fingerprints; it opens the existing store with the same scope and verifies stored identities, attempt history, foreign keys, completion/history counts and the readable compact records and key controls of every completed episode. These checks detect inconsistencies, not arbitrary malicious modification or scientific correctness. Execution configuration ordering is preserved from the archive; the v1 store binds the set of selected IDs, not their order. The compatibility fingerprint is unchanged because no fingerprinted simulation source is modified.

A running attempt left by a crash or failed persistence is converted to interrupted in a single transaction after obtaining the lock. A pending or interrupted episode can start a new attempt; an error can start one only with explicit `--retry-errors`. Attempt numbers monotonically increase, old error/interrupt records remain, and completed results are never replayed or overwritten. Each invocation attempts each eligible ID at most once. A valid simulated unsuccessful termination remains a completed scientific result. A keyboard interrupt propagates and can leave a running attempt; a later resume recovers it. A hard interruption after commit but before writing the derived log cannot cause replay because SQLite controls eligibility. Database/reporting errors stop; executor exceptions stop by default, or continue only with explicit `--continue-on-error` on the current invocation. No new scope, changed seeds, new target selection or full pilot is allowed. A partially initialized directory without valid metadata and store is rejected; it is not automatically repaired.

### CLI and bookkeeping

```
python -m adaptive_uav_sar.run_experiments status --output-dir results/step6_10_5_validation
python -m adaptive_uav_sar.run_experiments resume --output-dir results/step6_10_5_validation --workers 1
```

Status acquires the same lock, checks saved data, and reports durable counts without recovering attempts or running simulations. It refuses active directories; opening SQLite can perform its normal journal recovery. The completed Step 6.10.5 directory can be resumed as a no-op with 3 previously completed and 0 newly completed. Resume appends to the existing execution log and replaces the derived summary; the original inputs, map archive and execution configuration are not overwritten. `--retry-errors` explicitly includes errored episodes; it is not an automatic retry loop. The CLI exits nonzero if resume ends with incomplete scope. The full pilot remains disabled.

Summary counts and simulation/extraction timings are cumulative from committed SQLite rows. Elapsed, persistence and throughput refer only to the current invocation, with throughput based on newly completed episodes; previous persistence time is not recoverable reliably from SQLite v1. The summary identifies these timing semantics explicitly. Manifest validation is excluded from elapsed time, and resume auditing is included. Log/summary are derived and may be stale after a hard crash; never use them to determine which episodes to repeat. Status is authoritative for durable counts. Benchmarking should separately measure validation, resume audit, progress reporting overhead and any cumulative wall time needed across invocations.

### Tests and next step

Four production Python modules (one new, three replaced) and one new test module compile. The isolated harness executed 38 methods: 12 previous result-store tests, 12 previous serial batch tests and 14 new recovery tests, using real SQLite, filesystem/map operations and cross-process flock with synthetic simulator/manifest fixtures. The new tests use the existing authentic executor fixture in the actual repository; genuine map/manifest/simulator integration and the full regression are pending local execution. Expected full regression: 774 tests (760 + 14). No additional pilot results were generated here. No remote GitHub changes were made. Proceed to 6.10.7 parallel execution only after local validation. Full pilot still requires separate approval after benchmarking.

```bash
python -m unittest discover -s unittests -p 'test_resume_execution.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_6.txt
```


## Step 6.10.7 - Parallel execution (implemented; local integration pending)

Step 6.10.6 closed: 774 local regression tests passed in 133.189 seconds, including all 14 recovery tests. The existing three-episode validation run resumed with 3 previously completed, 0 newly completed and 0 errors. Its cumulative simulation/extraction timings were unchanged. The full pilot has not started.

The CLI now accepts positive integer worker counts for `run` and `resume`, defaulting to one. One worker retains the in-process serial path. More than one uses `ProcessPoolExecutor` with an explicit spawn context. Each process validates the archived manifest and checks identity against the coordinator once during initialization, then reuses its own executor and prepared maps. Only compact payloads or ordinary exception envelopes cross processes. No worker opens the result store or writes execution artifacts. The coordinator claims an episode before submission, keeps at most one outstanding task per worker, and commits returned payloads under the original attempt number. The actual worker count is capped by the number of eligible episodes. Scientific identity is independent of worker count and completion order. The initial worker count stays in execution_config.json; each invocation records its requested count in the log and derived summary. Existing v1 stores and serial directories remain compatible.

On ordinary executor errors, record the error separately and stop by default, or continue if explicitly requested. Pool failures, initialization/transport failures, persistence failures and interruption stop scheduling. Closing the iterator cancels queued futures and waits for running workers before releasing the lock. Uncommitted claims remain running for explicit recovery; completed results are never repeated. Ctrl-C is handled by the coordinator, with workers ignoring SIGINT; shutdown can wait for in-flight simulations. No mid-episode checkpoint or immediate forced worker termination is implemented. Hard coordinator death may leave worker computations briefly running, but workers cannot commit results. The OS lock protects coordinator operations.

Startup revalidates the manifest once per worker, increasing startup cost and memory; benchmark this before choosing a production worker count. The existing elapsed time includes worker startup but excludes coordinator manifest loading. Parallel summed simulation/extraction times are CPU-work-like wall-time totals across episodes and may exceed invocation elapsed time. They are not elapsed batch times. Full pilot remains blocked; no `--all` support yet.

Files: new experiments/parallel_execution.py and unittests/test_parallel_execution.py; replace experiments/batch_runner.py, package run_experiments.py and unittests/test_batch_runner.py (the former invalid-worker test now rejects 0 rather than 2). No fingerprinted simulator code or database schema changes. The implementation uses the locally delivered 6.10.6 source, since GitHub main inspected during implementation was still at 6.10.5. Verify local files and commit the latest versions before relying on remote source.

Verification here: 42 isolated tests passed in 1.401 seconds (12 store, 12 serial batch, 14 recovery, 4 new scheduler tests) with synthetic simulator fixtures and real SQLite. Separate actual spawn probe with importable synthetic worker fixture passed two-process payload/error transport and abrupt worker death propagation. Four new authentic integration tests remain to run locally; expected total regression count 782 (774 + 8). No actual pilot simulations were run here.

```bash
python -m unittest discover -s unittests -p 'test_parallel_execution.py' -v
python -m adaptive_uav_sar.run_experiments run --manifest-dir results/phase6_pilot_manifest --output-dir results/step6_10_7_parallel --limit 21 --workers 2
python -m adaptive_uav_sar.run_experiments run --manifest-dir results/phase6_pilot_manifest --output-dir results/step6_10_7_serial --limit 21 --workers 1
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_7.txt
```

Next: Step 6.10.8 analysis reconstruction and batch exports after local validation. Keep all validation runs separate from the full pilot, which requires separate approval after representative benchmarking.


## Step 6.10.8 - Analysis reconstruction and batch exports (implemented; local integration pending)

### Close Step 6.10.7

The local regression passed all 782 tests in 162.399 seconds, including the actual spawn equivalence test and all eight parallel execution tests. Both validation runs completed 21 canonical episodes with no errors. Serial (one worker) elapsed time was 0.670981167 s, and parallel (two workers) elapsed time was 3.118965083 s; aggregate simulation times were 0.574862295 s and 0.577588873 s, respectively. The measured speedup was approximately 0.215x and efficiency 10.8%. These small batches are dominated by overhead and should not determine the pilot worker count. The separate manual 21-episode database equality comparison output was not supplied; the automated equivalence integration test passed. No full pilot execution has started.

### What reconstruction does

The existing manifest and equivalence plan remain unchanged. Step 6.10.8 adds `experiments/analysis_reconstruction.py` and `experiments/batch_exports.py`. The CLI gains `export`. These operations reuse audited canonical physical results, not new simulation runs. Export takes the existing coordinator lock, revalidates archived manifest bytes, execution scope, compatibility and shared maps, opens the existing SQLite store, and audits its committed results. It never recovers attempts, retries errors or launches a search.

The physical results table has one row per completed canonical episode, with its canonical plan identifiers, complete scalar summary and measured simulation/extraction durations. The analysis table has one row per original request whose source episode is in the selected execution scope. It includes incomplete selected requests with `result_available=False`, explicit `execution_status`, and blank scientific outcomes. Requests outside the execution scope are absent, not marked pending or failed. The archived `status` column in both manifest-derived tables remains the original planning status; `execution_status` is the actual durable execution state. A completed physical simulation can be unsuccessful scientifically, which must be distinguished from an infrastructure error or missing result.

Field ownership is explicit:

| Field group | Authoritative source |
|---|---|
| Requested strategy, corruption, epsilon, target, sensor seed, group, label and provenance | Original manifest row |
| Canonical identifiers, strategy/corruption/epsilon and request fanout | Episode plan |
| Execution status and result availability | SQLite |
| Detection, distance, coverage, observation, sweep, recovery and initial/final operational belief metrics | Canonical physical result (equivalence checked) |
| Policy information-use flags | Existing `strategy_metadata` for requested strategy |
| Requested map TV, corruption seed, map information metrics and raw corrupted/reference ratios | Original prepared-map metadata and manifest diagnostics |
| Pre-floor support and target probability for corrupted-prior policies | Requested map metadata and requested pre-floor cell probability |
| Pre-floor support and target probability for S1/S4/S6 | Canonical initialized prior metrics (blank when not executed) |
| Belief checkpoints and region visits | Physical episode ID and ordinal, never duplicated for analysis aliases |

S6 retains placeholder belief metrics for auditing but is explicitly flagged `belief_is_operational=False`; they must not be interpreted as operational Bayesian beliefs. Undefined probability ratios and missing metrics remain blank in CSV. A successful or unsuccessful scientific outcome is only populated when a result is available. The `source_episode_id` foreign key joins analysis rows to `episode_results.csv` and both history tables. Multiple request rows sharing a physical ID are not independent samples. Group and label overlap must also be respected in later statistical analysis. No aggregation or inference is introduced here.

### Export directory

```
exports/
  episode_results.csv
  analysis_results.csv
  execution_status.csv
  histories/
    belief_diagnostics.csv
    region_history.csv
  export_summary.json
```

The history files use the existing dataclass fields and are streamed one physical episode at a time. Scalar summaries are retained for the join. CSV schemas and row order are deterministic, even for an empty result table. The export summary records full planned counts, selected/completed counts, durable status counts, experiment identity and SHA-256 for each CSV. No existing export is overwritten; `--export-dir` chooses a new destination for a later snapshot. Exports cannot be written under immutable inputs or scenarios directories. All output is staged first, then published into an exclusively created destination; `export_summary.json` is published last as a completion marker. A hard crash during publication can leave an incomplete export directory, which must not be used as a complete export; use a fresh destination. Export is derived data, not a replacement for SQLite or a cryptographic signature. SQLite may perform normal journal recovery on open. The v1 execution schema remains validation-only; pilot authorization and purpose handling will be extended only at the approved full-pilot step.

### Validation

The archived pilot manifest was inspected directly: 22,380 analysis rows map to 6,654 canonical physical IDs. All fanout counts and direct request links were consistent. The first 21 canonical IDs in lexicographic order select 67 analysis requests (A=5, B=31, C=31). A complete pilot would export 6,654 physical rows and 22,380 analysis rows, with histories stored once per physical episode. The 21-episode validation batches should each export 21 completed physical rows and 67 completed analysis rows.

Ten delivered test methods passed in the isolated environment (six reconstruction tests, four batch-export tests). The latter used actual archived manifest tables, the real batch/store/export infrastructure and SQLite with synthetic simulator payloads, maps and mocked loader validation. A separate full-archive reconstruction check used synthetic scientific summaries for all 6,654 IDs and verified all 22,380 requests and the 21-to-67 subset. All four Python files compiled. One additional test compares reconstructed aliases directly against authentic named simulations for every present nontrivial equivalence rule; it has not run here. Authentic integration and full regression remain pending on the local repository. Expected total: 793 tests (782 + 11). No new actual pilot episodes or remote GitHub changes were made.

```bash
python -m unittest discover -s unittests -p 'test_batch_exports.py' -v
python -m adaptive_uav_sar.run_experiments export --output-dir results/step6_10_7_serial
python -m adaptive_uav_sar.run_experiments export --output-dir results/step6_10_7_parallel
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_8.txt
```

After local verification, proceed to Step 6.10.9, integrated validation and representative benchmarking. Full pilot still requires separate approval. The new implementation is based on the exact previously delivered Step 6.10.7 files and inspected simulator interfaces; no fingerprinted source files were changed.


## Step 6.10.8 closure and Step 6.10.9 - Integrated validation and benchmarking

Step 6.10.8 is complete: the local regression passed 793 tests in 187.603 seconds, including all 11 export tests and the authentic named-alias comparison. Josh reported empty diffs for the serial and parallel analysis and history CSVs. The separate export summaries were not supplied. No pilot has been launched.

### Benchmark design

Use the existing CLI rather than changing simulator code or execution semantics. The new `adaptive_uav_sar/experiments/benchmark.py` is a separate entry point. It validates the original manifest, selects deterministic nested proper subsets (private sampling seed 6209), and starts independent CLI processes for each worker count. First cover marginal canonical strategy, corruption and epsilon levels, then every populated canonical (strategy, corruption, epsilon) stratum, then approximately proportional allocation by population deficit. Randomize within strata, independently of sensor RNGs. This is a coverage-oriented benchmark, not a statistical sample for final scientific inference. On the archived pilot, 21/60/200 physical episodes cover 80/188/656 analysis requests and 21/58/58 canonical strata respectively. All three sizes cover all seven strategies, seven corruptions, four epsilon levels and three sensor seeds; only the 200 subset covers all requested target labels including unlabeled. Benchmark workers default to 1, 2, 4; sizes default to 21, 60, 200. This produces nine isolated runs totaling 843 physical executions, including repeated validation episodes. The maximum benchmark size is 200; worker counts are limited to 1..8. No full pilot execution or reuse/import of validation results is enabled.

For each configuration record CLI wall time, batch elapsed time, committed simulation/extraction/persistence timings, empirical median/p95/max simulation time, sampled peak summed process-tree RSS, database and export logical sizes, scope coverage, file checksums and scientific digest. RSS is sampled approximately every 100 ms, may miss transient peaks and can double-count shared memory; unavailable measurements are null. Process startup/IPC/validation overhead is included in CLI wall time; no direct IPC measurement is claimed. Each run exports and checks expected fanout, checksums and equality of scientific summaries and histories across worker counts. A completed no-op resume is timed and checked for unchanged scientific digest and attempt count. Earlier execution summaries are preserved in benchmark_report.json even though the per-run summary becomes the no-op resume summary. Actual interruption recovery has already been tested in 6.10.6/7; this harness tests completed resume only. The report is updated after each validated configuration. A failure stops the benchmark; existing directories are never overwritten. A fresh directory is needed to repeat it.

Projection: when every physical stratum is represented, estimate aggregate simulation plus extraction time using stratum population times observed stratum mean. A rough wall estimate scales measured batch elapsed time by the ratio of estimated full work to sampled work; it includes startup overhead and assumes comparable efficiency, so may overestimate or underestimate. Database and CSV size projections scale by physical count, separately from fixed archived inputs/maps, and are rough logical-size estimates. Do not choose final worker count from the small smoke batch alone. Compare 200-episode configurations and available memory/storage, optionally repeat if results are noisy, before asking for explicit approval to execute the full pilot.

### Validation and next action

Eight isolated tests passed (1.498 seconds) with real SQLite and subprocess operations, plus actual archived manifest coverage checks. One additional authentic integration test exercises the real runner with three episodes and one/two workers; it is pending local execution. Expected full regression is 802 tests (793 + 9). No fingerprinted simulator files changed. Benchmark implementation delivered; Step 6.10.9 remains open until local resource results and audit are reviewed.

```bash
python -m unittest discover -s unittests -p 'test_benchmark.py' -v
python -m adaptive_uav_sar.experiments.benchmark --manifest-dir results/phase6_pilot_manifest --output-dir results/step6_10_9_benchmark
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_9.txt
```

Review benchmark_report.json and regression_step6_10_9.txt before Step 6.10.10. Full pilot requires separate explicit approval.


## Step 6.10.9 closure and Step 6.10.10 - Full pilot execution

Step 6.10.9 is complete. The local regression passed all 802 tests in 221.967 seconds. All nine benchmark configurations completed, totaling 843 validation executions across 200 distinct canonical IDs. No infrastructure errors were reported. All 58 physical strata were represented in the 60- and 200-episode subsets. The nine recorded scientific digests, analysis, execution-status and history checksums were checked for equality across worker counts within each subset size; all matched. Benchmark manifest digest 3f469f868a120d64bff2f255e6a7c0d08deddc3381262a758ded03042b8460ff matches the original archived manifest. Validation results are not imported into the pilot.

### Resource review and approval

The 200-episode batch elapsed times for one, two and four workers were 4.052, 4.970 and 4.237 seconds; measured full CLI run times were 6.793, 7.618 and 6.859 seconds. Sampled peak run process-tree RSS was 145.7, 440.7 and 730.8 MB respectively (summed RSS, potentially double-counting shared pages). The serial export reached about 255.8 MB sampled RSS. Serial full-pilot batch projections from the 60- and 200-episode subsets were 134.65 and 135.47 seconds. The larger sample projects approximately 68.14 MB SQLite, 50.58 MB CSV exports and 15.35 MB fixed inputs/maps (134.07 MB core artifacts). Allow at least 500 MB free disk space; projections are not guarantees. Nested samples are not independent and parallel startup overhead may make parallel extrapolation pessimistic. Further optimization is not required for this pilot.

Josh explicitly approved the full pilot on December 11, 2026, with one worker, fail-fast error handling, no imported validation results, original pilot sensor seeds 1000/1001/1002, search budget 20,000 cell units, P_D=0.8, compact checkpoints, region histories, entropy logging disabled and full belief snapshots disabled. The original experiment ID is exp_295946fda1057eda8627c1c89cd3321fb364cf64c13835576e26a5abab349b75. Use the original validated manifest at results/phase6_pilot_manifest and a new directory results/phase6_pilot_execution. Do not regenerate or bypass incompatible manifests silently.

### Implementation

`run_experiments run --all` is an explicit alternative to `--limit` or `--episode-id`. `select_scope(..., all_episodes=True)` selects all canonical IDs in lexicographic order and requires the pilot seed schedule. Ordinary limits and ID lists still require proper validation subsets; conflicting or absent scope flags fail. Full executions are labeled `purpose=full_pilot`, derived from the validated scope. Reopening requires that the full scope matches the ordered canonical inventory exactly. Status, resume and exports support both purposes; existing validation directories remain compatible. The SQLite schema and scientific fingerprints are unchanged. Each episode still commits and logs independently. Full-pilot progress callbacks now run every 100 finished attempts, on error and at the end of the eligible scope to avoid repeated full-store scans. Incomplete selected requests remain explicit missing results, not failed searches. No automatic full-pilot import or rerun is introduced.

Changed files: adaptive_uav_sar/experiments/batch_runner.py, adaptive_uav_sar/experiments/batch_exports.py, adaptive_uav_sar/run_experiments.py, unittests/test_batch_runner.py; new unittests/test_full_pilot.py. Six new test methods cover full authorization, nonpilot rejection, CLI forwarding/conflicts, interrupted full-scope recovery/export, and scope/purpose tampering. Existing CLI guard test now rejects conflicting flags instead of rejecting the approved all flag. Four scope/CLI tests and two full-scope infrastructure tests passed in an isolated harness using real archived plan rows (6,654 episodes, 22,380 requests), real SQLite, actual batch/export code and synthetic simulator payloads/maps with mocked loader compatibility. Authentic full-scope integration tests are bounded to at most two real completed episodes and deliberate interrupts; they do not execute the pilot. Expected local full regression: 808 tests (802 + 6). No actual pilot simulations were executed in the assistant environment, and no remote repository files were changed.

### Local run procedure

```bash
python -m unittest discover -s unittests -p 'test_full_pilot.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_10.txt
python -m adaptive_uav_sar.run_experiments validate --manifest-dir results/phase6_pilot_manifest
python -m adaptive_uav_sar.run_experiments run --manifest-dir results/phase6_pilot_manifest --output-dir results/phase6_pilot_execution --all --workers 1
python -m adaptive_uav_sar.run_experiments status --output-dir results/phase6_pilot_execution
python -m adaptive_uav_sar.run_experiments export --output-dir results/phase6_pilot_execution
```

Only launch after the local tests pass and validation confirms the approved experiment ID and counts. If interrupted, resume the same execution directory with `python -m adaptive_uav_sar.run_experiments resume --output-dir results/phase6_pilot_execution --workers 1`; inspect errors before explicitly retrying them. Do not delete or overwrite the run directory. Once complete, expect 6,654 completed physical episodes, 22,380 completed analysis requests and no pending/running/interrupted/error statuses. A scientifically unsuccessful search can still be a completed episode. Send regression_step6_10_10.txt, execution_summary.json and exports/export_summary.json for review before Step 6.10.11. Step 6.10.10 remains open pending actual local pilot execution and evidence; the pilot has not yet started at the time of this update.

## Step 6.10.10 closure and Step 6.10.11 - Final pilot audit

The full pilot was executed on December 11, 2026. The local regression passed all 808 tests in 249.826 seconds. The execution summary reports 6,654 newly completed physical episodes, no previous results, one worker, and zero pending, running, interrupted or infrastructure-error episodes. The export summary reports 22,380 completed analysis requests, 6,654 completed physical episodes and five CSV SHA-256 digests. Both summaries identify the approved experiment. The export manifest digest matches the original uploaded manifest and benchmark report, and the original archived manifest file checksums have been independently checked. Step 6.10.10 is complete on this evidence.

Actual batch time was 146.8257 seconds (45.319 episodes/second), versus the 135.4716-second population-weighted benchmark projection (8.38% above projection). Simulation, extraction and persistence consumed 130.7924, 5.5801 and 5.7048 seconds respectively. These are execution timings, not UAV search distances or detection rates. The 15,726 eliminated requests represent 70.27% fewer physical executions than executing every analysis request separately.

The final audit is a separate module, `adaptive_uav_sar/experiments/pilot_audit.py`, with new tests in `unittests/test_pilot_audit.py`. It locks the idle execution directory, validates the archived manifest and maps via the existing loader, verifies full scope and summary identities/counts, checks SQLite integrity and foreign keys, checks all durable results and attempt records through ResultStore, and applies conservative distance/budget, probability, observation and checkpoint invariants. It hashes the actual five CSV files and regenerates the expected exports in a temporary directory from the database and manifest; the original files are not overwritten. The regenerated checksums must match exactly. It also computes a timing-independent digest of all scientific records. With the previous benchmark report, it filters those records by the archived 21-, 60- and 200-episode scopes and checks the previous scientific digests for all nine configurations. This compares independently executed results for 200 distinct physical episodes. The audit captures provenance and actual logical artifact sizes, and reports termination counts and history row counts. It is a consistency audit, not a proof that every physical simulation was scientifically correct; regeneration shares the production export implementation. Existing lock and ResultStore interfaces are reused (the store is switched to SQLite query-only after opening; the independent integrity/digest connection is opened in read-only mode). No simulation or recovery methods are called. The JSON report is written to a new path outside the pilot directory only after all checks pass.

Run:

```bash
python -m unittest discover -s unittests -p 'test_pilot_audit.py' -v
python -m adaptive_uav_sar.experiments.pilot_audit --output-dir results/phase6_pilot_execution --benchmark-report results/step6_10_9_benchmark/benchmark_report.json --report results/phase6_pilot_audit.json
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_11.txt
```

Eight isolated tests passed using native Python and real SQLite; the ninth test uses the authentic simulator fixture and verifies that a validation directory is rejected without replay. Expected regression count is 817 (808 + 9). The final actual audit has not yet been run because the pilot database and CSVs remain on Josh's Mac. Step 6.10.11 remains open until the report and local regression are reviewed. Do not rerun the pilot merely to perform the audit. Scientific interpretation and formal aggregation remain subsequent work; reused requests must not be treated as independent observations.

## Step 6.10.11 closure - Final audit passed

The local final audit reported `passed`, with zero new simulations. All 817 regression tests passed in 265.406 seconds, including all nine audit tests. All 6,654 physical episodes and 22,380 analysis requests were verified, with 6,654 completed execution attempts and no other attempt outcomes. The audit verified SQLite integrity, scientific consistency, archived inputs, five export checksums and regenerated exports. The 21-, 60- and 200-episode benchmark scopes matched all nine earlier configurations exactly (200 distinct physical episodes).

The pilot contains 55,473 belief checkpoints and 48,819 region visits. Total logical artifact size is 141,530,426 bytes (141.53 MB). Of the canonical physical episodes, 6,492 detected the target and 162 exhausted the budget; no other termination categories were reported. The descriptive physical detection rate is 97.5654%. This is not an estimate of the detection rate among reconstructed requests or real-world SAR missions. Strategy-level comparisons and statistical analysis remain future work.

Recorded execution provenance: Git commit `14c7ac86bb89d180cd9272cf7fb06aa5d3e54442`, clean working tree, Python 3.11.18, NumPy 2.4.6, macOS 15.0.1 arm64. Scientific SHA-256: `e5e6f17859702f08e201cefd2063dd1300340684009548ec47e977030d25d8d9`. Retain `results/phase6_pilot_audit.json`, the original execution directory, benchmark report and regression logs as evidence.

All eleven substeps of Step 6.10 are complete. No rerun is required. This closure supersedes earlier pending-validation statements in the chronological record. The audit is a consistency check, not a replay of every episode; export regeneration shares the production reconstruction code. Preserve matched conditions and shared physical episode identities in subsequent analysis.

## Step 6.11 - Pilot analysis and protocol approval (2026-12-12)

The original pilot execution milestone was fulfilled in Steps 6.10.10-6.10.11. Step 6.11 was therefore redefined as preliminary pilot analysis and experimental refinement, completed as one research step without numbered implementation substeps. No additional simulations were run.

### Approved analysis methodology

Use Group B as the primary matched comparison population, Group A for original scenario-selection provenance and Group C for flooring sensitivity. Deduplicate named conditions within each comparison, retain physical episode identities and overlapping labels, and weight unique target-map conditions equally with equal sensor repetitions within each condition. Compare strategies at matched target coordinates, requested corruption and seed, with matching epsilon where relevant. S5(E0) and S7(E0) remain aliases of S3 and S2; omit them from pooled baseline policy rates to avoid double weighting. Treat C0 separately from displacement. Distinguish requested corruption metadata from operational priors and exclude S6's placeholder belief from belief-learning analyses.

Primary outcomes remain success rate and cumulative detection versus distance. Evaluate detection by 5,000, 10,000, 15,000 and 20,000 cell units, without changing the simulator budget. A failure stays in the denominator. Penalized distance is the actual detection distance for a successful search and the full 20,000-unit budget for an unsuccessful search; lower is better. This is a derived performance metric, not actual distance traveled. Keep raw unsuccessful detection distances missing. Successful-only mean/median distance are secondary; normalized cumulative detection AUC equals 1 minus mean penalized distance divided by the common budget.

The pilot is descriptive and exploratory. Defer formal paired uncertainty estimates to Step 6.13; preserve matched seeds and shared physical episode dependencies. The 30-seed schedule includes the three inspected pilot seeds; consider a sensitivity analysis on seeds 1003-1029. Neither analysis generalizes to randomly sampled targets, new maps or new corruption realizations.

### Pilot findings

The balanced Group B E0 population contains 945 named conditions per strategy (45 coordinates x 7 maps x 3 seeds). These are not independent physical executions across strategies or maps. The pilot as a whole contains 6,654 physical episodes and 22,380 reconstructed requests.

| Strategy | Success rate | Mean penalized distance (cell units) |
|---|---:|---:|
| S1 | 91.11% | 4198.41 |
| S2 | 100% | 2467.41 |
| S3 | 86.67% | 5357.80 |
| S4 | 100% | 5371.40 |
| S5 (E0) | 86.67% | 5357.80 |
| S6 | 100% | 4203.68 |
| S7 (E0) | 100% | 2467.41 |

S2 has lower penalized distance than S3 in 342 matched conditions; S3 is better in 3, and 600 tie. S3's mean penalty is 2890.39 units higher and its success rate is 13.33 percentage points lower. S2 reaches 100% detection by 10,000 units; S3 reaches 76.51% there and 86.67% by 20,000. These results motivate retaining the full budget, rather than changing it to favor a particular policy.

S3 failure rates by C0-C6 are 8.89%, 11.11%, 15.56%, 13.33%, 20.00%, 6.67% and 17.78%. Among the five distinct baseline policy labels (S1/S2/S3/S4/S6), pooled family failure rates are 5.11% for incorrect confidence, 4.44% for displacement and 4.22% for relative weighting. S3-only family rates are 16.67%, 13.33% and 12.22%, respectively. These are conditional on the selected configurations, not general rankings of corruption families.

In the common four-epsilon cohort for entirely unsupported target regions (54 matched conditions per strategy per epsilon), S5 success is 22.22%, 33.33%, 100% and 100% at E0-E3 respectively; S7 reaches 100% at all four levels. Flooring improves adaptive recovery in this cohort but does not eliminate its efficiency disadvantage versus fixed search. Retain all epsilon levels.

Across the physical workload, 162 searches exhaust their budget: 93 cell coverage failures and 69 region coverage failures, with no sensor failures or abnormal terminations. S3's 126 named failures occur at 42 map-target pairs across all three pilot seeds; 60 have zero initial target-cell probability and 66 have positive initial probability. This indicates that coverage limitations are not exclusively caused by lost probability support. Correct-prior S1 also fails on some targets. Belief recovery and physical recovery must be distinguished; improved rank alone does not guarantee timely visitation. Greedy revisits are a plausible mechanism, not a demonstrated universal causal explanation.

### Protocol decision and next research direction

Josh explicitly approved retaining the existing protocol and all seven strategies unchanged on 2026-12-12. Keep the reference map, target selection, C0-C6, E0-E3, 20,000-unit budget, detection probability 0.8, sensing/logging settings and controlled seeds 1000-1029. Do not add or replace a strategy in this experiment. The pilot provides meaningful performance separation and flooring variation; no design change is required before controlled execution.

Discuss with Prof. Franz Kurfess in the next research update: investigate reinforcement learning (potentially hierarchical RL) as a future region-selection mechanism using the Bayesian belief and relevant search state. The motivation is that greedy posterior-mass selection can repeatedly revisit high-probability regions and delay exploration, even with a correct prior; belief rank can recover before physical search succeeds. A learned policy could balance exploitation of belief with exploration, coverage, travel cost and the remaining budget. Exploration during training does not guarantee exploration at deployment; reward, state, actions and evaluation must be designed accordingly. This is a proposed extension to discuss with Franz, not an approved change to S1-S7 or evidence that RL will outperform them.

Step 6.12 must validate a new controlled manifest (projected 223,800 requests, 111,090 named conditions and 66,540 canonical episodes), deliberately extend the current pilot-only full-workload guard, and obtain separate explicit authorization before launching the controlled run. Step 6.13 performs full aggregation, paired statistical analysis and plots; Step 6.14 interprets and documents findings.

### Analysis implementation and verification

Delivered new files `analysis/analyze_pilot.py`, `analysis/README.md` and `unittests/test_pilot_analysis.py` in `step6_11_implementation.zip`, with generated tables and plots in `step6_11_pilot_results.zip`. The previous analysis run reported five focused unit tests passing and successful execution against uploaded pilot CSVs; the full local regression and integration of these files have not been reported by Josh. No existing simulator or execution infrastructure changed. The last verified full local regression remains 817 tests from Step 6.10.11.

From the repository root, activate the virtual environment, install pandas if needed, and run:

```bash
python -m unittest discover -s unittests -p 'test_pilot_analysis.py' -v
python analysis/analyze_pilot.py --inputs results/phase6_pilot_execution/inputs --exports results/phase6_pilot_execution/exports --output results/phase6_pilot_analysis
```

Use a new output directory if the destination already exists. Preserve original execution artifacts. Scientific pilot review and protocol approval are complete; verify local analysis integration before controlled execution. No controlled execution has been authorized or launched.

## Step 6.12 closure - Controlled experiment completed and audited (2026-12-12)

The approved scientific protocol and all seven strategies remain unchanged. All four substeps are complete. This closure supersedes earlier pending-execution and pending-validation statements in the chronological record.

- 6.12.1: The controlled manifest was generated and validated with 30 seeds (1000-1029), 223,800 requests, 111,090 unique named conditions, 66,540 canonical physical episodes and 157,260 eliminated executions (70.27%). Each seed has 2,218 physical episodes. Seven applicable equivalence rules passed 28 witness runs; R8 was not applicable. No full search was executed during manifest validation.
- 6.12.2: Full controlled execution was enabled with explicit `--all`; full extended-schedule execution remains blocked. Existing pilot behavior and scientific compatibility were preserved. All 834 local regression tests passed, including the five pilot-analysis tests and twelve controlled-execution tests. A controlled smoke test completed three physical episodes and reconstructed eleven requests without errors.
- 6.12.3: All 66,540 physical episodes completed in a single invocation using one worker, with no infrastructure errors or interrupted attempts. All 223,800 requests were exported. Batch runtime was 2,242.599 seconds (37m 23s), including 2,056.161 seconds of simulation, 72.418 seconds of extraction and 57.012 seconds of persistence. Throughput was 29.671 episodes/s. The earlier runtime projection was not a guarantee.
- 6.12.4: The controlled audit passed, checking durable records, SQLite integrity, scientific invariants, five CSV checksums and regenerated exports. The audit ran zero simulations. All 6,654 overlapping pilot episodes and 22,380 associated requests passed exact scientific reproducibility checks (seeds 1000-1002). The other 59,886 episodes use seeds 1003-1029.

### Recorded results and provenance

The audited dataset contains 745,388 belief checkpoints and 678,848 region-history records. Logical artifact size is 1,635,805,276 bytes (1.636 GB). The physical termination counts are 62,378 detected and 4,162 budget exhausted, with no other termination categories. Physical detection rate is 93.75% (pilot 97.57%); the additional 27 seeds alone have 55,886 detections and 4,000 failures out of 59,886 episodes (93.32%). These are descriptive execution-population rates, not balanced scientific estimates. The cause of the additional failures is not established by the audit; distinguish region coverage, cell coverage and sensor failures in subsequent analysis.

- Experiment ID: `exp_7bbd8f0711f1b986dab54dd22b5d0301881c350f5de4ed9ffd49b58b399b78fe`
- Manifest digest: `f99743c8c7ed7f5606e688dd14e482418c907afb4e5437f732138c643a08a245`
- Compatibility ID: `compat_059e64227b60014c656235a5868151147afad08f846b0fb589b217134a9e703a`
- Scientific SHA-256: `0d023bbd8ca889106a9cc8c3b5d8454ae5fb7598534fbee5aaab5f7520b47aba`
- Overlap scientific SHA-256: `e5e6f17859702f08e201cefd2063dd1300340684009548ec47e977030d25d8d9` (exact original pilot match).
- Execution Git commit: `b5bdd586f87f40780265a6ee9368e89f835cc781`, clean working tree; Python 3.11.18, NumPy 2.4.6, macOS 15.0.1 arm64.

The audit is a consistency check, not independent replay of every episode. Export regeneration shares the production reconstruction implementation. No rerun or simulator changes are required.

### Step 6.13 handoff

Preserve the original pilot and controlled artifacts. Reuse the pilot analysis implementation where appropriate, checking any pilot-specific seed/count assumptions. Use Group B for balanced matched comparisons, Group A for original scenario-specific comparisons, and Group C for common-cohort floor sensitivity. Deduplicate requested labels and preserve shared physical episode identities; do not treat aliases as independent observations. Report success and cumulative detection as primary metrics, with budget-penalized distance and successful-only distances as secondary metrics. Compare failure rates by strategy, corruption configuration/family (C0 separately), target scenario and epsilon on appropriate matched cohorts. Inspect failure mechanisms and operational belief histories. Define the paired uncertainty estimation and weighting before computing formal inference; account for repeated target coordinates and shared seeds across maps and strategies. Include sensitivity to excluding the three previously examined pilot seeds. Results are conditional on one fixed reference map, fixed corruptions and selected targets; more sensor seeds do not establish real-world generalizability. Step 6.14 interprets the findings. Retain the proposed RL/HRL region-selection extension for discussion with Franz; do not alter S1-S7 in this experiment.

### Local artifacts and commands

Keep `regression_step6_12_2.txt`, `results/phase6_controlled_manifest/`, `results/phase6_controlled_smoke/`, `results/phase6_controlled_execution/` and `results/phase6_controlled_audit.json`. Preserve `results/phase6_pilot_execution/` and `results/phase6_pilot_audit.json` for overlap provenance. The controlled execution directory contains archived manifest inputs, shared maps, SQLite results, execution summaries/logs and CSV exports. Generated outputs need not be committed to Git.

The completed audit command was:

```bash
python -m adaptive_uav_sar.experiments.controlled_audit --output-dir results/phase6_controlled_execution --pilot-manifest-dir results/phase6_pilot_execution/inputs --pilot-audit-report results/phase6_pilot_audit.json --report results/phase6_controlled_audit.json
```

Do not rerun this command over an existing report path merely to repeat validation. The current next step is analysis, not further experiment execution.

## Steps 6.13-6.14 - Controlled analysis and findings (2026-12-12)

Step 6.13 is complete. The approved analysis uses the existing pilot helpers with `analysis/analyze_controlled.py`, documented in `analysis/CONTROLLED_ANALYSIS.md`. The controlled analysis ran against the audited exports without executing simulations. All 14 focused local analysis tests passed in 5.969 seconds (`regression_step6_13_1.txt`); the last reported full regression remains 834 tests. The complete analysis reports zero warnings, matches the audited scientific fingerprint and audit-file hash, and all 90 generated output hashes were independently verified against the compact result ZIP.

The approved inference uses globally paired seed blocks, 10,000 bootstrap draws (RNG seed 613), 95% pointwise percentile intervals, crossed coordinate/seed sensitivity, and fixed-condition Wilson intervals. Group B is primary; A supplies original scenario comparisons and C matched floor comparisons. No formal hypothesis testing was performed.

Step 6.14 documents the scientific interpretation in [experimental findings](experimental_findings.md). Key results: S2 outperformed S3 on corrupted maps by 9.96 percentage points and 1,877 mean penalized distance units. The 27 previously unexamined seeds preserve the direction under primary inference; crossed success sensitivity includes zero. Flooring at E2/E3 substantially restored coverage of unsupported regions, while other cohorts showed smaller or unfavorable effects. The controlled failure-rate increase was entirely due to 2,542 sensor failures; region and cell coverage counts remained constant per seed. Belief rank improvement alone did not guarantee physical search. All seven strategies and the controlled protocol remain unchanged.

Retain `results/phase6_controlled_analysis/`, the original execution and audit, and the focused regression log. See the findings document for limitations, source tables, figures and future policy ideas. No new full repository regression has been confirmed after adding the 14 analysis tests. Phase 6 findings are documented; local integration and researcher review remain. The update to Prof. Franz Kurfess is deferred to Phase 8 of Game Plan 2. RL/HRL remains a future research proposal, not an implemented strategy.
