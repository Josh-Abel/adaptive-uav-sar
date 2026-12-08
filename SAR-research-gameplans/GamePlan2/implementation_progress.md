# SAR closed-loop simulator: implementation checkpoint

**Project:** Research with Prof. Franz Kurfess, Game Plan 2, Phase 4 (Parts 1-4 completed; Part 5 through Step 14.4 completed)
**Checkpoint:** 2026-12-08. Next task: Step 14.5, obstacle-aware simulator/results integration and integration tests. This is the continuation of Phase 4 Part 5, not a return to the earlier Part 4 runner work.

This is a handoff for a fresh chat. The actual Python files are authoritative for implemented interfaces; this document supersedes older proposals in `closed_loop_simulator.md` when they conflict. Proposed decisions are distinguished from implemented behavior. Do not assume the local repository is identical to the attached files.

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
- Obstacles configurable; A*, reachability, obstacle-aware lawnmower, accessible-region strategies and movement execution are implemented. Closed-loop integration remains pending. Unreachable target mass must not be erased.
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
| 12 | run_simulation.py | Implemented for obstacle-free experiments |
| 13 | simulation/pathfinding.py | Implemented and tested |
| 14.1 | simulation/pathfinding.py reachability | Implemented and tested |
| 14.2 | simulation/region_sweep.py obstacle extension | Implemented and tested |
| 14.3 | search_strategies/base_strategy.py, fixed_rank.py, adaptive_greedy.py | Implemented and tested |
| 14.4 | simulation/movement.py integration | Implemented and tested |
| 14.5 | simulation/simulator.py, results.py and integration tests | NEXT |
| 15 | plots/plot_simulation.py | Pending |
| 16 | unittests/test_simulator.py | Implemented for obstacle-free baseline; extend for obstacles |
| 17 | initial sanity-check experiment | Single matched demo executed; systematic experiments pending |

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
- `has_obstacles(state) -> bool`: checks effective UAV mask via not np.all(mask), not configuration flag or belief. `require_obstacle_free(state)` remains a legacy guard, rejecting either enabled invalid_cells_as_obstacles or actual blocked cells; still used by simulator and legacy sweep planner. Important: an all-True mask with flag enabled must be supported in Step 14.5; adjust legacy guard or choose a compatible sweep branch explicitly.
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
- Original obstacle-free functions unchanged; legacy iter_sweep_steps still calls require_obstacle_free. See Step 14.5 for actual coverage accounting.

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
- S6 conventional coverage and optional threshold/RL policies are not implemented. The baseline comparison can begin with S2/S3. Simulator orchestration is now implemented (section 6).

## 6. Part 4 implemented interfaces (verified against generated source)

### simulation/results.py

- `TerminationReason(str, Enum)`: DETECTED, BUDGET_EXHAUSTED, IMPOSSIBLE_OBSERVATION, NO_PROGRESS (lowercase string values). No unreachable-route reason yet.
- Frozen `SimulationResult.from_state(state, termination_reason, *, strategy_name, sensor)` validates consistency with detection flag and requires final snapshot when logging enabled. Does not mutate state or normalize a full map. Copies history containers into tuples, shares existing frozen events and read-only arrays; no mutable state reference.
- Stores strategy_name, config, sensor, termination_reason, target_position, final_position, distance_traveled, interrupted_region, bayesian_update_count, final_target_probability, initial_belief, target_valid_mask, uav_traversable_mask, movements, observations, regions_started, regions_completed, belief_history.
- Derived properties: success, distance_to_detection (None on failure), remaining_budget, transit_distance, sweep_distance, observation_count, trajectory, completed_sweeps, region_revisits, immediate_revisits, unique_regions_completed, unique_valid_cells_observed, coverage_fraction, initial_target_probability, initial_zero_support_count, target_probability_history, final_belief. Coverage is unique observed target-valid cells divided by all target-valid cells, not traversed cells. Revisit metrics count region selections, not necessarily completed sweeps. Target probability history uses existing snapshots (observation count, distance, probability). Final belief is None when logging disabled; final target probability still available through O(1) BeliefMap.probability. Zero support is measured after flooring.
- `summary() -> dict` provides scalar metrics for exports. Hidden target and result records are analysis-only; never expose to policies. Unsuccessful distance-to-detection is not imputed at budget; distinguish budget censoring from abnormal termination.

### simulation/simulator.py

- Frozen `Simulator(config, sensor, strategy, strategy_name=None)`; `run(initial_belief, target_position, *, target_valid_mask=None, uav_traversable_mask=None) -> SimulationResult` creates fresh state and sensor RNG using config.random_seed, checks require_obstacle_free, constructs canonical regions, builds initial StrategyView, resets policy once, then selects regions only at decision boundaries. Validates selected ID as Python int in range; invalid selection raises ValueError. Strategy name defaults to class name.
- `_search_region(state, region, rng) -> TerminationReason | None`: None means completed sweep with no hit. Initial occupancy sensed once after first selection, as transit unless already at entry. Transit steps exclude start; shared entry observed once as sweep, even if transit sensing disabled. Execute each step via execute_step; unaffordable move ends run without partial movement. Sense at last affordable cell even with zero budget. Sweep entry sensed even for single-cell region. On hit at final sweep cell, complete region before terminating; other hits preserve interrupted region. Current final-cell detection uses step index == region.cell_count - 1, which will need revisiting for detours/obstacle coverage.
- `_sense(state, rng, phase) -> bool` delegates to observe_and_update with strategy.updates_belief. ImpossibleObservationError caught in run; preserves logged miss and last consistent posterior, returns IMPOSSIBLE_OBSERVATION, leaves region incomplete even if error occurred on final cell. No fallback belief.
- Zero-distance guard runs BEFORE start_region: if selected region has one cell, UAV already at its entry, and last observation was at same pose and cumulative distance, terminate NO_PROGRESS. First zero-distance sweep is permitted. No forced alternative selection or repeat cap for moving revisits. Reassess guard for obstacle-aware effective coverage and continuous occupancy.
- After complete sweep, stop on zero remaining budget or rebuild restricted view from cached masses. Record final belief then construct SimulationResult. Detection takes precedence over exhaustion. No full-map materialization during search with snapshot logging disabled.
- Simulator still explicitly rejects obstacles at run start. Legacy sweep planner still guarded; transit and execute_step now support obstacles independently. Integrate deliberately in Step 14.5; do not just remove all guards.

### my_experiments/run_simulation.py

- Frozen `TrialResult(ground_truth, corrupted_prior, metadata, results)` holds shared read-only maps and tuple of SimulationResult objects; metadata dict is not deeply immutable.
- `run_trial(ground_truth, config, sensor, *, strategies=('S1','S2','S3'), corruption='spatial_displacement', alpha=.5, mode=None, target_seed=42, corruption_seed=43, weighting_m=4, weighting_k=2, floor_epsilon=.01, confidence_include_zero_cells=False) -> TrialResult` supports S1/S2/S3/S4/S5/S7, rejects duplicate/unknown strategies and nonzero base config floor. Normalizes truth, samples one flattened categorical index from truth and converts to row/col, corrupts once, normalizes corrupted map. S1 gets truth, S4 uniform, others shared corrupted map; S2/S7 fixed, others adaptive; only S5/S7 use replace(config, probability_floor=floor_epsilon). State applies floor once. Each policy gets same target, sensor seed, budget, geometry and other config. Sensor draws only at true target visits, so equal seed pairs draws by target-visit order, not arbitrary path steps.
- Reuses all three heatmap corruption APIs: spatial_displacement(truth, alpha, mode or 'wrap', corruption_seed, renormalize=True); incorrect_confidence(truth, alpha, valid_mask=all-True if confidence_include_zero_cells else None); incorrect_relative_weighting(truth, alpha, m=weighting_m, k=weighting_k, mode=mode or 'max_tv', seed=corruption_seed). Confidence has no mode. Metadata retains corruption_info, seeds, target, map shape, config, sensor, floor epsilon, pre-floor zero count and target probability, whole-map TV = .5*sum(abs(truth-corrupted)). Alpha not comparable across families. Relative weighting uses floor-spaced grid edges, different from simulator partition for uneven dimensions; treat as distinct partitions.
- `summary_rows(trial) -> list[dict]` combines result summaries with scenario identifiers and pre-floor support metrics, marks uses_corrupted_prior. Scenario TV describes shared corrupted map even for S1/S4; not their own operational prior TV.
- `save_trial(trial, output_dir)` requires a new directory, writes summary.csv, metadata.json (nonfinite diagnostics represented as strings), scenario_maps.npz (truth and corrupted prior). Full histories and snapshots remain in memory; no disk export of those yet.
- CLI `python -m my_experiments.run_simulation`: defaults 100x100, 5 regions per axis, budget 20,000, P_D=.8, S1/S2/S3, spatial displacement wrap alpha=.5, target/corruption/sensor seeds 42/43/44. Uses existing two truncated Gaussian hotspots, not the proposed configurable three-component mixture. `--truth-npy` or Python API supplies custom truth. Other flags: --strategies, --corruption, --alpha, --mode, --weighting-m, --weighting-k, --confidence-include-zero-cells, --size, --regions, --budget, --pd, --target-seed, --corruption-seed, --sensor-seed, --floor-epsilon, --no-transit-sensing, --no-transit-updates, --no-sweep-snapshots, --snapshot-interval, --output-dir. Runner currently fully valid obstacle-free only; no mask arguments. Batch experiments, plotting and SAREnv integration deferred.

## 7. Part 5 obstacle handling: implemented components and next task

### Steps 13 and 14.1: simulation/pathfinding.py (implemented)

- `octile_distance(start, destination) -> float`: max(dr,dc) + (sqrt(2)-1)*min(dr,dc), admissible and consistent on eight-connected grid with axial cost 1 and diagonal sqrt(2).
- `astar_path(start, destination, uav_traversable_mask) -> list[MovementStep] | None`: [] for valid identical endpoints, None for blocked or disconnected destination, ValueError for malformed mask, invalid coordinates or blocked start. Deterministic heap priority (f, h, cell, g), stale entries skipped, parent reconstruction. Legal adjacent moves returned without heap search. No state, sensing, budget or probability access.
- `_validate_start` reuses state._check_cell; `_iter_neighbors` shared by BFS and A*, permits diagonal only when both orthogonal side cells are traversable, matching executor. No map copy for planning.
- `reachable_cells(start, uav_traversable_mask) -> np.ndarray`: BFS with deque, marks at enqueue, read-only Boolean mask of start component, O(HW) worst case. Static undirected motion means component is invariant throughout episode. Compute once per obstacle-aware episode, not per region or route. No hidden information.
- Steps 14.2-14.4 implemented interfaces are documented in sections 3 and 5 above. No changes to config, state, ranking helper, sensor, belief integration or results/simulator yet.

### Agreed obstacle rules and current design conventions

- Skip fully unreachable regions. Fixed rank cycles through the original ordering restricted to accessible IDs; adaptive selects highest full regional mass among accessible IDs. Preserve the full partition, all masses and original tie-breaking. Never erase or renormalize away inaccessible target probability. Accessible regions may contain inaccessible target mass. Zero probability does not imply an obstacle.
- Alternative entry: first globally reachable cell in original lawnmower order. Blocked initial UAV start still rejected by state; no automatic relocation.
- Sweep all reachable traversable cells within selected region, including target-invalid but traversable cells (physical observation, no Bayesian update on invalid cell). Use A* for next appropriate destination, with direct legal adjacent fast path. Allow detours across whole map; no separate disconnected-region algorithm. Skip later scheduled destinations already observed within current sweep. Reset coverage each sweep. Legitimate physical revisits after leaving a cell remain observations. Classify committed sweep detours, including outside region, as sweep (proposed convention from previous discussion, used for planner contract; confirm if changing). Out-of-region observations update belief normally but do not count toward selected region coverage. Transit observations before entry do not substitute for sweep coverage.
- Completion means every reachable cell in selected region actually observed during sweep, not every geometric cell or number of steps. Detection at final required cell counts as completed; impossible-observation exception retains incomplete status as before.
- Immediate revisits with movement remain unrestricted. User wants stationary resampling to be possible eventually (especially RL); current distance-only budget permits infinite free observations, so keep existing NO_PROGRESS guard for now, generalize to effective single-cell coverage at current pose with same last observation distance. Future time/sensing cost or observation budget requires explicit research decision, not introduced here.
- Actual blocked mask triggers A* transit for entire map, even if a route does not encounter obstacles. All-True effective mask retains original continuous transit even with config flag enabled. Preserve obstacle-free paths/costs/observations; grid vs continuous transit is a documented modeling difference across obstacle conditions.

### Step 14.5: simulator.py, results.py, integration tests (NEXT)

1. Inspect latest attached source, especially movement.py, region_sweep.py, pathfinding.py and base_strategy.py. Create state normally; derive actual obstacle presence from effective UAV mask. For blocked maps compute reachable mask once; for all-True maps avoid unnecessary BFS. Precompute accessible IDs and reachable entries/counts once (region slices or existing helpers); avoid duplicate persistent state. Pass accessible IDs to build_strategy_view on reset and subsequent decisions. Keep complete canonical partition. Validate custom strategy returned ID is a Python int, in range AND accessible; do not silently override invalid policy output.
2. Remove/adjust simulator's legacy guard and resolve remaining legacy sweep guard for all-True mask with config enabled. Choose original sweep for obstacle-free case, new generator for actual blocked map. Route transit to effective entry using iter_transit_steps, not geometric entry if blocked. Ensure initial occupancy and shared entry are sensed once with correct phase, including disabled transit sensing. Preserve continuous costs when mask is all True.
3. Track actual regional sweep coverage using successful observations (including hit). Do not count planned-but-unexecuted steps, transit observations, out-of-region detours or duplicate coverage. Use a local set/count or other minimal bookkeeping; no duplicated global history. On detection complete region only if last required cell has been observed; stop immediately. On miss, apply eligible sequential Bayes before next movement; preserve ImpossibleObservationError semantics. Do not advance generator after termination merely to infer completion. Ensure normal exhaustion really means full coverage; partial sweeps stay incomplete. Handle effective one-cell no-progress guard before start_region. Reuse existing executor and observe_and_update, no new sensing implementation.
4. Add explicit route-failure termination to results.TerminationReason (suggest ROUTE_FAILURE = 'route_failure'); catch TransitRouteError and SweepRouteError, retain interrupted region and final snapshot, distinguish from budget exhaustion. Unreachable regions normally excluded before selection, so failure is unexpected. Do not swallow malformed-input errors as route failures. Preserve existing result metrics (coverage denominator all target-valid cells, not reachable subset); discuss any new metrics separately.
5. Extend test_simulator.py, add targeted result tests if needed, and update obsolete obstacle-rejection assertions only where behavior changed. Keep all other regression expectations. Test fixed/adaptive skipping, alternative entry, fully/partially unreachable mass preserved, full-map detours and phase, unique coverage and physical revisits, final required-cell hit, budget interruption in transit/detour, initial/shared entry deduplication, transit options, effective single-cell guard, invalid custom selection, route-failure exception paths and final snapshots, all-True flag enabled equivalence, hidden target independence and no materialized posterior with logging disabled. Test matched obstacle-free trajectories/costs/events against old behavior. Existing test_region_sweep and test_movement may still assert legacy guard behavior; update intentionally if guard contract changes. Runner mask support is deferred, as are plotting, systematic experiments and SAREnv terrain integration.
6. Preserve the restricted StrategyView, lazy normalization/cached regional masses, detection precedence, budget tolerance and positive residual on unaffordable step. No batch updating, no forced alternate region when no-progress guard triggers, no new research assumptions without explicit discussion.

## 8. Validation checkpoint

Part 2 regression: 126 tests across seven suites passed against the generated/attached source in a temporary SAREnv-like package layout on 2026-12-07, not the user's actual repository. The user reported only the original test_state failed locally before the revised tests were provided. Local rerun after replacement is not yet confirmed.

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

Default matched demo (run_simulation_demo.txt): target (55,67), 100x100, 25 regions, wrap alpha=.5, TV=.7194, budget 20,000. S1 detected at 2481.32 (5 sweeps, 23.68% coverage), S2 at 7946.93 (17 sweeps, 71.93%), S3 budget exhausted at 19999.99 (44 sweeps, 66.90%). Single trial only; no research conclusion or established cause of S3 failure. Inspect target support and revisit patterns in future analysis.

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

Latest reconstructed-package regression comprises 27 movement, 32 region sweep, 26 pathfinding, 27 simulator, 15 base strategy and 13 accessible strategy tests. Counts overlap; do not sum milestone totals. Latest local log supplied by user showed 288 tests run, 287 passed, one failure in test_base_strategy.test_no_private_fields (old five-field whitelist). Corrected test_base_strategy.py adds accessible_region_ids; no production change. The subsequent local full rerun was not supplied. After six new movement tests, expected local count is 294 if no other changes; not a confirmed pass. All obstacle-aware closed-loop tests are still pending.

## 9. Context handoff and development preferences

Recommended 20 attachments for Step 14.5 (use latest local versions):

1. implementation_progress.md (this file)
2. simulation/config.py
3. simulation/state.py
4. simulation/movement.py (14.4)
5. simulation/pathfinding.py (14.1)
6. simulation/region_sweep.py (14.2)
7. simulation/detection_model.py
8. simulation/probability_support.py
9. simulation/observation.py
10. simulation/results.py
11. simulation/simulator.py
12. belief_map_updating/belief_integration.py
13. search_strategies/base_strategy.py (14.3)
14. search_strategies/fixed_rank.py (14.3)
15. search_strategies/adaptive_greedy.py (14.3)
16. search_strategies/region_ranking.py
17. unittests/test_simulator.py (updated six-field assertion)
18. unittests/test_region_sweep.py (14.2)
19. unittests/test_movement.py (14.4)
20. unittests/test_accessible_strategies.py (14.3)

This prioritizes complete simulator dependencies and integration-sensitive regression tests. search_strategies.md and simulation_assumptions.md are omitted because their relevant decisions are captured here; earlier documents remain research references, not authoritative over newer code/decisions. test_pathfinding.py, test_base_strategy.py, test_results.py and other suites can be supplied separately if needed; keep them and run entire local suite. No runner/corruption files needed for core integration. Do not overwrite unavailable test suites; add separate tests if necessary.

Use readable comments especially math, minimal redundancy, brief explanations, type hints, standard-library unittest with a brief comment in each test explaining what it tests, downloadable Python files and commands runnable from SAREnv. Inspect actual files before implementation. Reuse working functionality and preserve architecture. Discuss unresolved research decisions before silently choosing defaults. Report actual execution and limitations, proposed decisions and qualitative context health; exact live context utilization is unavailable. Update checkpoint after Step 14.5.
