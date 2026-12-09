# 11 - API reference

[Documentation home](README.md)

Source-derived signatures for the 19 reviewed modules. Public top-level functions and public class methods/properties are listed; private helpers are omitted. Dataclass fields are included to describe construction and stored state. Read the component guides for examples and semantics. Type annotations and defaults follow the uploaded source.

## `adaptive_uav_sar/run_simulation.py`

Run a matched synthetic SAR trial from the SAREnv root.

The runner prepares experimental inputs; Simulator owns all search execution.

### `TrialResult`

Shared scenario inputs and one result per requested strategy.

Declared fields:

```python
ground_truth: np.ndarray
corrupted_prior: np.ndarray
metadata: dict
results: tuple[SimulationResult, ...]
```

```python
run_trial(ground_truth: np.ndarray, config: SimulationConfig, sensor: DetectionModel, *, strategies=('S1', 'S2', 'S3'), corruption='spatial_displacement', alpha=0.5, mode=None, target_seed=42, corruption_seed=43, weighting_m=4, weighting_k=2, floor_epsilon=0.01, confidence_include_zero_cells=False, target_valid_mask: np.ndarray | None=None, uav_traversable_mask: np.ndarray | None=None) -> TrialResult
```

Run one matched trial with optional independent target and UAV masks.

The config's random_seed controls sensing. Its probability_floor must be
zero; floor_epsilon is used only for S5/S7. All other config settings are
shared. Corruption mode defaults depend on the selected corruption family.
Masks default to all True; unreachable target-valid mass is retained.

```python
summary_rows(trial: TrialResult) -> list[dict]
```

Attach scalar scenario identifiers to the existing result summaries.

```python
save_trial(trial: TrialResult, output_dir: Path) -> None
```

Save scenario maps, settings and scalar metrics; do not duplicate histories.

Require a new directory to avoid overwriting another trial's results.

```python
save_trial_plots(trial: TrialResult, output_dir: Path, *, plots, animation_frames: int=500, animation_fps: int=20, animation_format: str='gif') -> None
```

Export selected visualizations from existing results to output_dir/plots.

No simulation, posterior replay or snapshot generation occurs here.
Existing figures owned by the caller are left open. Each new figure is
closed after its export, including when a plotting function raises.

```python
main()
```

See implementation and component guide.

## `adaptive_uav_sar/belief_map_updating/bayesian_updating.py`

Regional Bayesian search experiment. Run directly; edit main() to configure.
Region IDs are zero-based (row, column), with row 0 at the top of the map.
Dependencies: numpy, matplotlib. Every observation is a failed detection.

```python
normalize(belief)
```

See implementation and component guide.

```python
gaussian_mixture_heatmap(size=101, k=3, seed=42)
```

Random reproducible Gaussian components on a unit-square grid.

```python
load_sarenv_heatmap(dataset_number=1, dataset_root=None)
```

See implementation and component guide.

```python
make_regions(shape, m)
```

Partition every cell exactly once, including non-divisible dimensions.

```python
regional_probabilities(belief, regions)
```

See implementation and component guide.

```python
bayesian_update(belief, region_slice, p_detect)
```

Condition on no detection. Scalar or full-map per-sweep detection rates.
Returns posterior and the marginal probability of no detection.

```python
run_search(belief, m=4, sweeps_per_region=2, p_detect=0.65, strategy='greedy', search_order=None, max_sweeps=12)
```

A decision selects a region, then performs sweeps_per_region passes.
manual: visit the supplied list in order (repeated IDs allowed).
greedy: reselect the highest-mass region after each block of sweeps.
sequential: visit all regions in row-major order once.
In greedy mode, search_order optionally specifies initial forced visits.
max_sweeps caps total passes; None is allowed for finite schedules only.

```python
save_results(history, info, output_dir, config=None)
```

See implementation and component guide.

```python
display_heatmaps(history, info, regions, interval_ms=900, save_gif=None, show=True, max_sweeps=None)
```

Animate posterior with fixed color scales, plus regional probabilities.

```python
main()
```

See implementation and component guide.

## `adaptive_uav_sar/belief_map_updating/belief_integration.py`

Connect individual sensor observations to the existing lazy Bayesian belief.

```python
observe_and_update(state: SimulationState, sensor: DetectionModel, rng: np.random.Generator, phase: Phase, *, updates_belief: bool) -> ObservationResult | None
```

Observe once, update on an eligible miss, and record an interval snapshot.

Use this instead of observe() in the future simulator, not in addition to it.
The caller controls observation cadence and chooses updates_belief according
to the strategy. None means transit sensing was disabled.
ImpossibleObservationError propagates; the physical event remains logged.

## `adaptive_uav_sar/heatmap_corruption/spatial_displacement.py`

Spatial corruption of 2D probability heatmaps.

```python
wrap_displacement(heatmap, alpha, seed=None)
```

Periodic shift; preserves all probability values and total mass.

```python
crop_displacement(heatmap, alpha, seed=None, renormalize=True)
```

Zero-filled translation, dropping out-of-grid mass.

Uses the same half-grid distance limit as wrap mode, but allows both
signs even on even-sized grids. Renormalization restores input mass,
which need not equal one. Without it, total mass may become zero.

```python
support_displacement(heatmap, alpha, seed=None)
```

Translate without wraparound or loss, restricting shifts to support.

```python
spatial_displacement(heatmap, alpha, mode='wrap', seed=None, renormalize=True)
```

Return (corrupted_heatmap, metadata). renormalize applies only to crop.

```python
load_sarenv_heatmap(dataset_number, dataset_root=None)
```

Load SAREnv/sarenv_dataset/<number>/heatmap.npy, without rescaling.

```python
gaussian_mixture_heatmap(size=101)
```

Two synthetic hotspots with finite support and unit total mass.

```python
display_heatmaps(original, corrupted, info, dataset=None, save_path=None, show=True)
```

Compare maps using a shared color scale and display experiment metadata.

```python
main()
```

See implementation and component guide.

## `adaptive_uav_sar/plots/plot_simulation.py`

Post-episode SAR visualization using recorded results only.

```python
plot_simulation(result: SimulationResult, *, ground_truth: np.ndarray | None=None, shared_scale: bool=True, show_target: bool=True, show_regions: bool=True, show_obstacles: bool=True, show_unreachable: bool=False, probability_overlays: bool=False, trajectory_background: bool=False, observation_phase: str | None=None, show_trajectory_order: bool=True, save_path: str | Path | None=None, show: bool=True)
```

Plot a single finished episode; return a Matplotlib Figure.

ground_truth is optional analysis-only data. Probability scales are shared
by default. Reachability is derived for sweep boundaries or on request. Observation counts
include physical sensing on invalid target cells; coverage uses the result's
existing target-valid definition. show_target hides markers and target mass,
not an explicitly supplied ground-truth distribution.

```python
plot_belief_evolution(result: SimulationResult, *, max_snapshots: int=6, snapshot_indices=None, sweep_numbers=None, shared_scale: bool=True, show_target: bool=True, show_regions: bool=True, show_uav: bool=True, show_obstacles: bool=False, show_unreachable: bool=False, save_path: str | Path | None=None, show: bool=True)
```

Plot recorded operational beliefs, returning a Matplotlib Figure.

Automatic selection uses distance milestones; explicit indices or sweep
numbers override it. No posterior reconstruction or history-wide map copy.
With logging off, display the known initial prior and an explicit notice.

```python
plot_search_diagnostics(result: SimulationResult, *, max_regions: int=5, region_ids=None, show_target: bool=True, show_regions: bool=True, save_path: str | Path | None=None, show: bool=True)
```

Explain a finished episode with six post-search diagnostic panels.

max_regions limits automatic regional traces; explicit region_ids override
that limit. Belief traces show saved values only (markers, not interpolated
posteriors). Coverage includes unique observed target-valid cells, exactly
as in SimulationResult. Hidden target diagnostics are optional.

```python
plot_trial_comparison(trial, *, strategies=None, show_target: bool=True, show_regions: bool=True, save_path: str | Path | None=None, metrics_save_path: str | Path | None=None, show: bool=True)
```

Compare matched episodes; return (spatial_figure, metrics_figure).

Each row uses the actual operational prior and final saved belief. All
probability panels share one scale; observation counts share another.
Coverage ends at actual termination, and belief points are never interpolated.
The optional strategies sequence selects rows by name in the requested order.

```python
animate_simulation(result: SimulationResult, *, fps: int=20, max_frames: int=500, trail_length: int | None=250, show_target: bool=True, show_regions: bool=True, show_obstacles: bool=True, show_unreachable: bool=False, save_path: str | Path | None=None, show: bool=True)
```

Replay recorded motion and saved operational beliefs; return FuncAnimation.

Frame sampling is based on actual cumulative distance, not wall-clock time.
The latest available snapshot is held until the next one; no interpolation
or Bayesian replay. trail_length limits the highlighted recent movements;
None highlights the entire executed prefix. Older paths remain faint.
Keep the returned animation alive until display or export completes.

```python
main()
```

Small matched demonstration; plotting itself never runs a simulation.

## `adaptive_uav_sar/search_strategies/adaptive_greedy.py`

Adaptive greedy region selection using the current belief (S1/S3/S4/S5).

### `AdaptiveGreedyStrategy`

Select the highest-current-probability accessible region at each decision boundary.

```python
updates_belief(self) -> bool
```

See implementation and component guide.

```python
select_region(self, view: StrategyView) -> int
```

Return the next region ID using only the current public decision view.

## `adaptive_uav_sar/search_strategies/base_strategy.py`

Public decision information and common interface for SAR search strategies.

### `StrategyView`

Read-only information available at a region-selection boundary.

Declared fields:

```python
position: Cell
regions: tuple[Region, ...]
region_probabilities: Mapping[int, float]
remaining_budget: float
completed_sweeps: int
accessible_region_ids: frozenset[int] | None = None
```

```python
build_strategy_view(state: SimulationState, regions: Sequence[Region], *, accessible_region_ids: frozenset[int] | None=None) -> StrategyView
```

Simulator-side adapter; never pass the privileged state to a policy.

regions: the canonical partition created once per episode using
partition_regions(state.initial_belief.shape, state.config.regions_per_axis).
Call before the first selection and after each completed sweep.
For obstacle-aware episodes, the simulator must supply the accessible IDs
computed once from the starting cell's reachable component. None is the
legacy all-regions default for obstacle-free callers. No BFS is run here.

### `BaseStrategy`

Common region-selection contract; policies receive only StrategyView.

```python
updates_belief(self) -> bool
```

Whether the simulator should apply Bayesian updates after misses.

```python
reset(self, initial_view: StrategyView) -> None
```

Initialize a new episode before sensing or movement.

Stateful strategies override this to clear old state and prepare their
schedule. Stateless strategies need no initialization.

```python
select_region(self, view: StrategyView) -> int
```

Return an accessible region ID without executing any actions.

Called after reset and only at decision boundaries. Repeated calls with
the same view must not advance a fixed schedule. A fixed policy can
index its ranking using view.completed_sweeps modulo accessible region count.
The simulator validates the returned ID and owns sweep completion.

## `adaptive_uav_sar/search_strategies/fixed_rank.py`

Fixed ranked-region coverage (S2 and S7).

### `FixedRankedStrategy`

Rank accessible regions once per episode and repeat the same coverage cycle.

```python
__init__(self) -> None
```

See implementation and component guide.

```python
updates_belief(self) -> bool
```

See implementation and component guide.

```python
ranking(self) -> tuple[int, ...]
```

Read-only region IDs in their fixed search order.

```python
reset(self, initial_view: StrategyView) -> None
```

Build the fixed ranking from the episode's initial public view.

```python
select_region(self, view: StrategyView) -> int
```

Return the next region without changing the ranking or a counter.

## `adaptive_uav_sar/search_strategies/region_ranking.py`

Shared probability-based ranking rules for the SAR strategies.

```python
region_ranking_key(view: StrategyView) -> Callable[[Region], tuple[float, float, float, int]]
```

Return a sorting key using the probabilities and position in this view.

## `adaptive_uav_sar/simulation/config.py`

Configuration parameters for the closed-loop SAR simulator.

### `SimulationConfig`

Settings shared by the components of a single simulation.

Declared fields:

```python
search_budget: float = 20000.0
start_position: tuple[int, int] | None = None
regions_per_axis: int = 10
sweep_pattern: Literal['lawnmower'] = 'lawnmower'
detect_during_transit: bool = True
update_belief_during_transit: bool = True
invalid_cells_as_obstacles: bool = False
probability_floor: float = 0.0
random_seed: int = 42
belief_snapshot_interval: int | None = None
snapshot_after_sweep: bool = True
```

```python
validate_for_map(self, map_shape: tuple[int, int]) -> None
```

Validate settings that depend on the heatmap dimensions.

```python
resolve_start_position(self, map_shape: tuple[int, int]) -> tuple[int, int]
```

Return the configured starting cell or the center cell of the map.

## `adaptive_uav_sar/simulation/detection_model.py`

Single-cell SAR sensor and sequential Bayesian belief updates.

Coordinates are (row, column). Supply a preprocessed prior and optional
valid mask / region labels. Probability support preprocessing is separate.
Run this file directly for a small demonstration.

### `ImpossibleObservationError`

A negative observation has zero likelihood under the current belief.

### `DetectionModel`

No false positives; independent Bernoulli trials at the target cell.

Declared fields:

```python
P_D: float = 0.8
```

```python
detect(self, observed_cell, target_cell, rng)
```

Sample a detection; caller supplies a seeded numpy Generator.

```python
negative_likelihood(self, observed_cell, candidate_cell)
```

See implementation and component guide.

```python
explicit_update(belief, cell, P_D, valid_mask=None)
```

Full-map NumPy reference implementation, O(number of cells).

### `BeliefMap`

Lazy posterior with O(1) ordinary updates and optional region caches.

region_ids: integer grid, nonnegative labels on valid cells; labels may
be noncontiguous. Invalid cell labels are ignored. Public probabilities
and maps are normalized; internal weights may be rescaled for stability.

```python
__init__(self, prior, valid_mask=None, region_ids=None, *, reconcile_every=4096, rescale_threshold=1e-100)
```

See implementation and component guide.

```python
total_mass(self)
```

See implementation and component guide.

```python
weights(self)
```

See implementation and component guide.

```python
reconcile(self)
```

Recompute caches from stored weights, O(number of cells).

```python
probability(self, cell)
```

See implementation and component guide.

```python
normalized_map(self)
```

See implementation and component guide.

```python
region_probabilities(self)
```

See implementation and component guide.

```python
update_failure(self, cell, P_D)
```

Apply one negative observation; return its conditional likelihood Z.

An impossible observation raises without changing the posterior.
Ordinary updates touch only one cell, one region and the global sum.

```python
main()
```

See implementation and component guide.

## `adaptive_uav_sar/simulation/movement.py`

Straight-line or obstacle-aware transit and movement execution for SAR.

### `MovementStep`

A move between neighboring observation cells and its physical distance.

Declared fields:

```python
start: Cell
end: Cell
distance: float
```

```python
segment_length(start: Cell, end: Cell) -> float
```

Return the Euclidean distance between two coordinates in cell units.

```python
path_to_entry(start: Cell, destination: Cell, map_shape: tuple[int, int]) -> list[Cell]
```

Sample a straight line, excluding the start and including the destination.

### `TransitRouteError`

A blocked or disconnected transit destination has no legal route.

```python
has_obstacles(state: SimulationState) -> bool
```

Check the effective UAV mask, not belief or target validity.

```python
require_obstacle_free(state: SimulationState) -> None
```

Reject actual blocked cells for callers requiring an open grid.

```python
iter_transit_steps(state: SimulationState, destination: Cell) -> Iterator[MovementStep]
```

Plan transit without modifying state; raise TransitRouteError on no route.

Use grid routing when any UAV cell is blocked; otherwise preserve
continuous straight-line transit, even when obstacle configuration is on.

```python
execute_step(state: SimulationState, step: MovementStep, phase: Phase) -> bool
```

Move one step if permitted; return False on detection or insufficient budget.

## `adaptive_uav_sar/simulation/observation.py`

Connect the single-cell detection model to the SAR simulation state.

### `ObservationResult`

Sensor outcome and single-cell likelihood information for belief updating.

Declared fields:

```python
cell: Cell
phase: Phase
detected: bool
P_D: float
```

```python
observe(state: SimulationState, sensor: DetectionModel, rng: np.random.Generator, phase: Phase) -> ObservationResult | None
```

Attempt and log one observation; return None if transit sensing is disabled.

The caller controls observation timing and must reuse the episode RNG.
Belief updates and snapshots are the caller's responsibility.

## `adaptive_uav_sar/simulation/pathfinding.py`

Deterministic A* routing on a static UAV traversability grid.

```python
octile_distance(start: Cell, destination: Cell) -> float
```

Shortest eight-connected grid distance in the absence of obstacles.

```python
reachable_cells(start: Cell, uav_traversable_mask: np.ndarray) -> np.ndarray
```

Return a Boolean mask of the start's reachable component using BFS.

The result has the same shape as the input, includes the start, and is
read-only for reuse throughout an episode. Neither belief nor target
validity is consulted. Raises ValueError for malformed inputs/blocked start.

```python
astar_path(start: Cell, destination: Cell, uav_traversable_mask: np.ndarray) -> list[MovementStep] | None
```

Plan a shortest grid route, excluding initial occupancy.

True mask entries permit flight. Return [] for a valid zero-length route,
None for a blocked or unreachable destination, and raise ValueError for
malformed inputs or a blocked start. The mask must remain static during
planning. No movement, sensing, belief updates or budget checks occur here.

## `adaptive_uav_sar/simulation/probability_support.py`

One-time probability support preprocessing for SAR belief maps.

All maps are 2D float64 arrays. True mask entries denote valid cells.
The ground-truth distribution is not modified by these functions.

```python
normalize_prior(prior, valid_mask=None)
```

Return a masked, normalized copy of a prior.

```python
apply_probability_cutoff(prior, tau=0.0, valid_mask=None)
```

Zero positive probabilities below tau and redistribute their mass evenly.

```python
apply_probability_floor(prior, epsilon=0.0, valid_mask=None)
```

Allocate total mass epsilon uniformly to valid zero-probability cells.

```python
preprocess_prior(prior, valid_mask=None, *, tau=0.0, epsilon=0.0, order=('cutoff', 'floor'))
```

Prepare a prior once before initializing BeliefMap.

Default order: normalize/mask, cutoff, then floor. Reverse order is
available for controlled experiments. Both operations default to off.

```python
main()
```

See implementation and component guide.

## `adaptive_uav_sar/simulation/region_sweep.py`

Region geometry, regional probability mass, and lawnmower coverage.

### `Region`

A rectangular region with exclusive upper bounds, like NumPy slices.

Declared fields:

```python
id: int
r0: int
r1: int
c0: int
c1: int
```

```python
entry(self) -> Cell
```

See implementation and component guide.

```python
shape(self) -> tuple[int, int]
```

See implementation and component guide.

```python
cell_count(self) -> int
```

See implementation and component guide.

```python
slices(self) -> tuple[slice, slice]
```

See implementation and component guide.

```python
partition_regions(map_shape: tuple[int, int], regions_per_axis: int) -> list[Region]
```

Partition a map into m x m nonoverlapping rectangular regions.

```python
region_probability_masses(belief: np.ndarray, regions: Sequence[Region]) -> np.ndarray
```

Return probability mass in each region, in the supplied region order.

```python
iter_sweep_cells(region: Region) -> Iterator[Cell]
```

Yield lawnmower observation cells, including the top-left entry.

```python
generate_sweep_path(region: Region) -> list[Cell]
```

Materialize coverage cells for inspection, plotting, or testing.

```python
iter_sweep_steps(state: SimulationState, region: Region) -> Iterator[MovementStep]
```

Generate movement after arrival at the entry, without moving the UAV.

### `SweepRouteError`

A required sweep destination could not be reached by the planner.

```python
iter_reachable_sweep_cells(region: Region, reachable_mask: np.ndarray) -> Iterator[Cell]
```

Yield reachable regional cells in the original lawnmower order.

Supply the episode-wide mask returned by pathfinding.reachable_cells(),
not the belief map or the target-validity mask.

```python
reachable_region_entry(region: Region, reachable_mask: np.ndarray) -> Cell | None
```

Return the first reachable lawnmower cell, or None for an inaccessible region.

```python
iter_obstacle_sweep_steps(start: Cell, region: Region, uav_traversable_mask: np.ndarray, reachable_mask: np.ndarray) -> Iterator[MovementStep]
```

Plan a sweep from its reachable entry, excluding initial occupancy.

Masks are static: reachable_mask must be the component of the episode's
starting position, computed once by reachable_cells(). Routes may leave
the region. Every yielded destination is intended to be sensed once per
physical visit. The caller must sense the entry first, execute and sense
each step, and stop consuming on detection, budget exhaustion or error.
Planning does not record actual coverage or complete a region in state.

## `adaptive_uav_sar/simulation/results.py`

Post-episode SAR results. Never expose these records to search policies.

### `TerminationReason`



### `SimulationResult`

Finished episode; histories share existing immutable records.

Arrays are shared read-only references, not a security boundary.
Construct through from_state after the simulator records its final snapshot.

Declared fields:

```python
strategy_name: str
config: SimulationConfig
sensor: DetectionModel
termination_reason: TerminationReason
target_position: Cell
final_position: Cell
distance_traveled: float
interrupted_region: int | None
bayesian_update_count: int
final_target_probability: float
initial_belief: np.ndarray = field(repr=False)
target_valid_mask: np.ndarray = field(repr=False)
uav_traversable_mask: np.ndarray = field(repr=False)
movements: tuple[MovementEvent, ...] = field(repr=False)
observations: tuple[ObservationEvent, ...] = field(repr=False)
regions_started: tuple[int, ...]
regions_completed: tuple[int, ...]
belief_history: tuple[BeliefSnapshot, ...] = field(repr=False)
```

```python
from_state(cls, state: SimulationState, termination_reason: TerminationReason, *, strategy_name: str, sensor: DetectionModel) -> 'SimulationResult'
```

Capture a terminated mission without mutating state or normalizing a map.

```python
success(self) -> bool
```

See implementation and component guide.

```python
distance_to_detection(self) -> float | None
```

See implementation and component guide.

```python
remaining_budget(self) -> float
```

See implementation and component guide.

```python
transit_distance(self) -> float
```

See implementation and component guide.

```python
sweep_distance(self) -> float
```

See implementation and component guide.

```python
observation_count(self) -> int
```

See implementation and component guide.

```python
trajectory(self) -> list[Cell]
```

See implementation and component guide.

```python
completed_sweeps(self) -> int
```

See implementation and component guide.

```python
region_revisits(self) -> int
```

See implementation and component guide.

```python
immediate_revisits(self) -> int
```

See implementation and component guide.

```python
unique_regions_completed(self) -> int
```

See implementation and component guide.

```python
unique_valid_cells_observed(self) -> int
```

See implementation and component guide.

```python
coverage_fraction(self) -> float
```

See implementation and component guide.

```python
initial_target_probability(self) -> float
```

See implementation and component guide.

```python
initial_zero_support_count(self) -> int
```

See implementation and component guide.

```python
target_probability_history(self) -> tuple[tuple[int, float, float], ...]
```

(Observation count, distance, target mass) at existing snapshots only.

```python
final_belief(self) -> np.ndarray | None
```

Reuse final snapshot; None when belief logging was disabled.

```python
summary(self) -> dict
```

Flat scalar metrics suitable for a future CSV or experiment table.

## `adaptive_uav_sar/simulation/simulator.py`

Orchestrate one closed-loop SAR episode using the existing components.

### `Simulator`

Reusable episode configuration; each run creates fresh state and RNG.

Declared fields:

```python
config: SimulationConfig
sensor: DetectionModel
strategy: BaseStrategy
strategy_name: str | None = None
```

```python
run(self, initial_belief: np.ndarray, target_position: Cell, *, target_valid_mask: np.ndarray | None=None, uav_traversable_mask: np.ndarray | None=None) -> SimulationResult
```

Run one stationary-target episode with an already normalized prior.

Target sampling and prior corruption belong to the experiment runner.
The config seed controls sensor randomness; reset the policy each run.

## `adaptive_uav_sar/simulation/state.py`

Mutable state for one closed-loop SAR mission.

### `MovementEvent`

One movement segment and its cumulative cost.

Declared fields:

```python
start: Cell
end: Cell
distance: float
total_distance: float
phase: Phase
```

### `ObservationEvent`

One sensor attempt; the true detection probability is private to the simulator.

Declared fields:

```python
index: int
position: Cell
phase: Phase
detection_probability: float
detected: bool
total_distance: float
```

### `BeliefSnapshot`

A read-only belief map and the mission progress when it was captured.

Declared fields:

```python
observation_count: int
position: Cell
total_distance: float
region_id: int | None
completed_sweeps: int
reason: Literal['initial', 'interval', 'sweep', 'final']
belief: np.ndarray = field(repr=False)
```

### `SimulationState`

Track one mission; never pass this full object to a search strategy.

Declared fields:

```python
config: SimulationConfig
initial_belief: np.ndarray
target_position: Cell
target_valid_mask: np.ndarray | None = None
uav_traversable_mask: np.ndarray | None = None
position: Cell = field(init=False)
belief_map: BeliefMap = field(init=False, repr=False)
distance_traveled: float = field(default=0.0, init=False)
detected: bool = field(default=False, init=False)
current_region: int | None = field(default=None, init=False)
regions_started: list[int] = field(default_factory=list, init=False)
regions_completed: list[int] = field(default_factory=list, init=False)
movements: list[MovementEvent] = field(default_factory=list, init=False)
observations: list[ObservationEvent] = field(default_factory=list, init=False)
belief_history: list[BeliefSnapshot] = field(default_factory=list, init=False, repr=False)
```

```python
current_belief(self) -> np.ndarray
```

Materialize a normalized posterior; do not use for every update.

```python
current_region_probabilities(self) -> dict[int, float]
```

Return cached posterior masses for every region, including empty support.

```python
remaining_budget(self) -> float
```

See implementation and component guide.

```python
observation_count(self) -> int
```

See implementation and component guide.

```python
trajectory(self) -> list[Cell]
```

See implementation and component guide.

```python
record_movement(self, destination: Cell, distance: float, phase: Phase) -> None
```

Record a segment already calculated and validated by the movement module.

```python
record_observation(self, detection_probability: float, detected: bool, phase: Phase) -> None
```

Record a sensor result; belief updating is handled elsewhere.

```python
belief_logging_enabled(self) -> bool
```

See implementation and component guide.

```python
record_belief_after_observation(self) -> None
```

Call once after recording an observation and applying any belief update.

```python
record_final_belief(self) -> None
```

Call when the simulator terminates, even midway through a sweep.

```python
start_region(self, region_id: int) -> None
```

Record selection of a region before traveling to it.

```python
complete_region(self) -> None
```

Record a fully completed sweep, including legitimate revisits.
