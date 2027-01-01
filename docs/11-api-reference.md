# 11 - API reference

[Documentation home](README.md)

This is a lookup guide for the main public interfaces. Start with [Quickstart](02-quickstart.md) or [Runner](08-runner.md) if you want a working example. Signatures use `Cell` for `(row, column)` and `Phase` for `transit` or `sweep`. Properties are accessed without parentheses. Constructor fields marked as internal or automatically initialized are not arguments. Private helpers are omitted.


## `adaptive_uav_sar/run_simulation.py`

Matched-trial execution, strategy metadata and file exports. See [runner](08-runner.md) for complete usage examples and CLI options.


### `TrialResult`

Shared scenario inputs and one result per requested strategy.


```python
ground_truth: np.ndarray
corrupted_prior: np.ndarray
metadata: dict
results: tuple[SimulationResult, ...]
```


### `run_trial`

```python
def run_trial(ground_truth: np.ndarray, config: SimulationConfig, sensor: DetectionModel, *, strategies=('S1', 'S2', 'S3'), corruption='spatial_displacement', alpha=0.5, mode=None, target_seed=42, corruption_seed=43, weighting_m=4, weighting_k=2, target_position: tuple[int, int] | None=None, floor_epsilon=0.01, confidence_include_zero_cells=False, target_valid_mask: np.ndarray | None=None, uav_traversable_mask: np.ndarray | None=None) -> TrialResult
```

Run one matched trial with optional independent target and UAV masks.

The config's random_seed controls sensing. Its probability_floor must be
zero; floor_epsilon is used only for S5/S7. All other config settings are
shared. Corruption mode defaults depend on the selected corruption family.
Masks default to all True; unreachable target-valid mass is retained.
Explicit target_position overrides sampling, including target_seed.
Any in-bounds target-valid cell is allowed, regardless of probability or reachability.


### `run_prepared_trial`

```python
def run_prepared_trial(scenario: PreparedScenario, config: SimulationConfig, sensor: DetectionModel, *, strategies=('S1', 'S2', 'S3'), target_seed=42, target_position: tuple[int, int] | None=None, floor_epsilon=0.01) -> TrialResult
```

Execute independent episodes using already prepared maps and masks.


### `strategy_metadata`

```python
def strategy_metadata(name: str) -> dict
```

Describe the policy's information use, independent of observed outcomes.


### `summary_rows`

```python
def summary_rows(trial: TrialResult) -> list[dict]
```

Attach scalar scenario identifiers to the existing result summaries.


### `save_trial`

```python
def save_trial(trial: TrialResult, output_dir: Path, *, export_histories: bool=False) -> None
```

Save scenario maps, settings, scalar metrics and optional compact histories.

Require a new directory to avoid overwriting another trial's results.


### `save_trial_plots`

```python
def save_trial_plots(trial: TrialResult, output_dir: Path, *, plots, animation_frames: int=500, animation_fps: int=20, animation_format: str='gif') -> None
```

Export selected visualizations from existing results to output_dir/plots.

No simulation, posterior replay or snapshot generation occurs here.
Existing figures owned by the caller are left open. Each new figure is
closed after its export, including when a plotting function raises.


### `main`

```python
def main()
```




## `adaptive_uav_sar/scenario_preparation.py`

Prepare a scenario once; reuse with `run_prepared_trial`. The private metadata constructor argument is intentionally omitted below; use `prepare_scenario` rather than constructing directly.


### `PreparedScenario`

Target-independent inputs. Construct using prepare_scenario().


```python
ground_truth: np.ndarray
corrupted_prior: np.ndarray
uniform_prior: np.ndarray
target_valid_mask: np.ndarray
uav_traversable_mask: np.ndarray
reachable_mask: np.ndarray
start_position: tuple[int, int]
invalid_cells_as_obstacles: bool
```


```python
metadata: dict  # property
```

Return an independent copy; callers cannot mutate shared diagnostics.


```python
def validate_config(self, config: SimulationConfig) -> None
```

Reject changes to environment assumptions; allow episode settings.


### `prepare_scenario`

```python
def prepare_scenario(ground_truth: np.ndarray, config: SimulationConfig, *, corruption='spatial_displacement', alpha=0.5, mode=None, corruption_seed=43, weighting_m=4, weighting_k=2, confidence_include_zero_cells=False, target_valid_mask: np.ndarray | None=None, uav_traversable_mask: np.ndarray | None=None) -> PreparedScenario
```

Prepare maps, masks and diagnostics without sampling a target or running a mission.


## `adaptive_uav_sar/experiment_exports.py`

CSV history writers. `BELIEF_FIELDS` and `REGION_FIELDS` contain the identifier columns followed by the respective dataclass fields. `IDENTIFIER_FIELDS` is `('strategy_name', 'belief_is_operational')`.


### `belief_diagnostic_rows`

```python
def belief_diagnostic_rows(trial: 'TrialResult') -> Iterator[dict]
```

Yield one row per recorded checkpoint, preserving episode order.


### `region_history_rows`

```python
def region_history_rows(trial: 'TrialResult') -> Iterator[dict]
```

Yield one row per accepted region visit, including interruptions.


### `write_history_csv`

```python
def write_history_csv(path: Path, fieldnames: tuple[str, ...], rows: Iterable[dict]) -> None
```

Stream records to a new CSV; None becomes empty, while zero stays zero.


### `save_trial_histories`

```python
def save_trial_histories(trial: 'TrialResult', output_dir: Path) -> None
```

Write both compact histories into an existing trial directory.


## `adaptive_uav_sar/belief_map_updating/bayesian_updating.py`

Earlier standalone regional experiment. These functions do not implement the current physical UAV simulation. See [belief and sensing](05-belief-and-sensing.md).


```python
normalize(belief)
gaussian_mixture_heatmap(size=101, k=3, seed=42)
load_sarenv_heatmap(dataset_number=1, dataset_root=None)
make_regions(shape, m)
regional_probabilities(belief, regions)
bayesian_update(belief, region_slice, p_detect)
run_search(belief, m=4, sweeps_per_region=2, p_detect=0.65, strategy='greedy', search_order=None, max_sweeps=12)
save_results(history, info, output_dir, config=None)
display_heatmaps(history, info, regions, interval_ms=900, save_gif=None, show=True, max_sweeps=None)
main()
```


## `adaptive_uav_sar/belief_map_updating/belief_integration.py`

`observe_and_update` records one attempt, applies any eligible negative update and saves due interval snapshots. Returns None when sensing is disabled for the phase.


```python
observe_and_update(state: SimulationState, sensor: DetectionModel,
                   rng: np.random.Generator, phase: Phase, *,
                   updates_belief: bool) -> ObservationResult | None
```


## `adaptive_uav_sar/heatmap_corruption/spatial_displacement.py`

Translate a map; see [scenarios](07-scenarios.md) for mode semantics.


### `wrap_displacement`

```python
def wrap_displacement(heatmap, alpha, seed=None)
```

Periodic shift; preserves all probability values and total mass.


### `crop_displacement`

```python
def crop_displacement(heatmap, alpha, seed=None, renormalize=True)
```

Zero-filled translation, dropping out-of-grid mass.

Uses the same half-grid distance limit as wrap mode, but allows both
signs even on even-sized grids. Renormalization restores input mass,
which need not equal one. Without it, total mass may become zero.


### `support_displacement`

```python
def support_displacement(heatmap, alpha, seed=None)
```

Translate without wraparound or loss, restricting shifts to support.


### `spatial_displacement`

```python
def spatial_displacement(heatmap, alpha, mode='wrap', seed=None, renormalize=True)
```

Return (corrupted_heatmap, metadata). renormalize applies only to crop.


### `load_sarenv_heatmap`

```python
def load_sarenv_heatmap(dataset_number, dataset_root=None)
```

Load SAREnv/sarenv_dataset/<number>/heatmap.npy, without rescaling.


### `gaussian_mixture_heatmap`

```python
def gaussian_mixture_heatmap(size=101)
```

Two synthetic hotspots with finite support and unit total mass.


### `display_heatmaps`

```python
def display_heatmaps(original, corrupted, info, dataset=None, save_path=None, show=True)
```

Compare maps using a shared color scale and display experiment metadata.


### `main`

```python
def main()
```




## `adaptive_uav_sar/heatmap_corruption/incorrect_confidence.py`

Power-scale probability confidence, optionally blending with valid-cell uniform mass.


### `incorrect_confidence`

```python
def incorrect_confidence(heatmap, alpha, valid_mask=None)
```

Return (corrupted heatmap, metadata), preserving original total mass.

alpha in [-1, 1]; negative flattens, positive sharpens.
Positive input support is preserved mathematically for -1 < alpha < 1
(extreme powers can underflow). At -1, uniform over positive support,
or over valid_mask if supplied. At +1, uniform over exact global maxima.
A mask must contain all positive input cells. No random sampling.


### `load_sarenv_heatmap`

```python
def load_sarenv_heatmap(dataset_number, dataset_root=None)
```

Load SAREnv/sarenv_dataset/<number>/heatmap.npy without rescaling.


### `gaussian_mixture_heatmap`

```python
def gaussian_mixture_heatmap(size=101)
```

Same two synthetic hotspots as spatial_displacement.py.


### `display_heatmaps`

```python
def display_heatmaps(original, corrupted, info, dataset=None, save_path=None, show=True)
```

Compare original and corrupted heatmaps using both
shared and individual color scales.

Top row: Shared color scale.
Bottom row: Individual color scales.


### `main`

```python
def main()
```




## `adaptive_uav_sar/heatmap_corruption/incorrect_relative_weighting.py`

Redistribute probability between selected positive-mass regions.


### `incorrect_relative_weighting`

```python
def incorrect_relative_weighting(heatmap, alpha, m=4, k=2, mode='max_tv', seed=None)
```

Return corrupted map and metadata. m is regions per axis; k is top regions.

Only positive-mass regions are eligible. Within-region conditional
probabilities and the total selected mass are preserved (unless a
region is assigned zero mass, in which case its conditional is undefined).
Modes: max_tv, flip, random_extreme, random_weights.
Alpha interpolates toward the chosen endpoint in [0, 1].


### `load_sarenv_heatmap`

```python
def load_sarenv_heatmap(dataset_number, dataset_root=None)
```

Load SAREnv/sarenv_dataset/<number>/heatmap.npy without rescaling.


### `gaussian_mixture_heatmap`

```python
def gaussian_mixture_heatmap(size=101)
```

Same two synthetic hotspots as spatial_displacement.py.


### `display_heatmaps`

```python
def display_heatmaps(original, corrupted, info, dataset=None, save_path=None, show=True)
```

Show shared/individual scales, selected regions, and weight changes.


### `main`

```python
def main()
```




## `adaptive_uav_sar/plots/plot_simulation.py`

All plots consume completed results. Overview/evolution/diagnostics return Matplotlib figures, comparison returns two figures and animation returns a FuncAnimation. `show=False` avoids opening a window; `save_path` selects a file. See [results](09-results.md) for interpretation.


```python
plot_simulation(result: SimulationResult, *, ground_truth: np.ndarray | None=None,
    shared_scale: bool=True, show_target: bool=True, show_regions: bool=True,
    show_obstacles: bool=True, show_unreachable: bool=False,
    probability_overlays: bool=False, trajectory_background: bool=False,
    observation_phase: str | None=None, show_trajectory_order: bool=True,
    save_path: str | Path | None=None, show: bool=True)

plot_belief_evolution(result: SimulationResult, *, max_snapshots: int=6,
    snapshot_indices=None, sweep_numbers=None, shared_scale: bool=True,
    show_target: bool=True, show_regions: bool=True, show_uav: bool=True,
    show_obstacles: bool=False, show_unreachable: bool=False,
    save_path: str | Path | None=None, show: bool=True)

plot_search_diagnostics(result: SimulationResult, *, max_regions: int=5,
    region_ids=None, show_target: bool=True, show_regions: bool=True,
    save_path: str | Path | None=None, show: bool=True)

plot_trial_comparison(trial, *, strategies=None, show_target: bool=True,
    show_regions: bool=True, save_path: str | Path | None=None,
    metrics_save_path: str | Path | None=None, show: bool=True)

animate_simulation(result: SimulationResult, *, fps: int=20, max_frames: int=500,
    trail_length: int | None=250, show_target: bool=True, show_regions: bool=True,
    show_obstacles: bool=True, show_unreachable: bool=False,
    save_path: str | Path | None=None, show: bool=True)
main()
```


## `adaptive_uav_sar/search_strategies/base_strategy.py`

Policy contract and restricted view. Do not pass the complete state to policies.


### `StrategyView`

Read-only information available at a region-selection boundary.


```python
position: Cell
regions: tuple[Region, ...]
region_probabilities: Mapping[int, float]
remaining_budget: float
completed_sweeps: int
accessible_region_ids: frozenset[int] | None = None
```


### `build_strategy_view`

```python
def build_strategy_view(state: SimulationState, regions: Sequence[Region], *, accessible_region_ids: frozenset[int] | None=None) -> StrategyView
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
updates_belief: bool  # property
```

Whether the simulator should apply Bayesian updates after misses.


```python
def reset(self, initial_view: StrategyView) -> None
```

Initialize a new episode before sensing or movement.

Stateful strategies override this to clear old state and prepare their
schedule. Stateless strategies need no initialization.


```python
def select_region(self, view: StrategyView) -> int
```

Return an accessible region ID without executing any actions.

Called after reset and only at decision boundaries. Repeated calls with
the same view must not advance a fixed schedule. A fixed policy can
index its ranking using view.completed_sweeps modulo accessible region count.
The simulator validates the returned ID and owns sweep completion.


## `adaptive_uav_sar/search_strategies/adaptive_greedy.py`

Replan at each completed-sweep decision boundary.


### `AdaptiveGreedyStrategy`

Select the highest-current-probability accessible region at each decision boundary.


```python
updates_belief: bool  # property
```


```python
def select_region(self, view: StrategyView) -> int
```

Return the next region ID using only the current public decision view.


## `adaptive_uav_sar/search_strategies/fixed_rank.py`

Freeze the initial accessible-region ordering; cycle by completed sweeps.


### `FixedRankedStrategy`

Rank accessible regions once per episode and repeat the same coverage cycle.


```python
updates_belief: bool  # property
```


```python
ranking: tuple[int, ...]  # property
```

Read-only region IDs in their fixed search order.


```python
def reset(self, initial_view: StrategyView) -> None
```

Build the fixed ranking from the episode's initial public view.


```python
def select_region(self, view: StrategyView) -> int
```

Return the next region without changing the ranking or a counter.


## `adaptive_uav_sar/search_strategies/region_ranking.py`

Common mass/distance/neighborhood/ID ranking key.


### `region_ranking_key`

```python
def region_ranking_key(view: StrategyView) -> Callable[[Region], tuple[float, float, float, int]]
```

Return a sorting key using the probabilities and position in this view.


## `adaptive_uav_sar/search_strategies/conventional_coverage.py`

S6. Prior-independent top-left serpentine region order, filtered to accessible regions. Resets per episode; selects by completed sweep count.


```python
class ConventionalCoverageStrategy(BaseStrategy):
    def __init__(self) -> None: ...
    @property
    def updates_belief(self) -> bool: ...  # False
    @property
    def coverage_order(self) -> tuple[int, ...]: ...
    def reset(self, initial_view: StrategyView) -> None: ...
    def select_region(self, view: StrategyView) -> int: ...
```


## `adaptive_uav_sar/simulation/config.py`

Immutable configuration. See [simulation](04-simulation.md) for default values and constraints.


### `SimulationConfig`

Settings shared by the components of a single simulation.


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
log_belief_checkpoints: bool = True
log_belief_entropy: bool = False
```


```python
def validate_for_map(self, map_shape: tuple[int, int]) -> None
```

Validate settings that depend on the heatmap dimensions.


```python
def resolve_start_position(self, map_shape: tuple[int, int]) -> tuple[int, int]
```

Return the configured starting cell or the center cell of the map.


## `adaptive_uav_sar/simulation/detection_model.py`

`DetectionModel` supplies single-cell detection and negative likelihood. `BeliefMap` stores lazy unnormalized weights; `explicit_update` is the full-map reference. `ImpossibleObservationError` denotes a zero-likelihood miss. See [belief and sensing](05-belief-and-sensing.md).


```python
class DetectionModel:
    P_D: float = 0.8
    def detect(self, observed_cell, target_cell, rng): ...
    def negative_likelihood(self, observed_cell, candidate_cell): ...

explicit_update(belief, cell, P_D, valid_mask=None)

class BeliefMap:
    def __init__(self, prior, valid_mask=None, region_ids=None, *,
                 reconcile_every=4096, rescale_threshold=1e-100): ...
    # total_mass and weights are properties
    def reconcile(self): ...
    def probability(self, cell): ...
    def normalized_map(self): ...
    def region_probabilities(self): ...
    def update_failure(self, cell, P_D): ...
main()
```


## `adaptive_uav_sar/simulation/movement.py`

Plan continuous open-grid transit or obstacle-aware transit. `execute_step` returns False if the next movement cannot be afforded; sensing is separate. `TransitRouteError` signals invalid/unavailable transit routes.


```python
class MovementStep:
    start: Cell
    end: Cell
    distance: float

segment_length(start: Cell, end: Cell) -> float
path_to_entry(start: Cell, destination: Cell, map_shape: tuple[int, int]) -> list[Cell]
has_obstacles(state: SimulationState) -> bool
require_obstacle_free(state: SimulationState) -> None
iter_transit_steps(state: SimulationState, destination: Cell) -> Iterator[MovementStep]
execute_step(state: SimulationState, step: MovementStep, phase: Phase) -> bool
```


## `adaptive_uav_sar/simulation/observation.py`

One sensor attempt with state logging. `ObservationResult.P_D` is the configured sensor probability, not privileged target-dependent likelihood.


```python
class ObservationResult:
    cell: Cell
    phase: Phase
    detected: bool
    P_D: float

observe(state: SimulationState, sensor: DetectionModel,
        rng: np.random.Generator, phase: Phase) -> ObservationResult | None
```


## `adaptive_uav_sar/simulation/pathfinding.py`

BFS reachability and deterministic eight-connected A* with no corner cutting. No state mutation. A* returns None if unreachable, or an empty list if already at destination.


```python
octile_distance(start: Cell, destination: Cell) -> float
reachable_cells(start: Cell, uav_traversable_mask: np.ndarray) -> np.ndarray
astar_path(start: Cell, destination: Cell, uav_traversable_mask: np.ndarray) -> list[MovementStep] | None
```


## `adaptive_uav_sar/simulation/probability_support.py`

Normalization, cutoff and floor. See [belief and sensing](05-belief-and-sensing.md).


### `normalize_prior`

```python
def normalize_prior(prior, valid_mask=None)
```

Return a masked, normalized copy of a prior.


### `apply_probability_cutoff`

```python
def apply_probability_cutoff(prior, tau=0.0, valid_mask=None)
```

Zero positive probabilities below tau and redistribute their mass evenly.


### `apply_probability_floor`

```python
def apply_probability_floor(prior, epsilon=0.0, valid_mask=None)
```

Allocate total mass epsilon uniformly to valid zero-probability cells.


### `preprocess_prior`

```python
def preprocess_prior(prior, valid_mask=None, *, tau=0.0, epsilon=0.0, order=('cutoff', 'floor'))
```

Prepare a prior once before initializing BeliefMap.

Default order: normalize/mask, cutoff, then floor. Reverse order is
available for controlled experiments. Both operations default to off.


### `main`

```python
def main()
```




## `adaptive_uav_sar/simulation/region_sweep.py`

Canonical region geometry, probability aggregation, lawnmower paths and obstacle-aware coverage.


### `Region`

A rectangular region with exclusive upper bounds, like NumPy slices.


```python
id: int
r0: int
r1: int
c0: int
c1: int
```


```python
entry: Cell  # property
```


```python
shape: tuple[int, int]  # property
```


```python
cell_count: int  # property
```


```python
slices: tuple[slice, slice]  # property
```


### `partition_regions`

```python
def partition_regions(map_shape: tuple[int, int], regions_per_axis: int) -> list[Region]
```

Partition a map into m x m nonoverlapping rectangular regions.


### `region_probability_masses`

```python
def region_probability_masses(belief: np.ndarray, regions: Sequence[Region]) -> np.ndarray
```

Return probability mass in each region, in the supplied region order.


### `iter_sweep_cells`

```python
def iter_sweep_cells(region: Region) -> Iterator[Cell]
```

Yield lawnmower observation cells, including the top-left entry.


### `generate_sweep_path`

```python
def generate_sweep_path(region: Region) -> list[Cell]
```

Materialize coverage cells for inspection, plotting, or testing.


### `iter_sweep_steps`

```python
def iter_sweep_steps(state: SimulationState, region: Region) -> Iterator[MovementStep]
```

Generate movement after arrival at the entry, without moving the UAV.


### `SweepRouteError`

A required sweep destination could not be reached by the planner.


### `iter_reachable_sweep_cells`

```python
def iter_reachable_sweep_cells(region: Region, reachable_mask: np.ndarray) -> Iterator[Cell]
```

Yield reachable regional cells in the original lawnmower order.

Supply the episode-wide mask returned by pathfinding.reachable_cells(),
not the belief map or the target-validity mask.


### `reachable_region_entry`

```python
def reachable_region_entry(region: Region, reachable_mask: np.ndarray) -> Cell | None
```

Return the first reachable lawnmower cell, or None for an inaccessible region.


### `iter_obstacle_sweep_steps`

```python
def iter_obstacle_sweep_steps(start: Cell, region: Region, uav_traversable_mask: np.ndarray, reachable_mask: np.ndarray) -> Iterator[MovementStep]
```

Plan a sweep from its reachable entry, excluding initial occupancy.

Masks are static: reachable_mask must be the component of the episode's
starting position, computed once by reachable_cells(). Routes may leave
the region. Every yielded destination is intended to be sensed once per
physical visit. The caller must sense the entry first, execute and sense
each step, and stop consuming on detection, budget exhaustion or error.
Planning does not record actual coverage or complete a region in state.


## `adaptive_uav_sar/simulation/belief_diagnostics.py`

Frozen compact checkpoint records, mass-only minimum rank and Shannon entropy in bits.


### `BeliefCheckpoint`

Scalar posterior measurements; never provide these to a search policy.


```python
reason: CheckpointReason
observation_count: int
completed_sweeps: int
total_distance: float
bayesian_update_count: int
target_cell_probability: float
target_region_probability: float
target_region_rank: int
entropy_bits: float | None
```


### `regional_rank`

```python
def regional_rank(probabilities: Mapping[int, float], region_id: int) -> int
```

Minimum competition rank by mass alone, over the supplied full partition.


### `posterior_entropy_bits`

```python
def posterior_entropy_bits(posterior: np.ndarray) -> float
```

Shannon entropy of a normalized posterior; zero terms contribute nothing.


## `adaptive_uav_sar/simulation/region_history.py`

Frozen region visit records. Planned entry is distinct from incidental physical region occupancy.


### `RegionVisit`

One accepted selection, with distances in cumulative cell units.

Entry means arrival at the planned sweep entry, not incidental occupancy
of any cell in the region. None means the entry was never reached (or a
low-level caller did not record it). End is completion or interruption.


```python
selection_index: int
region_id: int
selection_distance: float
entry_distance: float | None
end_distance: float
completed: bool
probability_at_selection: float
```


## `adaptive_uav_sar/simulation/results.py`

Post-episode records. See [results](09-results.md) for metric definitions and missing-value semantics. Properties that represent target-region entry/observation distances are derived from existing physical events; optional regional belief summaries require compact checkpoints.


### `TerminationReason`




Values: `detected`, `budget_exhausted`, `impossible_observation`, `no_progress`, `route_failure`.


### `SimulationResult`

Finished episode; histories share existing immutable records.

Arrays are shared read-only references, not a security boundary.
Construct through from_state after the simulator records its final snapshot.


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
belief_checkpoints: tuple[BeliefCheckpoint, ...] = field(default=(), repr=False)
region_history: tuple[RegionVisit, ...] = field(default=(), repr=False)
```


```python
def from_state(cls, state: SimulationState, termination_reason: TerminationReason, *, strategy_name: str, sensor: DetectionModel) -> 'SimulationResult'
```

Capture a terminated mission without mutating state or normalizing a map.


```python
success: bool  # property
```


```python
distance_to_detection: float | None  # property
```


```python
remaining_budget: float  # property
```


```python
transit_distance: float  # property
```


```python
sweep_distance: float  # property
```


```python
observation_count: int  # property
```


```python
trajectory: list[Cell]  # property
```


```python
completed_sweeps: int  # property
```


```python
region_revisits: int  # property
```


```python
immediate_revisits: int  # property
```


```python
unique_regions_completed: int  # property
```


```python
unique_valid_cells_observed: int  # property
```


```python
coverage_fraction: float  # property
```


```python
initial_target_probability: float  # property
```


```python
initial_zero_support_count: int  # property
```


```python
target_probability_history: tuple[tuple[int, float, float], ...]  # property
```

(Observation count, distance, target mass) at existing snapshots only.


```python
final_belief: np.ndarray | None  # property
```

Reuse final snapshot; None when belief logging was disabled.


```python
target_region_id: int  # property
```


```python
first_target_region_selection_distance: float | None  # property
```


```python
first_target_region_entry_distance: float | None  # property
```

Physical occupancy includes the start, transit and sweep detours.


```python
first_target_cell_observation_distance: float | None  # property
```


```python
target_cell_observation_count: int  # property
```


```python
target_region_selection_count: int  # property
```


```python
initial_target_region_probability: float | None  # property
```


```python
final_target_region_probability: float | None  # property
```


```python
initial_target_region_rank: int | None  # property
```


```python
final_target_region_rank: int | None  # property
```


```python
failure_class: str  # property
```

Classify completed episodes, with abnormal termination taking precedence.


```python
def summary(self) -> dict
```

Flat scalar metrics used by single-trial and batch result exports.


## `adaptive_uav_sar/simulation/simulator.py`

Core episode orchestration. See [simulation](04-simulation.md) for lifecycle details.


### `Simulator`

Reusable episode configuration; each run creates fresh state and RNG.


```python
config: SimulationConfig
sensor: DetectionModel
strategy: BaseStrategy
strategy_name: str | None = None
```


```python
def run(self, initial_belief: np.ndarray, target_position: Cell, *, target_valid_mask: np.ndarray | None=None, uav_traversable_mask: np.ndarray | None=None) -> SimulationResult
```

Run one stationary-target episode with an already normalized prior.

Target sampling and prior corruption belong to the experiment runner.
The config seed controls sensor randomness; reset the policy each run.


## `adaptive_uav_sar/simulation/state.py`

Mutable state for an episode, event dataclasses, snapshots and instrumentation. Hidden target details must stay outside policy views.


### `MovementEvent`

One movement segment and its cumulative cost.


```python
start: Cell
end: Cell
distance: float
total_distance: float
phase: Phase
```


### `ObservationEvent`

One sensor attempt; the true detection probability is private to the simulator.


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
belief_checkpoints: list[BeliefCheckpoint] = field(default_factory=list, init=False, repr=False)
region_history: list[RegionVisit] = field(default_factory=list, init=False, repr=False)
```


```python
current_belief: np.ndarray  # property
```

Materialize a normalized posterior; do not use for every update.


```python
def current_region_probabilities(self) -> dict[int, float]
```

Return cached posterior masses for every region, including empty support.


```python
remaining_budget: float  # property
```


```python
observation_count: int  # property
```


```python
trajectory: list[Cell]  # property
```


```python
def record_movement(self, destination: Cell, distance: float, phase: Phase) -> None
```

Record a segment already calculated and validated by the movement module.


```python
def record_observation(self, detection_probability: float, detected: bool, phase: Phase) -> None
```

Record a sensor result; belief updating is handled elsewhere.


```python
belief_logging_enabled: bool  # property
```


```python
def record_belief_after_observation(self) -> None
```

Call once after recording an observation and applying any belief update.


```python
def record_final_belief(self) -> None
```

Finalize histories at termination, even midway through a sweep.


```python
def start_region(self, region_id: int) -> None
```

Record selection of a region before traveling to it.


```python
def record_region_entry(self) -> None
```

Record arrival at the planned entry before its first sweep observation.


```python
def region_visit_history(self) -> tuple[RegionVisit, ...]
```

Snapshot visit records; support low-level callers without final logging.


```python
def complete_region(self) -> None
```

Record a fully completed sweep, including legitimate revisits.

## Research experiment preparation (Step 6.8)

These modules live under `adaptive_uav_sar/experiments/`. They prepare research inputs without running a search mission. For a runnable example and explanations of the returned diagnostics, see [experiment preparation](12-experiment-preparation.md).

| Module | Public interfaces |
|---|---|
| `corruption_configs.py` | `CorruptionConfig`, `phase6_simulation_config()`, `prepare_corruption_scenarios()` |
| `regional_analysis.py` | `RegionalAnalysis`, `classify_regions(masses, accessible_region_ids)`, `analyze_regions(scenario, config)` |
| `target_selection.py` | `TargetCandidate`, `TargetSelection`, `ScenarioSelection`, `eligibility_labels(region, corrupted_probability)`, `enumerate_candidates(scenario, config)`, `describe_target(scenario, config, position)`, `select_scenario_targets(candidates, label)`, `select_targets(scenario, config)` |
| `map_metrics.py` | `MapInformationMetrics`, `TargetProbabilityMetrics`, `FloorDiagnostics`, `probability_ratio(reference, corrupted)`, `spearman_correlation(reference, corrupted)`, `jensen_shannon_divergence(reference, corrupted)`, `analyze_map_information(scenario, config)`, `analyze_target_probabilities(scenario, config, position)`, `analyze_probability_floor(scenario, config, position, epsilon)` |
| `preparation_diagnostics.py` | `PreparationReport`, `SelectedFloorDiagnostics`, `prepare_diagnostics()`, `availability_rows(reports)`, `selection_rows(reports)`, `floor_rows(reports)`, `plot_preparation(report)`, `export_diagnostics(reports, output_dir, *, plots=True)` |

## Research planning and manifest (Step 6.9)

See [experiment manifest](13-experiment-manifest.md) for the workflow, file schemas, identities and example.

### `run_simulation.resolve_episode_inputs`

```python
def resolve_episode_inputs(
    scenario: PreparedScenario, config: SimulationConfig,
    name: str, floor_epsilon: float
) -> tuple[np.ndarray, SimulationConfig,
           FixedRankedStrategy | AdaptiveGreedyStrategy | ConventionalCoverageStrategy]
```

Resolve the actual prior, per-strategy configuration and fresh policy. Shared by the trial runner and identity planner. The base config has zero floor; the requested floor applies only to S5/S7 through the returned episode config, with the actual adjustment occurring during state initialization.

### `experiments/experiment_config.py`

```python
StrategyConfig(strategy: StrategyId, epsilon_id: EpsilonId = 'E0')
ExperimentConfig(seed_schedule: SeedSchedule = 'pilot', log_belief_entropy: bool = False)
```

Both records are frozen. `StrategyConfig.epsilon` gives the numeric mass allocation. `ExperimentConfig.sensor_seeds` returns the nested seed schedule; `simulation_config(sensor_seed=None)` returns the common simulation configuration for the requested seed; `sensor()` constructs the configured detection model.

```python
epsilon_ids_for_label(label: ScenarioLabel | None) -> tuple[EpsilonId, ...]
epsilon_ids_for_labels(labels: Iterable[ScenarioLabel]) -> tuple[EpsilonId, ...]
strategy_configurations(group: ExperimentGroup, epsilon_ids: Iterable[EpsilonId]) -> tuple[StrategyConfig, ...]
```

The first helper returns the label-specific grid, treating None as unlabeled. The second returns the union for actual eligibility labels (empty uses the partial grid). The third expands the approved group-specific strategy rules.

### `experiments/matched_targets.py`

```python
target_id(position: Cell) -> str
build_matched_targets(reports: Iterable[PreparationReport],
                      config: SimulationConfig | None = None) -> MatchedTargetRegistry
```

| Record | Main fields and properties |
|---|---|
| `PhysicalTarget` | `position`, computed `target_id` |
| `SelectionProvenance` | `corruption_id`, original `selection`, computed `target_id` |
| `MatchedTarget` | `corruption_id`, `target`, `candidate`; computed `target_id`, `eligibility_labels`, `epsilon_ids`, `requested_labels`; `epsilon_ids_for_label(label)` |
| `MatchedTargetRegistry` | `targets`, `provenance`, `matched` |

The builder requires the seven compatible preparation reports, validates original selections and recomputes actual labels for every coordinate under every map.

### `experiments/experiment_matrix.py`

```python
content_id(prefix: str, payload: object) -> str
array_fingerprint(array: np.ndarray) -> str
build_experiment_matrix(reports: Iterable[PreparationReport],
                        config: ExperimentConfig | None = None) -> ExperimentMatrix
```

`content_id` uses canonical JSON and SHA-256; `array_fingerprint` includes dtype, shape and exact logical array bytes.

| Record | Main fields and properties |
|---|---|
| `ExperimentRequest` | `request_id`, `group`, `corruption_id`, `target_id`, `position`, `requested_label`, `eligibility_labels`, `selection_percentile`, `strategy_config`, `sensor_seed`; computed `condition_key` |
| `ExperimentMatrix` | `experiment_id`, `protocol_id`, `config`, `registry`, `requests`; computed `unique_named_conditions` |

The matrix preserves every request, including repeated named conditions. Building it does not run simulations.

### `experiments/episode_identity.py`

```python
simulator_compatibility_id() -> str
state_array_fingerprint(array: np.ndarray) -> str
effective_inputs(scenario: PreparedScenario, config: SimulationConfig,
                 sensor: DetectionModel, position: Cell,
                 strategy: StrategyConfig, compatibility_id: str) -> EffectiveInputs
compare_results(a: SimulationResult, b: SimulationResult, *,
                allow_snapshot_difference: bool = False) -> None
verify_pair(rule: str, candidate: ConditionKey, source: ConditionKey,
            scenarios: Mapping[str, PreparedScenario], config: ExperimentConfig,
            expected: EffectiveInputs) -> RuleWitness
build_episode_plan(matrix: ExperimentMatrix,
                   reports: Iterable[PreparationReport]) -> EpisodePlan
```

`ConditionKey` is `(corruption_id, position, strategy, epsilon_id, sensor_seed)`. The compatibility ID fingerprints execution source files and numerical runtime. The state fingerprint also includes array strides. `effective_inputs` inspects the initialized state without executing a mission. `compare_results` raises `EquivalenceError` on a mismatch; the snapshot exception is for comparing compact runs with their own diagnostic replays. `verify_pair` performs four representative validation executions. `build_episode_plan` verifies all used rules before returning a plan, rejecting stale preparation reports or unsafe reuse.

| Record | Main fields and properties |
|---|---|
| `EffectiveInputs` | `compatibility_id`, `policy`, `position`, `controls_id`, `sensor_id`, `initial_belief`, `initial_weights`, `target_valid_mask`, `uav_traversable_mask`, `reachable_mask`; computed `fingerprint` |
| `RuleWitness` | `rule`, `candidate`, `source`, `runs` |
| `RuleSummary` | `rule`, `eliminated`, `witnesses`, `skipped_exact_mismatch`; computed `status` |
| `PhysicalEpisode` | `episode_id`, `source_request_id`, `condition_key`, `effective_inputs`, `request_count` |
| `EpisodeAssignment` | `request_id`, `source_episode_id`, `reuse_rules` |
| `EpisodePlan` | `experiment_id`, `compatibility_id`, `episodes`, `assignments`, `rules`, `unique_named_conditions`; computed `verification_runs` |

The plan contains no completed pilot outcomes.

### `experiments/manifest.py`

```python
workload_summary(matrix: ExperimentMatrix, plan: EpisodePlan) -> dict
export_manifest(matrix: ExperimentMatrix, plan: EpisodePlan,
                reports: Iterable[PreparationReport], output_dir: Path) -> Path
```

The workload includes counts, per-rule savings and projected schedules; runtime and storage fields in the immutable planning archive remain null; measured values are recorded separately. The exporter validates the supplied verified plan and writes nine files to a new directory, returning that path. It does not execute simulations. The CLI `python -m adaptive_uav_sar.experiments.manifest --seed-schedule pilot --output-dir PATH` builds the reports, matrix and verified plan before export. It also accepts `--log-belief-entropy`. The saved-manifest loader and batch executor are implemented below.

## Manifest consumption and batch execution (Step 6.10)

The modules below live in `adaptive_uav_sar/experiments/`. See [batch execution](14-batch-execution.md) for the CLI and recovery workflow, and [batch results and audit](15-batch-results-and-audit.md) for data ownership and audit interpretation. Signatures are taken from the implemented source; private helpers are omitted. The historical names `run_serial` and `resume_serial` also accept multiple workers.

### `experiments/manifest_loader.py`

Read and validate an existing Phase 6 plan without executing search missions.

**`ValidatedManifest`**

Validated typed plan, prepared scenarios and exact original file bytes.

```python
matrix: ExperimentMatrix
plan: EpisodePlan
scenarios: Mapping[str, PreparedScenario]
artifacts: Mapping[str, bytes]
manifest_digest: str
```


```python
def read_artifacts(directory: Path) -> tuple[dict[str, bytes], dict]
```

Capture required files and verify their recorded digests, without simulation imports.

```python
def load_manifest(directory: Path) -> ValidatedManifest
```

Validate all nine v1 artifacts against current code and exact runtime.


### `experiments/episode_executor.py`

Execute one validated canonical episode and return compact, portable records.

**`EpisodePayload`**

Canonical execution data only; timings are not scientific outcomes.

```python
experiment_id: str
manifest_digest: str
episode: PhysicalEpisode
summary: tuple[tuple[str, Scalar], ...]
belief_checkpoints: tuple[BeliefCheckpoint, ...]
region_history: tuple[RegionVisit, ...]
simulation_seconds: float
extraction_seconds: float
def summary_dict(self) -> dict[str, Scalar]
```

- `summary_dict`: Return an independent dictionary for persistence or inspection.

**`EpisodeExecutor`**

Index an already validated plan once; execute only its canonical IDs.

```python
def __init__(self, validated: ValidatedManifest) -> None
def execute(self, episode_id: str) -> EpisodePayload
```

- `execute`: Run exactly one canonical episode; unexpected exceptions propagate.


### `experiments/coordinator_lock.py`

Process-level exclusive coordinator lock for a local POSIX execution directory.

```python
def coordinator_lock(directory: Path) -> Iterator[None]
```

Hold a nonblocking OS advisory lock until the coordinator exits.


### `experiments/result_store.py`

Transactional SQLite storage for canonical results, with no simulation execution.

**`ResultStore`**

One coordinator-owned connection, bound to a manifest and explicit scope.

```python
def __init__(self, path: Path, validated: ValidatedManifest, episode_ids: tuple[str, ...], *, create: bool=False) -> None
def close(self) -> None
def statuses(self) -> dict[str, str]
def begin_episode(self, episode_id: str, *, retry_errors: bool=False) -> int
def recover_running(self) -> tuple[str, ...]
def committed_timings(self) -> tuple[float, float]
def audit_completed(self) -> None
def commit_episode(self, payload: EpisodePayload, attempt: int) -> float
def record_error(self, episode_id: str, attempt: int, message: str) -> None
def read_result(self, episode_id: str) -> dict
```

- `close`: Release the coordinator connection.
- `statuses`: Return execution statuses, independent of search outcomes.
- `begin_episode`: Claim pending/interrupted work, or explicitly retry an error.
- `recover_running`: Close orphaned attempts after the coordinator obtains the OS lock.
- `committed_timings`: Cumulative simulation/extraction seconds from committed rows only.
- `audit_completed`: Check readable, ordered histories and key controls of every result.
- `commit_episode`: Commit all scientific records and completion together; return wall time.
- `record_error`: Persist infrastructure failure separately; never create a search result.
- `read_result`: Read a completed result with ordered compact histories, without replay.


### `experiments/parallel_execution.py`

Spawn independent episode workers; never open SQLite from a worker.

**`WorkerOutcome`**

Portable result or an ordinary episode exception, not a pool failure.

```python
payload: EpisodePayload | None
error: str | None = None
traceback: str | None = None
```


```python
def validate_workers(workers: int) -> None
```

Require a positive integer, excluding Boolean values.

```python
def initialize_worker(inputs: Path, experiment_id: str, manifest_digest: str, compatibility_id: str) -> None
```

Validate archived inputs once per spawned process, not once per episode.

```python
def execute_worker(episode_id: str) -> WorkerOutcome
```

Run one episode using a process-local executor and compact return data.

```python
def parallel_results(inputs: Path, validated: ValidatedManifest, episode_ids: tuple[str, ...], workers: int, begin: Callable[[str], int]) -> Iterator[tuple[str, int, WorkerOutcome]]
```

Yield completed work with at most one outstanding task per worker.


### `experiments/batch_runner.py`

Run or resume an explicit validation subset or full pilot using one coordinator.

```python
def select_scope(validated: ValidatedManifest, *, limit: int | None=None, episode_ids: tuple[str, ...] | None=None, all_episodes: bool=False) -> tuple[str, ...]
```

Require one explicit scope; only the pilot schedule permits all episodes.

```python
def execution_purpose(validated: ValidatedManifest, scope: tuple[str, ...]) -> str
```

Classify an already validated scope without trusting derived summaries.

```python
def run_serial(validated: ValidatedManifest, output_dir: Path, *, limit: int | None=None, episode_ids: tuple[str, ...] | None=None, all_episodes: bool=False, continue_on_error: bool=False, progress: Callable[[str], None] | None=None, workers: int=1) -> dict
```

Create a fresh explicit validation subset or full pilot; never import prior results.

```python
def resume_serial(output_dir: Path, *, retry_errors: bool=False, continue_on_error: bool=False, progress: Callable[[str], None] | None=None, workers: int=1) -> dict
```

Reopen the original scope, audit committed results, and recover unfinished work.

```python
def execution_status(output_dir: Path) -> dict
```

Audit an idle execution directory and report durable status without recovery.


### `experiments/analysis_reconstruction.py`

Reconstruct requested conditions from audited canonical results without replay.

```python
def archive_rows(data: bytes) -> tuple[tuple[str, ...], list[dict[str, str]]]
```

Read the already validated canonical CSV without losing label strings.

```python
def reconstruct(requests: list[dict[str, str]], episodes: list[dict[str, str]], statuses: Mapping[str, str], summaries: Mapping[str, dict], prepared_maps: Mapping[str, dict]) -> list[dict]
```

Restore only selected requests, including explicit missing-result states.


### `experiments/batch_exports.py`

Export an idle audited execution directory as deterministic analysis CSVs.

```python
def export_batch(output_dir: Path, *, export_dir: Path | None=None) -> dict
```

Export selected scope without executing, recovering or changing results.


### `experiments/benchmark.py`

Benchmark proper validation subsets without changing the scientific protocol.

```python
def stratum(row: dict[str, str]) -> tuple[str, str, str]
```

Group physical episodes by canonical policy, map and floor.

```python
def select_benchmark_scope(episodes: list[dict[str, str]], size: int, seed: int=6209) -> tuple[str, ...]
```

Select deterministic nested subsets, covering marginal factors first.

```python
def scientific_digest(path: Path) -> str
```

Hash deterministic scientific records, excluding timings and attempts.

```python
def inspect_run(directory: Path, scope: tuple[str, ...], episodes: list[dict[str, str]]) -> dict
```

Check completion, collect timings and estimate population-weighted work.

```python
def benchmark(manifest: Path, output: Path, sizes: tuple[int, ...], workers: tuple[int, ...]) -> dict
```

Run fresh matched subsets and export/audit them without pilot execution.


### `experiments/pilot_audit.py`

Audit the completed synthetic pilot without replaying or replacing results.

```python
def digest_file(path: Path) -> str
```

Hash a file incrementally without loading the entire artifact.

```python
def check_metrics(row: Mapping) -> None
```

Check conservative physical invariants and ordered checkpoint counters.

```python
def subset_digest(db: sqlite3.Connection, ids: set[str] | None=None) -> str
```

Match the benchmark digest format, optionally selecting a known scope.

```python
def check_benchmark(db: sqlite3.Connection, report: dict, experiment_id: str, manifest_digest: str, scope: set[str]) -> dict
```

Verify exact scientific equality with the earlier independent runs.

```python
def audit_pilot(directory: Path, benchmark_report: Path | None=None) -> dict
```

Check immutable inputs, durable results and every exported CSV under lock.

### `adaptive_uav_sar/run_experiments.py`

`main(argv: list[str] | None = None) -> int` implements validate, run, resume, status and export. Use the CLI examples on [page 14](14-batch-execution.md).

## Exact sensor evaluation

- [evaluate_schedule](../adaptive_uav_sar/exact_evaluation/expectations.py) takes cumulative observation distances and keyword arguments `p_true`, `budget` and optional `checkpoints`. Its immutable SensorExpectations result gives available and expected attempts, detection and failure probabilities, first and later hit probabilities, expected penalized distance, normalized AUC and checkpoint pairs.
- [build_all_miss_trajectory](../adaptive_uav_sar/exact_evaluation/trajectory.py) accepts policy, config and initial belief, plus keyword-only `p_assumed`, `placeholder_target` and optional target and traversal masks. The placeholder supplies private simulator metadata. Retain the planner likelihood during forced misses. See the [validity conditions and example](18-exact-evaluation.md).
