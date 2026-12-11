# 03 - Architecture and module connections

[Documentation home](README.md)

The project is easier to understand if you separate preparing an experiment, running one episode and analyzing the result. The runner owns the experimental inputs; the simulator owns execution; policies own region selection; state owns mutable mission data. The result is the boundary between execution and analysis.

## Package dependency diagram

Arrows point from the caller toward a dependency. This shows the core architecture rather than every import of NumPy or Python utilities.

```mermaid
flowchart TD
    RUN[run_simulation] --> PREP[scenario_preparation]
    PREP --> COR[heatmap_corruption]
    COR --> SD[spatial_displacement]
    COR --> IC[incorrect_confidence]
    COR --> RW[incorrect_relative_weighting]
    PREP --> SUP[probability_support]
    PREP --> PATH[pathfinding]
    RUN --> SIM[simulator]
    RUN --> CFG[config]
    RUN --> FIX[fixed_rank]
    RUN --> AD[adaptive_greedy]
    RUN --> CON[conventional_coverage]
    RUN --> EXP[experiment_exports]
    RUN -. optional .-> PLOT[plot_simulation]
    SIM --> ST[state]
    SIM --> MOVE[movement]
    SIM --> PATH
    SIM --> REG[region_sweep]
    SIM --> INT[belief_integration]
    SIM --> BASE[base_strategy]
    SIM --> RES[results]
    ST --> CFG
    ST --> DET[detection_model]
    ST --> SUP
    ST -. region labels .-> REG
    ST --> DIAG[belief_diagnostics]
    ST --> VISIT[region_history]
    MOVE --> ST
    MOVE -. obstacle routing .-> PATH
    PATH --> MOVE
    REG --> MOVE
    REG --> PATH
    REG --> ST
    INT --> OBS[observation]
    INT --> DET
    INT --> ST
    OBS --> DET
    OBS --> ST
    FIX --> BASE
    AD --> BASE
    CON --> BASE
    FIX --> RANK[region_ranking]
    AD --> RANK
    RANK --> BASE
    BASE --> ST
    BASE --> REG
    RES --> ST
    RES --> REG
    RES --> DIAG
    RES --> VISIT
    EXP --> DIAG
    EXP --> VISIT
    PLOT --> RES
    PLOT --> REG
    PLOT --> PATH
```

Some mutually dependent modules, such as movement/pathfinding and state/region_sweep, use local imports to avoid circular initialization. The export module uses a type-only reference to `TrialResult` and does not import the runner at runtime. The earlier `bayesian_updating.py` script is independent of this loop. Auxiliary inspection, legacy plotting and benchmark scripts are outside this diagram.

## What each piece owns

| Module | Responsibility |
|---|---|
| `scenario_preparation.py` | Normalize and mask truth, corrupt it, prepare uniform prior and reachability, own reusable immutable inputs |
| `run_simulation.py` | Choose target, create strategy-specific configuration and simulator, collect matched results |
| `simulation/config.py` | Immutable episode settings |
| `simulation/simulator.py` | Execution order, termination, policy decision boundaries |
| `simulation/state.py` | Current pose, budget, histories, cached belief and lifecycle instrumentation |
| `simulation/movement.py` | Transit steps and movement execution |
| `simulation/pathfinding.py` | Reachability and A* paths around obstacles |
| `simulation/region_sweep.py` | Canonical region geometry and lawnmower coverage |
| `simulation/observation.py` | A single sensor attempt |
| `simulation/detection_model.py` | Sensor model and lazy Bayesian belief map |
| `belief_map_updating/belief_integration.py` | Connect observation, eligible posterior update and interval snapshots |
| `simulation/probability_support.py` | Normalization, cutoff utility and probability floor |
| `search_strategies/` | Restricted policy interface, ranking and three concrete policy classes |
| `simulation/belief_diagnostics.py` | Scalar checkpoint records and rank/entropy helpers |
| `simulation/region_history.py` | Immutable records of accepted region visits |
| `simulation/results.py` | Completed episode, coverage/recovery metrics and outcome classification |
| `experiment_exports.py` | History rows and streaming CSV exports |
| `plots/plot_simulation.py` | Plots and animations from recorded results |

## Research preparation and planning

The core diagrams below describe a single physical search episode. A separate research layer creates the inputs and decides which physical episodes are required across the whole study. The policy information boundary is unchanged.

```mermaid
flowchart TD
    C[corruption_configs] --> D[preparation_diagnostics]
    R[regional_analysis] --> D
    T[target_selection] --> D
    M[map_metrics] --> D
    E[experiment_config] --> D
    D --> MT[matched_targets]
    MT --> X[experiment_matrix]
    E --> X
    X --> I[episode_identity]
    D --> I
    I --> H[manifest]
    X --> H
    D --> H
    I -->|Resolve actual inputs and verify witnesses| S[run_simulation]
    H --> F[Nine-file experiment plan]
    F --> B[Batch execution]
```

Arrows in this diagram show information flow, not Python import direction. The manifest CLI orchestrates the stages; the exporter receives a verified plan.

| Module under `experiments/` | Responsibility |
|---|---|
| `corruption_configs.py` | Approved corruption settings, reference map and common simulation configuration |
| `regional_analysis.py`, `target_selection.py` | Region mass/rank/class and deterministic target eligibility and percentile selection |
| `map_metrics.py`, `preparation_diagnostics.py` | Pre-floor map/target metrics, hypothetical floor diagnostics and preparation reports |
| `experiment_config.py` | Groups, strategy/epsilon rules, nested seed schedules and compact logging controls |
| `matched_targets.py` | Unique coordinates, original selection provenance and actual map-specific labels |
| `experiment_matrix.py` | Full set of named analysis requests and content-based identities |
| `episode_identity.py` | Exact effective-input fingerprints, approved reuse, representative real-run verification and canonical episode plan |
| `manifest.py` | Validate and export the nine-file plan and workload summary |

The trial runner and identity planner both use `resolve_episode_inputs()` to select the actual prior, strategy implementation and floor setting. The planner constructs initialized state for fingerprints, and uses the existing trial runner for representative verification. It does not implement another search loop. All analysis requests survive even when several share one physical episode.

See [experiment preparation](12-experiment-preparation.md) and [experiment manifest](13-experiment-manifest.md) for the research-specific workflow. The batch consumer is now implemented; see [batch execution](14-batch-execution.md).

## Structural UML

Key relationships and selected attributes are shown below. The same prepared scenario may be used by many independent trials; each strategy execution creates its own state.

```mermaid
classDiagram
    direction TB
    class PreparedScenario {
        +ground_truth
        +corrupted_prior
        +uniform_prior
        +target_valid_mask
        +uav_traversable_mask
        +reachable_mask
        +start_position
        +metadata
        +validate_config()
    }
    class TrialResult {
        +ground_truth
        +corrupted_prior
        +metadata
        +results
    }
    class Simulator {
        +config
        +sensor
        +strategy
        +run() SimulationResult
    }
    class SimulationConfig {
        +search_budget
        +regions_per_axis
        +random_seed
        +log_belief_checkpoints
        +log_belief_entropy
    }
    class SimulationState {
        +position
        +target_position
        +belief_map
        +movements
        +observations
        +start_region()
        +record_region_entry()
        +complete_region()
        +record_final_belief()
    }
    class DetectionModel {
        +P_D
        +detect()
    }
    class BeliefMap {
        +update_failure()
        +probability()
        +region_probabilities()
        +normalized_map()
    }
    class BaseStrategy {
        <<abstract>>
        +updates_belief
        +reset()
        +select_region() int
    }
    class FixedRankedStrategy {
        +ranking
    }
    class AdaptiveGreedyStrategy
    class ConventionalCoverageStrategy {
        +coverage_order
    }
    class StrategyView {
        +position
        +regions
        +region_probabilities
        +accessible_region_ids
        +remaining_budget
        +completed_sweeps
    }
    class Region {
        +id
        +r0
        +r1
        +c0
        +c1
        +entry
        +slices
    }
    class MovementStep
    class MovementEvent
    class ObservationResult
    class ObservationEvent
    class BeliefSnapshot {
        +belief
        +reason
        +total_distance
    }
    class BeliefCheckpoint {
        +reason
        +target_cell_probability
        +target_region_probability
        +target_region_rank
        +entropy_bits
    }
    class RegionVisit {
        +selection_index
        +region_id
        +selection_distance
        +entry_distance
        +end_distance
        +completed
        +probability_at_selection
    }
    class SimulationResult {
        +success
        +termination_reason
        +failure_class
        +distance_traveled
        +region_history
        +belief_checkpoints
        +summary()
    }
    class TerminationReason {
        <<enumeration>>
        DETECTED
        BUDGET_EXHAUSTED
        IMPOSSIBLE_OBSERVATION
        NO_PROGRESS
        ROUTE_FAILURE
    }
    class ImpossibleObservationError
    class TransitRouteError
    class SweepRouteError
    PreparedScenario ..> TrialResult : reusable inputs
    TrialResult o-- SimulationResult
    Simulator --> SimulationConfig
    Simulator --> DetectionModel
    Simulator --> BaseStrategy
    Simulator ..> SimulationState : creates
    Simulator ..> SimulationResult : returns
    Simulator ..> MovementStep : executes
    Simulator ..> ObservationResult : senses
    Simulator ..> TransitRouteError : handles
    Simulator ..> SweepRouteError : handles
    Simulator ..> ImpossibleObservationError : handles
    SimulationState --> SimulationConfig
    SimulationState *-- BeliefMap
    SimulationState *-- MovementEvent
    SimulationState *-- ObservationEvent
    SimulationState *-- BeliefSnapshot
    SimulationState *-- BeliefCheckpoint
    SimulationState *-- RegionVisit
    SimulationResult --> SimulationConfig
    SimulationResult --> DetectionModel
    SimulationResult --> TerminationReason
    SimulationResult o-- MovementEvent
    SimulationResult o-- ObservationEvent
    SimulationResult o-- BeliefSnapshot
    SimulationResult o-- BeliefCheckpoint
    SimulationResult o-- RegionVisit
    SimulationResult ..> SimulationState : from_state
    BaseStrategy <|-- FixedRankedStrategy
    BaseStrategy <|-- AdaptiveGreedyStrategy
    BaseStrategy <|-- ConventionalCoverageStrategy
    BaseStrategy ..> StrategyView
    StrategyView o-- Region
    BeliefMap ..> ImpossibleObservationError : raises
```

## Sequence diagram: one episode within a trial

```mermaid
sequenceDiagram
    participant R as Runner
    participant P as Scenario preparation
    participant S as Simulator
    participant St as State
    participant A as Policy
    participant M as Movement / sweep
    participant O as Observation integration
    participant B as BeliefMap
    R->>P: prepare_scenario(truth, config, corruption, masks)
    P-->>R: PreparedScenario
    R->>R: Choose target and policy-specific prior
    R->>S: run(prior, target, masks)
    S->>St: Initialize state, floor, region cache
    St->>St: Initial checkpoint / snapshot if enabled
    S->>M: Determine reachable entries
    S->>A: reset(initial StrategyView)
    loop Until termination
        S->>A: select_region(view)
        A-->>S: region ID
        S->>St: start_region(id), record selection mass
        loop Transit, if needed
            S->>M: Execute affordable transit step
            M->>St: Record movement
            S->>O: Sense if enabled and not shared entry
            O->>St: Record observation
            opt Eligible miss
                O->>B: update_failure(cell, P_D)
            end
            O->>St: Save interval snapshot if due
        end
        S->>St: record_region_entry()
        loop Entry sensing and sweep
            S->>O: observe_and_update()
            O->>St: Record observation
            opt Eligible miss
                O->>B: update_failure(cell, P_D)
            end
            O->>St: Save interval snapshot if due
            S->>M: Execute next affordable step if needed
        end
        opt Actual coverage complete
            S->>St: complete_region(), finalize visit
            St->>St: Save sweep checkpoint / snapshot
        end
        Note over S,A: Rebuild restricted view only if continuing
    end
    S->>St: record_final_belief(), finalize interrupted visit
    S-->>R: SimulationResult
    R->>R: Build TrialResult; optional export and plots
```

This is a normal-path diagram, not an assertion that every episode reaches every step. An initial occupancy observation may occur before transit. Detection, route failure, an impossible observation or budget exhaustion may interrupt transit or a sweep. The no-progress guard can reject a proposed selection before a visit starts.

## Information boundary

The policy receives `StrategyView`, containing pose, regional geometry and masses, accessible IDs, remaining budget and completed sweeps. It does not receive state, target coordinates, target-specific diagnostics or results. The simulator and analysis code use privileged information only for sensing and evaluation. This is an architectural boundary, not a security sandbox.

## Where to go next

[Simulation lifecycle](04-simulation.md) explains movement and state. [Runner](08-runner.md) shows how to reuse scenarios. [Results](09-results.md) explains the recorded data.

## Batch execution architecture

The batch layer orchestrates existing single-episode execution. It never implements a second simulator.

```mermaid
flowchart TD
    CLI[run_experiments] --> ML[manifest_loader]
    ML --> VM[ValidatedManifest]
    VM --> BR[batch_runner]
    BR --> LOCK[coordinator_lock]
    BR --> EE[episode_executor]
    BR --> PE[parallel_execution]
    PE --> EE
    EE --> RT[run_prepared_trial]
    RT --> SIM[Simulator]
    SIM --> PAY[EpisodePayload via executor]
    PAY --> BR
    BR --> DB[(ResultStore SQLite)]
    VM --> EX[batch_exports]
    DB --> EX
    EX --> AR[analysis_reconstruction]
    AR --> CSV[Analysis CSVs]
    DB --> AU[pilot_audit]
    VM --> AU
    CSV --> AU
    BEN[benchmark] --> CLI
    BEN --> AU
```

| Module | Responsibility |
|---|---|
| `manifest_loader.py` | Validate checksums, compatibility, regenerated inputs and plan; capture archived bytes |
| `episode_executor.py` | Execute a canonical episode and extract its compact immutable payload |
| `batch_runner.py` | Scope, directory setup, progress, attempts, resume and single-writer coordination |
| `coordinator_lock.py` | Exclusive POSIX advisory lock on an execution directory |
| `parallel_execution.py` | Spawn independent workers; bound outstanding tasks; transport results or errors |
| `result_store.py` | SQLite schema, atomic persistence and consistency checks |
| `analysis_reconstruction.py` | Restore requested metadata and share verified physical outcomes |
| `batch_exports.py` | Export scalar results, status and unique histories without running searches |
| `benchmark.py` | Matched validation subsets and resource/reproducibility measurements |
| `pilot_audit.py` | Verify completed pilot integrity and benchmark agreement without replay |

One coordinator owns SQLite and logging. Each worker initializes its own validated prepared scenarios; each episode creates fresh simulation state and sensor RNG. The coordinator records a running attempt before dispatch and commits summary, histories and completion together. On interruption, uncommitted running attempts can be recovered at the next resume. No worker writes directly to the database.

See [batch results and audit](15-batch-results-and-audit.md) for the result relationships and audit boundary.
