# 03 - Architecture and UML

[Documentation home](README.md)

The runner owns experimental preparation; the simulator owns execution; policies own region selection; state owns mutable mission data. Visualization is downstream of execution.

## Package dependency diagram

Arrows point from a caller or dependent module toward the module it uses. Dashed edges represent optional or local dependencies. This includes all supplied modules; unavailable auxiliary scripts are listed separately below.

```mermaid
flowchart TD
    RUN[run_simulation] --> COR[heatmap_corruption]
    COR --> SD[spatial_displacement]
    COR --> IC[incorrect_confidence]
    COR --> RW[incorrect_relative_weighting]
    RUN --> SIM[simulator]
    RUN --> SUP[probability_support]
    RUN --> CFG[config]
    RUN --> DET[detection_model]
    RUN --> FIX[fixed_rank]
    RUN --> AD[adaptive_greedy]
    RUN --> PATH[pathfinding]
    RUN --> RES[results]
    RUN -. optional exports .-> PLOT[plot_simulation]
    SIM --> CFG
    SIM --> DET
    SIM --> ST[state]
    SIM --> MOVE[movement]
    SIM --> PATH
    SIM --> REG[region_sweep]
    SIM --> INT[belief_integration]
    SIM --> BASE[base_strategy]
    SIM --> RES
    ST --> CFG
    ST --> DET
    ST --> SUP
    ST -. region labels .-> REG
    MOVE --> ST
    MOVE -. A star .-> PATH
    PATH --> MOVE
    PATH --> ST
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
    FIX --> RANK[region_ranking]
    AD --> RANK
    RANK --> BASE
    RANK --> REG
    RANK --> MOVE
    BASE --> ST
    BASE --> REG
    RES --> ST
    RES --> CFG
    RES --> DET
    PLOT --> RES
    PLOT --> REG
    PLOT --> PATH
    LEG[bayesian_updating: standalone experiment]
```

`movement` and `pathfinding`, and `state` and `region_sweep`, have mutual dependencies resolved with local imports. The `bayesian_updating.py` experiment is independent of the main simulation loop. `inspect_environment.py`, `plot_my_results.py`, and `benchmarks/benchmark_lazy_normalization.py` were not supplied, so their import relationships are not shown. The two unavailable corruption modules are included as runner dependencies only.

## UML class diagram

This is a structural UML view of every class in the supplied source, with key members rather than every helper. Solid arrows represent structural relationships, dashed arrows represent usage, and inheritance triangles point to the base class.

```mermaid
classDiagram
    direction TB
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
        +run(initial_belief, target_position) SimulationResult
    }
    class SimulationConfig {
        +search_budget
        +regions_per_axis
        +random_seed
        +resolve_start_position(map_shape)
    }
    class SimulationState {
        +position
        +target_position
        +initial_belief
        +belief_map
        +target_valid_mask
        +uav_traversable_mask
        +current_belief
        +remaining_budget
        +record_movement()
        +record_observation()
        +start_region()
        +complete_region()
    }
    class DetectionModel {
        +P_D
        +detect(observed_cell, target_cell, rng)
        +negative_likelihood()
    }
    class BeliefMap {
        -_weights
        -_total_mass
        -_region_mass
        +update_failure(cell, P_D)
        +normalized_map()
        +region_probabilities()
        +reconcile()
    }
    class BaseStrategy {
        <<abstract>>
        +updates_belief
        +reset(initial_view)
        +select_region(view) int
    }
    class FixedRankedStrategy {
        -_ranking
        +ranking
        +reset(initial_view)
        +select_region(view) int
    }
    class AdaptiveGreedyStrategy {
        +select_region(view) int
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
        +shape
        +slices
        +cell_count
    }
    class MovementStep {
        +start
        +end
        +distance
    }
    class MovementEvent {
        +start
        +end
        +distance
        +total_distance
        +phase
    }
    class ObservationResult {
        +cell
        +phase
        +detected
        +P_D
    }
    class ObservationEvent {
        +index
        +position
        +phase
        +detection_probability
        +detected
        +total_distance
    }
    class BeliefSnapshot {
        +observation_count
        +position
        +total_distance
        +region_id
        +completed_sweeps
        +reason
        +belief
    }
    class SimulationResult {
        +strategy_name
        +termination_reason
        +target_position
        +distance_traveled
        +success
        +coverage_fraction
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
    SimulationResult --> SimulationConfig
    SimulationResult --> DetectionModel
    SimulationResult --> TerminationReason
    SimulationResult o-- MovementEvent
    SimulationResult o-- ObservationEvent
    SimulationResult o-- BeliefSnapshot
    SimulationResult ..> SimulationState : from_state
    BaseStrategy <|-- FixedRankedStrategy
    BaseStrategy <|-- AdaptiveGreedyStrategy
    BaseStrategy ..> StrategyView
    StrategyView o-- Region
    BeliefMap ..> ImpossibleObservationError : raises
```

The event objects and snapshot arrays are shared with the result rather than duplicated. The policy only receives `StrategyView`, never `SimulationState` or a finished result.

## Sequence diagram: one episode

```mermaid
sequenceDiagram
    participant R as Runner
    participant S as Simulator
    participant St as State
    participant P as Policy
    participant M as Movement / sweep
    participant O as Observation integration
    participant B as BeliefMap
    R->>R: Sample target; corrupt and mask prior
    R->>S: run(prior, target, masks)
    S->>St: Initialize state, floor, region cache
    S->>M: Partition and determine reachable entries
    S->>P: reset(initial StrategyView)
    loop Until termination
        S->>P: select_region(view)
        P-->>S: region ID
        S->>St: start_region(id)
        loop Transit and sweep observations
            S->>M: Plan and execute affordable step
            M->>St: Record movement
            S->>O: observe_and_update()
            O->>St: Record sensor outcome
            alt Eligible miss
                O->>B: update_failure(cell, P_D)
                B-->>O: Updated cached weights
            end
            O->>St: Record interval snapshot if due
            O-->>S: Observation result
            Note over S,O: Stop immediately on hit or failure; entry sensing needs no new movement
        end
        opt Actual sweep completed
            S->>St: complete_region()
            S->>St: Read regional masses
            Note over S,P: Rebuild view for next decision if continuing
        end
    end
    S->>St: record_final_belief()
    S-->>R: SimulationResult
    R->>R: Build TrialResult; optional export and plots
```

The sequence is a conceptual normal-path view. Initial occupancy may be sensed before movement, and transit arrival is recorded as a sweep observation. See [simulation engine](04-simulation.md) for termination details.
