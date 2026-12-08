# SAREnv: Codebase Overview and Research Extensions

## 1. Overview

SAREnv is a geospatial search-and-rescue framework for generating and evaluating UAV search paths. It supports realistic geographic features, terrain-informed probability maps, stationary missing-person locations, and comparisons of single- and multi-UAV search strategies. In the reviewed code, paths are generated offline and evaluated afterward; search observations do not influence subsequent actions.

## 2. How SAREnv works

```text
Load and crop environment (loading.py)
    -> Sample missing-person locations (lost_person.py)
    -> Generate complete UAV paths (paths.py)
    -> Evaluate paths (metrics.py)
    -> Compare algorithms and export results (evaluator.py)
```

| File | Functionality |
| --- | --- |
| `core/loading.py` | Loads geographic features and a precomputed probability heatmap. Crops both to a circular search region whose radius depends on environment type, climate and requested size. The cropped heatmap is not renormalized; its sum represents the retained probability mass. |
| `core/lost_person.py` | Samples stationary target locations using geographic feature probability weights and a 15 m feature buffer. Optional random sampling selects features uniformly, not locations uniformly across the entire map. Target sampling does not directly use the raster heatmap. |
| `analytics/paths.py` | Generates spiral, concentric-circle, pizza-zigzag, greedy and random-walk paths. Supports distance budgets, camera field of view, altitude and multiple drones. Greedy planning prioritizes newly covered probability mass using predicted shared coverage. |
| `analytics/metrics.py` | Scores completed paths using probability mass covered, distance-discounted scores, victim detection percentage, area covered and total distance. Also calculates cumulative metrics for visualization. |
| `analytics/evaluator.py` | Runs algorithms across datasets and environment sizes, registers custom path generators, shares sampled victim locations across algorithms within an environment, and exports results to DataFrames and CSV files. |

## 3. Current assumptions and limitations

- Complete paths are planned in advance. There is no observation-driven replanning or Bayesian belief updating.
- Detection is deterministic: a target within the buffered path is counted as found. The reviewed detection code uses a constant circular footprint derived from altitude and camera field of view, without occlusion or false negatives.
- The same heatmap is supplied for planning and probability-coverage scoring. High coverage of an incorrect prior need not imply successful detection.
- The baseline evaluator samples multiple candidate target locations once per environment and scores the same paths against them. This is not a sequence of independent interactive searches. Its default sampling does not enable the optional random-feature branch.
- The global discounted score counts repeated visible cells and discounts drone paths sequentially by distance, rather than modeling simultaneous flight time. Per-path cumulative scores use different counting rules.
- Exported cumulative victim counts are artificial linear estimates, not observed detection events; they may also use the wrong algorithm's final result. Some exported environment labels and in-memory summaries may be unreliable. These should be audited before research use.

## 4. Proposed research extensions

**Research question:** When the initial probability map is wrong, can a search strategy recover as observations come in?

Start with a single UAV and simple policies, comparing a fixed-belief strategy with an adaptive belief-updating strategy under matched movement rules, detection assumptions and distance budgets.

| Component to add | Purpose |
| --- | --- |
| Step-based search environment | Maintain UAV position, remaining budget, hidden target location and search history. Execute actions, produce observations and terminate on detection or budget exhaustion. |
| Separate ground truth and initial belief | Independently control target sampling and the map supplied to the UAV. Generate reproducible prior errors, such as displaced hotspots, excessive confidence and missing probability mass in relevant regions. |
| Observation model | Define the probability of detecting a target given its location and UAV footprint. Begin with a simple model that supports false negatives; terrain-dependent visibility can follow. |
| Bayesian belief updates | Update the probability map after observations, including unsuccessful searches. Preserve the possibility of revisiting areas when detection is imperfect. |
| Adaptive path policy | Select the next move using the updated belief. Retain comparable fixed-belief and existing static baselines. |
| Experimental evaluation | Run paired trials with identical target locations and controlled random seeds. Record actual detection events, success rate under a fixed budget, distance to detection, and performance across prior-error types and severities. Treat unsuccessful trials explicitly. |

The core interaction loop would be:

```text
Initialize target and UAV belief
    -> Choose action -> Move -> Observe -> Update belief (adaptive policy)
    -> Repeat until detection or budget exhaustion
    -> Record actual outcomes
```

## 5. Open decisions and later extensions

- Decide whether to preserve cropped probability mass, normalize conditional on the target being inside the search region, or generate custom priors over that region. If targets may be outside, explicitly represent that possibility. Avoid hard zero priors where recovery should be possible.
- Decide how to construct the ground-truth target distribution and quantify initial-map error independently of the UAV belief.
- Keep the existing baseline code intact where practical. Reuse loading, geometry and experiment-management utilities, but audit metrics and configuration handling before relying on them.
- Multi-UAV coordination, terrain-dependent detection and reinforcement learning are possible later extensions. An RL policy and training environment should be separate from the existing offline path-generation functions.

## Scope

Based on static inspection of the five reviewed SAREnv Python files and the research discussions with Franz Kurfess. Proposed extensions are not existing functionality. The full repository, runtime behavior and real-world drone detection performance have not been validated by this review.
