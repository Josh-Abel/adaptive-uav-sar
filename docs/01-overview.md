# 01 - Project overview

[Documentation home](README.md) | [Next: Quickstart](02-quickstart.md)

## What are we trying to learn?

A drone searching for a missing person often begins with incomplete information. A probability map tells it which locations seem most promising. If that map is inaccurate, the drone may spend its limited flight budget searching the wrong areas.

How should a UAV divide a limited flight budget between searching new regions and revisiting earlier ones when the initial probability map is wrong and the sensor can miss the target? A missed cell with zero initial probability keeps zero weight under our Bayesian update. A UAV can still find someone there while crossing the cell or sweeping the region. We measure target observation and detection separately from belief change. See [Phase 1 controls](17-phase1-controls.md). We use a synthetic environment so we can control the map error, the target location and the sensor accuracy, and compare different strategies fairly.

## The whole setup

Think of a grid of 100 by 100 cells, split into 25 rectangular search regions (5 by 5). A stationary person occupies one cell. The drone begins at the center by default. It has a travel budget, measured in cell units, and a sensor that may miss the person even when it observes the correct cell.

Three maps have different jobs:

| Map | What it represents |
|---|---|
| Ground truth | The reference distribution from which a target can be sampled. It is known to the experiment, not directly revealed to all policies. |
| Initial belief | What the drone is told before it searches. This can be the correct distribution, a corrupted map or a uniform map. |
| Current belief | The operational distribution after eligible Bayesian updates. Fixed policies keep this unchanged. |

The actual target is one coordinate, not the ground truth distribution. The experiment can sample it from the distribution or explicitly specify it. A valid cell with zero belief can still contain the target. Physical obstacles are represented by a separate mask.

## Follow one episode

```mermaid
flowchart TD
    A[Prepare reusable maps and masks] --> B[Choose target and strategy]
    B --> C[Initialize episode state]
    C --> D[Select region]
    D --> E[Travel to entry]
    E --> F[Sweep and sense]
    F --> G{Terminate?}
    G -->|No, sweep complete| D
    G -->|Yes| H[Collect result]
    H --> I[Optional exports or plots]
```

1. Prepare the truth, corrupted prior, uniform prior and environment masks.
2. Place the hidden target and create a fresh state for each strategy.
3. Select the next accessible region using the policy. Move toward its sweep entry.
4. Search the region in a back-and-forth lawnmower pattern. Sense during sweeps and, by default, transit.
5. After a miss, adaptive policies reduce the observed cell's probability and renormalize implicitly. At the next sweep boundary the policy can choose a different region or revisit one.
6. Stop on detection, exhausted budget or an explicit abnormal termination. Keep the actual movements, sensor attempts, region visits and requested belief diagnostics.

The feedback from observations to belief to the next region decision is the adaptive closed loop. The policy never receives the hidden target coordinate.

## What makes this an experiment?

A **trial** compares several strategies under shared inputs, including the same target and sensor seed. An **episode** is one strategy's independent execution. The simulator creates fresh state and a fresh policy for each episode. A prepared scenario can be reused across many trials with different targets and seeds, avoiding repeated corruption and mask preparation.

S2 versus S3 is the central comparison: fixed versus adaptive search under the same incorrect prior. S1 supplies a correct-prior reference; S4 begins uniformly. S5 and S7 test whether restoring support to zero-probability cells helps. S6 covers regions in a geometric order, without using a probability map for decisions.

## What can we measure?

Detection success and distance to detection are the basic outcomes. We also measure how much of the valid search area was observed, which regions were selected, whether the drone physically entered the target region, whether the sensor observed the target cell, and how the target region's belief and rank changed. These help distinguish where a search failed. An unsuccessful episode is not silently treated as a successful detection at the budget limit.

For detailed debugging, keep complete probability snapshots and generate plots. For larger studies, turn off full snapshots and keep compact checkpoints and region histories. The same simulator supports both workflows.

## Where the code lives

`scenario_preparation.py` prepares reusable inputs. `run_simulation.py` chooses the target and configures the strategies. `simulation/simulator.py` executes each episode. `search_strategies/` selects regions. `simulation/` handles state, movement, sensing and posterior calculations. `experiment_exports.py` writes compact histories. `plots/plot_simulation.py` visualizes completed results.

The [architecture guide](03-architecture.md) connects these pieces. The `experiments/` package now prepares the full research protocol: seven corruption maps, deterministic scenario-specific targets, matched coordinates, requested comparisons and verified physical episode identities. Read [experiment preparation](12-experiment-preparation.md) and [experiment manifest](13-experiment-manifest.md) for this layer.

At Step 6.9, 45 distinct physical targets are matched against all seven maps. The plan preserves 22,380 analysis requests while requiring 6,654 physical executions. A request is a research condition; an episode is a simulation. Reused outcomes are shared observations, not new independent repetitions.

The full pilot has completed and passed its final audit. Batch execution, safe resumption, parallel workers and deterministic analysis exports are implemented. The aggregate physical detection rate is 6,492 / 6,654 (97.57%); this is a descriptive workload statistic, not a matched strategy comparison. Read [batch execution](14-batch-execution.md) and [batch results and audit](15-batch-results-and-audit.md). The current simulator does not train a machine learning model, fly a real UAV or coordinate multiple UAVs.

## Historical Game Plan 2 Phase 6 results

The controlled experiment and analysis are complete: 30 sensor seeds, 66,540 physical episodes, 223,800 reconstructed requests, and no infrastructure errors. The physical workload detection rate was 93.75%; use matched scientific populations rather than this workload rate to compare policies.

On Group B at E0, fixed ranked S2 detected 94.59% of outcomes versus 85.33% for adaptive greedy S3. Adaptive search can still perform well when regional guidance is useful. Flooring helps restore search capability in entirely unsupported regions. Belief improvement alone does not guarantee physical recovery; sensor misses also make repeated observation opportunities important. These findings are conditional on one synthetic reference map and selected targets. Read [statistical analysis](16-statistical-analysis.md) and [experimental findings](../SAR-research-gameplans/GamePlan2/experimental_findings.md). No RL/HRL policy has been implemented.

## What determines whether a revisit helps?

A second attempt at one cell adds 16 percentage points to that cell’s detection probability when the sensor succeeds 80% of the time. A first attempt elsewhere adds 80 points for that other cell. The mission-level value depends on how much target probability each cell carries and what it costs to reach it. Compare the [exact results by map](../SAR-research-gameplans/GamePlan3/phase2_experimental_findings.md) and the [evaluation assumptions](18-exact-evaluation.md).
