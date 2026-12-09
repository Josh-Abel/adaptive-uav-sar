# 01 - Project overview

[Documentation home](README.md) | [Next: Quickstart](02-quickstart.md)

## What problem are we studying?

Imagine a drone searching for a missing person. Before flying, it receives a probability map that says where the person is likely to be. That map might be wrong. The goal is to study how a search can recover from an inaccurate initial estimate by learning from unsuccessful observations.

The simulator is a controlled, synthetic experiment: one UAV, a stationary target, a two-dimensional grid and a finite travel budget. It does not currently train a machine learning model or control a real drone.

## The three maps

- **Ground truth distribution:** the experiment's actual distribution of possible target locations. One target is sampled from it.
- **Initial belief:** what the UAV is told about the target before searching. It may be correct, corrupted or uniform.
- **Current belief:** the UAV's operational probability map after eligible observations. Fixed strategies leave it unchanged.

A probability map contains nonnegative numbers that sum to one. A zero probability does not automatically mean the drone cannot fly there.

## How one search works

1. Generate a ground truth distribution and sample a hidden target.
2. Corrupt the distribution to simulate incorrect information.
3. Divide the grid into rectangular regions and place the UAV at its starting cell.
4. Choose a region using the search policy.
5. Fly to the region and sweep it in a back-and-forth lawnmower pattern.
6. At each enabled observation, try to detect the target. If it is not detected, adaptive policies update their belief immediately.
7. After a completed sweep, choose another region. Repeat until detection or another termination condition.
8. Record results and optionally visualize the search.

The feedback from sensing to belief to the next decision makes this a **closed-loop** search for the adaptive strategies. The fixed policy is the comparison baseline.

```mermaid
flowchart LR
    T[Ground truth] --> C[Corrupted prior]
    T --> H[Hidden target]
    C --> B[Belief]
    B --> P[Select region]
    P --> M[Fly and sweep]
    H --> O[Sensor]
    M --> O
    O -->|Miss: adaptive policy| B
    O -->|Hit or termination| R[Results]
```

## What is compared?

S2 uses an incorrect map without updating it. S3 starts from the same incorrect map and updates it after misses. S1 uses the correct distribution as a reference; S4 starts uniformly. S5 and S7 investigate whether adding probability support helps adaptive and fixed search respectively. All six share the same target and matched environment within a trial.

The main measurements are detection success, distance to detection, coverage and how the belief evolves. A single trial illustrates behavior; many matched trials are needed to estimate comparative performance.

## Where to start in the code

`run_simulation.py` prepares the experiment. `simulation/simulator.py` runs it. `search_strategies/` decides where to go. `simulation/` handles physical movement and sensor attempts. `belief_map_updating/belief_integration.py` connects sensing to the belief implementation in `simulation/detection_model.py`. `plots/plot_simulation.py` reads finished results.

See [architecture](03-architecture.md) for the complete connections.
