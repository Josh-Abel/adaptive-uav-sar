# Simulation Assumptions (Phase 1)

**Purpose:** Test whether Bayesian belief updating improves single-UAV search under an incorrect initial probability map. This synthetic experiment precedes integration with SAREnv.

## 1. Environment

- A 100 x 100 grid of valid, traversable cells; no obstacles or terrain effects.
- Zero-based coordinates (x, y), with x increasing rightward and y downward.
- Ground truth P*(x,y): one predefined, normalized, three-component Gaussian mixture. Centers, covariance matrices and weights are configurable and held fixed within an experiment.
- One stationary target sampled from P* per trial. Its location is hidden from the UAV.
- The initial planning belief b_0 is normalized and may equal P* or a corrupted version.
- Partition into 5 x 5 nonoverlapping regions (25 regions of 20 x 20 cells). Region mass is the sum of its cell probabilities. Observations and updates operate at cell level.

## 2. Movement and sensing

- One UAV starts at the center of the map, using cell (50,50) by convention (configurable; the even-sized grid has four central cells).
- At mission start and after each completed sweep, select a region according to the search policy.
- Travel along a straight Euclidean segment to the top-left cell of that region. Then execute a deterministic row-wise lawnmower sweep, alternating horizontal direction between rows with unit-distance vertical transitions.
- The sensor is active during transit and sweeping. The footprint is one cell initially. During transit, sample the continuous line at integer coordinates along its dominant axis (x for shallow lines, y for steep or vertical lines), in travel order, including endpoints. Round the other coordinate upward (ceil); if outside the valid grid, round downward (floor). Coordinates follow the array convention above (y increases downward). This is a deterministic sampling approximation, not exhaustive intersected-cell coverage. Use the same rule for all strategies.
- Each distinct sampled cell visit is one detection opportunity, including initial occupancy. Remove consecutive duplicate samples. Do not count the same continuous occupancy twice at the transit/sweep boundary. Revisiting a cell after leaving it provides a new independent opportunity. For transit, associate each sampled observation with its corresponding continuous position on the segment, not the rounded cell center.
- If the target occupies the observed cell, detection succeeds with probability p_D = 0.8 per opportunity. There are no false positives. Detection probability is zero outside the footprint. Conditional on target location, detection trials are independent.
- Successful detection during any movement immediately ends the trial. Negative observations during transit and sweeps are both available to updating policies.
- Movement cost is actual Euclidean path length, in cell units, not the number of observed cells. Count each segment only once. Record detection at the observation position on the path; stop exactly at the budget boundary if no detection occurs. No observation beyond that boundary is allowed.

## 3. Budget and revisits

Let R be the number of regions and L_sweep the distance of one full lawnmower sweep within a region. For an h x w region, L_sweep = h*w - 1 cell units (excluding entry travel).

```text
B = beta * R * L_sweep
beta = 1.5 (configurable)
R = 25
L_sweep = 399
B = 14,962.5 cell units
```

The nominal budget corresponds to 37.5 full sweeps without transit; actual completed sweeps may be fewer because transit counts against B. A 20,000-cell-unit budget remains a configurable alternative. The default follows the later preference of 1.5 times the number of regions. There is no separate sweep limit or maximum visits per region. Stop on detection or budget exhaustion, even during transit or a sweep. A budget of 1.5 nominal coverages does not guarantee every region is visited.

## 4. Belief updating and replanning

For a negative observation at action a_t, update the entire belief map:

$$
b_{t+1}(x,y)=\frac{b_t(x,y)[1-p_D(x,y\mid a_t)]}{\sum_{u,v}b_t(u,v)[1-p_D(u,v\mid a_t)]}.
$$

- Normalize over the entire grid, never independently within each region.
- Use sequential Bayesian updating only: immediately update and normalize after every negative observation, during transit and sweeping. Record the current posterior at budget exhaustion. Batch updating is outside the initial implementation.
- Replan only after a completed sweep, even though belief updates occur after each observation. Do not interrupt a sweep to change regions, except on detection or budget exhaustion.
- Optional initial probability floor: allocate total epsilon (suggested 0.01) uniformly across valid zero-probability cells, rescaling positive cells to total 1-epsilon. If no zero cells exist, leave the map unchanged. Apply once at initialization, not every update; disabled by default. When testing the floor, use the same initial map for S2 and S3.

## 5. Search strategies

| Strategy | Initial belief | Updates? | Region selection |
|---|---|---|---|
| S1: Correct-prior reference | P* | Yes | Highest current region mass |
| S2: Fixed corrupted prior | C(P*) | No | Descending initial region mass; sweep each region once per cycle, then repeat the same order |
| S3: Adaptive corrupted prior | Same C(P*) as S2 | Yes | Highest current region mass |

All strategies share movement, sensing, budget and stopping rules. Break probability ties by fixed row-major region index. S1 and S3 may select the same region again immediately. S2 revisits only after completing its cycle. A repeat sweep starts at the top-left cell, with return transit counted and sensed normally.

Begin with spatial displacement only; use configurable displacement mode, direction, severity and seed. Normalize the corrupted map and reject invalid or zero-total-mass outputs. Other corruption families (incorrect confidence and relative weighting) are deferred, not discarded.

**Comparison interpretation:** Adaptive revisit scheduling is an intended benefit of Bayesian updating in S3. Compare S3 against S2 as complete search policies under matched conditions. An advantage supports the adaptive policy over this fixed-prior cycling baseline, not superiority over all possible search strategies. No additional baseline is required for the initial experiment. S1 is a correct-prior reference, not a guaranteed upper bound on performance.

## 6. Initial configuration

| Parameter | Default / status |
|---|---|
| Grid | 100 x 100 |
| Region partition | 5 x 5 |
| UAVs / targets | 1 / 1 |
| Start cell | (50,50), configurable |
| Mixture | 3 modes; exact centers, covariances and weights to specify |
| Footprint | 1 cell |
| Detection probability | 0.8 per distinct sampled cell visit |
| Sensor during transit | Enabled |
| Transit sampling | Dominant-axis sampling; ceil with floor fallback |
| Budget multiplier | 1.5 |
| Distance budget | 14,962.5; explicit override supported |
| Update mode | Sequential, after each negative observation |
| Replan | After each complete sweep |
| Max region visits | Unlimited within budget |
| Corruption | Spatial displacement; exact mode, severity and direction to specify |
| Probability floor | Disabled; epsilon = 0.01 when enabled |
| Random seeds / trial count | Configurable and logged; trial count to specify |

## 7. Evaluation and scope

- Use matched trials: same P*, sampled target, corrupted prior (S2/S3), start, detection model and budget. Pair detection randomness where possible, e.g. using trial/cell/visit-index keyed random draws rather than a shared global sequence consumed in different orders.
- Primary metric: proportion detected before or at budget exhaustion. Plot cumulative detection rate versus distance; report effort to detection with unsuccessful trials censored at budget. Record paths, region order, revisit counts, transit and sweep distances, and posterior snapshots for debugging.
- Main comparison: S3 vs S2; use S1 as the correct-prior reference. Report variation across trials and corruption conditions.
- Before running the first experiment, record exact mixture parameters, spatial displacement mode/severity/direction, seeds and trial count. These are experiment configuration choices rather than unresolved simulation rules.
- Out of scope initially: terrain-dependent sensing, obstacles, moving targets, multiple UAVs, RL, optimized routing and SAREnv terrain integration.

**Version note:** These defaults follow Game Plan 2 and the subsequent design decisions. The earlier proposal used a 4 x 4 partition, p_D = 0.65 and a 32-sweep budget; those are superseded for this synthetic experiment. Sequential updating and upward rounding with downward fallback follow the latest user decisions. Dominant-axis sampling, the coordinate convention, detection-event convention and tie-breaking rule are implementation recommendations.
