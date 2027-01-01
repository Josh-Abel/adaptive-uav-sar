# When should a search UAV revisit a region?

Josh Abel  |  M.Sc. in Machine Learning and Data Science, Reichman University

Research with Prof. Franz Kurfess  |  Game Plan 3, Phase 2  |  1 January 2027

> On six corrupted maps, requiring a full sweep cycle raised the chance of finding the target by the deadline from 84.41% to 96.43% on the selected coordinates. Both strategies updated their beliefs after misses.

## What the comparison isolates

A search UAV can return to a promising region after a missed detection or spend the same distance reaching someone it has never had a chance to detect. When the initial map puts too much probability in the wrong place, repeated sweeps can use up the budget before the UAV reaches the target.

Phase 1 separated the effect of Bayesian updating from the rules governing repeat sweeps. Phase 2 asks whether its conclusions survive averaging over all possible independent sensor outcomes. We hold the routes’ decision rules, maps and target locations fixed.

## The answer depends on who is being searched for

| Target population | C0 | Mean of C1 to C6 |
|---|---:|---:|
| 45 selected cells, equal weight | -7.66 | -12.01 |
| Same 45 cells, conditional reference weights | +2.39 | -3.06 |
| All 10,000 cells, reference weights | +3.43 | -4.20 |

*Detection difference in percentage points (pp), unrestricted S3 minus full-cycle C-B. Positive values favor S3. C0 is the reference map. Each corrupted map receives equal weight.*

The first row is the primary comparison. The other rows are exploratory. Reweighting the same 45 cells reverses the result on C0. Those cells carry only 2.10% of the reference distribution. They deliberately include difficult cases and cannot tell us how common those cases are in real missions.

## Main implication

Across the full grid, unrestricted search improved detection on four corrupted maps. Large losses on the other two outweighed those gains. The next question is which errors make early revisits costly enough to justify protecting first observations. These seven maps all come from one synthetic landscape.

## How exact evaluation works

### One continuing history

One UAV starts at the center of an unobstructed 100 by 100 grid. It chooses among 25 equal regions after each completed sweep. Travel and sweeping share a budget of 20,000 distance units. Both permit detection. The target is stationary, there are no false positives and the prior has no added probability floor.

A hit ends the flight. Every observation before that hit must therefore have been a miss. We simulate the route on which every observation misses, keeping the usual Bayesian update after eligible misses. The UAV still assumes an 80% chance of detection at the target. It cannot inspect the true location.

For a deterministic policy, an ordinary flight with the same inputs follows this route until detection or exhaustion. The route can adapt to negative evidence throughout. One such route per policy and map suffices to evaluate every candidate target location.

### What each observation contributes

For a given cell, K counts its observations through budget B. Let d(j) be the distance from launch at observation j. With independent detection probability p = 0.8, a first hit at j requires j - 1 misses followed by a hit.

> Detection probability = 1 - (1 - p)^K. Expected penalized distance = the sum of p(1 - p)^(j - 1) × d(j) for j from 1 to K, plus B × (1 - p)^K.

| Outcome for one example cell | Probability | Distance | Contribution |
|---|---:|---:|---:|
| First hit | 0.800 | 2,000 | 1,600 |
| Second attempt succeeds | 0.160 | 7,000 | 1,120 |
| Third attempt succeeds | 0.032 | 12,000 | 384 |
| All miss | 0.008 | 20,000 | 160 |
| Total | 1.000 | | 3,264 |

The target is found with probability 99.2%. An unseen cell has zero detection probability and costs the full budget. A hit at the budget counts as success but saves no distance. Normalized area under the cumulative detection curve equals one minus expected penalized distance divided by B.

### Scope of the calculation

We evaluated six policies on seven maps, giving 42 routes, 1,890 selected conditions and 420,000 full-grid cell scores. Exactness concerns sensor randomness conditional on these inputs. Moving targets, correlated misses or other informative observations would require a new argument and validation.

## How we checked the calculation

### Does the route reproduce ordinary flights?

The checks began with S2, S6, S3 and C-B. After these passed, we extended route checks and historical replay to C-A and C-C. We kept the simulator’s original sensing, movement and policy code as the reference for ordinary flights.

| Check | Evidence | Result |
|---|---|---|
| Flight prefixes | 274 comparisons through hit or exhaustion | All matched |
| Hidden target and seed | 42 map-policy combinations | No unexpected differences |
| Historical replay | 56,700 outcomes and 189,000 checkpoints | Zero distance error |
| Independent sampling | 1,260 schedules and 13,860 metric checks | All passed |
| Ordinary simulator | 1,600 fresh flights in eight cases | All reconstructed |

Discrete events had to agree exactly. Absolute tolerances were 1e-8 distance units and 1e-12 for regional probabilities. Historical records verify outcomes and available checkpoints. Only the prefix tests compare detailed flight histories. The placeholder checks sample target locations and cannot rule out every possible leak.

### Two checks using fresh samples

We generated one million Philox sensor streams and reused their first-hit histogram across schedules. The 99% Dvoretzky-Kiefer-Wolfowitz bound on cumulative probability error was 0.001628. A shared histogram makes this one simultaneous check across attempt counts. The largest detection difference was 0.0331 pp against 0.1628 allowed. The largest penalized distance difference was 6.61 units against 32.55 allowed.

Separately, eight preselected cases from C0, C1 and C2 each received 200 fresh simulator seeds. Cases included transit, late observations and no observation. Every hit index and stopping distance matched the seeded reconstruction. With a separate 99% bound adjusted across eight cases, all 16 aggregate comparisons passed. Maximum discrepancies were 2.50 pp and 635.58 units against limits of 13.58 pp and 2,716.20 units.

> The small simulator samples check integration. The million-stream calculation provides the tighter numerical check. Neither bound measures uncertainty across landscapes.

### Independent reconciliation

After saving the independent tables, we compared them with the supplementary review. S2 detection (96.75%), S3 detection (84.41%), their S3 minus S2 gap (-12.34 pp) and the distance difference (+1,431.86) all agreed to the reported precision.

## How did exact scoring change the results?

### Primary comparison on 270 map-coordinate pairs

We crossed 45 fixed coordinates with six corrupted maps. Each pair gets equal weight. The sampled column uses the original 30 shared sensor streams per pair. The other columns use exact expectations. Observed means the target cell receives at least one opportunity. Distance charges the full budget for failure.

| Policy | Rule | Sampled | Exact | Observed | Distance |
|---|---|---:|---:|---:|---:|
| S2 | Fixed launch order | 94.56% | 96.75% | 100% | 4,735.51 |
| C-A | Frozen, cycles | 94.27% | 96.29% | 100% | 4,724.19 |
| C-B | Updated, cycles | 94.33% | 96.43% | 100% | 4,711.38 |
| S3 | Updated, unrestricted | 84.59% | 84.41% | 85.93% | 6,167.37 |
| C-C | Frozen, unrestricted | 17.36% | 17.33% | 17.41% | 16,577.55 |
| S6 | Coverage baseline | 93.56% | 96.16% | 100% | 6,455.89 |

Phase 1 ran 47,250 flights across five policies including C0. S6 comes from the earlier controlled archive. The sampled S3 minus C-B difference was -9.74 pp. The exact result is -12.01 pp. C-B gained 2.09 pp relative to its sampled estimate while S3 fell 0.18 pp. Shared seeds make the sampled outcomes dependent. The historical seed-block intervals remain relevant to the sampled estimates.

### Why the original S2 versus S3 comparison was ambiguous

S2 repeats the launch ranking. C-A rescores the frozen map at each decision while requiring one completed sweep per accessible region before a repeat. Switching from S2 to C-A changed detection by -0.459 pp. Switching from C-A to updated C-B added 0.130 pp. Allowing immediate repeats under S3 then cost 12.014 pp. The three differences sum to the S3 minus S2 gap before rounding.

Under unrestricted selection, updating added 67.078 pp relative to C-C. Frozen scores can keep returning the UAV to the same region. The difference between the two updating effects was 66.948 pp. This large interaction partly reflects the poor frozen unrestricted control. It cannot be interpreted as a general gain from Bayesian updating.

> For the scheduling question, compare S3 with C-B. Both use the same updated ranking. Eligibility for repeat sweeps is the experimental difference.

## Why more attempts can find fewer targets

S3 averaged 4.26 opportunities per selected pair on its all-miss route, compared with 2.40 for C-B. But S3 gave 38 pairs no opportunity. At p = 0.8, the first chance adds 80 pp for that cell, the second adds 16 pp and the third adds 3.2 pp. A higher mean count can conceal a costly loss of first observations.

| S3 relative to C-B | Pairs | Detection (pp) | Distance |
|---|---:|---:|---:|
| No observation under S3 | 38 | -13.360 | +1,551.48 |
| Fewer positive opportunities | 22 | -1.068 | +651.75 |
| Same positive count | 12 | 0.000 | +196.04 |
| More opportunities | 198 | +2.414 | -943.28 |
| Total | 270 | -12.014 | +1,455.98 |

*Each contribution uses all 270 pairs as the denominator. A positive distance difference means S3 costs more. Equal counts can give different distances because observations occur at different times.*

### The lead changes during the mission

![Selected detection gap over distance](phase2_figures/gap.png)

*Exact cumulative detection difference on equally weighted selected targets. The curve updates at actual observation distances. A positive gap means S3 has found more targets by that point.*

At 5,000 units S3 reached 66.71% detection and C-B reached 62.00%. The lead changed seven times after the first strict lead. C-B took the final lead at 6,621.68 units and its advantage peaked at 15.65 pp near 12,936 units. Tied values within 1e-12 probability do not count as reversals.

The crossover describes these two fixed curves. It does not identify an optimal time to switch strategies. A switch would change the UAV’s location, belief and remaining route.

## Which map errors made revisits costly?

### Exploratory full-grid evaluation

We scored every cell using its probability under C0, even when the planner received a corrupted map. We also normalized C0 weights over the same 45 coordinates to isolate the effect of changing weights alone. The remaining difference to the full grid reflects adding other locations. The reference distribution is a modeling assumption.

![Full-grid detection gap and unseen reference mass by map](phase2_figures/maps.png)

*Bars show S3 minus C-B detection in pp. The right column gives the percentage of C0 probability mass receiving no S3 observation. C1 and C2 shift the map, C3 and C4 change concentration, and C5 and C6 reweight regions.*

### Two large losses dominate the mean

On C2, S3 left 21.41% of reference mass unseen, including 19.00 percentage points in regions assigned zero prior mass. On C6, all 21.52% unseen mass lay in one zero-prior region, region 6 using zero-based numbering. A zero stays zero under the update, although a UAV can still observe such a cell in transit. On C4, S3 missed 67.39% of cells but only 2.80% of reference mass. Area alone poorly describes the stakes.

Across the six corrupted maps, cells unseen by S3 contributed -6.938 pp relative to C-B. Cells observed by S3 contributed +2.737 pp, giving -4.201 pp overall. This decomposition credits C-B only for its probability of detection on each cell. Raw unseen mass would overstate the loss.

### A different answer for distance

S3 reached 88.28% weighted detection by 10,000 units against 80.83% for C-B. It finished at 91.85% against 96.05%, yet its expected penalized distance was shorter (4,040.06 versus 4,214.95). Earlier successes can offset more failures in this average. A deadline and a distance objective can therefore favor different planners.

## What the evidence supports

### Recovery when the map is wrong

Under full-grid reference weights, the S3 advantage on C0 (+3.426 pp) became a disadvantage on average across corrupted maps (-4.201 pp). The change was -7.627 pp. With the selected targets weighted equally, the corresponding change was -4.356 pp. These are paired changes in the scheduling contrast. Neither measures the accuracy of a recovered probability map.

We can explain how a policy finds a target that the initial map discounts. A full cycle can force an observation even when misses elsewhere never restore the target’s probability. Conversely, a belief update can improve a target’s ranking without getting the UAV there in time. Future comparisons should keep observation, detection and belief recovery separate.

### What remains uncertain

The six corruptions share one landscape and the selected coordinates were chosen deliberately. Treating cells, seeds or map variants as independent landscapes would overstate the evidence. The study gives no general error threshold, field performance estimate or proof that full cycles are optimal. S2 slightly exceeded C-B on primary detection. C-B is valuable as a matched control.

### Phase 3 recommendation

Compare the closest work on imperfect detection, incorrect priors and revisit scheduling. For each study, record what the planner knows, whether targets can start outside prior support, how travel is charged, how repeat visits are controlled and which target distribution determines the score. Identify the strongest conventional alternatives before considering a learned policy.

For subsequent independent landscapes, specify the reference-weighted deadline metric and the paired change from correct to corrupted guidance before evaluation. Retain difficult low-support locations as a separate stress test. Estimate variability across landscapes. If an apparent advantage disappears on held-out landscapes or under a strong conventional comparator, narrow the claim accordingly.

### Evidence record

Game Plan 3, Steps 2.4 to 2.6. The Mac regression passed 1,027 tests. All 15 controlled and nine exploratory CSVs reproduced byte for byte in the workspace. The repository guide lists the archives, calculations and tolerances. The supplementary review from 21 December 2026 supplied reconciliation values only.

Josh Abel  |  github.com/Josh-Abel/adaptive-uav-sar

[Technical guide](../../docs/18-exact-evaluation.md) | [Reproduction](../../scripts/game_plan_3/README.md) | [Phase 1](phase1_experimental_findings.md) | [Validation record](implementation_progress.md)
