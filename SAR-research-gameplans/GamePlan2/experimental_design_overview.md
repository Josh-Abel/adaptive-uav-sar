# Experimental design: Can a UAV recover from a misleading search map?

**Research with Prof. Franz Kurfess | Game Plan 2, Phase 6**  
**Design approved:** December 10, 2026  
**Status at this checkpoint:** Experimental design complete; implementation and experiments pending.

This guide is intended for someone joining the project for the first time. It explains the motivation for the experiments, the search strategies being compared and how we plan to interpret the results. For exact implementation requirements, mathematical definitions and output schemas, see [experimental_design.md](experimental_design.md).

## 1. What are we trying to find out?

Imagine that a person goes missing in a wilderness area. A search team has a map showing where the person is most likely to be, and sends a drone to investigate. The map might be reasonably accurate, but it could also emphasize the wrong area or completely exclude the person's actual location.

A drone following that map could spend much of its available flight distance searching places where the person is not present. But every unsuccessful search provides some information. If the drone searches an area and does not detect anyone, it can lower its belief that the person is there and reconsider where to search next.

Our central research question is whether **sequential Bayesian belief updating improves search performance when the initial probability map is wrong**. We also want to understand when updating fails, particularly when the initial map assigns zero probability to the person's true location, and whether restoring a small amount of probability to excluded locations can help.

We begin with a controlled simulation involving one UAV and one stationary target. This makes it easier to understand the behavior of the search policies before introducing terrain, multiple drones or reinforcement learning.

## 2. How the simulation works

The search area is represented by a grid of 100 by 100 cells, divided into 25 regions. Each region contains 20 by 20 cells. The UAV starts in the center of the map and has a limited distance budget.

There are four separate pieces of information that are important to distinguish:

| Term | Meaning |
|---|---|
| Reference map | The underlying probability distribution used to represent where the missing person could be. |
| True target location | The particular cell containing the person in a given simulation. |
| Corrupted map | An intentionally altered version of the reference map, representing inaccurate initial information. |
| Current belief | The UAV's operational probability map, which may change as observations arrive. |

The target location is hidden from every search policy. Even a policy that receives the correct reference distribution does not know exactly where the person is.

At the beginning of a search, the policy chooses a region. The drone travels there and follows a lawnmower pattern, moving back and forth across successive rows. It also attempts detection while traveling between regions. At each observation of the actual target cell, it has an 80% chance of detecting the person. Observations elsewhere cannot produce a false positive.

Adaptive policies revise their beliefs immediately after each unsuccessful observation, but choose a new region only after finishing the current sweep. They may return to a previously searched region if it still has enough probability mass. The search stops when the target is detected, the travel budget is exhausted or another explicit termination condition occurs.

```mermaid
flowchart TD
    A[Prepare map and hidden target] --> B[Choose a search region]
    B --> C[Travel to region and sweep]
    C --> D[Observe and update belief if enabled]
    D --> E{Search finished?}
    E -->|No, sweep completed| B
    E -->|Yes| F[Record outcome and search history]
```

### Why update after an unsuccessful observation?

A missed detection does not prove that the person is absent. With an imperfect sensor, the drone could have flown over the correct cell without noticing the person. Bayesian updating accounts for that uncertainty: it reduces the probability of the observed cell according to the sensor's detection probability and renormalizes the distribution. Other cells become relatively more plausible.

There is an important limitation. If a cell starts with exactly zero probability, multiplying that probability by an observation likelihood will always leave it at zero. A UAV may still physically visit and detect a target there, but Bayesian updating alone cannot restore the missing belief. This is one of the main problems our experiments investigate.

## 3. The seven search strategies

To understand whether adaptation is useful, we need comparison policies that use the same environment, sensor and movement rules but differ in how they choose where to search.

| ID | Strategy | How it searches |
|---|---|---|
| S1 | Correct prior, adaptive | Starts with the reference map and updates it after unsuccessful observations. |
| S2 | Corrupted prior, fixed | Ranks regions using the initial corrupted map and repeatedly follows that order. |
| S3 | Corrupted prior, adaptive | Updates the corrupted map and chooses the region with the highest current probability mass after each sweep. |
| S4 | Uniform prior, adaptive | Starts with equal probability per valid cell and learns from observations. |
| S5 | Corrupted prior, adaptive with support correction | Works like S3, but first restores some probability to excluded cells. |
| S6 | Conventional coverage | Follows a predetermined back-and-forth order of regions without using a probability map to choose them. |
| S7 | Corrupted prior, fixed with support correction | Works like S2, but ranks regions using a support-corrected initial map. |

The most important comparison is S3 against S2. Both start with the same wrong map, but S3 can adapt as it searches, while S2 follows its original ranking. Their difference measures the benefit of the complete adaptive policy relative to fixed ranked cycling, including differences in revisit behavior.

S1 provides a reference for searching with accurate initial information. It is not guaranteed to produce the best possible route. S4 helps establish whether misleading information can be worse than starting without a spatial preference. S6 provides a conventional coverage baseline, while S5 and S7 help separate the benefit of restoring missing support from the benefit of updating the belief during search.

At the approved design checkpoint, S6 is the only one of these seven strategies that has not yet been implemented.

## 4. How we create incorrect maps (Step 6.1)

We use one synthetic reference map with two Gaussian-shaped hotspots. These represent two areas where the person is relatively likely to be. The existing generator truncates very small values to zero, so a valid cell can have zero probability without being an obstacle or an invalid location.

We then create three kinds of errors that represent different ways an initial search map might be misleading.

### Spatial displacement

The probability hotspots are shifted away from their original locations. This represents a map that identifies the wrong geographic area. We use wrap mode, so mass crossing one boundary reappears on the opposite side. This is a synthetic experimental convention that avoids losing mass through cropping, not a claim about real terrain.

### Incorrect confidence

The hotspots remain based on the original map, but we make the distribution more concentrated. This represents excessive confidence in the most likely locations. The UAV may spend too much effort searching a small set of regions. We test overconfidence only in this initial study; underconfidence can be explored later.

### Incorrect relative weighting

We redistribute probability between the two highest-probability search regions. One region is made more important at the expense of the other. At the strongest setting, a previously important region can lose all of its probability mass.

### The seven map configurations

| ID | Map | Alpha | Mode / settings |
|---|---|---:|---|
| C0 | Uncorrupted reference | 0 | Identity |
| C1 | Smaller spatial displacement | 0.10 | Wrap |
| C2 | Larger spatial displacement | 0.50 | Wrap |
| C3 | Moderate overconfidence | 0.25 | Power scaling |
| C4 | Strong overconfidence | 0.75 | Power scaling |
| C5 | Partial relative reweighting | 0.50 | Max-TV, two regions |
| C6 | Complete relative reweighting | 1.00 | Max-TV, two regions |

We use corruption seed 43 and the same 5 by 5 partition for relative weighting and search. Alpha controls each corruption method differently. An alpha of 0.5 for displacement is not equivalent to an alpha of 0.5 for reweighting. Even displacement direction can differ between alpha settings. We therefore measure the actual differences between the resulting maps instead of relying on alpha alone.

## 5. Where we place the missing person (Step 6.2)

Initially, we deliberately select target locations rather than randomly drawing them from the reference map. This lets us examine specific situations that might expose weaknesses in a search strategy.

Because the policies choose entire regions, the probability of the target's region matters as well as the probability of its individual cell. We classify regions separately for each map: the highest 20% of positive-mass reachable regions are high probability, and the lowest 20% are low probability (group sizes rounded up). Other positive regions are medium, and regions with exactly zero mass form a separate category.

| ID | Situation | What it lets us investigate |
|---|---|---|
| T1 | High-probability region in both maps; positive corrupted cell probability | Whether useful guidance leads to efficient detection. |
| T2 | High reference probability region loses at least half its mass, but the target cell retains positive corrupted probability | Whether adaptation can recover from misleading guidance. |
| T3a | High reference probability region becomes entirely unsupported | Whether a policy reaches a region that the prior considers impossible. |
| T3b | High reference probability region retains some mass, but the actual target cell has zero corrupted probability | Whether regional coverage compensates for a wrong cell-level belief. |
| T4 | Low positive probability region in both maps; positive corrupted cell probability | How policies handle inherently unlikely targets. |
| T5 | Low reference probability region becomes high probability and at least doubles its mass; positive corrupted cell probability | What happens when corruption accidentally provides helpful guidance. |

All targets must be valid, reachable and have positive probability in the reference map. They cannot occupy the UAV's starting cell. We choose locations before applying support correction so that adding support does not change which problem we are testing.

For each available map and scenario combination, we aim to select up to three distinct targets: one relatively near the start, one at a middle distance and one farther away. We use approximately the 10th, 50th and 90th percentiles of candidate distance and prefer different regions where possible. This procedure is deterministic; the exact tie-breaking algorithm will be documented during implementation.

Some scenarios will not exist for certain maps. For example, an unchanged map cannot newly eliminate reference support. We record unavailable scenarios rather than forcing a location to fit. A target may also qualify for more than one scenario; we retain those labels without running duplicate episodes unnecessarily.

## 6. Restoring missing probability (Step 6.3)

One possible way to address a zero-probability prior is to reserve a small fraction of the probability mass for valid cells that were previously excluded. We call this fraction epsilon, or the probability floor mass.

For example, suppose there are 7,000 zero-probability cells and a completely unsupported region contains 400 of them. With epsilon set to 5%, we divide that 5% equally among all 7,000 cells. The unsupported region receives about 0.286% of the total probability mass. The original positive cells collectively retain the remaining 95%, with their relative probabilities unchanged.

This example illustrates why even a seemingly generous correction may not be enough to make an excluded region attractive to a greedy search policy. The restored probability is distributed across the entire zero-support set.

We test four settings: 0%, 1%, 5% and 10%. Only S5 and S7 use nonzero flooring. At zero, they are equivalent to S3 and S2 respectively, subject to verification. The floor is applied once before the mission, and it has no effect if there are no valid zero-probability cells. We do not introduce any additional probability cutoff in this phase.

| Target scenario | Epsilon values |
|---|---|
| T1, T3a, T3b | 0%, 1%, 5%, 10% |
| T2, T4, T5 | 0%, 1% |

We are interested in two possible effects. Restoring support may improve the chance of reaching an excluded target, but diverting probability from already useful locations may also make correctly guided searches less efficient. We do not assume that more epsilon always produces better results.

## 7. How we organize the experiments (Step 6.4)

The study has three complementary experimental groups.

**Experiment A: Scenario-based performance.** We select targets separately for each corrupted map and compare the strategies under those particular conditions. This helps identify the kinds of mistakes each policy handles well or poorly.

**Experiment B: Matched corruption comparison.** We take the union of all unique target coordinates from Experiment A and evaluate them across all seven maps. Keeping the physical target fixed makes it easier to distinguish the effect of changing the map from the effect of changing the target's location. We recalculate scenario labels for each map rather than assuming a target always belongs to the same category.

**Experiment C: Probability support sensitivity.** We keep the corrupted map and target fixed while changing epsilon according to the scenario settings. This isolates the effect of support correction. Some of these runs are also part of Experiment A or B, so identical episodes can be reused after verifying equivalence.

### Common settings

| Setting | Value |
|---|---|
| Environment | 100 by 100 grid; all cells valid and traversable |
| Reference distribution | Existing two-hotspot truncated Gaussian mixture |
| Search regions | 25 regions, 400 cells each |
| Start position | (50, 50), zero-based row and column |
| Search budget | 20,000 cell-distance units, including transit |
| Sensor | Single cell, detection probability 0.8, no false positives |
| Transit sensing and adaptive updating | Enabled |
| Sweep pattern | Lawnmower |
| Revisits | No overall cap; individual policy restrictions apply |
| Obstacles and probability cutoff | Disabled |

### Why repeat a search with the same target?

The sensor is imperfect. Even if the drone observes the correct cell, it can miss the person. With independent detection attempts and an 80% detection probability, two observations of the target cell give a 96% cumulative chance of detection, and three give 99.2%, provided those observations can be made.

We therefore repeat each experimental condition with different sensor seeds. The pilot uses three repetitions (seeds 1000-1002); the controlled suite uses 30 (1000-1029), and selected conditions may later be extended to 100 total (1000-1099).

All strategies in a matched comparison use the same target, map settings and sensor seeds. Our current sensor draws random numbers only at the true target cell, so a shared seed couples successive detection opportunities by visit number, even if the strategies take different routes.

This design measures variation due to sensing at the selected targets. It does not establish how the policies perform over a randomly sampled population of missing-person locations.

## 8. How we measure success (Step 6.5)

The central question is whether a search policy finds the missing person within its available flight distance, and how quickly it does so.

### Finding the target

Our two primary performance measures are success rate and cumulative detection rate.

Success rate is the fraction of episodes in which the target is detected within the budget. Cumulative detection rate shows the fraction detected by each distance along the way. For example, a policy that finds 24 out of 30 targets by 10,000 distance units has a cumulative detection rate of 80% at that distance. This is an illustrative example, not an experimental result.

The cumulative detection curve allows us to distinguish two policies that achieve the same eventual success rate but take different amounts of effort to find their targets. Unsuccessful episodes remain in the denominator.

We also report mean and median distance to detection for successful episodes. Since these statistics ignore failures, we accompany them with a budget-penalized mean distance: a failed episode is assigned the full search budget for this summary only. Its actual traveled distance is still recorded separately. The normalized area under the cumulative detection curve provides an equivalent combined measure of success and efficiency, with higher values representing better performance.

### Understanding why a policy succeeds or fails

A search can fail for several different reasons. Knowing which one occurred is often more informative than the success rate alone.

| Outcome | Interpretation |
|---|---|
| Success | The sensor detects the person. |
| Region coverage failure | The drone never physically enters the target's region. |
| Cell coverage failure | The drone enters that region but never observes the target cell. |
| Sensor failure | The drone observes the target cell but fails to detect the person. |
| Abnormal termination | The episode stops due to a routing failure, impossible observation or lack of progress; reported separately from ordinary failures. |

Selecting a region, entering it and observing the target cell are separate milestones. A drone can also enter a region or detect the target while traveling toward a different region. We record the first distance at which each milestone occurs and how often the target cell is observed. An event that never occurs is recorded as missing, not as a distance of zero.

We also examine how much of the map is covered, how often regions are revisited, how many sweeps are completed and how the travel budget is divided between transit and sweeping.

### Following the recovery of the belief

At the beginning of each episode, after each completed sweep and at termination, we record the probability of the target cell, the total probability of its region and the region's probability rank. A rank of 1 means no other region has greater probability; tied regions share the same minimum rank. We may also record the entropy of the current belief, a measure of its uncertainty.

These measurements help explain whether an adaptive policy gradually increases the priority of a neglected region. They are calculated for analysis only; the search policy never receives the hidden target location. S6 does not use a probability map for its choices, so any internal placeholder belief used by that strategy must be distinguished from an operational belief.

### Measuring how wrong the initial maps are

Different types of corruption may produce very different search problems, even at the same alpha. We characterize the actual maps before applying the floor using the following measures:

| Measure | What it tells us |
|---|---|
| Total variation distance (TV) | How much probability mass has been redistributed between the two maps. |
| Jensen-Shannon divergence | How different the probability distributions are, including when they contain zeros. |
| Entropy and entropy change | Whether the map has become more concentrated or more diffuse. |
| Zero-support cell count | How many valid cells the map assigns zero probability. |
| Lost ground-truth support | How much probability the reference map assigns to locations excluded by the corrupted map. |
| Regional rank correlation | How much the relative priority of regions has changed (Spearman correlation). |
| Cell and region probability ratios | How the corrupted map changes the probability of the actual target and its region. |

A large map-level difference does not necessarily imply that a particular target becomes harder to find. The location of that target relative to the changed hotspots also matters. This is why we record both map-wide and target-specific measures.

### Comparing strategies fairly

For individual conditions, we report success rates with 95% Wilson confidence intervals. With only 30 repetitions, even a perfect observed success rate has uncertainty. We use matched comparisons and paired bootstrap confidence intervals to estimate differences in success and budget-penalized distance. Reused episodes and shared seeds must be accounted for, and the exact aggregation and resampling procedure will be fixed before analysis.

| Comparison | Question |
|---|---|
| S3 vs S2 | Does adapting to negative observations improve on fixed ranked search? |
| S3 vs S1 | How close does adaptive search with a wrong prior come to the correct-prior reference? |
| S3 vs S4 | Is a misleading prior worse than a uniform prior? |
| S5 vs S3 | Does restoring support help adaptive search? |
| S7 vs S2 | Does restoring support help even without updating? |
| S5 vs S7 | Does adaptation help when both policies begin with the same corrected prior? |
| S3 vs S6 | Does adaptive probabilistic search improve on conventional coverage? |

The emphasis is on the size and uncertainty of these differences, and on the mechanisms that explain them, rather than formal hypothesis testing at this exploratory stage.

## 9. What the results will look like

We plan to produce eight categories of plots:

1. Strategy success rates with confidence intervals.
2. Cumulative detection curves against distance traveled.
3. Performance heatmaps comparing strategies across maps and target scenarios.
4. Epsilon sensitivity plots showing the consequences of support correction.
5. Failure breakdowns distinguishing coverage, sensor and abnormal failures.
6. Belief recovery plots tracking target-cell and region probabilities and rankings.
7. Plots relating corruption metrics such as TV and lost support to search performance.
8. Search effort plots comparing transit and sweep distances.

The cumulative detection and failure breakdown plots will show whether a policy actually finds targets and where it struggles. The belief recovery plots will help us examine why it behaves that way. Relationships between map corruption and performance will be descriptive, given the limited set of maps in this study.

## 10. How we keep the experiments reproducible

Each experiment saves its configuration, seed values, code version and relevant software versions. We keep a manifest of requested episodes and a separate record of physically executed episodes. Shared maps are saved once, alongside scenario selection information, search histories and aggregated results.

Several requested conditions may have identical effective inputs. For instance, S5 with epsilon zero should behave like S3, and S7 with epsilon zero should behave like S2. We will verify equivalence through tests before reusing results. Reused results retain their experimental labels but do not count as new independent observations.

The batch runner will support parallel execution and resuming interrupted experiments. Diagnostic mode retains detailed trajectories and belief snapshots for individual cases, while batch mode stores compact histories and scalar metrics. Interesting cases can be reproduced later using their saved parameters and seeds.

## 11. Where the project stands and what comes next

The simulator and its main search strategies were developed in Phase 4 and reviewed in Phase 5. Phase 6 Part 1 defines the approved experimental design. The following work remains at this checkpoint:

| Stage | Steps | Work |
|---|---|---|
| Design | 6.1-6.5 | Complete: maps, targets, support settings, controls and metrics. |
| Implementation | 6.6-6.10 | Implement S6, extend the trial runner, implement target selection and map metrics, generate the experiment matrix, and build the batch runner and tests. |
| Pilot | 6.11 | Verify map properties, scenario availability, execution correctness and computational requirements using a small subset. |
| Execution | 6.12 | Run the controlled experiment suite. |
| Analysis | 6.13-6.14 | Aggregate results, create plots and document findings. |

Some implementation details still need to be specified, including exact target-selection tie-breaking, epsilon settings for unlabeled or overlapping matched scenarios, S6's internal belief representation, and statistical aggregation and resume mechanics. The technical protocol records these explicitly. We will verify the current repository regression and recompute actual map statistics during the pilot rather than relying on earlier illustrative numerical values.

## 12. What this study can and cannot establish

Phase 6 is intended to reveal how the current search policies behave under controlled map errors. In particular, it can show whether adaptation helps in the selected scenarios, whether restoring support changes the way a UAV allocates effort, and which failure mechanisms deserve further investigation.

Because we deliberately select targets on a single synthetic reference map with a fixed corruption seed, the results cannot establish average performance across all wilderness search-and-rescue missions. Generalization will require randomly sampled targets, more reference maps and corruption realizations, and potentially terrain-aware sensing and motion. Reinforcement learning and multi-UAV coordination remain possible later extensions, rather than components of the present experiment.

## Further reading

- [experimental_design.md](experimental_design.md): full approved technical protocol, exact definitions, output schemas and implementation requirements.
- [search_strategies.md](search_strategies.md): detailed definitions and rationale for the seven search policies.
- [heatmap_corruption.md](heatmap_corruption.md): how the existing corruption functions work.
- [detection_model_and_probability_support.md](detection_model_and_probability_support.md): mathematical foundations of sensing, updating and flooring.
- [implementation_progress.md](implementation_progress.md): development history, current interfaces and implementation handoff.

This overview is a companion to the technical protocol. It does not introduce new experimental decisions or report completed Phase 6 results.
