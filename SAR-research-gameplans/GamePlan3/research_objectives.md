# Research objectives

**Primary question, 28 December 2026.** How should a UAV divide a limited flight budget between searching new regions and revisiting earlier ones when the initial probability map is wrong and the sensor can miss the target?

We study recovery through action. Can a policy reach an underestimated target, detect it within budget and limit the loss relative to its own reference-map performance? Track belief rank and mass as evidence about the mechanism. A planner may succeed even when an incorrect zero remains zero.

[Phase 1 findings](phase1_experimental_findings.md) motivate matched comparisons on independent landscapes. Evaluate absolute success alongside degradation so a weak policy that ignores every map cannot appear strong simply because its performance never changes.

[Game Plan 3](README.md) / [Experimental design](experimental_design.md)

## Starting evidence

[Game Plan 2](../GamePlan2/experimental_findings.md) compared seven strategies on one reference landscape and six corrupted versions. A stationary target was placed at 45 selected coordinates for the matched comparisons. The entire study used 66,540 distinct physical episodes to populate 223,800 requested outcomes. Those counts describe the workload. Environmental replication was limited to one reference landscape.

| Historical result | What it motivates |
|---|---|
| On C1-C6, updated greedy search (S3) detected 9.96 percentage points fewer targets than fixed ranked cycling (S2) and cost 1,877 more distance units on average with failures charged the full budget. | Separate the use of updated beliefs from the rules for revisiting. |
| Across C0-C6, S2 observed the target cell in 100% of matched outcomes and S3 in 86.67%. | Measure first observations separately from detection after a miss. |
| C4 retained positive support and nearly preserved the regional ranking, yet S3 detected only 80% of targets. | Investigate severe underestimation even where probabilities remain positive. |
| For 18 zero-region cases eligible at all four floor settings, adaptive detection rose from 19.26% to 87.04% with a 5% floor. Fixed cycling with the same floor reached 94.81%. | Compare restoring probability with deliberately searching neglected regions. |

S2 and S3 differed in several ways. The results cannot tell us how much of the gap came from updating. The original uncertainty intervals based on shared sensor streams hold the chosen maps and targets fixed.

## Research questions

1. **What changes the route?** With identical scoring and eligibility, does reading an updated belief improve detection? With the same belief rule, what changes when early revisits are allowed?
2. **When does recovery fail?** Investigate missing or underestimated probability, map structure, search budget and sensor reliability on independent landscapes.
3. **How far can planning take us?** Compare coverage constraints, explicit travel costs, exploration and two-step planning under the same flight rules.
4. **What does learning add?** On unseen maps, can a learned regional scheduler improve detection over the strongest validation-selected conventional policy? If performance is comparable within a predefined margin, does it reduce decision time?

## Evidence that would change our interpretation

- If cycle constraints recover first observations but reduce detection, quantify the cost of losing useful repeat attempts.
- If updating rarely changes the route under a common rule, explain why using decision logs. An unchanged route is informative.
- If gains on difficult targets disappear when weighted by the reference distribution, report both outcomes and the frequency of those hard cases.
- If learning loses, examine training stability and generalization before drawing conclusions about the approach.

The intended contribution is an explanation of when different scheduling rules succeed, supported by fair comparisons. Claims of novelty depend on the [literature review](literature_review.md). Synthetic results alone cannot establish field performance.

## Phase 2 implications

The sign of the scheduling gap on C0 changes when the same targets are reweighted. Keep the target population fixed within each reference and corruption pair. Ask whether a planner protects first observations under misplaced or missing support, and how much detection or distance it sacrifices on reliable maps. See [Phase 3 recommendations](phase3_recommendations.md).
