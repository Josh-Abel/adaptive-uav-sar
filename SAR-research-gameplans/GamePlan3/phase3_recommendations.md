# Phase 3 | Establish the research contribution

[Roadmap](game_plan_3.md) / [Reading list](literature_review.md) / [Phase 2 evidence](phase2_experimental_findings.md)

**Proposed question.** When the initial location distribution is wrong, how should a UAV balance first observations against repeat attempts under a fixed travel budget and imperfect detection?

The full-grid comparison changed sign between C0 and the average corrupted case. Four corruptions still favored S3. A useful explanation will need to distinguish misplaced probability from loss of support and to account for travel cost. Phase 3 should establish how much of this question existing methods already answer.

## Literature comparison

Start with the existing review and the supplementary advisor feedback. Trace original papers and record a page or equation for each important claim. Use one row per method, including the closest conventional competitors. Mark unreported assumptions explicitly.

| Compare | Evidence to extract |
|---|---|
| Prior error | How truth is generated, what the planner sees, whether an initially impossible target is allowed |
| Sensor and updates | Miss likelihood, repeated observation dependence, false alarms and how negative evidence changes scores |
| Scheduling | Eligibility for repeats, travel cost, lookahead and decision granularity |
| Evaluation | Target weights, budgets, number of independent maps, held-out designs and uncertainty unit |
| Baselines | Strongest matched conventional method, required information, compute cost and reproducibility |
| Claim | What was demonstrated, what overlaps with this project and which test could disprove the remaining claim |

Prioritize studies of probabilistic search with imperfect detection, search under uncertain priors and routing with repeat visits. Compare full-cycle controls with candidates such as marginal detection gain per unit travel and finite-horizon planning. Check that a comparator can operate without privileged knowledge of C0.

## Decisions before Phase 4

1. Write the strongest existing explanation for the observed tradeoff. Show how the proposed study would distinguish it from a competing explanation. If prior work already resolves it, narrow the contribution.
2. Identify the minimum set of strong conventional baselines and the assumptions each must share. Keep S3 and C-B as matched diagnostic controls.
3. Propose deadline detection weighted by the independent reference landscape as the primary endpoint. Keep expected penalized distance and low-support stress cases separate. For each landscape compute the corrupted S3 minus C-B gap less the reference gap using the same target weights. Freeze the endpoint and corruption weights before evaluation.
4. Plan variability estimates across independent landscapes. Reserve held-out maps for final comparisons and avoid tuning on the observed 6,621.68 crossing. Decide later whether learning adds a testable advantage.

**Completion criterion.** Produce a sourced comparison matrix, a scoped contribution claim with an explicit falsification test, and a justified baseline shortlist. Independent landscape generation belongs to Phase 4. No new policy, learning experiment or field claim is implied by Phase 2.
