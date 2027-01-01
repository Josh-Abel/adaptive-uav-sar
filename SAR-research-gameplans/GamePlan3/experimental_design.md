# Experimental design

**Status, 1 January 2027.** Phases 1 and 2 are complete. Preserve the original protocol below. See the [sampled findings](phase1_experimental_findings.md) and [exact results](phase2_experimental_findings.md).

[Overview](README.md) / [Roadmap](game_plan_3.md) / [Decision log](research_decisions.md)

The Phase 1 protocol below is the starting specification. Later sections define the intended tests. Record changes before evaluating the affected policies.

## Phase 1 controls

### Historical setup

Reproduce the matched Group B baseline from the [controlled analysis protocol](../../analysis/CONTROLLED_ANALYSIS.md). Use the same 100 by 100 grid, 25 equal regions, center start, stationary target, unobstructed movement and 20,000 cell-distance budget. Charge transit and sweeping. Keep transit sensing on, detection probability 0.8, no false positives and no floor. A hit ends the mission. Otherwise, choose again only after a completed sweep.

Use the original 45 coordinates crossed with C0-C6. C0 is the reference. C1-C2 shift the map, C3-C4 change concentration and C5-C6 reweight regions. Match sensor seeds 1000-1029 across policies. The full diagnostic table has 315 map-coordinate pairs and 9,450 named outcomes per policy. The primary C1-C6 subset has 8,100 per policy. Report C0 separately. These are dependent observations from one landscape.

Check map, coordinate and seed identities against the [historical design](../GamePlan2/experimental_design.md) before calling this a replication. Preserve the original analysis scripts and archives. Use separate outputs for new policies.

### What changes between policies?

Every dynamic policy reads the current UAV position and scores eligible regions at the same decision boundary. Sort by highest regional mass, nearest entry, highest surrounding mass and finally smallest region ID. Use the same belief source for both regional and surrounding mass. Keep all regions in the neighborhood calculation even when some are ineligible.

| ID | Scoring information | Eligible regions |
|---|---|---|
| C-A | Original test map, rescored at each boundary | Those still unswept in this cycle |
| C-B | Updated posterior, rescored at each boundary | Those still unswept in this cycle |
| C-C | Original test map, rescored at each boundary | All accessible regions |
| S3 | Updated posterior, rescored at each boundary | All accessible regions |
| S2 | Original ranking computed once at the start | Next region in that repeated order |

A cycle resets after each accessible region has had a completed sweep. Transit through a region does not count as completing it. A miss at a sensed cell multiplies its weight by 0.2 before normalization when updating is enabled. S2 and S3 keep their existing implementations as reference points.

**C-D is a regression test.** Compute updates while replaying S2's initial ranking without consulting those updates. With matched targets and streams, require identical routes, observation locations, stopping outcomes and distances. The stored beliefs may differ.

### Planned paired comparisons

For each outcome compute the first policy minus the second on identical cases. For detection, positive means better. For penalized distance, negative means better.

| Contrast | Question |
|---|---|
| S3 minus C-B | Primary scheduling contrast. What does allowing early revisits change with updating enabled? |
| C-B minus C-A | Primary updating contrast. Does reading updated probabilities help under cycle coverage? |
| C-C minus C-A | What do unrestricted revisits do with frozen probabilities? |
| S3 minus C-C | What does updating do under unrestricted eligibility? |
| C-A minus S2 | What changes when frozen scores are recalculated from the current position? |

The original S3 minus S2 gap equals (S3 minus C-B) + (C-B minus C-A) + (C-A minus S2) on the same paired cases and additive scale. Use this as an accounting check. The decomposition follows one sequence of changes. Compare (S3 minus C-C) with (C-B minus C-A) to see how the measured update effect depends on eligibility.

A unique frozen maximum may cause C-C to repeat one region. Treat that as a diagnostic. Equal sweeps may leave unswept regions in the same relative order. Check whether transit observations or ties explain any changes.

### First differing decision

For each policy pair, compare the common route up to the first different region choice. Save the decision number, position, distance used, remaining budget, eligible IDs, completed sweeps by region, regional masses, tie-breaking values and selected IDs. Link the record to map, target, seed and preceding observations. Keep hidden truth in evaluation records only.

Distinguish identical choices through termination from an observed difference. If one run stops before the other while the physical path and stream still match, investigate sensing and stopping before interpreting a policy effect. Include at least one worked example when choices diverge.

### Outcomes and checks

- Primary outcome is detection by budget. Keep every failure in the denominator. Charge failures the full budget for penalized distance.
- Split detections into first-attempt hits and later hits, both as shares of all cases. Their sum must equal detection. Separately report the share ever observed, distance to first observation with unobserved cases identified, and target observation counts.
- Distinguish region selection, physical entry, target-cell observation and detection. Break failures into no target-region entry, entry without a target observation, and observations without detection.
- Report detection curves at 5,000, 10,000, 15,000 and 20,000. For coverage and revisit counts, report which flights are still searching at each checkpoint. Avoid comparing terminal counts as though successes and failures lasted equally long.
- Start with small tests for ties, full cycle reset, a unique maximum, transit, a budget cut during a sweep and a repeated sensor miss. Verify parity with S2 and S3, including a shared-score equivalent of S3 if implemented.
- For the historical table, keep full seed streams together when estimating sensor uncertainty. Do not infer landscape generalization. Save the configuration, code revision, input identifiers, checks and paired results.

## Phase 2 exact evaluation

**Execution note.** The primary population kept the original 45 coordinates equally weighted within each map. Average C1 through C6 equally and report C0 separately. Full-grid reference weighting was planned for Step 2.5 as exploratory. Step 2.6 added the conditional 45-cell weights, support and coverage diagnostics, weighted contributions and lead changes after inspection. Treat these as exploratory in subsequent comparisons. See [validation and reconstruction](../../docs/18-exact-evaluation.md).

Follow the route conditional on every observation being a miss. Continue normal Bayesian updates with the configured likelihood. Suppress successful termination for this diagnostic without setting the likelihood to zero. A deterministic policy sees the same history as an ordinary mission up to its first hit, provided no other informative observations occur and the actor cannot see the target.

For a candidate cell x, let K count its observations within budget B. Let D_j be the cumulative distance from launch at the jth observation of x. Include transit and any valid observation at the budget boundary. With independent detection probability p per attempt,

$$
P(\text{hit by }B\mid x)=1-(1-p)^K
$$

$$
E[D^*\mid x]=\sum_{j=1}^{K}p(1-p)^{j-1}D_j+(1-p)^K B.
$$

With no observation these give zero and B. At p = 0.8, observations at 2,000, 7,000 and 12,000 with B = 20,000 give 99.2% detection and expected penalized distance 3,264.

Verify by hand, then with ordinary episodes for S2, S6, S3 and C-B. Compare route prefixes, hit index and stopping distance. Include seed 1017 and cases with no visits or a final-budget observation. Check averages against independent Monte Carlo samples with stated precision. The supplementary review's C1-C6 estimates of 96.75% for S2 and 84.41% for S3 are reconciliation targets only.

For independent variable probabilities, survival is the product of the miss probabilities. Distinguish the likelihood driving the policy from the true rate used for scoring. Check impossible observations at perfect detection, correlated visibility, informative sensor signals and random actions separately. Retain sampled simulation whenever the assumptions are unverified.

## Independent landscapes and population weights

For each independent reference map q, compute the sum of q(x) times the per-cell detection probability over valid cells when exact evaluation is verified. Otherwise sample targets from q. Average map scores using prespecified weights. Report a separate stress evaluation for zero regions, zero cells in positive regions, tiny positive mass and other underestimation. Define thresholds before testing and record both counts and reference probability mass.

Keep all variants of a base map in the same split. Match directions or affected regions within severity comparisons. Use development maps to estimate variability and choose the final sample size. Resample independent landscapes with all their variants together. Keep training-seed variation separate. Replan for each announced budget when actions depend on remaining resources.

## Conventional baselines

| ID | Decision rule to develop |
|---|---|
| H1 | Reuse C-B for coverage-constrained posterior greedy search. |
| H2 | Estimate detection opportunity per distance over the affordable transit and sweep prefix. |
| H3 | Balance exploration of unobserved cells with probability guidance and cost. Tune the balance on validation maps. |
| H4 | Evaluate two successive regional choices, account for the second action only after no earlier hit, execute the first choice and plan again. |

Use planner-visible beliefs for predicted gains. Include transit, repeated looks, partial actions and early termination. Define the scoring horizon, cost denominator and handling of ties before tuning. Evaluate support repair separately using the same eligible cases at 0%, 1%, 5% and 10%. Compare redistribution to zero cells with mixing the prior with a uniform distribution on valid cells.

## Learned scheduler

Select among the 25 regions using public map information, observation history, position, costs and remaining budget. Preserve transit and sweeping. Never expose the target, reference map or corruption label to the learner. PPO is a candidate. Start with detection by budget as the reward objective and avoid discounting equally per sweep when action lengths differ.

Lock the comparator, practical performance margin and test protocol on validation data. Report detection, travel cost, decision latency on common hardware and training expense separately. Separate deterministic evaluation from randomized policy evaluation. A learned advantage on this model could reflect better route planning even if the same route can be computed before launch.
