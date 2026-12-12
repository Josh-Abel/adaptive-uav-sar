# Phase 6 - Controlled synthetic SAR experiment: findings

**Project:** Recovery from incorrect initial probability maps in UAV search and rescue (SAR), with Prof. Franz Kurfess  
**Date:** 2026-12-12  
**Scope:** Game Plan 2, Steps 6.13-6.14. Research interpretation only; the advisor update is deferred to Phase 8.

## 1. Summary

We investigated whether sequential Bayesian belief updating helps a single UAV recover from incorrect initial target-location probability maps. Under the tested conditions, greedy adaptive search (S3) was less reliable and had a higher budget-penalized search distance than fixed ranked search (S2). Adaptive search did perform well for several target scenarios with useful regional guidance. Restoring missing probability support substantially improved search in entirely unsupported regions, but larger floors could reduce performance when guidance was already useful. Even adaptive search with the correct prior (S1) experienced coverage failures.

These results suggest that posterior inference and region selection need to be evaluated together. The evidence does not show that Bayesian updating itself is harmful: S2 and S3 differ in both the use of updating and the decision rule. The results motivate a future policy that uses the posterior while explicitly balancing exploration, revisit opportunities and remaining travel budget.

## 2. Experimental basis and statistical interpretation

The experiment uses one 100x100 synthetic reference map, seven fixed map configurations (C0-C6), 45 purposively selected coordinates, 25 regions, a stationary target, a single UAV, 20,000 cell-distance units and detection probability 0.8 per observation at the target. There are no obstacles, no false positives, and transit sensing is enabled. The controlled run uses 30 sensor seeds (1000-1029), including the three pilot seeds.

The audit covers 223,800 reconstructed requests, 111,090 unique named conditions and 66,540 canonical physical episodes, with 62,378 successful detections and 4,162 budget-exhausted searches. No infrastructure errors or abnormal terminations occurred. The 6,654 pilot episodes were reproduced exactly. The audit is a consistency check, not an independent simulation replay.

Group B is the primary matched population: 315 coordinate-map conditions and 30 seeds per condition, at E0 for baseline comparisons. Group A retains original scenario selections; labels may overlap. Group C supplies flooring comparisons with common eligible conditions. Reconstructed requests are deduplicated by named condition within each comparison. Each target-map condition and each seed within it have equal weight. Physical reuse is retained, not counted as independent replication. S5(E0)=S3, S7(E0)=S2, and S3(C0)=S1. Pooled family statistics omit the E0 aliases and also S3 at C0. Individual strategy rows retain the aliases for transparency.

Success and cumulative detection are primary outcomes. Failed episodes remain in their denominator. Penalized distance assigns 20,000 units to failures; successful-only distances are conditional on detection. Normalized detection AUC equals 1 minus mean penalized distance divided by 20,000, so it is not independent evidence.

The analysis uses 10,000 global paired sensor-seed bootstrap replicates (RNG seed 613), with approximate 95% pointwise percentile intervals. Targets and maps stay fixed. The same seed block is sampled across all strategies, target coordinates, maps and epsilon levels. Crossed coordinate-and-seed resampling is a secondary composition sensitivity analysis, not an estimate of real-world target variability. Fixed-condition success intervals use Wilson's method. No formal hypothesis tests were performed. Degenerate bootstrap intervals mean no observed seed variability, not certainty about future runs. Secondary comparisons are exploratory.

## 3. Baseline strategy performance

Group B, E0, all seven maps; 9,450 named outcomes per strategy.

| Policy | Success | 95% CI low | 95% CI high | Penalty mean | Successful mean | Successful median | AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 89.78% | 88.44% | 90.81% | 4,877 | 3,156 | 1,014 | 0.756 |
| S2 | 94.59% | 86.42% | 100.00% | 4,194 | 3,290 | 1,358 | 0.790 |
| S3 | 85.33% | 83.81% | 86.44% | 5,973 | 3,562 | 1,289 | 0.701 |
| S4 | 93.93% | 84.67% | 100.00% | 6,822 | 5,970 | 5,014 | 0.659 |
| S5 | 85.33% | 83.81% | 86.44% | 5,973 | 3,562 | 1,289 | 0.701 |
| S6 | 93.56% | 83.85% | 100.00% | 5,921 | 4,951 | 3,711 | 0.704 |
| S7 | 94.59% | 86.42% | 100.00% | 4,194 | 3,290 | 1,358 | 0.790 |

S2 has the highest observed detection rate and lowest mean penalty among the five baseline labels. S1 is a correct-prior reference, not an optimal upper bound. S4 and S6 provide broad coverage but have larger mean penalties than S2. S3 is slightly ahead of S2 at 5,000 units, but substantially behind at later milestones; this is a descriptive pattern, not proof of a particular causal mechanism.

| Policy | 5,000 | 10,000 | 15,000 | 20,000 |
| --- | --- | --- | --- | --- |
| S1 | 74.89% | 77.70% | 85.26% | 89.78% |
| S2 | 66.76% | 87.96% | 92.84% | 94.59% |
| S3 | 67.48% | 74.12% | 79.84% | 85.33% |
| S4 | 42.52% | 81.56% | 92.89% | 93.93% |
| S6 | 63.85% | 86.96% | 90.74% | 93.56% |

Sources: `strategy_totals.csv`, `detection_curves.csv`; figures: [strategy success](../../results/phase6_controlled_analysis/plots/strategy_success_rate.png), [penalized distance](../../results/phase6_controlled_analysis/plots/strategy_penalized_mean.png), [detection curves](../../results/phase6_controlled_analysis/plots/detection_curves.png).

## 4. Matched comparisons and robustness

Positive paired differences favor the right policy (higher detection or lower penalized distance). The genuinely corrupted C1-C6 subset is most directly relevant to recovery from incorrect maps; C0 remains a separate control.

| Contrast | Success difference | 95% seed CI | Distance gain | 95% seed CI |
| --- | --- | --- | --- | --- |
| S2 vs S3 | -9.96 pp | [-14.70 pp, -3.00 pp] | -1,877 | [-2,756, -719] |
| S1 vs S3 | -5.19 pp | [-5.69 pp, -4.79 pp] | -1,278 | [-1,351, -1,152] |
| S4 vs S3 | -9.33 pp | [-14.70 pp, -1.42 pp] | +667 | [-5, +1,547] |
| S6 vs S3 | -8.96 pp | [-14.70 pp, -0.44 pp] | -234 | [-1,100, +892] |

S3 loses to S2 on both main outcomes in the corrupted subset. Relative to S1, the incorrect prior reduces S3 performance under the same adaptive rule. Relative to S4, S3 has lower success but a smaller estimated penalty; the corrupted-only penalty interval includes zero. Relative to S6, S3 has lower success and an uncertain penalty difference. These are policy comparisons, not separate causal estimates of Bayesian updating.

| Seeds | Success difference | Seed CI | Crossed CI | Distance gain | Seed CI |
| --- | --- | --- | --- | --- | --- |
| all30 | -9.96 pp | [-14.70 pp, -3.00 pp] | [-17.65 pp, -1.09 pp] | -1,877 | [-2,756, -719] |
| new27 | -9.51 pp | [-14.77 pp, -1.78 pp] | [-17.48 pp, +0.23 pp] | -1,753 | [-2,729, -508] |
| pilot3 | -14.07 pp | Descriptive only | Not calculated | -2,998 | Descriptive only |

For all 30 seeds, crossed distance interval is [-3,390, -314] units on corrupted maps; for the new 27 it is [-3,324, -85]. The crossed success interval for the new 27 includes zero, even though the seed-block interval does not. The full and new seed sets overlap and must not be treated as independent. Across all maps, S3 wins detection exclusively in 372 pairs and S2 in 1,247; S3 has lower penalty in 917, S2 in 3,160, and 5,373 tie. Leave-one-seed-out success effects (all maps) remain between -11.49 and -8.89 pp, and penalty gains between -2,108 and -1,741 units. No single seed reverses the direction. The pilot overstated the disadvantage but did not reverse it.

Sources: `paired_comparisons.csv`, `paired_family_comparisons.csv`, `leave_one_seed_out.csv`; figures: [success effects](../../results/phase6_controlled_analysis/plots/paired_success_gain.png), [distance effects](../../results/phase6_controlled_analysis/plots/paired_mean_gain.png).

## 5. Corruption type and severity

| Map | TV | S2 success | S3 success | S2 penalty | S3 penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| C0 | 0.000 | 94.81% | 89.78% | 3,688 | 4,877 |
| C1 | 0.331 | 94.37% | 87.78% | 4,295 | 5,632 |
| C2 | 0.719 | 94.52% | 82.74% | 5,364 | 7,871 |
| C3 | 0.185 | 94.37% | 85.78% | 3,726 | 5,050 |
| C4 | 0.668 | 94.15% | 80.00% | 3,820 | 5,397 |
| C5 | 0.141 | 95.04% | 91.70% | 3,678 | 4,914 |
| C6 | 0.281 | 94.89% | 79.56% | 4,783 | 8,066 |

For S3, success decreases from C1 to C2 (87.78% to 82.74%), C3 to C4 (85.78% to 80.00%), and C5 to C6 (91.70% to 79.56%). Family failure rates for S3 are 14.74% displacement, 17.11% incorrect confidence and 14.37% relative weighting. Pooled policy-label failure rates are 8.61%, 9.12% and 8.43%, respectively. Incorrect confidence has the highest family failure rate in this experiment, but the individual worst S3 map is C6. C6 also has the largest S3 penalty and removes 28.14% of reference mass from support. C4 preserves positive support and has regional Spearman correlation about 0.996, yet still performs poorly with adaptive search. Thus neither TV, support loss nor regional ranking alone determines policy performance. Alpha is family-specific; severity pairs are not replicated corruption draws and displacement directions differ. Do not infer a universal ranking of families or fit a predictive relation from six fixed corruptions.

Sources: `strategy_summary.csv`, `family_summary.csv`, `pooled_family_summary.csv`, `map_summary.csv`; figures: [corruption success](../../results/phase6_controlled_analysis/plots/corruption_success.png), [corruption penalty](../../results/phase6_controlled_analysis/plots/corruption_penalty.png), [TV versus performance](../../results/phase6_controlled_analysis/plots/map_total_variation.png).

## 6. Target scenario differences

Group A E0, original selected targets. Counts are per policy; scenario membership and map composition differ. These are not randomized scenario interventions.

| Scenario | n | S2 success | S3 success | S2 penalty | S3 penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| T1 | 630 | 95.56% | 100.00% | 2,239 | 1,209 |
| T2 | 360 | 93.89% | 99.17% | 3,900 | 3,547 |
| T3a | 180 | 93.33% | 14.44% | 9,510 | 19,492 |
| T3b | 180 | 93.33% | 98.89% | 4,361 | 4,000 |
| T4 | 450 | 94.67% | 65.33% | 7,567 | 17,503 |
| T5 | 90 | 93.33% | 100.00% | 2,874 | 1,645 |

S3 performs especially well for T1 (correct regional guidance), T2 (reduced but positive regional mass), T3b (zero target-cell probability in a supported region) and T5 (favorable corruption). It performs poorly for T3a (entire unsupported region) and T4 (low positive regional mass). Zero cell probability does not prevent physical detection when the containing region is selected or crossed. Zero regional support is particularly problematic for greedy decisions. These results support scenario-dependent policy behavior rather than a universal adaptive advantage.

Source: `scenario_summary.csv`; [scenario success](../../results/phase6_controlled_analysis/plots/scenario_success.png), [scenario penalty](../../results/phase6_controlled_analysis/plots/scenario_penalty.png).

## 7. Probability flooring

Group C common four-level cohort, with identical conditions at each epsilon. E0=0, E1=0.01, E2=0.05, E3=0.10.

| Initial support | Policy | E0 | E1 | E2 | E3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| positive | S5 | 100.00% | 100.00% | 99.29% | 98.52% |
| positive | S7 | 94.85% | 94.87% | 94.90% | 94.87% |
| zero_cell | S5 | 98.89% | 96.39% | 95.83% | 95.28% |
| zero_cell | S7 | 93.33% | 93.33% | 93.33% | 93.33% |
| zero_region | S5 | 19.26% | 29.44% | 87.04% | 88.15% |
| zero_region | S7 | 94.81% | 94.81% | 94.81% | 95.56% |

The common cohorts contain 187 positive-support, 12 zero-cell and 18 zero-region target-map conditions (5,610, 360 and 540 named outcomes per policy and epsilon). For zero regions, S5 E3 improves success by 68.89 pp (95% seed CI 59.81 to 75.74 pp) and reduces mean penalty by 4,301 units (3,693 to 4,765). E2 improves success by 67.78 pp (57.78 to 75.37). Cell coverage failures drop from 77.78% at E0 to zero at E2/E3, while sensor failures remain. S7 still achieves 95.56% at E3 with mean penalty 8,490 versus S5 at 88.15% and 14,148. The difference between E2 and E3 is not a separately established superiority claim.

For positive-support conditions in the common cohort, S5 starts at 100% observed detection and drops to 98.52% at E3; mean penalty rises from 1,434 to 1,751. In the broader E0/E1 matched positive cohort (275 conditions), E1 instead improves S5 success by 6.72 pp (5.39 to 7.72) and mean penalty by 588 units (445 to 689). The broader cohort includes conditions excluded from the four-level comparison. This illustrates why eligibility and support type matter. In the zero-cell common cohort S5 detection decreases with flooring, while S7 changes little. There is no universally optimal epsilon established by this study.

Sources: `floor_summary.csv`, `floor_comparisons.csv`, `floor_seed_sensitivity.csv`, `floor_failure_breakdown.csv`; figures: [floor success](../../results/phase6_controlled_analysis/plots/floor_sensitivity.png), [floor penalty](../../results/phase6_controlled_analysis/plots/floor_penalty.png).

## 8. Failure mechanisms and the pilot discrepancy

The physical workload is useful for diagnostics, not as an equally weighted strategy estimate.

| Population | Episodes | Region coverage failures | Cell coverage failures | Sensor failures | Detection rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot3 | 6,654 | 69 | 93 | 0 | 97.57% |
| New27 | 59,886 | 621 | 837 | 2,542 | 93.32% |
| All30 | 66,540 | 690 | 930 | 2,542 | 93.75% |

Every seed has 23 region and 31 cell coverage failures, and 2,164 of its 2,218 physical episodes observe the target. All three pilot seeds detect on the first observation whenever that observation occurs. The same is true of 23 additional seeds. Only four seeds require more than one attempt:

| Seed | First successful attempt (observed) | Sensor failures |
| --- | ---: | ---: |
| 1017 | 4 | 1,289 |
| 1025 | 2 | 102 |
| 1028 | 2 | 102 |
| 1029 | 3 | 1,049 |

All recorded seed streams are consistent. The simulator consumes random numbers only at the target cell and initializes the RNG afresh for each episode. Thus the same seed couples the first successful attempt across different target locations and policies. Of the 4,000 new-seed failures, 1,458 are coverage failures (54 per seed) and 2,542 are sensor failures. The entire increase in failure *rate* arises from the latter category. The 2,218 canonical conditions excluding seed comprise 54 that failed every seed, 875 that never failed and 1,289 with failures only among new seeds.

A sensor failure means a target was observed without detection before the budget expired. It does not imply sensor hardware malfunction or necessarily a defect in the Bayesian model. With probability 0.8 per independent target observation, repeated observations provide additional opportunities to detect; however, the number and timing of attempts depend on the policy, previous misses and budget. The observed failure counts cannot be used as independent Bernoulli trials to re-estimate the underlying sensor probability. The shared seed design produces strong cross-episode dependence; future studies may consider independently seeded target blocks as a separate design, not an alteration of this experiment.

Sources: `physical_failure_summary.csv`, `failure_by_seed.csv`, `physical_failure_patterns.csv`, `physical_condition_failures.csv`; [seed failure figure](../../results/phase6_controlled_analysis/plots/failure_by_seed.png), [failure classes](../../results/phase6_controlled_analysis/plots/failure_classes.png).

## 9. Belief recovery and physical search

Group B E0, all seeds and maps. Percentages are fractions of named outcomes. Top-5 means a recorded rank of 5 or better (minimum ranks for ties; several regions may share a rank). Attainment may occur at initialization. Selection is distinct from incidental physical entry, and observation is distinct from detection.

| Policy | Target region selected | Physically entered | Target observed | Ever recorded top-5 | Mean initial rank | Mean best rank | Mean final rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | 91.11% | 91.11% | 91.11% | 100.00% | 5.00 | 1.00 | 3.09 |
| S2 | 98.62% | 100.00% | 100.00% | 66.03% | 6.10 | 6.10 | 6.10 |
| S3 | 85.80% | 92.70% | 86.67% | 87.34% | 6.10 | 2.88 | 4.73 |
| S4 | 100.00% | 100.00% | 100.00% | 100.00% | 1.00 | 1.00 | 13.43 |
| S6 | 100.00% | 100.00% | 100.00% | N/A | N/A | N/A | N/A |

S4 starts with tied uniform mass, so its initial rank of 1 and top-5 attainment should not be interpreted as informative localization. S6's numerical belief placeholder is excluded. S3 improves its mean best rank by 3.22 places, yet misses observing the target in 13.33% of outcomes. Among its 1,386 failed named outcomes, 690 are region coverage failures, 570 cell coverage failures and 126 sensor failures. Of the first two categories, approximately 17.39% and 15.79%, respectively, still reach a recorded top-5 rank. Thus some improved rankings are not converted into timely search. Zero support cannot be restored through a multiplicative update alone, but physical detection remains possible without positive cell belief.

| Policy | Mean revisits | Mean distinct regions completed | Mean cell coverage |
| --- | ---: | ---: | ---: |
| S1 | 6.13 | 4.76 | 20.67% |
| S2 | 1.51 | 7.58 | 32.23% |
| S3 | 8.00 | 5.38 | 23.32% |
| S4 | 1.78 | 13.86 | 57.03% |
| S6 | 2.17 | 11.38 | 47.32% |

Failed S3 region-coverage episodes average 34.26 revisits and 11.91 distinct completed regions; failed cell-coverage episodes average 30.32 revisits and 15.21 distinct completed regions. S3 has zero immediate revisits on average, so the mechanism is repeated visits over the episode rather than necessarily consecutive selections of the same region. These patterns are consistent with repeated exploitation limiting exploration, but longer failed episodes also have more time for revisits; descriptive averages are not causal evidence. A controlled policy comparison holding the belief update fixed would be needed to isolate a decision-rule effect.

Rank histories are compact checkpoints, not full posteriors at every observation. First recorded attainment may be later than internal attainment. Belief curves stop at termination, with active counts retained; late active trajectories are selected by survival and are not representative of all original episodes. The example history is illustrative, not a matched representative comparison. Terminal probabilities can also reflect differing stopping times and prior misses. Full posterior entropy evolution is unavailable because logging was disabled. Map-level entropy change remains available.

Sources: `recovery_summary.csv`, `recovery_by_outcome.csv`, `rank_distribution.csv`, `belief_curves.csv`, `physical_recovery_curves.csv`, `belief_examples.csv`; [belief rank](../../results/phase6_controlled_analysis/plots/belief_active_rank.png), [physical recovery](../../results/phase6_controlled_analysis/plots/physical_recovery.png), [revisits](../../results/phase6_controlled_analysis/plots/revisits.png), [effort allocation](../../results/phase6_controlled_analysis/plots/effort_allocation.png).

## 10. Research conclusions and limitations

The results support the following conditional conclusions:

- The tested adaptive greedy policy does not reliably overcome prior error. Fixed ranked search provides a stronger baseline in both overall detection and penalized distance.
- Adaptive search can exploit useful regional guidance effectively; scenario-specific outcomes differ substantially. Regional support matters separately from cell support.
- Flooring restores exploration opportunities in entirely unsupported regions, but does not guarantee detection or outperform fixed search; its effect depends on the cohort and epsilon.
- Posterior ranking, target selection, physical visitation, observation and detection are distinct outcomes. Improvement in one does not imply improvement in all.
- Sensing uncertainty requires multiple detection opportunities. The pilot's favorable seeds masked this mechanism.

Limitations: a single synthetic reference distribution, fixed corruption realizations, selected rather than random targets, no terrain or obstacles, single-cell sensing with fixed probability and no false positives, one stationary target and one fixed budget. Sensor seeds are shared across all conditions and only 30 independent seed blocks are available; four drive observed sensor failures. Crossed bootstrap results show some sensitivity to target composition. The study is exploratory, not a confirmatory population study. S2 vs S3 jointly changes belief updating and region selection, and revisit/coverage associations are not causal. The results do not establish general operational SAR performance or a universally optimal epsilon. No new simulations were run during analysis or interpretation.

## 11. Future research direction

The evidence motivates evaluating alternative decision policies that retain the Bayesian posterior but balance exploitation against exploration and detection opportunities. Start with interpretable alternatives (coverage-aware greedy selection, revisit penalties or exploration bonuses, and budget-aware scheduling), then compare RL or hierarchical RL if justified. A high-level policy could choose regions while existing motion and sensing execute the lower-level search. State candidates include operational posterior mass, coverage and revisit history, UAV position, distance cost, and remaining budget. Hidden target location and ground-truth probabilities must not be policy inputs. Reward design should emphasize detection and search cost without allowing training-only information to leak into deployment. Training and evaluation should use disjoint maps, targets and sensor seeds and compare with strong fixed and heuristic baselines under identical budgets. These are proposed directions, not implemented or validated policies.

The research update to Prof. Franz Kurfess is deferred to Game Plan 2 Phase 8. Step 6.14 does not send or draft an advisor update, change the protocol, or implement a new strategy.

## 12. Reproducibility and status

The controlled run was performed at clean commit `b5bdd586f87f40780265a6ee9368e89f835cc781`. Scientific SHA-256: `0d023bbd8ca889106a9cc8c3b5d8454ae5fb7598534fbee5aaab5f7520b47aba`. The analysis summary matches the audit fingerprint and audit file hash. All 90 generated artifact hashes were verified against `analysis_summary.json`; the summary reports no warnings and zero simulations. Local focused regression: 14/14 tests passed in 5.969 s; the last reported full regression before the new tests was 834 passing tests. A new full regression has not been confirmed. The interpretation uses the compact aggregated output ZIP, not an independent reanalysis of the original raw episodes.

Keep `results/phase6_controlled_execution/`, `results/phase6_controlled_audit.json`, `results/phase6_controlled_analysis/`, and `regression_step6_13_1.txt`. The relative figure links in this document assume the analysis directory remains under repository-root `results/`. Generated analysis data need not be committed to Git. See [analysis instructions](../../analysis/CONTROLLED_ANALYSIS.md) and [experimental design](experimental_design.md) for details. Steps 6.13 and 6.14 are complete subject to local integration of the documentation and researcher review of the interpretation.
