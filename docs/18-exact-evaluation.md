# 18 | Exact sensor evaluation

[Documentation](README.md) / [Policy controls](17-phase1-controls.md) / [Scientific report](../SAR-research-gameplans/GamePlan3/phase2_experimental_findings.md) / [Commands](../scripts/game_plan_3/README.md)

## Choose the right evaluation

Use this calculation when the policy is deterministic given its public inputs and misses, the target is stationary, every continuing observation is a miss and independent target observations have constant hit probability. The six tested policies are S2, C-A, C-B, S3, C-C and S6 under the verified configuration. Use ordinary sampled runs for unverified extensions. Do not extrapolate the validation to randomized policies, false alarms or correlated sensing.

The [trajectory builder](../adaptive_uav_sar/exact_evaluation/trajectory.py) suppresses hits while preserving the assumed sensor likelihood. It applies the normal miss updates. Rebuild the route whenever a planner input changes. The actual per-attempt likelihood used to score a route is a separate parameter. Both probabilities were 0.8 in this study.

## Check one cell without any archives

```python
from math import isclose
from adaptive_uav_sar.exact_evaluation import evaluate_schedule

score = evaluate_schedule(
    [2000, 7000, 12000], p_true=0.8, budget=20000,
    checkpoints=[5000, 10000, 15000, 20000],
)
assert isclose(score.detection_probability, 0.992)
assert isclose(score.expected_penalized_distance, 3264)
assert score.available_attempts == 3
assert isclose(score.expected_attempts, 1.24)
```

Pass one distance per actual sensing opportunity, including transit. Keep genuine simultaneous observations. An opportunity at the deadline counts. The [scorer](../adaptive_uav_sar/exact_evaluation/expectations.py) weights first hits by survival to each attempt. A missed target costs the full budget. The normalized area under the detection curve equals one minus expected penalized distance divided by the budget. Expected attempts account for early stopping.

## Validation record

The [validation runner](../scripts/game_plan_3/phase2_validation.py) and [independent sampler](../scripts/game_plan_3/phase2_sampling.py) run separate checks. V1 to V3 cover all six policies. V4 uses S2, S6, S3 and C-B. Details and tolerances are in the [progress log](../SAR-research-gameplans/GamePlan3/implementation_progress.md).

| Export | How to interpret it |
|---|---|
| V1.csv | 274 matched flight prefixes. Exact discrete fields, absolute tolerances 1e-8 distance and 1e-12 regional probabilities. |
| V2.csv | Placeholder target and sensor seed checks across 42 map-policy pairs. |
| V3.csv | 56,700 reconstructed outcomes using seeds 1000 to 1029. Checkpoints exist for the five Phase 1 policies only. |
| V4A.csv | One million Philox streams with seed 24002401. One shared first-hit distribution across 1,260 schedules. |
| V4B.csv and production.csv | Eight cases on C0, C1 and C2 with disjoint 200-seed blocks starting at 24010000. |

For V4A the 99% cumulative error bound is 0.00162762363. Multiply it by the budget for distance, by two for later detections and by max(K - 1, 0) for expected attempts. Allow 1e-12 for numerical rounding. V4B has a separate 99% bound adjusted across eight cases. These guarantees apply to sensor sampling. The shared streams do not supply independent landscapes.

## Read the controlled exports

The [experiment](../scripts/game_plan_3/phase2_experiment.py) checks the V3 and V4A table hashes and validation sources. The [tables](../scripts/game_plan_3/phase2_tables.py) and [figures](../scripts/game_plan_3/phase2_figures.py) report two target populations. The generated report.md is a run summary. The scientific report also interprets Step 2.6.

| Question | Files in phase2_exact_01 |
|---|---|
| Which route and observations were used? | trajectory_summary.csv, observation_schedules.jsonl, spatial_arrays.npz |
| How did policies compare on selected targets? | exact_conditions.csv, exact_policy_performance.csv, exact_policy_contrasts.csv |
| When did detection occur? | exact_cumulative_detection.csv, detection_decomposition.csv |
| Where did repeats help? | observation_opportunities.csv, opportunities_by_k.csv, paired_opportunity_analysis.csv |
| How did prior error affect scheduling? | scheduling_gap.csv, corruption_sensitivity.csv, support_analysis.csv |
| What if targets follow the reference distribution? | reference_weighted_performance.csv |
| How do estimates compare with prior results? | historical_reconciliation.csv, advisor_reconciliation.csv |

## Read the exploratory exports

The [analysis](../scripts/game_plan_3/phase2_exploration.py) verifies the Step 2.5 manifest and five numerical inputs. S3 minus C-B is positive when S3 has higher detection. A negative difference in penalized distance favors S3. Rates are fractions unless labeled otherwise. A difference of 0.01 in probability is one percentage point.

| Files in phase2_exploration_01 | Interpretation |
|---|---|
| selected_weights.csv, weighting_comparison.csv, weighting_gaps.csv | Equal selected weights, conditional C0 weights on the same coordinates, and full-grid C0 weights. Keep C0 separate from the equal average over C1 to C6. |
| unobserved_mass.csv, s3_regions.csv | Distinguish unseen area from unseen reference mass. Structural zeros use exact equality. Region IDs start at zero in row-major order. |
| weighted_decomposition.csv | Sum reference weight times the detection difference within cells unseen and seen by S3. The two signed contributions add to the total gap. |
| curve_gaps.csv, lead_changes.csv, crossover_summary.csv | Compare selected-target step curves on the union of distances. Apply simultaneous events together. Ignore ties within 1e-12 when counting reversals. The first strict lead is listed but excluded from the count. |

The final S3-leading event at 6,609.72 remains in effect until 6,621.68. The latter distance marks the change of leader. Averaging the six individual crossing distances would answer a different question.
