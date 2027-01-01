# 17 | Search decisions under incorrect maps

[Documentation](README.md) / [Research protocol](../SAR-research-gameplans/GamePlan3/experimental_design.md) / [Findings](../SAR-research-gameplans/GamePlan3/phase1_experimental_findings.md)

## One question at each decision

Should the UAV return to an area where the sensor may have missed someone, or give an unsearched area its first full sweep? A wrong map can keep an empty region at the top of the ranking. The controls separate the information used to rank regions from the rules that determine which ones can be selected.

| Current scoring input | Require one completed sweep per accessible region before repeats | Allow immediate repeats |
|---|---|---|
| Frozen test map | C-A | C-C |
| Updated belief | C-B | S3 |

S2 repeats a fixed launch ranking. C-D tests that computing updates without reading them leaves the S2 flight unchanged. Selectors see only the public strategy view. A completed sweep advances the cycle. Passing through or partially sweeping a region does not. Ranking uses regional mass, entry distance, neighboring mass and ID, in that order. Exclude candidates without removing their contributions to neighboring mass.

## Code and inputs

- [Controls](../adaptive_uav_sar/game_plan_3/controls.py) and [decision diagnostics](../adaptive_uav_sar/game_plan_3/decision_diagnostics.py) leave the historical S2 and S3 classes intact.
- [Input validation](../adaptive_uav_sar/game_plan_3/phase1_inputs.py) uses the Phase 6 audit, configuration, target registry, matched targets, manifest, shared arrays and analysis results. These local results are excluded from Git. The [runner](../adaptive_uav_sar/game_plan_3/phase1.py) creates a separate plan.
- [Script instructions](../scripts/game_plan_3/README.md) cover preparation through analysis. The original study ran serially with fresh flights for all 9,450 cases. Pilot rows are excluded from the final count.
- [Analysis](../scripts/game_plan_3/phase1_analysis.py) expects the original controlled_20261227_174417 export. Keep the original summary and files together. The standard tables use first policy minus second for both detection and distance. Negative distance favors the first policy. Each pair uses the same map, target and seed. Resampling whole shared seed streams preserves those links.

Read report.md in the generated phase1_analysis directory. See contrasts.csv for uncertainty and decision_fields.csv for the first ranking or eligibility difference. The decision records explain a pair's first split. They cannot show how the flight would have continued after an early hit. The exploratory reference-map comparison has a separate reproducible calculation in the findings.

## Following the same policies through exhaustion

The [Phase 2 guide](18-exact-evaluation.md) explains how to recover opportunities after an ordinary flight would stop. The [scientific report](../SAR-research-gameplans/GamePlan3/phase2_experimental_findings.md) compares exact expectations with these sampled results. C-D remains a regression control. S6 supplies a coverage comparator.
