# 16 - Statistical analysis of the controlled experiment

This page covers Game Plan 2. See [Game Plan 3 analysis](17-phase1-controls.md) for the new contrasts and sign convention.

[Documentation home](README.md) | [Results](09-results.md) | [Batch results and audit](15-batch-results-and-audit.md)

## 1. Start with the audited results

The controlled experiment uses 45 selected target coordinates, seven maps, seven strategy labels, four eligible flooring levels and 30 sensor seeds (1000-1029). The analysis runs on the existing CSV exports; it does not run the simulator or change the SQLite database. The pilot remains a separate descriptive analysis.

From the repository root, activate the existing Python environment and run:

```bash
python -m unittest discover -s unittests -p 'test_controlled_analysis.py' -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python analysis/analyze_controlled.py \
  --inputs results/phase6_controlled_execution/inputs \
  --exports results/phase6_controlled_execution/exports \
  --audit results/phase6_controlled_audit.json \
  --output results/phase6_controlled_analysis
```

Use a fresh output path outside the execution directory if the original analysis already exists. Dependencies are pandas, NumPy and Matplotlib. The thread settings only reduce numerical overhead. The script checks the passing audit, input and export hashes, request/episode links, complete statuses, balanced design and history consistency. It is not a replacement for the controlled audit.

## 2. Choose the correct population

| Group | Use | Weighting |
|---|---|---|
| A | Original scenario-selected targets | Deduplicate within each requested scenario label |
| B | Primary matched strategy/map comparisons | Equal weight per target-map condition, equal seed weight within it |
| C | Flooring sensitivity | Common eligible conditions across epsilon levels, or each level matched to E0 |

Group B at E0 has 315 target-map conditions and 9,450 named outcomes per strategy. The seven labels give 66,150 named outcomes, not independent executions. Retain S5(E0)=S3 and S7(E0)=S2 in individual strategy tables, but exclude these aliases when pooling policies. Also exclude S3 at C0 in pooled policy summaries because it aliases S1 there. Keep C0 separate from genuine corruptions. Cross-map reuse of S1/S4/S6 is intentional in matched map comparisons; it does not add independent repetitions.

## 3. Performance and effect sizes

Success rate is the fraction of completed outcomes detected. The empirical cumulative detection curve at distance d counts successful detections at or before d divided by the original completed cohort size. Failures remain in the denominator at every distance. The script reports 5,000, 10,000, 15,000 and 20,000-unit milestones.

Penalized distance equals detection distance on success and the full 20,000-unit budget on failure. This is a derived metric, not actual distance traveled. Normalized detection AUC equals `1 - mean_penalty / 20000`. Successful-only mean and median exclude failures, so interpret them alongside success rate. Raw failed detection distances remain missing.

Pair left and right strategies by requested corruption, coordinate and sensor seed; specify epsilon separately for each side. Success gain is right minus left success fraction; multiply by 100 for percentage points. Distance gain is left minus right penalty. Both positive gains favor the right policy. Shared physical outcomes yield exact ties.

## 4. Uncertainty without false independence

The primary 95% interval uses 10,000 percentile bootstrap replicates with RNG seed 613. Each replicate draws n sensor seeds with replacement and retains all eligible targets, maps, policies and epsilons associated with each selected seed. The same seed weights are reused within a seed population across comparisons. This preserves matched randomness and physical aliases. Fixed targets and maps are not resampled in this primary analysis. Additive metrics can be calculated efficiently from seed-level means. The successful-only mean uses resampled hit-distance sums divided by resampled hit counts; no-hit replicates are undefined. Its median is descriptive.

The secondary crossed bootstrap independently resamples coordinate blocks (RNG seed 614) and seed blocks (613), keeping the eligible maps and policies together. It requires a balanced map set and measures sensitivity to selected target composition, not generalization to random real-world targets.

Use Wilson 95% intervals only for individual fixed target-map-policy-epsilon conditions. Pooled heterogeneous outcomes use seed-block intervals. Confidence bands on cumulative curves are pointwise at 250-unit intervals, not simultaneous. A degenerate bootstrap interval means no observed variation, not guaranteed success. No formal hypothesis tests are performed.

`all30` is the primary population; `new27` excludes the three inspected pilot seeds; `pilot3` remains descriptive. These populations overlap. Leave-one-seed-out results show sensitivity to single seeds.

## 5. Diagnose failure and recovery

Physical failure tables count canonical episodes once; named tables answer specific policy questions. Distinguish never entering the region, entering but never observing the cell, observing without detection, and abnormal termination. A sensor failure means a missed detection with insufficient successful attempts, not hardware malfunction. Each seed resets the sensor stream, and only true-target observations consume random draws. Successful episode attempt counts reveal the first hit index for that seed. Never-observed targets cannot demonstrate a miss. The observed attempts are subject to stopping and opportunity selection.

Reduce belief histories once per physical ID before joining requested conditions. Exclude nonoperational S6 belief values, but retain its physical results. Compare initial, best recorded and final region rank; top-5 attainment is recorded at checkpoint resolution and can occur at initialization. Entry may occur during transit without selection. Active rank summaries use the latest available checkpoint only until termination and display active counts. Cumulative attainment retains the original denominator. Full posterior entropy was disabled; do not reconstruct it from compact histories.

## 6. Find the outputs

| Output | What to inspect |
|---|---|
| `analysis_summary.json` | Completion status, warnings, provenance and output hashes |
| `analysis_methodology.md` | Recorded settings and interpretation conventions |
| `aggregated/strategy_totals.csv` | Overall performance by seed population and map scope |
| `aggregated/paired_comparisons.csv` | Matched contrasts and uncertainty |
| `aggregated/floor_summary.csv`, `floor_comparisons.csv` | Common cohort and matched E0 effects |
| `diagnostics/failure_by_seed.csv` | Physical failures and sensor attempt requirements |
| `diagnostics/physical_condition_failures.csv` | Persistent versus seed-sensitive failure patterns |
| `diagnostics/recovery_summary.csv`, `belief_curves.csv` | Physical and operational belief recovery |
| `diagnostics/leave_one_seed_out.csv` | Sensitivity to individual seeds |
| `plots/` | PNG and vector PDF figures |

The completion summary is written last. A missing summary means incomplete output; `complete_with_warnings` requires review. The completed controlled analysis reported 223,800 requests, 66,540 physical episodes and 4,162 physical failures, with no simulations executed. Preserve the original results and audit. Share the compact analysis directory instead of the raw execution database when reviewing findings.

## 7. Interpret the evidence

S2 fixed ranked search achieved 94.59% detection versus 85.33% for S3 adaptive greedy search on Group B at E0 across all maps. On C1-C6 the paired S3-minus-S2 success difference was -9.96 percentage points (95% seed-block interval -14.70 to -3.00). This comparison changes both updating and policy selection; it cannot isolate the causal effect of Bayesian updating. Flooring can improve recovery of unsupported regions but does not guarantee an optimal search. The selected maps and targets are fixed synthetic cases, not a representative real-world SAR sample.

For the complete interpretation, see [experimental findings](../SAR-research-gameplans/GamePlan2/experimental_findings.md). For implementation details, see [controlled analysis guide](../analysis/CONTROLLED_ANALYSIS.md). Future RL/HRL work is a research direction, not part of the current implemented protocol.

## Relationship to exact evaluation

The historical bootstrap resamples shared seed streams and describes sensor sampling uncertainty conditional on the study inputs. [Game Plan 3 Phase 2](18-exact-evaluation.md) integrates those outcomes analytically under the verified model. Do not attach the historical intervals to the exact estimates. In a future study of independent landscapes, quantify variation across landscapes while preserving matched corruptions within each landscape.
