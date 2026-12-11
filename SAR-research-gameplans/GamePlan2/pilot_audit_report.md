# Initial synthetic pilot: execution and audit report

**Status:** Execution complete; final data audit passed.

## Completed execution

The December 11, 2026 pilot used the approved original manifest, one worker, sensor seeds 1000-1002, budget 20,000 cell units, detection probability 0.8, compact belief checkpoints and region histories. Full snapshots and entropy logging were disabled. The execution summary reports a fresh run with 6,654 completed physical episodes and no infrastructure errors or unfinished episodes. The export summary reports 22,380 completed analysis requests. The local regression passed 808 tests in 249.826 seconds. The batch took 146.8257 seconds, including 130.7924 seconds of simulation. These findings concern execution, not detection success.

## Identity

- Experiment: `exp_295946fda1057eda8627c1c89cd3321fb364cf64c13835576e26a5abab349b75`
- Manifest SHA-256: `3f469f868a120d64bff2f255e6a7c0d08deddc3381262a758ded03042b8460ff`

The uploaded execution/export summaries agree with the original archived manifest and benchmark report. All eight original manifest file checksums were checked against the archive. The actual pilot database and exported CSV files were not supplied to the assistant; their contents were verified by the local audit, whose JSON report was supplied for review.

## Final audit procedure

Run the new audit module against the existing pilot, with the benchmark report, as documented in `implementation_progress.md`. Its passing JSON report will contain actual database and export checksums, attempt outcomes, scientific digest, history counts, termination counts, benchmark matches, provenance and artifact sizes. Retain that report with the original pilot data. The local audit has now executed successfully; see the verified results below.

## Interpretation boundary

The pilot is a synthetic experiment designed to study recovery from incorrect initial probability maps. No claim of superiority of any policy follows from infrastructure completion. Subsequent analysis must respect matched conditions, shared canonical episode IDs, censoring at the budget and nonoperational S6 beliefs. The 22,380 analysis requests are not 22,380 independent physical simulations.

## Step 6.10.11 closure - Final audit passed

The local final audit reported `passed`, with zero new simulations. All 817 regression tests passed in 265.406 seconds, including all nine audit tests. All 6,654 physical episodes and 22,380 analysis requests were verified, with 6,654 completed execution attempts and no other attempt outcomes. The audit verified SQLite integrity, scientific consistency, archived inputs, five export checksums and regenerated exports. The 21-, 60- and 200-episode benchmark scopes matched all nine earlier configurations exactly (200 distinct physical episodes).

The pilot contains 55,473 belief checkpoints and 48,819 region visits. Total logical artifact size is 141,530,426 bytes (141.53 MB). Of the canonical physical episodes, 6,492 detected the target and 162 exhausted the budget; no other termination categories were reported. The descriptive physical detection rate is 97.5654%. This is not an estimate of the detection rate among reconstructed requests or real-world SAR missions. Strategy-level comparisons and statistical analysis remain future work.

Recorded execution provenance: Git commit `14c7ac86bb89d180cd9272cf7fb06aa5d3e54442`, clean working tree, Python 3.11.18, NumPy 2.4.6, macOS 15.0.1 arm64. Scientific SHA-256: `e5e6f17859702f08e201cefd2063dd1300340684009548ec47e977030d25d8d9`. Retain `results/phase6_pilot_audit.json`, the original execution directory, benchmark report and regression logs as evidence.

All eleven substeps of Step 6.10 are complete. No rerun is required. This closure supersedes earlier pending-validation statements in the chronological record. The audit is a consistency check, not a replay of every episode; export regeneration shares the production reconstruction code. Preserve matched conditions and shared physical episode identities in subsequent analysis.

## Verified CSV checksums

- `analysis_results.csv`: `66ecb8d3e14cd9892c2700203fd3fdcff054b51c1f021d31a446060bd8664821`
- `episode_results.csv`: `b9ce76ea5d0cb7ba02fe0aaf883bcf13677119139a0e391f8edb1f8765b8d005`
- `execution_status.csv`: `eece44287fbe44f04b4233adb9b61fd571cf13c10b33606192392a8c552df822`
- `histories/belief_diagnostics.csv`: `3ea04ce5372f363596a00e60e6826edfe609ac76074ac29f599f55bc6014d56a`
- `histories/region_history.csv`: `9cd520c9649189dd861c79426c0d387c74ef0562ef5e6f4da3ad543dbce00971`
