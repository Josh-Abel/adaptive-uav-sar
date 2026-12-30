# Implementation progress

## 30 December 2026 | Phase 2, Steps 2.1 and 2.2

Step 2.1 established the prefix argument for deterministic policies with a stationary target, independent trials, no false positives and identical continuing observations. A diagnostic miss must preserve the Bayesian likelihood. Route reuse still needs simulator validation.

Step 2.2 adds [evaluate_schedule](../../adaptive_uav_sar/exact_evaluation/expectations.py) and [unit tests](../../unittests/test_exact_expectations.py) outside the historical source fingerprints. Score one cell's ordered observation distances with a positive budget and a physical detection probability. Include the budget endpoint and count each distinct observation once. The full detection curve gives normalized AUC independently of the penalized distance calculation.

All 18 focused tests passed in the Python 3.12.16 workspace, including enumeration of short sensor sequences. Mac regression is pending. No simulator changes or new flights. Step 2.3 will construct all-miss trajectories and test their physical prefixes and target independence.

## 28 December 2026 | Phase 1 closeout

The [findings](phase1_experimental_findings.md) record the matched results, exploratory map comparison, support breakdown and limitations. Josh selected regional decision-making under incorrect initial maps as the main research direction. Documentation only. No new flights or changes to the original protocol. Next experimental work is Phase 2 sensor verification.

[Overview](README.md) / [Experimental design](experimental_design.md)

## 27 December 2026 | Step 1.7 analysis

**Step 1.7 analysis and Mac reproduction complete.** Review the scientific interpretation with Josh before finalizing conclusions for Franz. No further simulation is needed for this comparison.

- All 922 local tests passed in 269.134 seconds, including the previous 911 and 11 new analysis tests. Evidence is in regression_step1_7.txt and results/game_plan_3/phase1_analysis/analysis_review.zip.
- All eight output checksums verified. The script and Step 1.6 summary hashes matched. The five CSV tables, example records and report matched the workspace byte for byte. The chart differed in rendering across Matplotlib 3.11.2 and 3.10.8. The underlying tables matched exactly.
- Direct count on C1-C6 confirmed 1,111 C-B-only detections and 322 S3-only detections. C-B had more detections on all six corrupted maps. S3 minus C-B was -9.74 percentage points (95% seed-block interval -14.56 to -2.52). The 900 C-B vs C-A decision divergences produced only seven different binary detection outcomes, six favoring C-B and one favoring C-A. No claim of equivalence or generalization across landscapes follows.
- The analysis script is specific to this verified run and checks fixed counts and a worked example. Only the recorded decision prefixes and examples are used. Full flight trajectories are not in the analysis archive.

**Workspace implementation.** Added scripts/game_plan_3/phase1_analysis.py and unittests/test_phase1_analysis.py. Updated the scripts guide and this file. No experimental files were changed. See [local instructions](../../scripts/game_plan_3/README.md).

Analyzed the verified Step 1.6 exports. All 11 new tests, 74 Phase 1 tests and 185 available workspace tests passed (overlapping counts). The review ZIP contains report.md, five CSV tables, examples.json, detection.png and analysis_summary.json. The script uses 10,000 paired whole-seed bootstrap draws with seed 613. C0 is separate from C1-C6.

On C1-C6, S3 had 807 fewer detections than S2. The prespecified sequence gives -23 detections for C-A minus S2, +5 for C-B minus C-A and -789 for S3 minus C-B. First-attempt detections dropped by 988 and later detections increased by 199 for S3 relative to C-B. The interaction was +67.17 percentage points. Interpret on the fixed landscape and selected coordinates only. Report the differing effects under both eligibility rules.

## 27 December 2026 | Step 1.6 controlled execution

**Step 1.6 complete.** Git HEAD dba1fc592a4bca5feb94c42b856145e0d3c62031. All 911 tests passed in 274.499 seconds. The serial run under results/game_plan_3/controlled_20261227_174417 took 2,136.49 seconds. All source fingerprints matched the original plan. The archive audit confirmed 9,450 cases, 47,250 outcomes, 189,000 checkpoints and 47,250 paired comparisons, including 22,735 different choices. All pilot records matched. All 18,900 S2/S3 outcomes matched historical links and eight comparison fields. Full historical trajectories were not compared.

## 27 December 2026 | Step 1.5 integrated pilot

**Step 1.5 complete.**

- The Mac regression log `regression_step1_5.txt` shows all 906 tests passed in 268.401 seconds. All 900 previous tests and six new pilot tests were present.
- The Mac run at `results/game_plan_3/pilot_20261227_172332/` used Git HEAD `63366ca9b5947d2b202cb829f37bd25a7c9b2442`. Only Git HEAD differed from the saved Step 1.4 settings. All source fingerprints and both references to the plan checksum matched.
- Verified the checksums in both batch summaries in `pilot_review.zip`. Both runs used the same 46 cases as the workspace in the same order. All six outcome, checkpoint and divergence files matched the workspace byte for byte. All 92 pilot baseline checks passed on the eight archived fields. This is a pilot validation only.
- Stress batch 2.50 seconds, timing batch 9.95 seconds. The Mac projection is approximately 37 minutes serial and 190 MiB of raw exports. Prefer serial execution given the measured runtime. Allow extra time for setup and auditing. No pilot rows should be appended to the full comparison.

**Workspace implementation and earlier checks.** The runner and approved Step 1.4 plan are unchanged. Added `scripts/game_plan_3/phase1_pilot.py` and `unittests/test_phase1_pilot.py`. No additional dependencies. The helper runs only the selected cases and packages its outputs. The existing Step 1.4 workspace preparation was used with Python 3.12.16 and NumPy 2.3.5, based on 6a1957bb578386038bf326851a3a684229a0c19e with the research additions through Step 1.4.

- Fixed four stress cases before execution. C0_R017_C019_1000 checks a low-probability reference target. C1_R034_C054_1017 checks zero target-cell support. C2_R060_C077_1017 and C6_R020_C029_1017 check zero regional support. Seed 1017 misses the first three target attempts.
- Timing batch uses six other cases per map, selected without replacement by sorting case IDs on SHA-256 of `gp3-step15-v1/` plus the ID and taking the first six per map. Timing excludes archive loading, the separate stress cases, post-run auditing and ZIP creation. The serial projection multiplies measured timing batch seconds and uncompressed export sizes by 9450/42. This is a planning estimate for the same machine, not a performance study.
- The first workspace run completed 46 matched cases, 230 flights, 920 checkpoint rows and 230 paired diagnostics. All 92 historical S2/S3 checks passed on the eight archived fields. This does not verify each historical movement. There were 123 different choices and 107 identical observed sequences through termination, with no physical prefix mismatch. In C0_R017_C019_1000, decision 7 at distance 2568.32, S3 chose region 6 again while C-B excluded 6 and chose 17. Do not infer policy effectiveness from the pilot.
- Both workspace runs produced byte-identical outcomes, checkpoints and diagnostics. The timing batches took 19.87 and 17.79 seconds, projecting 1.24 and 1.11 serial hours and about 190 MiB of raw exports. All 58 Phase 1 tests passed, including six new checks, and all 169 tests available in the workspace passed.
- After moving the helper, all 6 pilot tests, 58 Phase 1 tests and 169 available workspace tests passed again. The existing Step 1.4 plan was accepted. Both batches matched the original run byte for byte across all ten batch files, including run configurations, case order and exports. Timing and projections vary. The helper and the new package markers under scripts are outside the fingerprinted directories.
- From the root, run the Phase 1 tests and `python -m scripts.game_plan_3.phase1_pilot`. The helper reads the existing local plan, writes a new timestamped directory under `results/game_plan_3/` and prints the path to `pilot_review.zip`. Retain the original plan and all archive files. A failed run leaves partial files for investigation.

## 27 December 2026 | Step 1.4 preparation and matched runner

**Step 1.4 complete.** Local checks passed, including 18 focused tests and all 900 regression tests in 271.687 seconds. The local plan matched the workspace cases.csv byte for byte. Both local file checksums passed. All 22 shared Python source hashes agreed. The Mac had two additional files, conventional_coverage.py and bayesian_updating.py. Local Python 3.11.18 and NumPy 2.4.6, Git HEAD 6f7e39d611e6e11ff4e2364b30539b8f106e90df. Keep the local plan for execution.

**Earlier workspace preparation.** Based on GitHub revision `6a1957bb578386038bf326851a3a684229a0c19e` plus the Step 1.2 and 1.3 packages. The new files are uncommitted.

- Added `adaptive_uav_sar/game_plan_3/phase1_inputs.py`, `adaptive_uav_sar/game_plan_3/phase1.py` and `unittests/test_phase1_execution.py`. Updated this log. No changes to the original simulator, historical files or Step 1.3 policies and diagnostics.
- Validated the supplied historical reference files under the extracted `phase6_reference_files/results/` tree. Exact configuration and audit checksums anchor the four CSV checks. The loader checks shape, type and content fingerprints for all nine arrays and uses the frozen archived priors and masks directly. Group B E0 aliases are counted once after checking that their source IDs and comparison values agree.
- Workspace preparation produced 9,450 cases including 8,100 corrupted cases, 18,900 historical S2/S3 reference outcomes and 47,250 planned outcomes across five policies. The five paired contrasts give 47,250 comparison records. The historical experiment has not been reproduced. No pilot or controlled flights have been executed.
- Python 3.12.16 and NumPy 2.3.5. The 18 new preparation and execution tests and 145 previously available tests passed. Only small synthetic fixtures exercised execution.
- Run `python -m adaptive_uav_sar.game_plan_3.phase1 prepare --results results --out results/game_plan_3/phase1_plan` from the repository root. Use a new output directory. Keep cases.csv, settings.json and summary.json together. Preparation reads the seven archive files and runs zero simulations.
- Later, the separate run command accepts a plan and explicit case IDs or the entire scope. It processes one matched case at a time. Each new run directory records settings, scalar outcomes, checkpoint metrics and first-divergence JSON lines. A summary is written last. Interrupted runs leave partial files and require a new directory. There is no automatic resume. The original plan can be used for disjoint case batches.
- The runner checks S2/S3 against eight historical fields. Distance differences above 1e-8 units, unequal discrete outcomes, unexpected terminations and mismatched physical prefixes stop the run. A pass for these fields alone does not establish complete trajectory equivalence.
- Checkpoint counts include events at the deadline and retain the last counts after stopping. The still_searching indicator is true only when the recorded flight continues beyond the deadline. Revisit counts include repeated selections even if the sweep is interrupted. First and later hits use all outcomes as the denominator. For a second opportunity after a miss, restrict to first_miss and count repeat_opportunity.
- Next, review local regression and preparation outputs. Step 1.5 will select pilot cases, check baseline reproduction and measure runtime and storage before choosing a full execution schedule.

## 27 December 2026 | Step 1.3 decision diagnostics

**Step 1.3 complete.** Josh ran all 17 diagnostic tests locally in 0.036 seconds. The full local suite passed 882 tests in 269.248 seconds with no failures, errors or skips. Comparing test names in `regression_step1_2.txt` and `regression_step1_3.txt` confirmed that all 865 previous tests ran and the only additions were the 17 diagnostics. The same plotting warnings and expected command-line validation messages appeared in both runs. The local Git revision was not captured in the log.

**Next is Step 1.4.** Verify the historical inputs in the execution environment and prepare the matched runner and exports. The pilot, controlled comparison and historical replication remain pending.

**Implementation baseline.** The base is GitHub revision `6a1957bb578386038bf326851a3a684229a0c19e` with the Step 1.2 package. These changes are uncommitted.

- Added `adaptive_uav_sar/game_plan_3/decision_diagnostics.py` and `unittests/test_phase1_diagnostics.py`. Updated this progress record. No simulator, original strategy or historical archive changes.
- Use `DecisionRecorder(name)` as the strategy with the matching simulator strategy name. After the run, call `summarize_flight(map_id, recorder, result)` before reusing the recorder. Keep the returned trace and release the full result. For each ordered pair in `PAIRS`, call `first_divergence(left, right)`. Save only the returned comparison for long-term analysis.
- The recorder delegates each decision once. Map identity, target and sensor seed are joined after the flight. Each trace retains public regional views and cumulative fingerprints of movements and observations. The case identifiers and prefix counts locate the preceding events on replay. Full cell histories are not copied into the trace.
- A paired record distinguishes a different choice, identical choices through termination and a physical mismatch requiring investigation. Mismatched inputs raise an error. Decision numbers start at 1. Scores include all neighbors. S2 uses its launch position for ranking. The deciding field compares the two chosen regions within each policy. A close score is flagged for review without changing the ranking. These records alone cannot establish which individual miss caused a change.
- Worked unit example on a 4 by 4 grid. C-A and C-B both select region 3. The two transit misses reduce the unnormalized mass of region 0 from 0.25 to 0.05 for C-B. Region 1 retains 0.20. After six observations, C-B selects 1 and C-A selects 0 at decision 2. This is a test fixture, not a historical result.
- Workspace checks on Python 3.12.16 with NumPy 2.3.5 passed 17 diagnostic tests, 17 control tests and 111 selected existing tests. No controlled comparison was run.

## 27 December 2026 | Step 1.2 complete

Josh ran the tests locally. The focused suite passed all 17 tests in 0.035 seconds. The full discovery run passed all 865 tests in 458.736 seconds, including the same 17 controls and 848 existing tests. No failures, errors or skips were reported. Evidence is in `regression_step1_2.txt` and the focused test output. The local Git revision was not recorded in the test log.

The command-line validation tests intentionally rejected invalid options. Matplotlib warned about future deprecation of `set_bad` in `plot_simulation.py`. This does not block Phase 1. No simulator changes were made during this review.

**Next is Step 1.3.** Record the first different regional choice for each paired flight. Check that enabling diagnostics leaves all physical outcomes unchanged. The controlled comparison and historical replication are still pending.

## 26 December 2026 | Steps 1.1 and 1.2

**Step 1.1 approved. Step 1.2 implemented and tested in a separate workspace.** Local integration and the full repository regression run are pending. No Phase 1 benchmark runs have started.

- Reviewed the simulator, strategy interfaces and historical experiment pipeline at GitHub revision `6a1957bb578386038bf326851a3a684229a0c19e`. The new code is an uncommitted addition. See [approved decisions](research_decisions.md).
- Added `adaptive_uav_sar/game_plan_3/__init__.py`, `controls.py` in that package and `unittests/test_phase1_controls.py`. Updated this file and the decision log. The existing simulator, strategy classes, historical runner and archives are unchanged.
- C-A and C-B require a full cycle. C-B reads the updated belief. C-C permits unrestricted repeats on the frozen belief. C-D is a test-only fixed ranking with updating enabled. The unrestricted updated configuration is checked against the original S3.
- Python 3.12.16 and NumPy 2.3.5. All 17 new tests and 111 existing tests from test_fixed_rank, test_adaptive_greedy, test_base_strategy, test_belief_integration and test_simulator passed. Two initial test fixtures were corrected for an observed target and seed 1017's first hit on attempt four.
- Read-only check of `phase6_reference_files.zip` under the archived results paths. Config and audit IDs agreed. The three provided input CSVs and analysis CSV matched their saved checksums. All nine shared array fingerprints matched. The archive contains 45 coordinates, 315 map-coordinate pairs and seeds 1000-1029. Group B E0 for S2 and S3 has 20,100 rows covering 18,900 unique cases including policy. Repeated labels for the same case share the same source episode. Historical results have not been replicated yet.
- No experiment output directory was created. Next, confirm the local regression results and proceed to Step 1.3 for first-divergence diagnostics. Input verification against the execution environment remains part of Step 1.4.

## 25 December 2026 | Planning checkpoint

**Phase 0 complete. Phase 1 ready to begin.** This checkpoint adds research documentation only. No Game Plan 3 implementation, validation runs or empirical findings are recorded.

| Phase | Status | Next evidence |
|---|---|---|
| 0 | Complete | [Decision log](research_decisions.md) |
| 1 | Ready | Code audit, matched controls and first differing decisions |
| 2 | Planned | Route-prefix and expectation checks |
| 3 | Reading list prepared | Expanded comparison matrix |
| 4 | Planned in parallel | Pilot maps and split checks |
| 5 | Planned | Validated H1-H4 and support comparisons |
| 6 | Planned | Paired results across landscapes |
| 7 | Planned | Locked comparison including learned scheduler |
| 8 | Planned | Transfer assessment and research summary |

## Original Phase 1 checklist

1. Trace [policy inputs](../../adaptive_uav_sar/search_strategies/base_strategy.py), [ranking](../../adaptive_uav_sar/search_strategies/region_ranking.py), [S2](../../adaptive_uav_sar/search_strategies/fixed_rank.py), [S3](../../adaptive_uav_sar/search_strategies/adaptive_greedy.py), [simulation](../../adaptive_uav_sar/simulation/simulator.py) and [belief updates](../../adaptive_uav_sar/belief_map_updating/belief_integration.py). Identify existing tests, strategy registration and any hard-coded policy lists.
2. Locate the historical target registry and configuration. Distinguish locally archived inputs from repository files. Check exact identities before claiming reproduction.
3. Implement the smallest isolated changes needed for C-A, C-B, C-C and decision tracing. Add C-D as a test. Preserve existing strategy interfaces where possible.
4. Validate on small cases before the historical comparison. Record discrepancies and their resolution. Keep all outputs separate from Game Plan 2.

## Recording future work

For each checkpoint, record date, code revision, changed files, tests actually run and their outcomes, experiment inputs and output locations, unresolved issues and the next action. Distinguish code written from checks passed and experiments completed.
