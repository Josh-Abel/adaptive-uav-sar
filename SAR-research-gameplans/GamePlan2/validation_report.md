# Phase 5 - Simulator validation report

**Project:** Recovery from incorrect initial probability maps in UAV search and rescue, with Prof. Franz Kurfess  
**Game plan:** 2  
**Review date:** 2026-12-10  
**Status:** Recommended for closure; no additional Phase 5 implementation identified for the initial synthetic pilot.

## 1. Purpose and scope

Validate the single-UAV closed-loop simulator before systematic experiments comparing fixed corrupted-prior search (S2) with adaptive Bayesian search (S3), using S1 as the correct-prior reference. Phase 4 already incorporated extensive component, integration, regression and controlled scenario testing. This report records that evidence rather than repeating the same tests.

## 2. Regression evidence

| Item | Recorded result |
|---|---|
| Full local regression (Step 17.6) | 381 tests passed |
| Runtime | 7.404 seconds |
| Failures / errors | 0 / 0 |
| unittest outcome | OK |
| Nonblocking warning | Matplotlib `set_bad` pending deprecation |

Source: `regression_step17_6.txt`. Step 17.6 also recorded a separate reconstructed-package run of 29 runner tests in 7.140 seconds; this is not the full regression. No new Python changes were made in Step 17.6.

## 3. Validation coverage

| Requirement | Existing evidence | Assessment |
|---|---|---|
| Bayesian correctness and lazy normalization | Detection model equivalence tests; `test_sequential_updates`, `test_full_mission_bayesian_replay`, `test_bayesian_replay_terminal_observations` | Covered |
| Zero support, flooring and impossible observations | Probability support suite; `test_floor_once`, `test_impossible_observation` | Covered |
| Motion, budget, sensing and termination | `test_mission_consistency_across_strategies`, `test_mission_consistency_terminal_outcomes`, exact-budget and deterministic detection tests | Covered |
| Fixed and adaptive policy behavior | `test_fixed_prior`, `test_adaptive_replans`, immediate revisits and policy suites | Covered |
| No privileged target information in policy decisions | `test_decision_boundaries`, `test_hidden_target_independence` | Covered within policy interface |
| Obstacles and unreachable targets | A* and BFS suites; `test_fixed_and_adaptive_skip`, `test_independent_masks_and_unreachable_target` | Covered |
| Fair matched trials | `test_matched_inputs`, `test_corruption_once`, `test_target_from_truth`, `test_floor_and_uniform` | Covered |
| Seed reproducibility and exports | `test_reproducibility`, `test_reproducible_reuse`, `test_export`, `test_mask_cli_export` | Covered for single trials |
| Plotting and recorded histories | Visualization suite; `test_all_real_exports`, `test_snapshot_logging_does_not_change_missions` | Covered for tested settings |

## 4. Controlled sanity checks

Step 17.6 recorded 27 fresh strategy episodes across five scenarios, in addition to unit tests. The obstacle-free spatial displacement trials used a 100 x 100 map, 5 x 5 regions, distance budget 20,000, detection probability 0.8 and target/corruption/sensor seeds 42/43/44.

| Control | Recorded behavior |
|---|---|
| No corruption (alpha = 0) | S1, S2, S3, S5 and S7 detected at distance 2481.32 |
| Mild displacement (alpha = 0.1) | S2 and S3 detected at 3787.52 and 4618.31 respectively |
| Strong displacement (alpha = 0.5) | S2 detected at 7946.93; S3 exhausted its budget with zero initial target support |
| Probability floor (alpha = 0.5) | S5 restored support; coverage increased relative to S3 in the open-grid trial, but neither detected |
| Obstacle-aware trial | All six implemented conditions ran; S3/S5 exhausted budget and S1/S2/S4/S7 detected |
| Deliberately unreachable target | All six conditions failed to detect, retained unreachable probability and respected budget/masks |

These observations are diagnostic, not statistical conclusions. An incorrect prior can exclude the true target; multiplicative negative Bayesian updates cannot restore zero support. Flooring restores support but does not guarantee detection.

## 5. Remaining work and limitations

- Phase 6: implement or organize batch matched trials, vary target/corruption/sensor seeds according to a documented design, aggregate success and distance-to-detection with failures handled explicitly, and quantify uncertainty. Record code version and scenario parameters.
- S6 conventional coverage is not implemented; it is not required for the initial S1/S2/S3 pilot. Full history serialization, SAREnv dataset integration, RL/HRL and multi-UAV work remain deferred.
- The provided regression was run under the earlier `my_experiments` layout. Current documentation uses `adaptive_uav_sar`; a fresh regression in the renamed repository is not evidenced here. Rerun before relying on the migrated package if not already done.
- The original plan exists as a chat, not a standalone specification. This review uses the documented research assumptions and strategy specification, implementation checkpoint, regression log and the supplied simulator and runner test sources. Other component assertions were not independently inspected, and tests were not rerun for this report.
- Matplotlib warning remains nonblocking; full-size animation and MP4 export were not validated in Step 17.

## 6. Closeout recommendation

Phase 5 is sufficiently covered by Phase 4 for the initial synthetic pilot. No duplicate unit tests or new production code are recommended solely for this phase. Mark Phase 5 complete upon researcher acceptance and proceed to Phase 6. This is simulator validation under the documented assumptions, not validation against real-world SAR operations or proof that Bayesian search outperforms the fixed policy.

## Evidence reviewed

- `implementation_progress.md` (Phase 4, Steps 14-17)
- `regression_step17_6.txt` (full local regression)
- `test_simulator.py` and `test_run_simulation.py` (supplied test source)
- `simulation_assumptions.md`, `search_strategies.md`
- Code documentation `04-simulation.md` through `10-development.md`
