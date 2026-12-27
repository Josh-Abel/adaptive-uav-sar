# Implementation progress

[Overview](README.md) / [Experimental design](experimental_design.md)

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
