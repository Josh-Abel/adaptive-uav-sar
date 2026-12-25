# Implementation progress

[Overview](README.md) / [Experimental design](experimental_design.md)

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

## Next task | Phase 1

1. Trace [policy inputs](../../adaptive_uav_sar/search_strategies/base_strategy.py), [ranking](../../adaptive_uav_sar/search_strategies/region_ranking.py), [S2](../../adaptive_uav_sar/search_strategies/fixed_rank.py), [S3](../../adaptive_uav_sar/search_strategies/adaptive_greedy.py), [simulation](../../adaptive_uav_sar/simulation/simulator.py) and [belief updates](../../adaptive_uav_sar/belief_map_updating/belief_integration.py). Identify existing tests, strategy registration and any hard-coded policy lists.
2. Locate the historical target registry and configuration. Distinguish locally archived inputs from repository files. Check exact identities before claiming reproduction.
3. Implement the smallest isolated changes needed for C-A, C-B, C-C and decision tracing. Add C-D as a test. Preserve existing strategy interfaces where possible.
4. Validate on small cases before the historical comparison. Record discrepancies and their resolution. Keep all outputs separate from Game Plan 2.

## Recording future work

For each checkpoint, record date, code revision, changed files, tests actually run and their outcomes, experiment inputs and output locations, unresolved issues and the next action. Distinguish code written from checks passed and experiments completed.
