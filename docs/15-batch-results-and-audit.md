# 15 - Batch results, benchmarking and audit

[Documentation home](README.md) | [Batch execution](14-batch-execution.md) | [Result metrics](09-results.md)

After a batch finishes, the SQLite database contains the physical simulations. The analysis layer restores the original research conditions without running them again. Use this page to understand the resulting files, benchmark the infrastructure and verify a completed pilot.

## 1. Export existing results

```bash
python -m adaptive_uav_sar.run_experiments export \
  --output-dir results/phase6_pilot_execution
```

For the existing completed pilot, the default `exports/` directory already exists. Inspect it directly or specify a fresh `--export-dir results/pilot_export_copy`. Export refuses to overwrite an existing destination and does not run simulations or recover attempts. It takes the coordinator lock, verifies the archive and database, stages the CSVs, and publishes the summary last as a completion marker. If a hard crash interrupts publication, do not assume an incomplete export is valid.

| File under `exports/` | Purpose | Completed pilot rows (excluding header) |
|---|---|---:|
| `episode_results.csv` | Canonical identity, scalar results and simulation/extraction times | 6,654 |
| `analysis_results.csv` | Original research requests and reconstructed outcomes | 22,380 |
| `execution_status.csv` | Every selected canonical episode and durable status | 6,654 |
| `histories/belief_diagnostics.csv` | One row per compact physical checkpoint | 55,473 |
| `histories/region_history.csv` | One row per physical region visit | 48,819 |
| `export_summary.json` | Scope, completion counts and SHA-256 digests of all five CSVs | One object |

The physical table includes the original episode-plan columns followed by `SUMMARY_FIELDS`, `simulation_seconds` and `extraction_seconds`. Status uses the original episode-plan columns plus `execution_status`. The analysis table retains all manifest columns and appends `ANALYSIS_FIELDS`. Each history includes `episode_id`, zero-based `ordinal`, `belief_is_operational` and the respective dataclass fields. See [results](09-results.md) for individual metric definitions and [manifest](13-experiment-manifest.md) for plan columns.

## 2. Reconstruct the requested conditions

Suppose S5 with E0 uses the same canonical execution as S3. S5's requested strategy and epsilon must remain intact. The verified physical outcome and histories are shared. Similarly, S1 under different corruption labels shares a correct-prior physical episode, but each request keeps its own map diagnostics.

| Owner | Example fields |
|---|---|
| Original manifest | `request_id`, `group`, `requested_label`, `strategy`, `corruption_id`, `epsilon_id`, `epsilon`, `sensor_seed`, `source_episode_id` |
| Physical episode plan | `canonical_strategy`, `canonical_corruption_id`, `canonical_epsilon_id`, `canonical_epsilon`, `canonical_request_count` |
| Requested policy | `prior_type`, `uses_probability_for_selection`, `updates_belief`, `belief_is_operational`, `uses_corrupted_prior` |
| Requested map | `scenario_whole_map_tv`, `corruption_seed`, `cell_probability_ratio`, `region_probability_ratio`, `map_*` information metrics |
| Requested pre-floor prior | `pre_floor_zero_support_count`, `pre_floor_target_probability` (corrupted prior when used, otherwise initialized baseline prior) |
| Physical result | `success`, `termination_reason`, `distance_traveled`, `distance_to_detection`, coverage, recovery and operational belief metrics |
| Execution store | `execution_status`, `result_available` |

`analysis_reconstruction.py` defines the precise field inventories (`PHYSICAL_FIELDS`, `POLICY_FIELDS`, `SUMMARY_FIELDS`, `MAP_METRICS`, `ANALYSIS_FIELDS`). It validates direct links, uniqueness, request fanout and availability before returning reconstructed records. `map_*` includes pre-floor entropy, zero counts, entropy change, Jensen-Shannon divergence, lost reference mass, regional Spearman and TV. Undefined ratios remain missing. Canonical execution timings belong to the physical dataset, not the reconstructed requests.

A selected but incomplete episode still has a row in `execution_status.csv` and every associated request appears in `analysis_results.csv`, with `result_available=False` and empty physical outcomes. Unselected requests are omitted entirely. Distinguish `status=planned` in the immutable manifest from `execution_status` in the execution store. A completed budget-exhausted search has `result_available=True`, `success=False`, and an empty detection distance. Missing detection distance does not mean zero distance.

## 3. Join the datasets

```mermaid
flowchart TD
    A[analysis_results: request_id] -->|source_episode_id| P[episode_results: episode_id]
    P -->|episode_id| B[belief_diagnostics: episode_id and ordinal]
    P -->|episode_id| R[region_history: episode_id and ordinal]
    S[execution_status: episode_id] --> P
```

For a complete dataset, each request maps to exactly one physical result. Several requests can refer to the same result, including across labels, groups or baseline strategies. Histories are not copied per request. Example using pandas (install the optional analysis dependencies if needed):

```python
from pathlib import Path
import pandas as pd

p = Path('results/phase6_pilot_execution/exports')
analysis = pd.read_csv(p / 'analysis_results.csv')
physical = pd.read_csv(p / 'episode_results.csv')
belief = pd.read_csv(p / 'histories/belief_diagnostics.csv')
regions = pd.read_csv(p / 'histories/region_history.csv')

assert physical['episode_id'].is_unique
assert analysis['request_id'].is_unique
request = analysis.iloc[0]
eid = request['source_episode_id']
checkpoints = belief.loc[belief['episode_id'].eq(eid)].sort_values('ordinal')
visits = regions.loc[regions['episode_id'].eq(eid)].sort_values('ordinal')
```

Filter by the requested strategy, corruption, epsilon and group in the analysis table, not by canonical labels. When comparing S2 and S3, match the intended experimental conditions, including target coordinate and seed. Do not pool overlapping groups or treat reused outcomes as independent samples. The target-selection design is purposive, not a random sample of real SAR missions. S6's belief is a non-operational placeholder: keep its physical results but exclude its belief measures from posterior-learning analyses. Statistical aggregation and inference remain separate from this exporter.

## 4. Benchmark the execution infrastructure

```bash
python -m adaptive_uav_sar.experiments.benchmark \
  --manifest-dir results/phase6_pilot_manifest \
  --output-dir results/example_benchmark \
  --sizes 21 60 200 --workers 1 2 4
```

Use a new directory. The benchmark selects nested deterministic subsets (sampling seed 6209) across physical strategy/corruption/epsilon strata. The CLI limits validation sizes to 1-200 and worker counts to 1-8. The 60- and 200-episode subsets cover all 58 populated physical strata in the original pilot. The full nine-configuration benchmark executes 843 validation episodes representing 200 distinct physical IDs. These are independent infrastructure checks, not additional pilot data.

The tool times run, export and completed-batch resume, samples process-tree RSS, measures directory sizes, computes ordered scientific digests and compares scientific/export checksums across worker configurations. It writes `benchmark_plan.json`, `benchmark_report.json`, per-run directories and logs. The report includes population-weighted workload projections based on sampled strata. Sampled RSS can double-count shared pages and miss short peaks; projections are approximate and startup costs need not scale linearly.

The original 200-episode benchmark measured batch elapsed times of 4.052 s (1 worker), 4.970 s (2), and 4.237 s (4). All scientific comparisons matched. Serial was selected for the pilot because it was fastest on these measured scopes and used less memory. The projected serial batch time was 135.47 s, versus 146.83 s measured for the full pilot.

## 5. Audit the completed pilot

```bash
python -m adaptive_uav_sar.experiments.pilot_audit \
  --output-dir results/phase6_pilot_execution \
  --benchmark-report results/step6_10_9_benchmark/benchmark_report.json \
  --report results/phase6_pilot_audit.json
```

The original report already exists after a successful audit. Use another new report filename outside the execution directory if verifying again. The optional benchmark report provides independent earlier execution digests; without it, the benchmark comparison is omitted. The audit requires a full-pilot scope and default `exports/` files. It locks the directory, verifies archived inputs and shared maps, checks SQLite integrity and foreign keys, validates every completed episode and its compact histories, checks scientific invariants and compares actual file digests. It regenerates the CSVs in temporary storage and verifies the same hashes. The original database is opened in query-only mode during record verification; no simulation or recovery is invoked. A failed check prevents a passing report.

## 6. Recorded pilot milestone

The final local regression passed all 817 tests in 265.406 seconds. The audit report records:

| Measure | Observed value |
|---|---:|
| Physical episodes completed | 6,654 |
| Analysis requests reconstructed | 22,380 |
| Completed execution attempts | 6,654 |
| Infrastructure errors / interrupted attempts | 0 |
| Target detected | 6,492 |
| Budget exhausted | 162 |
| Physical workload detection fraction | 97.57% |
| Batch elapsed time | 146.826 s |
| Throughput | 45.319 episodes/s |
| Total logical artifact size | 141,530,426 bytes |
| Benchmark configurations matched | 9 |
| Simulations executed by audit | 0 |

The pilot used a clean working tree at commit `14c7ac86bb89d180cd9272cf7fb06aa5d3e54442`, Python 3.11.18, NumPy 2.4.6, macOS 15.0.1 ARM64, one worker. The scientific fingerprint is:

```text
e5e6f17859702f08e201cefd2063dd1300340684009548ec47e977030d25d8d9
```

The report verifies all five CSV digests and exact scientific agreement with earlier 21-, 60- and 200-episode benchmark subsets across three worker configurations. These subsets are nested, so they represent 200 distinct independently repeated physical conditions, not 281 distinct ones.

The audit is a consistency check, not an independent replay of all 6,654 simulations. Regenerated exports use the same validated reconstruction code. A passing audit does not establish real-world validity or prove adaptive strategies are better. The 97.57% figure is for the deduplicated physical workload, not a balanced estimate across strategies or the full reconstructed dataset. Preserve the original execution directory, benchmark report, audit JSON and regression logs. For the research protocol and milestone evidence, see [Game Plan 2](../SAR-research-gameplans/GamePlan2/).

## 7. Completed controlled audit

| Measure | Controlled result |
|---|---:|
| Physical episodes | 66,540 |
| Reconstructed requests | 223,800 |
| Detection / budget exhaustion | 62,378 / 4,162 |
| Errors / interruptions | 0 / 0 |
| Belief checkpoints | 745,388 |
| Region history records | 678,848 |
| Artifact bytes | 1,635,805,276 |
| Exact pilot overlap | 6,654 physical episodes |
| Audit simulations | 0 |

The original audit passed at clean execution commit `b5bdd586f87f40780265a6ee9368e89f835cc781`. The command below records how it was generated; use a fresh report filename only if verification is needed.

```bash
python -m adaptive_uav_sar.experiments.controlled_audit \
  --output-dir results/phase6_controlled_execution \
  --pilot-manifest-dir results/phase6_pilot_execution/inputs \
  --pilot-audit-report results/phase6_pilot_audit.json \
  --report results/phase6_controlled_audit.json
```

The audit verifies durable records, SQLite integrity, scientific invariants, all five CSV hashes, regenerated exports and exact pilot overlap. It is not independent replay of every episode. Preserve the original controlled and pilot artifacts. The physical workload rate of 93.75% is not a balanced strategy estimate. The analysis separately identified 690 region coverage failures, 930 cell coverage failures and 2,542 sensor failures. See [statistical analysis](16-statistical-analysis.md) for the matched inference workflow.
