# 14 - Batch execution

[Documentation home](README.md) | [Experiment manifest](13-experiment-manifest.md) | [Batch results and audit](15-batch-results-and-audit.md)

Use the batch runner when you want to execute a saved research plan rather than manually construct individual trials. The simulator still runs one physical search at a time. The batch layer manages which episodes run, their identities, durable results, recovery and optional parallel workers.

## 1. Start from a saved plan

The nine manifest files describe the research experiment. They remain unchanged even after execution. The pilot plan has 22,380 analysis requests linked to 6,654 canonical physical episodes; the controlled plan has 223,800 requests linked to 66,540 episodes. A canonical episode represents a unique execution under the approved equivalence rules, not necessarily a unique requested strategy label.

From the repository root, activate the same Python environment used to prepare the plan:

```bash
python -m adaptive_uav_sar.run_experiments validate \
  --manifest-dir results/phase6_pilot_manifest
```

`load_manifest()` checks the eight archived file hashes, strict JSON/schema, simulator compatibility, regenerated scenarios and effective input identities. It reconstructs the plan using archived verification evidence, then verifies the deterministic manifest exports against the saved bytes. No search missions or witness replays are executed during validation.

A different numerical environment or changes to fingerprinted simulator files may make an archive incompatible. Restore the appropriate source and environment when reopening a run. For a deliberately changed experiment, generate a new verified manifest. Do not rewrite archived hashes to force compatibility.

## 2. Execute a validation subset

```bash
python -m adaptive_uav_sar.run_experiments run \
  --manifest-dir results/phase6_pilot_manifest \
  --output-dir results/example_batch \
  --limit 21 --workers 1
```

Use a new directory. `--limit` selects the first N canonical IDs in lexicographic order; it is deterministic but not necessarily representative. For representative validation, use the benchmark tool described on [page 15](15-batch-results-and-audit.md). To specify a custom subset, repeat `--episode-id` with actual IDs from `episode_plan.csv`. Explicit ID order is preserved. Select distinct IDs only.

| Command | Arguments | Effect |
|---|---|---|
| `validate` | `--manifest-dir PATH` | Verify archived inputs, no simulations |
| `run` | `--manifest-dir PATH --output-dir PATH` and exactly one scope | Create and execute a fresh batch |
| `resume` | `--output-dir PATH` | Reopen the original scope and finish eligible work |
| `status` | `--output-dir PATH` | Audit durable state and report counts, no recovery or simulations |
| `export` | `--output-dir PATH` | Export selected results, no simulations |

Fresh run scopes are `--limit N`, one or more `--episode-id ID`, or `--all`. The first two must be nonempty proper subsets. `--all` is supported for pilot and controlled manifests; full extended-schedule execution remains blocked. Run and resume accept positive `--workers` (default 1) and `--continue-on-error`. Resume also accepts `--retry-errors`. Export optionally accepts `--export-dir PATH` to choose a new destination. Use `python -m adaptive_uav_sar.run_experiments COMMAND --help` for argument details.

## 3. Full pilot execution

The original pilot has already completed and been audited. The following command documents how it was launched; it is not a request to rerun it.

```bash
python -m adaptive_uav_sar.run_experiments run \
  --manifest-dir results/phase6_pilot_manifest \
  --output-dir results/phase6_pilot_execution \
  --all --workers 1
```

A full run uses the entire validated canonical scope and is labeled `full_pilot`. Subsets are labeled `validation_only`. There is no automatic import of prior validation results. The pilot uses sensor seeds 1000-1002, a 100 by 100 grid, 25 regions, a 20,000 cell-unit budget and P_D=.8. The configuration comes from the plan, not additional CLI strategy or sensor overrides. Full posterior snapshots and entropy logging were disabled; compact checkpoints and region visits were retained.

Progress is reported periodically (every 100 finished attempts for full scope), but individual committed results are durable immediately. The CLI exits successfully only when all selected physical episodes are completed. A scientific failure to detect is still a completed episode.

## 4. What happens inside the runner

```mermaid
sequenceDiagram
    participant C as Coordinator
    participant D as SQLite ResultStore
    participant E as EpisodeExecutor
    participant S as Simulator
    C->>D: begin_episode(id)
    D-->>C: attempt number
    C->>E: execute(id)
    E->>S: run_prepared_trial with one canonical strategy
    S-->>E: SimulationResult
    E-->>C: EpisodePayload
    C->>D: commit_episode(payload, attempt)
    D-->>C: Atomic result + histories + completed status
```

The executor selects the already prepared scenario, explicit target, sensor seed, strategy and epsilon for that episode. It uses a fresh policy and simulation state, validates the returned result identity, extracts scalar summaries and compact histories, and discards the full live simulation result. `EpisodePayload` is frozen and contains no full map snapshots or trajectory arrays.

With `--workers 1`, the coordinator executes episodes itself. With two or more workers, `parallel_execution.py` uses `ProcessPoolExecutor` with the `spawn` context. Each worker validates the archived manifest once during initialization and reuses its own prepared scenarios. Work is assigned dynamically, with at most one outstanding task per worker. The coordinator is the only SQLite writer. The number of workers does not change scientific settings or seeds. Completion order and performance timings may differ.

## 5. Files and durable status

```text
results/example_batch/
    inputs/                    # exact nine archived manifest files
    scenarios/shared_maps.npz   # deduplicated immutable map and mask arrays
    execution_config.json      # scope, identity, worker configuration, provenance
    execution.sqlite3          # authoritative execution records
    execution.log              # JSON-lines progress and attempt events
    execution_summary.json     # derived aggregate progress and timings
    coordinator.lock           # persistent advisory lock file
    exports/                   # created on explicit export
```

The configuration stores the original worker count, Git commit/dirty status when available, Python/NumPy/platform information, manifest and compatibility identities and the shared-map inventory/checksum. Identical arrays are stored once. Keep the execution directory together rather than treating individual CSV files as a complete experiment archive.

SQLite contains `run_metadata`, `episode_status`, `execution_attempts`, `execution_errors`, `episode_results`, `belief_diagnostics` and `region_history`. Foreign keys and unique keys enforce identity and attempt relationships. Result summaries and ordered history rows are committed in the same transaction as the completed status. An interrupted or failed transaction cannot create a completed episode with partial histories. The store checks scope, identities, history counts and attempt consistency on reopen.

| Execution status | Meaning |
|---|---|
| pending | Not yet claimed |
| running | Attempt claimed but no final committed outcome |
| completed | Scientific termination and compact histories committed |
| interrupted | Previous running attempt recovered without a committed result |
| error | An execution exception was recorded |

Do not confuse these with simulator termination reasons (`detected`, `budget_exhausted`, etc.). `execution_summary.json` is derived; the database is authoritative.

## 6. Interruptions and recovery

If an execution stops, retain its directory. Use:

```bash
python -m adaptive_uav_sar.run_experiments status --output-dir results/example_batch
python -m adaptive_uav_sar.run_experiments resume \
  --output-dir results/example_batch --workers 1
```

Resume validates the archived inputs, maps, scope and completed records before recovering unfinished running attempts. Completed episodes are never replayed. Pending and interrupted episodes run with their original canonical seeds and settings. There is no mid-episode checkpoint; an unfinished episode starts over. Attempt history is retained.

The default is fail-fast. An ordinary episode exception is recorded separately from scientific outcomes. Inspect the error before retrying; `resume --retry-errors` allows an explicit retry, while `--continue-on-error` permits other eligible episodes to continue. Persistence and process-pool failures stop the batch rather than pretending to be ordinary search outcomes. On graceful interruption, queued tasks are cancelled where possible and running tasks may finish before workers shut down. Results not committed remain recoverable. A partially initialized execution directory may need manual investigation; resume does not silently repair it.

The coordinator uses a nonblocking exclusive POSIX advisory lock (`fcntl`). Status, export, audit and resume reject an active cooperating coordinator. The OS releases the lock when the process exits; the file itself should not be deleted to bypass locking. Native Windows batch coordination is not supported by this lock implementation.

## 7. Next steps

Use [batch results and audit](15-batch-results-and-audit.md) for export commands, the schema and statistical interpretation. The [API reference](11-api-reference.md) documents the programmatic interfaces. The completed pilot's protocol and implementation history remain in [Game Plan 2](../SAR-research-gameplans/GamePlan2/).

## 8. Full controlled execution (completed)

The following commands document the approved controlled launch. Do not run them over the existing audited experiment. A new manifest or execution requires a fresh directory and deliberate authorization.

```bash
python -m adaptive_uav_sar.run_experiments validate \
  --manifest-dir results/phase6_controlled_manifest
python -m adaptive_uav_sar.run_experiments run \
  --manifest-dir results/phase6_controlled_manifest \
  --output-dir results/phase6_controlled_execution \
  --all --workers 1
```

Full controlled scope is labeled `full_controlled`. Seeds 1000-1029 use the same scientific protocol as the pilot. All 66,540 physical episodes completed in one invocation, with zero errors or interruptions. Runtime was 2,242.599 seconds (29.671 episodes/s). Preserve the execution directory, exports and audit. See [batch results and audit](15-batch-results-and-audit.md) and [statistical analysis](16-statistical-analysis.md) for the next workflow.
