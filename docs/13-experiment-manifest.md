# 13 - Experiment matrix and manifest

[Documentation home](README.md) | [Experiment preparation](12-experiment-preparation.md)

Imagine comparing two search strategies with exactly the same prior, target and sensor seed. Now repeat that comparison across several research questions, some of which ask for the same simulation. Running that simulation again would give no new information. Step 6.9 turns the questions into a complete experiment plan and checks which executions can safely be shared.

The preparation layer in [page 12](12-experiment-preparation.md) creates the maps, classifies regions and selects targets. The manifest layer builds the requested comparisons from those inputs. It does not run the full pilot. The completed batch execution layer consumes the saved plan; see [batch execution](14-batch-execution.md).

## Generate the pilot plan

From the repository root, with the Python environment active:

```bash
python -m adaptive_uav_sar.experiments.manifest \
  --seed-schedule pilot \
  --output-dir results/phase6_pilot_manifest
```

Use a new output directory. The command prepares the seven maps, constructs the matrix, verifies proposed reuse and exports nine files. It runs a small number of representative verification simulations (28 for the current pilot), not the 6,654 planned pilot episodes. No search-performance results are written.

The individual stages can also be inspected separately:

```bash
python -m adaptive_uav_sar.experiments.matched_targets
python -m adaptive_uav_sar.experiments.experiment_matrix --seed-schedule pilot
python -m adaptive_uav_sar.experiments.episode_identity --seed-schedule pilot
```

The matched-target and matrix commands do not run missions. The episode-identity command runs the representative equivalence checks. The manifest command performs the same checks again when building a fresh plan. There is no need to run all four commands just to generate the manifest.

## 1. Define the study settings

`experiment_config.py` centralizes the settings shared by preparation, planning and execution. The synthetic reference map is 100 by 100 cells, partitioned into 25 regions. The UAV starts at `(50, 50)`, with a distance budget of 20,000 cell units, single-cell detection probability 0.8, lawnmower sweeps and sensing during transit. Adaptive policies can update the belief during transit. The probability cutoff is disabled and the current maps have no blocked cells. Full belief snapshots, plots and animations are off for the planned study; scalar checkpoints and region histories are retained. Entropy logging is optional (`--log-belief-entropy`). See [simulation assumptions](../SAR-research-gameplans/GamePlan2/simulation_assumptions.md) for the broader model.

| Corruption | Family | Requested severity (alpha) |
|---|---|---:|
| C0 | Identity control (wrap displacement) | 0 |
| C1 | Wrap displacement | 0.10 |
| C2 | Wrap displacement | 0.50 |
| C3 | Incorrect confidence | 0.25 |
| C4 | Incorrect confidence | 0.75 |
| C5 | Incorrect relative weighting | 0.50 |
| C6 | Incorrect relative weighting | 1.00 |

These are the configured severity parameters, not interchangeable units of actual map error. The achieved corruption and information metrics are saved separately. The weighting cases use `max_tv`, a 5 by 5 partition and two selected regions; the configured corruption seed is 43. Confidence corruption preserves zero support. See [page 12](12-experiment-preparation.md) for how the maps and target categories are derived.

The same sensor-seed schedule is used for matched conditions. Schedules are nested, so expanding the experiment does not change the seeds already used in the pilot.

| Schedule | Seeds (inclusive) | Repetitions per condition |
|---|---|---:|
| Pilot | 1000-1002 | 3 |
| Controlled | 1000-1029 | 30 |
| Extended | 1000-1099 | 100 |

Matched seeds align the random draws at corresponding target-cell visits. They do not imply that different strategies visit the target at the same time or the same number of times. A different sensor seed always represents a different physical episode.

## 2. Match target coordinates across corruptions

The initial target selection records where each target came from. Of the 42 possible corruption/scenario pairs (seven maps and six target labels), 21 are available in the current protocol. Three distance-percentile selections per available pair give 63 selection occurrences. A coordinate can appear under several corruptions. Collapsing these occurrences by coordinate gives 45 distinct physical targets.

`matched_targets.py` evaluates every one of the 45 coordinates on every corruption, producing 315 map-target pairs. This allows the effect of changing the prior to be studied with a fixed physical target. Recompute the eligibility labels from the map being evaluated; do not simply copy the label under which the coordinate was originally selected.

For example, a coordinate selected as T1 on C0 may be T2 on another map or have no applicable label there. Keep the following separate:

- **Selection provenance:** which corruption, scenario and requested distance percentile originally selected the coordinate.
- **Actual eligibility:** all labels the coordinate satisfies in the current pre-floor map; the set can be empty or contain several labels.
- **Requested analysis label:** which scenario category a particular request represents. Group A retains its original selected label; Groups B and C expand the current eligibility labels, or use `unlabeled` when none applies.

The 315 matched pairs include 19 unlabeled pairs and 20 pairs with multiple labels. Counts of individual label memberships can therefore exceed the number of matched pairs. All coordinates remain physically valid and reachable, with positive reference mass, even when they have no scenario label in a particular corrupted map.

## 3. Build the experiment matrix

An analysis request is one entry in the research plan. It specifies the group, corruption, target, requested label, strategy, floor setting and sensor seed, together with the original distance percentile for Group A. It is not necessarily a new simulation.

| Group | Research purpose | Target scope | Strategies |
|---|---|---|---|
| A | Scenario-specific comparisons | Original 63 selection occurrences | S1-S7 |
| B | Matched corruption comparisons | All 315 map-target pairs | S1-S7 |
| C | Support/floor sensitivity | All 315 map-target pairs | S2, S3, S5, S7 |

Group C includes S2 and S3 as zero-floor controls. The group does not introduce physical conditions outside Group B. Neither does Group A.

Only S5 and S7 are run at nonzero floor settings. The other strategies use E0. The floor redistributes a specified total probability mass to valid zero-probability cells (see [belief and sensing](05-belief-and-sensing.md)); it is applied once by the simulator, not twice by preparation and execution.

| Epsilon ID | Value |
|---|---:|
| E0 | 0 |
| E1 | 0.01 |
| E2 | 0.05 |
| E3 | 0.10 |

T1, T3a and T3b request all four levels for S5/S7. T2, T4, T5 and unlabeled pairs request E0 and E1 only. For overlapping labels, the physical condition set uses the union of applicable epsilon levels, but each analysis label keeps its own permitted grid. For example, a pair satisfying both T1 and T2 can request E3 for T1, not for T2.

`experiment_matrix.py` expands the approved settings and target registry into immutable `ExperimentRequest` records. A named condition is the tuple `(corruption_id, position, strategy, epsilon_id, sensor_seed)`. Several requests can share that tuple because of overlapping labels or group membership. In the pilot, Group A has 2,097 requests, Group B has 11,649 and Group C has 8,634. Together they give 22,380 requests, with 11,109 distinct named conditions.

## 4. Verify which conditions can share an execution

`episode_identity.py` only applies the eight approved equivalence rules. It does not merge arbitrary simulations because their observed outcomes happen to match.

| Rule | Approved reuse | Pilot requests eliminated |
|---|---|---:|
| R1 | Repeated named conditions across analysis groups and labels | 11,271 |
| R2 | S5 at E0 uses the same inputs and policy as S3 | 945 |
| R3 | S7 at E0 uses the same inputs and policy as S2 | 945 |
| R4 | S1 (correct-prior baseline) across corruption maps, for the same target and seed | 810 |
| R5 | S4 (uniform adaptive baseline) across corruption maps, for the same target and seed | 810 |
| R6 | S6 (geometric coverage baseline) across corruption maps, for the same target and seed | 810 |
| R7 | S3 on C0 uses the correct prior and same policy as S1 | 135 |
| R8 | Nonzero floor on a map without valid zero-probability cells, only if exact initialized inputs match | 0 |
| Total | | 15,726 |

The savings are counted in a fixed rule order, without double-counting transitive reuse. R8 is implemented and tested but not applicable to the current seven maps. Even when no valid zero cells exist, normalization may change floating-point values; such a mismatch must remain an independent execution.

### How verification works

The planner uses the shared `resolve_episode_inputs()` function from the trial runner to choose the actual prior, policy and episode configuration. It constructs a real `SimulationState` and fingerprints the initialized belief, internal Bayesian weights, effective masks, array layout, policy class, configuration, target and sensor. Initial state inspection does not move the UAV or draw random observations. The compatibility ID fingerprints execution source files and the Python/NumPy/platform environment.

Every candidate merge must satisfy the approved rule and exact effective-input equality. Required input mismatches or failed verification raise `EquivalenceError` rather than publish an unsafe plan. The optional R8 rule retains distinct conditions when the inputs differ. Equal fingerprints alone are not enough to merge unrelated named conditions.

Each applied rule has representative verification witnesses. Each witness compares two compact real runs, then repeats both with initial and final full-belief snapshots. The comparisons cover outcomes, trajectories, observation histories, region visits, belief diagnostics, posterior arrays and scalar metrics, ignoring only intentional naming/floor metadata and the logging differences when comparing compact and snapshot runs. The current pilot used seven witnesses and 28 validation executions. This is representative behavioral verification backed by exact-input checks for every proposed merge, not exhaustive re-execution of all equivalent requests.

### Direct reuse example from the actual pilot

The target `R025_C028` has 17 requests served by one canonical physical episode at seed 1000. Here are four of those requests (all use E0):

| Group | Corruption | Requested label | Strategy | Canonical source |
|---|---|---|---|---|
| B | C0 | T1 | S1 | C0/S1/E0 |
| B | C0 | T1 | S3 | C0/S1/E0 |
| B | C2 | T2 | S1 | C0/S1/E0 |
| C | C0 | T1 | S5 | C0/S1/E0 |

S5 can reuse S3, which can reuse S1 on C0. Each request nevertheless points directly to the final physical episode ID, not to an intermediate alias. C2's T2 label remains T2 even though its baseline executes under C0. The physical result can be shared later; the requested map diagnostics and research metadata must remain attached to the original request.

## 5. Read the exported manifest

`manifest.py` exports the validated plan as six CSVs and three JSON files. Counts below refer to the current pilot. The plan is immutable input for execution, not a completed-results database.

| File | Records | What it contains |
|---|---:|---|
| `experiment_config.json` | 1 object | Schema version, identifiers, settings, seed schedule, map fingerprints/metrics and SHA-256 checksums of the other eight files |
| `target_registry.csv` | 45 | Unique target IDs and zero-based coordinates |
| `target_provenance.csv` | 63 | Original selection occurrences, requested distance percentiles and diagnostics |
| `matched_targets.csv` | 315 | Each map-target pair, actual eligibility, epsilon grid and pre-floor cell/region diagnostics |
| `manifest.csv` | 22,380 | All requested analysis conditions with direct source episode links |
| `episode_plan.csv` | 6,654 | Canonical inputs and effective fingerprints for the simulations to execute |
| `skipped_scenarios.csv` | 21 | Scenario shortfalls and reasons (all 21 are unavailable in this pilot) |
| `equivalence_report.json` | 8 rules | Status, savings, input mismatch counts and representative witness records |
| `workload_summary.json` | 1 object | Planned execution counts, rule accounting, projected scopes and unmeasured runtime/storage |

### Identifiers and join keys

| Identifier | Meaning |
|---|---|
| `target_id` | Readable coordinate such as `R025_C028` (zero-based row/column) |
| `protocol_id` | Content hash of protocol settings and prepared arrays, independent of seed-schedule size |
| `experiment_id` | Identity of the full requested experiment scope and seed schedule |
| `request_id` | Identity of a specific requested condition, including its analysis metadata |
| `episode_id` | Identity of one physical execution, restricted to approved equivalent conditions |
| `source_episode_id` | Direct link from a manifest row to `episode_plan.csv.episode_id` |
| `source_request_id` | Request chosen deterministically as the canonical source |
| `compatibility_id` | Execution source and runtime fingerprint used to reject incompatible reuse |
| `effective_inputs_id` | Fingerprint of the actual initialized inputs for an episode |

The hashes are deterministic for the corresponding content. The same requests and physical episodes retain their IDs when extending the seed schedule, provided their protocol and effective execution inputs remain compatible. The overall experiment ID changes with scope. A source-code change or a different Python/NumPy/platform environment can invalidate the compatibility ID. Documentation changes are excluded from the simulator compatibility hash.

### Important columns

`manifest.csv` holds requested `group`, `corruption_id`, `strategy`, `epsilon_id`, `epsilon`, `requested_label`, `selection_percentile`, `eligibility_labels`, `sensor_seed` and pre-floor diagnostics. Its `source_episode_id` joins to the physical plan. `reuse_rules` is a semicolon-separated explanation, not a chain to follow. `planned_reuse=True` means the request is not the canonical source request; it does not mean an existing simulation result is available. Empty fields represent missing values (for example, the percentile outside Group A). The text `unlabeled` is used for requested labels with no eligibility match. Actual zeros are retained.

`episode_plan.csv` has one row per physical execution, with `corruption_id`, `row`, `col`, `strategy`, `epsilon_id`, `epsilon`, `sensor_seed`, `request_count` and fingerprints for initialized beliefs, weights, masks, policy, controls and sensor. It does not need scenario labels to execute the episode. Both tables have `status=planned`. Preserve them as the original experiment specification when tracking execution progress separately.

### How results are connected to the plan

Step 6.10 executes the canonical rows, persist physical results by `episode_id`, then associate results with the manifest using `source_episode_id`. For reporting, keep request-specific strategy and corruption fields separate from the canonical physical result's source metadata. An S1 result reused under C2 still belongs to the C2 research comparison, while its physical prior remains the correct reference map. Do not blindly copy the canonical trial's scenario diagnostics into every alias.

The 22,380 reconstructed rows are not 22,380 independent observations. They share outcomes when they share a physical episode; target and seed matching also matters when comparing strategies. The statistical analysis must account for this dependence. Batch reconstruction and export are implemented. Statistical aggregation remains a separate research task.

## 6. Python interface

```python
from pathlib import Path
from adaptive_uav_sar.experiments.preparation_diagnostics import prepare_diagnostics
from adaptive_uav_sar.experiments.experiment_config import ExperimentConfig
from adaptive_uav_sar.experiments.experiment_matrix import build_experiment_matrix
from adaptive_uav_sar.experiments.episode_identity import build_episode_plan
from adaptive_uav_sar.experiments.manifest import export_manifest, workload_summary

reports = prepare_diagnostics()
config = ExperimentConfig(seed_schedule='pilot')
matrix = build_experiment_matrix(reports, config)
plan = build_episode_plan(matrix, reports)  # Runs representative verification only.
print(workload_summary(matrix, plan))
export_manifest(matrix, plan, reports, Path('results/phase6_pilot_manifest_api'))
```

The planner validates that the reports match the matrix before accepting reuse. The exporter validates links, identity and rule accounting, then writes a new directory. If writing fails, it removes only the newly created output directory. `export_manifest()` expects a verified plan returned by `build_episode_plan()`; it does not rerun verification. The CLI builds a fresh verified plan before exporting. This export cleanup is not a batch execution or resumption mechanism.

The configuration stores the synthetic generator name, corruption settings, prepared array fingerprints and numerical diagnostics, but not copies of the raw maps. `manifest_loader.load_manifest()` regenerates the maps and verifies fingerprints, runtime compatibility, saved digests and the reconstructed plan against all nine archived files. It does not repeat the archived witness simulations. The batch runner then archives those exact input bytes and stores results separately.

## 7. Validated milestone and remaining work

| Scope | Analysis requests | Named conditions | Physical episodes |
|---|---:|---:|---:|
| Pilot (verified) | 22,380 | 11,109 | 6,654 |
| Controlled (projected) | 223,800 | 111,090 | 66,540 |
| Extended (projected) | 746,000 | 370,300 | 221,800 |

The pilot plan requires 70.27% fewer executions than running every analysis request independently. This is a count reduction, not a measured runtime improvement. The immutable planning archive retains its original unmeasured runtime/storage fields. Actual pilot measurements are in the execution and audit reports. The controlled and extended counts are projections conditional on unchanged effective inputs and equivalence rules; their manifests have not been independently validated.

Step 6.9 closed with 711 passing regression tests (30.803 seconds on the development machine) and 18 passing independent checks of the exported pilot archive, including all eight stored file checksums, request expansion and request-to-episode links. The audit did not regenerate all probability maps or rerun every physical episode. See the [implementation progress](../SAR-research-gameplans/GamePlan2/implementation_progress.md), [experimental design](../SAR-research-gameplans/GamePlan2/experimental_design.md) and [manifest audit](../SAR-research-gameplans/GamePlan2/manifest_audit_step6_9_6.txt).

Step 6.10 completed all 6,654 physical episodes and reconstructed all 22,380 requests. The final audit passed, as did 817 regression tests. The single-worker batch took 146.826 seconds; total recorded artifacts occupied 141,530,426 bytes. The planned controlled and extended experiments have not been executed. Matched scientific comparisons remain pending. Read [batch execution](14-batch-execution.md) and [batch results and audit](15-batch-results-and-audit.md).

[API reference](11-api-reference.md) | [Testing and development](10-development.md)
