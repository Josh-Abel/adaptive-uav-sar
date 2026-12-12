# Game Plan 2 - Phase 6: Experimental design

**Project:** Recovery from incorrect initial probability maps in UAV search and rescue (SAR), with Prof. Franz Kurfess  
**Date:** 2026-12-12  
**Status:** Controlled execution, audit and analysis complete; Step 6.14 findings documented in [experimental findings](experimental_findings.md).

## 1. Research objective and scope

Investigate whether sequential Bayesian belief updating improves single-UAV search when the initial target-location probability distribution is incorrect, under matched motion, sensing and budget assumptions. Examine the effects of corruption family and severity, target location, and restoration of missing probability support. Compare S1-S7 as specified in `search_strategies.md`.

Phase 6 is a controlled exploratory study using deliberately selected targets on one synthetic reference map and fixed corruption seed. Its findings are conditional on these scenarios, not estimates of population-wide SAR performance. Randomly sampled targets, additional reference maps and corruption realizations, alternative sensor settings, terrain, multi-UAV and RL/HRL are subsequent research extensions.

Distinguish the reference distribution p, corrupted prior q, actual stationary target x*, and operational belief b_t. Only S1 receives the correct prior for planning; no strategy receives the hidden target. Target-derived diagnostics are analysis-only.

## 2. Step 6.1 - Corruption configurations (approved)

Use the existing `gaussian_mixture_heatmap(size=100)` from `heatmap_corruption/spatial_displacement.py`: two truncated Gaussian hotspots, normalized to unit mass. Do not replace it with the older proposed three-component mixture. The source generator uses centers (x,y)=(0.35,0.38) and (0.66,0.62) in normalized coordinates, standard deviations 0.09 and 0.065, relative amplitudes 1 and 0.65, and sets raw values below 0.012 to zero before normalization.

| ID | Family | Mode | Alpha | Additional settings |
|---|---|---|---:|---|
| C0 | None | N/A | 0 | Exact reference map (existing alpha=0 identity path or explicit identity) |
| C1 | Spatial displacement | wrap | 0.10 | seed=43 |
| C2 | Spatial displacement | wrap | 0.50 | seed=43 |
| C3 | Incorrect confidence | Power scaling | 0.25 | Preserve positive support; confidence_include_zero_cells=False |
| C4 | Incorrect confidence | Power scaling | 0.75 | Preserve positive support; confidence_include_zero_cells=False |
| C5 | Incorrect relative weighting | max_tv | 0.50 | m=5, k=2, seed=43 |
| C6 | Incorrect relative weighting | max_tv | 1.00 | m=5, k=2, seed=43 |

Use one mode per family. Wrap avoids cropping; confidence tests overconfidence only; weighting uses the same 5x5 partition as the search and redistributes mass among its two highest positive-mass regions. At alpha=1, max_tv can eliminate support in a previously important region. Confidence uses exponent gamma=(1+alpha)/(1-alpha), giving 5/3 and 7 for C3/C4.

Alpha is family-specific, not a common severity scale. Even within displacement, a fixed seed does not guarantee the same direction at different alpha values; record actual dx, dy, achieved alpha and divergence. Retain original corruption metadata. Generate and normalize each map once, before any flooring. Record map metrics from the actual generated arrays; earlier conversational numerical examples are not validated experiment outputs and must not be treated as authoritative. Verify identity for C0, nonnegative finite values, unit mass, mask compliance, and expected support effects in the pilot.

## 3. Step 6.2 - Target selection (approved)

Use the same simulator region partition for both maps. Define regional masses P_i=sum(p[x] for x in R_i) and Q_i=sum(q[x] for x in R_i). Independently classify positive-mass regions in each map: high = top 20%, low = bottom 20%, rounding group sizes up; remaining positive regions are medium. Zero-mass regions are separate. Use reachable regions for classification. Implement deterministic ordering for ties and document boundary handling; the exact tie convention is an implementation detail to verify.

All eligible targets must be valid, reachable, have p[x]>0, and differ from the UAV starting cell. Select from the un-floored corrupted map. Coordinates are zero-based (row, column).

| ID | Regional condition | Cell condition | Purpose |
|---|---|---|---|
| T1 | High in p and q | q[x]>0 | Correct guidance |
| T2 | High in p; 0<Q_i<=0.5 P_i | q[x]>0 | Misleading guidance; at least 50% regional mass loss |
| T3a | High in p; Q_i=0 | q[x]=0 | Entire region unsupported |
| T3b | High in p; Q_i>0 | q[x]=0 | Unsupported cell within supported region |
| T4 | Low positive in p and q | q[x]>0 | Unlikely target |
| T5 | Low positive in p; high in q; Q_i>=2 P_i | q[x]>0 | Favorable corruption |

These predicates may overlap (e.g. T1 and T2); retain all applicable labels without duplicating physical episodes. Do not assume all scenarios exist for every map. For unavailable scenarios, record the map, scenario and reason. Do not force a target or relax thresholds after inspecting strategy outcomes.

For each eligible map-scenario pair, select up to three distinct cells at approximately the 10th, 50th and 90th percentiles of Euclidean distance from the start, preferring distinct regions when possible. Use deterministic tie-breaking, record actual distances and region IDs, and avoid duplicating a cell within the selection. Specify the exact percentile/tie/region-preference algorithm in implementation and test it. If fewer than three cells exist, retain available distinct cells and document the shortfall.

Record candidate counts, eligibility labels, target coordinates, distance stratum, reference and corrupted cell and region probabilities, region classifications and rankings. Keep target coordinates fixed across all strategy, epsilon and sensor-seed comparisons. For matched severity experiments, evaluate the union of selected coordinates across all seven maps, recording each target's actual scenario memberships per map (including no matching label).

## 4. Step 6.3 - Probability support (approved)

Use epsilon values E0=0, E1=0.01, E2=0.05, E3=0.10. Reuse `apply_probability_floor` through existing state initialization. Apply once before search, never after Bayesian updates or twice in the runner. For normalized q and valid zero set Z, when Z is nonempty, allocate epsilon/|Z| to each zero cell and scale positive cells by (1-epsilon). Invalid cells stay zero. If Z is empty or epsilon=0, the map is unchanged. Keep cutoff tau=0 throughout Phase 6.

| Scenario | E0 | E1 | E2 | E3 |
|---|---|---|---|---|
| T1 | Yes | Yes | Yes | Yes |
| T2 | Yes | Yes | No | No |
| T3a | Yes | Yes | Yes | Yes |
| T3b | Yes | Yes | Yes | Yes |
| T4 | Yes | Yes | No | No |
| T5 | Yes | Yes | No | No |

Only S5/S7 receive nonzero epsilon. S5 at E0 is equivalent to S3; S7 at E0 is equivalent to S2, subject to verification. A full sensitivity condition requires 11 unique strategy configurations before cross-map reuse (five un-floored policies and six nonzero floor variants); a partial condition requires seven. Record both requested epsilon and actual allocated mass, pre/post-floor zero counts, target-cell and regional probabilities, regional ranks and detection opportunities. Keep the same target, corruption and sensor seed across epsilon levels.

Hypotheses: restored support may reduce coverage failures on excluded targets; diverting mass may reduce efficiency on correctly guided searches. Neither effect is assumed monotonic. Zero target belief cannot become positive through standard multiplicative Bayesian updating alone, but physical detection can still occur. Floor restoration does not guarantee a region is visited within budget.

## 5. Step 6.4 - Experimental controls and repetitions (approved)

| Parameter | Setting |
|---|---|
| Grid | 100x100, all cells valid and traversable |
| Reference map | Existing two-hotspot truncated Gaussian mixture |
| Regions | 5x5 (25 regions, 400 cells each) |
| UAV / target | One each; target stationary |
| Start | (50,50) |
| Search budget | 20,000 cell-distance units, transit included |
| Sensor | Single cell, P_D=0.8, no false positives |
| Transit sensing and adaptive transit updates | Enabled |
| Within-region sweep | Existing lawnmower |
| Region decisions | After complete sweeps, except termination |
| Revisits | No global cap; policy-specific restrictions retained |
| Obstacles / cutoff | Disabled |
| Corruption seed | 43 |
| Pilot sensor seeds | 1000-1002 (3) |
| Controlled sensor seeds | 1000-1029 (30) |
| Extended sensor seeds | 1000-1099 (100 total, if needed) |

Use the existing simulator movement, sensing, termination and Bayesian update rules. These explicit experiment settings override older proposed defaults (e.g. config's 10 regions per axis and early 14,962.5 budget). Under the current sensor, random draws occur only at the true target cell; matched seeds couple detection attempts by visit index, not by path step. Use fresh state and strategy instances per episode. Repetitions at a fixed target measure sensor variability, not target population variability.

### 5.1 Strategies

| Strategy | Prior | Policy | Updates | Floor |
|---|---|---|---|---|
| S1 | Correct p | Adaptive greedy | Yes | Off |
| S2 | Corrupted q | Fixed ranked cycling | No | Off |
| S3 | Corrupted q | Adaptive greedy | Yes | Off |
| S4 | Uniform valid cells | Adaptive greedy | Yes | Off |
| S5 | Corrupted q | Adaptive greedy | Yes | E0-E3 as applicable |
| S6 | No spatial prior used for decisions | Conventional fixed boustrophedon region order, cycling | No | Off |
| S7 | Corrupted q | Fixed ranked cycling | No | E0-E3 as applicable |

S6 is implemented, integrated into the trial runner, and locally validated. See the approved Step 6.6 implementation conventions in Section 9. S1 is a correct-prior reference, not a globally optimal upper bound.

### 5.2 Experimental groups

- A: scenario-based performance, using targets selected separately for each corruption map.
- B: matched corruption severity, using the union of unique A target coordinates across C0-C6; recalculate scenario labels for each map.
- C: support sensitivity, using matched target/map/seed with epsilon levels from Section 4; overlaps A and potentially B.

Approved in Step 6.9: assign E0/E1 to unlabeled matched targets; for multiply labeled matched targets take the ordered union of applicable grids. Preserve each label-specific grid for requested scenario rows. Group A uses original selection occurrences; Group B uses actual eligibility labels per map-target pair (or a null requested label for an empty set). Group C uses Group B conditions with S2/S3 at E0 and S5/S7 at each applicable level, including E0. A/B retain all seven strategy labels at E0 and applicable nonzero S5/S7 variants. Group C adds no physical conditions beyond B if effective inputs match. Preserve selection provenance separately.

### 5.3 Deduplication and execution

Reuse only verified equivalent episodes: S5(E0)=S3, S7(E0)=S2, S3(C0)=S1, S1/S4/S6 across corruptions for identical targets and other effective inputs, and S5/S7 with no valid zero cells versus their un-floored equivalents. Also deduplicate identical requests across groups/labels. Verify equivalence with tests before enabling reuse; compare effective inputs, not just labels. Preserve requested labels and source episode IDs in the manifest; reused observations are not independent samples. Scenario-specific metadata must be joined from the requested condition, not blindly copied from the source episode.

Support configurable parallel execution, deterministic outputs independent of worker order, and resumable runs. Preserve completed results and distinguish execution exceptions from simulated abnormal termination. Use stable episode identifiers and validate configuration/code compatibility before resuming. Pilot measures actual workload, runtime, memory, output size and available scenario counts; do not assume prior illustrative estimates are actual counts.

### 5.4 Logging modes

| Feature | Diagnostic | Batch |
|---|---|---|
| Scalar metrics, metadata, target observation statistics | Yes | Yes |
| Region selection history, compact belief diagnostics | Yes | Yes |
| Full belief snapshots and trajectory export | Yes | No |
| Individual plots | Yes | No |
| Animations | Optional | No |
| Aggregate plots | Optional | Yes |

Reproduce interesting individual episodes from recorded configuration and seeds. Avoid retaining full maps per sweep in batch mode. Full entropy logging is configurable.

## 6. Step 6.5 - Evaluation metrics and output schemas (approved)

### 6.1 Episode metrics

Primary outcomes: success, success rate, cumulative detection rate versus traveled distance. Also record distance to detection (null on failure), actual distance traveled, budget, remaining budget and termination reason.

Efficiency: transit/sweep distance, transit-to-total ratio (null if zero total), completed sweeps, interrupted region, unique regions completed, region revisits, immediate revisits, unique valid cells observed, coverage fraction, observation count and Bayesian update count. Reuse `SimulationResult.summary()` where possible.

Recovery: target region ID, first selection distance, first physical entry distance (including transit and initial occupancy), first target-cell observation distance, number of target-cell observations, number of target-region selections, initial/final target-cell probability, initial/final target-region mass and rank, and their checkpoint histories. Separate region selection from physical entry and actual observation. Use null for events that never occur; zero is a legitimate event distance. Record pre-floor and operational post-floor metrics separately.

Failure classes, mutually exclusive: success; abnormal termination (route failure, impossible observation, no progress); region coverage failure (never entered target region); cell coverage failure (entered region but never observed target cell); sensor failure (observed target cell but no successful detection). Abnormal termination takes precedence over ordinary failure categories. Report it separately rather than hiding it as budget exhaustion.

### 6.2 Map information metrics

Compute on normalized maps before flooring: TV = 0.5 sum |p-q|; Jensen-Shannon divergence = 0.5 KL(p||m)+0.5 KL(q||m), m=(p+q)/2; entropy H(p) and H(q), and change H(q)-H(p); valid zero-cell count; lost ground-truth support = sum p[x] where q[x]=0; Spearman correlation of regional masses with tied ranks; target-cell and target-region ratios q/p and Q/P. Use base-2 logs as a recommended convention consistent with the existing confidence code; define zero terms by continuity and undefined correlations/ratios as null. Record actual corruption metadata and applicable pre/post-floor diagnostics. Do not infer target validity from probability support.

### 6.3 Belief and region histories

At initialization, after every completed sweep, and termination, record observation count, distance, completed sweeps, target-cell belief, target-region mass and rank, optional entropy, and checkpoint type. Rank = 1 + number of regions with strictly greater mass, so ties share minimum rank. Record actual chosen region separately from its probability rank. Use cached regional masses and cell accessors, avoiding full-map normalization for ordinary diagnostics. Full entropy may require O(N) work. These logs must never be passed to the strategy.

For each region selection record index, ID, selection distance, entry distance at planned sweep entry, end/interruption distance, completion flag, and mass at selection. Physical first entry into the target region is a separate trajectory-derived metric. Existing results do not expose all selection timestamps or compact belief checkpoints directly; extend instrumentation without changing policy behavior. Document S6 uniform placeholder belief diagnostics as non-operational; exclude S6 from belief-learning analyses.

### 6.4 Statistical evaluation

For n matched sensor repetitions at a fixed condition, success rate = number detected/n. Report 95% Wilson intervals for individual conditions (not pooled heterogeneous targets). Report successful-only mean and median detection distance alongside success rate, with null if no successes. Define budget-penalized distance d* = detection distance if successful, otherwise D_max. This penalty is not actual distance traveled. Report its mean and normalized cumulative detection AUC.

Cumulative detection F(d) = (1/n) sum 1{success_i and detection_distance_i <= d}. All completed unsuccessful episodes stay in denominator; show abnormal terminations separately and distinguish incomplete execution from a simulated failure. Plot empirical step curves on [0,D_max]. Normalized AUC = integral F(d) dd / D_max = 1 - mean(d*)/D_max. These two summaries contain equivalent information. Do not silently replace unsuccessful detection distances with budget in raw records.

Primary paired contrasts:

| Contrast | Question |
|---|---|
| S3 vs S2 | Adaptive updating and selection versus fixed corrupted-prior search |
| S3 vs S1 | Recovery relative to correct-prior reference |
| S3 vs S4 | Misleading prior versus uniform prior |
| S5 vs S3 | Support restoration with adaptive selection |
| S7 vs S2 | Support restoration without updates |
| S5 vs S7 | Adaptive versus fixed given same floored prior |
| S3 vs S6 | Adaptive probabilistic versus conventional coverage |

Report paired differences in success and penalized distance with paired bootstrap 95% intervals. At a fixed target, resample matched sensor seeds together across strategies. Across targets, preserve target and seed grouping and shared-seed dependencies; do not treat reused episodes or overlapping labels as independent. Define the exact aggregation weighting, bootstrap seed/count and resampling procedure before analysis; for fixed selected targets, intervals should be interpreted conditionally, not as inference about a random target population. Focus on effect sizes and uncertainty rather than formal hypothesis testing. Any extension to 100 seeds should be documented and distinguished from the initial 30-seed analysis.

### 6.5 Output layout

```text
results/experiments/experiment_001/
  experiment_config.json
  manifest.csv
  episode_results.csv
  skipped_scenarios.csv
  scenarios/C0/ ... C6/
  histories/region_history.csv
  histories/belief_diagnostics.csv
  diagnostics/
  aggregated/scenario_summary.csv
  aggregated/strategy_comparisons.csv
  aggregated/epsilon_summary.csv
  aggregated/corruption_summary.csv
  plots/
  execution.log
```

Save shared reference/corrupted maps once per scenario (or a shared reference plus references to it); include masks, target selection metadata and corruption diagnostics. Configuration records experiment ID, protocol, Git commit (and dirty status if available), Python/package versions, seeds and logging options.

| File | Grain / fields |
|---|---|
| manifest.csv | Requested episode/group/label: episode_id, experiment_group, corruption_id, target_scenario, target_id, strategy, epsilon, sensor_seed, execution_status, source_episode_id, reused_result |
| episode_results.csv | One row per physically executed episode: episode_id, strategy, corruption_id, alpha, mode, tv_distance, target_row/col, target_region_id, epsilon, P_D, budget, sensor_seed, success, termination_reason, failure_class, distance_traveled, distance_to_detection, coverage_fraction, region_revisits, first_target_cell_observation_distance, target_cell_observation_count, initial/final_target_probability, runtime_seconds, plus all metrics in 6.1 |
| belief_diagnostics.csv | episode_id, completed_sweeps, distance_traveled, observation_count, target_cell_probability, target_region_probability, target_region_rank, belief_entropy, checkpoint_type |
| region_history.csv | episode_id, selection_index, region_id, distance_at_selection, distance_at_entry, distance_at_end, sweep_completed, region_probability_at_selection |
| skipped_scenarios.csv | corruption_id, target_scenario, candidate count, reason, selection shortfall where applicable |
| aggregated/*.csv | Grouping keys, unique target/seed/episode counts, success rates, intervals, distance summaries, effect sizes and applicable map/support metrics |

Join manifest labels to source episode results when aggregating; use requested scenario metadata and actual operational prior metrics appropriately. Keep absent values null (empty CSV fields with documented interpretation), not zero. Retain full histories only in diagnostic mode. Final field types, serialization details and resume transaction mechanism are implementation work.

### 6.6 Planned plots

1. Strategy success rates with uncertainty intervals.
2. Cumulative detection versus distance.
3. Performance heatmaps across strategy, corruption and target scenario.
4. Epsilon sensitivity (S5/S7 versus S3/S2).
5. Failure classification breakdown.
6. Belief recovery (target-cell/region probabilities and ranks over sweeps or distance); indicate termination and avoid implying post-detection belief trajectories.
7. Corruption metrics versus performance (TV, lost support, etc.); descriptive only given few fixed maps.
8. Search effort allocation (transit versus sweep).

## 7. Implementation and execution roadmap

| Step | Work | Status |
|---|---|---|
| 6.1 | Corruption modes and alphas | Approved |
| 6.2 | Target placement and criteria | Approved |
| 6.3 | Probability support | Approved |
| 6.4 | Controls and repetitions | Approved |
| 6.5 | Metrics and schemas | Approved |
| 6.6 | Implement S6 conventional coverage and tests | Complete; 411 local tests passed |
| 6.7 | Extend trial runner for explicit targets, S6, reusable map preparation and required diagnostics | Complete; 547 local tests passed |
| 6.8 | Implement deterministic target selection and map metrics | Complete; 627 local tests passed |
| 6.9 | Generate experiment configuration matrix, manifest and verified deduplication | 6.9.1 implemented; local regression pending |
| 6.10 | Batch runner, parallel/resume support, exports and unit tests | Pending |
| 6.11 | Pilot analysis and experimental refinement (execution already completed in 6.10) | Complete |
| 6.12 | Execute controlled suite | Complete; final audit passed |
| 6.13 | Aggregate and plot | Next |
| 6.14 | Analyze and document findings | Pending |

Proposed package location: `adaptive_uav_sar/experiments/` with configuration, corruption configuration, target selection, map metrics, experiment runner and aggregation modules, plus `adaptive_uav_sar/run_experiments.py` CLI. Exact module boundaries remain implementation choices. Reuse core simulator and existing corruption/support functions; avoid duplicating mathematics. Add unittest coverage for S6 ordering, explicit targets, scenario predicates, deterministic selection, missing scenarios, epsilon equivalences, shared seeds, metric correctness, null handling, duplicate reuse, resume and parallel consistency. Verify compact diagnostics do not change mission behavior. Run full regression in the renamed repository and record results before scaling.

## 8. Decision provenance and limitations

All ten decisions in 6.1, twelve in 6.2, ten in 6.3, thirteen in 6.4 and sixteen in 6.5 were explicitly approved in the Phase 6 design conversation (61 approvals total). This document consolidates those decisions. At the original design checkpoint, percentile/tie handling, epsilon expansion for unlabeled/multiply labeled B targets, statistical aggregation/bootstrap implementation, and output/resume mechanics remained to be approved. The Step 6.8 and Step 6.9 decisions below supersede the first two unresolved items; statistical aggregation and execution/resume mechanics remain for subsequent steps. The original Part 1 design produced no source code or simulations; Step 6.6 source and tests have since been authored (see Section 9). Recompute map and candidate statistics in the pilot; no earlier conversational numerical values are relied on as verified results.

Related sources: `search_strategies.md`, `simulation_assumptions.md`, `heatmap_corruption.md`, `detection_model_and_probability_support.md`, `closed_loop_simulator.md`, `implementation_progress.md`, `validation_report.md`, and current Python implementations of the runner, configuration, results, corruption and support functions. Current source interfaces take precedence over obsolete architecture proposals; the explicit experiment settings above take precedence over older defaults.


## 9. Step 6.6 approved implementation conventions (2026-12-10)

Six additional decisions were explicitly approved after the 61 Part 1 decisions:

- Start at the top-left region (or first accessible region in the canonical sequence); traverse horizontal region rows in alternating directions. The UAV start and within-region sweep remain common across strategies.
- Repeat the identical sequence after every complete cycle; transit back to the first region is charged normally.
- Supply a uniform internal placeholder over all target-valid cells, including unreachable target-valid cells. Construct it in the runner in Step 6.7 with no probability floor. Never use it to select regions.
- Retain numeric placeholder diagnostics for compatibility, label them non-operational, and exclude S6 from belief-learning analyses. Include S6 in detection, distance, coverage and efficiency comparisons.
- Filter inaccessible regions once at reset, preserving order and retaining partially accessible regions. Probability support is not accessibility.
- Implement `ConventionalCoverageStrategy` directly under `BaseStrategy` without a new fixed-cycle abstraction. Use completed sweeps modulo the accessible order length.

The fixed start orientation introduces a geometric search preference and the common region entry/sweep mechanics do not guarantee the globally shortest coverage path. This baseline remains a region-based conventional coverage control.

Step 6.6 authored `conventional_coverage.py` and 30 tests in `test_conventional_coverage.py`. Syntax checks passed; all 30 S6 tests passed in the local standalone repository as part of the 411-test regression (6.597s). Runner integration, metadata fields and actual placeholder construction belong to 6.7. Cross-corruption reuse requires verified equivalence in 6.9. No experimental results are claimed.


## 10. Step 6.7.1 - Explicit target and S6 runner integration

Eight decisions approved: explicit coordinates override sampling and unused seed is null; valid zero-truth and unreachable targets are allowed in the generic runner; strict zero-based Python integer tuples and `--target-position ROW COL`; sampled/explicit metadata; retain S1/S2/S3 defaults; explicit strategy metadata including non-operational S6 placeholder; retain corruption preparation even for S6-only trials. Phase 6 target eligibility remains in Step 6.8.

Implemented in `run_simulation.py`: uniform input shared numerically by S4/S6 with independent simulator states, S6 policy construction, no S6 floor, selection mode and strategy metadata in JSON and CSV. CSV null seed is an empty field. No core simulator changes. Existing S6 rejection test now rejects S8. Added 19 runner test methods (48 total). Both Python files compile; actual unittest discovery blocked by missing `simulation/detection_model.py` in supplied sources. No runtime tests passed in this environment. Local full regression subsequently passed: 430 tests in 6.491s, zero failures/errors (`regression_step6_7_1.txt`). Step 6.7.1 is closed.


## 11. Step 6.7.2 - Reusable map and scenario preparation

Nine decisions approved on 2026-12-10:

1. Separate target-independent preparation into package-root `scenario_preparation.py`; keep execution in `run_simulation.py`.
2. Preserve the original `run_trial()` signature and delegate to `prepare_scenario()` and `run_prepared_trial()`.
3. Freeze the scenario dataclass; store independent read-only NumPy arrays and protect metadata through defensive deep copies. Each episode owns its mutable simulation state.
4. Prepare the uniform prior once over all target-valid cells, regardless of requested strategies.
5. Allow changing budget, sensor, sensor seed, region partition and other episode settings; validate partition against stored map dimensions and require unchanged resolved start and obstacle policy.
6. Leave probability flooring in SimulationState, exactly once per applicable episode. Prepared corrupted maps remain pre-floor.
7. Explicit scenario reuse only; no global cache, disk cache or automatic hashing.
8. Preserve TrialResult, metadata fields, CSV/NPZ/JSON exports and existing CLI.
9. Reuse prepared reachability for runner diagnostics, not internal routing; Simulator independently computes routing data as before.

Implementation: `PreparedScenario` stores truth, corrupted and uniform priors, target-valid, effective UAV-traversable and reachable masks, resolved start, obstacle-policy flag and target-independent diagnostics. Its arrays use immutable bytes backing; public metadata access returns a defensive copy, preserving nested list/tuple/dict structures. `prepare_scenario()` normalizes truth, validates environment, invokes one existing corruption function, masks/normalizes corruption and calculates static diagnostics. `run_prepared_trial()` validates compatible configuration, resolves sampled or explicit target, builds target-specific diagnostics, and runs fresh policies and Simulator states. `run_trial()` is the backward-compatible wrapper. S4/S6 reuse numerical uniform input; S5/S7 floor only in state. No target, sensor or trial-specific floor is included in the prepared scenario. No changes to core simulator or strategy modules.

Example (from the package API):

```python
from dataclasses import replace
from adaptive_uav_sar.scenario_preparation import prepare_scenario
from adaptive_uav_sar.run_simulation import run_prepared_trial

scenario = prepare_scenario(ground_truth, config, alpha=.5, corruption_seed=43)
for seed in range(1000, 1030):
    trial = run_prepared_trial(scenario, replace(config, random_seed=seed), sensor,
                               strategies=('S2', 'S3', 'S5'),
                               target_position=(35, 42), floor_epsilon=.01)
```

The coordinates are illustrative, not a verified Phase 6 target scenario.

Validation: 13 new preparation tests and 12 new runner integration tests (25 total) passed in a reconstructed execution package. All imported production simulator dependencies used in these runs were matched to current GitHub blob hashes; original runner and test runner baselines also matched GitHub. Existing corruption mocks were moved to the new module import location. An additional comparison against the unmodified Step 6.7.1 runner verified equality of maps, metadata, summary rows, physical histories and belief snapshots across 24 matched trials (168 episodes per runner). In the 60-test runner module attempt, 57 passed and 3 existing plotting tests errored due to the absent `plots/plot_simulation.py`. The complete repository could not be cloned because container DNS could not resolve GitHub; no complete regression was run here. Local full regression expected count is 455 (430 + 25), pending verification. No experimental performance results are claimed.


## Step 6.7.3 - Compact belief diagnostics

All nine decisions approved on 2026-12-10. Store immutable scalar `BeliefCheckpoint` records (reason, observation count, completed sweeps, total distance, Bayesian update count, target-cell probability, target-region probability, target-region rank, optional entropy in bits). Enable `log_belief_checkpoints=True` and disable `log_belief_entropy=False` by default; both require Boolean values. The entropy flag has no effect when compact logging is disabled. Full-map snapshot settings and histories remain independent and unchanged.

Capture the initial checkpoint after probability flooring and BeliefMap construction, a checkpoint after every completed sweep, and a final checkpoint on every handled simulator termination. Preserve distinct initial/sweep/final events even at identical distances; repeated final-hook calls are idempotent. Partial sweeps do not generate completed-sweep checkpoints. Successful detection does not apply a negative update; an impossible observation retains the last consistent posterior.

Use the existing canonical region labels to resolve the target region once. Read cached regional probabilities for the entire partition (including inaccessible and empty-support regions). Rank equals one plus the number of strictly greater masses, with exact floating-point comparisons and minimum competition rank for ties. No strategy distance tie-break is used. Target-cell lookup is O(1); region lookup/ranking is O(R); optional Shannon entropy over positive normalized probabilities is O(N). Compact records contain only scalar fields; entropy disabled avoids full-map materialization for diagnostics. No RNG use or belief mutation. When entropy and full snapshots are both enabled, separate temporary map calculations are possible; no additional optimization introduced. Hidden target information stays within state/results, never policy views.

`SimulationResult.belief_checkpoints` exposes an immutable tuple. Result collection requires a terminal checkpoint if logging is enabled, consistent with existing full-snapshot finalization. Existing `belief_history`, `target_probability_history`, `final_belief` and scalar summary behavior are unchanged. S6 records its constant placeholder diagnostics and retains non-operational metadata. Dedicated checkpoint exports are deferred to 6.7.5. Existing CLI commands remain usable; new settings are available through the Python configuration API. No changes to Simulator, BeliefMap, strategy implementations or trial runner.


Step 6.7.3 local regression: 483 tests passed in 7.100 seconds, no failures or errors. Step closed.


## Step 6.7.4 - Region histories and recovery metrics

All twelve decisions approved on 2026-12-10. This step adds observational instrumentation, without changing any search decisions, movement, sensor draws, Bayesian updates, scenario preparation or probability flooring.

### Region visit records

`simulation/region_history.py` defines immutable `RegionVisit` records: `selection_index` (zero-based), `region_id`, `selection_distance`, `entry_distance` (optional), `end_distance`, `completed`, and `probability_at_selection`. Distances are cumulative physical costs in cell units. State captures current cached regional mass before transit or sensing, retains a private active record, and closes it at completion or terminal interruption. `Simulator._search_region()` records planned sweep-entry arrival before entry sensing, including arrival at exact budget exhaustion or alternative obstacle-aware entry. Initial detection during transit or any interrupted transit before the entry leaves entry distance null. The no-progress guard still runs before `start_region()`; rejected selections are not counted as visits. Region histories are always recorded, regardless of belief logging. Existing `regions_started`, `regions_completed` and `interrupted_region` semantics are unchanged. Each accepted revisit has its own record. State finalization retains the interrupted-region ID and is idempotent. Legacy low-level callers can complete regions without reporting planned entry (null entry); result capture without the final hook when both belief logging mechanisms are disabled creates a read-only incomplete record without mutating state.

### Recovery metrics and interpretation

`SimulationResult.region_history` is an immutable tuple. Its scalar `summary()` retains existing fields and adds:

- `target_region_id`, using the canonical region partition.
- `first_target_region_selection_distance` and `target_region_selection_count`, based on accepted region selections.
- `first_target_region_entry_distance`, based on initial occupancy and actual sampled movement endpoints, regardless of selected region or phase. This is separate from planned sweep-entry arrival.
- `first_target_cell_observation_distance` and `target_cell_observation_count`, based on actual sensor events at the target cell, including transit, repeated misses and a hit. Unsensed movement is not a detection opportunity.
- `initial_target_region_probability`, `final_target_region_probability`, `initial_target_region_rank`, `final_target_region_rank`, read from post-floor initial and final compact checkpoints. All four are null when compact checkpoint logging is disabled, even if full snapshots are available. Existing target-cell probability metrics remain available.
- `failure_class`: `success` if detected; otherwise `abnormal_termination` for route failure, impossible observation or no progress; otherwise (budget exhaustion) `region_coverage_failure` if never physically entered the target region, `cell_coverage_failure` if entered but never observed the target cell, and `sensor_failure` if observed the target cell without detection. Execution exceptions are distinct from handled simulator terminations. Classes are mutually exclusive and do not prove causal effects of strategy on their own.

Missing event distances are null; zero distance is a legitimate event. Counts are zero when no events occurred. Physical entry and observation metrics are cached from existing event histories on the result (no duplicate trajectory log), and region geometry is resolved using the existing partition function. Selection mass uses cached regional probabilities, not a full-map calculation. S6 remains a non-operational belief placeholder for downstream filtering. The existing runner automatically includes these scalar metrics in summary CSV rows. Dedicated visit/checkpoint history exports remain deferred to Step 6.7.5.


## Step 6.7.5 - Approved runner export and integration conventions

The user approved all twelve decisions for Step 6.7.5:

1. Export compact belief checkpoints and region visits as CSV only; do not duplicate histories as JSON.
2. Export histories only when requested through `save_trial(..., export_histories=True)` or CLI `--export-histories`. Default output remains the existing three files.
3. Include `strategy_name`, `belief_is_operational` and all fields of the existing dataclasses, in stable declaration order.
4. Use strategy name as the local episode identifier within a matched trial. Global episode identifiers belong to 6.9.
5. Encode `None` as an empty CSV field and preserve zeros and Boolean values (`True`/`False`).
6. Write header-only history CSVs when no corresponding records exist.
7. Add CLI `--no-belief-checkpoints` and `--log-belief-entropy`; retain existing defaults and options.
8. Reject `--export-histories` without `--output-dir` and reject combining the two conflicting belief logging flags before simulation.
9. Separate reusable row generation and CSV writing into `adaptive_uav_sar/experiment_exports.py`; retain `save_trial` as the existing entry point.
10. Serialize existing completed `TrialResult` objects only; do not rerun, replay updates or materialize new posterior maps.
11. Validate all seven strategies, all three corruption families, prepared scenario reuse, logging combinations, failure classes and CSV round-trip consistency.
12. Defer global IDs, batch execution, runtime measurement, deduplication, aggregate statistics and resumability to subsequent steps.

### Single-trial output schema

The output directory must be new. Existing `summary.csv`, `metadata.json` and `scenario_maps.npz` are unchanged by default. With histories requested, the same directory also contains:

- `belief_diagnostics.csv`: `strategy_name`, `belief_is_operational`, `reason`, `observation_count`, `completed_sweeps`, `total_distance`, `bayesian_update_count`, `target_cell_probability`, `target_region_probability`, `target_region_rank`, `entropy_bits`.
- `region_history.csv`: `strategy_name`, `belief_is_operational`, `selection_index`, `region_id`, `selection_distance`, `entry_distance`, `end_distance`, `completed`, `probability_at_selection`.

Rows preserve strategy order and chronological record order; coincident checkpoints remain separate. Distance units are cumulative cell units. Entropy is in bits. S6 retains numerical placeholder records marked non-operational. CSV schema names are the current dataclass names; the conceptual batch schema in the earlier design will be reconciled with these names in subsequent batch steps. CSV serialization is streamed without collecting a second history list. The standalone writer uses exclusive creation to prevent overwriting existing history files. Failed writes may leave partial output; transactional batch export/recovery is deferred.

### Validation status

Step 6.7.4 full local regression passed: 525 tests in 7.638 seconds, zero failures/errors (`regression_step6_7_4.txt`). Step 6.7.5 implementation has been authored. All three delivered Python files passed compilation. Ten standalone serialization tests passed against the actual checkpoint and visit dataclasses, using small serialization fixtures. Twelve real simulator/runner integration tests are authored but have not been executed in this environment; repository cloning failed due to DNS restrictions and the mounted source set lacks simulator dependencies. No end-to-end experimental trial or full regression is claimed. Expected local full regression count is 547 (525 + 22), pending validation.


### Step 6.7.5 local validation closure (2026-12-11)

User-provided `regression_step6_7_5.txt` reports 547 tests in 7.074 seconds, OK, with zero failures or errors. All 22 new export tests passed, including 12 real simulator/runner integration tests. The CLI errors printed during argument-validation tests are expected; Matplotlib pending deprecation warnings are non-blocking. The regression includes real small CLI exports, but separate manual seven-strategy smoke-trial files were not supplied. No pilot experiment results are claimed. Steps 6.6 and 6.7 are closed for workflow progression. Next: Step 6.8, deterministic target selection and map metrics, implementing the approved Sections 2, 3 and 6.2 above. Specify unresolved percentile, tie, region-preference and null-handling details before coding; do not alter approved scenario predicates. Defer global episode identifiers, manifest and deduplication to 6.9 and batch execution to 6.10.


## Step 6.8 - Approved implementation conventions (2026-12-11)

All twelve implementation decisions were approved before writing Step 6.8.1:

1. Use a frozen `CorruptionConfig` with ID, family, alpha, mode, seed and relevant family settings. Implement C0 through existing wrap displacement at alpha=0 and require exact reference equality.
2. Sum all cells in each region, including inaccessible probability. Only classify regions containing a reachable cell; do not discard or renormalize inaccessible mass.
3. Independently classify the positive-mass accessible regions of p and q. The top and bottom `ceil(0.2 * N_positive)` are high and low, respectively, with the remaining positive regions medium. Keep classes disjoint: if only one positive region exists, it is high; with two, one is high and one low. Zero-mass regions are separate.
4. Sort classification ties by ascending region ID after descending mass. Diagnostic probability ranks retain minimum competition rank (one plus the number of strictly greater masses), independent of classification or policy tie-breaking.
5. Compute the 10th, 50th and 90th percentiles using NumPy's linear percentile method over Euclidean distances of all eligible cells in each map-scenario pair. Every eligible cell contributes equally, without probability weighting.
6. Process percentiles in increasing order. Prefer unused regions when available, then minimize absolute distance from the desired percentile, then break ties by row and column. Never select the same cell twice for one map-scenario pair. Record actual distance and deviation from the requested percentile distance. Reuse regions when necessary.
7. With no candidates, record an unavailable scenario; with one candidate, assign the middle stratum; with two, assign the nearer to near and farther to far (row/column order for equal distances). Record candidate counts and shortfalls; never relax predicates.
8. Distinguish all applicable eligibility labels from the subset of scenarios for which a target was actually selected. Keep both forms of metadata; physical episode deduplication belongs to 6.9.
9. Compute the approved map information metrics on normalized, pre-floor maps. Use base-2 logs, reuse the entropy helper and retain actual corruption metadata.
10. Compute standard Spearman correlation using average tied ranks across the full regional partition, including zero-mass and inaccessible regions. Return null when either vector is constant. A ratio with zero reference denominator is null; a zero numerator with a positive denominator gives zero. Use exact support comparisons, without adding a numerical cutoff.
11. Calculate pre/post-floor target probabilities, regional masses/ranks, support counts and allocated mass through the existing `apply_probability_floor()` on separate analysis arrays. Do not alter prepared maps or change the simulator's one-time floor application.
12. Expose target diagnostics and eligibility labels for any eligible coordinate under any prepared map, including eligible targets that match no scenario. Leave matched-corruption expansion, unlabeled-target epsilon policy and global IDs for 6.9.

Regional classification is a research-only way to distinguish important, ordinary and unlikely regions in each map, so we can deliberately select targets under different guidance conditions. It does not replace the numerical probability masses used by search policies. Classification and target selection are not based on search outcomes.

### Implementation order

| Substep | Work | Status |
|---|---|---|
| 6.8.1 | Fixed corruption configurations and reusable map preparation | Complete; 561 local tests passed |
| 6.8.2 | Regional analysis | Complete; 577 local tests passed |
| 6.8.3 | Deterministic target selection | Complete; 595 local tests passed |
| 6.8.4 | Map information metrics and support diagnostics | Complete; 613 local tests passed |
| 6.8.5 | Integration, diagnostic heatmaps and regression | Complete; 627 local tests passed |

### Step 6.8.1 implementation

New package `adaptive_uav_sar/experiments/`, with `__init__.py` and `corruption_configs.py`. The immutable tuple `PHASE6_CORRUPTIONS` contains the seven approved `CorruptionConfig` records. C0 is the conceptual identity control, represented at the preparation API by `spatial_displacement`, `wrap`, alpha=0; C3/C4 pass `mode=None` (the existing confidence API has no selectable mode). Confidence retains the common seed in metadata, but does not use random sampling. C5/C6 specify m=5 and k=2. No changes to existing corruption mathematics.

`phase6_simulation_config()` returns the explicit common simulation settings (100x100 map generated separately, start (50,50), five regions per axis, budget 20,000, transit sensing and adaptive transit updates enabled, obstacle policy disabled, probability floor zero). The config seed is 1000, the first approved pilot sensor seed, replaceable per later episode; it has no effect on preparation. Existing logging defaults are retained pending batch execution settings. Sensor construction and repetitions belong to later execution steps.

`prepare_corruption_scenarios()` generates the existing Gaussian mixture once, then calls `prepare_scenario()` once per approved corruption. It returns a fresh dictionary keyed by C0-C6 in protocol order; values are existing immutable `PreparedScenario` objects. Check exact C0 equality and shared reference equality across all configurations. Reuse existing normalization, masks, reachability and original corruption diagnostics. The ID is retained as the dictionary key, and requested parameters remain in `PHASE6_CORRUPTIONS`. No floor, target, policy, mission, manifest, cache, export or global identifier is added. The function is fixed to the approved synthetic protocol; generic map preparation remains available through the existing API. Each prepared scenario owns its arrays as before; no array-sharing refactor is introduced. Technical docs can be updated together after 6.8.5.

Validation: three Python files compile. Four configuration tests passed using a temporary package with the actual `SimulationConfig` source (GitHub blob `c90c1008db23b0e6ad89f4d713cf1506eddfbc4a`). The ten real-map tests could not run: GitHub cloning into the execution container failed due to DNS, and the full new-test discovery attempt stopped at the map test class setup with missing `adaptive_uav_sar.heatmap_corruption`. This is an environment dependency error, not an observed map-test assertion failure. No actual C0-C6 maps or pilot results have been verified in this environment. The full 547-test regression was not rerun. Expected local total is 561 tests (547 + 14), pending validation. No remote writes.

Run from the repository root in the existing Python >=3.10 environment:

```bash
python -m unittest discover -s unittests -p 'test_corruption_configs.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_8_1.txt
```

Proceed to 6.8.2 after local validation. All later Step 6.8 rules are approved but not yet implemented.

## Step 6.8.1 validation closure and Step 6.8.2 regional analysis (2026-12-11)

User-provided `regression_step6_8_1.txt` confirms 561 tests passed in 6.877 seconds, including all 14 new configuration and real-map tests. Step 6.8.1 is closed. No new pilot results are claimed.

Step 6.8.2 adds `adaptive_uav_sar/experiments/regional_analysis.py`. `analyze_regions(scenario, config)` returns a tuple of frozen `RegionalAnalysis` records in canonical region ID order. Each record stores the existing Region geometry, accessibility, reference/corrupted mass, class and rank. It validates the prepared scenario's configuration, uses existing `partition_regions`, `region_probability_masses` and `regional_rank`, and never floors or modifies the maps. Full regional masses and minimum competition ranks include inaccessible cells and regions; accessibility means at least one physically reachable cell, independent of target validity. Unreachable regions are unclassified (`None`), not labeled zero. Accessible zero-mass regions are classified `zero`.

`classify_regions(masses, accessible_region_ids)` independently classifies each map. Sort positive accessible masses descending, breaking ties by ascending ID; take the first and last ceil(N/5) entries as high and low, respectively, with high precedence for N=1. Remaining positive regions are medium. In a tied group the last entries of the ordering have larger IDs; this is the deterministic boundary convention. No cutoff or numerical tie tolerance is used. A region's numerical rank may differ from its classification ordering because tied masses share the minimum competition rank over the entire partition. These labels are research-only and do not affect policies. No target selection, floor diagnostics, manifest, or simulator changes.

Validation: added 16 tests in `unittests/test_regional_analysis.py` (8 standalone classification tests and 8 prepared-map integration tests). Both Python files compile. All 8 standalone tests passed in this environment. Full new-module discovery encountered missing `adaptive_uav_sar.scenario_preparation` at setup of the 8 integration tests; these remain unverified, not failed assertions. Git clone failed due to DNS resolution. No stubs or replacement implementations used. Expected full local regression count is 577 (561 + 16). Source interfaces retrieved from main; previous delivered document bytes matched current GitHub blob hashes 90a54748fcabecbc83f255dfb7937b49d5b65576 and 6f55d8343d27ce58553b4246f5ec610739ff4c35 before updating. No remote writes.

Run from repository root:

```bash
python -m unittest discover -s unittests -p 'test_regional_analysis.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_8_2.txt
```

Next: validate locally, then implement 6.8.3 target eligibility, scenario predicates and deterministic percentile selection. Technical documentation updates remain grouped for 6.8.5.


## Step 6.8.2 validation closure and Step 6.8.3 target selection (2026-12-11)

The user-provided regression_step6_8_2.txt confirms 577 tests passed in 6.687 seconds, including all 16 regional analysis tests. Step 6.8.2 is closed.

Step 6.8.3 adds `adaptive_uav_sar/experiments/target_selection.py`. The module reuses `analyze_regions()` and the immutable prepared maps. `enumerate_candidates(scenario, config)` returns eligible cells in row/column order, including cells with no matching labels. Eligibility requires physical target validity, UAV reachability, positive reference probability and a coordinate other than the start. All predicates use pre-floor probabilities. `eligibility_labels()` implements the six approved predicates in protocol order, retaining overlaps. `describe_target()` returns the diagnostics for an arbitrary eligible coordinate, raising ValueError for an ineligible coordinate. This is research-only; the generic runner remains unchanged.

`select_scenario_targets(candidates, label)` calculates linear distance percentiles over all matching cells, equally weighted. For three or more candidates, process 10, 50, 90 in order, preferring unused regions, then minimum absolute deviation from the desired distance, then ascending row and column. Reuse a region only if no unused region remains. For one candidate use the 50th percentile; for two assign near/far by distance then coordinate, recording the actual linear 10th/90th percentile distances. Empty scenarios have a reason and shortfall of three. Shortfall is three minus the number selected. Diversity can cause actual distances to depart from percentile order; the requested percentile, actual distance and absolute deviation are retained.

`select_targets(scenario, config)` returns all six `ScenarioSelection` records, including unavailable pairs. Each selection has a `TargetCandidate` containing coordinate, distance, both cell probabilities, regional mass/class/rank and all eligibility labels; the selection occurrence separately stores the scenario and percentile. The caller retains the corruption ID from the prepared-map dictionary. Overlapping coordinates remain separate occurrences until Step 6.9, where physical episode deduplication belongs. No matched expansion, floor metrics, manifest, simulations, or global IDs are added. `describe_target()` enumerates the map on each call for simplicity; bulk callers can reuse `enumerate_candidates()` to build a coordinate lookup if needed.

Validation: 18 new unittest methods (13 isolated predicate/selection tests with small explicit region fixtures, 5 real-map integration tests). Both Python files compile. All 13 isolated tests passed in 0.009 seconds using the actual regional-analysis module from the previous delivery, whose blob hash matches main (d6a880fca088c1dc08157a1409dc1781545b4b9a). Full new-module discovery reran the 13 successfully but encountered a missing heatmap_corruption module during integration class setup. Git clone failed due to DNS. The five integration tests remain unexecuted; no assertion failure was observed in them. Full regression not rerun here. Expected local total: 595 (577 + 18). No actual C0-C6 selection counts or search results are claimed. No remote writes. Previous delivered research documents matched main hashes 60f90e83dcc941242b7cd012a9ee00e63b213fdc and 2da32b4d634c570ae713360886c423d48f1885fe before update.

Run locally from repository root:

```bash
python -m unittest discover -s unittests -p 'test_target_selection.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_8_3.txt
```

Next: confirm local regression, then Step 6.8.4 map information metrics and floor diagnostics. Technical documentation and full diagnostic plots remain grouped for 6.8.5.


## Step 6.8.3 validation closure and Step 6.8.4 map information metrics (2026-12-11)

The user-provided `regression_step6_8_3.txt` reports 595 tests passed in 7.277 seconds, including all 18 target-selection tests. The user also supplied the actual target-selection output. There are 21 available corruption/scenario pairs out of 42, each with three selected cells, for 63 selection occurrences out of 126 requested slots. The remaining 21 pairs have no candidates. These are preparation results, not mission outcomes. Do not relax eligibility thresholds to fill unavailable pairs.

Candidate counts (before selection, including overlaps):

| Corruption | T1 | T2 | T3a | T3b | T4 | T5 |
|---|---:|---:|---:|---:|---:|---:|
| C0 | 1550 | 0 | 0 | 0 | 85 | 0 |
| C1 | 800 | 246 | 0 | 220 | 0 | 0 |
| C2 | 390 | 449 | 371 | 340 | 0 | 8 |
| C3 | 1550 | 0 | 0 | 0 | 85 | 0 |
| C4 | 1179 | 750 | 0 | 0 | 46 | 0 |
| C5 | 1550 | 400 | 0 | 0 | 85 | 0 |
| C6 | 1150 | 0 | 400 | 0 | 46 | 0 |

T5 is available only for C2 (eight cells in region 0), limiting generalization. C2 and C6 provide complete regional support loss; C1 and C2 provide cell support loss in positive-mass regions. C4 and C5 demonstrate overlapping T1/T2 eligibility. These imbalances should be retained and reported when comparing performance. Step 6.8.3 is closed.

### Step 6.8.4 implementation

New `adaptive_uav_sar/experiments/map_metrics.py` implements the approved information metrics. Frozen `MapInformationMetrics` stores TV, base-2 Jensen-Shannon divergence (not square root), reference and corrupted entropy in bits, entropy change (corrupted minus reference), both valid zero-cell counts, reference probability mass on cells where q is zero, and full-partition Spearman correlation. `analyze_map_information(scenario, config)` uses the existing regional analysis and entropy helper. It does not normalize or floor maps again. Its caller retains the corruption ID and existing `scenario.metadata`, including actual corruption parameters; the metadata is not duplicated in the metric record.

`jensen_shannon_divergence(p, q)` validates matching normalized finite nonnegative maps (absolute mass tolerance 1e-12). It computes the mixture in log space to avoid underflow for very small positive values, omits zero terms, returns exact zero for identical arrays, and bounds roundoff to [0,1]. No support cutoff is introduced. `spearman_correlation(p, q)` uses average tied ranks and their Pearson correlation, without SciPy; constant vectors return None, identical nonconstant rank vectors return 1. All regions, including zero and inaccessible regions, enter the map-level correlation. `probability_ratio(reference, corrupted)` returns corrupted/reference, or None for a zero reference denominator. This is separate from minimum competition ranks used for target diagnostics.

`analyze_target_probabilities(scenario, config, position)` returns frozen `TargetProbabilityMetrics` with the coordinate, region ID, reference and corrupted cell probabilities, their ratio, reference and corrupted regional masses, their ratio, and both minimum competition ranks. It uses the existing controlled eligibility check, including eligible coordinates with no scenario labels. The generic simulator's explicit target rules remain unchanged. `analyze_probability_floor(scenario, config, position, epsilon)` returns frozen `FloorDiagnostics` containing epsilon, actual mass allocated to previously zero valid cells, valid zero counts before/after, and the target probability metrics before/after. It calls the existing `apply_probability_floor` once per analysis call and recalculates adjusted regional masses and ranks across the full partition. Reference data is unchanged. The adjusted array is local, not returned or inserted into the prepared scenario. When there are no zero valid cells, allocated mass is zero. E0 is a no-op on the prepared maps. It accepts the existing floor function's epsilon range, while E0-E3 remain the approved experimental choices. Strategy-specific epsilon scheduling and matched expansion belong to 6.9. No search episode, manifest, new dependency, simulator or runner modification is introduced. The target diagnostic helpers currently recompute regional analysis and eligibility for each call for clarity; bulk caching is deferred if needed.

### Validation

18 new unittest methods in `unittests/test_map_metrics.py` (10 standalone mathematics tests and 8 prepared-map integration tests). Both Python files passed compilation. All 10 math tests passed in 0.002 seconds. During development the hand-computed tied-rank test expectation was corrected from 5/6 to 8/9 (Pearson correlation of average ranks [1.5,1.5,3,4] and [1,2,3.5,3.5]); the Spearman implementation did not require a fix for that test. Full new-module discovery in a partial package reran all ten successfully, but failed integration class setup because `adaptive_uav_sar.heatmap_corruption` was unavailable. Repository cloning failed due to DNS. Prior experiment modules in the partial package matched main blobs 1f5d6ce5d66334d3ea3a5350b0a345f4dc51b660, d6a880fca088c1dc08157a1409dc1781545b4b9a and b7d212bcb52d83a945e02f910d518bad537dadeb. Reviewed main source interfaces for probability support and belief diagnostics; no stubs or replacement implementations used. The eight prepared-map tests and full regression remain unexecuted here. No actual new metric values or pilot outcomes are claimed. Expected local total: 613 tests (595 + 18). Previous documents matched main blobs 8fcc55ccd4337335be1243c299be5d62eb8997f9 and 7096a60733695e03bd65fd0ba362837de1ef56a7. No remote writes.

Run from the repository root:

```bash
python -m unittest discover -s unittests -p 'test_map_metrics.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_8_4.txt
```

Next: confirm local validation, then 6.8.5 integration, actual diagnostic heatmaps, full target and map checks, and technical documentation updates. Context remains adequate; exact context utilization is unavailable.


## Step 6.8.4 validation closure and Step 6.8.5 integration (2026-12-11)

The user-provided regression_step6_8_4.txt reports 613 tests in 7.340 seconds, OK, including all 18 new map-metric tests. Step 6.8.4 is closed. The user also supplied the following numerical preparation results (rounded here to six decimals; reference entropy is 10.879213 bits and reference zero count is 6819 for all maps).

| Corruption | TV | JSD (bits) | Corrupted entropy (bits) | Entropy change (bits) | Lost reference mass | Corrupted zeros | Regional Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 | 0 | 0 | 10.879213 | 0 | 0 | 6819 | 1 |
| C1 | .330803 | .130465 | 10.879213 | 0 | .028870 | 6819 | .857258 |
| C2 | .719391 | .612463 | 10.879213 | 0 | .339608 | 6819 | .234193 |
| C3 | .184927 | .041339 | 10.204093 | -.675120 | 0 | 6819 | .999194 |
| C4 | .668222 | .454512 | 7.742862 | -3.136351 | 0 | 6819 | .995968 |
| C5 | .140724 | .030371 | 10.801137 | -.078077 | 0 | 6819 | .999194 |
| C6 | .281448 | .183295 | 10.356469 | -.522744 | .281448 | 7219 | .838285 |

C2 and C4 have similar TV distances but differ sharply in support loss and rank correlation. C6 loses 28.1448% of reference mass despite a lower TV than C4. These observations motivate retaining multiple map metrics; they are not search performance findings.

For the C6 T3a target (33,37), region 6 has 400 zero-probability cells before flooring. User-reported diagnostics:

| Epsilon | Allocated mass | Valid zeros after | Cell probability after | Region mass after | Rank after |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 7219 | 0 | 0 | 16 |
| .01 | .01 | 0 | .00000139 | .000554 | 16 |
| .05 | .05 | 0 | .00000693 | .002770 | 16 |
| .10 | .10 | 0 | .00001385 | .005541 | 16 |

All nonzero floors restore support, but the initial regional rank remains unchanged in this example. Bayesian negative observations preserve exact zeros without flooring. Flooring enables a relative probability increase as unsuccessful searches downweight other cells, but whether it improves detection remains an experimental question. No protocol changes are made based on these preparation results.

### Step 6.8.5 implementation

New `adaptive_uav_sar/experiments/preparation_diagnostics.py` provides `prepare_diagnostics()` returning frozen `PreparationReport` objects. Prepare C0-C6 once per call, reuse existing region analysis, target selection and information/floor functions, and retain the prepared maps. Report records include all six scenario selections per map, including unavailable pairs. No simulated episodes, manifests, global IDs, matched-corruption expansion or deduplication. Selected target occurrence rows retain both selection and eligibility labels. Floor diagnostics use approved epsilon levels per selected occurrence: all four for T1/T3a/T3b, E0/E1 for T2/T4/T5. This is hypothetical analysis only; overlapping occurrences retain their respective measurements and no strategy-specific operational floor is assigned. Expected counts from the prior local run: 7 maps, 175 regions, 42 candidate-count rows, 63 selected occurrences, 192 floor rows.

`export_diagnostics()` writes map_metrics.csv, regional_analysis.csv, candidate_counts.csv, selected_targets.csv, floor_diagnostics.csv, corruption_metadata.json and optionally seven PNG files, into a new directory. No overwrite; partial output can remain after failure. Metadata retains requested and actual settings. CSV preserves zeros and uses blank for None; eligibility labels are semicolon-separated. Plot panels use a shared linear color scale within each corruption, not a global scale. The first two panels show reference/corrupted classes with canonical IDs and region boundaries; six panels show target coordinates on the corrupted map, including explicitly unavailable combinations. Plus marks start and circles mark selected targets. Row/column geometry follows the existing partition. `docs/12-experiment-preparation.md` explains the pipeline, outputs and APIs in readable terms; `docs/README.md` links it and identifies earlier references to planned Step 6.8 functionality as superseded. Existing simulator and runner modules are unchanged.

Validation: 14 new unittest methods (7 isolated report/export/plot tests and 7 real protocol integration tests). All seven isolated tests passed in the container, including actual PNG rendering using explicit small fixture data. Full discovery stops at the integration class setup due to missing adaptive_uav_sar.simulation; git ls-remote failed to resolve github.com. Prior experiment module files were hash-verified against main, no stubs used to substitute for actual simulation dependencies. The seven real integration tests are not executed, and the actual C0-C6 plots and new complete pipeline output have not been generated in this environment. Expected local full regression is 627 tests (613 + 14). Tests lock observed local candidate counts and rounded TV/lost mass, and check actual target and floor consistency. No remote writes. Existing research documents matched main hashes 500a0774dd60631d0b6bb6fbef991387df30fcd0 and 59e75870f3d68bb989bc2502b09d413db36cbf02 before updating. Technical docs are updated through a new dedicated page and index rather than rewriting all prior pages.

Run locally from repository root:

```bash
MPLBACKEND=Agg python -m adaptive_uav_sar.experiments.preparation_diagnostics --output-dir results/step6_8_preparation
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_experiment_preparation.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_8_5.txt
```

Next: confirm full local regression and inspect actual diagnostic outputs, then close Step 6.8. Step 6.9 will address experiment manifest, matched targets, epsilon assignment and physical episode deduplication. Step 6.10 will handle batch execution. No pilot performance results yet.


## Step 6.8.5 local validation closure

The supplied local regression reports 627 tests in 11.713 seconds, OK. The preparation archive verifies seven maps, 175 regional records, 42 map-scenario pairs (21 available), 63 selection records, 45 distinct physical coordinates and 192 floor diagnostic rows. These supersede earlier pending-validation notes.

## Step 6.9 design approvals and Step 6.9.1 implementation (2026-12-11)

The user approved all twelve Step 6.9 decisions before implementation:

1. E0/E1 for matched targets with empty actual eligibility labels.
2. Ordered union of applicable grids for overlapping labels, without adding unapproved epsilon levels to an individual scenario analysis.
3. Group A uses selected occurrences; B uses all matched targets; C uses B conditions with S2/S3 controls and S5/S7 sensitivity variants.
4. Preserve original selection provenance, actual eligibility and requested scenario labels separately.
5. Retain explicit S5/S7 E0 requests; nonzero epsilon is exclusive to S5/S7.
6. Use nested pilot/controlled/extended seed schedules; episode IDs are stable for shared effective inputs and seeds, never merge distinct seeds.
7. Coordinate-based target IDs; deterministic content-based experiment, request and episode IDs using canonical serialization and SHA-256.
8. Limit deduplication to approved candidate equivalences and identical requests; never merge merely because observed trajectories happen to match.
9. Compare exact effective initialized priors, policy implementations, masks, target, sensor, seed, geometry, budget, logging and simulation compatibility. Check the actual state initialization path, including normalization in positive-epsilon floor calls even when no valid zeros exist.
10. Verify effective inputs and actual small simulation behavior before enabling reuse; fail closed when verification is absent or fails. Compare movement, observations, region histories, belief diagnostics, outcomes and scalar metrics, excluding intentional request-label differences only.
11. Separate target registry/provenance, matched-target diagnostics, requested manifest and physical episode plan. Direct source episode references; no alias chains. Distinguish planned reuse from completed result reuse. Reused episodes are not independent samples.
12. Use compact checkpoints and region histories, disable full snapshots and individual plots/animations, keep entropy optional (off by default). Report requested rows, distinct configurations, unique physical episodes, and savings. Runtime/storage measurements belong to the pilot.

### Implementation roadmap

| Substep | Task | Status |
|---|---|---|
| 6.9.1 | Shared experiment configuration | Complete; 646 local tests passed |
| 6.9.2 | Target registry, provenance and matched eligibility | Implemented; 11 fixture tests passed; 6 real-map tests and local regression pending |
| 6.9.3 | Requested configuration matrix and deterministic IDs | Pending |
| 6.9.4 | Effective episode identity and equivalence verification | Pending |
| 6.9.5 | Manifest, physical episode plan, exports and workload reports | Pending |
| 6.9.6 | Integration, actual manifests, regression and documentation | Pending |

### Step 6.9.1 interfaces

New `adaptive_uav_sar/experiments/experiment_config.py` is a configuration-only module. It defines immutable protocol mappings for E0-E3, scenario-specific grids, groups, strategies and sensor schedules. `epsilon_ids_for_label(label)` returns the specific approved grid, including E0/E1 for `None`; `epsilon_ids_for_labels(labels)` returns the ordered union, including E0/E1 for an empty iterable. A None member of actual eligibility labels is invalid; use an empty tuple instead. Unknown labels are rejected. Keep union calculations separate from label-specific requests.

Frozen `StrategyConfig(strategy, epsilon_id='E0')` retains requested labels and exposes numeric `.epsilon`. It rejects unsupported strategy/epsilon IDs and nonzero floors on S1/S2/S3/S4/S6. `strategy_configurations(group, epsilon_ids)` returns an immutable ordered tuple, strategy first and then epsilon in protocol order. It accepts the two approved grids only, canonicalizes input order and repeated epsilon IDs, and performs no equivalence mapping.

| Group | Full grid requests | Partial grid requests |
|---|---:|---:|
| A | 13 | 9 |
| B | 13 | 9 |
| C | 10 | 6 |

A/B counts contain all seven E0 labels and six or two nonzero S5/S7 variants. C contains S2/S3 at E0 and all applicable S5/S7 levels. The two E0 pairs would reduce A/B counts to 11 or 7 and C to 8 or 4 only after verification in 6.9.4. Cross-corruption reuse is also deferred. Counts here are per map-target-label condition before sensor-seed expansion, not final workload counts.

Frozen `ExperimentConfig(seed_schedule='pilot', log_belief_entropy=False)` exposes `.sensor_seeds` (pilot 1000-1002, controlled 1000-1029, extended 1000-1099). `.simulation_config(sensor_seed=None)` uses the first selected seed if omitted, rejects other seeds outside the schedule, and delegates to `phase6_simulation_config()` with only seed and approved compact logging overrides: no full-map snapshots, compact checkpoints enabled, entropy configurable. Base probability floor remains zero; `.sensor()` returns the existing `DetectionModel(P_D=0.8)`. Region history capture is already unconditional. No cutoff, plotting, simulator execution or file export occurs in the configuration module. Existing generic simulator defaults remain unchanged. The current protocol does not allow arbitrary epsilon grids or seed schedules; this is a deliberate validation choice for the controlled suite.

`adaptive_uav_sar/experiments/preparation_diagnostics.py` now imports the shared epsilon mapping and label-specific helper. Only the duplicate hardcoded grid is replaced. Hypothetical preparation flooring and all previous CSV schemas remain unchanged. No changes to corruption, target selection, state, strategy, movement, sensing or Bayesian code.

### Validation

Main branch accessed read-only. Both supplied research documents matched the current GitHub blob hashes before updating (`e4c91a4a3936ebdc55165f00afa1cb4462a5cfe7`, `b9b0ac4db45654c7eb037662ca276abfb0f9e8d8`). The original preparation module was reconstructed and verified against blob `2fa21a1a9bb58caf48987da701e7bc12e828a15c` before the minimal edit. New and updated Python files compile. All 19 tests in `test_experiment_config.py` passed in 0.011 seconds against reconstructed main-branch dependencies. The five actual production dependency files (config, corruption_configs, detection_model, target_selection, regional_analysis) were individually matched to their GitHub blob hashes. No replacement implementations or stubs were used. The tests exercise the actual simulator config and detection model but do not run a full episode.

The existing Step 6.8 preparation archive independently confirms that all 192 floor-diagnostic rows, keyed by map, selection label, percentile and coordinate, match the new shared epsilon grids exactly. Applying the new Group A strategy expansion to the 63 existing selected records gives 699 requested strategy configurations before seed expansion (2,097 at three seeds; 20,970 at 30 seeds). These are partial request counts, not final manifest or deduplicated workload counts. No search performance results were generated.

The complete repository cannot be cloned into the container because GitHub DNS resolution fails; the full 627-test baseline and real preparation pipeline have not been rerun here. Expected local full regression after installation: 646 tests (627 + 19), pending confirmation. Run from the repository root:

```bash
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_experiment_config.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_experiment_preparation.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_9_1.txt
```

Next: validate locally, then implement 6.9.2 (the 45-coordinate registry, selection provenance and 315 recalculated map-target records). Reuse one candidate enumeration per map and index by coordinate. All twelve decisions are approved, but global IDs, actual matched-label counts, equivalence verification, manifest exports and final workload are not yet implemented. Batch execution remains in Step 6.10. No remote writes.


## Step 6.9.1 local validation closure and Step 6.9.2 matched-target preparation

The user-supplied `regression_step6_9_1.txt` reports 646 tests passed in 11.683 seconds, zero failures/errors, including the new configuration and existing preparation tests. Step 6.9.1 is closed.

### Implementation

New `adaptive_uav_sar/experiments/matched_targets.py` consumes the existing seven `PreparationReport` objects. `build_matched_targets(reports, config=None)` defaults to `phase6_simulation_config()` and returns a frozen `MatchedTargetRegistry` containing three tuples: `targets` (`PhysicalTarget`), `provenance` (`SelectionProvenance`), and `matched` (`MatchedTarget`). `target_id(position)` validates a nonnegative Python integer coordinate tuple and formats `R033_C037` for (33,37). Physical target records are sorted by coordinate; provenance by corruption protocol order, scenario protocol order and percentile; matched records by corruption then coordinate. Original `TargetSelection` records, including all selection diagnostics and distance strata, are preserved by reference. `MatchedTarget.candidate` stores freshly evaluated pre-floor `TargetCandidate` records, including probabilities, regional classes/masses/ranks and distance. Target-specific probability ratios can be derived from these values with the existing helper at export time.

The builder requires exactly one report for each C0-C6, a shared reference map, target-valid/traversable/reachable masks, start and obstacle policy. It rejects duplicate selection occurrence keys (corruption, selection label, percentile), inconsistent labels, stale selected candidate diagnostics and ineligible matched coordinates. It calls the existing `enumerate_candidates()` once per map within this builder, indexes by coordinate, and does not reselect targets. `prepare_diagnostics()` itself retains its prior preparation behavior. A matched eligible cell with no scenario predicate is retained. `MatchedTarget.eligibility_labels` is the actual tuple; `.requested_labels` returns that tuple or `(None,)` for unlabeled requests. `.epsilon_ids` uses the approved union rule; `.epsilon_ids_for_label(label)` validates membership and returns only that label's grid. The separate provenance relation supplies Group A selection labels; matched records supply Groups B/C. No strategy or sensor-seed expansion, floor application, simulation, deduplication or CSV export occurs in the builder. The module CLI prints registry and per-map eligibility/grid counts; it calls the existing preparation pipeline first, whose hypothetical floor diagnostics are unchanged.

### Verification

Main branch still exposes the Step 6.8 source tree; the Step 6.9.1 delivered files and successful local regression are used for the new shared configuration dependency and document baseline. No remote writes. Both new Python files compile. Eleven fixture-based unittest methods passed in 0.077 seconds in a reconstructed package using the actual `enumerate_candidates`, selection predicates, `RegionalAnalysis`, simulator config and delivered shared epsilon module. Tests deliberately supply synthetic regional diagnostics through a mock of `target_selection.analyze_regions`; they are not real-map integration tests. The main-branch target_selection, regional_analysis, corruption_configs and config source hashes were checked against their retrieved blob hashes. Full discovery encountered a missing `map_metrics` dependency during the real-map class setup; GitHub clone remains blocked by DNS. Six real-map integration tests are authored but unexecuted here. Expected local regression: 663 tests (646 + 17), pending local confirmation.

Independent archive cross-check: read all 63 selected coordinates and the 175 archived regional analysis records from Step 6.8; reconstructed exact support from the current two-hotspot generator formula, recorded wrap shifts, confidence support preservation and zeroed weighting regions. Reconstructed zero counts match all seven archived pre-floor counts, and the existing eligibility predicate reproduces all 63 original selection labels sets. Across 315 matched pairs, the resulting expected counts are:

| Map | Unlabeled | Multiple labels | Full epsilon grid | Partial grid |
|---|---:|---:|---:|---:|
| C0 | 0 | 0 | 36 | 9 |
| C1 | 12 | 0 | 25 | 20 |
| C2 | 5 | 0 | 20 | 25 |
| C3 | 0 | 0 | 36 | 9 |
| C4 | 1 | 10 | 28 | 17 |
| C5 | 0 | 10 | 36 | 9 |
| C6 | 1 | 0 | 36 | 9 |
| Total | 19 | 20 | 217 | 98 |

These are archive-derived expectations, not output from the full new builder on regenerated Phase 6 maps. The new real-map integration tests check these counts locally. Label memberships (overlap counted in each label): T1=187, T2=52, T3a=18, T3b=12, T4=43, T5=4; unlabeled=19. There are 335 label-specific matched conditions including the unlabeled rows, but only 315 physical map-target pairs. No search performance results or final workload claims.

Run from the repository root:

```bash
python -m unittest discover -s unittests -p 'test_matched_targets.py' -v
python -m adaptive_uav_sar.experiments.matched_targets
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_9_2.txt
```

Next: Step 6.9.3, expand Group A using selection provenance and Groups B/C using current requested labels and label-specific grids, across strategies and seed schedules; generate deterministic request/experiment IDs. Keep physical episode equivalence in 6.9.4, manifest exports in 6.9.5 and batch execution in 6.10.


## Step 6.9.2 local closure and Step 6.9.3 requested experiment matrix

The local regression log `regression_step6_9_2.txt` confirms 663 passing tests in 13.376 seconds, including all six previously pending real-map integration tests. The CLI output supplied by the user reproduces all expected matched-target counts from Step 6.9.2. That step is closed.

### Reading the matched-target table

| Column | Meaning |
|---|---|
| Map | Corruption configuration C0-C6. |
| Matched | Unique physical target coordinates evaluated under that corruption. |
| Unlabeled | Matched targets satisfying none of the six scenario predicates. |
| Multi-label | Matched targets satisfying more than one predicate. |
| Full grid | Targets whose union grid is E0/E1/E2/E3. |
| Partial grid | Targets whose union grid is E0/E1 only, including unlabeled targets. |

Eligibility counts are the number of matched map-target pairs satisfying each pre-floor scenario predicate, with overlaps counted in every applicable label. Unlabeled counts record pairs with no matching predicate.

### Implementation

New `adaptive_uav_sar/experiments/experiment_matrix.py` implements `build_experiment_matrix(reports, config=None)`. It builds the existing registry once and expands A from original selection occurrences and B/C from each matched record's requested labels, including None for unlabeled. It uses the label-specific grid, not the union grid for every label. A retains the original selection percentile; B/C have no assigned selection percentile. All provenance remains in `matrix.registry` and can be joined by target ID (and source corruption for local selections). The immutable `ExperimentRequest` contains request ID, group, corruption, target ID and coordinate, requested label, actual eligibility labels, selection percentile, `StrategyConfig`, and sensor seed. The immutable `ExperimentMatrix` contains experiment ID, protocol ID, experiment configuration, registry and ordered requests. No physical episodes are created or deduplicated.

`content_id` uses full SHA-256 over canonical JSON with sorted keys, compact separators and nonfinite values rejected. Protocol ID includes an explicit identity schema version, exact fingerprints of the six prepared arrays per map (dtype, shape and C-order bytes), start/obstacle policy, requested corruption configurations, simulator controls excluding individual seed, sensor probability, cutoff and strategy/epsilon rules. The request ID includes the protocol ID and all requested row fields. The experiment ID includes the protocol ID, selected configuration, sorted request IDs and original selection scope including requested distance. The seed schedule affects the experiment ID but not a request ID for an otherwise unchanged overlapping seed. This is an implementation decision to facilitate comparisons across nested schedules; it does not establish physical episode reuse. The actual simulator compatibility fingerprint and effective initialized arrays will be addressed in 6.9.4. The request identity version must change if request-generation semantics change. The conservative protocol hash can invalidate requests across all maps when any prepared map changes; this is intentional and is not the future effective episode identity.

`condition_key` is (corruption ID, coordinate, requested strategy, epsilon ID, sensor seed). `unique_named_conditions` counts these keys without declaring physical equivalence. No request is dropped. All A/C keys are present in B under the approved rules. Exports are deferred to 6.9.5 and execution to 6.10.

### Expected counts from locally validated inputs

The full-grid label memberships number 217 (187 T1 + 18 T3a + 12 T3b); partial-grid label memberships number 118 (52 T2 + 43 T4 + 4 T5 + 19 unlabeled). The 20 overlap memberships are additional partial label rows. A has 699 configurations from 63 original selection occurrences. B has 217*13 + 118*9 = 3883 requests per seed; C has 217*10 + 118*6 = 2878. Distinct named conditions across all groups number 217*13 + 98*9 = 3703 per seed.

| Scope | A | B | C | Total requests | Distinct named conditions |
|---|---:|---:|---:|---:|---:|
| One seed | 699 | 3883 | 2878 | 7460 | 3703 |
| Pilot | 2097 | 11649 | 8634 | 22380 | 11109 |
| Controlled | 20970 | 116490 | 86340 | 223800 | 111090 |
| Extended | 69900 | 388300 | 287800 | 746000 | 370300 |

These are arithmetic expectations from validated inputs, not the output of the full matrix builder on regenerated maps, physical episode counts, or search results.

### Validation and next step

Read-only main branch tree `b17f4b26acc82e5ab83c67e56238cd323118a88c` now contains Steps 6.9.1 and 6.9.2. Local delivered experiment_config.py, matched_targets.py and both previous research documents match the remote Git blob hashes. No remote writes. Thirteen fixture-based tests passed in 0.572 seconds in the reconstructed package using the existing real config, registry and target enumeration with mocked synthetic regional diagnostics. Three real-map integration tests were authored; their class setup could not run here because the reconstructed package lacks map_metrics.py and the complete preparation stack. Both delivered Python files compile. Expected local full regression: 679 tests (663 + 16). No simulation episodes executed.

```bash
python -m unittest discover -s unittests -p 'test_experiment_matrix.py' -v
python -m adaptive_uav_sar.experiments.experiment_matrix --seed-schedule pilot
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_9_3.txt
```

Next: verify local matrix counts and full regression, then Step 6.9.4 effective-input fingerprints, restricted equivalence rules and fail-closed verification. No physical episode identity or reuse has been established yet.

## Step 6.9.4: Restricted physical episode identity and verified reuse

Step 6.9.3 was locally validated: 679 tests passed in 15.072 seconds. The actual pilot matrix contains 22,380 requests and 11,109 distinct named conditions, exactly as expected. Its experiment ID is `exp_295946fda1057eda8627c1c89cd3321fb364cf64c13835576e26a5abab349b75` and protocol ID is `protocol_f86645d70d1e37731158b6c88f93a3f1bed81087e7380360475a39c954e1b983` for the supplied local run.

The request matrix records every analysis condition separately. The episode plan identifies which conditions can reference the same simulation. Reuse never deletes an analysis row or creates an independent repeat from a reused result. Preserve the requested metadata and source episode identity separately when building the manifest and interpreting results. In particular, do not copy the source trial's corruption label, requested strategy, epsilon, or pre-floor scenario diagnostics onto an aliased request. Reconstruct those fields from the requested condition. No pilot outcomes have been generated yet.

### Effective-input identity

`run_simulation.resolve_episode_inputs` is shared by the existing runner and the new identity planner. It resolves the actual prior, policy and episode-specific floor configuration. The planner constructs the real `SimulationState`, without moving the UAV or making sensor observations. It fingerprints the exact initialized prior and internal Bayesian weights, target-valid and effective UAV-traversable masks, and prepared reachability. Array identity includes dtype, shape, exact bytes and strides. Array layout is included conservatively because floating-point reduction order may depend on layout. The effective policy class, target coordinate, sensor seed, sensor settings and all remaining simulator controls are also included. The floor parameter is represented through its initialized state effect, rather than the original requested numeric value; this permits E0 and genuinely unchanged full-support inputs to match. The compatibility fingerprint hashes the relevant execution sources, Python and NumPy versions, runtime platform and byte order. Source or environment changes conservatively invalidate physical episode IDs. It is not a guarantee of identical execution on arbitrary untracked numerical builds.

The planner rebuilds the requested matrix from the supplied reports and validates the IDs, registry and requests before planning; this is a conservative extra preparation-analysis pass, not new map generation. Initialization is cached per map, policy label and epsilon, since the current initialization's prior and weights do not depend on the explicit target or sensor RNG. The target and seed are added separately to each effective identity. The graph admits only the approved rules below, comparing exact effective records for every join, including transitive roots. A required mismatch rejects the plan; optional R8 mismatches retain separate episodes. Full SHA-256 `ep_` IDs include the effective-input fingerprint and canonical approved named scope. The scope ensures unrelated equal signatures do not collapse by accident. Group and scenario labels are excluded from physical identity. Seed schedules remain nested, so overlapping seeds retain the same episode IDs under identical compatibility and protocol inputs.

### Approved rules and expected workload

| Rule | Condition for reuse | Expected pilot savings |
|---|---|---:|
| R1 | Same named map, target, strategy, epsilon and sensor seed across analysis requests | 11271 |
| R2 | S5(E0) with S3 on the same map, target and seed | 945 |
| R3 | S7(E0) with S2 on the same map, target and seed | 945 |
| R4 | S1 across maps, using C0 as canonical source | 810 |
| R5 | S4 across maps, using C0 as canonical source | 810 |
| R6 | S6 across maps, using C0 as canonical source | 810 |
| R7 | S3(C0) with S1(C0) at the same target and seed | 135 |
| R8 | Nonzero flooring on a map with no valid zero-probability cells, only if exact initialized inputs equal the unfloored control | 0 |

R8 is conditional: even a zero-free map may be renormalized by floor preprocessing, so zero support count alone is not enough. This protocol's seven maps contain valid zeros. No arbitrary cross-map corrupted-prior reuse, cross-seed reuse, cross-target reuse, or merges based on coincidental trajectories are authorized. Rules apply in the table's order so savings are attributable without double counting. The internal equivalence forest is flattened into direct request-to-episode links.

| Scope | Requests | Distinct named conditions | Expected physical episodes |
|---|---:|---:|---:|
| One seed | 7460 | 3703 | 2218 |
| Pilot | 22380 | 11109 | 6654 |
| Controlled | 223800 | 111090 | 66540 |
| Extended | 746000 | 370300 | 221800 |

The expected overall pilot reduction is 15,726 / 22,380 (70.27%). These are arithmetic expectations, conditional on passing exact-input and runtime verification. They are not measured search outcomes or a verified plan until the new local command completes successfully.

### Verification and provenance

For every applied rule, run a deterministic representative pair through the production runner with compact logging. Repeat both conditions with a very large snapshot interval to obtain full initial and final posterior arrays. Compare all result dataclass fields and summary scalars except the original strategy label and requested floor parameter. Verify the diagnostic runs against the compact runs, ignoring only the intentional snapshot configuration/history difference. This checks actual initial and final beliefs, motion and observation histories, region visits, belief checkpoints, termination, update count, and recovery metrics. Prefer a genuinely corrupted map for R2/R3. R8, if applied, receives witnesses for each policy and positive epsilon actually merged. Separate tiny real-run integration tests cover both R8 policies and all nonzero epsilons on a full-support map and reject a zero-free renormalization mismatch. Real-map integration tests also reject changes in target, seed, sensor, policy, budget and support correction. These checks are representative behavior tests, supplemented by exact input equality for every merged condition; they are not an exhaustive rerun of all requested episodes.

The planner must not publish a plan if a required witness fails. The expected pilot verification command executes 28 validation-only simulations (seven rules, four runs each), not included in the pilot dataset. `EpisodePlan` stores direct `EpisodeAssignment` links, `PhysicalEpisode` source requests and effective inputs, per-rule witness records and savings, and the compatibility ID. All records are immutable. `source_request_id` identifies the canonical named condition's deterministically chosen analysis row. The manifest and physical execution table will be exported in 6.9.5; the batch runner remains deferred to 6.10. No existing performance results are reused merely because a plan exists.

## Step 6.9.5: Export the verified experiment plan

The local Step 6.9.4 CLI confirmed 22,380 requests, 11,109 named conditions and 6,654 unique physical episodes. All seven applicable rules passed, with one representative witness each and zero exact-input mismatches retained; R8 was not applicable. There were 28 verification-only simulations, not pilot observations. The full regression passed 700 tests in 22.656 seconds.

The manifest exporter takes the existing experiment matrix, verified episode plan and preparation reports. It checks that their experiment identities, request links, canonical sources, counts and rule evidence agree. It rebuilds the request matrix from the reports to reject stale preparation inputs; it does not regenerate maps or execute episodes. The CLI prepares maps and performs the existing representative equivalence checks before invoking the exporter. A new output directory is required; failed writes remove the newly created partial directory. Exports use stable ordering and explicit CSV headers, including for empty tables. No results are marked completed.

| File | Contents | Pilot rows |
|---|---|---:|
| experiment_config.json | Protocol, experiment and compatibility IDs, settings, seeds, strategy rules, map fingerprints and diagnostics, SHA-256 checksums of other eight files | One object |
| target_registry.csv | Unique coordinate IDs and zero-based row/column | 45 |
| target_provenance.csv | Selection map, label, percentile, distance and pre-floor diagnostics | 63 |
| matched_targets.csv | Actual pre-floor eligibility, union epsilon grid and target diagnostics under each map | 315 |
| manifest.csv | Each requested analysis condition, requested map/label/strategy/epsilon/seed, pre-floor diagnostics and direct source episode/request IDs | 22380 |
| episode_plan.csv | Canonical execution conditions, effective input fingerprints, request count and planned status | 6654 |
| skipped_scenarios.csv | Original Group A unavailable scenarios or unfilled selection slots and reasons | 21 |
| equivalence_report.json | Rule-specific savings, exact mismatch counts and representative witness conditions | One object |
| workload_summary.json | Counts, per-seed and per-rule savings, explicitly projected other scopes | One object |

The manifest never substitutes a source episode's corruption or strategy metadata for the requested condition. It uses semicolon-separated lists in CSV, empty cells for absent eligibility or percentile, and the explicit `unlabeled` requested label for B/C conditions with no scenario. `planned_reuse=True` means a request refers to another canonical source, not that a result exists. `source_episode_id` always points directly to an episode row. The canonical row carries no reuse rules. The runner must join actual results using the physical episode ID and reconstruct request-specific metadata during analysis rather than blindly copying source summary rows. Shared results must not be counted as independent replicates.

The configuration includes strict JSON (nonfinite diagnostics are represented by strings) and content digests for the eight companion files. These are integrity checks, not a signature or proof of verification. Export consumes a trusted in-memory plan from the verified builder and performs structural consistency checks, not a new equivalence proof. Phase 6.10 must check the current compatibility ID and artifact integrity before execution. Prepared maps are reproducibly regenerated and compared with their stored fingerprints; raw map arrays are not exported in this step. Runtime and storage estimates remain null until pilot measurements. Controlled and extended counts are projections, not separately verified execution plans. No batch execution, resumption, scheduling, or performance analysis is implemented here.

## Step 6.9.6: Final integration and manifest audit

Step 6.9.5 is locally validated: `regression_step6_9_5.txt` reports 711 passing tests in 30.803 seconds, including all eleven manifest tests. The local CLI exported nine files, 22,380 analysis requests and 6,654 planned physical episodes after 28 verification-only simulations. The supplied `phase6_pilot_manifest.zip` was independently inspected using Python's standard library, without running the simulator or modifying the archive. macOS ZIP metadata was ignored.

The audit passed 18 checks: nine intended files and eight SHA-256 checksums; six CSV row counts; primary key uniqueness; full map-target Cartesian product; coordinate identity; direct request links and canonical sources; no cross-target or cross-seed reuse; exact episode request counts; planned status and reuse flags; request diagnostics; provenance eligibility; complete group expansion and label-specific epsilon rules; numeric epsilon mapping; unavailable scenario accounting; group and named-condition counts; per-seed counts; rule evidence and savings; and consistent experiment and compatibility IDs. The audit reconstructed the expected request set from the exported target tables and strategy rules and compared it with every manifest row. Unlabeled requests are explicitly encoded as `unlabeled` while empty eligibility lists remain empty.

| Pilot metric | Verified count |
|---|---:|
| Physical targets | 45 |
| Original selections | 63 |
| Matched map-target pairs | 315 |
| Unavailable Group A scenarios | 21 |
| Group A requests | 2097 |
| Group B requests | 11649 |
| Group C requests | 8634 |
| Total requests | 22380 |
| Named conditions | 11109 |
| Planned physical episodes | 6654 |
| Physical episodes per seed | 2218 |
| Eliminated requests | 15726 |
| Validation-only runs in exported plan | 28 |
| Completed pilot episodes | 0 |

The exported CSV/JSON files total 15,175,352 bytes (about 15.18 MB), excluding ZIP metadata. This is planning-artifact size, not simulation-result storage. Each physical episode serves between 2 and 17 analysis requests; the average is approximately 3.36. Canonical physical episode counts by strategy are S1=135, S2=945, S3=810, S4=135, S5=2247, S6=135, S7=2247. These counts describe canonical executions, not requested strategy sample sizes. The 70.27% reduction is in execution count, not measured elapsed time. Controlled and extended scopes remain projections (66,540 and 221,800 episodes).

Verified local identifiers:

- Experiment: `exp_295946fda1057eda8627c1c89cd3321fb364cf64c13835576e26a5abab349b75`
- Protocol: `protocol_f86645d70d1e37731158b6c88f93a3f1bed81087e7380360475a39c954e1b983`
- Compatibility: `compat_059e64227b60014c656235a5868151147afad08f846b0fb589b217134a9e703a`

The audit establishes exported structural consistency and checksums, not a new independent simulation-equivalence proof or regeneration of map fingerprints. Runtime equivalence evidence comes from the user's local Step 6.9.4/6.9.5 runs. Checksums are not authentication. No new simulator code or tests were needed for this documentation-only closure; the 711-test baseline remains unchanged. No pilot performance results exist.

Step 6.9 is complete. Step 6.10 should begin by discussing batch execution design: input/schema/checksum and compatibility validation, regenerated map and effective-input checks, canonical episode execution, compact durable results, failure handling, resume semantics, parallelism, and measured pilot runtime/storage. Keep the manifest immutable, preserve requested metadata when joining results, and never treat aliases as independent observations. Do not begin the full pilot before the batch runner is validated.


## Step 6.10.1: Approved batch execution architecture

All 25 design decisions were approved by the user. The original experimental protocol and manifest are unchanged. Execute only canonical physical episodes with `run_prepared_trial()`, using fresh state, exact sensor seeds and reusable immutable prepared scenarios. Validate the nine input artifacts, runtime compatibility, regenerated maps and initialized inputs before any search. Retain the original witness evidence rather than rerunning it on every startup. Save exact copies of inputs and shared maps. Use SQLite with atomic episode transactions, compact scalar and history records, a single coordinator writer, exclusive coordinator locking and bounded process-based workers using spawn. Default to one worker; stop on unexpected errors unless explicitly configured otherwise. Separate handled simulator termination from infrastructure failures. Resume at episode boundaries, preserve committed results and require explicit retry policy for errors. Restore requested metadata explicitly when joining canonical results; store histories once and preserve matched dependencies. Require explicit CLI scope, isolate repeated validation batches, and obtain approval after measured resource benchmarks before the full pilot. No implicit import of validation results into the pilot.

| Step | Work |
|---|---|
| 6.10.1 | Architecture and design decisions (approved) |
| 6.10.2 | Manifest loading and compatibility validation |
| 6.10.3 | Single physical episode execution |
| 6.10.4 | Transactional result persistence |
| 6.10.5 | Serial batch execution and progress |
| 6.10.6 | Safe interruption and resumption |
| 6.10.7 | Parallel execution |
| 6.10.8 | Analysis reconstruction and batch exports |
| 6.10.9 | Integrated validation and computational benchmarking |
| 6.10.10 | Full pilot execution, subject to approval |
| 6.10.11 | Final execution audit and documentation |

This refinement incorporates the initial pilot into Step 6.10; do not mark the older Step 6.11 pilot milestone complete until actual validation and execution have been reconciled. Controlled execution and statistical analysis remain future work.

## Step 6.10.2: Manifest loader and compatibility validation

Added `adaptive_uav_sar/experiments/manifest_loader.py` and `unittests/test_manifest_loader.py`. No fingerprinted source file was modified. `read_artifacts()` captures the nine required files as bytes, rejects unsupported schemas, invalid JSON and mismatched SHA-256 digests. This preliminary check alone does not authorize execution. `load_manifest()` checks the exact current simulator compatibility ID, recreates the approved experiment configuration, regenerates preparation reports and the request matrix, then checks the experiment/protocol identities. It reuses the existing private initialization, effective-input, approved graph and assembly helpers from `episode_identity.py` without running `verify_pair()`. The target-independent initialization cache follows the existing planner. Every named condition is checked, including aliases, rather than checking only canonical rows.

Archived witness conditions and run counts must match the required graph witnesses. The deterministic v1 exporter writes an expected plan to a temporary directory. Comparing all nine expected files byte-for-byte with the captured originals checks schemas, values, map fingerprints, request/provenance links, canonical IDs, effective input fingerprints, savings and workload metadata. Rehashed alterations still fail. Noncanonical formatting is intentionally rejected as well. The source directory is never modified; unrelated entries such as `.DS_Store` are ignored. The loader returns a frozen `ValidatedManifest` containing the typed matrix, canonical plan, read-only scenario and artifact mappings, and SHA-256 digest of the configuration (which records the other eight digests). Use the captured bytes for future execution input copies, not a fresh read of the original directory.

This validates trusted previously generated evidence and exact current inputs; it is not an independent repeat of the 28 witness simulations, nor does it authenticate the origin of the manifest. A changed runtime or fingerprinted source requires a new compatible plan; do not bypass the check. The private helper coupling is intentional to avoid changing the existing compatibility ID and duplicating deduplication rules; future changes to the v1 identity/export interfaces require corresponding loader tests.

Validation-only command:

```bash
python -m adaptive_uav_sar.experiments.manifest_loader --manifest-dir results/phase6_pilot_manifest
```

No pilot episode execution, result persistence, parallelism or resume logic was added. The next implementation step is 6.10.3, after local validation.

### Validation status

Both new Python files compile. Seven standalone artifact-integrity tests passed (0.021 seconds). The actual uploaded pilot ZIP passed the new reader's nine-file and eight-checksum validation. Seven additional real-map integration tests were authored but not run here: the complete GitHub repository cannot be cloned into the execution container because DNS resolution fails. Relevant source files and tests were read using the GitHub connector. The 711-test local regression remains the latest verified full baseline. Expected new total is 725 tests (711 + 14), pending local validation. No pilot episodes or new equivalence witnesses were executed here. The real-map test class generates an authentic test manifest with the existing validation-only witnesses once, then explicitly guards against simulation execution during loading.

```bash
python -m unittest discover -s unittests -p 'test_manifest_loader.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_2.txt
```


## Step 6.10.2 validation closure and Step 6.10.3 single episode execution

The local regression log confirms 725 tests passed in 51.636 seconds (all 14 loader tests included). The original pilot manifest validated successfully: 22,380 requests, 6,654 canonical episodes, 28 archived validation-only simulations and zero simulations executed by the loader. Step 6.10.2 is closed.

Step 6.10.3 adds `experiments/episode_executor.py` and `unittests/test_episode_executor.py`. `EpisodeExecutor(validated)` indexes canonical episode IDs from a `ValidatedManifest` and checks current simulator compatibility once at construction. `execute(episode_id)` accepts only a canonical ID, uses the prepared map and existing `ExperimentConfig`/`StrategyConfig` controls, and invokes `run_prepared_trial()` once for the explicit target and one strategy. It checks the returned strategy, target, seed, sensor, floor and compact logging contract. `EpisodePayload` contains the experiment ID, manifest digest, canonical `PhysicalEpisode`, immutable scalar summary pairs from `summary_rows()`, existing immutable belief checkpoints and region visits, and separate elapsed simulation and extraction times. Summary fields are canonical, not requested analysis labels; reconstruct requested metadata later in 6.10.8. No full snapshots, trajectory, map arrays or mutable state are returned. S6 retains its non-operational belief flag. Unexpected errors propagate; handled simulated abnormal terminations remain results. No persistence, retry, scheduling or parallel workers are implemented. Compatibility is checked on executor construction; the future coordinator must prevent code/environment changes during a run.

Both new Python files compile. Three scalar extraction tests passed in this environment; eight integration test methods require the complete repository locally (container GitHub DNS failed). Integration tests use a fresh authentic test manifest, and include real simulations, direct runner comparisons, reproducibility and serialization; these are validation runs, not pilot data. Expected full regression: 736 tests (725 + 11), pending local verification. No pilot episodes were executed here. No existing fingerprinted source was modified. Next: 6.10.4 after validation.


## Step 6.10.3 validation closure and Step 6.10.4 transactional persistence

The local regression passed all 736 tests in 61.360 seconds, including the 11 executor tests. Step 6.10.3 is closed. No pilot execution has started.

Step 6.10.4 adds `adaptive_uav_sar/experiments/result_store.py` and `unittests/test_result_store.py`. `ResultStore(path, validated, episode_ids, create=True)` creates a new SQLite database exclusively for an explicit nonempty subset of canonical IDs. The parent directory must exist. Reopening with `create=False` requires the same validated manifest and scope; a missing database is not created. Store metadata records schema version, experiment ID, manifest digest, compatibility ID and sorted scope. Each episode also retains its canonical identity. No analysis aliases are scheduled or stored as separate results.

The seven tables are `run_metadata`, `episode_status`, `execution_attempts`, `execution_errors`, `episode_results`, `belief_diagnostics` and `region_history`. SQLite foreign keys, unique keys, explicit `BEGIN IMMEDIATE` transactions and FULL synchronous mode protect the database. The scalar summary and individual history records are strict JSON in relational rows; this preserves native null/Boolean/numeric types and avoids duplicating the scientific field schema. History rows have an explicit zero-based ordinal. This is a deliberate schema choice; the later CSV exporter will flatten JSON. No full maps or event trajectories are stored here.

`begin_episode(id)` changes pending to running and returns an attempt number. `commit_episode(payload, attempt)` checks canonical identity, key controls, termination, required checkpoints, history counts and runtime values. It inserts the summary and both histories and marks the attempt and episode completed in one transaction. It returns elapsed persistence time (including validation and serialization); storing aggregate persistence timings is deferred to the coordinator. If any insertion or completion update fails, the whole result transaction rolls back and the previously committed running attempt remains. A legitimate unsuccessful search still receives completed execution status. `record_error(id, attempt, message)` writes a separate infrastructure error without any scientific result. `statuses()` and `read_result(id)` read the persisted records without replay. The store checks scope, foreign keys, result counts and attempt consistency on open; this is not a cryptographic integrity guarantee for arbitrary database edits. It does not authenticate simulator outputs or recalculate scientific metrics.

Retry and interrupted-attempt transitions are intentionally deferred to Step 6.10.6. Coordinator process locking, immutable input copies, shared map exports, execution directory metadata and scheduling will be integrated in subsequent steps. This module alone does not launch searches. It does not change any fingerprinted simulation code.

Validation: both new Python files compile. All 12 delivered database test methods passed in an isolated harness (0.226 s) using synthetic configuration, episode and history fixtures in place of the real simulator setup; this exercised actual SQLite writes, reopening, duplicate prevention, and late failure rollback. The complete real-map test fixture and full regression have not been run in this environment. The actual test file reuses the existing executor integration fixture, which generates an authentic manifest and a validation episode. Expected full regression: 748 tests (736 + 12). No pilot results have been generated. Step 6.10.4 remains pending local integration validation.

```bash
python -m unittest discover -s unittests -p 'test_result_store.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_4.txt
```


## Step 6.10.4 validation closure and Step 6.10.5 serial batch execution

The local Step 6.10.4 regression passed all 748 tests in 71.424 seconds, including all 12 result store tests. Step 6.10.4 is closed. No pilot execution has started.

Step 6.10.5 adds `adaptive_uav_sar/experiments/batch_runner.py`, `adaptive_uav_sar/run_experiments.py` and `unittests/test_batch_runner.py`. The coordinator accepts a validated manifest and either an explicit ordered tuple of distinct canonical episode IDs or a positive limit smaller than the full plan. Limit selection sorts canonical IDs lexicographically; it is deterministic but not necessarily scientifically representative. Full scope is refused, and no `--all` or resume command is enabled. The CLI supports `validate` and `run`, with `--workers 1` only. Explicit validation runs remain separate from the future pilot.

`run_serial()` creates an exclusive new output directory, copies the exact nine captured input files into `inputs/`, and saves distinct prepared arrays into `scenarios/shared_maps.npz`. Array fingerprints serve as archive keys; `execution_config.json` maps each corruption and field to its array key, records the archive checksum, experiment/manifest/compatibility IDs, ordered scope, runtime and Git provenance, and validation-only purpose. Common arrays are stored only once even when used by multiple scenarios. Git information is null if unavailable. No new map generation is performed by the coordinator beyond the initial manifest validation. Existing directories are never reused. A setup error can leave an incomplete directory for inspection; use a fresh directory for another validation run.

The runner constructs one executor and one SQLite store, claims each episode, executes it, commits the complete payload and reports progress. Each completed scientific result is durable before the next episode starts. Unexpected executor errors are recorded in the database and stop execution by default; `--continue-on-error` explicitly allows subsequent episodes after such errors and returns nonzero CLI status if errors remain. Persistence or reporting failures always stop. KeyboardInterrupt propagates; a running attempt may remain until recovery is implemented. The SQLite database is authoritative, and the JSON-lines `execution.log` and atomic-replacement `execution_summary.json` are derived bookkeeping. The summary contains durable status counts, elapsed time and aggregate simulation/extraction/persistence timings for successful commits; these timing totals and the log are not transactionally durable with the scientific result. A hard crash or filesystem failure can leave the summary missing or stale. The elapsed time includes directory setup but not manifest loading; benchmarking will measure validation separately. A fresh exclusive directory and store prevent reuse at this stage; a coordinator lock for reopening and retry transitions belongs to Step 6.10.6. No parallelism, reconstruction, CSV exports or full pilot execution have been added.

Testing: all three new Python files compile. All 12 delivered test methods passed in an isolated harness (0.243 s), exercising real batch orchestration, SQLite, archive writing, CLI parsing and injected failures using synthetic maps and simulator payloads. Authentic simulator integration and the full regression remain pending locally. Expected regression count is 760 (748 + 12). The supplied test file uses the actual executor fixture, not the synthetic harness. No actual pilot results have been produced here. No fingerprinted source files were changed.

```bash
python -m unittest discover -s unittests -p 'test_batch_runner.py' -v
python -m adaptive_uav_sar.run_experiments run --manifest-dir results/phase6_pilot_manifest --output-dir results/step6_10_5_validation --limit 3 --workers 1
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_5.txt
```

After the local checks, close Step 6.10.5 and continue to 6.10.6 (interruption and resumption), preferably in a new chat. Full pilot still requires separate approval after benchmarking.


## Step 6.10.5 validation closure and Step 6.10.6 interruption and resumption

The local Step 6.10.5 regression passed all 760 tests in 84.547 seconds, including the 12 batch runner tests. The actual serial validation run completed 3 of 3 episodes with zero errors, pending, running or interrupted episodes. Elapsed batch time (excluding manifest loading) was 0.085029 s, simulation time 0.038346 s, extraction 0.002300 s and persistence 0.001996 s. Measured throughput was 35.282 episodes/s for this tiny subset, which is not a representative estimate of the full pilot. Step 6.10.5 is closed. The three results are validation-only and do not count toward pilot execution.

### Recovery behavior

Step 6.10.6 adds `experiments/coordinator_lock.py` and `unittests/test_resume_execution.py`, and updates `experiments/result_store.py`, `experiments/batch_runner.py` and `run_experiments.py`. No schema migration is needed. A fresh run and any resume/status operation acquire a nonblocking exclusive POSIX flock on `coordinator.lock` inside the execution directory. The lock file remains permanently in place and the OS releases the lock when its owner exits or dies. Never remove the lock file while any process might own it. This is cooperative locking for a local macOS/Linux filesystem; Windows and distributed/network-filesystem coordination are not implemented. Direct ResultStore callers must respect the coordinator lock when recovering attempts.

Resume validates the nine archived inputs from `inputs/` using `load_manifest`, not the original source directory. It checks execution configuration identity, the original proper validation scope, shared archive checksum and exact regenerated array fingerprints; it opens the existing store with the same scope and verifies stored identities, attempt history, foreign keys, completion/history counts and the readable compact records and key controls of every completed episode. These checks detect inconsistencies, not arbitrary malicious modification or scientific correctness. Execution configuration ordering is preserved from the archive; the v1 store binds the set of selected IDs, not their order. The compatibility fingerprint is unchanged because no fingerprinted simulation source is modified.

A running attempt left by a crash or failed persistence is converted to interrupted in a single transaction after obtaining the lock. A pending or interrupted episode can start a new attempt; an error can start one only with explicit `--retry-errors`. Attempt numbers monotonically increase, old error/interrupt records remain, and completed results are never replayed or overwritten. Each invocation attempts each eligible ID at most once. A valid simulated unsuccessful termination remains a completed scientific result. A keyboard interrupt propagates and can leave a running attempt; a later resume recovers it. A hard interruption after commit but before writing the derived log cannot cause replay because SQLite controls eligibility. Database/reporting errors stop; executor exceptions stop by default, or continue only with explicit `--continue-on-error` on the current invocation. No new scope, changed seeds, new target selection or full pilot is allowed. A partially initialized directory without valid metadata and store is rejected; it is not automatically repaired.

### CLI and bookkeeping

```
python -m adaptive_uav_sar.run_experiments status --output-dir results/step6_10_5_validation
python -m adaptive_uav_sar.run_experiments resume --output-dir results/step6_10_5_validation --workers 1
```

Status acquires the same lock, checks saved data, and reports durable counts without recovering attempts or running simulations. It refuses active directories; opening SQLite can perform its normal journal recovery. The completed Step 6.10.5 directory can be resumed as a no-op with 3 previously completed and 0 newly completed. Resume appends to the existing execution log and replaces the derived summary; the original inputs, map archive and execution configuration are not overwritten. `--retry-errors` explicitly includes errored episodes; it is not an automatic retry loop. The CLI exits nonzero if resume ends with incomplete scope. The full pilot remains disabled.

Summary counts and simulation/extraction timings are cumulative from committed SQLite rows. Elapsed, persistence and throughput refer only to the current invocation, with throughput based on newly completed episodes; previous persistence time is not recoverable reliably from SQLite v1. The summary identifies these timing semantics explicitly. Manifest validation is excluded from elapsed time, and resume auditing is included. Log/summary are derived and may be stale after a hard crash; never use them to determine which episodes to repeat. Status is authoritative for durable counts. Benchmarking should separately measure validation, resume audit, progress reporting overhead and any cumulative wall time needed across invocations.

### Tests and next step

Four production Python modules (one new, three replaced) and one new test module compile. The isolated harness executed 38 methods: 12 previous result-store tests, 12 previous serial batch tests and 14 new recovery tests, using real SQLite, filesystem/map operations and cross-process flock with synthetic simulator/manifest fixtures. The new tests use the existing authentic executor fixture in the actual repository; genuine map/manifest/simulator integration and the full regression are pending local execution. Expected full regression: 774 tests (760 + 14). No additional pilot results were generated here. No remote GitHub changes were made. Proceed to 6.10.7 parallel execution only after local validation. Full pilot still requires separate approval after benchmarking.

```bash
python -m unittest discover -s unittests -p 'test_resume_execution.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_6.txt
```


## Step 6.10.7 - Parallel execution (implemented; local integration pending)

Step 6.10.6 closed: 774 local regression tests passed in 133.189 seconds, including all 14 recovery tests. The existing three-episode validation run resumed with 3 previously completed, 0 newly completed and 0 errors. Its cumulative simulation/extraction timings were unchanged. The full pilot has not started.

The CLI now accepts positive integer worker counts for `run` and `resume`, defaulting to one. One worker retains the in-process serial path. More than one uses `ProcessPoolExecutor` with an explicit spawn context. Each process validates the archived manifest and checks identity against the coordinator once during initialization, then reuses its own executor and prepared maps. Only compact payloads or ordinary exception envelopes cross processes. No worker opens the result store or writes execution artifacts. The coordinator claims an episode before submission, keeps at most one outstanding task per worker, and commits returned payloads under the original attempt number. The actual worker count is capped by the number of eligible episodes. Scientific identity is independent of worker count and completion order. The initial worker count stays in execution_config.json; each invocation records its requested count in the log and derived summary. Existing v1 stores and serial directories remain compatible.

On ordinary executor errors, record the error separately and stop by default, or continue if explicitly requested. Pool failures, initialization/transport failures, persistence failures and interruption stop scheduling. Closing the iterator cancels queued futures and waits for running workers before releasing the lock. Uncommitted claims remain running for explicit recovery; completed results are never repeated. Ctrl-C is handled by the coordinator, with workers ignoring SIGINT; shutdown can wait for in-flight simulations. No mid-episode checkpoint or immediate forced worker termination is implemented. Hard coordinator death may leave worker computations briefly running, but workers cannot commit results. The OS lock protects coordinator operations.

Startup revalidates the manifest once per worker, increasing startup cost and memory; benchmark this before choosing a production worker count. The existing elapsed time includes worker startup but excludes coordinator manifest loading. Parallel summed simulation/extraction times are CPU-work-like wall-time totals across episodes and may exceed invocation elapsed time. They are not elapsed batch times. Full pilot remains blocked; no `--all` support yet.

Files: new experiments/parallel_execution.py and unittests/test_parallel_execution.py; replace experiments/batch_runner.py, package run_experiments.py and unittests/test_batch_runner.py (the former invalid-worker test now rejects 0 rather than 2). No fingerprinted simulator code or database schema changes. The implementation uses the locally delivered 6.10.6 source, since GitHub main inspected during implementation was still at 6.10.5. Verify local files and commit the latest versions before relying on remote source.

Verification here: 42 isolated tests passed in 1.401 seconds (12 store, 12 serial batch, 14 recovery, 4 new scheduler tests) with synthetic simulator fixtures and real SQLite. Separate actual spawn probe with importable synthetic worker fixture passed two-process payload/error transport and abrupt worker death propagation. Four new authentic integration tests remain to run locally; expected total regression count 782 (774 + 8). No actual pilot simulations were run here.

```bash
python -m unittest discover -s unittests -p 'test_parallel_execution.py' -v
python -m adaptive_uav_sar.run_experiments run --manifest-dir results/phase6_pilot_manifest --output-dir results/step6_10_7_parallel --limit 21 --workers 2
python -m adaptive_uav_sar.run_experiments run --manifest-dir results/phase6_pilot_manifest --output-dir results/step6_10_7_serial --limit 21 --workers 1
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_7.txt
```

Next: Step 6.10.8 analysis reconstruction and batch exports after local validation. Keep all validation runs separate from the full pilot, which requires separate approval after representative benchmarking.


## Step 6.10.8 - Analysis reconstruction and batch exports (implemented; local integration pending)

### Close Step 6.10.7

The local regression passed all 782 tests in 162.399 seconds, including the actual spawn equivalence test and all eight parallel execution tests. Both validation runs completed 21 canonical episodes with no errors. Serial (one worker) elapsed time was 0.670981167 s, and parallel (two workers) elapsed time was 3.118965083 s; aggregate simulation times were 0.574862295 s and 0.577588873 s, respectively. The measured speedup was approximately 0.215x and efficiency 10.8%. These small batches are dominated by overhead and should not determine the pilot worker count. The separate manual 21-episode database equality comparison output was not supplied; the automated equivalence integration test passed. No full pilot execution has started.

### What reconstruction does

The existing manifest and equivalence plan remain unchanged. Step 6.10.8 adds `experiments/analysis_reconstruction.py` and `experiments/batch_exports.py`. The CLI gains `export`. These operations reuse audited canonical physical results, not new simulation runs. Export takes the existing coordinator lock, revalidates archived manifest bytes, execution scope, compatibility and shared maps, opens the existing SQLite store, and audits its committed results. It never recovers attempts, retries errors or launches a search.

The physical results table has one row per completed canonical episode, with its canonical plan identifiers, complete scalar summary and measured simulation/extraction durations. The analysis table has one row per original request whose source episode is in the selected execution scope. It includes incomplete selected requests with `result_available=False`, explicit `execution_status`, and blank scientific outcomes. Requests outside the execution scope are absent, not marked pending or failed. The archived `status` column in both manifest-derived tables remains the original planning status; `execution_status` is the actual durable execution state. A completed physical simulation can be unsuccessful scientifically, which must be distinguished from an infrastructure error or missing result.

Field ownership is explicit:

| Field group | Authoritative source |
|---|---|
| Requested strategy, corruption, epsilon, target, sensor seed, group, label and provenance | Original manifest row |
| Canonical identifiers, strategy/corruption/epsilon and request fanout | Episode plan |
| Execution status and result availability | SQLite |
| Detection, distance, coverage, observation, sweep, recovery and initial/final operational belief metrics | Canonical physical result (equivalence checked) |
| Policy information-use flags | Existing `strategy_metadata` for requested strategy |
| Requested map TV, corruption seed, map information metrics and raw corrupted/reference ratios | Original prepared-map metadata and manifest diagnostics |
| Pre-floor support and target probability for corrupted-prior policies | Requested map metadata and requested pre-floor cell probability |
| Pre-floor support and target probability for S1/S4/S6 | Canonical initialized prior metrics (blank when not executed) |
| Belief checkpoints and region visits | Physical episode ID and ordinal, never duplicated for analysis aliases |

S6 retains placeholder belief metrics for auditing but is explicitly flagged `belief_is_operational=False`; they must not be interpreted as operational Bayesian beliefs. Undefined probability ratios and missing metrics remain blank in CSV. A successful or unsuccessful scientific outcome is only populated when a result is available. The `source_episode_id` foreign key joins analysis rows to `episode_results.csv` and both history tables. Multiple request rows sharing a physical ID are not independent samples. Group and label overlap must also be respected in later statistical analysis. No aggregation or inference is introduced here.

### Export directory

```
exports/
  episode_results.csv
  analysis_results.csv
  execution_status.csv
  histories/
    belief_diagnostics.csv
    region_history.csv
  export_summary.json
```

The history files use the existing dataclass fields and are streamed one physical episode at a time. Scalar summaries are retained for the join. CSV schemas and row order are deterministic, even for an empty result table. The export summary records full planned counts, selected/completed counts, durable status counts, experiment identity and SHA-256 for each CSV. No existing export is overwritten; `--export-dir` chooses a new destination for a later snapshot. Exports cannot be written under immutable inputs or scenarios directories. All output is staged first, then published into an exclusively created destination; `export_summary.json` is published last as a completion marker. A hard crash during publication can leave an incomplete export directory, which must not be used as a complete export; use a fresh destination. Export is derived data, not a replacement for SQLite or a cryptographic signature. SQLite may perform normal journal recovery on open. The v1 execution schema remains validation-only; pilot authorization and purpose handling will be extended only at the approved full-pilot step.

### Validation

The archived pilot manifest was inspected directly: 22,380 analysis rows map to 6,654 canonical physical IDs. All fanout counts and direct request links were consistent. The first 21 canonical IDs in lexicographic order select 67 analysis requests (A=5, B=31, C=31). A complete pilot would export 6,654 physical rows and 22,380 analysis rows, with histories stored once per physical episode. The 21-episode validation batches should each export 21 completed physical rows and 67 completed analysis rows.

Ten delivered test methods passed in the isolated environment (six reconstruction tests, four batch-export tests). The latter used actual archived manifest tables, the real batch/store/export infrastructure and SQLite with synthetic simulator payloads, maps and mocked loader validation. A separate full-archive reconstruction check used synthetic scientific summaries for all 6,654 IDs and verified all 22,380 requests and the 21-to-67 subset. All four Python files compiled. One additional test compares reconstructed aliases directly against authentic named simulations for every present nontrivial equivalence rule; it has not run here. Authentic integration and full regression remain pending on the local repository. Expected total: 793 tests (782 + 11). No new actual pilot episodes or remote GitHub changes were made.

```bash
python -m unittest discover -s unittests -p 'test_batch_exports.py' -v
python -m adaptive_uav_sar.run_experiments export --output-dir results/step6_10_7_serial
python -m adaptive_uav_sar.run_experiments export --output-dir results/step6_10_7_parallel
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_8.txt
```

After local verification, proceed to Step 6.10.9, integrated validation and representative benchmarking. Full pilot still requires separate approval. The new implementation is based on the exact previously delivered Step 6.10.7 files and inspected simulator interfaces; no fingerprinted source files were changed.


## Step 6.10.8 closure and Step 6.10.9 - Integrated validation and benchmarking

Step 6.10.8 is complete: the local regression passed 793 tests in 187.603 seconds, including all 11 export tests and the authentic named-alias comparison. Josh reported empty diffs for the serial and parallel analysis and history CSVs. The separate export summaries were not supplied. No pilot has been launched.

### Benchmark design

Use the existing CLI rather than changing simulator code or execution semantics. The new `adaptive_uav_sar/experiments/benchmark.py` is a separate entry point. It validates the original manifest, selects deterministic nested proper subsets (private sampling seed 6209), and starts independent CLI processes for each worker count. First cover marginal canonical strategy, corruption and epsilon levels, then every populated canonical (strategy, corruption, epsilon) stratum, then approximately proportional allocation by population deficit. Randomize within strata, independently of sensor RNGs. This is a coverage-oriented benchmark, not a statistical sample for final scientific inference. On the archived pilot, 21/60/200 physical episodes cover 80/188/656 analysis requests and 21/58/58 canonical strata respectively. All three sizes cover all seven strategies, seven corruptions, four epsilon levels and three sensor seeds; only the 200 subset covers all requested target labels including unlabeled. Benchmark workers default to 1, 2, 4; sizes default to 21, 60, 200. This produces nine isolated runs totaling 843 physical executions, including repeated validation episodes. The maximum benchmark size is 200; worker counts are limited to 1..8. No full pilot execution or reuse/import of validation results is enabled.

For each configuration record CLI wall time, batch elapsed time, committed simulation/extraction/persistence timings, empirical median/p95/max simulation time, sampled peak summed process-tree RSS, database and export logical sizes, scope coverage, file checksums and scientific digest. RSS is sampled approximately every 100 ms, may miss transient peaks and can double-count shared memory; unavailable measurements are null. Process startup/IPC/validation overhead is included in CLI wall time; no direct IPC measurement is claimed. Each run exports and checks expected fanout, checksums and equality of scientific summaries and histories across worker counts. A completed no-op resume is timed and checked for unchanged scientific digest and attempt count. Earlier execution summaries are preserved in benchmark_report.json even though the per-run summary becomes the no-op resume summary. Actual interruption recovery has already been tested in 6.10.6/7; this harness tests completed resume only. The report is updated after each validated configuration. A failure stops the benchmark; existing directories are never overwritten. A fresh directory is needed to repeat it.

Projection: when every physical stratum is represented, estimate aggregate simulation plus extraction time using stratum population times observed stratum mean. A rough wall estimate scales measured batch elapsed time by the ratio of estimated full work to sampled work; it includes startup overhead and assumes comparable efficiency, so may overestimate or underestimate. Database and CSV size projections scale by physical count, separately from fixed archived inputs/maps, and are rough logical-size estimates. Do not choose final worker count from the small smoke batch alone. Compare 200-episode configurations and available memory/storage, optionally repeat if results are noisy, before asking for explicit approval to execute the full pilot.

### Validation and next action

Eight isolated tests passed (1.498 seconds) with real SQLite and subprocess operations, plus actual archived manifest coverage checks. One additional authentic integration test exercises the real runner with three episodes and one/two workers; it is pending local execution. Expected full regression is 802 tests (793 + 9). No fingerprinted simulator files changed. Benchmark implementation delivered; Step 6.10.9 remains open until local resource results and audit are reviewed.

```bash
python -m unittest discover -s unittests -p 'test_benchmark.py' -v
python -m adaptive_uav_sar.experiments.benchmark --manifest-dir results/phase6_pilot_manifest --output-dir results/step6_10_9_benchmark
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_9.txt
```

Review benchmark_report.json and regression_step6_10_9.txt before Step 6.10.10. Full pilot requires separate explicit approval.


## Step 6.10.9 closure and Step 6.10.10 - Full pilot execution

Step 6.10.9 is complete. The local regression passed all 802 tests in 221.967 seconds. All nine benchmark configurations completed, totaling 843 validation executions across 200 distinct canonical IDs. No infrastructure errors were reported. All 58 physical strata were represented in the 60- and 200-episode subsets. The nine recorded scientific digests, analysis, execution-status and history checksums were checked for equality across worker counts within each subset size; all matched. Benchmark manifest digest 3f469f868a120d64bff2f255e6a7c0d08deddc3381262a758ded03042b8460ff matches the original archived manifest. Validation results are not imported into the pilot.

### Resource review and approval

The 200-episode batch elapsed times for one, two and four workers were 4.052, 4.970 and 4.237 seconds; measured full CLI run times were 6.793, 7.618 and 6.859 seconds. Sampled peak run process-tree RSS was 145.7, 440.7 and 730.8 MB respectively (summed RSS, potentially double-counting shared pages). The serial export reached about 255.8 MB sampled RSS. Serial full-pilot batch projections from the 60- and 200-episode subsets were 134.65 and 135.47 seconds. The larger sample projects approximately 68.14 MB SQLite, 50.58 MB CSV exports and 15.35 MB fixed inputs/maps (134.07 MB core artifacts). Allow at least 500 MB free disk space; projections are not guarantees. Nested samples are not independent and parallel startup overhead may make parallel extrapolation pessimistic. Further optimization is not required for this pilot.

Josh explicitly approved the full pilot on December 11, 2026, with one worker, fail-fast error handling, no imported validation results, original pilot sensor seeds 1000/1001/1002, search budget 20,000 cell units, P_D=0.8, compact checkpoints, region histories, entropy logging disabled and full belief snapshots disabled. The original experiment ID is exp_295946fda1057eda8627c1c89cd3321fb364cf64c13835576e26a5abab349b75. Use the original validated manifest at results/phase6_pilot_manifest and a new directory results/phase6_pilot_execution. Do not regenerate or bypass incompatible manifests silently.

### Implementation

`run_experiments run --all` is an explicit alternative to `--limit` or `--episode-id`. `select_scope(..., all_episodes=True)` selects all canonical IDs in lexicographic order and requires the pilot seed schedule. Ordinary limits and ID lists still require proper validation subsets; conflicting or absent scope flags fail. Full executions are labeled `purpose=full_pilot`, derived from the validated scope. Reopening requires that the full scope matches the ordered canonical inventory exactly. Status, resume and exports support both purposes; existing validation directories remain compatible. The SQLite schema and scientific fingerprints are unchanged. Each episode still commits and logs independently. Full-pilot progress callbacks now run every 100 finished attempts, on error and at the end of the eligible scope to avoid repeated full-store scans. Incomplete selected requests remain explicit missing results, not failed searches. No automatic full-pilot import or rerun is introduced.

Changed files: adaptive_uav_sar/experiments/batch_runner.py, adaptive_uav_sar/experiments/batch_exports.py, adaptive_uav_sar/run_experiments.py, unittests/test_batch_runner.py; new unittests/test_full_pilot.py. Six new test methods cover full authorization, nonpilot rejection, CLI forwarding/conflicts, interrupted full-scope recovery/export, and scope/purpose tampering. Existing CLI guard test now rejects conflicting flags instead of rejecting the approved all flag. Four scope/CLI tests and two full-scope infrastructure tests passed in an isolated harness using real archived plan rows (6,654 episodes, 22,380 requests), real SQLite, actual batch/export code and synthetic simulator payloads/maps with mocked loader compatibility. Authentic full-scope integration tests are bounded to at most two real completed episodes and deliberate interrupts; they do not execute the pilot. Expected local full regression: 808 tests (802 + 6). No actual pilot simulations were executed in the assistant environment, and no remote repository files were changed.

### Local run procedure

```bash
python -m unittest discover -s unittests -p 'test_full_pilot.py' -v
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_10.txt
python -m adaptive_uav_sar.run_experiments validate --manifest-dir results/phase6_pilot_manifest
python -m adaptive_uav_sar.run_experiments run --manifest-dir results/phase6_pilot_manifest --output-dir results/phase6_pilot_execution --all --workers 1
python -m adaptive_uav_sar.run_experiments status --output-dir results/phase6_pilot_execution
python -m adaptive_uav_sar.run_experiments export --output-dir results/phase6_pilot_execution
```

Only launch after the local tests pass and validation confirms the approved experiment ID and counts. If interrupted, resume the same execution directory with `python -m adaptive_uav_sar.run_experiments resume --output-dir results/phase6_pilot_execution --workers 1`; inspect errors before explicitly retrying them. Do not delete or overwrite the run directory. Once complete, expect 6,654 completed physical episodes, 22,380 completed analysis requests and no pending/running/interrupted/error statuses. A scientifically unsuccessful search can still be a completed episode. Send regression_step6_10_10.txt, execution_summary.json and exports/export_summary.json for review before Step 6.10.11. Step 6.10.10 remains open pending actual local pilot execution and evidence; the pilot has not yet started at the time of this update.

## Step 6.10.10 closure and Step 6.10.11 - Final pilot audit

The full pilot was executed on December 11, 2026. The local regression passed all 808 tests in 249.826 seconds. The execution summary reports 6,654 newly completed physical episodes, no previous results, one worker, and zero pending, running, interrupted or infrastructure-error episodes. The export summary reports 22,380 completed analysis requests, 6,654 completed physical episodes and five CSV SHA-256 digests. Both summaries identify the approved experiment. The export manifest digest matches the original uploaded manifest and benchmark report, and the original archived manifest file checksums have been independently checked. Step 6.10.10 is complete on this evidence.

Actual batch time was 146.8257 seconds (45.319 episodes/second), versus the 135.4716-second population-weighted benchmark projection (8.38% above projection). Simulation, extraction and persistence consumed 130.7924, 5.5801 and 5.7048 seconds respectively. These are execution timings, not UAV search distances or detection rates. The 15,726 eliminated requests represent 70.27% fewer physical executions than executing every analysis request separately.

The final audit is a separate module, `adaptive_uav_sar/experiments/pilot_audit.py`, with new tests in `unittests/test_pilot_audit.py`. It locks the idle execution directory, validates the archived manifest and maps via the existing loader, verifies full scope and summary identities/counts, checks SQLite integrity and foreign keys, checks all durable results and attempt records through ResultStore, and applies conservative distance/budget, probability, observation and checkpoint invariants. It hashes the actual five CSV files and regenerates the expected exports in a temporary directory from the database and manifest; the original files are not overwritten. The regenerated checksums must match exactly. It also computes a timing-independent digest of all scientific records. With the previous benchmark report, it filters those records by the archived 21-, 60- and 200-episode scopes and checks the previous scientific digests for all nine configurations. This compares independently executed results for 200 distinct physical episodes. The audit captures provenance and actual logical artifact sizes, and reports termination counts and history row counts. It is a consistency audit, not a proof that every physical simulation was scientifically correct; regeneration shares the production export implementation. Existing lock and ResultStore interfaces are reused (the store is switched to SQLite query-only after opening; the independent integrity/digest connection is opened in read-only mode). No simulation or recovery methods are called. The JSON report is written to a new path outside the pilot directory only after all checks pass.

Run:

```bash
python -m unittest discover -s unittests -p 'test_pilot_audit.py' -v
python -m adaptive_uav_sar.experiments.pilot_audit --output-dir results/phase6_pilot_execution --benchmark-report results/step6_10_9_benchmark/benchmark_report.json --report results/phase6_pilot_audit.json
MPLBACKEND=Agg python -m unittest discover -s unittests -p 'test_*.py' -v 2>&1 | tee regression_step6_10_11.txt
```

Eight isolated tests passed using native Python and real SQLite; the ninth test uses the authentic simulator fixture and verifies that a validation directory is rejected without replay. Expected regression count is 817 (808 + 9). The final actual audit has not yet been run because the pilot database and CSVs remain on Josh's Mac. Step 6.10.11 remains open until the report and local regression are reviewed. Do not rerun the pilot merely to perform the audit. Scientific interpretation and formal aggregation remain subsequent work; reused requests must not be treated as independent observations.

## Step 6.10.11 closure - Final audit passed

The local final audit reported `passed`, with zero new simulations. All 817 regression tests passed in 265.406 seconds, including all nine audit tests. All 6,654 physical episodes and 22,380 analysis requests were verified, with 6,654 completed execution attempts and no other attempt outcomes. The audit verified SQLite integrity, scientific consistency, archived inputs, five export checksums and regenerated exports. The 21-, 60- and 200-episode benchmark scopes matched all nine earlier configurations exactly (200 distinct physical episodes).

The pilot contains 55,473 belief checkpoints and 48,819 region visits. Total logical artifact size is 141,530,426 bytes (141.53 MB). Of the canonical physical episodes, 6,492 detected the target and 162 exhausted the budget; no other termination categories were reported. The descriptive physical detection rate is 97.5654%. This is not an estimate of the detection rate among reconstructed requests or real-world SAR missions. Strategy-level comparisons and statistical analysis remain future work.

Recorded execution provenance: Git commit `14c7ac86bb89d180cd9272cf7fb06aa5d3e54442`, clean working tree, Python 3.11.18, NumPy 2.4.6, macOS 15.0.1 arm64. Scientific SHA-256: `e5e6f17859702f08e201cefd2063dd1300340684009548ec47e977030d25d8d9`. Retain `results/phase6_pilot_audit.json`, the original execution directory, benchmark report and regression logs as evidence.

All eleven substeps of Step 6.10 are complete. No rerun is required. This closure supersedes earlier pending-validation statements in the chronological record. The audit is a consistency check, not a replay of every episode; export regeneration shares the production reconstruction code. Preserve matched conditions and shared physical episode identities in subsequent analysis.

## Step 6.11 - Pilot analysis and protocol approval (2026-12-12)

The original pilot execution milestone was fulfilled in Steps 6.10.10-6.10.11. Step 6.11 was therefore redefined as preliminary pilot analysis and experimental refinement, completed as one research step without numbered implementation substeps. No additional simulations were run.

### Approved analysis methodology

Use Group B as the primary matched comparison population, Group A for original scenario-selection provenance and Group C for flooring sensitivity. Deduplicate named conditions within each comparison, retain physical episode identities and overlapping labels, and weight unique target-map conditions equally with equal sensor repetitions within each condition. Compare strategies at matched target coordinates, requested corruption and seed, with matching epsilon where relevant. S5(E0) and S7(E0) remain aliases of S3 and S2; omit them from pooled baseline policy rates to avoid double weighting. Treat C0 separately from displacement. Distinguish requested corruption metadata from operational priors and exclude S6's placeholder belief from belief-learning analyses.

Primary outcomes remain success rate and cumulative detection versus distance. Evaluate detection by 5,000, 10,000, 15,000 and 20,000 cell units, without changing the simulator budget. A failure stays in the denominator. Penalized distance is the actual detection distance for a successful search and the full 20,000-unit budget for an unsuccessful search; lower is better. This is a derived performance metric, not actual distance traveled. Keep raw unsuccessful detection distances missing. Successful-only mean/median distance are secondary; normalized cumulative detection AUC equals 1 minus mean penalized distance divided by the common budget.

The pilot is descriptive and exploratory. Defer formal paired uncertainty estimates to Step 6.13; preserve matched seeds and shared physical episode dependencies. The 30-seed schedule includes the three inspected pilot seeds; consider a sensitivity analysis on seeds 1003-1029. Neither analysis generalizes to randomly sampled targets, new maps or new corruption realizations.

### Pilot findings

The balanced Group B E0 population contains 945 named conditions per strategy (45 coordinates x 7 maps x 3 seeds). These are not independent physical executions across strategies or maps. The pilot as a whole contains 6,654 physical episodes and 22,380 reconstructed requests.

| Strategy | Success rate | Mean penalized distance (cell units) |
|---|---:|---:|
| S1 | 91.11% | 4198.41 |
| S2 | 100% | 2467.41 |
| S3 | 86.67% | 5357.80 |
| S4 | 100% | 5371.40 |
| S5 (E0) | 86.67% | 5357.80 |
| S6 | 100% | 4203.68 |
| S7 (E0) | 100% | 2467.41 |

S2 has lower penalized distance than S3 in 342 matched conditions; S3 is better in 3, and 600 tie. S3's mean penalty is 2890.39 units higher and its success rate is 13.33 percentage points lower. S2 reaches 100% detection by 10,000 units; S3 reaches 76.51% there and 86.67% by 20,000. These results motivate retaining the full budget, rather than changing it to favor a particular policy.

S3 failure rates by C0-C6 are 8.89%, 11.11%, 15.56%, 13.33%, 20.00%, 6.67% and 17.78%. Among the five distinct baseline policy labels (S1/S2/S3/S4/S6), pooled family failure rates are 5.11% for incorrect confidence, 4.44% for displacement and 4.22% for relative weighting. S3-only family rates are 16.67%, 13.33% and 12.22%, respectively. These are conditional on the selected configurations, not general rankings of corruption families.

In the common four-epsilon cohort for entirely unsupported target regions (54 matched conditions per strategy per epsilon), S5 success is 22.22%, 33.33%, 100% and 100% at E0-E3 respectively; S7 reaches 100% at all four levels. Flooring improves adaptive recovery in this cohort but does not eliminate its efficiency disadvantage versus fixed search. Retain all epsilon levels.

Across the physical workload, 162 searches exhaust their budget: 93 cell coverage failures and 69 region coverage failures, with no sensor failures or abnormal terminations. S3's 126 named failures occur at 42 map-target pairs across all three pilot seeds; 60 have zero initial target-cell probability and 66 have positive initial probability. This indicates that coverage limitations are not exclusively caused by lost probability support. Correct-prior S1 also fails on some targets. Belief recovery and physical recovery must be distinguished; improved rank alone does not guarantee timely visitation. Greedy revisits are a plausible mechanism, not a demonstrated universal causal explanation.

### Protocol decision and next research direction

Josh explicitly approved retaining the existing protocol and all seven strategies unchanged on 2026-12-12. Keep the reference map, target selection, C0-C6, E0-E3, 20,000-unit budget, detection probability 0.8, sensing/logging settings and controlled seeds 1000-1029. Do not add or replace a strategy in this experiment. The pilot provides meaningful performance separation and flooring variation; no design change is required before controlled execution.

Discuss with Prof. Franz Kurfess in the next research update: investigate reinforcement learning (potentially hierarchical RL) as a future region-selection mechanism using the Bayesian belief and relevant search state. The motivation is that greedy posterior-mass selection can repeatedly revisit high-probability regions and delay exploration, even with a correct prior; belief rank can recover before physical search succeeds. A learned policy could balance exploitation of belief with exploration, coverage, travel cost and the remaining budget. Exploration during training does not guarantee exploration at deployment; reward, state, actions and evaluation must be designed accordingly. This is a proposed extension to discuss with Franz, not an approved change to S1-S7 or evidence that RL will outperform them.

Step 6.12 must validate a new controlled manifest (projected 223,800 requests, 111,090 named conditions and 66,540 canonical episodes), deliberately extend the current pilot-only full-workload guard, and obtain separate explicit authorization before launching the controlled run. Step 6.13 performs full aggregation, paired statistical analysis and plots; Step 6.14 interprets and documents findings.

## Step 6.12 closure - Controlled experiment completed and audited (2026-12-12)

The approved scientific protocol and all seven strategies remain unchanged. All four substeps are complete. This closure supersedes earlier pending-execution and pending-validation statements in the chronological record.

- 6.12.1: The controlled manifest was generated and validated with 30 seeds (1000-1029), 223,800 requests, 111,090 unique named conditions, 66,540 canonical physical episodes and 157,260 eliminated executions (70.27%). Each seed has 2,218 physical episodes. Seven applicable equivalence rules passed 28 witness runs; R8 was not applicable. No full search was executed during manifest validation.
- 6.12.2: Full controlled execution was enabled with explicit `--all`; full extended-schedule execution remains blocked. Existing pilot behavior and scientific compatibility were preserved. All 834 local regression tests passed, including the five pilot-analysis tests and twelve controlled-execution tests. A controlled smoke test completed three physical episodes and reconstructed eleven requests without errors.
- 6.12.3: All 66,540 physical episodes completed in a single invocation using one worker, with no infrastructure errors or interrupted attempts. All 223,800 requests were exported. Batch runtime was 2,242.599 seconds (37m 23s), including 2,056.161 seconds of simulation, 72.418 seconds of extraction and 57.012 seconds of persistence. Throughput was 29.671 episodes/s. The earlier runtime projection was not a guarantee.
- 6.12.4: The controlled audit passed, checking durable records, SQLite integrity, scientific invariants, five CSV checksums and regenerated exports. The audit ran zero simulations. All 6,654 overlapping pilot episodes and 22,380 associated requests passed exact scientific reproducibility checks (seeds 1000-1002). The other 59,886 episodes use seeds 1003-1029.

### Recorded results and provenance

The audited dataset contains 745,388 belief checkpoints and 678,848 region-history records. Logical artifact size is 1,635,805,276 bytes (1.636 GB). The physical termination counts are 62,378 detected and 4,162 budget exhausted, with no other termination categories. Physical detection rate is 93.75% (pilot 97.57%); the additional 27 seeds alone have 55,886 detections and 4,000 failures out of 59,886 episodes (93.32%). These are descriptive execution-population rates, not balanced scientific estimates. The cause of the additional failures is not established by the audit; distinguish region coverage, cell coverage and sensor failures in subsequent analysis.

- Experiment ID: `exp_7bbd8f0711f1b986dab54dd22b5d0301881c350f5de4ed9ffd49b58b399b78fe`
- Manifest digest: `f99743c8c7ed7f5606e688dd14e482418c907afb4e5437f732138c643a08a245`
- Compatibility ID: `compat_059e64227b60014c656235a5868151147afad08f846b0fb589b217134a9e703a`
- Scientific SHA-256: `0d023bbd8ca889106a9cc8c3b5d8454ae5fb7598534fbee5aaab5f7520b47aba`
- Overlap scientific SHA-256: `e5e6f17859702f08e201cefd2063dd1300340684009548ec47e977030d25d8d9` (exact original pilot match).
- Execution Git commit: `b5bdd586f87f40780265a6ee9368e89f835cc781`, clean working tree; Python 3.11.18, NumPy 2.4.6, macOS 15.0.1 arm64.

The audit is a consistency check, not independent replay of every episode. Export regeneration shares the production reconstruction implementation. No rerun or simulator changes are required.

### Step 6.13 handoff

Preserve the original pilot and controlled artifacts. Reuse the pilot analysis implementation where appropriate, checking any pilot-specific seed/count assumptions. Use Group B for balanced matched comparisons, Group A for original scenario-specific comparisons, and Group C for common-cohort floor sensitivity. Deduplicate requested labels and preserve shared physical episode identities; do not treat aliases as independent observations. Report success and cumulative detection as primary metrics, with budget-penalized distance and successful-only distances as secondary metrics. Compare failure rates by strategy, corruption configuration/family (C0 separately), target scenario and epsilon on appropriate matched cohorts. Inspect failure mechanisms and operational belief histories. Define the paired uncertainty estimation and weighting before computing formal inference; account for repeated target coordinates and shared seeds across maps and strategies. Include sensitivity to excluding the three previously examined pilot seeds. Results are conditional on one fixed reference map, fixed corruptions and selected targets; more sensor seeds do not establish real-world generalizability. Step 6.14 interprets the findings. Retain the proposed RL/HRL region-selection extension for discussion with Franz; do not alter S1-S7 in this experiment.

## Step 6.13-6.14 closure

The approved protocol was retained without changes. Analysis uses 10,000 globally paired seed-block bootstrap replicates (RNG seed 613), 95% pointwise percentile intervals, fixed-condition Wilson intervals and a crossed coordinate/seed sensitivity analysis for the primary comparisons. All 30 seeds are primary; seeds 1003-1029 are a robustness population, and pilot3 is descriptive. Group C reports common four-level cohorts and individually matched E0 contrasts. Pooled family summaries exclude the E0 aliases and S3 at C0. No formal hypothesis tests or new simulations were performed. See [experimental findings](experimental_findings.md) for the actual results, limitations and source tables; see [implementation progress](implementation_progress.md) for verification details. The research update to Franz is deferred to Phase 8.
