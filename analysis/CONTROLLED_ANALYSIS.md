# Phase 6.13 - Controlled experimental analysis

This script analyzes the completed, audited controlled experiment. It does not
execute the simulator, regenerate exports, modify the database, or overwrite
existing analysis output. The pilot analysis remains available unchanged.

## 1. Run the analysis

From the repository root, in the same virtual environment used for the controlled
experiment:

```bash
source .venv/bin/activate
python -m unittest discover -s unittests -p 'test_controlled_analysis.py' -v
```

The analysis requires pandas, NumPy and matplotlib. If imports fail, install only
the missing analysis packages in the existing environment. There is no need to
change the simulator or upgrade NumPy merely to analyze saved CSVs.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python analysis/analyze_controlled.py \
  --inputs results/phase6_controlled_execution/inputs \
  --exports results/phase6_controlled_execution/exports \
  --audit results/phase6_controlled_audit.json \
  --output results/phase6_controlled_analysis
```

The thread environment variables reduce overhead when repeatedly multiplying
small bootstrap matrices. They are not scientific settings. The production CLI
uses 10,000 bootstrap replicates; the smaller replicate count used by the synthetic
integration test is for test runtime only.

The output directory must be new and outside the execution directory. If a run
fails, keep its partial output for diagnosis and choose a new destination for a
corrected run. `analysis_summary.json` is written last; an output directory
without that file is incomplete. A status of `complete_with_warnings` means the
analysis was generated but a scientific diagnostic needs review.

The script checks the passing audit, experiment IDs, manifest digest, five export
hashes, manifest and target inventory hashes, canonical outcomes, completed
statuses, history inventories, operational flags, failure classification and
balanced baseline design. This is an analysis-input check, not a replacement for
the completed Step 6.12 audit. It does not independently validate the SQLite
store or regenerate exports. The controlled design is deliberately restricted to
45 coordinates, seven maps and seeds 1000-1029. The code rejects another seed
schedule or incomplete controlled export rather than silently changing the study.

## 2. Populations and estimands

- **Group B:** primary matched target-map population. E0 contains 315 target-map
  conditions and 9,450 named outcomes per strategy across 30 seeds. Preserve all
  seven requested strategy labels in individual comparisons. Duplicate requests
  with the same corruption, coordinate, seed, strategy and epsilon are collapsed.
- **Group A:** original scenario-selection population. Preserve each requested
  scenario label, but remove duplicate named outcomes within that label. Do not
  sum scenario populations to obtain an overall independent sample.
- **Group C:** flooring sensitivity. Compare the four levels on the common
  eligible population; separately compare each nonzero level to its own matched
  E0 subset. Eligibility must agree between S5 and S7 and across seeds.
  Support refers to the original corrupted prior before flooring, not the
  operational prior of S1, S4 or S6.

Each balanced target-map condition has equal weight, with equal weighting of its
sensor repetitions. Averages over balanced named outcomes implement this weighting.
Do not interpret `n` as independent physical runs. `physical_ids` reports distinct
canonical IDs contributing to a summary. `target_map_conditions` and `coordinates`
show the extent of the selected scientific population.

S5(E0) aliases S3; S7(E0) aliases S2. Pooled family/configuration summaries exclude
these E0 aliases and also exclude S3 at C0 because it aliases S1 there. Pooled
summaries are descriptive policy-weighted summaries, not a pooled sample of
independent outcomes. Cross-map baseline reuse is intentional when computing an
equally weighted matched map comparison. C0 is an uncorrupted control; the
`corrupted`/`CORRUPTED` scope excludes C0. Corruption-family alpha values are not
on a common scale. The six corrupted maps are fixed realizations.

## 3. Statistical methodology

The primary uncertainty calculation is the global paired seed-block bootstrap.
With seeds sorted by their numeric IDs, draw n seeds with replacement per
replicate. Every target, map, policy and epsilon belonging to a sampled seed is
retained together. Equivalent requests share the same seed block and canonical
outcome. For additive metrics, this is equivalent to multiplying per-seed means
by multinomial counts and dividing by n. The same deterministic weight matrix is
used across comparisons within the same seed population. The RNG seed is 613,
with 10,000 replicates and 2.5th/97.5th percentile limits.

Crossed coordinate-and-seed intervals are also reported for the main overall
Group B policy contrasts. First average the same eligible maps within each
coordinate/seed pair; then independently resample complete coordinate and seed
blocks using seeds 614 and 613 respectively. These intervals describe sensitivity
to the composition of selected targets, not inference to a randomly sampled SAR
population. This crossed calculation requires a balanced map set.

Fixed target-map-policy-epsilon conditions use 95% Wilson success intervals.
Pooled rates use seed-block intervals, not Wilson intervals treating thousands
of outcomes as independent. Intervals are pointwise, not multiplicity-adjusted
or simultaneous. No formal hypothesis tests are performed. A degenerate interval
indicates no observed bootstrap variation, not a guarantee of future success.

Paired success gain is right success minus left success, in fractions (multiply
by 100 for percentage points). Paired distance gain is left penalty minus right
penalty, in cell units. A positive gain favors the right policy. Pairing is by
requested map, coordinate and sensor seed. S5/S7 comparisons deliberately specify
left/right epsilon separately. Exact shared physical outcomes remain ties.

A failed search stays in the denominator for success and cumulative detection.
Its derived penalty is the full 20,000-unit budget, not its actual traveled
distance. Normalized AUC equals 1 minus mean penalty divided by the common budget.
Successful-only mean and median exclude failures; the mean's interval is computed
as a ratio of resampled hit-distance sums to hit counts. Replicates with no hits
are undefined and counted separately; the median is descriptive. Cumulative
curves use actual detection distances; pointwise bands are evaluated at 250-unit
intervals and the four approved deadlines are included in the scalar tables.

All30 is primary, new27 excludes the three previously inspected seeds, and pilot3
is descriptive (its aggregate intervals are blank). These are overlapping
populations, not independent groups. Leave-one-seed-out results are descriptive.

## 4. Failure and recovery diagnostics

Canonical physical tables count each executed episode once. Named tables instead
answer policy and requested-map questions on their explicitly matched cohorts.
Failure classifications are mutually exclusive; rates use all completed episodes
in the relevant group, including successes. `physical_failure_by_attempts.csv`
uses the episode count within each attempt-count stratum as its denominator.
Never interpret physical workload percentages as balanced strategy estimates.

The simulator consumes one RNG draw at a target observation and no draws at
non-target cells, with a fresh generator per seed. For every successful physical
episode, `target_cell_observation_count` is therefore the observed first hit
attempt index for that seed. `failure_by_seed.csv` tests whether successful
counts agree within a seed and whether failures stop short of that observed hit
index. A seed with no successful episodes is unverified, not assumed consistent.
No sensor replay or simulator run is needed for this diagnostic. A first miss is
observed when a successful episode needed more than one target observation or an
unsuccessful episode made at least one. Never-observed targets do not demonstrate
a sensor miss. The observed first-miss subset is selected by opportunity and
stopping; do not use its raw counts as an independent estimate of P_D.

Canonical named input combinations are stable across seeds by the verified
physical identity rules. The condition failure table compares pilot and new-seed
failures at that grain, counts region/cell/sensor failures, and checks whether
first target observation availability and recorded distance vary across seeds.
A seed should not affect deterministic search before its first target draw.
Unexpected variation produces a warning for scientific review rather than being
silently accepted. No rerun is automatically triggered.

Operational belief checkpoints are reduced once per physical ID before joining
named conditions. S6 has a nonoperational placeholder and is excluded from
belief statistics, not physical outcomes. Report initial, best recorded and
terminal rank and mass, top-5 attainment and recorded distance, physical selection,
entry, observation and detection. A top-5 event at initialization is legitimate;
first recorded attainment is not necessarily the exact internal event time.
Ties use the simulator's minimum competition rank; more than five regions may
qualify. A selection is not a prerequisite for physical entry during transit.

Distance-based active rank summaries use the latest recorded checkpoint up to
the distance and only include episodes through their termination distance. No
post-termination posterior is fabricated. Active episode counts accompany the
means, and success/failure subgroups are descriptive, subject to selection by
outcome. Cumulative attainment keeps the original cohort denominator. Terminal
and best rank are not evidence of recovery in the absence of physical progress.
Full posterior entropy was disabled in the controlled execution and is not
reconstructed. Map-level entropy is available before flooring.

## 5. Outputs

`aggregated/` contains strategy totals (all30/new27/pilot3, all/corrupted maps),
configuration and family summaries, scenario tables, fixed-condition intervals,
paired contrasts, floor cohorts and floor contrasts, seed sensitivity and
cumulative detection values. `floor_available.csv` is descriptive across differing
eligible populations; use `floor_summary.csv` and `floor_comparisons.csv` for
matched epsilon conclusions. `floor_seed_sensitivity.csv` compares the common
four-level cohort in the all30/new27 populations.

`diagnostics/` contains physical and named failure breakdowns, per-seed diagnostics,
canonical condition failure patterns, recovery and visitation summaries, operational
rank distributions, cumulative physical/recorded belief recovery curves, and a
small deterministic S3 example. Example histories are illustrative, not representative.

`plots/` contains PNG and vector PDF versions of the figures, with actual data.
Plots include performance, paired effects, flooring, failure classes, seed
variability, physical/operational recovery, revisits and map divergence. Map
metrics versus performance are descriptive only; there are too few fixed maps
for a general relationship. Some figures omit exact E0 aliases for readability.

`analysis_summary.json` records provenance, count checks, bootstrap settings,
warnings, software versions and output checksums. `analysis_methodology.md`
records the key methodology alongside the generated results. A complete summary
should report 223,800 requests, 66,540 physical episodes, 66,150 Group B E0 named
outcomes and 4,162 physical failures, with zero simulations executed.

To share the results for review, zip the generated directory only, not the
original execution artifacts:

```bash
zip -r results/phase6_controlled_analysis_review.zip \
  results/phase6_controlled_analysis
```

The resulting package contains compact CSVs and plots, not the original large
histories or raw execution database. Upload it and the test log for Step 6.13.2.
The analysis script does not interpret the final research conclusions; that is
Step 6.14. Retain RL/HRL as a potential future research direction, not a change to
the current controlled protocol.

## 6. Tests

`test_controlled_analysis.py` checks seed-block and crossed resampling, alias
ties, balanced design, metrics and intervals, common floor cohorts, placeholder
beliefs, early termination, failures, observed sensor attempts, checksum rejection,
a complete synthetic CSV baseline validation, and a smaller synthetic analysis
pipeline that actually produces tables and figures. The pipeline test mocks the
loader; the CSV validation test exercises the loader directly. Neither uses the
real controlled execution directory or runs simulations. Run the full existing
repository regression if desired after the focused test.
