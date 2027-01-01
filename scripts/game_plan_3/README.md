# Game Plan 3 scripts

[Study guide](../../docs/17-phase1-controls.md) / [Findings](../../SAR-research-gameplans/GamePlan3/phase1_experimental_findings.md)

## Step 1.4 preparation

Run from the repository root using the original local Phase 6 archive. If the verified plan already exists, keep it. For a new checkout with the required archive, prepare the plan once.

```bash
python -m adaptive_uav_sar.game_plan_3.phase1 prepare --results results --out results/game_plan_3/phase1_plan
```

The published Step 1.7 analysis is tied to the original verified Step 1.6 export. A fresh rerun produces its own provenance and may have a different summary hash. Preserve both versions and verify them independently.

## Step 1.5 pilot

From the repository root, activate the same environment used for Step 1.4. Keep the original results and the prepared plan in place. Run each command separately and check for success before continuing.

```bash
source .venv/bin/activate
python -m unittest discover -s unittests -p 'test_phase1_*.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v > regression_step1_5.txt 2>&1
tail -n 15 regression_step1_5.txt
```

Expect 58 focused tests and 906 total if the Step 1.4 suite contained 900 tests. After both pass, run the pilot.

```bash
python -m scripts.game_plan_3.phase1_pilot
```

This uses results/game_plan_3/phase1_plan and creates a new timestamped folder under results/game_plan_3. Look for status passed and pilot_review.zip. Expect 20 stress flights, 210 timing flights and 92 historical checks. Save the log and ZIP. If the plan check fails, keep the original files and investigate the mismatch before rerunning. No full experiment is launched.

## Step 1.6 controlled run

Keep the original Step 1.4 plan and the Step 1.5 helper. From the repository root with the original environment active, run the commands separately. Check each test run before continuing.

```bash
python -m unittest discover -s unittests -p 'test_phase1_*.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v > regression_step1_6.txt 2>&1
tail -n 15 regression_step1_6.txt
caffeinate -i python -m scripts.game_plan_3.phase1_controlled
```

On macOS, keep the lid open. On other systems omit caffeinate -i. The single serial run writes to a fresh controlled_TIMESTAMP directory under results/game_plan_3. Expect a long pause while flights run. A successful audit prints passed and creates controlled_review.zip. Keep the raw files.

If execution stops before summary.json is written, keep the partial directory. There is no automatic resume. If execution completed and only packaging failed, use python -m scripts.game_plan_3.phase1_controlled --review-only PATH_TO_COMPLETED_DIRECTORY after resolving the problem. Never mix partial outputs or pilot rows into the final dataset.

## Step 1.7 paired analysis

From the repository root, activate the original environment. Run the commands separately and check for success.

```bash
python -m unittest discover -s unittests -p 'test_phase1_*.py' -v
python -m unittest discover -s unittests -p 'test_*.py' -v > regression_step1_7.txt 2>&1
tail -n 15 regression_step1_7.txt
python -m scripts.game_plan_3.phase1_analysis
```

Expect 74 focused tests and 922 total on the unchanged Step 1.6 baseline. No flights are launched. The script checks the original controlled_20261227_174417 directory against its verified summary and reads only its exported records. The study-specific narrative uses the verified counts and a worked example. This script is scoped to that run.

Read results/game_plan_3/phase1_analysis/report.md. Keep the tables, chart and example records together. For a second analysis use --out results/game_plan_3/phase1_analysis_repeat. Existing folders are never overwritten.

## Phase 2 | Exact evaluation and independent validation

Read the [guide](../../docs/18-exact-evaluation.md) and [scientific report](../../SAR-research-gameplans/GamePlan3/phase2_experimental_findings.md). The original Mac outputs use the suffix `_01`. You can inspect those directly. The commands below are optional reruns. Run from the repository root in the active project environment.

### Tests without the archived experiments

```bash
python -m unittest discover -s unittests -p 'test_exact_*.py' -v
python -m unittest discover -s unittests -p 'test_phase2_*.py' -v
```

### Recompute only the nine exploratory tables

This reads the original verified Step 2.5 folder. It runs no flights. Use a fresh output name each time.

```bash
python -m scripts.game_plan_3.phase2_exploration \
  --input results/game_plan_3/phase2_exact_01 \
  --out results/game_plan_3/phase2_exploration_repeat
```

### Reproduce from the historical archives

These commands require the original local Phase 6 results under `results/` and the verified Phase 1 folder `results/game_plan_3/controlled_20261227_174417`. A fresh clone alone lacks those archives. Keep the original source versions and exported files. Step 2.4 launches simulator checks. Step 2.5 reconstructs routes. Step 2.6 reads saved outputs. Use new paths for repeat runs and proceed only after each summary passes.

```bash
root=results/game_plan_3
python -m scripts.game_plan_3.phase2_validation \
  --workers 4 --out "$root/phase2_validation_recheck" &&
python -m scripts.game_plan_3.phase2_experiment \
  --validation "$root/phase2_validation_recheck" --out "$root/phase2_exact_recheck" &&
python -m scripts.game_plan_3.phase2_exploration \
  --input "$root/phase2_exact_recheck" --out "$root/phase2_exploration_recheck"
```

Keep each output directory and its sibling `_review.zip`. Check summary.json and protocol.json before reading the tables. If an input hash differs, preserve the evidence and check the archive version, source hashes and serialization. Do not replace the recorded hashes to make the comparison pass.
