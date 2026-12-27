# Game Plan 3 scripts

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
