# Phase 6 analysis

For the completed controlled experiment, see [controlled analysis](CONTROLLED_ANALYSIS.md) and [experimental findings](../SAR-research-gameplans/GamePlan2/experimental_findings.md). The pilot instructions below remain valid for the historical three-seed pilot.

## Phase 6.11 pilot analysis

Run from repository root in the existing Python environment:

```bash
python -m unittest discover -s unittests -p 'test_pilot_analysis.py' -v
python analysis/analyze_pilot.py --inputs results/phase6_pilot_execution/inputs --exports results/phase6_pilot_execution/exports --output results/phase6_pilot_analysis
```

Requires pandas, NumPy and matplotlib. If pandas is missing, install it in the active virtual environment (`python -m pip install pandas`). The output directory must not exist. The script reads CSVs and checks four audit export hashes; it does not run simulations or modify inputs. It validates request identity, canonical outcome joins, target inventory and matched seed balance. It does not independently audit SQLite or the fifth export. All rates are descriptive. Group B E0 strategy tables retain requested aliases; pooled corruption/family rates exclude S5/S7 E0 aliases, and C0 is reported separately. Group A scenario summaries preserve labels; Group C floor comparisons use a common four-level cohort or explicitly matched E0 subsets. Positive paired gains favor the right policy or nonzero floor. Belief examples are deterministic illustrative cases, not representative estimates. Five focused unit tests and a complete run against the uploaded pilot CSVs passed in the assistant environment. Full repository regression not run.
