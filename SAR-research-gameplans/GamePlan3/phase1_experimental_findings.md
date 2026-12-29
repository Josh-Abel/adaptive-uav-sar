# Phase 1 | When an incorrect map changes the cost of revisiting

28 December 2026 · Josh Abel · Research with Prof. Franz Kurfess

[Game Plan 3](README.md) / [Protocol](experimental_design.md) / [Reproduction](../../scripts/game_plan_3/README.md)

**On the six corrupted maps, requiring a full cycle before a repeat sweep raised detection from 84.59% to 94.33% with Bayesian updating held constant.** Early revisits rescued some missed detections. They also left 38 of 270 map-coordinate combinations without a first observation under unrestricted greedy search.

## What changed between flights?

One UAV searched for a stationary target on a 100 by 100 grid with 25 regions, a 20,000-unit travel budget and detection probability 0.8 per target observation. Transit and sweeping both consume distance and permit detection. No obstacles, false positives or probability floor were used. A cycle counts completed regional sweeps. Flying through a region does not complete it.

The study reused 45 selected coordinates, seven versions of one landscape and 30 shared sensor streams (1000-1029). Five policies flew all 9,450 cases, for 47,250 flights. The primary results below use 8,100 cases per policy on C1-C6. C0 is the reference and is analyzed separately. Each case has equal weight.

| Policy | Belief used | Regional selection | Target observed | Detected | Mean penalized distance |
|---|---|---|---:|---:|---:|
| S2 | Frozen | Fixed launch order, full cycles | 100% | 94.56% | 4,278.0 |
| C-A | Frozen | Rescore, full cycles | 100% | 94.27% | 4,290.5 |
| C-B | Updated | Rescore, full cycles | 100% | 94.33% | 4,279.5 |
| S3 | Updated | Rescore, unrestricted | 85.93% | 84.59% | 6,155.2 |
| C-C | Frozen | Rescore, unrestricted | 17.41% | 17.36% | 16,571.5 |

Failures cost the entire budget. All dynamic policies use the same ranking key. C-D was a regression check of updating while replaying S2's ranking. All 18,900 S2/S3 outcomes matched the historical source links and eight recorded fields. The historical archive did not establish full trajectory identity.

## What explains the historical difference?

Each row takes the first policy minus the second. The intervals resample all 30 complete sensor streams together across matched conditions, with 10,000 bootstrap draws and random seed 613. These are pointwise 95% intervals for sensor uncertainty on these fixed cases.

| Change | Detection difference (percentage points) | 95% interval | Distance difference |
|---|---:|---:|---:|
| C-A minus S2, rescore frozen map | -0.28 | [-0.58, -0.04] | +12.54 |
| C-B minus C-A, update during cycles | +0.06 | [0.00, 0.14] | -10.99 |
| S3 minus C-B, allow early revisits | -9.74 | [-14.56, -2.52] | +1,875.71 |
| S3 minus S2, historical gap | -9.96 | [-14.70, -3.00] | +1,877.26 |
| C-C minus C-A, allow early revisits with frozen belief | -76.91 | [-82.53, -68.56] | +12,281.04 |
| S3 minus C-C, update with unrestricted revisits | +67.23 | [65.75, 68.32] | -10,416.31 |

Along the first three changes, detection counts changed by -23, +5 and -789, totaling -807. Attribution depends on the order. The updating effect was 67.17 points larger under unrestricted eligibility (95% interval 65.62 to 68.30). A unique frozen maximum can keep C-C in one region. This explains why the baseline matters so much.

C-A and C-B first chose different regions in 900 cases, yet only seven final hit indicators differed. Six favored C-B and one favored C-A. Misses often reduce mass in a region that the cycle has already excluded. Transit can change the ordering of unswept regions. The small effect on detection does not establish equivalence. C-A and S2 diverged in 1,521 cases through position-dependent entry distances.

## Where did the detections go?

| Outcome across all 8,100 cases | C-B | S3 | S3 minus C-B |
|---|---:|---:|---:|
| First observation at any time | 8,100 | 6,960 | -1,140 |
| First-attempt hits | 7,020 | 6,032 | -988 |
| Later hits | 621 | 820 | +199 |
| All hits | 7,641 | 6,852 | -789 |

Both policies detected in 6,530 cases. Only C-B detected in 1,111 and only S3 in 322. Both failed in 137. All 322 S3-only hits came from seeds 1017 and 1029, which first succeeded on attempts four and three respectively. This motivates independent verification of the sensor calculation in Phase 2. Later hits can occur in transit and do not necessarily require a scheduled revisit.

At 5,000 units C-B and S3 had detected 66.19% and 66.25%. At 10,000 they reached 87.94% and 73.52%. These are cumulative results from flights planned for 20,000 units. They do not evaluate replanning for shorter budgets.

### Two matched examples

- C1, target (35, 60), seed 1000. At decision eight both UAVs were at (59, 0). S3 repeated region 6 with 21.43% mass. C-B excluded it and chose region 7 with 13.60%. C-B detected at about 9,167 units. S3 never observed the target. The record identifies the first split without assigning the outcome to that decision alone.
- C1, target (18, 18), seed 1017. C-B arrived earlier but had only two attempts. S3 observed the cell four times and detected at about 19,887 units. A rule requiring coverage can delay a useful repeat.

## How much did map error matter?

**Exploratory analysis added after reviewing the main results.** The primary S3 versus C-B comparison measures a scheduling effect under corruption. Comparing that effect with C0 helps isolate how the supplied map changes the tradeoff.

| Input map | S3 minus C-B detection (points) |
|---|---:|
| C0 reference | -4.96 |
| C1 and C2 displacement | -6.22 and -10.89 |
| C3 and C4 concentration | -8.52 and -14.30 |
| C5 and C6 regional weighting | -3.26 and -15.26 |
| C1-C6 equal average | -9.74 |

The gap widened by 4.78 points on average. The signed difference of gaps was -4.78 points (paired sensor interval [-5.23, -4.19]). S3 lost 5.19 points relative to C0 while C-B lost 0.41. C5 narrowed the gap. The effect varies with the map. C0 is a reference prior evaluated at selected locations, not an oracle for the realized target.

Of 270 corrupted map-coordinate pairs, S3 lost first observation on 27 pairs that were observed on C0 and gained it on 13. Another 11 were unobserved on both, while 219 were observed on both. Each coordinate's C0 status is reused across six versions. These comparisons are dependent.

| Initial support on corrupted map | Pairs | Never observed by S3 |
|---|---:|---:|
| Zero mass in entire target region | 24 | 20 |
| Zero target cell, positive region | 16 | 0 |
| Positive target cell | 230 | 18 |

These groups cover the full matched grid. Counts differ from the earlier flooring study's restricted cohort. S3 never selected any of the 24 zero-mass target regions. Four targets were still observed during transit. A multiplicative miss update preserves exact zeros. Physical detection can therefore occur without repairing the belief. Conversely, positive support alone did not guarantee a first observation.

## Limits and next tests

One synthetic landscape and purposively selected targets cannot estimate deployment success. Seed replication captures sensor variation. It cannot establish landscape generalization. Under the current sensor every continuing observation is a miss. A deterministic policy can change its ranking along that history without receiving a signal that identifies which map error occurred.

The next question is when a repeat is worth the first observations it may displace. After sensor verification, compare each policy on a reference and matched errors on independent landscapes. Report absolute detection and loss relative to each policy's own reference, plus reference-weighted and difficult-target results separately. Compare conventional policies before learning. Keep target truth, reference weights and corruption labels outside the policy. No learned advantage has been demonstrated.

## Reproduce the exploratory checks

Run the [standard analysis](../../scripts/game_plan_3/README.md) first. The following optional Python calculation uses pandas and NumPy from the repository root. It needs the original matched target registry. It reads existing files only.

```python
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("results")
r = pd.read_csv(root / "game_plan_3/controlled_20261227_174417/outcomes.csv")
hits = r.pivot(index=["seed","target_id","map_id"], columns="strategy_name", values="success").astype(float)
gap = (hits["S3"] - hits["C-B"]).unstack("map_id")
d = 100 * (gap.drop(columns="C0").mean(axis=1) - gap.C0).groupby(level="seed").mean()
assert len(d) == 30
w = np.random.default_rng(613).multinomial(30, np.full(30, 1/30), size=10000)
print(d.mean(), np.quantile(w @ d.to_numpy() / 30, [.025, .975]))
paired = hits.loc[hits.index.get_level_values("map_id") != "C0"]
print(paired[(paired.S3 == 1) & (paired["C-B"] == 0)].groupby(level="seed").size())
s = r.query("strategy_name == 'S3'")
seen = s.groupby(["target_id","map_id"]).ever_observed
assert seen.nunique().max() == 1
grid = seen.first().unstack("map_id")
print(pd.crosstab(np.repeat(grid.C0.values, 6), grid.drop(columns="C0").values.ravel()))
m = pd.read_csv(root / "phase6_controlled_execution/inputs/matched_targets.csv")
m = m.rename(columns={"corruption_id":"map_id"}).query("map_id != 'C0'")
m = m.join(seen.first().rename("seen"), on=["target_id","map_id"])
assert len(m) == 270 and m.seen.notna().all()
support = np.select([m.corrupted_region_mass == 0, m.corrupted_probability == 0],
                    ["zero region", "zero cell"], default="positive")
print(pd.crosstab(support, m.seen))
```
