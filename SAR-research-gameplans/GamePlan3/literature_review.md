# Literature review | Starting points for Phase 3

[Overview](README.md) / [Game Plan 2 review](../GamePlan2/literature_review.md)

The expanded review is pending. Begin with the prior review and its [comparison matrix](../GamePlan2/literature_comparison_matrix.csv). Keep a record of search dates, queries, citation trails and whether each assessment used a full paper or an abstract.

## Priority reading

| Source | Question to investigate |
|---|---|
| [Bertuccelli and How, 2005](https://doi.org/10.1109/CDC.2005.1583068) | How does uncertainty in cell probabilities differ from a single-target map that excludes the target region? |
| [Goel et al., 2022](https://arxiv.org/abs/2212.08214) | How were inaccurate priors introduced? What separates target discovery and classification from our first-observation and revisit outcomes? |
| [Liu et al., 2025](https://doi.org/10.1007/s44443-025-00156-6) | Which decisions are learned at each timescale? Which controls isolate regional allocation? |
| [Qiu et al., 2026](https://doi.org/10.3390/drones10070483) | How would ideal sensing change the value of revisits compared with imperfect detection? |
| [Dantas et al., 2026 preprint](https://arxiv.org/abs/2611.12317) | Which routing and replanning baselines address noise and bias? What information changes after an unsuccessful observation? |
| [SAREnv paper](https://doi.org/10.3390/drones9090628) and [software](https://github.com/namurproject/SAREnv) | Which map inputs and performance measures transfer to our simulator? |

## Search beyond the starting papers

Follow classical optimal search theory, including Lawrence Stone's work, imperfect detection with travel costs, finite-budget route planning, robust prior mixtures and learned routing. Look specifically for comparisons against multi-step planning and studies that measure the cost of first visits versus repeat attempts.

For each candidate record the target model, sensor, prior errors, zero-support cases, update rule, eligibility constraints, planning horizon, physical costs, training and evaluation splits, metrics and relevant page or section. Mark unknowns explicitly.

## Working contribution to challenge

Can a controlled comparison explain when a wrong map prevents a first observation, when repeated searches rescue misses, and whether learning improves detection or decision time over a strong conventional planner? Find the closest counterexample before claiming novelty. Regional hierarchy and learning with inaccurate priors both have prior work.
