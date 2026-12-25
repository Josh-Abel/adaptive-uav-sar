# Research decisions

[Overview](README.md) / [Protocol](experimental_design.md)

## 25 December 2026 | Planning baseline

The advisor discussion established priorities. The detailed comparisons below are the project's working design following independent review. Future changes should identify the reason, affected comparisons and whether evaluation data have already been seen.

| Decision | Reason |
|---|---|
| Isolate updating and eligibility before expanding the main experiment. | S2 and S3 differ in both respects and also handle ranking at different times. |
| Preserve S1-S7 and use new names for controls. | Historical findings must remain interpretable. |
| Keep C-D as a regression check and log the first different choice. | A posterior that never affects a choice should leave the flight unchanged. A decision trace can explain unexpected differences. |
| Verify exact expectations for deterministic adaptive policies as well as fixed routes. | All continuing observations are misses under the current model. A miss still triggers the normal update. Compare prefixes against ordinary flights to test this reasoning. |
| Keep the sampled evaluator. | Future observation models may reveal information beyond a hit or miss. Spatial variation alone need not invalidate the calculation. |
| Develop map diversity and literature coverage alongside controls. | Both can inform the next study without changing the historical diagnostic. |
| Separate distribution-weighted outcomes from deliberate stress tests. | A rare failure can matter even if it barely moves the population mean. Report its prevalence. |
| Add two-step planning before training RL. | A policy that beats greedy search may simply plan farther ahead. Measure the computation needed for each choice. |
| Keep regional RL after conventional baselines stabilize. | A fair comparison remains informative even if a heuristic wins. |
| Defer moving targets, learned local control and multiple UAVs. | Each changes what a revisit means or how effort is allocated. |

## Decisions still open

- Choose map generators, severity thresholds, sample size and practical effect margins from development data.
- Determine whether learning how much to trust a map changes decisions beyond a fixed initial mixture followed by Bayesian updates. Show a distinct prediction before adding a new method.
- Select the learning algorithm and state representation after checking the public policy interface and literature.
- Agree on the extent of SAREnv transfer and the eventual publication claim with the advisor.
