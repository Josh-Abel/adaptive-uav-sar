# Research decisions

## 1 January 2027 | After Phase 2

Use verified exact scoring for the tested deterministic policies under the current independent sensor model. Preserve the sampled archive and use sampled checks for any extension until verified. Keep incorrect priors central. Record deadline detection and penalized distance separately because their rankings can differ. The [report](phase2_experimental_findings.md) labels exploratory diagnostics. Phase 3 will compare related work before selecting new baselines. No switching distance or future test threshold has been chosen.

## 28 December 2026 | Research direction after Phase 1

Josh selected regional search decisions under incorrect probability maps as the primary focus. Retain belief recovery as a supporting question. Compare first observations and repeat opportunities when the map misplaces mass, exaggerates confidence or excludes the target. The C0 comparison and support breakdown in the [findings](phase1_experimental_findings.md) are exploratory. The original protocol remains intact. Future experiments should define map-specific comparisons before evaluation.

Phase 2 remains sensor verification. Independent landscapes and conventional comparators come before learning. No decision has been made to require a learned method, hierarchical RL or multiple UAVs.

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

## 26 December 2026 | Phase 1 decisions approved before coding

1. Keep new policies under `adaptive_uav_sar/game_plan_3/`. The historical compatibility check hashes every Python file in the original strategy directory. Record the additional code revision separately when running Phase 1.
2. Use one configurable greedy strategy for C-A, C-B and C-C. Keep S2 and S3 unchanged. With frozen masses, C-A can change S2's order through current-position tie-breaking.
3. Track completed regions inside the policy. Only a confirmed sweep advances the cycle. Preserve all neighboring masses when filtering candidates.
4. Keep C-D in the tests. It updates belief while following S2's fixed schedule.
5. In Step 1.3, wrap decisions for compact first-divergence records and check that recording leaves flights unchanged.
6. Plan fresh runs of all five policies after checking archive identity and pilot runtime. Keep historical outputs unchanged and count each matched case once even when it has multiple labels.
