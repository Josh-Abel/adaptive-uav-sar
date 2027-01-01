# Game Plan 3 | Research roadmap

[Overview](README.md) / [Progress](implementation_progress.md)

Phases 1 and 2 are complete. Phase 3 is next. Literature comparisons should inform the later map design. Keep final landscapes unseen until policies are frozen.

## Phase 0 | Finalize the plan

Review the historical findings, advisor guidance and independent critique. Record the [decisions](research_decisions.md) and distinguish proposed tests from completed evidence.

**Complete.** The research questions, controls and scope are documented.

## Phase 1 | Separate updating from revisit rules

**Complete.** See the [paired findings](phase1_experimental_findings.md). The main research question now concerns how to schedule revisits under unreliable initial maps.

Use the original C0-C6 maps. Add matched frozen and updated scoring controls, keep S2 and S3 intact, and trace the first decision where paired routes differ. Use sampled detection throughout this phase.

**Finish when** the [Phase 1 checks](experimental_design.md) pass, the paired table separates first observations from repeat detections, and the report explains any differences or lack of differences.

## Phase 2 | Check exact sensor expectations

**Complete.** The [scientific report](phase2_experimental_findings.md) and [technical guide](../../docs/18-exact-evaluation.md) document scope, tolerances, Monte Carlo checks and discrepancies. Original criteria follow.

Derive the detection and distance equations independently. Check hand examples, original seeded flights and independent sampled simulations for fixed and adaptive policies. Keep both evaluation methods available.

**Finish when** a validation report states which policies and sensors qualify, explains discrepancies and records the numerical tolerances. Use sampled evaluation for unverified cases.

## Phase 3 | Establish the research contribution

**Next.** Start with the [comparison criteria](phase3_recommendations.md).

Extend the [reading list](literature_review.md) in parallel with controls. Compare the closest studies on their assumptions, evaluation populations and competing planners.

**Finish when** a comparison matrix identifies the strongest relevant alternatives and a defensible claim, including evidence that could overturn it.

## Phase 4 | Generate independent landscapes

Prototype randomized hotspots, irregular clustered fields and branching corridor maps. Retain the original movement and sensor model. Vary the probability map separately from visibility. Generate matched corruptions and reserve independent landscapes for assessment.

**Finish when** the map registry reproduces each scenario, includes examples and support statistics, passes split checks and supports a sample-size decision based on pilot variability.

## Phase 5 | Build conventional baselines

Implement the four [heuristics](experimental_design.md#conventional-baselines) and compare zero-only flooring with uniform mixing separately. Tune on validation landscapes.

**Finish when** each policy has a documented score, information inputs, treatment of partial actions and timing measurements. Freeze the selection rule and strongest conventional comparator.

## Phase 6 | Explain the performance differences

Use development landscapes or a dedicated independent evaluation set for the conventional study. Examine update and revisit effects, support repair and budget sensitivity. Preserve a separate final test set for Phase 7.

**Finish when** the report gives paired estimates across landscapes, differences between typical and difficult cases, failure examples and an explicit comparison for the learning study.

## Phase 7 | Learn regional scheduling

Train one high-level policy to select a region after each completed sweep. Keep the transit and sweep routines fixed. Evaluate across training seeds and compare all locked contenders on common unseen maps. Include a separate unfamiliar-family test when feasible.

**Finish when** the study reports detection, first visits, revisits, decision time and uncertainty, including unsuccessful training or negative results. A win is not required for completion.

## Phase 8 | Prepare transfer and consolidate findings

Freeze the synthetic benchmark. Assess SAREnv map import under our original observation and budget rules. Document coordinate conversions, mask meanings, sensor footprint, distance units and return requirements. Treat native benchmark scoring as a separate comparison.

**Finish when** the synthetic study is reproducible, the transfer assessment identifies incompatible assumptions and the research report separates demonstrated results from proposed extensions. Decide with the advisor whether a quantitative transfer study fits the publication scope.
