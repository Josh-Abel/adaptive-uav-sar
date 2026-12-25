# Game Plan 3 | When should a search UAV revisit a region?

**Josh Abel · Research with Prof. Franz Kurfess · 25 December 2026**

A second pass can find someone the sensor missed. It also costs flight distance that could have given someone elsewhere a first chance of being found. We study how a single UAV should make that choice when its starting map is wrong.

**Start here.** Phase 0 is complete. Phase 1 begins with a controlled comparison on the original landscape. No Game Plan 3 experiments have been run at this checkpoint.

| Document | What it covers |
|---|---|
| [Research objectives](research_objectives.md) | Historical findings, research questions and limits of the evidence |
| [Roadmap](game_plan_3.md) | Phase order, outputs and completion criteria |
| [Experimental design](experimental_design.md) | Phase 1 controls, sensor verification and later evaluation rules |
| [Research decisions](research_decisions.md) | Why these choices were made and which decisions are still open |
| [Literature review](literature_review.md) | Starting references and questions for the expanded review |
| [Implementation progress](implementation_progress.md) | Current checkpoint and the next task |

### First comparison

Keep the Bayesian updates and the regional scoring rule identical. Let one policy revisit any region (S3). Require the other to finish a cycle before revisiting (C-B). Measure how often the target gets a first observation, then how often repeat observations lead to detection. Repeat with frozen probabilities to determine how the effects depend on the scheduling rule.

The [Game Plan 2 findings](../GamePlan2/experimental_findings.md) remain the historical record. Use the [project README](../../README.md) for simulator setup.
