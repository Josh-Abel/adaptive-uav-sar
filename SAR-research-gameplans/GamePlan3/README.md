# Game Plan 3 | When should a search UAV revisit a region?

**Josh Abel · Research with Prof. Franz Kurfess · 28 December 2026**

A second pass can find someone the sensor missed. It also costs flight distance that could have given someone elsewhere a first chance of being found. We study how a single UAV should make that choice when its starting map is wrong.

**Phase 1 complete.** Read the [experimental findings](phase1_experimental_findings.md) and [technical guide](../../docs/17-phase1-controls.md). Phase 2 will check exact sensor expectations.

| Document | What it covers |
|---|---|
| [Research objectives](research_objectives.md) | Historical findings, research questions and limits of the evidence |
| [Roadmap](game_plan_3.md) | Phase order, outputs and completion criteria |
| [Experimental design](experimental_design.md) | Phase 1 controls, sensor verification and later evaluation rules |
| [Research decisions](research_decisions.md) | Why these choices were made and which decisions are still open |
| [Literature review](literature_review.md) | Starting references and questions for the expanded review |
| [Implementation progress](implementation_progress.md) | Current checkpoint and the next task |

### Why the map matters

With Bayesian updating, unrestricted search trailed full cycles by 4.96 points on the reference map and 9.74 points averaged over the corrupted maps. The difference varied by corruption. Future studies will compare performance on each reference landscape with performance under matched errors.

The [Game Plan 2 findings](../GamePlan2/experimental_findings.md) remain the historical record. Use the [project README](../../README.md) for simulator setup.
