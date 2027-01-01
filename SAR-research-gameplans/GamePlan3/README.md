# Game Plan 3 | When should a search UAV revisit a region?

**Josh Abel · Research with Prof. Franz Kurfess · 1 January 2027**

A second pass can find someone the sensor missed. It also costs flight distance that could have given someone elsewhere a first chance of being found. We study how a single UAV should make that choice when its starting map is wrong.

**Phases 1 and 2 complete.** Read the [Phase 2 scientific report](phase2_experimental_findings.md), [exact evaluation guide](../../docs/18-exact-evaluation.md) and [Phase 1 findings](phase1_experimental_findings.md). Next comes the Phase 3 literature comparison.

| Document | What it covers |
|---|---|
| [Research objectives](research_objectives.md) | Historical findings, research questions and limits of the evidence |
| [Roadmap](game_plan_3.md) | Phase order, outputs and completion criteria |
| [Experimental design](experimental_design.md) | Phase 1 controls, sensor verification and later evaluation rules |
| [Research decisions](research_decisions.md) | Why these choices were made and which decisions are still open |
| [Literature review](literature_review.md) | Starting references and questions for the expanded review |
| [Implementation progress](implementation_progress.md) | Current checkpoint and the next task |

### Why the map matters

On equally weighted selected coordinates the sampled S3 minus C-B gap was -4.96 percentage points on C0 and -9.74 on the corrupted maps. Exact evaluation gave -7.66 and -12.01 respectively. Under full-grid reference weights the corresponding gaps were +3.43 and -4.20. These populations answer different questions.

The [Game Plan 2 findings](../GamePlan2/experimental_findings.md) remain the historical record. Use the [project README](../../README.md) for simulator setup.
