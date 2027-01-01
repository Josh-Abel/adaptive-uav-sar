# Documentation

**Game Plan 3 Phases 1 and 2 complete.** Start with the [policy controls](17-phase1-controls.md) and [exact evaluation guide](18-exact-evaluation.md). Compare the [sampled findings](../SAR-research-gameplans/GamePlan3/phase1_experimental_findings.md) with the [Phase 2 report](../SAR-research-gameplans/GamePlan3/phase2_experimental_findings.md).

New to the project? Read [01 - Overview](01-overview.md) first. It explains the research problem without assuming familiarity with the code. Then run the first example in [02 - Quickstart](02-quickstart.md). You do not need to read every page before running a simulation.

| If you want to... | Read |
|---|---|
| Understand the complete setup | [01 - Overview](01-overview.md) |
| Install and run it | [02 - Quickstart](02-quickstart.md) |
| Understand how the modules connect | [03 - Architecture](03-architecture.md) |
| Follow the drone's movement and sensing | [04 - Simulation](04-simulation.md) |
| Understand the probability updates | [05 - Belief and sensing](05-belief-and-sensing.md) |
| Compare or add policies | [06 - Strategies](06-strategies.md) |
| Create reusable scenario inputs | [07 - Scenarios](07-scenarios.md) |
| Run and export experiments | [08 - Runner](08-runner.md) |
| Interpret the output | [09 - Results](09-results.md) |
| Run tests or extend the code | [10 - Development](10-development.md) |
| Find a particular API | [11 - API reference](11-api-reference.md) |
| Prepare the controlled synthetic experiments | [12 - Experiment preparation](12-experiment-preparation.md) |
| Plan the complete pilot without redundant executions | [13 - Experiment manifest](13-experiment-manifest.md) |
| Execute, inspect or resume a batch | [14 - Batch execution](14-batch-execution.md) |
| Read reconstructed results, benchmark and audit | [15 - Batch results and audit](15-batch-results-and-audit.md) |
| Analyze matched results and statistical uncertainty | [16 - Statistical analysis](16-statistical-analysis.md) |

[17 - Phase 1 controls, execution and analysis](17-phase1-controls.md) | [18 - Exact evaluation and validation](18-exact-evaluation.md)

All examples assume the repository root and an activated Python environment unless stated otherwise. The original runner supports one UAV and seven experimental conditions, reusable scenario preparation, compact and full belief logging, recovery metrics and trial exports.

Pages 01-11 describe the simulator, single-trial runner and public APIs. Page 12 explains the preparation layer, and page 13 follows the research inputs through the matched-target registry, experiment matrix, verified deduplication and exported manifest. Read those two pages together, then follow pages 14-15 for execution, exports and validation.

The Phase 2 Mac regression passed 1,027 tests. The Phase 1 regression passed 922 tests. The earlier Game Plan 2 regression was 834 passing tests, and all 14 new controlled-analysis tests passed locally. The controlled run and audit completed: 66,540 physical episodes, 223,800 reconstructed requests and zero infrastructure errors. Read the [controlled analysis guide](../analysis/CONTROLLED_ANALYSIS.md) for analysis reproduction and the [experimental findings](../SAR-research-gameplans/GamePlan2/experimental_findings.md) for scientific results and limitations. The research protocol and implementation progress remain under [Game Plan 2](../SAR-research-gameplans/GamePlan2/).

[Repository README](../README.md)

Page 16 explains the controlled analysis workflow, paired bootstrap, flooring cohorts and failure/recovery diagnostics. The research interpretation is in the Game Plan 2 experimental findings document.
