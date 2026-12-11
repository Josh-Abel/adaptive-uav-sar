# Documentation

Game Plan 2, Step 6.9 complete | Researcher and developer guide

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

All examples assume the repository root and an activated Python environment unless stated otherwise. The current software supports one UAV and seven experimental conditions, reusable scenario preparation, compact and full belief logging, recovery metrics and trial exports.

Pages 01-11 describe the simulator, single-trial runner and public APIs. Page 12 explains the preparation layer, and page 13 follows the research inputs through the matched-target registry, experiment matrix, verified deduplication and exported manifest. Read those two pages together before working on batch execution.

The current local regression baseline is 711 passing tests, and the exported pilot plan passed 18 independent consistency checks. It contains 22,380 analysis requests and 6,654 physical episodes. The pilot is still unexecuted. The research protocol, implementation progress and final audit remain under [Game Plan 2](../SAR-research-gameplans/GamePlan2/).

[Repository README](../README.md)
