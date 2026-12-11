# Documentation

Game Plan 2, Step 6.7 completed | Researcher and developer guide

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

All examples assume the repository root and an activated Python environment unless stated otherwise. Code blocks marked as snippets can be used after the preceding example. The current software supports one UAV and seven experimental conditions, reusable scenario preparation, compact and full belief logging, recovery metrics and trial exports.

This documentation describes implemented behavior as of Step 6.7.5. The research protocol and future plans remain under [`SAR-research-gameplans/GamePlan2`](../SAR-research-gameplans/GamePlan2/). The verified local regression baseline is 547 passing tests; this is a software validation milestone, not a research finding.

[Repository README](../README.md)
