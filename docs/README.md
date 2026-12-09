# Adaptive UAV SAR documentation

Phase 4 of Game Plan 2 | Developer and researcher guide

This documentation describes the standalone `adaptive_uav_sar` package. Start with the overview, then run a small experiment before reading the internals.

| Page | What you will learn |
| --- | --- |
| [01 - Overview](01-overview.md) | The entire project in plain language |
| [02 - Quickstart](02-quickstart.md) | Installation, first runs, commands and troubleshooting |
| [03 - Architecture](03-architecture.md) | How modules connect, UML and episode sequence |
| [04 - Simulation engine](04-simulation.md) | Configuration, state, movement, obstacles and coverage |
| [05 - Belief and sensing](05-belief-and-sensing.md) | Detection, Bayesian updates and probability support |
| [06 - Search strategies](06-strategies.md) | S1 through S7 and policy extension |
| [07 - Corruption and scenarios](07-scenarios.md) | Ground truth, corrupted priors, masks and severity |
| [08 - Experiment runner](08-runner.md) | CLI reference, Python API and saved outputs |
| [09 - Visualization and results](09-results.md) | Metrics, plots, animations and interpretation |
| [10 - Testing and development](10-development.md) | Test commands, extension points and known limitations |
| [11 - API reference](11-api-reference.md) | Source-derived public classes, functions and signatures |

Research plans remain in `SAR-research-gameplans/`; these docs describe implementation rather than replacing those plans. The repository root README can link here using `[Documentation](docs/README.md)`.

## Scope

Based on the 19 Python source files supplied at Phase 4 completion. The runner interfaces for incorrect confidence and incorrect relative weighting are documented, but those two implementations were not supplied. The existing root README, pyproject, tests, benchmark, environment inspection and legacy plotting scripts were not supplied either. Their detailed behavior is not asserted. Commands assume execution from the standalone repository root, even where older source docstrings refer to SAREnv.
