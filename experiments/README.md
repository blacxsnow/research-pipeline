# Experiment Management

Lifecycle tracking for all research experiments: active, archived, failed, and templates.

## Structure

| Directory | Purpose |
|-----------|---------|
| [active/](active/) | Currently running experiments |
| [archived/](archived/) | Completed experiments |
| [failed/](failed/) | Terminated or failed experiments |
| [templates/](templates/) | Experiment planning templates |

## Usage

- Every experiment gets a unique ID and registered before execution.
- Each experiment tracks: objective, start/end date, dependencies, evidence, and decision.
- Failed experiments are preserved — negative results are valuable.
