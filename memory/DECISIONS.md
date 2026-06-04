# DECISIONS — Key Project Decisions

## Platform Architecture

| Date | Decision | Rationale | Evidence |
|------|----------|-----------|----------|
| 2026-06-04 | Platform-implementation separation | ECG code lives in implementations/. Root is modality-agnostic. | PIPE-001 |
| 2026-06-04 | Memory system as operational memory | agent-accessible project state prevents context loss across sessions | Multiple agent sessions |
| 2026-06-04 | Governance-first approach | Bias/leakage tracking must be structural, not ad-hoc | PIPE-001 |

## Implementation-Specific Decisions

For implementation-specific decisions, see:
- [ECG foundation model DECISIONS.md](../implementations/ecg_foundation/project_memory/DECISIONS.md)
