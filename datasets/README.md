# Dataset Governance

Registry, intake audits, metadata, and policies for all datasets used across the research platform.

## Structure

| Directory | Purpose |
|-----------|---------|
| [registry/](registry/) | Central dataset registry (YAML) |
| [intake_audits/](intake_audits/) | Per-dataset intake audit reports |
| [metadata/](metadata/) | Extended metadata, manifests, provenance |
| [policies/](policies/) | Dataset usage policies and restrictions |

## Principles

- Every dataset requires an intake audit before first use.
- All limitations must be documented, not just assumed.
- Subject-level splitting is mandatory where patient overlap exists.
