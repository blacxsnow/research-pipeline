# Project Policies

## POLICY-RPEAK-001: No Temporal Shift Augmentation for R-Peak Localization

**Status:** ACTIVE
**Date:** 2026-06-01
**Source:** AUDIT-TRAIN-005

### Statement

Do NOT use temporal shift augmentation for R-peak localization models.

### Rationale

Temporal shift augmentation (random circular shifts of ±N samples) destroys precise
peak localization by moving the R-peak away from the window center during training.
This causes the model to learn wide, imprecise peaks instead of sharp, localized ones.

### Evidence

From AUDIT-TRAIN-005 (MITDB full dataset, CNN Encoder + RPeak Head):

| Augmentation | Val F1 | Precision | Recall |
|--------------|--------|-----------|--------|
| OFF | **0.894** | 0.831 | 0.968 |
| ON (shift ±10) | 0.854 | 0.694 | 0.998 |

The -4.7% F1 drop is caused by time shifts destroying peak localization.

### Scope

Applies to:
- R-peak detection models
- Any model where precise temporal localization of cardiac events is required

Does NOT apply to:
- Beat classification (morphology-based, not localization-sensitive)
- Rhythm classification (sequence-based)
- Diagnosis (global features)

### Implementation

In `RPeakDataset.__getitem__()`, when `augment=True`:
- Gaussian noise: ALLOWED (does not affect localization)
- Random time shift: **BLOCKED** by this policy

### Exceptions

None. This policy is mandatory for all R-peak localization models.

### Related

- AUDIT-TRAIN-005: MITDB Regression Investigation
- AUDIT-TRAIN-002: R-Peak Detection Training Results

---

## POLICY-PROVENANCE-001: Mandatory Provenance Headers

**Status:** ACTIVE
**Date:** 2026-06-01
**Source:** AUDIT-VIS-001 (wrong checkpoint bug)

### Statement

Every benchmark, audit, plot, and report must include a mandatory provenance header before any metrics are generated or interpreted.

### Required Fields

```
Dataset: <dataset name>
Checkpoint: <checkpoint filename>
Training Dataset: <dataset used for training>
Inference Dataset: <dataset used for evaluation>
Sampling Rate: <Hz>
Window Length: <samples>
Threshold: <detection threshold>
Evaluation Protocol: <e.g. Sliding Window, Centered>
```

### Stage 1 — Provenance Validation

Before any visual audit or benchmark interpretation, verify:

1. Checkpoint path is correct
2. Checkpoint file exists on disk
3. Training dataset matches inference dataset (or explicit cross-dataset test)
4. Lead used matches dataset convention
5. Sampling rate matches dataset specification
6. Normalization path is documented

Only after all checks pass may the report state: `PROVENANCE: VERIFIED`

### Rationale

Three successive failures were all data/evaluation/provenance bugs, not model failures:

| Bug | Class | Impact |
|-----|-------|--------|
| LUDB P-wave as R-peak | Data | Wrong annotation position extracted |
| Centered window inflation | Evaluation | F1 inflated to 0.99 (true: 0.98) |
| Wrong checkpoint audit | Provenance | LUDB model evaluated on MITDB — F1 dropped to 0.01 |

None were model failures. All were preventable with provenance validation.

### Scope

Applies to:
- All benchmark scripts (`scripts/benchmark_all.py`, `scripts/eval_benchmark.py`)
- All audit scripts (`scripts/audit_vis_*.py`, `scripts/ablation.py`)
- All audit documents (`docs/AUDIT-*.md`)
- All result JSON files (`results/*.json`)

### Exceptions

None. This policy is mandatory for all research artifacts.

### Related

- AUDIT-VIS-001: Wrong checkpoint bug discovery
- AUDIT-MODEL-002: Evaluation methodology flaw
