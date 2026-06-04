# LEAKAGE_REGISTER — Data Leakage Sources

This register documents all known and potential data leakage sources. Leakage is the highest-risk threat to valid research conclusions.

## Active Registrations

### MIMIC Subject Overlap (HIGHEST RISK)

| Property | Detail |
|----------|--------|
| Risk | Patient appearing in both train and test splits |
| Source | ~5 ECGs/subject; record-level splitting would leak ~80% of subjects |
| Status | Mitigated: bin-stratified subject-level 80/10/10 split |
| Evidence | FM-001C audit |
| Verification | Frozen split hashes at foundation_corpus/frozen_splits/ |

### Cross-Dataset Patient Overlap

| Property | Detail |
|----------|--------|
| Risk | Same patient appearing in different datasets |
| Source | Different institutions, no shared patient IDs; overlap cannot be determined |
| Status | Cannot be ruled out; assumed zero with documented uncertainty |
| Evidence | FM-001C, FM-006 |

### PTB-XL Official Split Integrity

| Property | Detail |
|----------|--------|
| Risk | Patient appearing in both train and test fold |
| Source | 2,111 multi-ECG patients (11.2%) |
| Status | Confirmed safe: official 10-fold is patient-disjoint. Multi-ECG patients confined to single folds |
| Evidence | FM-001C |

### Chapman 1:1 Mapping

| Property | Detail |
|----------|--------|
| Risk | Patient duplication across splits |
| Source | No patient IDs available |
| Status | Confirmed 1:1 patient:record mapping per Zheng et al. Random 80/10/10 is subject-level |
| Evidence | FM-001C |

## Potential Leakage Sources (Non-Trivial)

| Source | Risk Level | Status |
|--------|-----------|--------|
| Label leakage (diagnosis→rhythm mapping) | Low | Mapped via separate ontologies; no crosswalk exists |
| Preprocessing code sharing between train/test | Medium | DataLoader code inspected: no data-dependent normalization |
| Hyperparameter tuning on test set | Medium | Prevented by holding out test split until final evaluation |
| Downstream benchmark contamination | Medium | All benchmarks use held-out test sets; frozen splits |
