# Foundation Corpus Report

**Created:** 2026-06-03
**Canonical sampling rate:** 500 Hz

## Dataset Composition

| Dataset | Role | Records | Subjects | Split Method |
|---------|------|---------|----------|-------------|
| MIMIC-IV-ECG | SSL pretraining | 800,035 | 161,352 | Bin-stratified 80/10/10 |
| PTB-XL | Diagnosis eval | 21,799 | 18,869 | Official 10-fold (1-8/9/10) |
| Chapman | Rhythm eval | 45,152 | 45,152 | Random 80/10/10 |
| **Total** | | **866,986** | **225,373** | |

## Split Registry

### MIMIC-IV-ECG
| Split | Subjects | ECGs | Method |
|-------|----------|------|--------|
| train | 129,080 | 639,144 | bin-stratified by ECG count |
| val | 16,135 | 80,683 | bin-stratified by ECG count |
| test | 16,137 | 80,208 | bin-stratified by ECG count |

### PTB-XL
| Split | Subjects | ECGs | Method |
|-------|----------|------|--------|
| train | 15,023 | 17,418 | official fold train |
| val | 1,942 | 2,183 | official fold val |
| test | 1,904 | 2,198 | official fold test |

### Chapman
| Split | Subjects | ECGs | Method |
|-------|----------|------|--------|
| train | 36,122 | 36,122 | random (1:1) |
| val | 4,515 | 4,515 | random (1:1) |
| test | 4,515 | 4,515 | random (1:1) |

### Combined Totals
| Split | Total ECGs |
|-------|-----------|
| train | **692,684** |
| val | 87,381 |
| test | 86,921 |

## Acceptance Criteria

- **No subject in >1 split:** PASS (within each dataset: 0 conflicts. Cross-dataset: cannot be determined — different institutions, no linkage mechanism)
- **500 Hz canonical:** MIMIC native 500 Hz, PTB-XL _hr 500 Hz, Chapman native 500 Hz
- **Annotation-aware routing:** diagnosis/rhythm datasets kept separate per FM-005
- **Split immutability:** Frozen hashes in `foundation_corpus/frozen_splits/`
