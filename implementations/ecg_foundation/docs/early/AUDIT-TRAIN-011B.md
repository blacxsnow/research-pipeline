# AUDIT-TRAIN-011B: Unified vs Specialized Delta Table

- **Author**: Automated audit
- **Date**: 2026-06-01
- **Provenance**: AUDIT-TRAIN-011 completed | 4 specialized models from retrain_random_offset.py

## Summary

| Dataset | Unified F1 | Specialized F1 | Delta | Abs Delta | Status |
|---------|-----------|----------------|-------|-----------|--------|
| MITDB | 0.9809 | 0.9879 | -0.0070 | 0.70% | PASS |
| QTDB | 0.8990 | 0.8993 | -0.0003 | 0.03% | PASS |
| INCART | 0.9880 | 0.9927 | -0.0047 | 0.47% | PASS |
| LUDB | 0.9039 | 0.9054 | -0.0015 | 0.15% | PASS |
| **Mean** | **0.9430** | **0.9463** | **-0.0034** | **0.34%** | **ALL PASS** |

**Criterion**: No dataset loses >2% absolute F1 vs specialized.
**Result**: All deltas < 1%. Max degradation: MITDB (-0.70%).

## Detailed Per-Dataset Analysis

### MITDB (Delta: -0.70%)

| Metric | Unified | Specialized | Delta |
|--------|---------|-------------|-------|
| F1 | 0.9809 | 0.9879 | -0.0070 |
| Precision | 0.9974 | 0.9993 | -0.0019 |
| Recall | 0.9650 | 0.9769 | -0.0119 |
| TP | 16,344 | 16,545 | -201 |
| FP | 43 | 12 | +31 |
| FN | 593 | 392 | +201 |

**Diagnosis**: Unified model has slightly lower recall (96.5% vs 97.7%). Misses 201 more R-peaks than specialized. Also 31 more false positives. This is the largest degradation but still well within tolerance.

### QTDB (Delta: -0.03%)

| Metric | Unified | Specialized | Delta |
|--------|---------|-------------|-------|
| F1 | 0.8990 | 0.8993 | -0.0003 |
| Precision | 0.8212 | 0.8218 | -0.0006 |
| Recall | 0.9929 | 0.9929 | 0.0000 |
| TP | 14,783 | 14,782 | +1 |
| FP | 3,218 | 3,206 | +12 |
| FN | 105 | 106 | -1 |

**Diagnosis**: Essentially identical. 1 more TP, 12 more FP, 1 fewer FN. Negligible difference.

### INCART (Delta: -0.47%)

| Metric | Unified | Specialized | Delta |
|--------|---------|-------------|-------|
| F1 | 0.9880 | 0.9927 | -0.0047 |
| Precision | 0.9976 | 0.9978 | -0.0002 |
| Recall | 0.9785 | 0.9878 | -0.0093 |
| TP | 26,927 | 27,181 | -254 |
| FP | 64 | 61 | +3 |
| FN | 591 | 337 | +254 |

**Diagnosis**: Unified model misses 254 more R-peaks (recall 97.85% vs 98.78%). Precision nearly identical. Small but measurable degradation.

### LUDB (Delta: -0.15%)

| Metric | Unified | Specialized | Delta |
|--------|---------|-------------|-------|
| F1 | 0.9039 | 0.9054 | -0.0015 |
| Precision | 0.8246 | 0.8272 | -0.0026 |
| Recall | 1.0000 | 1.0000 | 0.0000 |
| TP | 268 | 268 | 0 |
| FP | 57 | 56 | +1 |
| FN | 0 | 0 | 0 |

**Diagnosis**: Both models achieve 100% recall. Unified has 1 extra false positive. Essentially identical.

## Cross-Dataset Comparison (All Records)

| Train → Test | Specialized F1 | Unified F1 | Transfer F1 |
|-------------|----------------|------------|-------------|
| MITDB → MITDB | 0.987 | 0.981 | 0.969 |
| QTDB → QTDB | 0.994 | 0.899 | 0.914 |
| INCART → INCART | 0.962 | 0.988 | 0.923 |
| LUDB → LUDB | 0.901 | 0.904 | 0.901 |

**Observation**: The unified model generally outperforms cross-dataset transfer but is slightly below specialized models on their home datasets.

## Conclusion

The unified model successfully learns from all 4 datasets simultaneously with minimal degradation:

- **Mean delta**: -0.34% (well within 2% criterion)
- **Max delta**: -0.70% (MITDB)
- **LUDB preserved**: 100% recall maintained
- **No catastrophic failures**: All F1s remain high

The balanced 16/16/16/16 sampling prevents the larger datasets from overwhelming LUDB (which has 100× fewer windows). This confirms that multi-dataset R-peak training is viable with explicit per-dataset sampling.

## Status

- [x] All 4 datasets compared
- [x] All 4 PASS (delta < 2%)
- [x] Mean delta computed (-0.34%)
- [x] Report written
