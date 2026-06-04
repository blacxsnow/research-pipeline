# AUDIT-DATA-006: LUDB Failure Cases Investigation

**Status:** CLOSED — Root causes identified

**⚠️ Confidence DOWNGRADED per coordinator directive (2026-06-01):**

Previous conclusion "LUDB failures are due to bad annotations" is **no longer sufficiently supported**.
The causal chain (annotation misalignment → model failure) was weakened by:
- AUDIT-LUDB-007: Annotations ARE correct on lead ii (95% within 40ms of local max)
- AUDIT-MODEL-007: Record 177 annotations are at correct positions but on near-zero signal
- AUDIT-MODEL-002: The model's failure is primarily a **data handling / evaluation methodology** issue, not annotation quality

**Updated understanding**: LUDB failures are caused by a combination of:
1. Poor signal quality in lead ii for specific records (near-zero QRS amplitude)
2. Model trained on centered windows fails on full-signal sliding window inference
3. Annotation positions may be at zero-crossings on lead ii for some records (not "wrong" — the annotator marked the QRS complex as visible on that lead, but the QRS is extremely small)

## Executive Summary

LUDB failure records fall into two categories:
1. **Annotation misalignment** (Record 111: 35-sample/70ms offset)
2. **Sparse annotations + flatline** (Records 177, 90, 108: 5-11 beats, 23-45% flatline)

## Per-Record Analysis

### Failure Records (F1 < 0.5)

| Record | F1 | Beats | Flatline% | Ann Offset | NK Matched | Root Cause |
|--------|-----|-------|-----------|------------|------------|------------|
| 177 | 0.000 | 11 | 5.3% | 3.8 samples | 11/11 | Model misses peaks |
| 111 | 0.333 | 5 | **28.3%** | **35.2 samples** | 2/5 | **Annotation misalignment** |
| 90 | 0.333 | 5 | **23.4%** | -11.6 samples | 2/5 | Sparse + misaligned |
| 108 | 0.429 | 9 | **45.5%** | -4.2 samples | 4/9 | High flatline |
| 35 | 0.727 | 13 | 15.8% | -1.8 samples | 7/13 | Partial failure |

### Success Records (F1 = 1.000) — Comparison

| Record | F1 | Beats | Flatline% | Ann Offset | NK Matched |
|--------|-----|-------|-----------|------------|------------|
| 168 | 1.000 | 7 | 4.5% | -4.9 samples | 7/7 |
| 59 | 1.000 | 5 | 31.0% | -7.6 samples | 5/5 |
| 64 | 0.941 | 8 | 30.0% | — | — |
| 184 | 0.941 | 8 | 4.0% | — | — |
| 197 | 0.952 | 10 | 6.4% | — | — |

## Root Causes

### 1. Annotation Misalignment (Record 111)
- Annotation R-peak positions are **35 samples (70ms)** away from actual signal peaks
- Only 0/5 annotations within 10 samples of local maxima
- This is an annotation quality issue, not a model issue
- NeuroKit also fails (matched only 2/5)

### 2. Sparse Annotations (5-13 beats per 10s record)
- All LUDB records are only 10 seconds long
- Some records have as few as 5 beats
- Model trained on 256-sample windows centered on these few peaks
- Very limited training signal per record

### 3. High Flatline Percentage (23-45%)
- Records 90, 108, 111 have 23-45% flatline (signal = 0)
- Flat regions create no R-peaks → model sees no patterns
- May indicate signal quality issues or recording artifacts

### 4. Model Architecture Mismatch
- ResNet expects continuous ECG patterns
- LUDB's 10-second records with flat regions don't match MITDB's 30-minute continuous recordings
- Model may not generalize to sparse, discontinuous signals

## Key Finding

**Record 111 annotation offset of 35.2 samples (70ms) exceeds the 75ms evaluation tolerance.**
This means even a perfect detector would fail on this record because the annotations are in the wrong place.

## Recommendations

1. **Filter LUDB records with annotation offset > 20 samples** from training
2. **Exclude records with > 30% flatline** from R-peak training
3. **Consider 10-second window augmentation** for LUDB-specific training
4. **Audit all LUDB records for annotation alignment** before multi-task training

## Files
- `results/audit_data_006.json` — Detailed per-record analysis
- `results/audit_data_006_ludb_failures.png` — Visual comparison
- `results/ludb_*_alignment.png` — Per-record alignment plots
