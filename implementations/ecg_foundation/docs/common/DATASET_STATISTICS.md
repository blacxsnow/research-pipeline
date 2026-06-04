# Dataset Statistics Warehouse

## Summary Table

| Dataset | Records | Duration | Fs (Hz) | Leads | R-Peaks | Beat Labels | Rhythm | Diagnosis |
|---------|---------|----------|---------|-------|---------|-------------|--------|-----------|
| MITDB | 48 | 24.1h | 360 | 2 | 219,932 | 219,932 | 102 | 0 |
| LUDB | 200 | 0.6h | 500 | 12 | 18,718 | 0 | 203 | 626 |
| QTDB | 28 | 7.0h | 250 | 2 | 60,690 | 60,690 | 0 | 0 |
| INCART | 75 | 37.5h | 257 | 12 | 2,110,488 | 2,110,488 | 0 | 41 |
| **TOTAL** | **351** | **69.2h** | — | — | **2,409,828** | **2,391,110** | **305** | **667** |

## Per-Detailed Statistics

### MITDB (MIT-BIH Arrhythmia Database)
- **Records:** 48 (each ~30 minutes)
- **Sampling rate:** 360 Hz
- **Leads:** MLII, V1/V2/V4/V5 (2 leads per record)
- **R-peaks per record:** 2,291 ± 443
- **Total R-peaks:** 219,932
- **Beat labels:** AHA7 (N, L, R, V, A, F, f, Q)
- **Rhythm labels:** 8 classes (102 annotations total)
- **Class imbalance:** N (73%), L (8%), V (7%), R (2%), A (2%), F (0.2%)

### LUDB (Lithuanian ECG Database)
- **Records:** 200 (each 10 seconds)
- **Sampling rate:** 500 Hz
- **Leads:** 12 (i, ii, iii, avr, avl, avf, v1-v6)
- **R-peaks per record:** 8 ± 2 (from delineation blocks)
- **Total R-peaks:** 18,718
- **Beat labels:** None (only delineation)
- **Rhythm labels:** 8 classes (Sinus rhythm, AFib, AFlutter, etc.)
- **Diagnoses:** 626 (free-text from .hea comments)

### QTDB (QT Database)
- **Records:** 28 with ATR annotations (105 total with Q1C)
- **Sampling rate:** 250 Hz
- **Leads:** MLII, V1/V2/V5 (2 leads per record)
- **R-peaks per record:** 1,084 ± 246 (from .atr, corrected)
- **Total R-peaks:** 60,690
- **Beat labels:** N, A (normal, atrial premature)
- **Rhythm labels:** None
- **Diagnoses:** None
- **Note:** Q1C annotations have only ~30 R-peaks per record (delineation subset). ATR has full beat annotations.

### INCART (St Petersburg INCART Database)
- **Records:** 75 (each ~30 minutes)
- **Sampling rate:** 257 Hz
- **Leads:** 12 (I, II, III, AVR, AVL, AVF, V1-V6)
- **R-peaks per record:** 2,345 ± 524
- **Total R-peaks:** 2,110,488
- **Beat labels:** AHA7 (same as MITDB)
- **Rhythm labels:** None
- **Diagnoses:** 41 annotations

## Data Availability Matrix

| Task | MITDB | LUDB | QTDB | INCART |
|------|-------|------|------|--------|
| R-peak detection | ✓ | ✓ | ✓ | ✓ |
| Beat classification | ✓ | ✗ | ✓ | ✓ |
| Rhythm classification | ✓ | ✓ | ✗ | ✗ |
| Delineation | ✓ | ✓ | ✓ | ✗ |
| Diagnosis | ✗ | ✓ | ✗ | ✓ |
| Multi-lead | ✗ (2) | ✓ (12) | ✗ (2) | ✓ (12) |

## Training Split Sizes (70/15/15)

| Dataset | Train | Val | Test | Total |
|---------|-------|-----|------|-------|
| MITDB | 33 recs | 7 recs | 8 recs | 48 |
| LUDB | 140 recs | 30 recs | 30 recs | 200 |
| QTDB | 19 recs | 4 recs | 5 recs | 28 |
| INCART | 52 recs | 11 recs | 12 recs | 75 |
