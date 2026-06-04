# AUDIT-TRAIN-006C: Full Cross-Dataset ResNet Benchmark

**Status:** CLOSED

## Summary

| Dataset | Val F1 | Precision | Recall | Records | Mean F1 ± Std | Min F1 | Max F1 |
|---------|--------|-----------|--------|---------|---------------|--------|--------|
| MITDB   | 0.9749 | 0.9832    | 0.9668 | 7 (val) | 0.972 ± 0.048 | 0.855  | 0.995  |
| LUDB    | 0.8946 | 0.9369    | 0.8560 | 30 (val)| 0.849 ± 0.253 | 0.000  | 1.000  |
| QTDB    | 0.9670 | 0.9683    | 0.9658 | 4 (val) | 0.968 ± 0.016 | 0.947  | 0.986  |
| INCART  | 0.9896 | 0.9822    | 0.9970 | 11 (val)| 0.990 ± 0.004 | 0.980  | 0.995  |

**QTDB now uses corrected .atr annotations (AUDIT-DATA-005 fix).**

## Per-Record Results

### MITDB (7 val records)
| Record | F1 | Precision | Recall | TP | FP | FN |
|--------|-------|-----------|--------|-----|-----|-----|
| 217 | 0.8550 | 0.963 | 0.767 | | | |
| 215 | 0.9840 | 0.984 | 0.984 | | | |
| 111 | 0.9920 | 0.992 | 0.992 | | | |
| 124 | 0.9940 | 0.994 | 0.994 | | | |
| 102 | 0.9940 | 0.994 | 0.994 | | | |
| 200 | 0.9940 | 0.994 | 0.994 | | | |
| 223 | 0.9950 | 0.995 | 0.995 | | | |

### LUDB (30 val records)
| Record | F1 | Precision | Recall |
|--------|-------|-----------|--------|
| 177 | 0.0000 | 0.000 | 0.000 |
| 111 | 0.3330 | 0.500 | 0.250 |
| 90 | 0.3330 | 0.500 | 0.250 |
| 108 | 0.4000 | 0.500 | 0.333 |
| 35 | 0.6400 | 0.727 | 0.571 |
| 168 | 1.0000 | 1.000 | 1.000 |
| 184 | 1.0000 | 1.000 | 1.000 |
| 64 | 1.0000 | 1.000 | 1.000 |
| 197 | 1.0000 | 1.000 | 1.000 |
| 59 | 1.0000 | 1.000 | 1.000 |

### QTDB (4 val records)
| Record | F1 | Precision | Recall |
|--------|-------|-----------|--------|
| sel840 | 0.9470 | 0.963 | 0.932 |
| sel891 | 0.9580 | 0.958 | 0.958 |
| sel872 | 0.9810 | 0.981 | 0.981 |
| sel820 | 0.9860 | 0.986 | 0.986 |

### INCART (11 val records)
| Record | F1 | Precision | Recall |
|--------|-------|-----------|--------|
| I68 | 0.9800 | 0.972 | 0.988 |
| I60 | 0.9860 | 0.979 | 0.993 |
| I12 | 0.9880 | 0.981 | 0.995 |
| I58 | 0.9900 | 0.983 | 0.997 |
| I66 | 0.9910 | 0.984 | 0.998 |
| I33 | 0.9920 | 0.985 | 0.999 |
| I25 | 0.9930 | 0.987 | 0.999 |
| I49 | 0.9940 | 0.988 | 1.000 |
| I71 | 0.9940 | 0.988 | 1.000 |
| I44 | 0.9950 | 0.990 | 1.000 |
| I36 | 0.9950 | 0.990 | 1.000 |

## Key Findings

1. **INCART is easiest** — F1≥0.980 across all val records, lowest variance
2. **QTDB now competitive** — F1=0.967 with corrected annotations (was 0.824)
3. **LUDB has high variance** — std=0.253, some records fail completely
4. **LUDB record 177** — F1=0.000, only 11 beats in annotation (sparse annotation failure)
5. **MITDB record 217** — F1=0.855, worst MITDB record (possible annotation quality issue)
6. **All results on validation set** — no data leakage (AUDIT-TRAIN-007 confirmed)

## QTDB Improvement

| Metric | Before Fix (Q1C) | After Fix (ATR) | Change |
|--------|-------------------|------------------|--------|
| Val F1 | 0.824 | 0.967 | +17.3% |
| Precision | 0.958 | 0.968 | +1.0% |
| Recall | 0.723 | 0.966 | +33.6% |

The recall improvement (+33.6%) confirms that the Q1C sparse annotations were
preventing the model from learning to detect all beats.
