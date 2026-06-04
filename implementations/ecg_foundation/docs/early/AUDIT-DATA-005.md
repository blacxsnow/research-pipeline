# AUDIT-DATA-005: QTDB Ground Truth Validation

**Status:** CLOSED — ROOT CAUSE IDENTIFIED AND FIXED

## Executive Summary

The "NeuroKit F1=0.052 on QTDB" was a **ground truth bug**, not a classical method failure.
NeuroKit actually achieves F1≥0.984 against the correct ATR annotations.

## Root Cause

QTDB has two annotation sources:
- `.q1c` — Expert delineation markers. Contains only ~30 R-peaks per 900s recording
  (subset of beats with full P-QRS-T delineation). NOT a complete beat list.
- `.atr` — Beat-by-beat annotations. Contains ALL R-peaks (~1060 per 900s recording).

The previous loader (`qtdb_loader.py`) used `.q1c` as the R-peak source, giving only 30 peaks
per 15-minute recording instead of ~1060. This caused:
1. NeuroKit F1=0.052 (1134 NK peaks vs 30 true → massive FP count)
2. ResNet trained on only 30 peaks (severely undertrained)

## Files

- `results/qtdb_validation/audit_data_005.json` — Per-record validation results
- `results/qtdb_validation/*_overlay.png` — 20 visual overlays
- `src/data/datasets/qtdb_loader.py` — Fixed to use `.atr` as primary R-peak source

## Validation Results (20 Records)

| Record   | ATR R-peaks | Q1C R-peaks | NK Peaks | HR (bpm) | F1 vs ATR | F1 vs Q1C |
|----------|------------|------------|---------|----------|-----------|-----------|
| sel100   | 1134       | 30         | 1134    | 76       | 1.000     | 0.052     |
| sel102   | 1088       | 85         | 1088    | 73       | 0.994     | 0.092     |
| sel103   | 1049       | 30         | 1048    | 70       | 1.000     | 0.056     |
| sel114   | 864        | 50         | 864     | 58       | 0.990     | 0.109     |
| sel116   | 1186       | 50         | 1185    | 79       | 1.000     | 0.081     |
| sel117   | 766        | 30         | 766     | 51       | 1.000     | 0.075     |
| sel123   | 756        | 30         | 756     | 50       | 1.000     | 0.076     |
| sel14046 | 1260       | 31         | 1259    | 84       | 0.999     | 0.048     |
| sel14157 | 1080       | 30         | 1078    | 72       | 0.998     | 0.054     |
| sel14172 | 663        | 50         | 666     | 44       | 0.996     | 0.140     |
| sel15814 | 1032       | 30         | 1035    | 69       | 0.992     | 0.056     |
| sel16265 | 1031       | 30         | 1031    | 69       | 1.000     | 0.057     |
| sel16272 | 851        | 30         | 850     | 57       | 0.999     | 0.068     |
| sel16273 | 1112       | 30         | 1111    | 74       | 1.000     | 0.053     |
| sel16420 | 1063       | 30         | 1064    | 71       | 1.000     | 0.055     |
| sel16483 | 1087       | 30         | 1086    | 72       | 1.000     | 0.054     |
| sel16539 | 922        | 30         | 922     | 61       | 1.000     | 0.063     |
| sel16773 | 1008       | 30         | 1008    | 67       | 1.000     | 0.058     |
| sel16786 | 925        | 30         | 925     | 62       | 1.000     | 0.063     |
| sel16795 | 786        | 30         | 761     | 52       | 0.984     | 0.076     |

**Mean F1 vs ATR: 0.997 | Mean F1 vs Q1C: 0.067**

## Key Findings

1. **NeuroKit works perfectly on QTDB** — F1≥0.984 against correct ground truth
2. **Q1C is NOT an R-peak annotation file** — it's delineation markers (P onset, QRS, T offset)
3. **ATR has ALL beats** — 1060 per record vs 30 in Q1C
4. **23 records (sel30-sel52) have NO .atr** — only .man or .q1c available
5. **sel30 has NO annotations at all** — 0 across all extension types
6. **All HR values are physiological** (44-84 bpm range)

## Annotation Structure

```
Extension   Count   Purpose                    R-peaks per 900s
.atr        82      Beat-by-beat labels        ~1060 (ALL beats)
.q1c        105     Delineation markers        ~30 (subset with P-QRS-T)
.q2c        11      Second expert delineation  ~30 (subset)
.man        105     Manual annotations         ~30 (subset)
```

## Impact on Previous Results

| Metric        | Before Fix (Q1C) | After Fix (ATR) | Change     |
|---------------|-------------------|------------------|------------|
| NK F1 (QTDB)  | 0.052             | 0.997            | +1817%     |
| ResNet F1      | 0.824             | TBD (retrain)    | Expected ↑ |

## Code Changes

`src/data/datasets/qtdb_loader.py`:
- Line 93-117: Changed to use `.atr` as primary R-peak source
- R-peaks now come from all beats in `.atr` (N, V, A, S, L, R, etc.)
- Delineation still parsed from `.q1c` (unchanged)
