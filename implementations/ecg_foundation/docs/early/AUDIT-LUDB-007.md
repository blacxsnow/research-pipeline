# AUDIT-LUDB-007: Signal ↔ Annotation ↔ Lead Consistency Audit

**Status:** CLOSED — Lead consistency confirmed, but data handling issues found

## Executive Summary

1. **wfdb.rdann IS lead-specific**: Each lead returns different annotation positions (confirmed across all 200 records)
2. **Signal and annotation both use lead ii**: No lead mismatch in data handling
3. **BUT**: 17/200 records have lead ii annotations landing on near-zero signal values (|signal| < 0.1 at annotation peak)
4. **16/200 records have annotation count variance across leads** (different leads have different beat counts)

## Lead-Specific Annotation Verification

For Record 177, the N (R-peak) positions vary across 12 leads:
```
Beat 0: ii=464, v1=455(-9), avl=471(+7), range=18 samples (36ms)
Beat 1: ii=871, v1=861(-10), v6=871(0), range=19 samples (38ms)
Beat 2: ii=1276, v1=1264(-12), avl=1280(+4), range=21 samples (42ms)
```

For Record 111, the variance is much larger:
```
Beat 0: ii=916, iii=995(+79), range=81 samples (162ms)
Beat 1: ii=1593, v6=1640(+47), range=66 samples (132ms)
```

**Conclusion**: Annotations ARE lead-specific, as the coordinator stated. wfdb.rdann returns the correct per-lead annotation file.

## Low Signal at Annotation Records

17 records where lead ii annotation peaks have |signal| < 0.1:

| Record | ii_signal | v4_signal | n_peaks | Notes |
|--------|-----------|-----------|---------|-------|
| 49 | 0.018 | 0.003 | 7 | Both leads near-zero |
| **177** | **0.026** | **0.030** | **11** | **Both leads near-zero** |
| 175 | 0.032 | 0.018 | 9 | Both leads near-zero |
| 104 | 0.040 | 0.361 | 4 | v4 has signal, ii doesn't |
| 117 | 0.044 | 0.028 | 13 | Both leads near-zero |
| 56 | 0.047 | 0.049 | 10 | Both leads near-zero |
| 118 | 0.050 | 0.046 | 8 | Both leads near-zero |
| 58 | 0.051 | 0.007 | 9 | Both leads near-zero |
| 171 | 0.053 | 0.025 | 9 | Both leads near-zero |
| 57 | 0.059 | 0.014 | 12 | Both leads near-zero |
| 115 | 0.080 | 0.081 | 7 | Both leads near-zero |
| 126 | 0.083 | 0.462 | 8 | v4 has signal, ii doesn't |
| 114 | 0.083 | 0.047 | 13 | Both leads near-zero |
| 74 | 0.086 | 0.112 | 5 | Both low |
| 34 | 0.094 | 0.085 | 5 | Both low |
| 82 | 0.096 | 0.589 | 6 | v4 has signal, ii doesn't |
| 95 | 0.098 | 0.139 | 5 | Both low |

**Key insight**: For most low-signal records, ALL leads have low signal at annotation peaks. This is NOT a lead mismatch — the annotation positions genuinely have low signal amplitude across all leads.

## Annotation Count Variance

16 records have different annotation counts across leads. Examples:
- Record 104: lead ii=4 peaks, lead v1=5 peaks
- Record 38: lead iii=8 peaks, lead v1=5 peaks
- Record 112: lead v1=4 peaks, all others=9 peaks

## Cross-Lead N-Position Spread

| Record | Beat 0 Range | Beat 1 Range | Beat 2 Range |
|--------|-------------|-------------|-------------|
| 168 (success) | 24 samples (48ms) | 26 samples (52ms) | 24 samples (48ms) |
| **177 (failure)** | **18 samples (36ms)** | **19 samples (38ms)** | **21 samples (42ms)** |
| 111 (failure) | **81 samples (162ms)** | 66 samples (132ms) | 81 samples (162ms) |

Record 177 has tight cross-lead agreement (18-21 samples). Record 111 has wide spread (56-81 samples).

## Files
- `results/audit_ludb_007_full.json` — Per-record, per-lead annotation data for all 200 records
