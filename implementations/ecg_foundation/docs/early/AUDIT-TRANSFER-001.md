# AUDIT-TRANSFER-001: Cross-Dataset Generalization Matrix

- **Author**: Automated audit
- **Date**: 2026-06-01
- **Provenance**: 7d6230f2 AUDIT-VIS-001/002/003 verified | 4 models trained on RTX 3050 Laptop (4GB)
- **Architecture**: ResNet1D hd32_nb4 (encoder + RPeakHead)
- **Method**: Sliding-window inference (stride=4, window=256, threshold=0.3)
- **Duration**: 63.1 min (4 models × 4 datasets = 16 cells)

## Protocol

- **Same-dataset**: Train on 70%, evaluate on held-out 15% test split (PatientLevelRandom, seed=42)
- **Cross-dataset**: Train on full dataset, evaluate on ALL records of target dataset
- **Tolerance**: 7.5% of sampling rate (e.g., 27ms at 360Hz, 30ms at 250Hz)
- **Metrics**: TP/FP/FN counted globally across all records, then precision/recall/F1 computed from totals
- **Transfer Ratio**: cross-F1 / self-F1 (>1.0 = model generalizes better than on its own test set)

## Results Matrix (F1 Aggregate)

| Train ↓ \ Test → | MITDB | QTDB | INCART | LUDB |
|------------------|-------|------|--------|------|
| **MITDB**        | 0.969 | 0.953 | 0.904  | 0.877 |
| **QTDB**         | 0.914 | 0.994 | 0.905  | 0.874 |
| **INCART**       | 0.923 | 0.959 | 0.962  | 0.887 |
| **LUDB**         | 0.924 | 0.951 | 0.911  | 0.901 |

## Transfer Ratios (Cross / Self)

| Train ↓ \ Test → | MITDB | QTDB | INCART | LUDB |
|------------------|-------|------|--------|------|
| **MITDB**        | 1.000 | 0.984 | 0.933  | 0.906 |
| **QTDB**         | 0.919 | 1.000 | 0.910  | 0.879 |
| **INCART**       | 0.960 | 0.997 | 1.000  | 0.922 |
| **LUDB**         | 1.025 | 1.055 | 1.012  | 1.000 |

## Detailed Per-Cell Results

| Train | Test | F1 | Precision | Recall | TP | FP | FN | Records |
|-------|------|------|-----------|--------|-----|-----|-----|---------|
| MITDB | MITDB | 0.969 | 0.941 | 0.998 | 17,767 | 1,107 | 44 | 8 |
| MITDB | QTDB | 0.953 | 0.930 | 0.977 | 80,286 | 6,082 | 1,873 | 82 |
| MITDB | INCART | 0.904 | 0.876 | 0.934 | 145,407 | 20,645 | 10,213 | 75 |
| MITDB | LUDB | 0.877 | 0.789 | 0.989 | 1,810 | 485 | 21 | 200 |
| QTDB | MITDB | 0.914 | 0.865 | 0.969 | 90,498 | 14,185 | 2,912 | 48 |
| QTDB | QTDB | 0.994 | 0.990 | 0.999 | 14,607 | 150 | 15 | 13 |
| QTDB | INCART | 0.905 | 0.883 | 0.928 | 144,458 | 19,158 | 11,162 | 75 |
| QTDB | LUDB | 0.874 | 0.836 | 0.915 | 1,675 | 328 | 156 | 200 |
| INCART | MITDB | 0.923 | 0.868 | 0.986 | 92,078 | 14,042 | 1,332 | 48 |
| INCART | QTDB | 0.959 | 0.934 | 0.985 | 80,927 | 5,720 | 1,232 | 82 |
| INCART | INCART | 0.962 | 0.928 | 0.998 | 27,086 | 2,110 | 48 | 12 |
| INCART | LUDB | 0.887 | 0.832 | 0.950 | 1,739 | 351 | 92 | 200 |
| LUDB | MITDB | 0.924 | 0.863 | 0.994 | 92,852 | 14,769 | 558 | 48 |
| LUDB | QTDB | 0.951 | 0.931 | 0.972 | 79,822 | 5,948 | 2,337 | 82 |
| LUDB | INCART | 0.911 | 0.881 | 0.945 | 146,990 | 19,934 | 8,630 | 75 |
| LUDB | LUDB | 0.901 | 0.845 | 0.965 | 273 | 50 | 10 | 30 |

## Asymmetry Analysis

| Pair | A→B | B→A | Asymmetry | Larger direction |
|------|-----|-----|-----------|-----------------|
| MITDB↔QTDB | 0.953 | 0.914 | +0.039 | MITDB→QTDB |
| MITDB↔INCART | 0.904 | 0.923 | -0.019 | INCART→MITDB |
| MITDB↔LUDB | 0.877 | 0.924 | -0.046 | LUDB→MITDB |
| QTDB↔INCART | 0.905 | 0.959 | -0.054 | INCART→QTDB |
| QTDB↔LUDB | 0.874 | 0.951 | -0.077 | LUDB→QTDB |
| INCART↔LUDB | 0.887 | 0.911 | -0.024 | LUDB→INCART |

**Largest asymmetry**: QTDB↔LUDB (0.077) — LUDB model transfers to QTDB far better than vice versa.

## Key Findings

1. **LUDB model is the best generalist**: Transfer ratios >1.0 on all 3 other datasets (1.025, 1.055, 1.012). It actually performs better on MITDB, QTDB, and INCART than on its own test split.

2. **INCART model is the second-best generalist**: Strong cross-dataset F1s (0.923, 0.959) with only 12 test records for self-evaluation.

3. **QTDB model overfits most**: Transfer ratios 0.919, 0.910, 0.879 — loses 8-13% on other datasets. Likely because QTDB has only 13 test records and very clean, controlled signals.

4. **LUDB is the hardest target for all models**: Every model's worst cross-dataset F1 is on LUDB (0.874-0.887). LUDB's 500Hz sampling, diverse morphologies, and 200 records make it the most challenging.

5. **Asymmetry pattern**: LUDB-trained models transfer out better than other models transfer into LUDB. This suggests LUDB's diversity forces the model to learn more robust features.

6. **All cross-dataset F1s ≥ 0.874**: No catastrophic transfer failures. The R-peak detection task is largely transferable across datasets.

## QTDB Record Note

23 QTDB records (`sel30`–`sel52`) have `.hea` header files but no `.atr` annotation files. These were skipped gracefully. The evaluated set includes 82 of 105 disk records (the 13 self-test records + all valid cross-dataset records).

## Outputs

- `results/transfer_matrix.json` — Full matrix with per-cell TP/FP/FN
- `results/transfer_matrix.csv` — Tabular format with transfer ratios
- `results/transfer_per_record.csv` — Per-record F1/precision/recall for all 513 evaluations
- `results/transfer_heatmap.png` — F1 heatmap + transfer ratio heatmap (side by side)

## Status

- [x] 16/16 cells completed
- [x] All outputs saved
- [x] No errors (warnings are expected QTDB missing annotations)
- [x] Report written
