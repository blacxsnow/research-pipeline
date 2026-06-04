# AUDIT-ISP-008C: 5-Fold Cross-Validation

**Date**: 2026-06-02  
**Objective**: Estimate generalization uncertainty of balanced unified ISP training through 5-fold cross-validation. Triggered by 008B failure (CV=41.8%).

## Methodology

- **Model**: Balanced unified ISP (hd16_nb2, inverse-frequency landmark weights)
- **Data**: All 780 records (LUDB + QTDB + ISP), shuffled with seed=42, split into 5 folds
- **Training**: Per fold, 64% train / 16% val / 20% test (rounded from fold sizes)
- **Test set composition**: Random mix of LUDB, QTDB, and ISP records per fold

## Results

| Fold | Avg MAE | qrs_onset | r_peak | qrs_offset | t_peak | N Test Windows | Notes |
|:----:|:-------:|:---------:|:-----:|:----------:|:-----:|:--------------:|-------|
| 0 | 124.53 ms | 89.15 ms | 125.00 ms | 125.40 ms | 182.78 ms | 1,428 | Mixed |
| 1 | 138.40 ms | 47.25 ms | 28.17 ms | 37.56 ms | 102.91 ms | **4,888** | ISP-heavy? |
| 2 | **23.55 ms** | 16.93 ms | 13.66 ms | 11.02 ms | 13.42 ms | 1,647 | Good fold |
| 3 | 49.76 ms | 10.95 ms | 10.96 ms | 7.16 ms | 12.43 ms | 1,613 | |
| 4 | 34.09 ms | 16.37 ms | 11.69 ms | 8.56 ms | 22.91 ms | 1,696 | |

### Summary

| Metric | Value |
|:-------|:------|
| **Mean** | **74.07 ms** |
| **SD** | **47.80 ms** |
| **CV** | **64.5%** |
| **95% CI** | **32.16 – 115.97 ms** |
| **Range** | **23.55 – 138.40 ms** |
| **Best fold** | Fold 2 (23.55 ms) |
| **Worst fold** | Fold 1 (138.40 ms) |

## Analysis

1. **Extreme variance across folds**: CV = 64.5% is even worse than the multi-seed CV (41.8%). The balanced unified ISP model is unstable both across seeds and across data splits.

2. **Fold 1 anomaly**: Fold 1 has 4,888 test windows vs ~1,600 for other folds, suggesting it received a disproportionate share of records with many windows per record (likely ISP at 1000 Hz or QTDB with longer recordings). The random shuffle didn't fully balance fold sizes due to uneven window counts per record.

3. **Fold 2 best case**: The best fold (23.55 ms) matches the original 22.75 ms "breakthrough" result, confirming that under favorable conditions (seed + split combination), the model can achieve good performance. But this is not reproducible.

4. **R-peak convention dominates**: Folds where the model must predict both ISP abs-R-peaks and LUDB/QTDB signed R-peaks on the same test set fail dramatically (fold 0: r_peak=125 ms). Folds where the test set happens to be more homogeneous succeed (fold 2: r_peak=13.66 ms).

## Verdict

CV=64.5% confirms the model is unstable. The 95% CI (32–116 ms) shows the performance is effectively unpredictable. **The balanced unified ISP model cannot be deployed in its current form.**
