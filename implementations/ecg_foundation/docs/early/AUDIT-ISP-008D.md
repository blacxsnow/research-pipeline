# AUDIT-ISP-008D: Pretraining Ablation Matrix

**Date**: 2026-06-02  
**Objective**: Determine whether cross-dataset encoder pretraining provides any benefit, and whether ISP specifically provides unique pretraining value.

## Methodology

For each dataset pair (A→B):
1. Train model A from scratch (encoder baseline)
2. Use A's encoder weights to initialize model B's encoder
3. Randomly reinitialize B's head
4. Train B (full fine-tuning)
5. Compare against B from scratch

Additional metric: **epochs to convergence** (best epoch).

Official ISP split used for ISP data. Seed=42 for all runs.

## Full Ablation Matrix

| Experiment | Final MAE | Best Ep | vs Scratch | Δ% | Source Epochs* |
|:-----------|:---------:|:-------:|:----------:|:-:|:--------------:|
| **ISP scratch** | **21.83 ms** | 12 | — | — | 12 |
| LUDB→ISP | 31.59 ms | 14 | +9.76 ms | **+44.7%** ❌ | 14 |
| QTDB→ISP | 27.77 ms | 13 | +5.94 ms | **+27.2%** ❌ | 13 |
| | | | | | |
| **QTDB scratch** | **50.15 ms** | 25 | — | — | 25 |
| LUDB→QTDB | 89.39 ms | 34 | +39.24 ms | **+78.2%** ❌ | 34 |
| ISP→QTDB | 59.00 ms | 20 | +8.85 ms | **+17.6%** ❌ | 20 |
| | | | | | |
| **LUDB scratch** | **45.08 ms** | 39 | — | — | 39 |
| QTDB→LUDB | 48.59 ms | 38 | +3.51 ms | **+7.8%** ❌ | 38 |
| ISP→LUDB | 54.69 ms | 39 | +9.61 ms | **+21.3%** ❌ | 39 |

\* Epochs to convergence = best epoch (where checkpoint was saved)

## Key Findings

### 1. No cross-dataset pretraining benefit
Every pretrained encoder *degrades* performance compared to training from scratch. Across all 6 pretraining experiments:
- **Mean Δ**: **+32.9%** (all worse)
- **Best Δ**: QTDB→LUDB at +7.8% (marginally worse)
- **Worst Δ**: LUDB→QTDB at +78.2% (catastrophic)

### 2. ISP does not help as a pretraining source (official split)
- ISP→LUDB: +21.3% worse than LUDB scratch
- ISP→QTDB: +17.6% worse than QTDB scratch
- This contradicts AUDIT-ISP-007D (−20-24% improvement with experimental split)

### 3. ISP cannot benefit from other datasets
- LUDB→ISP: +44.7% worse than ISP scratch
- QTDB→ISP: +27.2% worse than ISP scratch
- ISP is already the best-performing single dataset (21.83 ms)

### 4. Reverse pretraining (QTDB→LUDB) is least harmful
At +7.8%, QTDB→LUDB is the only case close to scratch performance. QTDB and LUDB share the ambulatory ECG domain and signed R-peak convention.

## Why the 007D Result Did Not Replicate

AUDIT-ISP-007D reported ISP→LUDB (−20.7%) and ISP→QTDB (−24.4%) improvements using the **experimental split**. The current audit used the **official split**. Key differences:

| Factor | 007D (Experimental) | 008D (Official) |
|:-------|:------------------:|:---------------:|
| ISP train records | ~415 (all 475 pooled, 70%) | 343 (train_data only, minus val) |
| ISP test records | ~72 (from patient_split 15%) | 72 (test_data, fixed) |
| ISP backbone performance | 17.39 ms (hd16_nb2) | 21.83 ms (hd32_nb4) |
| ISP→LUDB | 42.61 ms (−20.7%) | 54.69 ms (+21.3%) |

The official ISP backbone is trained on ~18% fewer records. This suggests the pretraining benefit in 007D may have been driven by the larger/richer training set (all 475 records) rather than ISP's intrinsic feature quality. When the backbone is trained on the official train split (343 records), the benefit disappears.

## Verdict

**No cross-dataset encoder pretraining benefit exists**. ISP does not provide unique pretraining value for LUDB/QTDB, and LUDB/QTDB cannot replace ISP training. Training from scratch on the target dataset is uniformly better.

**Recommendation**: Drop all pretraining experiments. Direct training on target data is the optimal strategy.
