# Multi-Task R-Peak Findings Report

**Date:** 2026-06-02

## Question

Does multi-task delineation with separate R-peak heads (signed for LUDB/QTDB, absolute-value for ISP) resolve the instability caused by R-peak sign convention mismatch?

## Approach

### Architecture
- **Shared encoder:** ResNet1DEncoder (hd16_nb2, 67,210 params)
- **Dual-head output:** 10 channels
  - Channels 0-3, 5-8: Shared landmarks (PQRST onset/peak/offset)
  - Channel 4: `r_peak_signed` — supervised by LUDB+QTDB (signed positive peak)
  - Channel 9: `r_peak_abs` — supervised by ISP (absolute QRS extremum)
- **Masked BCE loss:** Only the active head per sample is trained (dataset identity via record_id prefix)

### Training
- **Dataset:** unified_isp (LUDB + QTDB + ISP), experimental split (70/15/15)
- **Config:** hd16_nb2, 40 epochs, batch_size=64, lr=1e-3, window_size=256
- **Seeds trained:** 42, 43, 44 (for stability assessment)

### Evaluation
- **Internal:** Landmark MAE per channel (with merged r_peak weighted by n_peaks)
- **External:** Full-signal sliding window R-peak detection on MITDB (48 records, 360Hz) and INCART (75 records, 257Hz) — F1, precision, recall, localization MAE

## Results

### Multi-Seed Stability (Training)

| Seed | Merged R-Peak | R-Peak Signed | R-Peak Abs | Avg MAE |
|------|--------------|---------------|------------|---------|
| 42 | 18.18ms | 22.50ms | 12.86ms | 34.25ms |
| 43 | 18.45ms | 24.36ms | 12.47ms | 62.92ms |
| 44 | 13.02ms | 14.00ms | 12.22ms | 21.41ms |
| **CV** | **18.5%** | **27.2%** | **2.6%** | **53.8%** |

### External R-Peak Detection

| Model | MITDB F1 | MITDB MAE | INCART F1 | INCART MAE |
|-------|----------|-----------|-----------|------------|
| ludb (hd32_nb4) | 0.9601 | 8.81ms | 0.9224 | 11.82ms |
| unified L+Q (hd16_nb2) | **0.9808** | **7.73ms** | **0.9652** | **10.73ms** |
| mt_signed (ch4) | 0.9755 | 7.09ms | 0.8844 | 12.11ms |
| mt_abs (ch9) | 0.3542 | 30.23ms | 0.6842 | 25.67ms |

## Key Findings

### Finding 1: Multi-task improves stability but does NOT eliminate it
- MT merged r_peak CV: **18.5%** (old unified ISP: **41.8%**)
- Improvement of ~23pp, but still above the 10% threshold
- The abs head is remarkably stable (CV=2.6%), suggesting ISP abs peaks are inherently easier to localize (QRS extremum has unambiguous position)

### Finding 2: r_peak_signed generalizes to external datasets; r_peak_abs does NOT
- `mt_signed` (ch4): MITDB F1=0.9755, INCART F1=0.8844 — competitive on MITDB, degraded on INCART
- `mt_abs` (ch9): MITDB F1=0.3542, INCART F1=0.6842 — unusable for signed R-peak detection
- This confirms the abs convention is ISP-specific and does not transfer to datasets with signed R-peaks

### Finding 3: Multi-task training with ISP HARMS signed generalization
- `mt_signed` vs `unified`: Both use the same encoder (hd16_nb2) but differ in training data
  - `unified` (L+Q only): MITDB F1=0.9808, INCART F1=0.9652
  - `mt_signed` (L+Q+ISP with separate abs head): MITDB F1=0.9755, INCART F1=0.8844
- INCART degradation is significant: **0.9652 → 0.8844** (−8pp F1), largely due to recall drop (0.9390 → 0.7961)
- The shared encoder is partially shaped by ISP data even though the abs head is separate, degrading signed R-peak representations

### Finding 4: Unified L+Q remains the best model for external generalization
- The single-head unified model trained without any ISP data achieves the best F1 on both MITDB (0.9808) and INCART (0.9652)
- Adding ISP data in any form (single-head or multi-task) degrades external performance

## Conclusion

**Multi-task R-peak heads partially address the instability issue (CV 41.8% → 18.5%) but introduce a new problem: the shared encoder is degraded by conflicting R-peak conventions.**

The fundamental issue is not just which head is used for prediction, but the fact that the shared encoder must learn representations that accommodate both signed and absolute R-peak conventions. This dilutes the quality of signed R-peak features, harming generalization to external datasets.

**Recommendation: Do NOT integrate ISP into the delineation pipeline, even with multi-task R-peak heads.** The best approach remains training on LUDB + QTDB alone (single-head signed R-peak), which achieves strong external R-peak generalization (MITDB F1=0.98, INCART F1=0.97) without any of the instability introduced by ISP.

## Data Availability

- Results JSON: `results/audit_train_delineation_003_mt_hd16_nb2_seed{42,43,44}.json`
- External eval: `results/audit_eval_external_rpeak.json`
- Checkpoints: `checkpoints/delineation_unified_isp_ii_hd16_nb2_mt_hd16_nb2_seed{42,43,44}.pt`
- Code changes: `src/training/delineation_dataset.py`, `scripts/train_delineation.py`, `scripts/eval_external_rpeak.py`
