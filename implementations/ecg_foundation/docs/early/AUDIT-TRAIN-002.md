# AUDIT-TRAIN-002: R-Peak Detection Training Results

**Updated:** 2026-06-01 (after AUDIT-TRAIN-005 regression investigation)

## Training Configuration (Final)

| Parameter | Value |
|-----------|-------|
| Model | CNNEncoder + RPeakHead |
| Parameters | 23,297 |
| Window size | 256 samples |
| Leads | Primary lead only |
| Normalization | Per-sample z-score |
| Target | Gaussian peaks (σ=8ms, radius=24ms) |
| Loss | Weighted BCE (**pos_weight=1.0**) |
| Optimizer | Adam (lr=1e-3, weight_decay=1e-4) |
| Scheduler | ReduceLROnPlateau (factor=0.5, patience=4) |
| Early stopping | patience=12 |
| Augmentation | **OFF** |
| Tolerance | 75ms |

## Full-Dataset Results (Final)

| Dataset | Records | Train | Val | F1 | Precision | Recall |
|---------|---------|-------|-----|----|-----------|--------|
| **MITDB** | 48 | 33 | 7 | **0.894** | 0.831 | 0.968 |
| LUDB | 200 | 140 | 30 | 0.756 | 0.678 | 0.856 |
| QTDB | 105 | 88 | 17 | 0.712 | 0.575 | 0.933 |
| INCART | 75 | 63 | 12 | 0.807 | 0.678 | 0.996 |

## MITDB Per-Record Summary

- **37/48 records have F1 > 0.95**
- **3 paced records with F1 < 0.80**: 107 (0.48), 217 (0.63), 102 (0.77)
- **Optimal threshold = 0.60** (F1=0.924 vs 0.919 at 0.50)
- **See AUDIT-TRAIN-005.md for full per-record table**

## Key Findings (from AUDIT-TRAIN-005)

1. **pos_weight=10 was the primary regression cause** — F1: 0.894 (pw=1) vs 0.815 (pw=10)
2. **Data augmentation hurts R-peak detection** — F1: 0.894 (OFF) vs ~0.85 (ON)
3. **Best epoch is 23, not 0** — previous "epoch 0" artifact was due to pw=10
4. **Paced records are inherently difficult** — require specialized model or pre-filtering
5. **Architecture is stable** — works across 250-500 Hz, 2-12 leads, 10s-30min recordings

## Previous Subset Results (Historical)

| Dataset | Records | F1 | Precision | Recall |
|---------|---------|----|-----------|--------|
| MITDB | 10 | 0.905 | 0.837 | 0.986 |
| LUDB | 20 | 0.781 | 0.641 | 1.000 |
| QTDB | 8 | 0.735 | 0.581 | 1.000 |
| INCART | 10 | 0.779 | 0.666 | 0.940 |

*Note: Subset results were with pw=10, aug=ON. Full results use pw=1, aug=OFF.*

## Next Steps

1. ~~Scale up: Train on full datasets~~ ✓ (done)
2. **Multi-lead**: Extend to multi-lead input
3. **Beat classification**: Add beat classification head
4. **Delineation**: Add delineation head
5. **Multi-task**: Combine all tasks in single model
