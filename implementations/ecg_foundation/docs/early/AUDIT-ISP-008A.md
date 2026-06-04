# AUDIT-ISP-008A: Official Split Replication

**Date**: 2026-06-02  
**Objective**: Determine whether conclusions from the experimental split (patient_split, all 475 records) survive transition to the ISP authors' official train/test split.

## Methodology

Added `--isp-split official` to `train_delineation.py`. Official split:
- **Train**: 403 records from `train_data/` (minus ~60 carved for validation)
- **Test**: 72 records from `test_data/`
- Validation carved from train_data using seed=42 permutation

Repeat key experiments from prior audits with this split.

## Results

| Experiment | Arch | Experimental | Official | Δ |
|:-----------|:----:|:-----------:|:--------:|:-:|
| ISP-only | hd32_nb4 | 20.39 ms | **21.83 ms** | +7.1% ✅ |
| ISP-only | hd16_nb2 | 17.39 ms (earlier) | **12.86 ms** | -26.0% |
| ISP→LUDB pretrain | hd32_nb4 | 42.61 ms | **54.69 ms** | +28.4% ❌ |
| ISP→QTDB pretrain | hd32_nb4 | 33.20 ms | **59.00 ms** | +77.7% ❌ |
| Balanced unified ISP | hd16_nb2 | 22.75 ms* | **46.75 ms**† | +105.5% ❌ |

\* Seed-dependent (22.75–37.36 ms range in earlier runs)  
† Tested on ISP test set only (not L+Q+ISP mix), so not directly comparable

## Per-Landmark Detail (Official Split)

### ISP-only hd32_nb4

| Landmark | Experimental | Official |
|:---------|:-----------:|:--------:|
| qrs_onset | 7.6 ms | 6.2 ms |
| r_peak | 9.6 ms | 9.1 ms |
| qrs_offset | 6.5 ms | 6.7 ms |
| t_peak | 37.4 ms | 44.9 ms |

### ISP→LUDB (Official)

| Landmark | LUDB Scratch | ISP→LUDB (Official) |
|:---------|:-----------:|:-------------------:|
| qrs_onset | 6.0 ms | 5.7 ms |
| r_peak | 7.9 ms | 7.4 ms |
| qrs_offset | 8.7 ms | 8.1 ms |
| t_peak | 189.2 ms | 363.9 ms |

### ISP→QTDB (Official)

| Landmark | QTDB Scratch | ISP→QTDB (Official) |
|:---------|:-----------:|:-------------------:|
| qrs_onset | 12.9 ms | 12.6 ms |
| r_peak | 24.0 ms | 25.7 ms |
| qrs_offset | 16.3 ms | 17.7 ms |
| t_peak | 35.9 ms | 39.2 ms |

## Split Agreement Assessment

| Finding | Threshold | Survival |
|:--------|:---------:|:--------:|
| ISP-only best achievable MAE | ±10% | **PASS** (7.1%) |
| ISP→LUDB pretraining benefit | ±10% | **FAIL** (28.4%) |
| ISP→QTDB pretraining benefit | ±10% | **FAIL** (77.7%) |
| Balanced unified ISP ranking | ±10% | **INCONCLUSIVE** (test set mismatch) |

## Verdict

The ISP-only training benchmark survives the split transition within the ±10% threshold. All pretraining comparisons do not — the official split ISP backbone produces **worse** fine-tuning results than training from scratch. This suggests the experimental split pretraining benefit (007D) was at least partially an artifact of the split randomization.

**Recommendation**: Future ISP-only benchmarks should use the official split. Pretraining experiments should be treated as inconclusive until multi-seed stability is resolved.
