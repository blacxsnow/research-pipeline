# AUDIT-ISP-008B: Multi-Seed Stability

**Date**: 2026-06-02  
**Objective**: Quantify the seed sensitivity of balanced unified ISP training (hd16_nb2, landmark balancing, experimental split).

## Methodology

- **Model**: Balanced unified ISP (hd16_nb2, inverse-frequency landmark weights)
- **Seeds**: 0, 1, 2, 3, 4
- **Deterministic mode**: `torch.backends.cudnn.deterministic = True`, `torch.use_deterministic_algorithms(True, warn_only=True)`
- **Acceptance criterion**: CV < 10% of mean

## Results

| Seed | Avg MAE | qrs_onset | r_peak | qrs_offset | t_peak | Best Ep |
|:----:|:-------:|:---------:|:-----:|:----------:|:-----:|:-------:|
| 0 | 39.35 ms | 13.79 ms | 25.17 ms | 26.69 ms | 54.86 ms | 38 |
| 1 | 28.40 ms | 31.85 ms | 21.25 ms | 11.20 ms | 33.54 ms | 37 |
| 2 | 36.88 ms | 24.67 ms | 15.88 ms | 11.61 ms | 32.90 ms | 24 |
| 3 | 77.42 ms | 45.19 ms | 39.96 ms | 29.21 ms | 99.51 ms | 31 |
| 4 | 31.09 ms | 19.42 ms | 17.64 ms | 11.33 ms | 72.65 ms | 39 |

### Summary Statistics

| Metric | Mean | SD | CV | Best | Worst | Spread |
|:-------|:----:|:--:|:--:|:----:|:-----:|:------:|
| **Avg MAE** | **42.63 ms** | **17.83 ms** | **41.8%** | 28.40 ms | 77.42 ms | 49.02 ms |
| qrs_onset | 26.98 ms | 10.88 ms | 40.3% | 13.79 ms | 45.19 ms | 31.40 ms |
| r_peak | 23.98 ms | 8.60 ms | 35.9% | 15.88 ms | 39.96 ms | 24.08 ms |
| qrs_offset | 18.01 ms | 8.16 ms | 45.3% | 11.20 ms | 29.21 ms | 18.01 ms |
| t_peak | 58.69 ms | 25.19 ms | 42.9% | 32.90 ms | 99.51 ms | 66.61 ms |

### Including Prior Non-Deterministic Runs

| Metric | Mean | SD | CV |
|:-------|:----:|:--:|:--:|
| Seeds 0-4 + seed=42 run1 + seed=42 run2 (n=7) | 39.04 ms | 16.57 ms | **42.5%** |
| Range | 22.75 – 77.42 ms | Spread: 54.67 ms | |

## Acceptance Criterion

> SD < 10% of mean

**Result: FAIL** (CV = 41.8%, 4.2× threshold)

## Analysis

The balanced unified ISP training is **highly unstable across seeds**:

1. **CV of 41.8%** — A 2-run comparison (22.75 vs 37.36 ms) from earlier audits suggested instability. Systematic multi-seed testing confirms this with 5 deterministic runs. Seed 3 collapsed entirely (77.42 ms).

2. **P-wave instability is the dominant source of variance**: Seeds with poor P-wave performance (seed 3: p_onset=183 ms, p_peak=118 ms) have high avg MAE. Seeds with reasonable P-wave performance (seed 1: p_peak=40 ms) have lower avg MAE.

3. **R-peak convention conflict**: The model must simultaneously predict abs-based (ISP) and signed-based (LUDB/QTDB) R-peaks. Different seeds converge to different local optima, sometimes favoring P-waves and sometimes QRS.

4. **Deterministic mode does not fix this**: Even with CuDNN determinism + torch deterministic algorithms, seeds produce different results. The stochastic elements (data loading shuffle, dropout) amplify the convention conflict.

5. **The 22.75 ms result was a favorable seed**: The mean of 42.63 ms is much closer to the 37.36 ms second run than to the 22.75 ms first run. The 22.75 ms is 1.14σ below the mean (best of 7).

## Verdict

**FAIL**. The balanced unified ISP model produces results with CV > 40% across seeds. No single result (including 22.75 ms) can be trusted as the true performance. The mean estimate of ~42 ms is likely the most reliable, which is **worse** than the LUDB+QTDB baseline (33.01 ms).
