# AUDIT-DELINEATION-001C: Inter-Expert Agreement Audit

**Status:** COMPLETE

## Summary

- Records loaded: 105
- Records with Expert 2: 11

## Aggregate Agreement (All Records)

| Landmark | N Pairs | Mean Δ (ms) | Median Δ (ms) | Std (ms) | P95 (ms) | ICC | ≤4ms | ≤8ms | ≤20ms | ≤40ms |
|----------|---------|-------------|---------------|----------|----------|-----|------|------|-------|-------|
| p_onset | 0 | - | - | - | - | - | - | - | - | - |
| p_peak | 0 | - | - | - | - | - | - | - | - | - |
| p_offset | 0 | - | - | - | - | - | - | - | - | - |
| qrs_onset | 404 | 3.84 | 0.00 | 14.17 | 28.00 | -1.000 | 37.4% | 57.9% | 86.6% | 99.3% |
| r_peak | 404 | 0.08 | 0.00 | 2.37 | 0.00 | -1.000 | 97.5% | 98.3% | 99.8% | 100.0% |
| qrs_offset | 404 | 2.74 | 2.00 | 16.94 | 36.00 | -1.000 | 36.4% | 51.2% | 85.4% | 96.8% |
| t_onset | 0 | - | - | - | - | - | - | - | - | - |
| t_peak | 368 | 8.14 | 0.00 | 24.29 | 68.00 | -1.000 | 48.1% | 66.3% | 86.1% | 90.2% |
| t_offset | 368 | 11.05 | 4.00 | 27.52 | 80.00 | -1.000 | 30.2% | 42.9% | 73.9% | 87.5% |

## Decision Criteria

- **Strong agreement** (ICC > 0.9, >90% within 20ms): Use AVG of E1/E2
- **Moderate agreement** (ICC 0.7-0.9): AVG + document disagreement
- **Weak agreement** (ICC < 0.7): Train E1/E2 separately

## Bland-Altman Plots

Saved to: `results/audit_delineation_001c/agreement_<landmark>.png`

**Elapsed:** 2.8s