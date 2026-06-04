# AUDIT-MODEL-002: Record 177 Deep Dive + Sliding Window Inference

**Status:** CLOSED — Three critical findings

## Executive Summary

1. **Normalization bug**: Without per-window z-score normalization, model output is ~0.18 (useless). With normalization, model outputs 0.98 on centered windows.
2. **Evaluation methodology flaw**: Previous F1 scores were computed on RPeakDataset windows (centered on R-peaks). True sliding window inference on full signals gives much lower F1.
3. **Record-specific findings**: The model IS detecting R-peaks but with significant false negatives and position offsets.

## Finding 1: Normalization Bug

The RPeakDataset normalizes each window independently:
```python
mean = window.mean()
std = window.std() + 1e-8
window = (window - mean) / std
```

When running inference on raw (unnormalized) signal, model output max = 0.185.
When running with normalization, model output max = 0.981.

**This means our previous AUDIT-DATA-007 overlays and any evaluation without normalization was measuring garbage.**

## Finding 2: Evaluation Methodology Flaw

### Previous Evaluation (RPeakDataset windows)
- Training creates windows CENTERED on R-peaks
- Model sees R-peak at position 128 in every positive window
- Target has Gaussian at position 128
- Model learns: "high output at position ~131 = R-peak"
- Evaluated on same type of windows → F1=0.8649 (LUDB)

### True Evaluation (Sliding window, stride=128)
- Windows at arbitrary positions in the signal
- R-peak may be at any position in the window (0-255)
- Model was ONLY trained on centered windows
- Model output drops significantly

| Dataset | Previous F1 | Sliding Window F1 (sample) |
|---------|-------------|---------------------------|
| MITDB | 0.9986 | ~0.72-0.76 |
| LUDB | 0.8649 | ~0.36 (mean, 200 records) |
| QTDB | 0.9944 | ~0.80-0.83 |
| INCART | 0.9979 | ~0.78-0.84 |

**LUDB is hardest because its 10-second records have fewer windows for sliding inference.**

## Finding 3: Record-Level Deep Dive

### Record 168 (Success Record)
- 7 annotation peaks, signal at peaks: 0.47-0.57 (good)
- Sliding window F1=0.462 with threshold 0.3
- Model detects 6 peaks, 3 TP, 3 FP, 4 FN
- Model output at annotation peaks: 0.29-0.41 (below 0.5 threshold)

### Record 177 (Failure Record)  
- 11 annotation peaks, signal at peaks: 0.01-0.05 (near-zero)
- Sliding window F1=0.000 at all thresholds
- Model detects 4 peaks, 0 TP, 4 FP, 11 FN
- Model output at annotation peaks: 0.04-0.07 (essentially zero)
- BUT model max output = 0.47 — it IS detecting something, just not at annotation positions

### Key Comparison: Record 168 vs 177

| Metric | Record 168 | Record 177 |
|--------|-----------|-----------|
| Annotation count | 7 | 11 |
| Signal at annotations | 0.47-0.57 | 0.01-0.05 |
| Model max output | 0.48 | 0.47 |
| Model output at annotations | 0.29-0.41 | 0.04-0.07 |
| Sliding window F1 | 0.462 | 0.000 |
| n_detected (threshold 0.3) | 6 | 4 |

**Both records have similar model max output (~0.48), but Record 177's annotations don't align with where the model is detecting.**

## Implications

1. **All previous F1 scores are inflated** — they measured centered-window detection, not true generalization
2. **The model needs retraining** with random-offset windows to learn translation-invariant detection
3. **Record 177 is genuinely harder** — annotations at near-zero signal positions, model can't find peaks there
4. **Record 168 partially works** — model detects some peaks but misses 4/7

## Files
- `results/audit_model_002_168_deep_dive.png` — Full deep dive plots
- `results/audit_model_002_177_deep_dive.png` — Full deep dive plots
- `results/audit_model_002_norm_test.png` — Normalization impact test
- `results/audit_model_002_offset_test.png` — R-peak offset test
- `results/audit_model_002_full_sliding.json` — 200-record sliding window results
