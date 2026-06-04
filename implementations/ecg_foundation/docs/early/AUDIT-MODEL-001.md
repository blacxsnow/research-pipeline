# AUDIT-MODEL-001: Target Generation Validation

**Status:** CLOSED — Target generation is correct

## Parameter Verification

At LUDB sampling rate (500 Hz):

| Parameter | Config | Samples | Duration |
|-----------|--------|---------|----------|
| sigma_ms | 20 ms | **10.0 samples** | — |
| radius_ms | 60 ms | **30.0 samples** | — |
| window_size | 256 | 256 | 512 ms |

## Centering Verification

```
Annotation position: 128
Target map peak:     128
Offset:              0 samples (0.0ms)
```

**Target peak is EXACTLY centered on annotation. No offset.**

## Gaussian Shape Verification

```
Target map range: [0.0000, 1.0000]
Max deviation from ideal Gaussian: 0.008189
✓ Target map matches ideal Gaussian (max diff < 0.01)
```

## Visual Verification

Record 177, first beat:
```
Annotation at sample 464
Target peak at sample 464
Offset: 0 samples
```

## Files
- `results/audit_model_001_target_overlay.png` — 5 records: ECG + annotation + target map
- `results/audit_model_001_single_beat.png` — Single beat zoom: ECG + target map

## Conclusion

Target generation is correct:
- Gaussian shape matches theoretical distribution
- Peak is centered on annotation (0 offset)
- Parameters at 500Hz: sigma=10 samples, radius=30 samples
- No bugs in `TargetGenerator.r_peak_map()`
