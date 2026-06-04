# AUDIT-MODEL-004: Wave Discrimination — Model Output at P, QRS, T Peaks

**Date:** 2026-06-01
**Dataset:** LUDB (200 records, lead ii)
**Model:** `rpeak_ludb_resnet_random_offset_corrected.pt` (corrected annotations + random-offset windows)

## Hypothesis

> If `Output(P) ≈ Output(QRS)`, then the model is not truly specialized.
> If `Output(QRS) >> Output(P), Output(T)`, then the problem is downstream peak extraction.

## Results

### Aggregate Output by Annotation Type

| Type       | Mean    | Median  | Std     | Min     | Max     | N     |
|------------|---------|---------|---------|---------|---------|-------|
| **QRS (N)**| 0.5359  | 0.6191  | 0.1898  | 0.0044  | 0.7418  | 1562  |
| P peak     | 0.2389  | 0.2430  | 0.1346  | 0.0035  | 0.7198  | 1562  |
| T peak     | 0.2046  | 0.1354  | 0.1886  | 0.0030  | 0.7229  | 1562  |
| Baseline   | 0.0416  | 0.0070  | 0.1014  | 0.0003  | 0.7581  | 3999  |

**Global QRS/P ratio: 2.24×** (mean), **2.56×** (median)

### QRS/P Ratio Distribution Across 200 Records

| Metric           | Value |
|------------------|-------|
| Mean ratio       | 3.87  |
| Median ratio     | 2.20  |
| P > QRS (ratio < 1.0) | **21 records** |
| Poor (ratio < 2.0) | **83 records (41.5%)** |
| Acceptable (≥ 2.0) | 117 records |
| Good (≥ 5.0)    | 30 records |

### Worst Discrimination Records

| Record | QRS Mean | P Mean | T Mean | Baseline | QRS/P | QRS/T |
|--------|----------|--------|--------|----------|-------|-------|
| 24     | 0.1279   | 0.5586 | 0.0547 | 0.0267   | 0.23  | 2.34  |
| 138    | 0.0548   | 0.1645 | 0.1513 | 0.0259   | 0.33  | 0.36  |
| 13     | 0.1951   | 0.5391 | 0.2470 | 0.0432   | 0.36  | 0.79  |
| 180    | 0.1214   | 0.3297 | 0.0794 | 0.0212   | 0.37  | 1.53  |
| 3      | 0.1783   | 0.3899 | 0.1424 | 0.0422   | 0.46  | 1.25  |
| 20     | 0.2238   | 0.4096 | 0.1751 | 0.0548   | 0.55  | 1.28  |
| 58     | 0.0786   | 0.1018 | 0.6887 | 0.0182   | 0.77  | 0.11  |
| 127    | 0.4413   | 0.5770 | 0.0344 | 0.0515   | 0.76  | 12.83 |

### Best Discrimination Records

| Record | QRS Mean | P Mean | T Mean | Baseline | QRS/P | QRS/T |
|--------|----------|--------|--------|----------|-------|-------|
| 10     | 0.7125   | 0.0087 | 0.2092 | 0.0398   | 81.90 | 3.41  |
| 65     | 0.4699   | 0.0104 | 0.2770 | 0.0316   | 45.18 | 1.70  |
| 7      | 0.6832   | 0.0182 | 0.2645 | 0.0537   | 37.54 | 2.58  |
| 56     | 0.4582   | 0.0175 | 0.6521 | 0.0499   | 26.18 | 0.70  |
| 192    | 0.7114   | 0.0291 | 0.2691 | 0.0573   | 24.45 | 2.64  |

## Interpretation

### Finding 1: Model is NOT truly QRS-specialized

**21/200 records have P output > QRS output.** The model frequently fires on P waves more strongly than R peaks. This is a systematic failure, not an edge case.

### Finding 2: Two distinct failure modes

**Failure Mode A — P-wave hallucination (21 records):**
- QRS/P ratio < 1.0
- Record 24: P output = 0.559 vs QRS = 0.128 — model marks P waves 4× more strongly
- Record 13: P output = 0.539 vs QRS = 0.195

**Failure Mode B — T-wave hallucination:**
- Record 58: T output = 0.689 vs QRS = 0.079 — model marks T waves 9× more strongly
- Record 138: T output = 0.151 vs QRS = 0.055

### Finding 3: The problem is NOT downstream peak extraction

The model output at P peaks (mean 0.24) and T peaks (mean 0.20) is substantial. Peak extraction (argmax, threshold, NMS) cannot fix this because the model itself is producing high activations at the wrong locations. The model is not learning to discriminate QRS morphology from P/T morphology.

### Finding 4: High variance across records

Best record: QRS/P = 81.9× (Record 10)
Worst record: QRS/P = 0.23× (Record 24)
This 350× spread in discrimination capability suggests the model is not learning a generalizable QRS detector.

## Root Cause Analysis

The model architecture (ResNet1D with hd32_nb4) has sufficient capacity. The issue is in the **training signal**:

1. **Random-offset windows** place the R-peak at random positions, but always generate a Gaussian target at the R-peak position. The model learns to detect whatever peak is near the R-peak annotation — which may be P or T waves if the annotation is slightly off, or if the window contains a strong P/T wave near the expected R-peak position.

2. **The model has no negative signal at P/T waves.** During training, negative windows (no R-peak) produce zero targets, but windows WITH R-peaks also contain P and T waves. The model is never explicitly taught to suppress P/T activations — only to produce high activations at the annotated R-peak position.

3. **The wide Gaussian (sigma=20ms, radius=60ms)** may be too wide, causing the model to "absorb" nearby P/T wave activations into the R-peak target.

## Verdict

**The model is not truly specialized for QRS detection.** It is a general cardiac-wave detector with a bias toward R-peaks on well-behaved records, but frequently marks P and T waves on challenging records.

## Recommendations

### Option 1: Multi-class output
Add a head that predicts 3 classes: `[R-peak, P-wave, T-wave]`. Train with multi-task loss. Forces the model to discriminate between wave types.

### Option 2: Hard negative mining
During training, include windows centered on P-waves and T-waves as negative examples with explicit suppression targets. Force the model to learn that P/T waves are NOT R-peaks.

### Option 3: Narrower Gaussian + higher threshold
Reduce sigma from 20ms to 8ms, reduce radius from 60ms to 24ms. This produces a tighter target that may force sharper peak detection. But this does not address the fundamental lack of P/T discrimination.

### Recommended: Option 1 (multi-class)
This directly addresses the root cause — the model currently has no mechanism to distinguish wave types.
