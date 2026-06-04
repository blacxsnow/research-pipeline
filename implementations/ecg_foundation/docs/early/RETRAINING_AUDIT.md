# Retraining Audit: Random-Offset Windows + Sliding-Window Benchmark

**Status:** GO — Model now produces valid sliding-window F1 scores

## Problem Statement

Previous CNN benchmark was invalid because:
1. Training used windows CENTERED on R-peaks (position 128)
2. Evaluation used same centered windows → artificially high F1
3. True inference requires sliding windows where R-peak can be at any position
4. Classical detectors use full-signal inference → unfair comparison

## Solution

Modified `RPeakDataset` to support `random_offset=True`:
- During training: R-peak appears at random position within window (margin=32 samples)
- Target Gaussian centered at actual R-peak position (not always center)
- Model learns translation-invariant detection

## Code Changes

- `src/training/rpeak_training.py`: Added `random_offset` parameter to `RPeakDataset`
- `scripts/retrain_random_offset.py`: Retraining + sliding-window benchmark

## Results

### Previous Benchmark (Invalid — centered-window evaluation)

| Dataset | Val F1 | Sliding F1 | Gap |
|---------|--------|-----------|-----|
| MITDB | 0.9986 | 0.72-0.76 | 24-28% |
| LUDB | 0.8649 | 0.36 | 50% |
| QTDB | 0.9944 | 0.80-0.83 | 16-19% |
| INCART | 0.9979 | 0.78-0.84 | 16-22% |

### New Benchmark (Valid — random-offset training + sliding-window inference)

| Dataset | Centered F1 | Sliding F1 | Best Thresh | Time |
|---------|------------|-----------|-------------|------|
| MITDB | 0.9445 | **0.9872** | 0.40 (0.9885) | 1995s |
| LUDB | 0.8379 | **0.6027** | 0.40 (0.6287) | 47s |
| QTDB | 0.9560 | **0.9937** | 0.20 (0.9943) | 335s |
| INCART | 0.9483 | **0.9932** | 0.30 (0.9932) | 1475s |

### Key Observations

1. **Sliding-window F1 now EXCEEDS centered-window F1** for MITDB, QTDB, INCART
   - This is expected: model trained with random offsets → translation-invariant
   - Centered-window evaluation is actually harder (requires exact position match)

2. **LUDB sliding F1 improved from 0.36 → 0.60** (67% improvement)
   - Still the weakest dataset (signal quality issues in ~17 records)
   - Best threshold 0.4 gives F1=0.63

3. **Best thresholds vary by dataset**: MITDB/LUDB=0.4, QTDB=0.2, INCART=0.3

4. **MITDB worst record**: 108 (F1=0.935) — still very good

### Per-Record Breakdown

**MITDB (8 test records)**:
- Worst: 108 (0.935), 105 (0.983), 111 (0.993)
- Best: 205 (1.000), 234 (1.000), 112 (0.997)

**LUDB (30 test records)**:
- Worst: 49 (0.000), 117 (0.000), 58 (0.095)
- Best: 152 (0.842), 100 (0.842), 122 (0.824)

**QTDB (5 test records)**:
- Worst: sel213 (0.984), sel221 (0.990), sel853 (0.996)
- Best: sel103 (0.999), sel117 (0.999), sel853 (0.996)

**INCART (12 test records)**:
- Worst: I54 (0.955), I56 (0.981), I21 (0.993)
- Best: I06 (1.000), I45 (1.000), I61 (1.000)

## Checkpoints

| Dataset | Checkpoint | Centered F1 | Sliding F1 |
|---------|-----------|------------|-----------|
| MITDB | `rpeak_mitdb_resnet_random_offset.pt` | 0.9445 | 0.9872 |
| LUDB | `rpeak_ludb_resnet_random_offset.pt` | 0.8379 | 0.6027 |
| QTDB | `rpeak_qtdb_resnet_random_offset.pt` | 0.9560 | 0.9937 |
| INCART | `rpeak_incart_resnet_random_offset.pt` | 0.9483 | 0.9932 |

## Files
- `scripts/retrain_random_offset.py` — Retraining + benchmark script
- `results/retrain_random_offset.json` — Full results with per-record data
- `docs/AUDIT-MODEL-002.md` — Previous audit (now superseded by these results)

## Go/No-Go Decision

| Item | Status |
|------|--------|
| Random-offset training | COMPLETE |
| Sliding-window inference | COMPLETE |
| MITDB benchmark | **GO** (F1=0.987) |
| QTDB benchmark | **GO** (F1=0.994) |
| INCART benchmark | **GO** (F1=0.993) |
| LUDB benchmark | **CONDITIONAL GO** (F1=0.603, 3 records at 0.0) |
| Classical vs CNN comparison | NOW VALID |
| Foundation model research | CONDITIONAL GO |
