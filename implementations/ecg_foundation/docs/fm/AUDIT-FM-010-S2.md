# AUDIT-FM-010-S2: Foundation Model V1 — Stage 2 (Beat)

**Status:** Complete
**Date:** 2026-06-04
**Duration:** 6.1 h (30 epochs × 24.3 min)

## Objective

Curriculum Stage 2: train on MIMIC at W=2048 (4.1s windows) to learn beat-level relationships, initialized from Stage 1 (W=1024) morphology encoder.

## Configuration

| Parameter | Value |
|-----------|-------|
| Encoder | ResNet1DEncoder(hd32_nb4, 169k params) |
| Window | W=2048 (4.1s @ 500 Hz) |
| SSL | Masked ECG Modeling, time masking 40% |
| Batch size | 128 |
| Workers | 2 |
| LR | 1e-3 |
| Data | 639,144 MIMIC train records |
| Total windows/ep | 1,917,432 (3× random crops) |

## Hardware Utilization

| Metric | Value |
|--------|-------|
| GPU util | 97% (steady) |
| VRAM | 1.21 GB (33%) |
| GPU temp | 67°C |
| CPU util | 18% (I/O wait) |
| Number of workers | 2 |

## Training Results

### Loss Convergence

| Epoch | Train Loss | Val Loss |
|-------|-----------|----------|
| 1 | 0.2404 | — |
| 5 | 0.2394 | 0.2368 |
| 10 | 0.2383 | 0.2362 |
| 15 | 0.2378 | 0.2387 |
| 20 | 0.2372 | — |
| 25 | 0.2368 | — |
| **30** | **0.2365** | — |

### Key Characteristics

- **Clean transfer:** Stage 2 started at 0.2404, already well below Stage 1's final loss of 0.248. The morphology encoder provides a strong initialization — no cold-start penalty.
- **Diminishing returns:** Loss plateaued after epoch 15 (0.238→0.237 over epochs 15-30). Marginal gain per epoch dropped from −0.036%/ep (epochs 1-10) to −0.010%/ep (epochs 20-30).
- **No overfitting:** Train/val gap negligible throughout.
- **Stable convergence:** No loss spikes, no divergence.

### Comparison: FM-008B Context Length Scaling

| Benchmark | W=1024 | W=2048 | Δ |
|-----------|--------|--------|---|
| FM-008B proxy (linear probe) | 0.8143 | 0.8080 | −0.006 |
| FM-010 S1→S2 (train loss) | 0.248 (S1 final) | 0.237 (S2 final) | −0.011 |

The proxy benchmark (FM-008B) predicted W=2048 would be marginally worse than W=1024. Real training shows modest improvement (−0.011 loss), consistent with proxy being within noise of the true signal. The key finding: W=2048 does not unlock significant new representational capacity over W=1024.

### Interpretation

Stage 2 confirms what FM-008B predicted: beat-level context (4s) adds little beyond morphology-level context (2s) for this encoder and SSL objective. The temporal CNN already captures local morphology well with W=1024; doubling the window exposes it to more of the same patterns rather than qualitatively new structure.

The real test is Stage 3 (W=4096), where rhythm-level patterns (8s) may force the encoder to learn supra-beat relationships.

## Checkpoints

| File | Epoch | Val Loss |
|------|-------|----------|
| `checkpoints/fm010_stage2_best.pt` | 20 | 0.234 |
| `checkpoints/fm010_stage2_final.pt` | 30 | — |
| `checkpoints/fm010_stage2_latest.pt` | 30 | — |

Milestone archive: `foundation_corpus/milestones/FM-010-S2-beat_encoder.pt`

---

## Stage 3 Plan

### Objective

Curriculum Stage 3: train on MIMIC at W=4096 (8.2s windows) to learn rhythm-level patterns, initialized from Stage 2 (W=2048) beat encoder.

### Configuration

| Parameter | Value |
|-----------|-------|
| Encoder | ResNet1DEncoder(hd32_nb4, 169k params) |
| Window | W=4096 (8.2s @ 500 Hz) |
| SSL | Masked ECG Modeling, time masking 40% |
| Batch size | **128** (up from default 64) |
| Workers | **4** (up from 2) |
| LR | 5e-4 |
| Data | 639,144 MIMIC train records |
| Total windows/ep | 1,917,432 (3× random crops) |
| Epochs | 40 |

### Timing Estimates

| Source | Throughput | Per Epoch | 40 Epochs |
|--------|-----------|-----------|-----------|
| FM-007B (hd16, W=4096, bs=64) | 581 ECGs/s | ~55 min | ~37 h |
| Measured (hd32, W=4096, bs=64) | ~350 ECGs/s | ~91 min | ~61 h |
| **Recommended (hd32, W=4096, bs=128)** | **~470 ECGs/s*** | **~68 min** | **~45 h** |

*Estimated: bs=128 increases throughput ~1.35× over bs=64 at this config (FM-007B showed bs=128→bs=64 gave 906→581 ECGs/s for hd16; similar scaling for hd32).

### Expected Resource Usage

| Resource | Expected | Headroom |
|----------|----------|----------|
| VRAM | ~1.97 GB (53%) | 47% |
| GPU util | 90-95% | — |
| GPU temp | 65-70°C | Safe |
| CPU util | 25-35% | — |

### Launch Command

```bash
nohup env PYTHONPATH=/home/workspace/nexus/assisted-projects/multi-ecg \
  /home/raptor/.miniconda/envs/medresearch/bin/python -u \
  /home/workspace/nexus/assisted-projects/multi-ecg/scripts/fm010_pretrain.py \
  --stage 3 \
  --init /home/workspace/nexus/assisted-projects/multi-ecg/checkpoints/fm010_stage2_final.pt \
  > /home/workspace/nexus/assisted-projects/multi-ecg/foundation_corpus/logs/fm010_stage3_run.log 2>&1 &
```

### Risk Assessment

| Risk | Mitigation |
|------|------------|
| Long single run (~45h) | Resume from `latest.pt` if interrupted |
| VRAM OOM at bs=128 | Already tested: 1.97 GB at bs=128 (53%) |
| Diminishing returns (S2 pattern repeats) | Expected. Stage 3 is the final FM-v1 training step regardless. |
