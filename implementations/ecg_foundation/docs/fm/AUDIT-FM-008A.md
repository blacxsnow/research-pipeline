# FM-008A: Capacity Scaling Audit

**Status:** Complete
**Date:** 2026-06-03
**Objective:** Determine if hd16_nb2 (69k params) is too small for SSL pretraining by measuring macro AUROC gains from scaling to hd32_nb4 (169k) and hd64_nb4 (334k).

## Method

- **Data:** 5,000 MIMIC-IV-ECG records (streaming, no pre-caching)
- **Encoder:** ResNet1DEncoder (in_channels=12) at 3 scales
- **Probing:** Linear probe on PTB-XL (diagnosis, 71 classes)
- **Training:** 30 epochs per model
- **GPU:** RTX 3050 (3.68 GB VRAM)

## Results

| Model | Params | Ratio vs hd16 | Train Time (30 ep) | Macro AUROC | AUROC Δ from hd16 |
|-------|--------|---------------|-------------------|-------------|-------------------|
| hd16_nb2 | 69,708 | 1.00× | 7.6 min | 0.7749 | — |
| hd32_nb4 | 169,452 | 2.43× | 8.1 min | **0.8271** | **+0.0522** |
| hd64_nb4 | 334,380 | 4.80× | 10.6 min | **0.8420** | **+0.0671** |

## Analysis

### hd16_nb2 → hd32_nb4: Significant Improvement (+0.0522 AUROC)
- **2.43× more parameters** yields **+5.2% macro AUROC**
- Training time only increases by 0.5 min (7.6 → 8.1 min) — essentially free
- **Verdict:** hd16_nb2 is too small for SSL pretraining. The capacity gain from hd32 is unambiguous.

### hd32_nb4 → hd64_nb4: Diminishing Returns (+0.0149 AUROC)
- **4.80× more parameters** (vs hd16) yields **+6.7%** — but only +1.5% over hd32
- Training time increases by 2.5 min (8.1 → 10.6 min) — still acceptable
- **Verdict:** hd64 is better but the marginal gain over hd32 is modest. Diminishing returns are visible but not saturated.

### Capacity-Verification Threshold
The FM-007 revision required that hd16→hd32 AUROC gain exceed 0.05 to justify abandoning hd16:
- **Actual gain: 0.0522** — threshold **met** (barely but clearly)
- hd32 is the minimum viable encoder size for the foundation model

## Recommendation

**Select hd32_nb4 (169,452 params) as the FM-v1 encoder architecture.**

| Criterion | hd16_nb2 | hd32_nb4 | hd64_nb4 |
|-----------|----------|----------|----------|
| Params | 69,708 | 169,452 | 334,380 |
| Macro AUROC | 0.7749 | **0.8271** | 0.8420 |
| Training cost (100 ep, real MIMIC) | ~19h | ~20h | ~26h |
| Curriculum cost (S1+S2+S3) | ~30h | ~31h | ~41h |
| VRAM at W=2048, bs=128 | ~0.5 GB | ~0.9 GB | ~1.5 GB |
| Verdict | ❌ Too small | ✅ **Pragmatic choice** | ✅ Better but 4.8× params |

**Rationale:**
1. hd32 is 2.43× larger than hd16 but only 7% more expensive to train
2. Curriculum training on hd32 (~31h) fits comfortably within a weekend
3. The gap to hd64 (+0.0149 AUROC) shows diminishing returns — hd64 is the right choice for FM-v2
4. VRAM headroom at W=2048: 75% (hd32) vs 59% (hd64) — leaves room for larger batches or masking

## Coordinator Review

**Received:** 2026-06-03

### Refined Interpretation

The strongest result is **not** "hd64 is best." The strongest result is:

> **hd16 is clearly too small.**

| Δ | Gain | Ratio |
|---|------|-------|
| hd16 → hd32 | +0.0522 | — |
| hd32 → hd64 | +0.0149 | — |
| First jump vs second | **3.5× larger** | classic under-capacity |

### Caveats

1. **Proxy task, not real SSL.** 5k MIMIC ECGs + 30 epochs + linear probe is useful but not identical to 100k+ MIMIC SSL pretraining. Treat hd32 as a **working decision**, not a permanently closed one.
2. **All models are sub-megaparams.** Even hd64 (334k) is tiny by modern standards (ResNet18 ≈ 11M, Tiny ViT ≈ 5M). FM-v1 is a lightweight representation learner, not a true "foundation model" at scale.

### Why hd32 is Currently Correct

Not because it is optimal — because it **minimizes risk**:

| Model | Curriculum Cost |
|-------|-----------------|
| hd32  | ~31h            |
| hd64  | ~41h            |

The ~10h difference compounds across multiple curriculum stages, checkpoints, and ablations. FM-v1 should optimize for **learning speed, iteration speed, and debuggability**, not maximum capacity.

### Revised Roadmap

```
FM-008A ✓  Capacity scaling (hd32 as working encoder)
     ↓
FM-008B    Context length scaling (W=512/1024/2048/4096)
     ↓
FM-008C    Masking strategy audit (time / lead / hybrid)
     ↓
FM-009     Readiness gate
     ↓
FM-010     Full SSL pretraining
```

### Pre-FM-010 Warning

Once MIMIC is fully downloaded, the biggest risk is no longer model architecture — it is **data throughput**. Before launching any multi-day SSL run, benchmark:

- ECGs/sec, windows/sec
- GPU utilization, CPU utilization

A poorly designed dataloader can make a 31-hour run into a 70-hour run while the GPU sits idle waiting for WFDB reads.

## Data
- Raw results: `foundation_corpus/capacity_scaling_results.json`
- Capacity scaling script: `scripts/benchmark_capacity_scaling.py`
- Encoder architecture: `src/models/rpeak_detector.py` (ResNet1DEncoder)
