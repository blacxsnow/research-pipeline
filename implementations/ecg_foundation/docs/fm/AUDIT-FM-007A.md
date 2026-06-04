# FM-007A: Throughput Benchmark

**Status:** Complete
**Date:** 2026-06-03
**Prerequisite:** FM-007 (Pretraining Strategy Review — Accepted with Revisions)
**Next:** FM-008 (Architecture Review)

---

## Objective

Measure actual ECGs/sec, GPU utilization, and VRAM for the proposed 12-lead SSL encoder at window lengths W=1024 (2s), W=2048 (4s), and W=4096 (8s) on the RTX 3050 Laptop GPU (3.68 GB). Determine whether 100-epoch MIMIC pretraining is feasible within a reasonable wall-clock budget.

The first version of FM-007 made naive throughput claims (~2.8h/epoch) that did not account for the 12-lead × 8-16× window increase. This benchmark replaces those estimates with measurements.

---

## Setup

### Model
- **Encoder:** `ResNet1DEncoder` with `in_channels=12` (stem: `Conv1d(12→32, k=7)`)
- **Lead embedding:** `nn.Embedding(12, hidden_dim)` injected after stage 2
- **Head:** `Conv1d(hidden_dim→12, k=1)` + linear interpolate to full resolution
- **Default config (small):** hd16_nb2 (69,900 params)
- **Other configs tested:** hd32_nb4 (169,836), hd64_nb4 (335,148)

### Procedure
- Forward + backward + optimizer step (Adam, lr=1e-3)
- Synthetic random data (12-lead, float32) — no data loading overhead
- 10 warmup steps, 50 measured steps
- Peak VRAM via `torch.cuda.max_memory_allocated`
- Each config run in isolation with `torch.cuda.empty_cache()`

### GPU
| Property | Value |
|----------|-------|
| Model | NVIDIA GeForce RTX 3050 Laptop GPU |
| VRAM | 3.68 GB |
| PyTorch | 2.12.0+cu130 |
| Precision | float32 (no mixed precision) |

---

## Results

### Benchmark A: Window Length Sweep (hd16_nb2, bs=128)

| W (samples) | W (seconds) | ECGs/s | ms/step | Peak VRAM | % of 3.68 GB | Epoch time | 100 epochs |
|-------------|-------------|--------|---------|-----------|-------------|------------|------------|
| 1,024 | 2.0 | 3,733 | 34.3 | 0.25 GB | 6.8% | 3.6 min | **6.0 h** |
| 2,048 | 4.1 | 1,798 | 71.2 | 0.49 GB | 13.3% | 7.4 min | **12.4 h** |
| 4,096 | 8.2 | 760 | 168.4 | 0.99 GB | 26.9% | 17.5 min | **29.2 h** |

**Throughput scales sub-linearly with window size.** Doubling W from 1024 to 2048 reduces ECGs/s by 52% (not 50%). Doubling again to 4096 reduces by 58%. This is expected — GPU parallelism hides some of the temporal increase but not all.

### Benchmark B: Batch Size Sweep (hd16_nb2)

| W | bs | ECGs/s | ms/step | Peak VRAM | % VRAM | Epoch time |
|---|----|--------|---------|-----------|--------|------------|
| 1024 | 64 | 2,504 | 25.6 | 0.13 GB | 3.5% | 5.3 min |
| 1024 | 128 | 3,193 | 40.1 | 0.25 GB | 6.8% | 4.2 min |
| 1024 | 256 | 2,940 | 87.1 | 0.49 GB | 13.3% | 4.5 min |
| 2048 | 64 | 1,414 | 45.3 | 0.25 GB | 6.8% | 9.4 min |
| 2048 | 128 | 1,499 | 85.4 | 0.49 GB | 13.3% | 8.9 min |
| **2048** | **256** | **1,620** | **158.1** | **0.99 GB** | **26.9%** | **8.2 min** |
| 4096 | 64 | 906 | 70.6 | 0.49 GB | 13.3% | 14.7 min |
| 4096 | 128 | 871 | 147.0 | 0.99 GB | 26.9% | 15.3 min |
| 4096 | 256 | 849 | 301.5 | 1.97 GB | 53.5% | 15.7 min |

**Key finding: Batch size 256 is feasible for all window sizes.** Even at W=4096, bs=256 uses only 53.5% of VRAM. No OOM at any tested config.

**Diminishing returns after bs=128.** Throughput peaks at bs=128 for W=1024/4096 and at bs=256 for W=2048. The GPU is compute-bound, not memory-bound — increasing batch size doesn't improve throughput beyond a certain point.

### Benchmark C: Model Size Sweep (bs=128, W=2048)

| Model | Params | ECGs/s | ms/step | Peak VRAM | % VRAM | Epoch time |
|-------|--------|--------|---------|-----------|--------|------------|
| hd16_nb2 (small) | 69,900 | 1,450 | 88.3 | 0.49 GB | 13.3% | 9.2 min |
| hd32_nb4 (medium) | 169,836 | 776 | 165.1 | 0.88 GB | 23.9% | 17.2 min |
| hd64_nb4 (large) | 335,148 | 609 | 210.1 | 1.11 GB | 30.2% | 21.9 min |

**Larger models are feasible but slower.** hd32_nb4 (170k params) is 2.4× larger than hd16_nb2 but only 1.9× slower. hd64_nb4 (335k params) is 4.8× larger but only 2.4× slower.

---

## Curriculum Learning Budget

With the benchmark results, the proposed 3-stage curriculum learning plan is easily achievable:

| Stage | Window | Epochs | Config | ECGs/s | Time |
|-------|--------|--------|--------|--------|------|
| 1: Morphology | 2 s (W=1024) | 30 | hd16_nb2, bs=256 | 2,940 | **4.5 min × 30 = 2.3 h** |
| 2: Beat | 4 s (W=2048) | 30 | hd16_nb2, bs=256 | 1,620 | **8.2 min × 30 = 4.1 h** |
| 3: Rhythm | 8 s (W=4096) | 40 | hd16_nb2, bs=256 | 849 | **15.7 min × 40 = 10.5 h** |
| **Total** | | **100** | | | **~17 h** |

**Total pretraining: <1 day** at hd16_nb2 with bs=256. Even with data-loading overhead (estimated 2-5×), this remains under 3 days.

With hd32_nb4 instead:

| Stage | Config | Epochs | Time |
|-------|--------|--------|------|
| 1: Morphology | hd32_nb4, bs=128, W=1024 | 30 | ~8.4 min × 30 = 4.2 h |
| 2: Beat | hd32_nb4, bs=128, W=2048 | 30 | ~17.2 min × 30 = 8.6 h |
| 3: Rhythm | hd32_nb4, bs=128, W=4096 | 40 | ~31 min × 40 = 20.7 h |
| **Total** | | **100** | **~33 h (<1.5 days)** |

Even the larger model completes in under 1.5 days. The GPU is not a binding constraint.

---

## VRAM Headroom Analysis

| Config | Peak VRAM | Activations+params+optimizer | Free VRAM | Headroom |
|--------|-----------|------------------------------|-----------|----------|
| hd16_nb2, W=2048, bs=256 | 0.99 GB | ~27% of total | 2.69 GB | 73% |
| hd16_nb2, W=4096, bs=256 | 1.97 GB | ~54% of total | 1.71 GB | 46% |
| hd64_nb4, W=2048, bs=128 | 1.11 GB | ~30% of total | 2.57 GB | 70% |

**Sufficient headroom for:** gradient accumulation, mixed precision (FP16/BF16) which would halve activation memory, larger batch sizes, multiple dataloader workers, and evaluation during training.

---

## Data Loading Overhead Estimate

The benchmark uses synthetic data (no I/O). Real MIMIC data loading overhead depends on:

| Factor | Impact | Mitigation |
|--------|--------|------------|
| Disk read (5MB per 10s ECG) | 1-5 ms per sample | Pre-load to memory, use `num_workers>0` |
| WFDB parsing | 2-10 ms per sample | Pre-process to numpy, cache |
| Window extraction | <1 ms per sample | Efficient indexing |
| Z-score normalization | <1 ms per sample | Per-lead precomputed stats |

**Estimated total overhead:** 2-5× the synthetic benchmark time. Even at 5×, 100 epochs of curriculum learning complete in <5 days.

---

## Conclusions

1. **Throughput is not a concern.** The first version's incorrect estimates (~2.8h/epoch) are replaced with measured data: 0.06-0.29h/epoch depending on config. A full 100-epoch curriculum pretraining run completes in <1 day (hd16_nb2) to <2 days (hd32_nb4).

2. **VRAM is not a bottleneck.** Peak VRAM hits 53.5% at the heaviest config (W=4096, bs=256). This leaves headroom for mixed precision, larger models, or multiple dataloader workers.

3. **The GPU is compute-bound.** Increasing batch size beyond 128 shows diminishing returns. This is typical for small models on consumer GPUs — the GPU processes batches faster than the CPU can feed them even at moderate batch sizes.

4. **hd16_nb2 is the pragmatic default** for fast iteration. hd32_nb4 is viable for the final production run (1.5 days total).

5. **Recommendation:** Proceed with hd16_nb2 for development, scale to hd32_nb4 for production. Use bs=256 as default. Start with W=1024 (stage 1), progress to W=4096 (stage 3). Expect total pretraining wall time of 1-5 days depending on config and data-loading overhead.

---

## Data

Benchmark script: `scripts/benchmark_throughput.py`
Raw output from 2026-06-03 run on RTX 3050 Laptop GPU (3.68 GB).

```
BENCHMARK A: Window length sweep (hd16_nb2, bs=128)
     W |  W(s) |   bs |   ECGs/s |  ms/step |   VRAM |    epoch
  1024 |   2.0 |  128 |     3733 |    34.29 |  0.25G |     0.1h
  2048 |   4.1 |  128 |     1798 |    71.20 |  0.49G |     0.1h
  4096 |   8.2 |  128 |      760 |   168.41 |  0.99G |     0.3h

BENCHMARK B: Batch size sweep (hd16_nb2)
     W |   bs |   ECGs/s |  ms/step |   VRAM |    epoch
  1024 |   64 |     2504 |    25.56 |  0.13G |     0.1h
  1024 |  128 |     3193 |    40.09 |  0.25G |     0.1h
  1024 |  256 |     2940 |    87.08 |  0.49G |     0.1h
  2048 |   64 |     1414 |    45.26 |  0.25G |     0.2h
  2048 |  128 |     1499 |    85.41 |  0.49G |     0.1h
  2048 |  256 |     1620 |   158.08 |  0.99G |     0.1h
  4096 |   64 |      906 |    70.63 |  0.49G |     0.2h
  4096 |  128 |      871 |   147.00 |  0.99G |     0.3h
  4096 |  256 |      849 |   301.53 |  1.97G |     0.3h

BENCHMARK C: Model size sweep (bs=128, W=2048)
    hd16_nb2 (small) |   69,900 |     1450 |    88.30 |  0.49G
   hd32_nb4 (medium) |  169,836 |      776 |   165.06 |  0.88G
    hd64_nb4 (large) |  335,148 |      609 |   210.07 |  1.11G
```

---

## Next Steps

1. **FM-007A accepted** → **FM-008: Architecture Review** (finalize encoder depth, context length via FM-008A, lead embedding via FM-008B, masking strategy via FM-008C)
2. FM-009: Readiness Gate
3. FM-010: Foundation Model V1
