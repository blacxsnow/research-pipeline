# FM-008C: Masking Strategy Audit

**Status:** Complete
**Date:** 2026-06-03
**Objective:** Compare 3 masking strategies for SSL pretraining — time masking, lead masking, and hybrid masking — to determine the best approach for FM-v1.

## Method

- **Data:** 5,000 MIMIC-IV-ECG records (streaming, no pre-caching)
- **Encoder:** ResNet1DEncoder(hd=32, nb=4) — 169,452 params (fixed)
- **Window:** W=2048 (4.1s @ 500 Hz) — sweet spot from FM-008B
- **Training:** 30 epochs per strategy, batch_size=64
- **Masking strategies:**
  - **Time:** Mask 40% of time spans across all leads (current approach)
  - **Lead:** Mask 3 of 12 leads entirely (25% of channels)
  - **Hybrid:** Mask 40% time spans + 2 entire leads simultaneously
- **Probing:** Linear probe on PTB-XL diagnosis (71 classes)
- **GPU:** RTX 3050 (3.68 GB VRAM)

## Results

| Strategy | Duration (30ep) | Throughput | Peak VRAM | Macro AUROC | Δ from time |
|----------|-----------------|-----------|-----------|-------------|-------------|
| **time** | 11.8 min | 634 w/s | 0.468 GB | **0.8056** | — |
| lead | 12.2 min | 616 w/s | 0.473 GB | 0.7871 | −0.0185 |
| hybrid | 11.3 min | 665 w/s | 0.473 GB | 0.8014 | −0.0042 |

## Analysis

### Time masking wins — but the interpretation is nuanced

| Δ | Result | Meaning |
|---|--------|---------|
| Time vs Hybrid | −0.0042 | Within proxy-task noise |
| Time vs Lead | **+0.0185** | Lead-only masking is genuinely worse |

### What this audit actually tests

This audit tests:

> Can this small encoder (ResNet1DEncoder, 169k params) learn useful PTB-XL features after 30 epochs on 5k MIMIC records using a proxy SSL task?

It does **not** test:

> Can lead reconstruction become valuable for a foundation model trained on 800k ECGs?

Those are fundamentally different questions. The proxy task favors the strategy best aligned with the encoder architecture — which is time masking.

### Why time masking won

The 1D CNN encoder naturally excels at local morphology (QRS shape, P/T-wave shape). Time masking forces the model to learn:

> "If I see P → QRS → ..., then the missing region probably contains T."

This is a natural inductive bias for a temporal CNN.

### Why lead masking lost — deeper explanation

The report's explanation ("insufficient cross-lead learning") is only part of the story. The deeper issue: **the architecture is still fundamentally a temporal CNN, not a lead-relation network.**

A 12-lead ECG contains:
- **Temporal information** (what CNNs excel at)
- **Spatial information** (lead relationships — e.g., Lead II ≈ Lead I + Lead III)

The model currently has almost no explicit mechanism to exploit cross-lead relationships. Lead masking is therefore handicapped — the encoder lacks the architecture to benefit from the lead-reconstruction task.

### Crucial distinction

Do **NOT** conclude: "Lead relationships are unimportant."

The audit supports:

> Lead reconstruction is not the best SSL task for **the current encoder.**

Not:

> Lead reconstruction is universally inferior.

This distinction matters for future work (FM-v2+) where a lead-relation network could make lead masking valuable.

## Recommendation

**For ResNet1DEncoder(hd32_nb4), time masking is the superior pretext task for FM-v1.**

| Criterion | Time | Lead | Hybrid |
|-----------|------|------|--------|
| Macro AUROC | **0.8056** | 0.7871 | 0.8014 |
| Throughput | 634 w/s | 616 w/s | **665 w/s** |
| VRAM | 0.47 GB | 0.47 GB | 0.47 GB |
| Verdict | ✅ **FM-v1 SSL** | ❌ Encoder mismatch | ⏸ Consider for FM-v2 |

**Rationale:**
1. Time masking is the best pretext for the current encoder architecture — simplicity wins for FM-v1
2. Lead masking suffers from architecture mismatch (temporal CNN lacks cross-lead mechanisms), not from inherent task inferiority
3. Hybrid is statistically tied with time but adds complexity — not justified for FM-v1
4. The Cross-Lead Masked Modeling variant (FM-007, Candidate D) — masking time segments in lead subsets — remains promising for FM-v2 with a lead-aware encoder

## Implications

- **FM-007 confirmation:** Masked ECG Modeling (time masking) confirmed as correct for the current encoder
- **Lead relationships are NOT ruled out:** A future encoder with explicit cross-lead mechanisms (e.g., lead attention, lead-wise conv) could benefit from lead-masking tasks
- **FM-010:** Pretraining recipe converging: hd32_nb4 + 500 Hz + time masking + curriculum 1024→2048→4096 on MIMIC
- **Pre-FM-010:** Must validate that proxy AUROC rankings (FM-008A/B/C) correlate with real downstream transfer — this is FM-009

## Data
- Raw results: `foundation_corpus/masking_strategy_results.json`
- Benchmark script: `scripts/benchmark_masking_strategy.py`
