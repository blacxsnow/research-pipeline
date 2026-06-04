# FM-007: Pretraining Strategy Review

**Status:** Complete (Accepted with Revisions)
**Date:** 2026-06-03
**Prerequisites:** FM-006 (Foundation Corpus Builder — Accepted)
**Next:** FM-008 (Architecture Review), FM-007A (Throughput Benchmark)

---

## Objective

Evaluate self-supervised learning (SSL) strategies for ECG representation learning under the project's hard constraints: **4 GB VRAM** (RTX 3050), **no Transformer** in v1, and **MIMIC-only pretraining** (800k unlabeled ECGs). Narrow from the broad SSL landscape to 1-2 candidates that can realistically be implemented and trained on a single consumer GPU.

---

## Constraint Check

| Resource | Value | Implication |
|----------|-------|-------------|
| GPU VRAM | **3.68 GB** (RTX 3050 Laptop) | Must fit model + activations + optimizer state |
| Current peak VRAM (hd16_nb2, bs=64, W=256, 1-lead) | **32 MB** | Not representative of SSL workload |
| Dataset size | 800,035 ECGs (MIMIC) | Throughput is the binding constraint |
| Model params (hd16_nb2) | **67,193** | Tiny — model fits in L2 cache |

**Critical correction:** Current delineation training (1-lead, 256 samples, 32 MB) is not predictive of SSL throughput. SSL replaces this with **12 leads × 2,048–4,096 samples** = 96–192× more input data. The epoch-time estimates in the first version of this report were naive. See FM-007A.

---

## Epoch-Time Correction

### What the first version reported (wrong):

```
800,035 ECGs, bs=256, epoch ≈ 2.8h, 100 epochs ≈ 12 days
```

### Why this is wrong:

The estimate was extrapolated from delineation training (1 lead, 256 samples) without accounting for:

| Factor | Delineation | SSL (proposed) | Multiplier |
|--------|-------------|----------------|------------|
| Input channels | 1 | 12 | **12×** |
| Window length | 256 samples | 2,048–4,096 samples | **8–16×** |
| Data per sample | 256 floats | 24,576–49,152 floats | **96–192×** |

A naive linear extrapolation suggests 270–540 hours per epoch, which is absurd — throughput is not purely linear (GPU parallelism hides some of the increase) — but the first estimate was clearly unreliable.

### Resolution: FM-007A Throughput Benchmark

Add a required benchmark before FM-008 architecture lock-in:

| Config | Input size (B=128) | ECGs/sec | Windows/sec | GPU util | VRAM util |
|--------|-------------------|----------|-------------|----------|-----------|
| W=1,024 (2 s) | (128, 12, 1024) | TBD | TBD | TBD | TBD |
| W=2,048 (4 s) | (128, 12, 2048) | TBD | TBD | TBD | TBD |
| W=4,096 (8 s) | (128, 12, 4096) | TBD | TBD | TBD | TBD |

**Goal:** Determine whether 100-epoch pretraining is feasible within a reasonable wall-clock budget (e.g., <14 days), or whether scaling strategies (gradient accumulation, mixed precision, smaller batch size) are needed.

---

## Candidates Excluded (Confirmed)

### SimCLR / BYOL / MoCo (Contrastive)

**Excluded.** Strong agreement with the rationale:

1. **Small GPU:** Contrastive methods benefit from large batch sizes and large negative pools, neither of which can be efficiently scaled on 4 GB VRAM.
2. **ECG augmentations are risky:** Image augmentations (crop, rotate, color jitter) are semantically safe because they don't alter the object class. ECG augmentations (time warp, amplitude scaling, baseline shift) can alter diagnostic information. Masked reconstruction avoids this problem entirely because the masking pattern defines the task — no augmentation tuning is needed.
3. **BYOL** avoids negative pairs but is sensitive to batch normalization statistics and momentum scheduler tuning.

### CPC / TS-TCC (Temporal Contrastive)

**Excluded.** Multi-scale temporal prediction adds architectural complexity. Less proven for ECG than masked modeling.

### VICReg / Barlow Twins (Redundancy Reduction)

**Excluded.** Interesting but unproven for ECG. Variance-invariance-covariance regularization requires careful tuning on physiologic signals.

### Supervised Pretraining (PTB-XL Diagnosis Pretext)

**Excluded.** Using PTB-XL's diagnosis labels for pretraining would contaminate the benchmark and violate the corpus design (annotation regimes must stay separate per FM-005).

---

## Candidate Evaluation

### Candidate A: Masked ECG Modeling (Primary Objective)

**Concept:** Mask random time segments in the input waveform and train the encoder to reconstruct the missing signal.

#### How it works:
1. Sample a 12-lead window (length TBD per FM-008A)
2. Mask random contiguous time spans across all leads (e.g., mask 40% of each lead independently)
3. Encoder processes the corrupted signal
4. Lightweight reconstruction head predicts the original signal for masked positions
5. Loss computed only on masked regions (MAE)

#### Architectural changes needed:

| Component | Current | SSL-required |
|-----------|---------|-------------|
| Input channels | 1 (single lead) | **12** (all leads) |
| Window length | 256 samples (~1 s) | **1,024–4,096 samples** (TBD) |
| Encoder stem | `Conv1d(1, 32, k=7)` | `Conv1d(12, 32, k=7)` |
| Encoder output | (B, hd, W//8) | (B, hd, W//8) — same pattern |
| Head | `Conv1d(hd, 9)` landmark probs | Reconstruction head: `Conv1d(hd, 12, k=1)` + upsample |
| Loss | Masked BCE (landmarks) | **MAE on masked signal only** |
| Lead identity | None | `nn.Embedding(12, hidden_dim)` after stem |

#### Learning signal quality:
- **Dense supervisory signal:** Every masked position provides a reconstruction target
- **Morphology-aware:** Forces encoder to learn P-QRS-T shape, not just rhythm
- **Clinically meaningful:** Models that can inpaint ECG segments have learned useful cardiology
- **Scales naturally:** Longer windows, higher mask ratios, more complex masking patterns all increase difficulty
- **No augmentation tuning:** Masking is the augmentation

#### Curriculum learning potential:
Masked reconstruction is the ideal candidate for curriculum learning (see below). Short windows teach local morphology; longer windows teach beat-to-beat relationships and rhythm.

---

### Candidate D: Cross-Lead Masked Modeling (New — Replaces B as Secondary)

**Concept:** Mask time segments across a **subset of leads** (e.g., mask 300 ms in V1,V2,V3), keep all other leads visible. The encoder must reconstruct the missing region by combining morphology cues from the unmasked portion of those leads **and** cross-lead cues from the fully visible leads.

#### How it differs from pure Lead Reconstruction (old Candidate B):

| Aspect | Lead Reconstruction (old B) | Cross-Lead Masked (new D) |
|--------|---------------------------|--------------------------|
| Masking | Entire lead(s) zeroed out | Time segment in subset of leads |
| Visible info | Other leads only | Same leads (unmasked time) + other leads |
| What's learned | Lead redundancy | Temporal morphology + cross-lead relationships |
| Shortcut risk | HIGH (algebraic lead relationships) | LOW (must predict morphology, not just algebraic combination) |
| Difficulty | Low-Medium | Medium-High |

#### Why this is stronger than Lead Reconstruction:
- Lead III = Lead II − Lead I (approximately). Entire-lead masking can be solved with shallow linear algebra, not deep ECG understanding.
- Cross-lead masking forces the model to learn **both** what a normal P-QRS-T looks like in a given lead **and** how that lead relates to others.
- Example: masking 200 ms in V1 forces the model to know V1's typical R/S morphology (temporal) and how V1 relates to V2 (cross-lead).

#### Architectural requirements:
Identical to Candidate A — same encoder, same stem, same lead embeddings after stem. The only difference is the masking pattern.

#### Recommended default:
Mask 200-400 ms contiguous spans in 3-4 randomly selected leads. Mask ratio ~30% of total signal.

---

### Candidate B: Lead Reconstruction (Auxiliary Task — Demoted)

**Status:** Auxiliary, not co-primary. Useful as an additional evaluation metric but not a standalone pretraining objective.

**Reason for demotion:**
- Lead redundancy is enormous. Lead III ≈ Lead II − Lead I. Many leads can be reconstructed with shallow algebraic relationships.
- Good reconstruction does not imply good representation.
- Pure lead reconstruction risks the encoder learning lead algebra instead of ECG morphology.

**Remaining value:**
- Useful as a **probing metric** during pretraining (does the model understand lead relationships?)
- Can be added as an **auxiliary loss** term (weight <0.1) during masked modeling
- Clinically interpretable: lead reconstruction error maps to known electrophysiology

---

### Candidate C: Hybrid (Time + Lead Masking)

**Status:** Deferred to FM-010. The cross-lead masking (Candidate D) captures most of the hybrid's benefit without the complexity of two separate masking strategies.

---

## Curriculum Learning (New Section — Coordinator Suggestion)

This was a major omission from the first version. With 800k ECGs and no labels, curriculum learning is highly attractive:

### Stage 1: Local Morphology
- **Window:** 2 seconds (1,024 samples at 500 Hz)
- **Mask ratio:** 30%
- **Mask span:** 100-200 ms (single beat segments)
- **What the model learns:** P-wave shape, QRS morphology, T-wave morphology within individual leads

### Stage 2: Beat Relationships
- **Window:** 4 seconds (2,048 samples)
- **Mask ratio:** 35%
- **Mask span:** 200-400 ms (multi-beat segments)
- **What the model learns:** RR intervals, beat-to-beat variation, short-term rhythm

### Stage 3: Rhythm Structure
- **Window:** 8 seconds (4,096 samples)
- **Mask ratio:** 40%
- **Mask span:** 400-800 ms (extended segments)
- **What the model learns:** Rhythm patterns, baseline wander, longer-range dependencies

**Benefits:**
- Progressively increases difficulty without spiking compute at any single stage
- Each stage initializes from the previous one (transfer learning within the pretraining run)
- If compute is tight, stage 1 alone (2-second windows) still produces a useful encoder — stage 2 and 3 are refinements

---

## Lead Embedding Design (Revised)

**First version proposed (REJECTED):**
```python
nn.Embedding(12, W)  # size scales with window length
```

**Problem:** `nn.Embedding(12, W)` learns `lead_identity × position` which conflates two separate concepts. 12 × 4,096 = 49,152 parameters just for lead identity, and the embedding is tied to a specific window length.

**Revised design (ACCEPTED):**
```python
nn.Embedding(12, hidden_dim)  # size = 12 × hidden_dim (e.g., 192 for hd16)
```

Injected **after the stem**, not before:
```python
x = stem(signal)               # (B, hidden_dim, W//8)
lead_ids = lead_embedding()     # (B, 12, hidden_dim) — broadcast or index
lead_mask = is_lead_visible()   # (B, 12, 1) — boolean
x = x + (lead_ids * lead_mask)  # masked leads don't contribute
```

**Benefits:**
- Window-length independent: same embedding works for any W
- After stem: operates on learned features, not raw signal
- `hidden_dim` is tiny (16-64), so total params = 12×16 = 192 (negligible)
- Lead mask naturally handles the lead-dropout used in Cross-Lead Masked Modeling

---

## Context Length Considerations

The first report assumed 4-second windows without justification. ECG context length has direct implications for what the encoder can learn:

| Window | Beats (~72 bpm) | Can learn | Cannot learn |
|--------|-----------------|-----------|-------------|
| **1 second** | 1-2 | QRS morphology, local P-wave | Rhythm, heart rate variability, T-wave alternans |
| **2 seconds** | 2-3 | Beat morphology, basic rhythm | Long-range rhythm (atrial fibrillation), respiratory sinus arrhythmia |
| **4 seconds** | 3-6 | Multi-beat morphology, short rhythm | Sustained arrhythmia patterns, HRV |
| **8 seconds** | 6-12 | Full rhythm context, HRV | Very long dependencies (>10 s) |
| **10 seconds** (full ECG) | 8-15 | Full diagnostic context | — |

**Recommendation:** Do not assume 4 seconds. Add an FM-008A Context-Length Audit comparing 1s, 2s, 4s, and 8s on:
1. **Throughput** (ECGs/sec for each length)
2. **Downstream transfer** (linear probe on PTB-XL diagnosis after fixed training budget)
3. **Memory usage** (peak VRAM for each length)

---

## Recommendation (Revised)

### Primary: Candidate A — Masked ECG Modeling

Unchanged from the first version. This is the right primary objective.

### Secondary: Candidate D — Cross-Lead Masked Modeling (Replaces B)

Stronger than pure lead reconstruction. Same architecture as A. Implement as a masking config option.

### Auxiliary: Lead Reconstruction (Candidate B, demoted)

Useful as a probing metric, not a standalone pretraining objective.

### Curriculum: Stage 1 (2s) → Stage 2 (4s) → Stage 3 (8s)

Stage 1 should be the default starting point. Stages 2 and 3 are refinements if compute allows.

---

## Revised Implementation Plan

### Pre-Phase: FM-007A Throughput Benchmark (Required)

Before any architecture decisions are locked:

```
Measure ECGs/sec for:
  model = hd16_nb2 (12-lead stem)
  batch_size = 128
  W = 1024, 2048, 4096
  mask_ratio = 0.0 (forward-only benchmark)

Output:
  - ecgs_per_second per config
  - wall_clock_per_epoch (estimated for 800k ECGs)
  - peak_VRAM per config
```

This determines feasibility of the full training plan.

### Phase 1: Multi-Lead Encoder

| Step | Description | Effort |
|------|-------------|--------|
| 1a | Modify `ResNet1DEncoder` stem: `Conv1d(1→32)` → `Conv1d(12→32)` | 1 file, ~1 line |
| 1b | Add `LeadEmbedding` module: `nn.Embedding(12, hidden_dim)` after stem | ~15 lines |
| 1c | Add configurable `in_channels` parameter to encoder | 1 parameter |
| 1d | Verify forward pass with 12-lead input | Test script |

### Phase 2: Masking Strategy

| Step | Description | Effort |
|------|-------------|--------|
| 2a | Implement `MaskedECGDataset` — 12-lead windows from MIMIC | ~100 lines |
| 2b | Time mask: random spans, configurable ratio and length | ~30 lines |
| 2c | Cross-lead mask: time spans in random lead subset | ~30 lines |
| 2d | Return (corrupted_signal, mask_indicator, original_signal) | — |

### Phase 3: Curriculum Pretraining

| Step | Description | Effort |
|------|-------------|--------|
| 3a | Stage 1: 2-second windows, 30% mask, 100-200 ms spans | Config |
| 3b | Stage 2: 4-second windows, init from stage 1, 35% mask | Config |
| 3c | Stage 3: 8-second windows, init from stage 2, 40% mask | Config |
| 3d | Checkpoint per stage | Existing mechanism |

### Phase 4: Evaluation

| Step | Description | Effort |
|------|-------------|--------|
| 4a | Linear probe: freeze encoder, train head on PTB-XL diagnosis | Adapt existing `--freeze-encoder` |
| 4b | Fine-tune: init from pretrained, fine-tune on PTB-XL diagnosis | `--init-from` already exists |
| 4c | Delineation transfer: init delineation head, fine-tune on LUDB+QTDB | Use existing pipeline |
| 4d | Compare: SSL-pretrained vs scratch on all benchmarks | Report metrics |

---

## VRAM Estimate (Revised, Acknowledged Uncertain)

The first version's VRAM estimates (650 MB at bs=256, W=4096) are rough and should be validated in FM-007A. The 80% safety margin claim is premature. Actual VRAM depends on:
- Gradient checkpointing (not currently used — could trade compute for memory)
- Mixed precision (not currently used — could halve activation memory)
- PyTorch's CUDA allocator fragmentation (can add 20-30% overhead)

---

## Required Pre-FM-010 Decisions

Before a single pretraining run starts, FM-008 must answer:

| Decision | Audit | Question |
|----------|-------|----------|
| Throughput | **FM-007A** | What is the actual ECGs/sec for W=1024/2048/4096? Can 100 epochs complete in <14 days? |
| Context length | **FM-008A** | What window length maximizes downstream transfer per compute budget? |
| Lead embedding | **FM-008B** | Review and finalize the `nn.Embedding(12, hidden_dim)` after-stem design |
| Masking strategy | **FM-008C** | What mask ratio, span length, and pattern (contiguous vs random) works best? |

---

## Updated Decision Table

| Candidate | Status | Role | Rationale |
|-----------|--------|------|-----------|
| **A: Masked ECG Modeling** | **Accept** | Primary objective | Highest signal density, proven in adjacent domains, no augmentation tuning |
| **D: Cross-Lead Masked Modeling** | **Accept** | Secondary objective | Replaces B. Temporal masking across lead subset — stronger learning signal, less shortcut-prone |
| **B: Lead Reconstruction** | **Demoted** | Auxiliary/probing | Pure lead reconstruction risks shallow algebra learning. Useful as eval metric, not standalone |
| C: Hybrid (A+B) | Defer to FM-010 | Ablation | Cross-lead masking (D) captures most benefit |

---

## Next Steps

1. **FM-007A: Throughput Benchmark** — Measure actual ECGs/sec for W=1024/2048/4096 before locking architecture
2. **FM-008: Architecture Review** — Finalize encoder depth, context length, masking strategy
3. **FM-008A: Context-Length Audit** — Compare 1s/2s/4s/8s on throughput + downstream transfer
4. **FM-008B: Lead-Embedding Design Review** — Finalize after-stem embedding design
5. **FM-008C: Masking Strategy Review** — Mask ratio, span length, pattern
6. **FM-009: Readiness Gate**
7. **FM-010: Foundation Model V1** (curriculum pretraining on MIMIC, evaluate on all benchmarks)
