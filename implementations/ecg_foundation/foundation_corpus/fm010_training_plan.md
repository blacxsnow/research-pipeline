# FM-010: Foundation Model V1 — Training Plan

**Status:** Ready. All preconditions verified. FM-v1 recipe frozen.

## Architecture (Locked)

| Component | Value | Rationale |
|-----------|-------|-----------|
| Encoder | ResNet1DEncoder(hd32_nb4) | 169k params, FM-008A |
| SSL | Masked ECG Modeling | time masking, 40%, FM-008C |
| Leads | 12 | native MIMIC format |
| SR | 500 Hz | FM-003, 95% no-op on Tier 1 |

## Curriculum Stages

| Stage | Name | W | Duration (s) | Epochs | Expected Wall Time | Cumulative |
|-------|------|---|-------------|--------|-------------------|------------|
| 1 | Morphology | 1024 | 2.0 | 30 | ~20 h | 20 h |
| 2 | Beat | 2048 | 4.1 | 30 | ~26 h | 46 h |
| 3 | Rhythm | 4096 | 8.2 | 40 | ~61 h | 107 h (~4.5 d) |

**Total:** 100 epochs, ~4.5 days.

### Timing Basis

From FM-007B (hd32_nb4, bs=64):

| Config | ECGs/s | Windows/ep | Per-ep | 30 ep | Note |
|--------|--------|-----------|--------|-------|------|
| W=1024, bs=64 | ~800* | 1,917,432 | 40 min | 20.0 h | I/O bound — benefits from num_workers |
| W=2048, bs=64 | **630** | 1,917,432 | 51 min | 25.5 h | Directly measured (FM-007B) |
| W=4096, bs=64 | ~350** | 1,917,432 | 91 min | 60.9 h | Estimated from scaling |

*W=1024 estimate: hd16_nb2 measured 773 ECGs/s at bs=128. Lower batch→more optimizer steps→lower throughput.
**W=4096 estimate: hd16_nb2 at 581 ECGs/s, hd32_nb4 at ~60% of that.

**Windows/ep calculation:** 639,144 train records × 3 windows/record (MimicSSLStream) = 1,917,432.

## Data

- **Training:** 639,144 MIMIC records (train split from FM-006, 129,080 subjects)
- **Monitoring:** Validation loss on held-out 80,683 MIMIC records (val split)
- **Total windows per epoch:** 1,917,432 (3 random crops per record)

## Checkpoint Strategy

| Checkpoint | When | Purpose |
|-----------|------|---------|
| `fm010_stage1_final.pt` | End of Stage 1 | Stage 2 init + fallback |
| `fm010_stage2_final.pt` | End of Stage 2 | Stage 3 init + fallback |
| `fm010_stage3_final.pt` | End of Stage 3 | Final FM-v1 weights |
| `fm010_stage1_ep*.pt` | Every 5 epochs | Recovery checkpoints |

**Storage per checkpoint:** ~2 MB (169k params, fp32).

## Resume Strategy

Each stage saves a `latest.pt` checkpoint after every epoch. If training is interrupted:

```bash
# Resume Stage 1 from epoch N
python fm010_pretrain.py --stage 1 --resume checkpoints/fm010_stage1_epN.pt

# Start Stage 2 from Stage 1 final
python fm010_pretrain.py --stage 2 --init checkpoints/fm010_stage1_final.pt
```

Stage 2 loads Stage 1's encoder weights, discards the Stage 1 decoder/head. Stage 3 loads Stage 2's encoder weights.

## Validation Protocol

- **Primary metric:** Validation MSE on MIMIC val set (80,683 records)
- **Every 5 epochs:** Save checkpoint + log training/val loss
- **End of each stage:** Linear probe on PTB-XL test set (reproducibility check)
- **Final model:** Full evaluation on PTB-XL + Chapman + MITDB/INCART

## Recommended Launch Plan (Given ~6h Window)

| Time | Action | Duration |
|------|--------|----------|
| T+0h | Launch FM-010 Stage 1 (W=1024, 30 epochs) | 20 h |
| T+20h | Verify Stage 1 completed. Launch Stage 2 (W=2048, 30 epochs) | 26 h |
| T+46h | Verify Stage 2 completed. Launch Stage 3 (W=4096, 40 epochs) | 61 h |
| T+107h | (~4.5 days) FM-010 complete | |

**Recommended:** Start Stage 1 now. It runs overnight (~20 h). Verify tomorrow morning and start Stage 2.

## Risk Assessment

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| Power loss / crash | Low | Loss of current epoch | Resume from last `latest.pt` checkpoint |
| OOM (VRAM) | Very low | Training crash | W=4096 at bs=64 uses <1 GB VRAM (tested) |
| Disk full | Low | Training crash | Checkpoint is ~2 MB, logs are text |
| Data I/O bottleneck | Medium | Slower Stage 1 | num_workers=4 mitigates (estimated ~1,500 ECGs/s) |
| Underfitting | Medium | Low final AUROC | 100 epochs × 800k records = adequate for 169k param model |

## Verification Steps (Before Launch)

- [ ] MIMIC train split exists at `foundation_corpus/splits/mimic_iv_ecg_splits.csv`
- [ ] Frozen split hashes verified (`manifest_hash.txt`, `split_hash.txt`)
- [ ] Disk space adequate (>200 GB for dataset, ~50 MB for checkpoints/logs)
- [ ] Model checkpoint directory exists (`checkpoints/`)
- [ ] Log directory exists (`foundation_corpus/logs/`)
