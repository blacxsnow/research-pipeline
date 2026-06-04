# MODELS — Architecture Registry

## ResNet1DEncoder (`src/models/rpeak_detector.py`)
- **Purpose:** Feature extraction backbone
- **Architecture:** 3 ResNet stages, each with Conv1d → BatchNorm → ReLU → MaxPool1d(2)
- **Downsampling:** 8x (3 stages × 2x each)
- **Input:** (B, in_channels, T)
- **Output:** (B, hidden_dim, T//8)
- **Configurations used:** hd16 (16-dim), hd32 (32-dim), hd64 (64-dim)

## DelineationHead (`src/models/delineation_head.py`)
- **Purpose:** Per-landmark probability map generation
- **Architecture:** Conv1d(hidden_dim → n_landmarks, kernel_size=1) → interpolate(to T) → sigmoid
- **Input:** (B, hidden_dim, T//8)
- **Output:** (B, n_landmarks, T)
- **n_landmarks:** 9 (standard) or 10 (multi-task)
- **Parameter count:** hidden_dim × n_landmarks + n_landmarks (bias)

## DelineationModel (`src/models/delineation_head.py`)
- **Purpose:** Full delineation pipeline
- **Architecture:** ResNet1DEncoder + DelineationHead
- **Parameter counts:**
  | Config | hd | n_blocks | Params |
  |--------|----|----------|--------|
  | hd16_nb2 | 16 | 2 | 67,210 |
  | hd32_nb4 | 32 | 4 | 166,889 |
  | hd64_nb4 | 64 | 4 | 620,105 |
- **Output:** (B, L, T) probability maps, L=9 or 10

## Training Configuration
- **Loss:** Masked per-channel BCE (with optional landmark weights)
- **Optimizer:** Adam (lr=1e-3)
- **Window size:** 256 samples
- **Target:** Gaussian maps (sigma=20ms, radius=60ms)
- **Batch size:** 64 (default)
- **Epochs:** 40 (early stop 10)

## Checkpoints

### R-Peak Detection Models
- `checkpoints/rpeak_mitdb_resnet.pt` — MITDB-trained
- `checkpoints/rpeak_ludb_resnet.pt` — LUDB-trained
- `checkpoints/rpeak_incart_resnet_hd32nb4.pt` — INCART-trained
- `checkpoints/rpeak_qtdb_resnet.pt` — QTDB-trained
- `checkpoints/rpeak_unified_resnet_random_offset.pt` — Unified L+Q

### Standard Delineation Models
- `checkpoints/delineation_ludb_ii.pt` — LUDB-only
- `checkpoints/delineation_qtdb_MLII.pt` — QTDB-only
- `checkpoints/delineation_isp_ii_hd32_nb4_isp_only.pt` — ISP-only (20.39ms)
- `checkpoints/delineation_unified_ii_hd16_nb2.pt` — L+Q unified
- `checkpoints/delineation_unified_isp_ii_hd16_nb2_balanced_unified_isp.pt` — L+Q+ISP (22.75ms)
- Various seed and CV checkpoints

### Multi-Task Delineation Models
- `checkpoints/delineation_unified_isp_ii_hd16_nb2_mt_hd16_nb2_seed42.pt` — **Best MT (18.18ms merged r_peak)**
- `checkpoints/delineation_unified_isp_ii_hd16_nb2_mt_smoke_seed42.pt` — MT smoke test

### Key Performance
| Model | Train Data | Avg MAE | R-Peak | Notes |
|-------|-----------|---------|--------|-------|
| hd32_nb4 | ISP only | 20.39ms | — | Within-domain best |
| hd16_nb2 | L+Q+ISP | 22.75ms | ~20ms | Best unified BUT seed-sensitive (CV=41.8%) |
| hd16_nb2 MT | unified_isp MT | 34.25ms | 18.18ms merged | Multi-task, r_peak_signed=22.50, r_peak_abs=12.86 |
