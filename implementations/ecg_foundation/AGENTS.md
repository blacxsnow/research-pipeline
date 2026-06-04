# AGENTS.md — Multi-ECG Project Context

> **Memory System Available:** See `project_memory/` for detailed project state, audit status, decisions, datasets, models, and changelog.
> Always read `CRITICAL_RULES.md`, `ENVIRONMENT.md`, `PROJECT_STATE.md`, and `AUDIT_STATUS.md` at start of every task.
> **Single source of truth for datasets:** `metadata/dataset_registry.yaml`

## Goal
Build a reproducible ECG foundation-model research platform with self-supervised pretraining, transfer learning, delineation, beat detection, rhythm/diagnosis classification, and future multimodal integration. Training Data Quality > Training Data Quantity. No foundation-model training begins until dataset inventory, governance, auditing, and unified abstractions are complete.

## Constraints & Preferences
- Do NOT modify ISP loader
- Keep existing behavior as default; add new modes
- Memory system (project_memory/) is agent operational memory, separate from research artifacts (audits/, reports/)
- Do NOT implement ECGSample yet — design only
- Do NOT mix PTB-XL + Chapman for training (diagnosis/rhythm ontology conflicts — evaluate independently)
- MIMIC-IV-ECG: unlabeled foundation SSL only, no diagnosis labels, fully downloaded (800k .hea files, 96G, 1.6M files)
- Always use /home/raptor/.miniconda/envs/medresearch/bin/python
- Tests: `PYTHONPATH=/path/to/proj /home/raptor/.miniconda/envs/medresearch/bin/python -m pytest tests/ -v` (259 pass)
- MIMIC requires subject-level splitting (~5 ECGs/subject, bin-stratified 80/10/10 — highest-risk leakage source)
- 4 GB VRAM (RTX 3050 Laptop, 3.68 GB usable). GPU is compute-bound, not memory-bound.
- No Transformer in v1. Exclude SimCLR/BYOL/MoCo for v1 (augmentation sensitivity, batch-size requirements)
- System RAM: 9.71 GB total, leave 2 GB headroom. Combined PTB-XL (~5.2 GB) + Chapman (~10.8 GB) exceed RAM — disk-based lazy loading used for both.
- **Telegram Notifier available:** `notify-cli` (CLI) or `from telegram_notifier import notify` (Python) for critical notifications. Config: `~/.config/telegram-notifier/config.yaml`
- MIMIC lacks rhythm/diagnosis labels — PTB-XL used for morphology audit (Tier 3) instead.

## Progress
### Done
- **ISP investigation** (ISP-007A–008E): 46.5% abs≠signed, CV=41.8/64.5% FAIL, all 6 pretrain dirs worse than scratch. ISP → excluded_fm_v1.
- **Multi-task R-peak**: 10-channel output, 3 seeds, external eval. CV 41.8%→18.5%. Unified L+Q best (MITDB F1=0.9808).
- **FM-MS program launch**: 6 top-level dirs, AUDIT_INDEX.md catalogs 34 historical reports
- **FM-001** (accepted 9.5/10) through FM-001C: Dataset census, registry, patient leakage audit, bin-stratified 80/10/10 MIMIC split
- **FM-002** (design only): ECGSample spec with provenance/metadata split
- **FM-003** (accepted): 500 Hz canonical, `scipy.signal.resample_poly`. 250 Hz loses 39% r_peak quality
- **FM-004** (accepted): 11 dataset manifests with tree hash integrity
- **FM-005** (accepted): 5 critical annotation conflicts, three supervision regimes formalized, ISP → excluded_fm_v1
- **FM-006** (accepted 10/10): Foundation Corpus Builder — 225,373 subjects, 866,986 ECGs, frozen split hashes, corpus-centric paradigm
- **FM-007** (accepted with revisions): SSL candidates, curriculum learning, lead embedding strategy
- **FM-007A** (complete): Synthetic throughput — GPU compute-bound confirmed
- **FM-007B** (complete): Real MIMIC throughput — curriculum ~30h at hd16_nb2
- **FM-008A** (complete): Capacity scaling — hd32 chosen as working decision (+0.0522 over hd16)
- **FM-008B** (complete): Context length — W=4096 best (0.8261), curriculum 1024→2048→4096 confirmed
- **FM-008C** (complete): Masking strategy — time masking wins (0.8056), lead masking viable for FM-v2 lead-aware architecture
- **FM-009: Readiness Gate (Complete)**: 2/3 pass criteria met. PTB-XL LP=0.8202 (≥0.795 pass). Chapman LP gap=0.4268 (≥0.01 pass) — encoder learns universal ECG properties, not MIMIC memorization. Three technical fixes: Chapman loader rewritten (CSV→WFDB), NaN signal filtering (2 records), label/signal ordering fix.
- **FM-v1 frozen decisions**: Encoder=hd32_nb4 | SR=500 Hz | SSL=Masked ECG Modeling (time masking 40%) | Curriculum=1024→2048→4096 | Corpus=MIMIC-IV-ECG | Evaluation=PTB-XL LP + Chapman LP + MITDB/INCART.
- **FM-010 Stage 1 (Complete)**: W=1024, 30 epochs, bs=256, workers=4. 6.0h wall time. Loss: 0.282→0.248. GPU 99% util, 1.24 GB VRAM.
- **FM-010 Stage 2 (Complete)**: W=2048, 30 epochs, bs=128, workers=2. 6.1h wall time. Loss: 0.240→0.236 (−1.6%). Confirms FM-008B finding that W=2048 adds marginal benefit over W=1024.
- **FM-010A Visual Sanity Check (Complete)**: 16 examples, 4 heatmaps, loss curves. All 4 checks PASS — masked MSE=0.677, masked corr=0.458, unmasked MSE=0.469, unmasked corr=0.745. Outputs at `foundation_corpus/visual_sanity/`.
- **FM-010A-Extended Validation Suite (Complete)**: 6-tier pre-Stage-3 validation — Tier 1 (n=1000 reconstruction audit), Tier 2 (component error by QRS/T/P/baseline), Tier 3 (rare morphology embedding comparison), Tier 4 (PTB-XL + Chapman UMAP), Tier 5 (nearest-neighbor retrieval), Tier 6 (linear probe dry run with Stage 2 checkpoint). Script at `scripts/fm010a_extended.py`. All tiers passed. PTB-XL LP=0.8345 (+0.014 vs FM-009), Chapman LP=0.8884 (+0.354 vs random).
- **docs/ reorganization (Complete)**: `docs/` organized into `docs/{common, early, fm, images, mitdb/}`. FM audits in `fm/`, pre-FM in `early/`, reference docs in `common/`, images in `images/`.
- **PTB-XL/Chapman lazy loading (Complete)**: Refactored from in-memory dicts to on-disk signal loading to avoid OOM (combined ~16 GB exceeds 9.7 GB RAM).

### In Progress
- **FM-010 Stage 3 (Pending)**: W=4096, 40 epochs, bs=128, ~45 h estimated. Cleared by FM-010A-Extended.

## Key Decisions
- **MIMIC-centric project**: MIMIC = 92.3% of FM pretraining (800,035 / 866,986). All decisions optimize for MIMIC → Chapman → PTB-XL.
- **Three supervision regimes**: (A) SSL — MIMIC only; (B) Structured Supervised — PTB-XL (diagnosis) + Chapman (rhythm) — NEVER mix for training; (C) Morphology Benchmark — LUDB+QTDB+MITDB+INCART — can train together with multi-task routing.
- **ISP status**: excluded_fm_v1 (not archived).
- **SSL for v1**: Masked ECG Modeling (primary) + Cross-Lead Masked Modeling (secondary). No contrastive methods. No transformers.
- **Lead embedding**: `nn.Embedding(12, hidden_dim)` injected after stem, NOT `nn.Embedding(12, W)`.
- **Curriculum learning**: Stage 1 (2s, morphology) → Stage 2 (4s, beat) → Stage 3 (8s, rhythm). Each stage initializes from previous.
- **hd32 (169k params) is working decision for v1**: Risk minimization (25% faster than hd64). Revisit for FM-v2.
- **Lead relationships NOT ruled out**: Temporal CNN lacks cross-lead mechanisms. Lead masking viable for FM-v2 lead-aware architecture.
- **Project phase changed**: Exploratory research → Foundation-model engineering.
- **FM-010A passes**: Stage 3 clear to proceed. Model learns usable ECG representations (masked MSE~0.68, unmasked corr~0.75).
- **PTB-XL + Chapman loading refactored to disk-based**: In-memory signals dicts would exceed 9.7 GB RAM. `load_ptbxl_meta()` and `load_chapman_meta()` return metadata only; `batch_features()` loads signals on-the-fly.
- **docs/ reorganized**: FM audits → `docs/fm/`, pre-FM → `docs/early/`, reference → `docs/common/`, images → `docs/images/`. `mitdb/` and `.stfolder/` untouched.

## Next Steps
1. **FM-010 Stage 3 (W=4096, 40 epochs, ~45 h)** — launch with `--stage 3 --init checkpoints/fm010_stage2_final.pt`
2. **Post-FM-010 evaluation**: Linear probe on PTB-XL + Chapman for each stage milestone to measure where representation quality emerges.

## Critical Context
- 259 tests pass. Best delineation: `delineation_unified_ii_hd16_nb2.pt`
- FM corpus: 866,986 ECGs, 225,373 patient-safe subjects. MIMIC=800k (92.3%), PTB-XL=21,799, Chapman=45,152.
- Frozen split hashes at `foundation_corpus/frozen_splits/`
- Encoder: ResNet1DEncoder(in_channels=12), 8× temporal downsampling. hd32_nb4=169,836 params.
- VRAM: peak 1.97 GB at W=4096, bs=128 (53.5% of 3.68 GB).
- FM-010 Stage 2 final: 0.2365 train loss, 0.234 best val loss. Masked per-element MSE=0.68, masked corr=0.46.
- FM-010A-Extended (Stage 2): PTB-XL LP=0.8345 (+0.014 vs FM-009 proxy), Chapman LP=0.8884 (+0.354 vs random). All 6 tiers PASS.
- Optimal training config: W=1024/bs=256/workers=4 → 99% GPU. W=2048/bs=128/workers=2 → 97% GPU. W=4096 → bs=128 recommended (~68 min/epoch).
- LANDMARKS (9): p_onset, p_peak, p_offset, qrs_onset, r_peak, qrs_offset, t_onset, t_peak, t_offset
- LANDMARKS_MT (10): + r_peak_signed + r_peak_abs
- FM-009 reference: PTB-XL LP=0.8202, Chapman LP gap=0.4268 vs random

## Relevant Files
- `project_memory/`: 9 files — operational memory, frozen decisions, project state
- `foundation_corpus/milestones/FM-010-S1-morphology_encoder.pt`: Stage 1 archived checkpoint
- `foundation_corpus/visual_sanity/`: FM-010A basic sanity outputs (metrics.json, reconstructions.png, error_heatmaps.png, loss_curves.png)
- `foundation_corpus/visual_sanity/extended/`: FM-010A-Extended 6-tier outputs (summary.json, tier{1-6}/)
- `foundation_corpus/logs/fm010_stage2_run.log`: Stage 2 training log (best val=0.2352)
- `foundation_corpus/splits/`: MIMIC, PTB-XL, Chapman split CSVs
- `docs/fm/`: FM audit reports FM-001 through FM-010A-Extended
- `docs/early/`: Pre-FM audits (ISP, delineation, beat, train, etc.)
- `docs/common/`: Reference docs (architecture, data model, policies, etc.)
- `scripts/fm010a_visual_sanity.py`: Quick visual check (16 ex)
- `scripts/fm010a_extended.py`: 6-tier pre-Stage-3 validation suite
- `scripts/fm010_pretrain.py`: FM-010 curriculum pretraining with `--stage`, `--resume`, `--init` flags
- `checkpoints/fm010_stage2_final.pt`: Stage 2 final weights (Stage 3 init)
- `checkpoints/fm010_stage2_best.pt`: Stage 2 best validation checkpoint
- `foundation_corpus/visual_sanity/extended/`: Extended validation outputs (run 2026-06-04)
- `src/models/rpeak_detector.py`: ResNet1DEncoder, ResBlock1D, CNNEncoder
- `database/`: All datasets (ludb, qtdb, mitdb, incartdb, ptb, ptbxl, mimic-iv-ecg, chapman, etc.)
