# DECISIONS — Key Project Decisions

## 2026-06-02: ISP Integration — Rejected
- **Decision:** Do NOT integrate ISP directly into unified delineation training
- **Rationale:** 46.5% R-peak sign convention mismatch (abs vs signed) causes cross-dataset instability. Multi-seed CV=41.8%, 5-fold CV=64.5%. All pretraining directions worse than scratch. Frozen encoder yields 3-7x worse performance.
- **Evidence:** AUDIT-ISP-007A, ISP-008B, ISP-008C, ISP-008D, ISP-008E
- **Document:** `docs/AUDIT-ISP-METHODOLOGY.md`

## 2026-06-02: Multi-Task R-Peak Architecture
- **Decision:** Use 10-channel output (shared encoder) with separate r_peak_signed (ch 4) and r_peak_abs (ch 9) heads
- **Rationale:** Masked BCE loss handles dataset-specific heads naturally. No architectural change beyond head dimension. Index alignment preserved for non-r-peak landmarks.
- **Evidence:** LANDMARKS_MT defined in `delineation_dataset.py`, index alignment verified

## 2026-06-02: MAE Merging Strategy
- **Decision:** Merge r_peak_signed and r_peak_abs via weighted average (weighted by n_peaks)
- **Rationale:** Fair combined metric that accounts for unequal dataset sizes (LUDB+QTDB ≈ 888 peaks, ISP ≈ 720 peaks)
- **Implementation:** `train_delineation.py` evaluate function

## 2026-06-02: Dataset Identity via Record ID Prefix
- **Decision:** Use `rec.record_id` prefix to route R-peak convention: `isp_` → r_peak_abs, everything else → r_peak_signed
- **Rationale:** No changes to loaders needed. Prefixes already set by training script. Works for LUDB (`ludb_`), QTDB (no prefix), ISP (`isp_`), ISP signed (`isp_signed_`).
- **Implementation:** `delineation_dataset.py` _prepare_data remap logic

## 2026-06-02: External Evaluation Protocol
- **Decision:** Evaluate on MITDB/INCART using sensitivity, PPV, F1, localization MAE
- **Rationale:** These datasets have R-peak annotations but no delineation — ideal for testing R-peak generalization without delineation confounding

## 2026-06-03: FM-v1 Architecture — LOCKED
- **Decision:** Freeze these decisions for FM-v1. No further architecture exploration before full-scale pretraining.
- **Status:** LOCKED (FM-v1). Subject to revisit for FM-v2.

### Encoder: ResNet1DEncoder(hd32_nb4, 169k params)
- **Evidence:** FM-008A: hd16→hd32 = +0.0522 (3.5× larger than hd32→hd64 = +0.0149). hd32 is the pragmatic optimum.
- **Rationale:** Risk minimization. hd64 iterates 25% slower. FM-v1 is a lightweight representation learner (sub-megaparam). hd64 worth revisiting for FM-v2.

### Sampling Rate: 500 Hz
- **Evidence:** FM-003: 5 strategies evaluated. Tier 1 datasets already at 500 Hz (95% no-op at FM scale). 250 Hz loses 39% r_peak quality. 1000 Hz gains are coordinate precision, not accuracy.
- **Rationale:** Pragmatic optimum. Anti-aliasing via `scipy.signal.resample_poly`.

### SSL Objective: Masked ECG Modeling (primary)
- **Evidence:** FM-007: A (Masked Modeling) scored 9.5/10 as primary candidate. FM-008C confirmed viability (time masking = 0.8056 AUROC).
- **Rationale:** Reconstruction-based SSL is well-understood, VRAM-efficient, and compatible with curriculum learning.

### Masking Strategy: Temporal masking, 40%
- **Evidence:** FM-008C: time=0.8056 > hybrid=0.8014 > lead=0.7871. Lead-only masking clearly worse (−0.0185).
- **Rationale:** The temporal CNN lacks cross-lead mechanisms. Lead masking may become viable in a lead-aware architecture (FM-v2). Not ruled out, just not optimal for this encoder.

### Context Curriculum: W=1024 → 2048 → 4096
- **Evidence:** FM-008B: W=4096 best (0.8261, +0.0260 over W=512). Curriculum stages: Stage 1 (2s, morphology) → Stage 2 (4s, beat) → Stage 3 (8s, rhythm).
- **Rationale:** Each stage initializes from previous. Progressive transfer within pretraining.

### Foundation Corpus: MIMIC-IV-ECG (800k SSL)
- **Evidence:** FM-006: 92.3% of FM corpus. MIMIC is the primary pretraining corpus.
- **Rationale:** Corpus-centric paradigm. All decisions evaluated against "Does this improve the foundation corpus?"

### Evaluation Protocol
- **Primary benchmark:** PTB-XL linear probe (71-class diagnosis)
- **Secondary benchmark:** Chapman linear probe (rhythm classification)
- **External generalization:** MITDB/INCART (R-peak detection)
- **Evidence:** FM-009: Chapman 0.9611 vs random 0.5344 (gap=0.4268) confirms learning universal ECG properties, not dataset-specific statistics.
