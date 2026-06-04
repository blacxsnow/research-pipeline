# AUDIT_STATUS — Audit Registry

## ISP Integration Audits

| ID | Status | Key Finding | Artifact |
|----|--------|-------------|----------|
| ISP-001 | Complete | 475 records, 1000Hz, 12 leads, 16,706 annotations | `results/audit_isp_001.json` |
| ISP-002 | Complete | 475/475 loaded, 0 errors, 0 ordering violations | `results/audit_isp_002.json` |
| ISP-003 | Complete | 0 peak errors, 128 P-wave duration flags (>250ms) | `results/audit_isp_003.json` |
| ISP-004 | Complete | 8/9 landmarks common between ISP and LUDB/QTDB | — |
| ISP-005 | Complete | ISP-only hd32_nb4: 20.39ms avg MAE | `results/audit_isp_005.json` |
| ISP-006 | Complete | Cross-domain MAE 166-311ms (>> within-domain 20-53ms) | `results/audit_isp_006_transfer_matrix.json` |
| ISP-007 | Complete | 24.3% negative R-peak deflection, 26.6% biphasic T | `results/audit_isp_007.json` |
| ISP-007A | Complete | **46.5% abs≠signed**, 52ms median delta | `results/audit_isp_007a.json` |
| ISP-007B | Complete | Signed-peak fix degrades ISP (20.39→33.24ms) | — |
| ISP-007C | Complete | ISP_250 transfers WORSE than ISP_1000 (323ms vs 166ms) | `results/audit_isp_007c_transfer.json` |
| ISP-007D | Complete | ISP pretrain helps single-domain but not unified | — |
| ISP-008 | Complete | Balanced unified: 22.75ms avg, but seed-sensitive | `results/audit_train_delineation_003_balanced_unified_isp.json` |
| ISP-008A | Complete | Official split: ISP-only +7%, pretrain worse than scratch | `results/` (5 seed files) |
| ISP-008B | Complete | **CV=41.8%** across seeds (threshold 10%) — FAIL | `results/` (seeds 0-4) |
| ISP-008C | Complete | **CV=64.5%** 5-fold CV — FAIL | `results/` (CV folds 0-4) |
| ISP-008D | Complete | **ALL 6 cross-pretrain directions worse than scratch** | Various pretrain results |
| ISP-008E | Complete | Frozen encoder: 141-389ms (3-7× worse than random) | `results/` (frozen results) |
| **ISP-FINAL** | **Complete** | **Do NOT integrate ISP** | `docs/AUDIT-ISP-METHODOLOGY.md` |

## Delineation Audits

| ID | Status | Finding | Artifact |
|----|--------|---------|----------|
| DEL-001A | Complete | LUDB dataset audit | `results/audit_delineation_001a.json` |
| DEL-001B | Complete | QTDB dataset audit | `results/audit_delineation_001b.json` |
| DEL-001C | Complete | Inter-expert agreement (QTDB experts 1 vs 2) | `results/audit_delineation_001c.json` |
| DEL-002 | Complete | Landmark coverage analysis | `results/audit_delineation_002.json` |
| DEL-003 | Complete | Unified baseline (L+Q) | `results/audit_delineation_003.json` |
| DEL-004 | Complete | Transfer matrix L↔Q | `results/audit_delineation_004.json` |
| DEL-005A | Complete | Ablation study | `results/audit_delineation_005a.json` |
| DEL-006 | Complete | Architecture sweep | `results/audit_delineation_006.json` |
| DEL-007 | Complete | Detection metadata (with visualizations) | `results/audit_delineation_007/` |
| DEL-008 | Complete | Memorization audit | `results/audit_delineation_008.json` |
| DEL-009A | Complete | Architecture scaling (hd16/hd32/hd64) | `results/audit_delineation_009a_hd16/32/64.json` |
| DEL-009B | Complete | Epoch stability | `results/audit_delineation_009b_ep*.json` |

## Multi-Task Audits (Active)

| ID | Status | Finding | Artifact |
|----|--------|---------|----------|
| MT-001 | Complete | Dataset implementation: 10-channel output, identity routing | Code in `delineation_dataset.py` |
| MT-002 | Complete | Model: DelineationHead(10), n_landmarks=10 | Code in `delineation_head.py` |
| MT-003 | Complete | Training pipeline: --multi-task-rpeak flag, MAE merging | Code in `train_delineation.py` |
| MT-004 | Complete | Smoke test: merged r_peak=21.17ms (2 epochs) | `results/audit_train_delineation_003_mt_smoke_seed42.json` |
| MT-005 | Complete | Proper training: merged r_peak=18.18ms (40 epochs, seed 42) | `results/audit_train_delineation_003_mt_hd16_nb2_seed42.json` |
| MT-006 | **Complete** | Multi-seed stability: CV=18.5% merged r_peak, 2.6% r_peak_abs | `*_seed42/43/44.json` |
| MT-007 | **Complete** | External R-peak eval: unified L+Q best (MITDB F1=0.98, INCART F1=0.97) | `results/audit_eval_external_rpeak.json` |
| MT-008 | **Complete** | Multi-task findings report written | `docs/AUDIT-MT-FINDINGS.md` |
| FM-006 | **Accepted (10/10)** | Foundation Corpus Builder — split registries, manifest, report, frozen hashes | `foundation_corpus/`, `docs/AUDIT-FM-006.md` |
| FM-007 | **Complete** | Pretraining Strategy Review — evaluated 3 SSL candidates, recommended Masked ECG Modeling + Lead Reconstruction | `docs/AUDIT-FM-007.md` |
| FM-007A | **Complete** | Synthetic throughput: W=1024→3,733 ECGs/s, W=2048→1,798, W=4096→849. GPU compute-bound. | `docs/AUDIT-FM-007A.md` |
| FM-007B | **Complete** | End-to-end throughput: W=2048 sweet spot (1,180 ECGs/s), curriculum ~30h | `docs/AUDIT-FM-007B.md` |
| FM-008A | **Complete** | Capacity scaling: hd16 clearly too small (+0.0522→hd32, 3.5× Δ of hd32→hd64). hd32 = working decision (risk minimization). | `docs/AUDIT-FM-008A.md`, `foundation_corpus/capacity_scaling_results.json` |
| FM-008B | **Complete** | Context length scaling: W=4096 best AUROC (0.8261, +0.0260 over W=512). W=1024 pragmatic Stage 1. All configs VRAM-efficient. Curriculum confirmed. | `docs/AUDIT-FM-008B.md`, `foundation_corpus/context_length_results.json` |
| FM-008C | **Complete** | Masking strategy audit: time wins (0.8056). **Refined:** For ResNet1DEncoder(hd32_nb4), time masking superior to whole-lead masking. Do NOT conclude lead relationships unimportant — temporal CNN lacks cross-lead mechanisms. Lead masking may become viable in lead-aware architecture. | `docs/AUDIT-FM-008C.md`, `foundation_corpus/masking_strategy_results.json` |
| FM-009 | **Complete** | Readiness Gate — proxy benchmarks validated. PTB-XL LP=0.8202 (pass). Chapman LP gap=0.4268 (pass, **most important: universal ECG learning confirmed**). FT gap=0.0059 (fail, scale artifact). FM-v1 recipe frozen. Project enters foundation-model engineering phase. | `docs/AUDIT-FM-009.md`, `foundation_corpus/readiness_gate_results.json` |
| FM-010 Stage 1 | **Complete** | Full SSL pretraining W=1024, 30 epochs, 6.0h, loss 0.282→0.248. GPU 99% util, 1.24 GB VRAM. | `checkpoints/fm010_stage1_final.pt`, `foundation_corpus/visual_sanity/` |
| FM-010 Stage 2 | **Complete** | W=2048, 30 epochs, 6.1h, loss 0.240→0.236. Masked MSE=0.68, corr=0.46. | `checkpoints/fm010_stage2_final.pt`, `foundation_corpus/visual_sanity/` |
| FM-010A Visual Sanity | **Complete** | 4/4 checks PASS. masked MSE=0.677, masked corr=0.458, unmasked MSE=0.469, unmasked corr=0.745. | `foundation_corpus/visual_sanity/metrics.json` |
| FM-010A-Extended | **Complete** | 6/6 tiers PASS. Tier 1 (n=1000 reconstruct), Tier 2 (component error), Tier 3 (morphology UMAP), Tier 4 (PTB-XL+Chapman UMAP), Tier 5 (nearest neighbor), Tier 6 (linear probe: PTB-XL LP=0.8345, Chapman LP=0.8884). Script refactored for disk-based lazy loading to avoid OOM. | `foundation_corpus/visual_sanity/extended/summary.json` |
| FM-010 Stage 3 | **Pending (~45h)** | W=4096, 40 epochs, bs=128. Cleared by FM-010A-Extended. | — |
