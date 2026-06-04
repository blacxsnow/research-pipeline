# PROJECT_STATE — Current Project Snapshot

**Updated:** 2026-06-04

## Current Objective
Execute FM-010 curriculum pretraining (Stage 3: W=4096, 40 epochs, ~45h) and evaluate representation quality at each stage.

**GUIDING PRINCIPLE:** Encoder learns universal ECG properties (confirmed FM-009, FM-010A). Now scaling context length to improve rhythm representations.

## Completed Audits

### Pre-Multi-Task (ISP Integration Investigation)
| Audit | Status | Verdict |
|-------|--------|---------|
| ISP-FINAL | Complete | DO NOT INTEGRATE ISP |

### Multi-Task R-Peak
| Milestone | Status | Result |
|-----------|--------|--------|
| Architecture exploration | Complete | Full arch understood |
| MT dataset implementation | Complete | 10-channel output, identity-based routing |
| MT model wiring | Complete | DelineationHead(10) via n_landmarks |
| Smoke test (2 epochs) | Complete | Merged r_peak=21.17ms |
| Proper training (seed 42) | Complete | Merged r_peak=18.18ms, avg 34.25ms |
| Multi-seed stability | Complete | CV=18.5% merged r_peak (improved from 41.8%) |
| External R-peak evaluation | Complete | MITDB/INCART tested — mt_signed competitive but mt_abs fails |

### FM-MS Foundation Model Program
| Milestone | Status | Result |
|-----------|--------|--------|
| Directory structure (Phase 0) | Complete | 6 top-level dirs created |
| AUDIT_INDEX.md | Complete | Links 34 historical docs/ reports to audits/completed/ |
| FM-001 Foundation Dataset Census | **Accepted & Closed (9.5/10)** | v3 final with all corrections |
| FM-001B Dataset Registry | Complete (v3.1) | metadata/dataset_registry.yaml v3.1 |
| FM-001C Patient Leakage Audit | **Accepted (v1.1)** | MIMIC: HIGH RISK, bin-stratified split designed; PTB-XL/Chapman: ZERO |
| FM-002 ECGSample Specification | **Complete** | Frozen dataclass: 12 fields, design only |
| FM-003 Sampling Rate Audit | **Accepted** | 500 Hz canonical, `scipy.signal.resample_poly` |
| FM-004 Dataset Governance | **Complete** | 11 dataset manifests, tree hash integrity |
| FM-005 Annotation Convention Audit | **Accepted** | 5 critical conflicts, three supervision regimes |
| FM-006 Foundation Corpus Builder | **Accepted (10/10)** | 225,373 subjects, 866,986 ECGs, frozen splits |
| FM-007 Pretraining Strategy Review | **Accepted with Revisions** | Masked ECG Modeling (primary), curriculum, lead embedding design |
| FM-007A Throughput Benchmark | **Complete** | W=1024: 3,733 ECGs/s, GPU compute-bound |
| FM-007B End-to-End Throughput Audit | **Complete** | Real MIMIC: W=2048 sweet spot, curriculum ~30h |
| FM-008A Capacity Scaling Audit | **Complete** | hd32 = working decision (+0.0522 over hd16) |
| FM-008B Context Length Scaling | **Complete** | W=4096 best (0.8261), curriculum confirmed |
| FM-008C Masking Strategy Audit | **Complete** | Time masking wins (0.8056) |
| **FM-009 Readiness Gate** | **Complete** | 2/3 pass. PTB-XL LP=0.8202, Chapman LP gap=0.4268. Universal ECG learning confirmed. |
| **FM-010 Stage 1** | **Complete** | W=1024, 30 epochs, 6.0h, loss 0.282→0.248 |
| **FM-010 Stage 2** | **Complete** | W=2048, 30 epochs, 6.1h, loss 0.240→0.236 |
| **FM-010A Visual Sanity** | **Complete** | All 4 checks PASS. masked MSE=0.677, corr=0.458 |
| **FM-010A-Extended** | **Complete** | 6 tiers PASS. PTB-XL LP=0.8345, Chapman LP=0.8884 |
| **FM-010 Stage 3** | **Pending (~45h)** | W=4096, 40 epochs, bs=128 |

## Multi-Seed Stability (MT hd16_nb2)
| Seed | Merged R-Peak | R-Peak Signed | R-Peak Abs | Avg MAE |
|------|--------------|---------------|------------|---------|
| 42 | 18.18ms | 22.50ms | 12.86ms | 34.25ms |
| 43 | 18.45ms | 24.36ms | 12.47ms | 62.92ms |
| 44 | 13.02ms | 14.00ms | 12.22ms | 21.41ms |
| **Mean±SD** | **16.55±3.06ms** | **20.29±5.52ms** | **12.52±0.32ms** | **39.53±21.25ms** |
| **CV** | **18.5%** | **27.2%** | **2.6%** | **53.8%** |

## External R-Peak Detection (MITDB + INCART)
| Model | MITDB F1 | MITDB MAE | INCART F1 | INCART MAE |
|-------|----------|-----------|-----------|------------|
| ludb (hd32_nb4) | 0.9601 | 8.81ms | 0.9224 | 11.82ms |
| unified (L+Q hd16_nb2) | **0.9808** | **7.73ms** | **0.9652** | **10.73ms** |
| mt_signed (L+Q+ISP ch4) | 0.9755 | 7.09ms | 0.8844 | 12.11ms |
| mt_abs (L+Q+ISP ch9) | 0.3542 | 30.23ms | 0.6842 | 25.67ms |

## Current Best Checkpoints
- Unified delineation: `checkpoints/delineation_unified_ii_hd16_nb2.pt`
- MT delineation: `checkpoints/delineation_unified_isp_ii_hd16_nb2_mt_hd16_nb2_seed42.pt`
- MT seed 43: `checkpoints/delineation_unified_isp_ii_hd16_nb2_mt_hd16_nb2_seed43.pt`
- MT seed 44: `checkpoints/delineation_unified_isp_ii_hd16_nb2_mt_hd16_nb2_seed44.pt`
- FM-010 Stage 1: `checkpoints/fm010_stage1_final.pt`
- FM-010 Stage 2: `checkpoints/fm010_stage2_final.pt` / `fm010_stage2_best.pt`

## Known Blockers
- None

## Frozen Decisions (FM-v1, Locked)

| Decision | Value | Evidence |
|----------|-------|----------|
| Encoder | ResNet1DEncoder(hd32_nb4, 169k params) | FM-008A: hd16→hd32 +0.0522, hd32→hd64 +0.0149 — hd32 is pragmatic optimum |
| Sampling rate | 500 Hz | FM-003: Tier 1 at 500 Hz (95% no-op), 250 Hz loses diagnostic info (39% r_peak) |
| SSL objective | Masked ECG Modeling | FM-007: Primary candidate (A), confirmed by FM-008C |
| Masking strategy | Temporal masking, 40% | FM-008C: time=0.8056 > lead=0.7871 > hybrid=0.8014 |
| Context curriculum | W=1024 → 2048 → 4096 | FM-008B: W=4096 best (0.8261), curriculum confirmed |
| Foundation corpus | MIMIC-IV-ECG (800k SSL) | FM-006: 92.3% of FM corpus, corpus-centric paradigm |
| Downstream eval | PTB-XL (diagnosis LP) + Chapman (rhythm LP) + MITDB/INCART (R-peak) | FM-009: Chapman 0.9611 vs random 0.5344 proves cross-dataset generalization |
| Proxy | 5k MIMIC subset, 30 epochs, linear probe on PTB-XL | FM-008A/B/C, FM-009: reproducible proxy (0.8202 vs 0.8271) |

## Project Phase: Exploratory → Engineering

**FM-009 changed the risk profile.** The Chapman result (0.9611 vs random 0.5344) proves the encoder learns universal ECG properties — not MIMIC memorization. The project transitions from "can the encoder learn?" to "how much does scale help?".

**FM-010A-Extended confirms Stage 2 > FM-009 proxy** (PTB-XL LP 0.8345 vs 0.8202). Stage 3 is clear to launch.

Crossed milestones:
- ✅ Architecture choices validated at proxy scale
- ✅ Proxy benchmarks reproducible (linear probe, cross-dataset)
- ✅ Frozen FM-v1 recipe
- ✅ FM-010 Stage 1 (W=1024) complete
- ✅ FM-010 Stage 2 (W=2048) complete
- ✅ FM-010A-Extended — all tiers pass
- 🔲 FM-010 Stage 3 (W=4096, 40 epochs, ~45h)

## Next Steps
1. ~~FM-001 through FM-008C~~ ✅ **Complete**
2. ~~FM-009: Readiness Gate~~ ✅ **Complete**
3. ~~FM-010 Stage 1 & 2~~ ✅ **Complete**
4. ~~FM-010A-Extended~~ ✅ **Complete — all 6 tiers PASS**
5. **FM-010 Stage 3 (W=4096, 40 epochs, ~45h)** — launch with `--stage 3 --init checkpoints/fm010_stage2_final.pt`

## Corrected Statistics (from Coordinator Review)

| Finding | Before | After |
|---------|--------|-------|
| MIMIC patient count | 755 | **161,352** |
| MIMIC ECGs/subject | >1000 | **~5.0** |
| Chapman record count | ~10,646 | **45,152** |
| CPSC2020 role | foundation_pretraining | **downstream_eval** |
| Chapman role | diagnosis_train | **foundation_pretraining (Tier 1)** |
| ISP classification | rejected | **archived_delineation** |
| ISP foundation utility | Medium | **Low-Medium** |
| PTB-XL designation | Co-equal Tier 1 | **Primary supervised benchmark** |
| MITDB/INCART role | Generic downstream_eval | **External generalization benchmarks** |
| MIMIC status | "available" / "currently downloading" | **Fully downloaded — 800,035 ECGs, 161,352 subjects, 164k prefix dirs finished. Bin-stratified 80/10/10 split complete.** |
| FM anchor datasets | LUDB/QTDB/ISP | **MIMIC/PTB-XL/Chapman** |
| Roadmap order | FM-001C → FM-002 → FM-003 | FM-001C → **FM-002 (ECGSample Spec)** → FM-003 (Sampling Rate) |
| Tier 1 roles | MIMIC=pretraining, PTB-XL=pretraining, Chapman=pretraining | MIMIC=**SSL morphology**, PTB-XL=**diagnosis benchmark**, Chapman=**rhythm benchmark** |
| New YAML fields | — | lead_standard, label_type |
| ECGSample fields | 9 (no record_time, provenance, original_fs) | **12** (added record_time, provenance, original_fs) |
| Execution priority shift | — | **FM-005 elevated** over FM-006/007/008 (annotation risk > architecture risk) |
| Project stage | Model experiments driven by LUDB/QTDB/ISP | **MIMIC-constrained**: data engineering > model architecture |
