# FM-001: Foundation Dataset Census (v3 — Final)

**Status:** Complete — Score 9/10
**Date:** 2026-06-03
**Author:** Agent (automated)

---

## Revision History

| Version | Date | Changes |
|---------|------|---------|
| v1 | 2026-06-03 | Initial release |
| v2 | 2026-06-03 | MIMIC patients corrected; CPSC2020 reclassified; Chapman elevated; ISP softened |
| v3 | 2026-06-03 | PTB-XL → primary supervised benchmark; ISP utility ↓ Low-Medium; MITDB/INCART → external benchmarks; added patient_ids, longitudinal, official_splits fields; reordered roadmap |

---

## Objective

Extract structured metadata for all 11 candidate datasets into:
1. `metadata/inventories/foundation_dataset_inventory.csv` — machine-readable
2. `metadata/dataset_registry.yaml` (v3) — single source of truth
3. This document — human-readable analysis

---

## Foundation Model Strategic Framework

### Roles Are NOT Equivalent

| Dataset | FM Role | Rationale |
|---------|---------|-----------|
| **MIMIC-IV-ECG** | Self-supervised pretraining | 800k unlabeled ECGs. Learn representations from morphology. No labels needed. |
| **PTB-XL** | Primary supervised benchmark | 22k records, gold diagnosis labels, 10 predefined stratified folds. Cleanest label infrastructure. |
| **Chapman** | Secondary supervised benchmark | 45k records, diagnosis+rhythm labels. Good complementary eval but no standard splits. |

PTB-XL is the primary evaluation tool for FM quality. MIMIC provides scale for SSL. Chapman supplements with rhythm evaluation.

### Tier Classification

| Tier | Datasets | Rationale |
|------|----------|-----------|
| **Tier 1** | MIMIC-IV-ECG, PTB-XL, Chapman | Drive 90%+ of foundation model value. |
| **Tier 2** | LUDB, QTDB, MITDB, INCART | Downstream eval only. Gold annotations, small scale, well-understood. |
| **Tier 3** | PTB, CPSC2020, ISP | Niche utility. Low volume, heterogeneous, or archived. |
| **Tier 4** | BUT-PDB | Exploratory / future P-wave research. |

### Evaluation Role Classification (New)

| Dataset | Evaluation Role | What It Tests |
|---------|----------------|---------------|
| MITDB | **External beat benchmark** | R-peak detection + beat classification generalization |
| INCART | **External beat benchmark** | R-peak detection generalization (12-lead) |
| LUDB | Delineation benchmark | PQRST wave localization accuracy |
| QTDB | Delineation benchmark | Inter-expert wave delineation agreement |
| PTB-XL | Diagnosis benchmark | Multi-label diagnosis classification |
| Chapman | Rhythm benchmark | Rhythm classification |
| PTB | Diagnosis benchmark | Binary MI classification |
| CPSC2020 | Arrhythmia benchmark | Arrhythmia diagnosis (heterogeneous) |

---

## Dataset Inventory

### Tier 1: Foundation Model Assets

| Property | MIMIC-IV-ECG | PTB-XL | Chapman |
|----------|-------------|--------|---------|
| **FM Role** | SSL Pretraining | **Primary Supervised Benchmark** | Secondary Benchmark |
| Records | **800,035** | **21,837** | **45,152** |
| Patients | **161,352** | 18,885 | unknown |
| Patient IDs | Yes | Yes | Unknown |
| Longitudinal | Yes (~5/subject) | Limited | Unknown |
| Official splits | No | **Yes (10-fold)** | No |
| Leads | 12 | 12 | 12 |
| Sampling rate | 500 Hz | 100 / 500 Hz | 500 Hz |
| Duration | 10s | 10s | 10s |
| Disk | 70G | 3.2G | 5.4G |
| Diagnosis | ✗ | ✓ (71 SCP codes) | ✓ (59 SNOMED-CT) |
| Rhythm | ✗ | ✓ (from SCP codes) | ✓ (11 rhythm codes) |
| R-peaks / beat / delin | ✗ | ✗ | ✗ |
| Label reliability | **None** | Cardiologist | Clinical |
| Foundation utility | **Very High** | **Very High** | **High** |
| Loader | ✗ (DOWNLOADING) | ptbxl_loader.py | chapman_loader.py |
| Audit status | NOT AUDITED | NOT AUDITED | NOT AUDITED |

### MIMIC Critical Note

> **MIMIC is currently being downloaded** — NOT yet fully available.
>
> **Subject-level splitting is mandatory:** ~5 ECGs per subject means record-level splitting will massively overestimate performance. This is the highest-risk leakage source in the entire project.

### Tier 2: Downstream Evaluation (Gold Annotations)

| Property | LUDB | QTDB | MITDB | INCART |
|----------|------|------|-------|--------|
| **Eval Role** | Delineation | Delineation | **External Beat** | **External Beat** |
| Records | 200 | 105 | 48 | 75 |
| Patients | 200 (1:1) | unknown | 47 | unknown |
| Patient IDs | No | Partial | Yes | No |
| Official splits | No | No | No | No |
| Fs | 500 Hz | 250 Hz | 360 Hz | 257 Hz |
| R-peaks | 18,718 | 60,690 | 219,932 | 2,110,488 |
| Delineation | 58k waves | 30+ beats/rec | ✗ | ✗ |
| Beat labels | ✗ | 82 recs (.atr) | AHA7 | AHA7 |
| Label reliability | Expert | Expert | Expert | Expert |
| Foundation utility | Medium | Medium | Medium | Medium |

### Tier 3: Niche / Archived

| Property | PTB | CPSC2020 | ISP |
|----------|-----|----------|-----|
| **Eval Role** | Diagnosis | Arrhythmia | Morphology Supplement |
| Records | 549 | 43,101 | 475 |
| Patients | 290 | varies | 475 |
| Patient IDs | Yes | Varies | No |
| Longitudinal | Yes | Unknown | No |
| Official splits | No | No | **Yes (train/test)** |
| Fs | 1000 Hz | varies | 1000 Hz |
| Foundation utility | Low-Medium | Low-Medium | **Low-Medium** |
| Notes | Binary MI only | Heterogeneous wrapper | Archived for signed-R integration. No demonstrated FM benefit. |

### Tier 4: Exploratory

| Property | BUT-PDB |
|----------|---------|
| **Eval Role** | P-wave benchmark |
| Records | 50 |
| Foundation utility | Low |

---

## Summary Statistics

| Metric | Value |
|--------|-------|
| Total datasets inventoried | 11 |
| Foundation pretraining (SSL) | 1 (MIMIC 800k) |
| Primary supervised benchmark | 1 (PTB-XL 22k) |
| Secondary supervised benchmark | 1 (Chapman 45k) |
| Downstream eval | 6 (LUDB, QTDB, MITDB, INCART, PTB, CPSC2020) |
| Archived delineation | 1 (ISP) |
| Exploratory | 1 (BUT-PDB) |
| Loaders missing | 3 (MIMIC, CPSC2020, BUT-PDB) |
| Not audited | 6 (PTB, PTB-XL, Chapman, CPSC2020, MIMIC, BUT-PDB) |
| Total records | ~912k |
| Foundation pretraining records | ~867k (95%) |

---

## Corrected Statistics (from FM-001 v2→v3)

| Finding | Before | After |
|---------|--------|-------|
| PTB-XL designation | Co-equal Tier 1 | **Primary supervised benchmark** (distinct role) |
| ISP foundation utility | Medium | **Low-Medium** (no demonstrated FM benefit) |
| MITDB/INCART role | Generic downstream_eval | **External generalization benchmarks** |
| New metadata fields | — | patient_ids_available, longitudinal, official_splits |
| MIMIC status | "available" | **Currently downloading** — subject splitting required |
| Roadmap order | FM-001C → FM-002 → FM-003 | FM-001C → **FM-002 (ECGSample Spec)** → FM-003 (Sampling Rate) |

---

## Recommended Execution Order (Revised)

1. **FM-001C** (next): Patient Leakage Audit — MIMIC (critical: ~5/subject), PTB-XL (limited longitudinal), Chapman (unknown)
2. **FM-002**: ECGSample Specification — design canonical object before sampling rate decisions
3. **FM-003**: Sampling Rate Audit — inventory all fs, evaluate strategies
4. **FM-004**: Dataset Governance
5. **FM-005**: Annotation Convention Audit
6. **FM-006**: Foundation Benchmark Suite
7. **FM-007**: Pretraining Strategy Review
8. **FM-008**: Architecture Review
9. **FM-009**: Readiness Gate
10. **FM-010**: Foundation Model V1

---

## Data Sources

- `database/` directory structure and file counts
- MIMIC `record_list.csv` for subject/study mapping
- `.hea` headers for sampling rate, leads, sample count
- Existing loaders in `src/data/datasets/`
- `docs/DATASET_KNOWLEDGE_BASE.md`
- `docs/DATASET_STATISTICS.md`
- `docs/DATA_MODEL.md`
- `project_memory/DATASETS.md`
- `project_memory/AUDIT_STATUS.md`

*See also: `metadata/inventories/foundation_dataset_inventory.csv` for machine-readable version.*
