# DATASETS — Dataset Registry (Operational Memory)

> **Canonical source:** `metadata/dataset_registry.yaml`
> This file is a human-readable summary for agent context.

---

## Foundation Model Strategic Framework

| Dataset | FM Role | Evaluation Role | Priority |
|---------|---------|----------------|----------|
| **MIMIC-IV-ECG** | Self-supervised pretraining | SSL corpus | 1 |
| **PTB-XL** | **Primary supervised benchmark** | Diagnosis benchmark | 1 |
| **Chapman** | Secondary supervised benchmark | Rhythm benchmark | 2 |
| MITDB | Downstream eval | **External beat benchmark** | 2 |
| INCART | Downstream eval | **External beat benchmark** | 2 |
| LUDB | Downstream eval | Delineation benchmark | 3 |
| QTDB | Downstream eval | Delineation benchmark | 3 |
| PTB | Downstream eval | Diagnosis benchmark | 4 |
| CPSC2020 | Downstream eval | Arrhythmia benchmark | 4 |
| ISP | Archived delineation | Morphology supplement | 4 |
| BUT-PDB | Exploratory | P-wave benchmark | 5 |

---

## Tier 1: Foundation Model Assets

### MIMIC-IV-ECG
- **FM Role:** Self-supervised pretraining
- **Status:** Currently being downloaded — NOT fully available yet
- **Records:** 800,035
- **Subjects:** 161,352 (verified)
- **ECGs/subject:** ~5.0 — **subject-level splitting is CRITICAL**
- **Fs:** 500 Hz, **Leads:** 12, **Duration:** 10s
- **Annotations:** None (machine measurements only)
- **Patient IDs:** Yes (subject_id in record_list.csv); **Longitudinal:** Yes
- **Official splits:** No
- **Label reliability:** None
- **Foundation utility:** Very High
- **Loader:** NOT YET BUILT (pending FM-001C + FM-002)
- **Database path:** `database/mimic-iv-ecg/`
- **Structure:** `files/p{group}/p{subject}/s{study}/{study_id}.{dat,hea}`
- **Disk:** 70G, 1.17M files

### PTB-XL (Primary Supervised Benchmark)
- **FM Role:** Primary supervised benchmark — cleanest label infrastructure, 10-fold CV
- **Records:** 21,837 (100Hz LR / 500Hz HR)
- **Patients:** 18,885; **Patient IDs:** Yes; **Longitudinal:** Limited
- **Official splits:** Yes (10 predefined stratified folds)
- **Fs:** 100/500 Hz, **Leads:** 12, **Duration:** 10s
- **Annotations:** Diagnosis (71 SCP codes, gold), rhythm labels (from SCP codes)
- **Label reliability:** Cardiologist
- **Foundation utility:** Very High
- **Loader:** `src/data/datasets/ptbxl_loader.py`
- **Database path:** `database/ptbxl/`
- **Eval role:** Diagnosis benchmark
- **Recommendation:** 500 Hz for FM evaluation (more morphological detail)

### Chapman (Secondary Supervised Benchmark)
- **FM Role:** Secondary supervised benchmark (rhythm-focused)
- **Records:** 45,152 (verified: 45×1000 + 152)
- **Fs:** 500 Hz, **Leads:** 12, **Duration:** 10s
- **Annotations:** Diagnosis (59 SNOMED-CT, gold), rhythm (11 types, gold)
- **Patient IDs:** Unknown; **Longitudinal:** Unknown; **Official splits:** No
- **Label reliability:** Clinical
- **Foundation utility:** High
- **Loader:** `src/data/datasets/chapman_loader.py`
- **Database path:** `database/chapman/`
- **Eval role:** Rhythm benchmark
- **Risk:** Patient leakage unknown — multiple records per patient likely

---

## Tier 2: Downstream Evaluation

### MITDB (External Beat Benchmark)
- **Records:** 48, **Patients:** 47 (patient IDs: Yes)
- **Fs:** 360 Hz, **Leads:** 2, **Duration:** 30 min
- **Annotations:** R-peaks (219k), beat labels (AHA7), rhythm (11 types) — all gold
- **R-peak convention:** Signed
- **Loader:** `src/data/datasets/mitdb_loader.py`
- **Database path:** `database/mitdb/`
- **Eval role:** External generalization benchmark for R-peak + beat detection

### INCART (External Beat Benchmark)
- **Records:** 75
- **Fs:** 257 Hz, **Leads:** 12, **Duration:** 30 min
- **Annotations:** R-peaks (2.1M), beat labels (AHA7), diagnosis (41)
- **Patient IDs:** No
- **R-peak convention:** Signed
- **Loader:** `src/data/datasets/incart_loader.py`
- **Database path:** `database/incartdb/`
- **Eval role:** External generalization benchmark for R-peak detection (12-lead)

### LUDB (Delineation Benchmark)
- **Records:** 200, **Patients:** 200 (1:1, no patient IDs)
- **Fs:** 500 Hz, **Leads:** 12, **Duration:** 10s
- **Annotations:** Delineation (58k waves, expert gold), rhythm (8 types), diagnosis
- **R-peak convention:** Signed
- **Loader:** `src/data/datasets/ludb_loader.py`
- **Database path:** `database/ludb/`
- **Eval role:** Primary delineation benchmark

### QTDB (Delineation Benchmark)
- **Records:** 105 (82 with .atr)
- **Fs:** 250 Hz, **Leads:** 2
- **Duration:** 15 min
- **Annotations:** Delineation (inter-expert, gold), beat labels (82 recs)
- **Patient IDs:** Partial
- **Loader:** `src/data/datasets/qtdb_loader.py`
- **Database path:** `database/qtdb/`
- **Eval role:** Secondary delineation benchmark

### PTB (Diagnosis Benchmark)
- **Records:** 549, **Patients:** 290
- **Fs:** 1000 Hz, **Leads:** 12-15, **Duration:** 38.4s
- **Annotations:** Diagnosis (binary MI, gold)
- **Patient IDs:** Yes; **Longitudinal:** Yes
- **Label reliability:** Expert; **Foundation utility:** Low-Medium
- **Loader:** `src/data/datasets/ptb_loader.py`

### CPSC2020 (Arrhythmia Benchmark)
- **Records:** 43,101 (6 heterogeneous sub-sources)
- **Role:** Downstream eval — NOT foundation pretraining
- **Eval role:** Arrhythmia benchmark
- **Loader:** ✗ (NONE)

---

## Tier 3: Archived / Niche

### ISP (Archived for Delineation Integration)
- **Records:** 475 (403 train + 72 test — official split exists)
- **Fs:** 1000 Hz, **Leads:** 12, **Duration:** 10s
- **R-peak convention:** Abs
- **Foundation utility:** Low-Medium — no demonstrated FM benefit
- **Archived for:** Signed-R delineation integration (abs≠signed convention conflict)
- **Still useful for:** Representation learning, multi-lead morphology, SSL tasks (theoretically, but currently unproven)
- **Loader:** `isp_loader.py` (abs) / `isp_signed_loader.py` (experimental)

### BUT-PDB (Exploratory)
- **Records:** 50, **Fs:** 360 Hz, **Leads:** 2
- **Eval role:** P-wave benchmark
- **Foundation utility:** Low
- **Loader:** ✗ (NONE)
