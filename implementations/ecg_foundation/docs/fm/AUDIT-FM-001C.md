# FM-001C: Patient Leakage Audit

**Status:** Accepted with minor revision (v1.1)
**Date:** 2026-06-03
**Author:** Agent (automated)
**Prerequisite:** FM-001 (Foundation Dataset Census) — Closed 9.5/10

---

## Objective

For every Tier 1 foundation-model dataset, answer:

> **Can any patient appear in both train and test?**

By the end of this audit, we must have a definitive subject-level splitting strategy for each dataset.

---

## Summary of Findings

| Dataset | Leakage Risk | Patient IDs | Multiple ECGs/Patient | Official Splits | Subject Splitting Needed |
|---------|-------------|-------------|----------------------|----------------|-------------------------|
| **MIMIC-IV-ECG** | **HIGH** | Yes (subject_id) | ~5/patient (median 2) | No | **YES — mandatory** |
| **PTB-XL** | **NONE** | Yes (patient_id) | 1.16/patient (11.2% >1) | **Yes (10-fold, patient-disjoint)** | No (splits already safe) |
| **Chapman** | **NONE** | **No** | 1/patient (confirmed) | No | No (unique patients) |

---

## 1. MIMIC-IV-ECG — Highest Risk

### Data Verified
- **Total records (downloaded):** 661,422 (of expected ~800,035)
- **Unique subjects:** 133,066 (of expected ~161,352)
- **ECGs/subject:** 4.97 mean, **2.0 median**
- **Max ECGs/subject:** 260 (extreme outlier)
- **Download status:** In progress (815/1000 prefix directories; S3 connectivity issues)

### Distribution Analysis

| ECGs/Subject | Subjects | Percentage |
|-------------|----------|-----------|
| 1 | 47,227 | 35.5% |
| 2 | 24,155 | 18.2% |
| 3 | 14,304 | 10.7% |
| 4 | 9,310 | 7.0% |
| 5 | 6,650 | 5.0% |
| 6 | 4,938 | 3.7% |
| 7–10 | 11,451 | 8.6% |
| 11–20 | 9,647 | 7.2% |
| 21–50 | 4,713 | 3.5% |
| 51–100 | 594 | 0.4% |
| 101+ | 77 | 0.1% |

### Percentile Distribution
- **P1–P25:** 1 ECG/subject (25th percentile is 1)
- **P50 (median):** 2 ECGs/subject
- **P75:** 5 ECGs/subject
- **P90:** 12 ECGs/subject
- **P99:** 39 ECGs/subject

### Subject-Level Split Design (Recommended)

Strategy: **Stratified subject-level 80/10/10 split by ECG count bins.**

Sort subjects into bins by number of ECGs:
- 1 ECG
- 2 ECGs
- 3–5 ECGs
- 6–10 ECGs
- 11+ ECGs

Then apply 80/10/10 within each bin. This preserves the ECGs/subject distribution across all splits, ensuring representative evaluation. The test and validation sets will contain a representative mix of single-ECG and multi-ECG subjects.

| Bin | Subjects | Train (80%) | Val (10%) | Test (10%) |
|-----|----------|-------------|-----------|------------|
| 1 ECG | 47,227 | 37,782 | 4,722 | 4,723 |
| 2 ECG | 24,155 | 19,324 | 2,416 | 2,415 |
| 3–5 ECG | 30,264 | 24,211 | 3,026 | 3,027 |
| 6–10 ECG | 16,389 | 13,111 | 1,639 | 1,639 |
| 11+ ECG | 15,031 | 12,025 | 1,503 | 1,503 |
| **Total** | **133,066** | **106,453** | **13,306** | **13,307** |

**Why this approach?** The objective is representative evaluation, not maximizing training ECG count. The sorted-subject approach would concentrate high-utilization patients into training, creating a distribution mismatch (test would be mostly single-ECG subjects while training sees 10–260 ECGs/subject). Bin-stratified splitting preserves the real-world distribution across all splits.

**Implementation detail:** Within each bin, assign subjects to split randomly. Stratified assignment can be deterministic by hashing subject_id to a split.

### Risk Assessment
- **Severity:** Critical. Record-level splitting would massively overestimate performance.
- **Mitigation:** Stratified subject-level split as designed above. Implementation deferred until MIMIC loader is built (after FM-002).
- **Rule codified in:** `project_memory/CRITICAL_RULES.md`

---

## 2. PTB-XL — Zero Leakage Risk

### Data Verified
- **Total records:** 21,799
- **Unique patients:** 18,869
- **ECGs/patient:** 1.16 mean
- **Multi-ECG patients:** 2,111 (11.2%), max 10/patient

### Official Split Analysis

The PTB-XL dataset provides 10 predefined stratified folds (`strat_fold` column in `ptbxl_database.csv`). Folds 1–9 are train+val; fold 10 is the test set.

**Key finding:** The official splits are **patient-disjoint**. No patient appears in more than one fold. The 2,111 multi-ECG patients all have their ECGs confined to a single fold.

| Folds | Role | Patients | ~ECGs |
|-------|------|----------|-------|
| 1–9 | Train + Validation | ~16,982 | ~19,619 |
| 10 | Test | ~1,887 | ~2,180 |
| **Train/Test overlap** | — | **0** | **0** |

### Longitudinal Analysis
- Patient IDs available (no PHI, just numeric)
- Multi-ECG patients: most have 2 ECGs (1,590 patients), some 3 (350), few 4+ (171)
- ECGs may be from different time points (longitudinal), but since they're all within a single fold, no cross-fold leakage occurs
- For non-CV training (e.g., full PTB-XL pretraining), subject-level splitting should be used to keep multi-ECG patients together

### Risk Assessment
- **Severity:** None under official 10-fold CV. Low for full-dataset training.
- **Mitigation:** Use official folds for evaluation. For full training, implement subject-level split.
- **Recommendation:** Use PTB-XL's predefined folds. They were designed by the dataset authors specifically for this purpose.

---

## 3. Chapman — Zero Leakage Risk

### Data Verified
- **Total records:** 45,152 (confirmed: 45×1000 + 152)
- **Patient IDs:** **None available**
- **Record IDs:** Sequential JS sequence numbers (JS00001–JS45551, with ~399 gaps in the sequence)
- **Unique patients per literature:** 45,152 (Zheng et al. 2020) — **1:1 record-to-patient mapping**
- **.hea metadata:** Age, Sex, Dx, Rx, Hx, Sx only — no patient/subject identifier

### Verification Details
- File naming follows JS{number} format with purely sequential numbering
- No directory structure indicating per-patient grouping
- Original paper confirms each record is a unique subject
- Loader (`chapman_loader.py`) uses `record_id = rel_path.replace('.hea', '')` — no patient ID extraction
- Only 176 unique (Age, Sex) combinations across 45,152 records, consistent with general hospital population

### Risk Assessment
- **Severity:** **None.** Each record is a unique patient.
- **Mitigation:** None needed. Record-level splitting is equivalent to subject-level splitting.
- **Note:** While this eliminates leakage risk, it also means Chapman cannot be used for longitudinal studies or patient-level modeling.

---

## Conclusion

### Can any patient appear in both train and test?

| Dataset | Answer | Evidence |
|---------|--------|----------|
| **MIMIC-IV-ECG** | **Yes, if record-level split** | ~5 ECGs/subject, 35.5% have 1 ECG, max 260 |
| **PTB-XL** | **No** with official folds; **Yes, if naive split** | Official 10-fold is patient-disjoint |
| **Chapman** | **No** | 1:1 patient:record mapping confirmed |

### Required Actions Before Any Training

1. **MIMIC loader:** Must implement subject-level splitting. Split design ready (80/10/10 subject-stratified).
2. **PTB-XL:** Use official 10 folds. For full training, group multi-ECG patients by subject_id.
3. **Chapman:** No special handling needed. Record-level split = subject-level split.

### Metadata Updates

| Dataset | Before | After |
|---------|--------|-------|
| Chapman patient_ids_available | unknown | **false** |
| Chapman longitudinal | unknown | **false** |

Updated in `metadata/dataset_registry.yaml`.

---

## Recommendations

1. **Proceed to FM-002: ECGSample Specification** — design canonical object now that patient leakage is understood.
2. **MIMIC subject-level split** — use bin-stratified 80/10/10 implemented during MIMIC loader construction (not before).
3. **PTB-XL official folds** should be the default evaluation protocol for all FM experiments.
4. **Chapman** requires no special leakage handling — simplifying its integration.

---

## Deferred: FM-001D — Temporal Structure Audit

**Not required now, but worth tracking for future FM work.**

### Questions
- Are timestamps available for each MIMIC ECG?
- How many years of data per patient?
- Can longitudinal prediction tasks be built later?
- Does PTB-XL have temporal ordering within multi-ECG patients?
- Could temporal leakage exist (e.g., test data from earlier timepoint than training)?

### Current Knowledge
- **MIMIC:** `ecg_time` column exists in `record_list.csv` (datetime format). Chronological ordering possible.
- **PTB-XL:** Limited longitudinal data (11.2% of patients have >1 ECG). Timestamps may not be available — need investigation.
- **Chapman:** No temporal data (1:1 patient:record). Not applicable.

### Recommendation
Defer to a dedicated temporal audit after FM foundation model v1, if longitudinal prediction becomes a goal.
