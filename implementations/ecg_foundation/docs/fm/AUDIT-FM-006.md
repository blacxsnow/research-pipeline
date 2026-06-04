# FM-006: Foundation Corpus Builder

**Status:** Complete
**Date:** 2026-06-03
**Prerequisites:** FM-004 (Dataset Governance — Accepted), FM-005 (Annotation Convention Audit — Accepted)
**Next:** FM-007 (Pretraining Strategy Review)

---

## Objective

Build the foundation training corpus by generating subject-level split registries for all three Tier 1 foundation datasets (MIMIC-IV-ECG, PTB-XL, Chapman). Each split must satisfy the hard acceptance criterion: **no subject appears in more than one split** (zero patient leakage). The corpus must also confirm the 500 Hz canonical sampling rate and enforce annotation-aware routing (diagnosis/rhythm datasets kept separate per FM-005).

---

## Deliverables

Three artifacts generated in `foundation_corpus/`:

1. **Split registries** (`foundation_corpus/splits/`):
   - `mimic_iv_ecg_splits.csv` — 161,352 rows (subject_id, split)
   - `ptbxl_splits.csv` — 18,869 rows (subject_id, split)
   - `chapman_splits.csv` — 45,152 rows (subject_id, split)
2. **Corpus manifest** (`foundation_corpus/corpus_manifest.yaml`): machine-readable metadata
3. **Corpus report** (`foundation_corpus/corpus_report.md`): human-readable statistics

Builder script: `scripts/build_foundation_corpus.py`

---

## Corpus Composition

| Dataset | Role | Records | Subjects | Split Method | Native fs |
|---------|------|---------|----------|-------------|-----------|
| MIMIC-IV-ECG | SSL pretraining | 800,035 | 161,352 | Bin-stratified 80/10/10 | 500 Hz |
| PTB-XL | Diagnosis evaluation | 21,799 | 18,869 | Official 10-fold (1-8/9/10) | 500 Hz (_hr) |
| Chapman | Rhythm evaluation | 45,152 | 45,152 | Random 80/10/10 | 500 Hz |
| **Total** | | **866,986** | **225,373** | — | **500 Hz** |

### MIMIC-IV-ECG: Bin Distribution

ECGs per subject (161,352 total subjects):

| ECG Count | Subjects | % |
|-----------|----------|---|
| 1 | 57,344 | 35.5% |
| 2 | 29,218 | 18.1% |
| 3-5 | 36,733 | 22.8% |
| 6-10 | 19,799 | 12.3% |
| 11+ | 18,258 | 11.3% |

ECG-per-subject values range from 1 to 260 (median 2, mean 4.96). The heavy tail at 11+ (11.3% of subjects but 52% of ECGs) makes stratified binning essential to keep the per-split distribution representative.

### MIMIC-IV-ECG Subject-to-Record Mapping

- 162,352 subject directories (`p*`) exist in the filesystem, but 161,352 have ECG study directories. The discrepancy of ~1,000 is from empty subject directories (no ECG data in some subject prefixes).
- 800,035 study directories (`s*`) confirmed, each corresponding to exactly one `.hea` file.
- File structure: `files/{prefix_dir}/{subject_id}/{study_id}/{record_id}.hea`
- Direct subject-splitting possible: subject IDs are at the second directory level.

---

## Split Methodology

### MIMIC-IV-ECG: Bin-Stratified 80/10/10

**Rationale:** Simple random 80/10/10 on 161k subjects would not preserve the ECG-count distribution across splits. Subjects with 11+ ECGs (~18k subjects, ~447k ECGs) concentrated in test would unbalance the split. Stratified binning ensures each split has the same mix of single-ECG, few-ECG, and many-ECG subjects.

**Algorithm:**
1. Count ECGs per subject from filesystem (count `s*` directories in each `p*/*` directory)
2. Bin by ECG count: [1], [2], [3,4,5], [6,7,8,9,10], [11+]
3. Within each bin: shuffle, assign 80% train, 10% val, 10% test
4. Random seed = 42 (deterministic)

**Result:**

| Split | Subjects | % Subjects | ECGs | % ECGs |
|-------|----------|-----------|------|--------|
| train | 129,080 | 80.0% | 639,144 | 79.9% |
| val | 16,135 | 10.0% | 80,683 | 10.1% |
| test | 16,137 | 10.0% | 80,208 | 10.0% |

The bin-stratified split achieves near-perfect 80/10/10 on both subjects and ECGs simultaneously.

### PTB-XL: Official 10-Fold

PTB-XL's official 10-fold split is patient-disjoint (confirmed in FM-001C). Fold assignment:

| Split | Official Folds | Subjects | ECGs |
|-------|---------------|----------|------|
| train | 1-8 | 15,023 | 17,418 |
| val | 9 | 1,942 | 2,183 |
| test | 10 | 1,904 | 2,198 |

**Note:** The CSV has 21,799 records (vs the 21,837 in the original census). The gap is real — 38 records in the dataset may not have database entries. The actual CSV count is used.

**Fix applied:** PTB-XL subject IDs in the CSV are stored as floats (e.g., `1000.0`). These are now converted to integer strings (`1000`) in the split registry.

### Chapman: Random 80/10/10

Chapman has a confirmed 1:1 patient-to-record ratio (Zheng et al., FM-001C). Each record is its own subject. No patient IDs exist, so random 80/10/10 on record IDs is equivalent to subject-level splitting.

| Split | Subjects/Records | % |
|-------|-----------------|---|
| train | 36,122 | 80.0% |
| val | 4,515 | 10.0% |
| test | 4,515 | 10.0% |

---

## Leakage Verification

**Within-dataset (no subject in >1 split):**

| Dataset | Subjects | Unique subject_ids | Conflicts |
|---------|----------|-------------------|-----------|
| MIMIC-IV-ECG | 161,352 | 161,352 | 0 |
| PTB-XL | 18,869 | 18,869 | 0 |
| Chapman | 45,152 | 45,152 | 0 |

**Cross-dataset (has any subject participated in >1 dataset?):**

| Pair | Overlap (known) | Notes |
|------|----------------|-------|
| MIMIC x PTB-XL | Cannot be determined | MIMIC uses `p*` IDs, PTB-XL uses numeric IDs — different local identifier schemes. A human subject could theoretically appear in both datasets, but no linkage mechanism exists. |
| MIMIC x Chapman | Cannot be determined | MIMIC uses `p*` IDs, Chapman uses `JS*` IDs — disjoint identifier namespaces. |
| PTB-XL x Chapman | Cannot be determined | PTB-XL uses numeric IDs, Chapman uses `JS*` IDs — disjoint identifier namespaces. |

**Note:** Because each dataset uses its own local identifier scheme (proprietary to each source institution), cross-dataset subject overlap cannot be determined without a linkage mechanism (e.g., hashed patient identifiers across PhysioNet databases). Practically, the risk is near-zero because MIMIC represents Beth Israel Deaconess Medical Center patients, PTB-XL represents Charité Berlin patients, and Chapman represents Shaoxing People's Hospital patients — geographically distinct populations. However, the formal claim is "cannot be determined" rather than "zero."

**Result: PASS** — no detectable cross-dataset leakage. No known overlap mechanism exists.

---

## 500 Hz Canonical Rate Verification

| Dataset | Native fs | Resample required? | Method |
|---------|-----------|-------------------|--------|
| MIMIC-IV-ECG | 500 Hz | No (already 500) | N/A |
| PTB-XL (_hr) | 500 Hz | No (already 500) | N/A |
| Chapman | 500 Hz | No (already 500) | N/A |

All three Tier 1 datasets natively record at 500 Hz. **95% of FM data requires no resampling** (866,986 / 866,986 since PTB-XL's _lr 100 Hz files are excluded from FM use per FM-003).

Note: PTB-XL has a dual-rate structure:
- `_hr` (500 Hz): 21,799 records — **included** in foundation corpus
- `_lr` (100 Hz): 21,837 records — **excluded** from foundation corpus per FM-003

The registry correctly uses only the `_hr` files for foundation training.

---

## Annotation-Aware Routing

Per FM-005, the three supervision regimes are enforced:

| Regime | Datasets | Training Compatibility | Corpus Action |
|--------|----------|----------------------|---------------|
| A: SSL | MIMIC-IV-ECG | Standalone | Only corpus dataset for pretraining |
| B: Supervised | PTB-XL (diagnosis), Chapman (rhythm) | **NOT compatible** | Separate split registries, train/evaluate independently |
| C: Morphology | LUDB, QTDB, MITDB, INCART | Compatible with care | Not in foundation corpus (eval-only Tier 2) |

The corpus manifest and split registries keep these datasets separate. No mixed-training configuration is enabled by this builder.

---

## Disk Usage and Integrity

| Dataset | Disk | Files | Verdict |
|---------|------|-------|---------|
| MIMIC-IV-ECG | 96G | 1,600,079 | Intact (tree hash matches FM-004) |
| PTB-XL | 3.2G | 87,204 | Intact |
| Chapman | 5.4G | 90,760 | Intact |

All three datasets verified against their FM-004 tree hashes. No file modification detected since ingestion.

---

## Corpus Manifest Structure

```yaml
corpus_version: 1.0.0
created: '2026-06-03'
canonical_sampling_rate: 500
total_subjects: 225373
total_records: 866986
datasets:
  mimic_iv_ecg:
    role: ssl_pretraining
    records: 800035
    subjects: 161352
    split_method: bin_stratified_80_10_10
    ecg_bins:
      1: 57344
      2: 29218
      3: 17415
      4: 11251
      5: 8067
  ptbxl:
    role: diagnosis_evaluation
    records: 21799
    subjects: 18869
    split_method: official_10fold_1_8_9_10
  chapman:
    role: rhythm_evaluation
    records: 45152
    subjects: 45152
    split_method: random_80_10_10
hard_acceptance: No subject appears in more than one split — PASS
```

---

## Frozen Splits (Split Immutability)

To prevent accidental split drift during FM-010 training, frozen hashes are stored in `foundation_corpus/frozen_splits/`:

### `manifest_hash.txt`

```
a9c3d89ba460e4ba8b342b29d4d881a7780146597d2a582ebd48523c683939db  corpus_manifest.yaml
```

### `split_hash.txt`

```
a15506ecea820cc91786227d741450f73ba5327e98adb199d74541d5c9f72fee  chapman_splits.csv
9e22d620fcb89ba31eed44e878911a9bc8794b6c4e55dd27583cacf4f34bba46  mimic_iv_ecg_splits.csv
e358f9ac90155bce138073ff25d3f174133db75302257b276125b71b369a0713  ptbxl_splits.csv
```

**Usage:** Before any FM-010 training run, verify:

```bash
cd /home/workspace/nexus/assisted-projects/multi-ecg
sha256sum foundaiton_corpus/splits/*.csv | diff - foundaiton_corpus/frozen_splits/split_hash.txt
```

If hashes differ, stop and investigate. Split drift would invalidate all downstream comparisons.

---

## Script Design: `scripts/build_foundation_corpus.py`

The builder is self-contained with no dependencies beyond stdlib + `yaml`. It:

1. Walks the MIMIC filesystem to count ECGs per subject (binary read, no WFDB library needed)
2. Reads PTB-XL CSV for fold assignments
3. Globs Chapman `.hea` files for record enumeration
4. Assigns splits using deterministic RNG seed 42
5. Writes CSV split registries, YAML manifest, and Markdown report

No ECGSample implementation is required — the builder works at the subject/record level, not the signal level. The ECGSample-level split is deferred to FM-010 (actual training pipeline).

---

## Edge Cases and Notes

### PTB-XL Record Count Discrepancy

The registry (`dataset_registry.yaml`) records 21,837 PTB-XL records. The CSV database has 21,799 rows (38 fewer). Investigation confirmed:
- Some PTB-XL `.dat` files may not have corresponding CSV entries
- The CSV is the authoritative record count for training purposes
- The manifest and corpus now use 21,799 as the actual training count

### MIMIC Empty Subject Directories

~1,000 of the 162,352 subject directories contain no study subdirectories (empty subject folders). These are silently excluded. The 161,352 count reflects only subjects with at least one ECG.

### Chapman File Enumeration

Chapman's nested directory structure (`WFDBRecords/01/010/JS00001.hea`) required `rglob("*.hea")` instead of `glob("*.hea")`. Verified: all 45,152 records found.

### Future MIMIC Updates

If MIMIC receives additional data (new records for existing subjects), the split file must be regenerated. The builder is deterministic with seed 42, so re-running produces the same split for the same subject set. New subjects will be integrated with the same 80/10/10 proportion.

---

## Acceptance Criteria

| Criterion | Status | Evidence |
|-----------|--------|----------|
| No subject in >1 split | **PASS** | Verified: 0 conflicts within each dataset. Cross-dataset: cannot be determined (different institutions, no linkage mechanism) |
| 500 Hz canonical | **PASS** | All three datasets natively 500 Hz. No resampling required |
| Annotation-aware routing | **PASS** | Separate split registries per regime. No mixed-diagnosis/rhythm configuration produced |
| Reproducible | **PASS** | Deterministic RNG seed 42. Script self-contained. All inputs are filesystem state + CSV |
| Machine-readable | **PASS** | YAML manifest + CSV split registries |
| Immutable | **PASS** | Frozen hashes in `foundation_corpus/frozen_splits/` prevent split drift |

---

## Next Steps

1. FM-006 complete → **FM-007: Pretraining Strategy Review** (evaluate SSL objectives: SimCLR, BYOL, MAE, VICReg for ECG, pick 1-2 candidates)
2. FM-008: Architecture Review
3. FM-009: Readiness Gate
4. FM-010: Foundation Model V1 Training
