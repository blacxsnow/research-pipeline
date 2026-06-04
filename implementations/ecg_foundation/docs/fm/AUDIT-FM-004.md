# FM-004: Dataset Governance

**Status:** Complete
**Date:** 2026-06-03
**Prerequisite:** FM-003 (Sampling Rate Audit — Accepted)
**Next:** FM-005 (Annotation Convention Audit)

---

## Objective

Build reproducible data provenance for all 11 datasets in the foundation-model pipeline. Each dataset must have a machine-readable manifest recording identity, content, annotations, filesystem integrity, and governance constraints — ensuring any downstream training run can trace exactly which data was used, under what license, and in what state.

---

## Deliverable

### 11 Dataset Manifests

| Manifest | Tier | Role | Records | FM SSL | FM Sup | Disk | Files | Hash | Status |
|----------|------|------|---------|--------|--------|------|------|------|--------|
| `mimic_iv_ecg.yaml` | 1 | foundation_pretraining | 800,035 | ✅ | — | 96G | 1,600,079 | `47386b7c3c2452ac` | Complete |
| `ptbxl.yaml` | 1 | primary_supervised_benchmark | 21,837 | — | ✅ | 3.2G | 87,204 | `371deb98433bf46e` | Complete |
| `chapman.yaml` | 1 | secondary_supervised_benchmark | 45,152 | — | ✅ | 5.4G | 90,760 | `ebbc3574928523b2` | Complete |
| `ludb.yaml` | 2 | delineation_benchmark | 200 | — | — | 34M | 2,806 | `12d1123944af2afe` | Complete |
| `qtdb.yaml` | 2 | delineation_benchmark | 105 | — | — | 86M | 1,133 | `a9756312c7828098` | Complete |
| `mitdb.yaml` | 2 | external_beat_benchmark | 48 | — | — | 107M | 705 | `265f698a8c10572e` | Complete |
| `incart.yaml` | 2 | external_beat_benchmark | 75 | — | — | 796M | 231 | `eaa7c0cd482d6273` | Complete |
| `ptb.yaml` | 3 | diagnosis_benchmark | 549 | — | — | 1.7G | 1,652 | `38eb8c4cc8ecd506` | Complete |
| `cpsc2020.yaml` | 3 | arrhythmia_benchmark | 43,101 | — | — | 11G | 86,388 | `d61c0efc54240d04` | Complete |
| `but_pdb.yaml` | 3 | pwave_benchmark | 50 | — | — | 7.8M | 205 | `5c2455ef99ca9bef` | Complete |
| `isp.yaml` | 4 | excluded_fm_v1 | 475 | — | — | 58M | 952 | `281cefc50e6ae74a` | Complete |

All manifests exist at `metadata/dataset_manifests/`.

---

## Manifest Schema

Each manifest is a YAML file with the following structure:

```yaml
dataset:          # short name (matches dataset_registry.yaml)
full_name:        # human-readable name
version:          # dataset version string
ingestion_date:   # date data was downloaded
ingestion_status: # complete | in_progress
tier:             # 1 (foundation) | 2 (eval) | 3 (research) | 4 (archived)
role:             # dataset role per FM-001 taxonomy
foundation_ssl:   # true if eligible for self-supervised pretraining
foundation_supervised: # true if eligible for supervised training
benchmark_only:   # true if eval-only (never in training)
archived:         # true if removed from active pipeline
source_license:   # original data-use license (e.g., "CC-BY 4.0", "PhysioNet Restricted")
physionet_access: # credentialed | open
citation:         # academic citation

records:          # total record count
subjects:         # subject/patient count (null if unknown)
patient_ids_available: true | false
longitudinal:     # true | false | limited | unknown
official_splits:  # true | false
leads:            # [lead, names, ...]
primary_lead:     # default lead
fs:               # native sampling rate (Hz)
duration_seconds: # recording duration
format:           # WFDB, CSV, etc.

annotations:      # per-annotation-type detail
  r_peaks:
    available: true | false
    convention: signed | abs | null
    reliability: gold | silver | none
# ...

disk_usage:       # "XXG", "YYM"
file_count:       # integer
tree_hash:        # 16-char SHA-256 prefix

filesystem_path:  # relative from project root
loader:           # Python module path (null if not built)
record_id_prefix: # e.g., "ludb_", "isp_"

governance:
  source:               # data source URL
  data_use_agreement:   # required | open
  patient_leakage_risk: # low | medium | high | zero
  usage_restrictions:   # allowed vs prohibited uses

notes: |            # free-form text
```

### Field Rationale

| Field | Purpose | Source |
|-------|---------|--------|
| `dataset` | Key linking to `dataset_registry.yaml` | Hard-coded |
| `version` | Dataset version for provenance | Dataset documentation |
| `ingestion_date` | When data entered local filesystem | Recorded at download time |
| `ingestion_status` | Whether download is complete | Verified vs expected file count |
| `records` | Record count from dataset documentation | dataset_registry.yaml |
| `subjects` | Subject count | FM-001C audit |
| `tree_hash` | Filesystem integrity | SHA-256(sorted relative paths + sizes) |
| `tier` | Dataset tier: 1=foundation, 2=eval, 3=research, 4=archived | Derived from role |
| `foundation_ssl` | Eligible for self-supervised pretraining | Tier 1 = true, others = false |
| `foundation_supervised` | Eligible for supervised training | PTB-XL + Chapman only |
| `benchmark_only` | Eval-only, never in training | All Tier 2/3 except PTB-XL/Chapman |
| `archived` | Removed from active pipeline | ISP only |
| `source_license` | Original data-use license | Individual dataset documentation |
| `physionet_access` | PhysioNet access tier (credentialed/open) | PhysioNet page |
| `annotations` | Per-type availability, convention, reliability | Loader knowledge + prior audits |
| `governance` | License, leakage risk, allowed use | FM-001 / FM-001C audits |

### Tree Hash Computation

The tree hash is a lightweight integrity verification method that avoids byte-level hashing of every file (impractical for MIMIC at 1.6M files):

```bash
find /path/to/dataset -type f -printf '%P %s\n' | sort | sha256sum | cut -c1-16
```

This produces a deterministic hash that changes if any file is added, removed, or modified (since size changes), but does not require reading the full file contents.

---

## Governance Findings

### License Inventory

| Dataset | Source License | PhysioNet Access | Notes |
|---------|---------------|-----------------|-------|
| MIMIC-IV-ECG | PhysioNet Restricted (NIH Data Use Agreement) | credentialed | Most restrictive — requires approved credentialed user application |
| PTB-XL | CC-BY 4.0 (original publication) | credentialed | Original is CC-BY, PhysioNet mirror adds access restriction |
| Chapman | Institutional (Shaoxing People's Hospital) | credentialed | Clinical research agreement, mirrored via PhysioNet |
| LUDB | Institutional (Lobachevsky University) | credentialed | |
| QTDB | Multi-source (MIT-BIH, European ST-T, etc.) | credentialed | Assembled from multiple prior databases |
| MITDB | Institutional (MIT-BIH Arrhythmia Lab) | credentialed | De facto standard benchmark |
| INCART | Institutional (St Petersburg) | credentialed | |
| PTB | Institutional (PTB, Berlin) | credentialed | |
| ISP | PhysioNet Restricted (derived) | credentialed | Derived from PhysioNet ISP data |
| CPSC2020 | Challenge-specific (6 sub-sources) | credentialed | Sub-sources have independent original licenses |
| BUT-PDB | Institutional (Brno University of Technology) | credentialed | |

**Key distinction:** Source license and PhysioNet access are separate concepts. The original data-use license varies (NIH DUA, CC-BY, institutional, challenge-specific), but all datasets require PhysioNet credentialed access. This matters for:
- **Model weight release:** We can only release weights if the training data's source license permits redistribution
- **Dataset redistribution:** Requires individual licensing from each source institution
- **Benchmark publication:** PhysioNet access restriction means results are reproducible only by credentialed users

**Verdict:** All 11 datasets share the same PhysioNet access tier, but source licenses are heterogeneous. The most restrictive license chains determine what can be redistributed (model weights, preprocessed datasets, etc.).

### Dataset Tiering

The manifests formalize the dataset tier system used throughout the project:

| Tier | Category | Datasets | Foundation SSL | Foundation Supervised | Benchmark Only |
|------|----------|----------|---------------|---------------------|----------------|
| 1 | Foundation Pretraining | MIMIC, PTB-XL, Chapman | ✅ (MIMIC) | ✅ (PTB-XL, Chapman) | — |
| 2 | Evaluation | LUDB, QTDB, MITDB, INCART | — | — | ✅ |
| 3 | Research / Secondary | PTB, CPSC2020, BUT-PDB | — | — | ✅ |
| 4 | Archived | ISP | — | — | — |

Foundation eligibility flags make corpus-building trivial: any dataset with `foundation_ssl: true` or `foundation_supervised: true` is eligible for FM training. All others are eval-only.

### Foundation Eligibility Flags

Every manifest now includes:

| Flag | MIMIC | PTB-XL | Chapman | LUDB | QTDB | MITDB | INCART | PTB | CPSC2020 | BUT-PDB | ISP |
|------|-------|--------|---------|------|------|-------|--------|-----|----------|---------|-----|
| `foundation_ssl` | ✅ | — | — | — | — | — | — | — | — | — | — |
| `foundation_supervised` | — | ✅ | ✅ | — | — | — | — | — | — | — | — |
| `benchmark_only` | — | — | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| `archived` | — | — | — | — | — | — | — | — | — | — | ✅ |

Corpus building becomes: select all records from datasets where `foundation_ssl: true` OR `foundation_supervised: true`. All other datasets are held for evaluation only.

### Patient Leakage Risk (from FM-001C)

| Risk Level | Datasets | Action Required |
|------------|----------|-----------------|
| **HIGH** | MIMIC-IV-ECG | Subject-level bin-stratified 80/10/10 split mandatory |
| **ZERO** | PTB-XL | Official 10-fold is patient-disjoint; use official splits |
| **ZERO** | Chapman | 1:1 patient:record confirmed; no repeated ECGs |
| **LOW** | LUDB | 1:1 patient:record |
| **LOW** | QTDB | Partial patient IDs only |
| **LOW** | PTB | Subject directories available; split by subject |
| **LOW** | ISP | 1:1 patient:record |
| **UNKNOWN** | MITDB, INCART, BUT-PDB, CPSC2020 | Subject IDs absent or incomplete |

### Annotation Convention Risks

The manifests flag annotation convention risks per dataset:

| Dataset | R-Peak Convention | Conflict Risk |
|---------|-------------------|---------------|
| LUDB | Signed | — |
| QTDB | Signed | — |
| MITDB | Signed | — |
| INCART | Signed | — |
| ISP | **Abs** | HIGH — conflicts with all other datasets |
| BUT-PDB | Unknown | LOW — exploratory only |
| Others | N/A (no r_peaks) | — |

This is a known risk flagged for FM-005 (Annotation Convention Audit).

---

## Integration with ECGSample

The manifests feed into the ECGSample provenance model:

```python
@dataclass(frozen=True)
class ECGSample:
    signal: np.ndarray
    fs: int                     # current working rate (may be resampled)
    original_fs: int            # native acquisition rate (from manifest.fs)
    lead_names: list[str]
    dataset: str                # key into dataset_registry.yaml
    record_id: str
    subject_id: str | None
    study_id: str | None
    record_time: str | None
    provenance: dict            # seeds from manifest: license, version, source
    labels: dict
    metadata: dict
```

The `provenance` dict is populated at conversion time:

```python
provenance = {
    "dataset": rec.dataset_name,
    "license": manifest["license"],
    "version": manifest["version"],
    "source": manifest["governance"]["source"],
    "original_fs": original_fs,
    "working_fs": working_fs,
}
```

This ensures every ECGSample carries its governance context through the pipeline.

---

## Edge Cases and Notes

### MIMIC-IV-ECG

MIMIC dominates the entire foundation project:

- **Download complete:** 800,035 .hea files confirmed (164,351 prefix directories). Manifest `ingestion_status` updated to `complete`.
- **92.3% of FM pretraining corpus** (800,035 / 867,024). All other datasets combined are <8%.
- **Tree hash stable:** `47386b7c3c2452ac` — verified post-download.
- **Subject splitting:** Highest leakage risk in the project. ~5 ECGs/subject across 161,352 subjects. Bin-stratified 80/10/10 split designed in FM-001C.
- **Governance stance:** Foundation SSL only. No diagnosis labels available.

**Scale shift:** With MIMIC complete, the project is now fundamentally MIMIC-constrained. All FM decisions should optimize for MIMIC → Chapman → PTB-XL → everything else.

### PTB-XL Dual Rate

Two sampling rates in the same dataset. The manifest uses `fs_hr: 500` and `fs_lr: 100` to record both. Per FM-003, the `_lr` (100 Hz) version should be excluded from FM training. The manifest notes this.

### CPSC2020 Heterogeneity

CPSC2020 is a wrapper of 6 sub-sources with different formats, sampling rates, and leads. The manifest records a null `fs` and notes the heterogeneity. A full inventory awaits the CPSC2020 loader.

### BUT-PDB

BUT-PDB is classified as exploratory/future. Manifest created for completeness but this dataset is not integrated into any training pipeline.

---

## Next Steps

1. FM-004 accepted → **FM-005: Annotation Convention Audit** (highest priority — inventory all annotation conventions across datasets)
2. FM-006: Foundation Corpus Builder (deferred until FM-005 complete)
3. Dual-deliverable approach: FM-005 audit document + annotation convention taxonomy for the registry
