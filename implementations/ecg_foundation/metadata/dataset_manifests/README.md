# Dataset Manifests — FM-004 Deliverable

## Purpose

Machine-readable dataset manifests for reproducible data provenance. Each manifest records:

- **Identity** — dataset name, version, source, license, citation
- **Content** — records, subjects, leads, fs, duration, format
- **Annotations** — available types, conventions, reliability
- **Filesystem** — path, file count, disk usage, tree hash (integrity check)
- **Governance** — usage restrictions, leakage risk, splitting requirements

All manifests are secondary to `metadata/dataset_registry.yaml`, which remains the single source of truth for cross-dataset metadata. Manifests add filesystem-level detail and governance context.

## Schema

```yaml
dataset:                  # short name matching dataset_registry.yaml
full_name:                # human-readable name
version:                  # dataset version
ingestion_date:           # when data was downloaded
ingestion_status:         # complete / in_progress
tier:                     # 1 (foundation) | 2 (eval) | 3 (research) | 4 (archived)
role:                     # dataset role per FM-001 taxonomy
foundation_ssl:           # true if eligible for self-supervised pretraining
foundation_supervised:    # true if eligible for supervised training
benchmark_only:           # true if eval-only (never in training)
archived:                 # true if removed from active pipeline
source_license:           # original data-use license
physionet_access:         # credentialed | open
citation:                 # academic citation

records:                  # total record count
subjects:                 # subject/patient count (null if unknown)
patient_ids_available:    # boolean
longitudinal:             # boolean / limited
official_splits:          # boolean
leads:                    # list of lead names
primary_lead:             # default lead for analysis
fs:                       # native sampling rate (Hz)
duration_seconds:         # recording duration
format:                   # file format

annotations:              # per-annotation-type detail
disk_usage:               # filesystem size
file_count:               # total file count
tree_hash:                # sha256 of (sorted filename + size) pairs
filesystem_path:          # relative path from project root
loader:                   # loader module path (null if not built)

governance:
  source:                 # URL / data source
  data_use_agreement:     # required / open
  usage_restrictions:     # allowed use cases
  patient_leakage_risk:   # low / medium / high

notes:                    # free-form notes
```

## Tree Hash

The `tree_hash` is a SHA-256 hash computed over the sorted list of all relative file paths and their sizes (in bytes), truncated to 16 hex characters. This provides:

- **Integrity verification** — detect file additions, deletions, or modifications
- **Lightweight** — no byte-level hashing of every file (impractical for MIMIC at 1.6M files)
- **Reproduceable** — any user can verify with `find $dir -type f -printf '%P %s\n' | sort | sha256sum`

## Usage

Manifests are consumed by:

1. **ECGSample.provenance** — the `provenance` dict seeds dataset, license, version from the manifest
2. **ECGSample.original_fs** — provenance field distinguishing native from resampled rate
3. **Dataset loading** — confirms expected vs actual filesystem state before loading
4. **Reproducibility audits** — any researcher can verify exact dataset state

## Datasets

| Manifest | Tier | Role | Records | FM SSL | FM Sup | Disk | Status |
|----------|------|------|---------|--------|--------|------|--------|
| mimic_iv_ecg | 1 | foundation_pretraining | 800,035 | ✅ | — | 96G | Complete |
| ptbxl | 1 | primary_supervised_benchmark | 21,837 | — | ✅ | 3.2G | Complete |
| chapman | 1 | secondary_supervised_benchmark | 45,152 | — | ✅ | 5.4G | Complete |
| ludb | 2 | delineation_benchmark | 200 | — | — | 34M | Complete |
| qtdb | 2 | delineation_benchmark | 105 | — | — | 86M | Complete |
| mitdb | 2 | external_beat_benchmark | 48 | — | — | 107M | Complete |
| incart | 2 | external_beat_benchmark | 75 | — | — | 796M | Complete |
| ptb | 3 | diagnosis_benchmark | 549 | — | — | 1.7G | Complete |
| cpsc2020 | 3 | arrhythmia_benchmark | 43,101 | — | — | 11G | Complete |
| but_pdb | 3 | pwave_benchmark | 50 | — | — | 7.8M | Complete |
| isp | 4 | excluded_fm_v1 | 475 | — | — | 58M | Complete |
