# Dataset Versioning

Biomedical research becomes irreproducible once datasets change. This directory tracks dataset versions with integrity hashes.

## Version Schema

```yaml
dataset_id: mimic-iv-ecg
version: "1.0"
date_acquired: 2026-01-15
source: https://physionet.org/content/mimiciv-ecg/
integrity:
  file_count: 1170000
  total_size_gb: 70
  tree_hash: sha256:abc123...
splits:
  train: 
    subjects: 129080
    records: 639144
    split_hash: sha256:def456...
  val:
    subjects: 16135
    records: 80683
    split_hash: sha256:ghi789...
  test:
    subjects: 16137
    records: 80208
    split_hash: sha256:jkl012...
```

## Registry

Maintain a version registry at `datasets/versions/registry.yaml` tracking all known versions of each dataset.

If needed, integrate with DVC, LakeFS, or Git-LFS for production-scale versioning.
