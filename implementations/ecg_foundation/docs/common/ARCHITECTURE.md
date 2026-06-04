# Architecture

## Overview

```
Raw ECG Data (WFDB / .mat / CSV)
    │
    ▼
Dataset Loaders (per-dataset, normalizes to ECGRecord)
    │
    ▼
ECGRecord (unified data container)
    │
    ▼
ECGEncoder (shared backbone, configurable architecture)
    │
    ├──► RPeakHead       → per-sample  (1, T)    r_peak loss
    ├──► BeatHead        → per-beat    (B, K)    cross-entropy
    ├──► RhythmHead      → per-seq     (B, K)    BCE
    ├──► DelineationHead → per-sample  (9, T)    BCE
    └──► DiagnosticHead  → per-seq     (B, K)    BCE
    │
    ▼
LossRouter (per-sample routing via RecordAvailability only)
    │
    ▼
weighted sum → backward
```

## Design Principles

1. **Dataset-agnostic training loop**: The training loop never inspects `dataset_name`. All routing decisions use `RecordAvailability` on each sample.

2. **Normalization inside loaders**: Raw annotation symbols (MIT16, QTDB `()`/`[]`/`t`/`u`) are converted to canonical `Delineation` / `BeatAnnotations` inside each loader. No raw symbols leak upstream.

3. **Ontology-driven heads**: Head output dimensions are determined by `LabelOntology` classes, never hardcoded. Multiple heads of the same type can coexist for different ontologies (e.g., `SCP` head + `CHAPMAN_SNOMED` head).

4. **Frozen configuration objects**: `LabelOntology`, `TaskDefinition`, `DatasetCapabilities`, `DatasetTaskMatrixEntry`, `RPeakTargetConfig` are all `dataclass(frozen=True)`.

5. **Per-record availability**: `RecordAvailability` is the runtime source of truth. `DatasetCapabilities` exists only for documentation/reporting.

## Key Interfaces

### Encoder interface
```python
class ECGEncoder(nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, leads, T)
        # returns (latent_seq, latent_pooled)
        # latent_seq:   (B, C', T')  — for per-sample tasks
        # latent_pooled: (B, C')     — for per-seq tasks
```

### Head interface
```python
class RPeakHead(nn.Module):
    def forward(self, latent_seq: torch.Tensor) -> torch.Tensor:
        # returns (B, 1, T)

class BeatHead(nn.Module):
    def forward(self, latent_seq: torch.Tensor, r_peak_locs: torch.Tensor) -> torch.Tensor:
        # returns (B, n_beats, num_classes)

class DelineationHead(nn.Module):
    def forward(self, latent_seq: torch.Tensor) -> torch.Tensor:
        # returns (B, 9, T)
```

### LossRouter interface
```python
class LossRouter:
    def compute_losses(self, predictions: dict, batch: list[ECGRecord]) -> dict[str, Tensor]:
        # never inspects dataset_name
        # uses sample.availability only
```
