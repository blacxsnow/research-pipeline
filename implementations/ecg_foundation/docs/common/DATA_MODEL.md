# Data Model

This document is the canonical schema for all data flowing through the system.

## Core Data Classes

### `SignalMetadata`
```
lead_names: list[str]         — e.g. ["MLII", "V1"]
signal_length: int             — samples
duration_seconds: float        — signal_length / source_fs
source_fs: int                 — original sampling rate (Hz)
primary_lead: str              — default lead, must be in lead_names
```
*Owned by: Loader. Created during load.*

### `BeatAnnotations` (frozen)
```
peaks: np.ndarray              — (n,) sample indices, sorted ascending
labels: np.ndarray             — (n,) int-coded class per beat
label_schema: str              — key into BEAT_SCHEMA_REGISTRY
```
*Validation: peaks.shape == labels.shape, sorted, non-empty.*

### `Delineation` (frozen)
```
p_onset     np.ndarray  — (n_beats,) sample indices
p_peak      np.ndarray
p_offset    np.ndarray
qrs_onset   np.ndarray
r_peak      np.ndarray
qrs_offset  np.ndarray
t_onset     np.ndarray
t_peak      np.ndarray
t_offset    np.ndarray
```
*Validation: all same length, per-beat monotonic (negative values = missing).*

### `DiagnosisLabels` (frozen)
```
codes: list[str]               — diagnostic statement codes
values: np.ndarray             — (n_codes,) float32 (0–1 or 0–100)
source_system: str             — key into DIAGNOSIS_SCHEMA_REGISTRY
normalized_codes: list[str]|None — reserved for future unified ontology
```
*Validation: codes unique, lengths match, source_system non-empty.*

### `RecordAvailability` (mutable)
```
has_r_peaks: bool
has_beat_labels: bool
has_rhythm_labels: bool
has_delineation: bool
has_diagnosis: bool
```
*Validation: at least one field True.*

### `ECGRecord` (mutable)
```
signal: np.ndarray             — (leads, time) float32
sampling_rate: int
metadata: SignalMetadata
dataset_name: str
record_id: str
availability: RecordAvailability

r_peaks: dict[str, np.ndarray] | None            — lead → (n,) sample indices
beat_annotations: dict[str, BeatAnnotations] | None  — lead → BeatAnnotations
delineation: dict[str, Delineation] | None        — lead → Delineation
rhythm_labels: list[str] | None
diagnosis: DiagnosisLabels | None
```
*Validation: signal.ndim==2, metadata.signal_length==signal.shape[-1],
availability flags consistent with populated fields.*

## Registry Classes

### `LabelOntology` (frozen)
```
name: str
description: str
classes: tuple[str, ...]           — ordered, no duplicates
source_datasets: tuple[str, ...]   — which datasets use this ontology
label_quality: Literal["gold", "silver", "weak"]
is_multilabel: bool
```

### `TaskDefinition` (frozen)
```
name: str
output_type: Literal["per_sample", "per_beat", "per_sequence", "delineation_map"]
loss_fn: str
metrics: tuple[str, ...]
evaluation_protocol: str      — key into EVALUATION_REGISTRY
head_type: str                — class name for model head
requires_availability: str    — field on RecordAvailability
```

### `DatasetCapabilities` (frozen, documentation only)
```
r_peaks, beat_labels, rhythm_labels, delineation, diagnosis: bool
lead_count: int
sampling_rates: tuple[int, ...]
patient_count, record_count: int
citation: str
```

### `DatasetTaskMatrixEntry` (frozen, documentation only)
```
dataset_name: str
supported_tasks: tuple[str, ...]
partial_records_note: str
```

## Ownership Boundaries

| Component | Owns |
|-----------|------|
| **Loader** | ECGRecord creation from raw files |
| **ECGDataset** | Collation + batching |
| **LossRouter** | Per-sample loss routing (via availability) |
| **Encoder + Heads** | Computations, parameters |
| **EvaluationRegistry** | Metric computation |
| **TargetGenerator** | Label → target tensor conversion |
| **DatasetCapabilities** | Documentation only |
