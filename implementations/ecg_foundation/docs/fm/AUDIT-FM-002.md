# FM-002: ECGSample Specification

**Status:** Complete (design only — no implementation)
**Date:** 2026-06-03
**Prerequisite:** FM-001 (Dataset Census — Closed), FM-001B (Registry — v3.1), FM-001C (Patient Leakage Audit — Closed)

---

## Objective

Design the canonical ECG sample object for the foundation-model pipeline. This object must represent any ECG record from any dataset in a unified format, before any sampling rate decisions (FM-003) or model implementation (FM-006+).

**Key constraint:** Design only. No implementation until FM-003 (Sampling Rate Audit) and FM-004 (Dataset Governance) are complete.

---

## Design

### `ECGSample` — Frozen Dataclass

```python
@dataclass(frozen=True)
class ECGSample:
    signal: np.ndarray          # shape (n_leads, n_samples), float32
    fs: int                     # current working sampling rate (Hz)
    original_fs: int            # native acquisition rate before any resampling
    lead_names: list[str]       # e.g. ["I", "II", "III", ...]

    dataset: str                # e.g. "mimic_iv_ecg", "ptbxl", "chapman"
    record_id: str              # unique within dataset

    subject_id: str | None = None   # optional per FM-001C
    study_id: str | None = None     # optional (MIMIC longitudinal)
    record_time: str | None = None  # acquisition timestamp for temporal tasks

    provenance: dict = field(default_factory=dict)  # governance, license, version
    labels: dict = field(default_factory=dict)      # label containers
    metadata: dict = field(default_factory=dict)     # demographics, recording details
```

### Field Rationale

| Field | Always Present? | Source | Rationale |
|-------|----------------|--------|-----------|
| `signal` | Yes | Loader output (ECGRecord.signal) | Raw signal, (leads, time), float32. No preprocessing applied. |
| `fs` | Yes | ECGRecord.sampling_rate (may be resampled) | Current working sampling rate. After FM-003, resampled to 500 Hz canonical. |
| `original_fs` | Yes | Loader output (ECGRecord.sampling_rate) | Native acquisition rate before any resampling. Critical for provenance when resampled/upsampled/augmented signals coexist. |
| `lead_names` | Yes | Loader output (ECGRecord.metadata.lead_names) | Canonical lead ordering per dataset. FM-003 will need this for standardization. |
| `dataset` | Yes | Hard-coded per loader | Tracks provenance. Used for dataset-specific routing (e.g., ISP abs vs signed R-peak). |
| `record_id` | Yes | Loader output (ECGRecord.record_id) | Unique within dataset. Used for caching, checkpoint tracking, reproducibility. |
| `subject_id` | Optional | FM-001C finding | Some datasets have it (MIMIC: 161k subjects, PTB-XL: 18.9k patients), some don't (Chapman: none). Must be optional. |
| `study_id` | Optional | MIMIC-specific | MIMIC has study_id per ECG (800k unique studies). May be useful for longitudinal tasks. |
| `record_time` | Optional | Loader metadata | Acquisition timestamp for temporal/longitudinal tasks. MIMIC has `ecg_time` column. PTB-XL may have it. Chapman does not. |
| `provenance` | Optional | Constructed | Governance metadata: license, dataset version, source file path. Becomes critical in FM-004. |
| `labels` | Optional | Varies by dataset | Flexible container for all label types. See below. |
| `metadata` | Optional | Varies by dataset | Demographics, recording details, any dataset-specific extra data. |

### Labels Structure

The `labels` dict is intentionally flexible to accommodate the wide variety of label types across datasets. Each label type has a well-defined schema (from `DATA_MODEL.md`):

```python
labels = {
    # Diagnosis — PTB-XL (SCP codes), Chapman (SNOMED), PTB (binary MI), LUDB (free-text)
    "diagnosis": DiagnosisLabels(codes, values, source_system),

    # Rhythm — PTB-XL, Chapman, LUDB, MITDB
    "rhythm": list[str],

    # R-peaks — LUDB, QTDB, MITDB, INCART, ISP
    "r_peaks": np.ndarray,         # (n_peaks,) sample indices, all leads combined

    # Beat classifications — MITDB, INCART, QTDB
    "beat_labels": BeatAnnotations(peaks, labels, label_schema),

    # Delineation — LUDB, QTDB, ISP
    "delineation": Delineation(p_onset, ..., t_offset),

    # Any future label type — extensible
    "atrial_activity": ...,
    "pacemaker_spikes": ...,
}
```

**Key design choice:** Labels are stored as-is from loaders, with no standardization. Standardization is the responsibility of the target generator during training, not the data representation.

### Provenance Structure

Provenance tracks the governance metadata needed for FM-004 (Dataset Governance) and reproducibility. Separated from metadata because it pertains to the dataset, not the recording.

```python
provenance = {
    "dataset": "mimic_iv_ecg",       # key into dataset_registry.yaml
    "license": "PhysioNet Restricted",
    "version": "1.0",
    "source_file": "files/p1000/p10000032/s40689238/40689238.hea",
    "downloaded": "2026-06-03",
    "checksum": "...",                # optional, for data integrity
}
```

### Metadata Structure

Flexible dict for any additional per-record information:

```python
metadata = {
    # Demographics (when available)
    "age": 65,
    "sex": "Male",
    "height": 175,
    "weight": 82,

    # Recording details
    "device": "GE Marquette MAC 5500",
    "recording_date": "2020-03-15",
    "recording_location": "ED",

    # Dataset-specific
    "strat_fold": 5,           # PTB-XL
    "reporting_physician": "...", # PTB-XL

    # Signal quality (future)
    "noise_level": 0.02,
    "lead_quality": {...},
}
```

---

## Relationship to Existing Classes

### `ECGRecord` (existing) → `ECGSample` (new)

| Aspect | ECGRecord (current) | ECGSample (proposed) |
|--------|--------------------|---------------------|
| **Role** | Loader output format | FM pipeline canonical object |
| **Mutability** | Mutable | Frozen (immutable) |
| **Subject ID** | Not present | Optional (FM-001C finding) |
| **Record time** | Not present | Optional (temporal tasks) |
| **Original fs** | Not present | Separate `original_fs` for provenance tracking |
| **Labels** | Fixed fields per type | Flexible dict |
| **Metadata** | Fixed `SignalMetadata` | Flexible dict + merged SignalMetadata |
| **Provenance** | Not present | Separated `provenance` dict (governance) |
| **Validation** | Enforces consistency | Minimal (shape, type checks only) |
| **Planned use** | All existing pipelines | FM pretraining + downstream eval |

### Conversion: `ECGRecord` → `ECGSample`

All loaders emit `ECGRecord`. A dedicated adapter function converts to `ECGSample`:

```python
def ecgrecord_to_ecgsample(
    rec: ECGRecord,
    record_time: str | None = None,
    target_fs: int | None = None,
) -> ECGSample:
    labels = {}
    if rec.delineation is not None:
        labels["delineation"] = rec.delineation
    if rec.r_peaks is not None:
        labels["r_peaks"] = rec.r_peaks
    if rec.beat_annotations is not None:
        labels["beat_labels"] = rec.beat_annotations
    if rec.rhythm_labels is not None:
        labels["rhythm"] = rec.rhythm_labels
    if rec.diagnosis is not None:
        labels["diagnosis"] = rec.diagnosis

    metadata = {
        "signal_length": rec.metadata.signal_length,
        "duration_seconds": rec.metadata.duration_seconds,
        "primary_lead": rec.metadata.primary_lead,
        "source_fs": rec.metadata.source_fs,
    }
    original_fs = rec.sampling_rate
    working_fs = target_fs if target_fs is not None else original_fs
    provenance = {
        "dataset": rec.dataset_name,
        "original_fs": original_fs,
        "working_fs": working_fs,
    }

    return ECGSample(
        signal=rec.signal,
        fs=rec.sampling_rate,     # may be resampled
        original_fs=original_fs,  # native acquisition rate
        lead_names=rec.metadata.lead_names,
        dataset=rec.dataset_name,
        record_id=rec.record_id,
        record_time=record_time,
        provenance=provenance,
        labels=labels,
        metadata=metadata,
    )
```

**Important:** This conversion is NOT yet implemented. It will be implemented after FM-004 (Dataset Governance). Loaders continue to return ECGRecord. New loaders (e.g., MIMIC) should also emit ECGRecord — the adapter pattern maintains a single loader interface.

---

## Validation Rules

```python
def __post_init__(self):
    assert self.signal.ndim == 2, \
        f"signal must be 2D (leads, time), got {self.signal.ndim}D"
    assert self.fs > 0, f"fs must be positive, got {self.fs}"
    assert self.original_fs > 0, f"original_fs must be positive, got {self.original_fs}"
    assert self.signal.shape[0] == len(self.lead_names), \
        f"signal leads ({self.signal.shape[0]}) != len(lead_names) ({len(self.lead_names)})"
    assert len(self.dataset) > 0, "dataset must be non-empty"
    assert len(self.record_id) > 0, "record_id must be non-empty"
```

No availability enforcement — the ECGSample simply holds what it has. Downstream components check for label presence.

---

## Integration Points

### FM-003: Sampling Rate Audit

ECGSample.fs is the **original** sampling rate. FM-003 will analyze all 6 conflicting rates across 11 datasets and recommend a normalization strategy. Once decided, ECGSample may gain a `target_fs` field (deferred to FM-003).

### FM-004: Dataset Governance

ECGSample needs license and provenance tracking. The `dataset` field acts as a key into the Dataset Registry. FM-004 will formalize how ECGSample interacts with governance.

### FM-005: Annotation Convention Audit

ECGSample.labels stores annotations as-is from loaders. FM-005 will audit annotation conventions (e.g., R-peak signed vs abs, diagnosis ontology mappings) and may influence how labels are standardized during target generation.

### FM-006: Foundation Benchmark Suite

ECGSample is the input representation for all downstream evaluation tasks. Benchmarks will convert from ECGSample to task-specific inputs.

### FM-007+: Pretraining, Architecture, Training

ECGSample is the data representation that flows through the entire FM pipeline. It should be stable before any model development begins.

---

## Open Design Questions (Deferred to FM-003)

1. **Should ECGSample store target_fs alongside fs?**
   - After FM-003 decides a normalization strategy, ECGSample may gain a `target_fs` or `resampled` field. For now, only original fs is stored.

2. **Should lead_names be standardized?**
   - Currently each dataset has its own casing (e.g., "I" vs "i", "aVR" vs "avr"). FM-003 may recommend standardization.

3. **Should signal quality metadata be mandatory?**
   - Not needed for v1. May be added later for filtering low-quality recordings.

---

## Future Multimodal Extension (Schema Planning Only)

No implementation. The ECGSample design reserves space for future multimodal integration:

- **`labels["diagnosis"]`** works today for PTB-XL / Chapman SCP codes.
- Future MIMIC integration may add linked modalities: **ECG waveform + ECG report text + hospital diagnoses + labs + medications**.
- Rather than embedding all data in ECGSample, multimodal data should be stored as **references** (e.g., `metadata["mimic_stay_id"]`, `metadata["mimic_hadm_id"]` keys linking to MIMIC-IV Clinical Database tables).
- This design allows the foundation model to scale to multimodal inputs without schema changes.

## Recommendations

1. **Do NOT implement ECGSample yet.** Wait for FM-003 (Sampling Rate) to complete — it may add fields.
2. **Do NOT modify existing loaders.** They continue to return ECGRecord.
3. **All loaders emit ECGRecord; convert via adapter.** No loader should bypass ECGRecord. A single loader interface (ECGRecord → adapter → ECGSample) is cleaner than introducing a second loader paradigm.
4. **Proceed to FM-003: Sampling Rate Audit** — decide fs normalization before finalizing ECGSample.
