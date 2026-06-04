from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetCapabilities:
    r_peaks: bool = False
    beat_labels: bool = False
    rhythm_labels: bool = False
    delineation: bool = False
    diagnosis: bool = False

    lead_count: int = 12
    sampling_rates: tuple[int, ...] = ()
    patient_count: int = 0
    record_count: int = 0
    citation: str = ""


# Static per-dataset capabilities (documentation / reporting only — never for training)
DATASET_CAPABILITIES: dict[str, DatasetCapabilities] = {
    "mitdb": DatasetCapabilities(
        r_peaks=True,
        beat_labels=True,
        rhythm_labels=True,
        lead_count=2,
        sampling_rates=(360,),
        patient_count=47,
        record_count=48,
        citation="MIT-BIH Arrhythmia Database, PhysioNet",
    ),
    "ludb": DatasetCapabilities(
        r_peaks=True,
        rhythm_labels=True,
        delineation=True,
        diagnosis=True,
        lead_count=12,
        sampling_rates=(500,),
        patient_count=200,
        record_count=200,
        citation="Kalyakulina et al., IEEE Access 2020",
    ),
    "qtdb": DatasetCapabilities(
        r_peaks=True,
        beat_labels=True,
        delineation=True,
        lead_count=2,
        sampling_rates=(250,),
        patient_count=105,
        record_count=105,
        citation="Laguna et al., Computers in Cardiology 1997",
    ),
    "ptbxl": DatasetCapabilities(
        rhythm_labels=True,
        diagnosis=True,
        lead_count=12,
        sampling_rates=(100, 500),
        patient_count=18885,
        record_count=21837,
        citation="Wagner et al., Scientific Data 2020",
    ),
    "ptb": DatasetCapabilities(
        diagnosis=True,
        lead_count=12,
        sampling_rates=(1000,),
        patient_count=290,
        record_count=549,
        citation="PTB Diagnostic ECG Database, PhysioNet",
    ),
    "chapman": DatasetCapabilities(
        rhythm_labels=True,
        diagnosis=True,
        lead_count=12,
        sampling_rates=(500,),
        patient_count=10646,
        record_count=10646,
        citation="Zheng et al., Physiol. Meas. 2020",
    ),
}


@dataclass(frozen=True)
class DatasetTaskMatrixEntry:
    dataset_name: str
    supported_tasks: tuple[str, ...]
    partial_records_note: str = ""


DATASET_TASK_MATRIX: dict[str, DatasetTaskMatrixEntry] = {
    "mitdb": DatasetTaskMatrixEntry(
        "mitdb",
        ("r_peak", "beat_classification", "rhythm_classification"),
    ),
    "ludb": DatasetTaskMatrixEntry(
        "ludb",
        ("r_peak", "rhythm_classification", "delineation", "diagnosis"),
        partial_records_note="diagnosis=experimental, label_quality=weak",
    ),
    "qtdb": DatasetTaskMatrixEntry(
        "qtdb",
        ("r_peak", "beat_classification", "delineation"),
        partial_records_note="23 records (sel30–sel52) lack .atr: no beat_classification",
    ),
    "ptbxl": DatasetTaskMatrixEntry(
        "ptbxl",
        ("rhythm_classification", "diagnosis"),
    ),
    "ptb": DatasetTaskMatrixEntry(
        "ptb",
        ("diagnosis",),
    ),
    "chapman": DatasetTaskMatrixEntry(
        "chapman",
        ("rhythm_classification", "diagnosis"),
    ),
}
