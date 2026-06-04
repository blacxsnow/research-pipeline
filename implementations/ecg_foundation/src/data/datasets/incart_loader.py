from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import wfdb

from src.data.ecg_record import (
    BeatAnnotations,
    DiagnosisLabels,
    ECGRecord,
    RecordAvailability,
    SignalMetadata,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

INCART_PATH = Path(os.environ.get(
    "INCART_PATH",
    "/home/workspace/nexus/assisted-projects/multi-ecg/database/incartdb",
))

# ---------------------------------------------------------------------------
# Record list (75 records)
# ---------------------------------------------------------------------------

INCART_RECORDS: list[str] = [f"I{i:02d}" for i in range(1, 76)]

# ---------------------------------------------------------------------------
# Beat symbol mapping to AHA7
# ---------------------------------------------------------------------------

INCART_TO_AHA7: dict[str, int] = {
    'N': 0,  # Normal
    'V': 1,  # PVC
    'A': 4,  # Atrial premature
    'R': 0,  # RBBB → Normal group
    'F': 2,  # Fusion
    'j': 6,  # Nodal escape → Other
    'S': 4,  # Supraventricular premature
    'Q': 5,  # Unclassifiable
}

# Symbols to exclude (non-beat)
EXCLUDE_SYMBOLS = {'+', 'B', 'n'}

# ---------------------------------------------------------------------------
# Diagnosis parsing
# ---------------------------------------------------------------------------

def _parse_diagnosis_file(path: str | os.PathLike) -> dict[str, str]:
    """Parse files-patients-diagnoses.txt into {record_id: diagnosis}."""
    diagnosis_map = {}
    
    with open(path, 'r') as f:
        lines = f.readlines()
    
    current_records = []
    current_diagnosis_lines = []
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        
        if line.startswith('patient '):
            # Save previous patient
            for rid in current_records:
                if current_diagnosis_lines:
                    diagnosis_map[rid] = ' '.join(current_diagnosis_lines)
            current_records = []
            current_diagnosis_lines = []
        elif all(part.startswith('I') and len(part) == 3 and part[1:].isdigit() 
                 for part in line.split() if part):
            # Line contains only record IDs (e.g., "I01 I02" or "I03 I04 I05")
            current_records.extend(line.split())
        else:
            # Diagnosis line
            current_diagnosis_lines.append(line)
    
    # Save last patient
    for rid in current_records:
        if current_diagnosis_lines:
            diagnosis_map[rid] = ' '.join(current_diagnosis_lines)
    
    return diagnosis_map


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def list_records(incart_path: str | os.PathLike = INCART_PATH) -> list[str]:
    return list(INCART_RECORDS)


def list_records_with_availability(
    incart_path: str | os.PathLike = INCART_PATH,
) -> dict[str, RecordAvailability]:
    avail = {}
    for rid in INCART_RECORDS:
        avail[rid] = RecordAvailability(
            has_r_peaks=True,
            has_beat_labels=True,
            has_rhythm_labels=False,
        )
    return avail


def load_record(
    record_id: str,
    incart_path: str | os.PathLike = INCART_PATH,
) -> ECGRecord:
    path = os.path.join(os.fspath(incart_path), record_id)

    sig, info = wfdb.rdsamp(path)
    signal = sig.T

    lead_names = list(info["sig_name"])
    fs = int(info["fs"])
    num_samples = sig.shape[0]
    duration = num_samples / fs
    primary_lead = "II" if "II" in lead_names else lead_names[0]

    metadata = SignalMetadata(
        lead_names=lead_names,
        signal_length=num_samples,
        duration_seconds=duration,
        source_fs=fs,
        primary_lead=primary_lead,
    )

    # Read annotations
    ann = wfdb.rdann(path, "atr")
    beat_anns, r_peaks_arr = _parse_annotations(ann)

    # Create per-lead dicts
    r_peaks: dict[str, np.ndarray] = {lead: r_peaks_arr for lead in lead_names}
    beat_annotations: dict[str, BeatAnnotations] = {
        lead: beat_anns for lead in lead_names
    }

    # Parse diagnosis
    diagnosis_map = _parse_diagnosis_file(
        os.path.join(os.fspath(incart_path), "files-patients-diagnoses.txt")
    )
    diagnosis = None
    if record_id in diagnosis_map:
        diag_str = diagnosis_map[record_id]
        diagnosis = DiagnosisLabels(
            codes=[diag_str],
            values=np.array([1.0], dtype=np.float32),
            source_system="INCART",
        )

    return ECGRecord(
        signal=signal,
        sampling_rate=fs,
        metadata=metadata,
        dataset_name="incartdb",
        record_id=record_id,
        availability=RecordAvailability(
            has_r_peaks=True,
            has_beat_labels=True,
            has_rhythm_labels=False,
            has_diagnosis=diagnosis is not None,
        ),
        r_peaks=r_peaks,
        beat_annotations=beat_annotations,
        diagnosis=diagnosis,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_annotations(ann) -> tuple[BeatAnnotations, np.ndarray]:
    """Parse INCART beat annotations into BeatAnnotations."""
    symbols = list(ann.symbol)
    samples = np.array(ann.sample, dtype=np.int64)

    # Filter to beat symbols only
    beat_mask = np.array([s in INCART_TO_AHA7 for s in symbols], dtype=bool)
    beat_samples = samples[beat_mask]
    beat_symbols = [s for s in symbols if s in INCART_TO_AHA7]

    # Map to AHA7 labels
    labels = np.array([INCART_TO_AHA7[s] for s in beat_symbols], dtype=np.int64)

    beat_anns = BeatAnnotations(
        peaks=beat_samples,
        labels=labels,
        label_schema="AHA7",
    )

    return beat_anns, beat_samples
