from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import wfdb

from src.data.ecg_record import (
    DiagnosisLabels,
    ECGRecord,
    RecordAvailability,
    SignalMetadata,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PTB_PATH = Path(os.environ.get(
    "PTB_PATH",
    "/home/workspace/nexus/assisted-projects/multi-ecg/database/ptb",
))

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PTB_LEADS_STANDARD = [
    "i", "ii", "iii", "avr", "avl", "avf",
    "v1", "v2", "v3", "v4", "v5", "v6",
]

# ---------------------------------------------------------------------------
# Record discovery
# ---------------------------------------------------------------------------

def _discover_records(ptb_path: str | os.PathLike) -> list[str]:
    """Discover all PTB records as 'patientXXX/sXXX_re' format."""
    records = []
    ptb_dir = os.fspath(ptb_path)
    
    for patient_dir in sorted(os.listdir(ptb_dir)):
        if not patient_dir.startswith('patient'):
            continue
        full_path = os.path.join(ptb_dir, patient_dir)
        if not os.path.isdir(full_path):
            continue
        
        for hea_file in sorted(os.listdir(full_path)):
            if hea_file.endswith('.hea'):
                record_id = f"{patient_dir}/{hea_file.replace('.hea', '')}"
                records.append(record_id)
    
    return records

# Cache
PTB_RECORDS: list[str] = []

def _init_records():
    global PTB_RECORDS
    if not PTB_RECORDS:
        PTB_RECORDS = _discover_records(PTB_PATH)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def list_records(ptb_path: str | os.PathLike = PTB_PATH) -> list[str]:
    _init_records()
    return list(PTB_RECORDS)


def list_records_with_availability(
    ptb_path: str | os.PathLike = PTB_PATH,
) -> dict[str, RecordAvailability]:
    _init_records()
    avail = {}
    for rid in PTB_RECORDS:
        avail[rid] = RecordAvailability(
            has_r_peaks=False,
            has_beat_labels=False,
            has_rhythm_labels=False,
            has_diagnosis=True,
        )
    return avail


def load_record(
    record_id: str,
    ptb_path: str | os.PathLike = PTB_PATH,
) -> ECGRecord:
    path = os.path.join(os.fspath(ptb_path), record_id)

    sig, info = wfdb.rdsamp(path)
    signal = sig.T

    lead_names = list(info["sig_name"])
    fs = int(info["fs"])
    num_samples = sig.shape[0]
    duration = num_samples / fs
    primary_lead = "ii" if "ii" in lead_names else lead_names[0]

    metadata = SignalMetadata(
        lead_names=lead_names,
        signal_length=num_samples,
        duration_seconds=duration,
        source_fs=fs,
        primary_lead=primary_lead,
    )

    # Parse diagnosis from .hea comments
    diagnosis = _parse_diagnosis(path + ".hea")

    return ECGRecord(
        signal=signal,
        sampling_rate=fs,
        metadata=metadata,
        dataset_name="ptb",
        record_id=record_id,
        availability=RecordAvailability(
            has_r_peaks=False,
            has_beat_labels=False,
            has_rhythm_labels=False,
            has_diagnosis=diagnosis is not None,
        ),
        diagnosis=diagnosis,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_diagnosis(hea_path: str) -> DiagnosisLabels | None:
    """Parse diagnosis from PTB .hea file comments."""
    if not os.path.exists(hea_path):
        return None
    
    reason = None
    with open(hea_path, 'r') as f:
        for line in f:
            if 'Reason for admission' in line and ':' in line:
                reason = line.split(':', 1)[1].strip()
                break
    
    if not reason or reason == 'n/a':
        return None
    
    # Map to PTB_BINARY classes
    if reason == 'Myocardial infarction':
        code = 'Myocardial Infarction'
    elif reason == 'Healthy control':
        code = 'Healthy'
    else:
        # Other diagnoses — map to closest binary class or skip
        logger.debug("Non-binary diagnosis '%s' in %s", reason, hea_path)
        return None
    
    return DiagnosisLabels(
        codes=[code],
        values=np.array([1.0], dtype=np.float32),
        source_system="PTB_BINARY",
    )
