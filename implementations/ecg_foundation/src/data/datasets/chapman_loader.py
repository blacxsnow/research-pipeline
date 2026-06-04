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

CHAPMAN_PATH = Path(os.environ.get(
    "CHAPMAN_PATH",
    "/home/workspace/nexus/assisted-projects/multi-ecg/database/chapman",
))

# ---------------------------------------------------------------------------
# SNOMED code mapping
# ---------------------------------------------------------------------------

def _load_snomed_map(chapman_path: str | os.PathLike) -> dict[str, str]:
    """Load SNOMED code to acronym mapping."""
    csv_path = os.path.join(os.fspath(chapman_path), "ConditionNames_SNOMED-CT.csv")
    if not os.path.exists(csv_path):
        return {}
    
    mapping = {}
    with open(csv_path, 'r') as f:
        header = f.readline()  # Skip header
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 3:
                acronym = parts[0]
                snomed_code = parts[2]
                mapping[snomed_code] = acronym
    return mapping

# ---------------------------------------------------------------------------
# Record discovery
# ---------------------------------------------------------------------------

def _discover_records(chapman_path: str | os.PathLike) -> list[str]:
    """Discover all Chapman records."""
    records = []
    wfdb_dir = os.path.join(os.fspath(chapman_path), "WFDBRecords")
    
    for root, dirs, files in os.walk(wfdb_dir):
        for f in files:
            if f.endswith('.hea'):
                # Get relative path from WFDBRecords
                rel_path = os.path.relpath(os.path.join(root, f), wfdb_dir)
                record_id = rel_path.replace('.hea', '')
                records.append(record_id)
    
    return sorted(records)

# Cache
CHAPMAN_RECORDS: list[str] = []

def _init_records():
    global CHAPMAN_RECORDS
    if not CHAPMAN_RECORDS:
        CHAPMAN_RECORDS = _discover_records(CHAPMAN_PATH)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def list_records(chapman_path: str | os.PathLike = CHAPMAN_PATH) -> list[str]:
    _init_records()
    return list(CHAPMAN_RECORDS)


def list_records_with_availability(
    chapman_path: str | os.PathLike = CHAPMAN_PATH,
) -> dict[str, RecordAvailability]:
    _init_records()
    avail = {}
    for rid in CHAPMAN_RECORDS:
        avail[rid] = RecordAvailability(
            has_r_peaks=False,
            has_beat_labels=False,
            has_rhythm_labels=True,
            has_diagnosis=True,
        )
    return avail


def load_record(
    record_id: str,
    chapman_path: str | os.PathLike = CHAPMAN_PATH,
) -> ECGRecord:
    wfdb_dir = os.path.join(os.fspath(chapman_path), "WFDBRecords")
    path = os.path.join(wfdb_dir, record_id)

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

    # Parse diagnosis from .hea comments
    diagnosis, rhythm_labels = _parse_diagnosis(path + ".hea")

    return ECGRecord(
        signal=signal,
        sampling_rate=fs,
        metadata=metadata,
        dataset_name="chapman",
        record_id=record_id,
        availability=RecordAvailability(
            has_r_peaks=False,
            has_beat_labels=False,
            has_rhythm_labels=len(rhythm_labels) > 0,
            has_diagnosis=diagnosis is not None,
        ),
        rhythm_labels=rhythm_labels if rhythm_labels else None,
        diagnosis=diagnosis,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

# Rhythm codes from CHAPMAN_SNOMED ontology
RHYTHM_CODES = {'SR', 'AFIB', 'AF', 'ST', 'SB', 'SVT', 'AT', 'AVNRT', 'AVRT', 'SA', 'SAAWR'}

def _parse_diagnosis(hea_path: str) -> tuple[DiagnosisLabels | None, list[str]]:
    """Parse diagnosis from Chapman .hea file comments."""
    if not os.path.exists(hea_path):
        return None, []
    
    dx_codes = []
    with open(hea_path, 'r') as f:
        for line in f:
            if 'Dx:' in line:
                codes_str = line.split('Dx:')[1].strip()
                dx_codes = [c.strip() for c in codes_str.split(',') if c.strip()]
                break
    
    if not dx_codes:
        return None, []
    
    # Extract rhythm labels
    rhythm_labels = [code for code in dx_codes if code in RHYTHM_CODES]
    
    # Create diagnosis labels
    diagnosis = DiagnosisLabels(
        codes=dx_codes,
        values=np.ones(len(dx_codes), dtype=np.float32),
        source_system="CHAPMAN_SNOMED",
    )
    
    return diagnosis, rhythm_labels
