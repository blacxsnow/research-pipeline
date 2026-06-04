from __future__ import annotations

import ast
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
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

PTBXL_PATH = Path(os.environ.get(
    "PTBXL_PATH",
    "/home/workspace/nexus/assisted-projects/multi-ecg/database/ptbxl",
))

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PTBXL_LEADS = [
    "I", "II", "III", "AVR", "AVL", "AVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]

# Rhythm codes from scp_statements.csv
RHYTHM_CODES = ['SR', 'AFIB', 'STACH', 'SARRH', 'SBRAD', 'PACE', 'SVARR', 'BIGU', 'AFLT', 'SVTAC', 'PSVT', 'TRIGU']

# Mapping from SCP rhythm codes to LUDB_RHYTHM ontology
RHYTHM_MAP = {
    'SR': 'Sinus rhythm',
    'AFIB': 'Atrial fibrillation',
    'STACH': 'Sinus tachycardia',
    'SARRH': 'Sinus arrhythmia',
    'SBRAD': 'Sinus bradycardia',
    'AFLT': 'Atrial flutter',
}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_database(ptbxl_path: str | os.PathLike) -> pd.DataFrame:
    """Load PTBXL database CSV."""
    csv_path = os.path.join(os.fspath(ptbxl_path), "ptbxl_database.csv")
    return pd.read_csv(csv_path)


def _parse_scp_codes(codes_str: str) -> dict[str, float]:
    """Parse SCP codes string to dict."""
    try:
        return ast.literal_eval(codes_str)
    except:
        return {}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def list_records(ptbxl_path: str | os.PathLike = PTBXL_PATH, sampling_rate: int = 100) -> list[str]:
    df = _load_database(ptbxl_path)
    col = 'filename_lr' if sampling_rate == 100 else 'filename_hr'
    return df[col].tolist()


def list_records_with_availability(
    ptbxl_path: str | os.PathLike = PTBXL_PATH,
) -> dict[str, RecordAvailability]:
    df = _load_database(ptbxl_path)
    avail = {}
    for _, row in df.iterrows():
        rid = row['filename_lr']
        avail[rid] = RecordAvailability(
            has_r_peaks=False,
            has_beat_labels=False,
            has_rhythm_labels=True,
            has_diagnosis=True,
        )
    return avail


def load_record(
    record_id: str,
    ptbxl_path: str | os.PathLike = PTBXL_PATH,
    sampling_rate: int = 100,
) -> ECGRecord:
    # Load signal
    if sampling_rate == 100:
        col = 'filename_lr'
    else:
        col = 'filename_hr'
    
    sig, info = wfdb.rdsamp(os.path.join(os.fspath(ptbxl_path), record_id))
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
    
    # Load metadata from CSV
    df = _load_database(ptbxl_path)
    row = df[df[col] == record_id].iloc[0]
    
    # Parse SCP codes
    scp_dict = _parse_scp_codes(row['scp_codes'])
    
    # Extract rhythm labels
    rhythm_labels = []
    for code in scp_dict.keys():
        if code in RHYTHM_MAP:
            rhythm_labels.append(RHYTHM_MAP[code])
    
    # Extract diagnosis labels
    diagnosis_codes = list(scp_dict.keys())
    
    return ECGRecord(
        signal=signal,
        sampling_rate=fs,
        metadata=metadata,
        dataset_name="ptbxl",
        record_id=record_id,
        availability=RecordAvailability(
            has_r_peaks=False,
            has_beat_labels=False,
            has_rhythm_labels=len(rhythm_labels) > 0,
            has_diagnosis=len(diagnosis_codes) > 0,
        ),
        rhythm_labels=rhythm_labels if rhythm_labels else None,
        diagnosis=DiagnosisLabels(
            codes=diagnosis_codes,
            values=np.array([scp_dict[c] for c in diagnosis_codes], dtype=np.float32),
            source_system="SCP",
        ) if diagnosis_codes else None,
    )
