from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import wfdb

from src.data.ecg_record import (
    BeatAnnotations,
    Delineation,
    ECGRecord,
    RecordAvailability,
    SignalMetadata,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

QTDB_PATH = Path(os.environ.get(
    "QTDB_PATH",
    "/home/workspace/nexus/assisted-projects/multi-ecg/database/qtdb",
))

# ---------------------------------------------------------------------------
# Record list (105 records)
# ---------------------------------------------------------------------------

QTDB_RECORDS: list[str] = []

def _init_records():
    global QTDB_RECORDS
    if not QTDB_RECORDS:
        hea_files = sorted(Path(QTDB_PATH).glob("sel*.hea"))
        QTDB_RECORDS = [f.stem for f in hea_files]

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def list_records(qtdb_path: str | os.PathLike = QTDB_PATH) -> list[str]:
    _init_records()
    return list(QTDB_RECORDS)


def list_records_with_availability(
    qtdb_path: str | os.PathLike = QTDB_PATH,
) -> dict[str, RecordAvailability]:
    _init_records()
    avail = {}
    for rid in QTDB_RECORDS:
        has_atr = os.path.exists(os.path.join(os.fspath(qtdb_path), f"{rid}.atr"))
        has_q1c = os.path.exists(os.path.join(os.fspath(qtdb_path), f"{rid}.q1c"))

        avail[rid] = RecordAvailability(
            has_r_peaks=has_q1c or has_atr,
            has_beat_labels=has_atr,
            has_rhythm_labels=False,
            has_delineation=has_q1c,
        )
    return avail


def load_record(
    record_id: str,
    qtdb_path: str | os.PathLike = QTDB_PATH,
    expert: int = 1,
) -> ECGRecord:
    path = os.path.join(os.fspath(qtdb_path), record_id)

    sig, info = wfdb.rdsamp(path)
    signal = sig.T

    lead_names = list(info["sig_name"])
    fs = int(info["fs"])
    num_samples = sig.shape[0]
    duration = num_samples / fs
    primary_lead = "MLII" if "MLII" in lead_names else lead_names[0]

    metadata = SignalMetadata(
        lead_names=lead_names,
        signal_length=num_samples,
        duration_seconds=duration,
        source_fs=fs,
        primary_lead=primary_lead,
    )

    # Parse delineation from .q1c or .q2c (sparse — only delineated beats)
    ext = f"q{expert}c"
    delineation = None
    r_peaks_dict: dict[str, np.ndarray] = {}

    if os.path.exists(f"{path}.{ext}"):
        ann = wfdb.rdann(path, extension=ext)
        del_dict, _ = _parse_delineation(ann)
        delineation = del_dict

    # Parse beat annotations from .atr (primary R-peak source — ALL beats)
    beat_annotations = None
    if os.path.exists(f"{path}.atr"):
        ann = wfdb.rdann(path, extension="atr")
        beat_annotations = _parse_beat_annotations(ann, lead_names)
        atr_r_peaks = np.array(ann.sample, dtype=np.int64)
        for lead in lead_names:
            r_peaks_dict[lead] = atr_r_peaks
    else:
        # Fall back to .man for R-peaks (e.g., sel808)
        if os.path.exists(f"{path}.man"):
            ann = wfdb.rdann(path, extension="man")
            r_peak_arr = np.array(ann.sample, dtype=np.int64)
            for lead in lead_names:
                r_peaks_dict[lead] = r_peak_arr

    # Determine availability
    has_r_peaks = len(r_peaks_dict) > 0 and any(len(v) > 0 for v in r_peaks_dict.values())
    has_beat_labels = beat_annotations is not None
    has_delineation = delineation is not None

    return ECGRecord(
        signal=signal,
        sampling_rate=fs,
        metadata=metadata,
        dataset_name="qtdb",
        record_id=record_id,
        availability=RecordAvailability(
            has_r_peaks=has_r_peaks,
            has_beat_labels=has_beat_labels,
            has_rhythm_labels=False,
            has_delineation=has_delineation,
        ),
        r_peaks=r_peaks_dict if r_peaks_dict else None,
        delineation=delineation,
        beat_annotations=beat_annotations,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_delineation(ann) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Parse QTDB .q1c/.q2c annotations into Delineation.

    QTDB format varies:
    - Without P, without U: `(` `N` `)` `t` `)` = 5 annotations (QRS + T)
    - With P, without U: `(` `p` `)` `(` `N` `)` `t` `)` = 8 annotations (P + QRS + T)
    - With P, with U: `(` `p` `)` `(` `N` `)` `t` `)` `u` `)` = 10 annotations
    - Without P, with U: `(` `N` `)` `t` `)` `u` `)` = 7 annotations

    Key: T onset is ALWAYS missing — only T peak and T offset are provided.
    U waves are ignored (not in Delineation dataclass).

    Returns (delineation_dict, r_peaks_array).
    """
    syms = list(ann.symbol)
    samples = list(ann.sample)
    n = len(syms)

    if n == 0:
        return (
            Delineation(
                p_onset=np.array([], dtype=np.int64),
                p_peak=np.array([], dtype=np.int64),
                p_offset=np.array([], dtype=np.int64),
                qrs_onset=np.array([], dtype=np.int64),
                r_peak=np.array([], dtype=np.int64),
                qrs_offset=np.array([], dtype=np.int64),
                t_onset=np.array([], dtype=np.int64),
                t_peak=np.array([], dtype=np.int64),
                t_offset=np.array([], dtype=np.int64),
            ),
            np.array([], dtype=np.int64),
        )

    # Parse into beats by finding QRS complexes (N symbols)
    qrs_indices = [i for i, s in enumerate(syms) if s == 'N']

    p_onset_arr = []
    p_peak_arr = []
    p_offset_arr = []
    qrs_onset_arr = []
    r_peak_arr = []
    qrs_offset_arr = []
    t_onset_arr = []
    t_peak_arr = []
    t_offset_arr = []

    for qrs_idx in qrs_indices:
        # QRS: look backward for onset '(' and forward for offset ')'
        qrs_onset = -1
        qrs_offset = -1

        # Look backward for '('
        for j in range(qrs_idx - 1, max(-1, qrs_idx - 5), -1):
            if syms[j] == '(':
                qrs_onset = int(samples[j])
                break

        # Look forward for ')'
        for j in range(qrs_idx + 1, min(n, qrs_idx + 5)):
            if syms[j] == ')':
                qrs_offset = int(samples[j])
                break

        r_peak = int(samples[qrs_idx])

        # T wave: look forward for 't' and ')'
        t_peak = -1
        t_offset = -1
        for j in range(qrs_idx + 1, min(n, qrs_idx + 10)):
            if syms[j] == 't':
                t_peak = int(samples[j])
            elif syms[j] == ')' and t_peak > 0:
                t_offset = int(samples[j])
                break
            elif syms[j] == '(':
                # Hit next P or QRS, stop looking
                break

        # P wave: look backward for 'p' and surrounding '(' and ')'
        # Scanning backward: ...(p_offset))(p_peak)(p_onset)...(QRS)
        # We encounter ')' before 'p', so collect ')' first, then assign on 'p'.
        p_peak = -1
        p_onset = -1
        p_offset = -1
        pending_p_offset = -1
        for j in range(qrs_idx - 1, max(-1, qrs_idx - 10), -1):
            if syms[j] == 'p':
                p_peak = int(samples[j])
                if pending_p_offset >= 0:
                    p_offset = pending_p_offset
            elif syms[j] == ')' and p_peak < 0:
                # ')' before we've seen 'p' — this is P offset
                pending_p_offset = int(samples[j])
            elif syms[j] == '(' and p_peak > 0:
                p_onset = int(samples[j])
                break
            elif syms[j] == 'N':
                # Hit previous QRS, stop looking
                break

        p_onset_arr.append(p_onset)
        p_peak_arr.append(p_peak)
        p_offset_arr.append(p_offset)
        qrs_onset_arr.append(qrs_onset)
        r_peak_arr.append(r_peak)
        qrs_offset_arr.append(qrs_offset)
        t_onset_arr.append(-1)  # T onset NOT available in QTDB
        t_peak_arr.append(t_peak)
        t_offset_arr.append(t_offset)

    delineation = Delineation(
        p_onset=np.array(p_onset_arr, dtype=np.int64),
        p_peak=np.array(p_peak_arr, dtype=np.int64),
        p_offset=np.array(p_offset_arr, dtype=np.int64),
        qrs_onset=np.array(qrs_onset_arr, dtype=np.int64),
        r_peak=np.array(r_peak_arr, dtype=np.int64),
        qrs_offset=np.array(qrs_offset_arr, dtype=np.int64),
        t_onset=np.array(t_onset_arr, dtype=np.int64),
        t_peak=np.array(t_peak_arr, dtype=np.int64),
        t_offset=np.array(t_offset_arr, dtype=np.int64),
    )

    r_peaks = np.array(r_peak_arr, dtype=np.int64)

    return delineation, r_peaks


def _parse_beat_annotations(ann, lead_names: list[str]) -> dict[str, BeatAnnotations]:
    """Parse QTDB .atr beat annotations."""
    samples = np.array(ann.sample, dtype=np.int64)
    symbols = list(ann.symbol)

    # Map QT symbols to AHA7
    QT_TO_AHA7 = {
        'N': 0,   # Normal
        'A': 4,   # Atrial premature (maps to P class in AHA7)
    }

    labels = np.array([QT_TO_AHA7.get(s, 5) for s in symbols], dtype=np.int64)

    beat_ann = BeatAnnotations(
        peaks=samples,
        labels=labels,
        label_schema="AHA7",
    )

    return {lead: beat_ann for lead in lead_names}
