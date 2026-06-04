from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from src.data.ecg_record import (
    BeatAnnotations,
    Delineation,
    DiagnosisLabels,
    ECGRecord,
    RecordAvailability,
    SignalMetadata,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

LUDB_PATH = Path(os.environ.get(
    "LUDB_PATH",
    "/home/workspace/nexus/assisted-projects/multi-ecg/database/ludb",
))

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LUDB_LEADS = [
    "i", "ii", "iii", "avr", "avl", "avf",
    "v1", "v2", "v3", "v4", "v5", "v6",
]

    # WFDB annotation format: each annotation has a symbol.
    # R-peaks are marked with symbol 'N'.
    # No assumptions about ordering or grouping of annotations.

# Mapping from ludb.csv rhythm strings to LUDB_RHYTHM ontology classes
RHYTHM_MAP = {
    "Sinus rhythm": "Sinus rhythm",
    "Sinus bradycardia": "Sinus bradycardia",
    "Atrial fibrillation": "Atrial fibrillation",
    "Sinus arrhythmia": "Sinus arrhythmia",
    "Sinus tachycardia": "Sinus tachycardia",
    "Atrial flutter, typical": "Atrial flutter",
    "Irregular sinus rhythm": "Irregular sinus rhythm",
    "Wandering atrial pacemaker": "Wandering atrial pacemaker",
}

# LUDB_RHYTHM ontology classes
LUDB_RHYTHM_CLASSES = (
    "Sinus rhythm",
    "Sinus bradycardia",
    "Atrial fibrillation",
    "Atrial flutter",
    "Sinus tachycardia",
    "Sinus arrhythmia",
    "Irregular sinus rhythm",
    "Wandering atrial pacemaker",
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def list_records(ludb_path: str | os.PathLike = LUDB_PATH) -> list[str]:
    return [str(i) for i in range(1, 201)]


def list_records_with_availability(
    ludb_path: str | os.PathLike = LUDB_PATH,
) -> dict[str, RecordAvailability]:
    avail = {}
    csv_path = os.path.join(os.fspath(ludb_path), "ludb.csv")
    df = pd.read_csv(csv_path)
    for rid in range(1, 201):
        avail[str(rid)] = RecordAvailability(
            has_r_peaks=True,
            has_beat_labels=False,
            has_rhythm_labels=True,
            has_delineation=True,
            has_diagnosis=True,
        )
    return avail


def load_record(
    record_id: str,
    ludb_path: str | os.PathLike = LUDB_PATH,
) -> ECGRecord:
    path = os.path.join(os.fspath(ludb_path), "data", record_id)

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

    # Parse per-lead delineation
    delineation: dict[str, Delineation] = {}
    r_peaks: dict[str, np.ndarray] = {}
    for lead in lead_names:
        ann = wfdb.rdann(path, extension=lead)
        del_dict, r_peak_arr = _parse_delineation(ann)
        delineation[lead] = del_dict
        r_peaks[lead] = r_peak_arr

    # Parse rhythm labels from CSV
    rhythm_labels = _parse_rhythm(record_id, ludb_path)

    # Parse diagnosis from .hea comments
    diagnosis = _parse_diagnosis(info.get("comments", []))

    # Determine availability
    has_r_peaks = len(r_peaks) > 0 and any(len(v) > 0 for v in r_peaks.values())
    has_delineation = len(delineation) > 0
    has_rhythm = len(rhythm_labels) > 0
    has_diagnosis = diagnosis is not None

    return ECGRecord(
        signal=signal,
        sampling_rate=fs,
        metadata=metadata,
        dataset_name="ludb",
        record_id=record_id,
        availability=RecordAvailability(
            has_r_peaks=has_r_peaks,
            has_beat_labels=False,
            has_rhythm_labels=has_rhythm,
            has_delineation=has_delineation,
            has_diagnosis=has_diagnosis,
        ),
        r_peaks=r_peaks,
        delineation=delineation,
        rhythm_labels=rhythm_labels,
        diagnosis=diagnosis,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_delineation(ann) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Parse WFDB LUDB annotations into per-beat delineation.

    Symbol-driven extraction. No positional assumptions.

    Annotations are read sequentially. Each valid wave is identified by its
    peak symbol: 'N' = QRS, 't' = T-wave, 'p' = P-wave.

    Per-beat alignment:
        For each N (QRS fiducial), find:
        - Nearest preceding 'p' (if any, and no intervening N) → P-wave of this beat
        - Nearest following 't' (if any, and no intervening N) → T-wave of this beat

    This respects LUDB's annotation order (QRS→T→P in file) and correctly
    assigns P-waves to beats even when some beats lack P (e.g. AFib).

    Returns (delineation_dict, r_peaks_array).
    """
    samples = list(ann.sample)
    symbols = list(ann.symbol)
    n = len(samples)

    # --- Step 1: Extract all valid waves in annotation order ---
    # Each wave is (peak_symbol, sample). Only N, t, p are wave peaks.
    waves = []
    i = 0
    while i < n:
        if symbols[i] == '(':
            if i + 2 < n and symbols[i + 2] == ')':
                peak_sym = symbols[i + 1]
                peak_samp = int(samples[i + 1])
                onset_samp = int(samples[i])
                offset_samp = int(samples[i + 2])
                waves.append((peak_sym, peak_samp, onset_samp, offset_samp))
                i += 3
            else:
                i += 1
        elif symbols[i] in ('N', 't', 'p'):
            # Standalone peak (e.g. records 95, 104 missing opening '(')
            waves.append((symbols[i], int(samples[i]), -1, -1))
            i += 1
        else:
            # Stray symbol (e.g. ')' without opening '(' in records 95, 104)
            i += 1

    # --- Step 2: For each QRS (N), find nearest preceding P and nearest following T ---
    n_positions = [wi for wi, w in enumerate(waves) if w[0] == 'N']
    n_beats = len(n_positions)

    if n_beats == 0:
        empty = np.array([], dtype=np.int64)
        return (
            Delineation(
                p_onset=empty, p_peak=empty, p_offset=empty,
                qrs_onset=empty, r_peak=empty, qrs_offset=empty,
                t_onset=empty, t_peak=empty, t_offset=empty,
            ),
            empty,
        )

    p_onset_arr = []
    p_peak_arr = []
    p_offset_arr = []
    qrs_onset_arr = []
    r_peak_arr = []
    qrs_offset_arr = []
    t_onset_arr = []
    t_peak_arr = []
    t_offset_arr = []

    for wi in n_positions:
        wsym, wsamp, wonset, woffset = waves[wi]

        # QRS fields
        qrs_onset_arr.append(wonset)
        r_peak_arr.append(wsamp)
        qrs_offset_arr.append(woffset)

        # Find nearest preceding P (search backwards, stop at any N)
        prec_p = None
        for j in range(wi - 1, -1, -1):
            if waves[j][0] == 'N':
                break
            if waves[j][0] == 'p':
                prec_p = waves[j]
                break

        if prec_p is not None:
            p_onset_arr.append(prec_p[2])
            p_peak_arr.append(prec_p[1])
            p_offset_arr.append(prec_p[3])
        else:
            p_onset_arr.append(-1)
            p_peak_arr.append(-1)
            p_offset_arr.append(-1)

        # Find nearest following T (search forward, stop at any N)
        foll_t = None
        for j in range(wi + 1, len(waves)):
            if waves[j][0] == 'N':
                break
            if waves[j][0] == 't':
                foll_t = waves[j]
                break

        if foll_t is not None:
            t_onset_arr.append(foll_t[2])
            t_peak_arr.append(foll_t[1])
            t_offset_arr.append(foll_t[3])
        else:
            t_onset_arr.append(-1)
            t_peak_arr.append(-1)
            t_offset_arr.append(-1)

    r_peak_arr_np = np.array(r_peak_arr, dtype=np.int64)

    delineation = Delineation(
        p_onset=np.array(p_onset_arr, dtype=np.int64),
        p_peak=np.array(p_peak_arr, dtype=np.int64),
        p_offset=np.array(p_offset_arr, dtype=np.int64),
        qrs_onset=np.array(qrs_onset_arr, dtype=np.int64),
        r_peak=r_peak_arr_np,
        qrs_offset=np.array(qrs_offset_arr, dtype=np.int64),
        t_onset=np.array(t_onset_arr, dtype=np.int64),
        t_peak=np.array(t_peak_arr, dtype=np.int64),
        t_offset=np.array(t_offset_arr, dtype=np.int64),
    )

    return delineation, r_peak_arr_np


def _parse_rhythm(record_id: str, ludb_path: str | os.PathLike) -> list[str]:
    """Extract rhythm labels from ludb.csv."""
    csv_path = os.path.join(os.fspath(ludb_path), "ludb.csv")
    df = pd.read_csv(csv_path)

    row = df[df["ID"] == int(record_id)]
    if row.empty:
        return []

    rhythm_raw = row["Rhythms"].values[0]
    if pd.isna(rhythm_raw):
        return []

    rhythms = []
    for line in str(rhythm_raw).split("\n"):
        line = line.strip()
        if not line:
            continue
        mapped = RHYTHM_MAP.get(line)
        if mapped is not None:
            rhythms.append(mapped)
        else:
            logger.warning("Unmapped rhythm '%s' in record %s", line, record_id)

    return rhythms


def _parse_diagnosis(comments: list[str]) -> DiagnosisLabels | None:
    """Extract diagnosis from .hea comments."""
    diagnosis_lines = []
    for c in comments:
        c = c.strip()
        if c.startswith("<") or c.startswith("Rhythm:") or c.startswith("Electric axis"):
            continue
        if c and not c.startswith("#"):
            diagnosis_lines.append(c)

    if not diagnosis_lines:
        return None

    codes = []
    values = np.ones(len(diagnosis_lines), dtype=np.float32)
    for i, line in enumerate(diagnosis_lines):
        code = line.rstrip(".")
        codes.append(code)
        values[i] = 1.0

    if not codes:
        return None

    return DiagnosisLabels(
        codes=codes,
        values=values,
        source_system="LUDB_FREETEXT",
    )
