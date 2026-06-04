from __future__ import annotations

import ast  # safe; target is list of tuples
import csv
import logging
import os
from pathlib import Path

import numpy as np
import wfdb

from src.data.ecg_record import (
    Delineation,
    ECGRecord,
    RecordAvailability,
    SignalMetadata,
)

logger = logging.getLogger(__name__)

ISP_BASE = Path(os.environ.get(
    "ISP_PATH",
    "/home/workspace/nexus/assisted-projects/multi-ecg/database/isp_delineation_dataset",
))

ISP_LEADS = ["i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6"]

# ISP wave_type → (p_, qrs_, t_) mapping
#   type 0 = QRS (onset, offset)
#   type 1 = T wave (onset, offset)
#   type 2 = P wave (onset, offset)
WAVE_TYPE_MAP = {
    2: "p",
    0: "qrs",
    1: "t",
}


def list_records(isp_path: str | os.PathLike = ISP_BASE) -> list[str]:
    """List all available record IDs (train prefixed, test prefixed with 'test_')."""
    data_dir = os.path.join(os.fspath(isp_path), "train_data")
    train_ids = sorted(f.stem for f in Path(data_dir).glob("*.hea"))
    test_dir = os.path.join(os.fspath(isp_path), "test_data")
    test_ids = sorted("test_" + f.stem for f in Path(test_dir).glob("*.hea"))
    return sorted(train_ids + test_ids)


def load_csv_annotations(isp_path: str | os.PathLike = ISP_BASE) -> dict[str, list]:
    """Load ISP annotation CSVs into a dict keyed by record ID (prefixed)."""
    annotations = {}
    csv_path = os.path.join(os.fspath(isp_path), "train_isp_delineation_data.csv")
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            annotations[row["file_name"]] = ast.literal_eval(row["target"])
    csv_path = os.path.join(os.fspath(isp_path), "test_isp_delineation_data.csv")
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            annotations["test_" + row["file_name"]] = ast.literal_eval(row["target"])
    return annotations


def load_record(
    record_id: str,
    isp_path: str | os.PathLike = ISP_BASE,
) -> ECGRecord:
    path = _find_record_path(record_id, isp_path)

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

    # Parse annotations
    all_anns = load_csv_annotations(isp_path)
    raw_targets = all_anns.get(record_id, [])
    del_obj, r_peaks = _parse_annotations(raw_targets, signal, lead_names)

    has_delineation = del_obj is not None and any(
        len(getattr(del_obj, f))
        for f in Delineation.__dataclass_fields__
    ) if del_obj else False
    has_r_peaks = len(r_peaks) > 0

    return ECGRecord(
        signal=signal,
        sampling_rate=fs,
        metadata=metadata,
        dataset_name="isp",
        record_id=record_id,
        availability=RecordAvailability(
            has_r_peaks=has_r_peaks,
            has_beat_labels=False,
            has_rhythm_labels=False,
            has_delineation=has_delineation,
            has_diagnosis=False,
        ),
        r_peaks={lead: r_peaks for lead in lead_names} if has_r_peaks else None,
        delineation={lead: del_obj for lead in lead_names} if has_delineation else None,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _find_record_path(record_id: str, isp_path: str | os.PathLike) -> str:
    """Search train_data then test_data for the record."""
    if record_id.startswith("test_"):
        base = record_id[5:]
        test = os.path.join(os.fspath(isp_path), "test_data", base)
        if os.path.exists(test + ".hea"):
            return test
        raise FileNotFoundError(f"ISP test record {record_id} not found")
    train = os.path.join(os.fspath(isp_path), "train_data", record_id)
    if os.path.exists(train + ".hea"):
        return train
    test = os.path.join(os.fspath(isp_path), "test_data", record_id)
    if os.path.exists(test + ".hea"):
        return test
    raise FileNotFoundError(f"ISP record {record_id} not found in {isp_path}")


def _find_peak_abs(signal_ch, onset, offset):
    """Find the sample with maximum absolute amplitude in [onset, offset)."""
    if onset < 0 or offset > len(signal_ch) or onset >= offset:
        return -1
    seg = signal_ch[onset:offset]
    if len(seg) == 0:
        return -1
    return onset + int(abs(seg).argmax())


def _find_peak_signed(signal_ch, onset, offset):
    """Find the sample with maximum POSITIVE amplitude in [onset, offset).
    
    This matches LUDB/QTDB expert convention for R-peak.
    """
    if onset < 0 or offset > len(signal_ch) or onset >= offset:
        return -1
    seg = signal_ch[onset:offset]
    if len(seg) == 0:
        return -1
    return onset + int(seg.argmax())


def _parse_annotations(
    raw_targets: list[tuple[int, int, int]],
    signal: np.ndarray,
    lead_names: list[str],
) -> tuple[dict[str, Delineation] | None, np.ndarray]:
    """Parse ISP annotations into Delineation per lead.

    ISP provides (wave_type, onset, offset) triplets per beat in order:
        P (type 2) → QRS (type 0) → T (type 1)
    Each (type 0, 1, 2) triplet = one beat.

    Peaks (P-peak, R-peak, T-peak) are computed as the maximum
    absolute amplitude point within each wave's onset-offset window.
    """
    if not raw_targets:
        return None, np.array([], dtype=np.int64)

    # Validate sequencing: expect groups of (2, 0, 1) or partial
    # Group consecutive (2, 0, 1) triples into beats
    beats_raw = []
    i = 0
    n = len(raw_targets)
    while i < n:
        wt = raw_targets[i][0]
        if i + 2 < n and raw_targets[i][0] == 2 and raw_targets[i+1][0] == 0 and raw_targets[i+2][0] == 1:
            # Complete P-QRS-T beat
            beats_raw.append(raw_targets[i:i+3])
            i += 3
        elif i + 1 < n and raw_targets[i][0] == 0 and raw_targets[i+1][0] == 1:
            # QRS-T only (no P)
            beats_raw.append((None,) + tuple(raw_targets[i:i+2]))
            i += 2
        elif raw_targets[i][0] == 1:
            # T only
            beats_raw.append((None, None, raw_targets[i]))
            i += 1
        elif raw_targets[i][0] == 2:
            # P only
            beats_raw.append((raw_targets[i], None, None))
            i += 1
        elif raw_targets[i][0] == 0:
            # QRS only
            beats_raw.append((None, raw_targets[i], None))
            i += 1
        else:
            break

    if not beats_raw:
        return None, np.array([], dtype=np.int64)

    use_lead = lead_names[0]  # use first lead for peak detection
    signal_ch = signal[lead_names.index(use_lead)]

    n_beats = len(beats_raw)
    p_onset_arr = np.full(n_beats, -1, dtype=np.int64)
    p_peak_arr = np.full(n_beats, -1, dtype=np.int64)
    p_offset_arr = np.full(n_beats, -1, dtype=np.int64)
    qrs_onset_arr = np.full(n_beats, -1, dtype=np.int64)
    r_peak_arr = np.full(n_beats, -1, dtype=np.int64)
    qrs_offset_arr = np.full(n_beats, -1, dtype=np.int64)
    t_onset_arr = np.full(n_beats, -1, dtype=np.int64)
    t_peak_arr = np.full(n_beats, -1, dtype=np.int64)
    t_offset_arr = np.full(n_beats, -1, dtype=np.int64)

    for bi, (p_ann, qrs_ann, t_ann) in enumerate(beats_raw):
        if p_ann is not None:
            _, ons, off = p_ann
            p_onset_arr[bi] = ons
            p_peak_arr[bi] = _find_peak_abs(signal_ch, ons, off)
            p_offset_arr[bi] = off
        if qrs_ann is not None:
            _, ons, off = qrs_ann
            qrs_onset_arr[bi] = ons
            # ISP_v2: use signed peak (max positive) for R-peak to match LUDB/QTDB convention
            r_peak_arr[bi] = _find_peak_signed(signal_ch, ons, off)
            qrs_offset_arr[bi] = off
        if t_ann is not None:
            _, ons, off = t_ann
            t_onset_arr[bi] = ons
            t_peak_arr[bi] = _find_peak_abs(signal_ch, ons, off)
            t_offset_arr[bi] = off

    delineation = Delineation(
        p_onset=p_onset_arr,
        p_peak=p_peak_arr,
        p_offset=p_offset_arr,
        qrs_onset=qrs_onset_arr,
        r_peak=r_peak_arr,
        qrs_offset=qrs_offset_arr,
        t_onset=t_onset_arr,
        t_peak=t_peak_arr,
        t_offset=t_offset_arr,
    )

    # R-peaks for R-peak detection model
    valid_r = r_peak_arr[r_peak_arr >= 0]

    return delineation, valid_r
