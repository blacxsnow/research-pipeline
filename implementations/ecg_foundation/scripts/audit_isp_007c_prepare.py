#!/usr/bin/env python3
"""Resample ISP dataset to target sampling rates for AUDIT-ISP-007C.

Usage:
    python scripts/audit_isp_007c_prepare.py
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy import signal as scipy_signal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.datasets.isp_loader import list_records, load_record, ISP_BASE
from src.data.ecg_record import (
    Delineation,
    ECGRecord,
    RecordAvailability,
    SignalMetadata,
)

RESULTS_DIR = "results"
DATA_DIR = "data/isp_resampled"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

TARGET_FS_LIST = [1000, 500, 250]


def resample_signal(signal: np.ndarray, orig_fs: int, target_fs: int) -> np.ndarray:
    """Resample multi-lead signal from orig_fs to target_fs."""
    n_samples = signal.shape[1]
    n_target = int(round(n_samples * target_fs / orig_fs))
    return scipy_signal.resample(signal, n_target, axis=1)


def scale_annotations(del_obj: Delineation, orig_fs: int, target_fs: int) -> Delineation:
    """Scale all annotation positions proportionally."""
    scale = target_fs / orig_fs
    kwargs = {}
    for field in Delineation.__dataclass_fields__:
        arr = getattr(del_obj, field)
        if arr is None:
            kwargs[field] = None
        else:
            scaled = np.where(arr >= 0, (arr * scale + 0.5).astype(np.int64), -1)
            kwargs[field] = scaled
    return Delineation(**kwargs)


def prepare_resampled(target_fs: int) -> list[ECGRecord]:
    """Load and resample all ISP records to target_fs."""
    records = list_records()
    print(f"Resampling {len(records)} ISP records to {target_fs} Hz...", flush=True)

    resampled = []
    errors = 0
    for rid in records:
        try:
            rec = load_record(rid)
        except Exception as e:
            print(f"  Error loading {rid}: {e}", flush=True)
            errors += 1
            continue

        orig_fs = rec.sampling_rate
        if target_fs == orig_fs:
            new_signal = rec.signal.copy()
            new_del = rec.delineation
            new_rpeaks = rec.r_peaks
        else:
            new_signal = resample_signal(rec.signal, orig_fs, target_fs)
            new_del = {}
            if rec.delineation is not None:
                for lead, del_obj in rec.delineation.items():
                    new_del[lead] = scale_annotations(del_obj, orig_fs, target_fs)
            new_rpeaks = {}
            if rec.r_peaks is not None:
                scale = target_fs / orig_fs
                for lead, rp_arr in rec.r_peaks.items():
                    new_rpeaks[lead] = (rp_arr * scale + 0.5).astype(np.int64)

        n_samples = new_signal.shape[1]
        duration = n_samples / target_fs

        metadata = SignalMetadata(
            lead_names=rec.metadata.lead_names,
            signal_length=n_samples,
            duration_seconds=duration,
            source_fs=target_fs,
            primary_lead=rec.metadata.primary_lead,
        )

        has_del = new_del is not None and any(
            len(getattr(list(new_del.values())[0], f))
            for f in Delineation.__dataclass_fields__
        ) if new_del else False
        has_rp = any(len(v) > 0 for v in (new_rpeaks or {}).values())

        rec_out = ECGRecord(
            signal=new_signal,
            sampling_rate=target_fs,
            metadata=metadata,
            dataset_name=f"isp_{target_fs}hz",
            record_id=rec.record_id,
            availability=RecordAvailability(
                has_r_peaks=has_rp,
                has_beat_labels=False,
                has_rhythm_labels=False,
                has_delineation=has_del,
                has_diagnosis=False,
            ),
            r_peaks=new_rpeaks if has_rp else None,
            delineation=new_del if has_del else None,
        )
        resampled.append(rec_out)

    print(f"  Done: {len(resampled)} records, {errors} errors", flush=True)
    return resampled


def main():
    print("=" * 70, flush=True)
    print("AUDIT-ISP-007C: Prepare Resampled ISP Datasets", flush=True)
    print("=" * 70, flush=True)

    for target_fs in TARGET_FS_LIST:
        out_path = os.path.join(DATA_DIR, f"isp_{target_fs}hz.pkl")
        if os.path.exists(out_path):
            print(f"\nSkipping {target_fs} Hz (already exists: {out_path})", flush=True)
            continue

        print(f"\n── Processing {target_fs} Hz ──", flush=True)
        records = prepare_resampled(target_fs)

        with open(out_path, "wb") as f:
            pickle.dump(records, f)
        print(f"  Saved {len(records)} records to {out_path}", flush=True)

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
