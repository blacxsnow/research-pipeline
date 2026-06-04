from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import wfdb

from src.data.ecg_record import (
    BeatAnnotations,
    ECGRecord,
    RecordAvailability,
    SignalMetadata,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

MITDB_PATH = Path(os.environ.get(
    "MITDB_PATH",
    "/home/workspace/nexus/assisted-projects/multi-ecg/database/mitdb",
))

# ---------------------------------------------------------------------------
# Record list
# ---------------------------------------------------------------------------

MITDB_RECORDS: list[str] = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119",
    "121", "122", "123", "124",
    "200", "201", "202", "203", "205", "207", "208", "209", "210",
    "212", "213", "214", "215", "217", "219",
    "220", "221", "222", "223", "228", "230", "231", "232", "233", "234",
]

# ---------------------------------------------------------------------------
# Annotation symbol mapping
# ---------------------------------------------------------------------------

MITDB_BEAT_SYMBOLS: set[str] = {
    "N", "L", "R", "A", "a", "J", "S", "V", "F",
    "e", "j", "E", "P", "f", "/", "Q", "!", ".", "?",
}

MIT16_TO_AHA7: dict[str, str] = {
    "N": "N", ".": "N", "L": "N", "R": "N",
    "V": "V", "!": "V",
    "F": "F",
    "E": "E",
    "A": "P", "a": "P", "J": "P", "S": "P",
    "Q": "Q", "?": "Q",
    "e": "O", "j": "O", "P": "O", "f": "O", "/": "O",
}

AHA7_CLASS_ORDER: tuple[str, ...] = ("N", "V", "F", "E", "P", "Q", "O")
AHA7_IDX: dict[str, int] = {c: i for i, c in enumerate(AHA7_CLASS_ORDER)}

MIT16_CLASS_ORDER: tuple[str, ...] = (
    "N", "L", "R", "A", "a", "J", "S", "V", "F",
    "e", "j", "E", "P", "f", "Q", "?",
)
MIT16_IDX: dict[str, int] = {c: i for i, c in enumerate(MIT16_CLASS_ORDER)}

MITDB_RHYTHM_MAP: dict[str, str] = {
    "(N": "N",
    "(AFIB": "AF",
    "(AFL": "AFL",
    "(VT": "VT",
    "(SVTA": "SVT",
    "(B": "B",
    "(T": "T",
    "(P": "P",
    "(BII": "BII",
}

# ---------------------------------------------------------------------------
# Reference beat counts per record (for validation)
# ---------------------------------------------------------------------------

MITDB_REFERENCE_BEAT_COUNTS: dict[str, int] = {
    "100": 2273, "101": 1865, "102": 2187, "103": 2084, "104": 2229,
    "105": 2572, "106": 2027, "107": 2137, "108": 1763, "109": 2532,
    "111": 2124, "112": 2539, "113": 1795, "114": 1879, "115": 1953,
    "116": 2412, "117": 1535, "118": 2278, "119": 1987, "121": 1863,
    "122": 2476, "123": 1518, "124": 1619, "200": 2601, "201": 1963,
    "202": 2136, "203": 2980, "205": 2656, "207": 2332, "208": 2955,
    "209": 3005, "210": 2650, "212": 2748, "213": 3251, "214": 2262,
    "215": 3363, "217": 2208, "219": 2154, "220": 2048, "221": 2427,
    "222": 2483, "223": 2605, "228": 2053, "230": 2256, "231": 1571,
    "232": 1780, "233": 3079, "234": 2753,
}

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def list_records(mitdb_path: str | os.PathLike = MITDB_PATH) -> list[str]:
    return list(MITDB_RECORDS)


def list_records_with_availability(
    mitdb_path: str | os.PathLike = MITDB_PATH,
) -> dict[str, RecordAvailability]:
    return {
        rid: RecordAvailability(
            has_r_peaks=True,
            has_beat_labels=True,
            has_rhythm_labels=True,
        )
        for rid in MITDB_RECORDS
    }


def load_record(
    record_id: str,
    mitdb_path: str | os.PathLike = MITDB_PATH,
) -> ECGRecord:
    path = os.path.join(os.fspath(mitdb_path), record_id)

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

    ann = wfdb.rdann(path, "atr")

    beat_anns, r_peaks_arr = _parse_annotations(ann)

    r_peaks: dict[str, np.ndarray] = {lead: r_peaks_arr for lead in lead_names}
    beat_annotations: dict[str, BeatAnnotations] = {
        lead: beat_anns for lead in lead_names
    }

    rhythm_labels = _extract_rhythms(ann)

    return ECGRecord(
        signal=signal,
        sampling_rate=fs,
        metadata=metadata,
        dataset_name="mitdb",
        record_id=record_id,
        availability=RecordAvailability(
            has_r_peaks=True,
            has_beat_labels=True,
            has_rhythm_labels=True,
        ),
        r_peaks=r_peaks,
        beat_annotations=beat_annotations,
        rhythm_labels=rhythm_labels,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_annotations(
    ann,
) -> tuple[BeatAnnotations, np.ndarray]:
    beat_mask = np.array([s in MITDB_BEAT_SYMBOLS for s in ann.symbol], dtype=bool)
    mit16_symbols = np.array(ann.symbol, dtype=str)[beat_mask]

    aha7_labels = np.array(
        [AHA7_IDX[MIT16_TO_AHA7[s]] for s in mit16_symbols],
        dtype=np.int64,
    )

    peaks = np.asarray(ann.sample[beat_mask], dtype=np.int64)

    beat_anns = BeatAnnotations(
        peaks=peaks,
        labels=aha7_labels,
        label_schema="AHA7",
    )

    return beat_anns, peaks


def _extract_rhythms(ann) -> list[str]:
    rhythms: list[str] = []
    seen: set[str] = set()
    for aux in ann.aux_note:
        if not aux or not aux.strip():
            continue
        raw = aux.strip().rstrip("\x00")
        if raw in seen:
            continue
        seen.add(raw)

        if raw in ("MISSB", "PSE", "TS"):
            continue

        mapped = MITDB_RHYTHM_MAP.get(raw)
        if mapped is not None:
            rhythms.append(mapped)
        else:
            logger.warning(
                "Unmapped rhythm annotation '%s' (not in MITDB_RHYTHM ontology)",
                raw,
            )

    return rhythms
