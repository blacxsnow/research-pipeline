from __future__ import annotations

import numpy as np
import pytest

from src.data.datasets.mitdb_loader import (
    MITDB_RECORDS,
    MITDB_REFERENCE_BEAT_COUNTS,
    _parse_annotations,
    list_records,
    list_records_with_availability,
    load_record,
)
from src.data.ecg_record import (
    BeatAnnotations,
    ECGRecord,
    RecordAvailability,
    SignalMetadata,
)


class TestListRecords:
    def test_returns_all_48_records(self):
        records = list_records()
        assert len(records) == 48
        assert records == MITDB_RECORDS

    def test_first_and_last(self):
        records = list_records()
        assert records[0] == "100"
        assert records[-1] == "234"


class TestListRecordsWithAvailability:
    def test_all_have_full_availability(self):
        avail = list_records_with_availability()
        assert len(avail) == 48
        for rid, a in avail.items():
            assert a.has_r_peaks is True
            assert a.has_beat_labels is True
            assert a.has_rhythm_labels is True

    def test_no_extra_fields_set(self):
        avail = list_records_with_availability()
        for a in avail.values():
            assert a.has_delineation is False
            assert a.has_diagnosis is False


class TestLoadRecord:
    def test_load_first_record(self):
        rec = load_record("100")
        assert isinstance(rec, ECGRecord)
        assert rec.record_id == "100"
        assert rec.dataset_name == "mitdb"

    def test_signal_shape_and_properties(self):
        rec = load_record("100")
        assert rec.signal.ndim == 2
        n_leads, n_samples = rec.signal.shape
        assert n_leads == 2
        assert n_samples == 650000
        assert rec.metadata.signal_length == n_samples
        assert rec.metadata.lead_names == ["MLII", "V5"]
        assert rec.metadata.primary_lead == "MLII"
        assert rec.metadata.source_fs == 360
        assert rec.sampling_rate == 360

    def test_signal_not_all_zero(self):
        rec = load_record("100")
        assert np.any(rec.signal != 0)

    def test_r_peaks_per_lead(self):
        rec = load_record("100")
        assert isinstance(rec.r_peaks, dict)
        assert set(rec.r_peaks.keys()) == {"MLII", "V5"}
        for lead, peaks in rec.r_peaks.items():
            assert isinstance(peaks, np.ndarray)
            assert peaks.ndim == 1
            assert peaks.dtype == np.int64
            assert len(peaks) > 0
            assert np.all(np.diff(peaks) >= 0)

    def test_beat_annotations_per_lead(self):
        rec = load_record("100")
        assert isinstance(rec.beat_annotations, dict)
        assert set(rec.beat_annotations.keys()) == {"MLII", "V5"}
        for lead, ba in rec.beat_annotations.items():
            assert isinstance(ba, BeatAnnotations)
            assert ba.label_schema == "AHA7"
            assert ba.peaks.ndim == 1
            assert ba.labels.ndim == 1
            assert len(ba.peaks) == len(ba.labels)
            assert len(ba.peaks) > 0

    def test_r_peaks_and_beats_have_same_count(self):
        rec = load_record("100")
        for lead in ("MLII", "V5"):
            assert len(rec.r_peaks[lead]) == len(rec.beat_annotations[lead].peaks)

    def test_beat_labels_are_in_aha7_range(self):
        rec = load_record("100")
        for lead in rec.beat_annotations:
            labels = rec.beat_annotations[lead].labels
            assert labels.min() >= 0
            assert labels.max() <= 6

    def test_rhythm_labels_present(self):
        rec = load_record("100")
        assert isinstance(rec.rhythm_labels, list)
        assert len(rec.rhythm_labels) >= 1

    def test_record_availability(self):
        rec = load_record("100")
        assert rec.availability.has_r_peaks is True
        assert rec.availability.has_beat_labels is True
        assert rec.availability.has_rhythm_labels is True
        assert rec.availability.has_delineation is False
        assert rec.availability.has_diagnosis is False

    def test_metadata(self):
        rec = load_record("100")
        meta = rec.metadata
        assert isinstance(meta, SignalMetadata)
        assert meta.duration_seconds == pytest.approx(650000 / 360)
        assert "MLII" in meta.lead_names
        assert "V5" in meta.lead_names

    def test_load_last_record(self):
        rec = load_record("234")
        assert rec.record_id == "234"
        assert rec.signal.shape[0] == 2
        assert rec.sampling_rate == 360


class TestBeatCounts:
    @pytest.mark.parametrize("record_id", list(MITDB_RECORDS))
    def test_beat_count_matches_reference(self, record_id):
        rec = load_record(record_id)
        n_beats = len(rec.beat_annotations[rec.metadata.primary_lead].peaks)
        expected = MITDB_REFERENCE_BEAT_COUNTS[record_id]
        assert n_beats == expected, (
            f"{record_id}: expected {expected} beats, got {n_beats}"
        )


class TestSpecificRecords:
    def test_record_102_multi_segment(self):
        rec = load_record("102")
        assert rec.signal.shape[-1] == 650000
        assert rec.availability.has_beat_labels
        assert len(rec.beat_annotations[rec.metadata.primary_lead].peaks) == 2187

    def test_record_207_with_vf_markers(self):
        rec = load_record("207")
        assert len(rec.beat_annotations[rec.metadata.primary_lead].peaks) == 2332
        assert "!" in (s for s in _get_raw_symbols("207"))
        assert rec.availability.has_rhythm_labels

    def test_record_208_with_supraventricular(self):
        rec = load_record("208")
        assert len(rec.beat_annotations[rec.metadata.primary_lead].peaks) == 2955

    def test_record_108_with_x_annotations(self):
        rec = load_record("108")
        assert "x" in (s for s in _get_raw_symbols("108"))
        assert len(rec.beat_annotations[rec.metadata.primary_lead].peaks) == 1763

    def test_record_222_with_multiple_rhythms(self):
        rec = load_record("222")
        assert "AF" in rec.rhythm_labels
        assert "AFL" in rec.rhythm_labels
        assert "N" in rec.rhythm_labels

    def test_paced_record_102(self):
        rec = load_record("102")
        assert "P" in rec.rhythm_labels

    def test_record_102_no_mlii(self):
        rec = load_record("102")
        assert "MLII" not in rec.metadata.lead_names
        assert rec.metadata.primary_lead == "V5"

    def test_record_104_no_mlii(self):
        rec = load_record("104")
        assert "MLII" not in rec.metadata.lead_names
        assert rec.metadata.primary_lead == "V5"

    def test_record_114_mlii_second_lead(self):
        rec = load_record("114")
        assert rec.metadata.lead_names == ["V5", "MLII"]
        assert rec.metadata.primary_lead == "MLII"


class TestParseAnnotations:
    def test_returns_beat_annotations_and_peaks(self):
        import wfdb
        ann = wfdb.rdann(
            "/home/workspace/nexus/assisted-projects/multi-ecg/database/mitdb/100",
            "atr",
        )
        beat_anns, peaks = _parse_annotations(ann)
        assert isinstance(beat_anns, BeatAnnotations)
        assert isinstance(peaks, np.ndarray)
        assert len(peaks) == 2273
        assert beat_anns.label_schema == "AHA7"
        assert set(beat_anns.labels).issubset({0, 1, 2, 3, 4, 5, 6})


class TestEdgeCases:
    def test_load_returns_different_records(self):
        r1 = load_record("100")
        r2 = load_record("101")
        assert not np.array_equal(
            r1.signal[:, :100],
            r2.signal[:, :100],
        )

    def test_peak_order_is_sorted(self):
        rec = load_record("100")
        for lead in rec.r_peaks:
            assert np.all(np.diff(rec.r_peaks[lead]) >= 0)

    def test_no_negative_samples(self):
        rec = load_record("100")
        for lead in rec.r_peaks:
            assert np.all(rec.r_peaks[lead] >= 0)
            assert np.all(rec.r_peaks[lead] < rec.metadata.signal_length)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_raw_symbols(record_id: str) -> list[str]:
    import wfdb
    ann = wfdb.rdann(
        f"/home/workspace/nexus/assisted-projects/multi-ecg/database/mitdb/{record_id}",
        "atr",
    )
    return list(ann.symbol)
