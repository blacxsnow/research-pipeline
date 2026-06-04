from __future__ import annotations

import numpy as np
import pytest

from src.data.datasets.qtdb_loader import (
    list_records,
    list_records_with_availability,
    load_record,
)
from src.data.ecg_record import (
    BeatAnnotations,
    Delineation,
    ECGRecord,
    RecordAvailability,
    SignalMetadata,
)


class TestListRecords:
    def test_returns_105_records(self):
        records = list_records()
        assert len(records) == 105

    def test_first_record(self):
        records = list_records()
        assert records[0] == "sel100"


class TestListRecordsWithAvailability:
    def test_record_with_atr(self):
        avail = list_records_with_availability()
        assert avail["sel100"].has_beat_labels is True
        assert avail["sel100"].has_delineation is True

    def test_record_without_atr(self):
        avail = list_records_with_availability()
        # sel30-sel52 lack .atr files
        assert avail["sel30"].has_beat_labels is False

    def test_no_rhythm_labels(self):
        avail = list_records_with_availability()
        for a in avail.values():
            assert a.has_rhythm_labels is False


class TestLoadRecord:
    def test_load_first_record(self):
        rec = load_record("sel100")
        assert isinstance(rec, ECGRecord)
        assert rec.record_id == "sel100"
        assert rec.dataset_name == "qtdb"

    def test_signal_shape(self):
        rec = load_record("sel100")
        assert rec.signal.ndim == 2
        n_leads, n_samples = rec.signal.shape
        assert n_leads == 2
        assert n_samples == 225000
        assert rec.sampling_rate == 250
        assert rec.metadata.duration_seconds == 900.0

    def test_leads(self):
        rec = load_record("sel100")
        assert "MLII" in rec.metadata.lead_names
        assert "V5" in rec.metadata.lead_names
        assert rec.metadata.primary_lead == "MLII"

    def test_delineation(self):
        rec = load_record("sel100")
        assert rec.delineation is not None
        assert isinstance(rec.delineation, Delineation)
        # Check all 9 fields exist
        assert len(rec.delineation.p_onset) > 0
        assert len(rec.delineation.p_peak) > 0
        assert len(rec.delineation.p_offset) > 0
        assert len(rec.delineation.qrs_onset) > 0
        assert len(rec.delineation.r_peak) > 0
        assert len(rec.delineation.qrs_offset) > 0
        assert len(rec.delineation.t_onset) > 0
        assert len(rec.delineation.t_peak) > 0
        assert len(rec.delineation.t_offset) > 0

    def test_t_onset_is_sentinel(self):
        """QTDB does not provide T onset — should be -1 (sentinel)."""
        rec = load_record("sel100")
        assert np.all(rec.delineation.t_onset == -1)

    def test_r_peaks(self):
        rec = load_record("sel100")
        assert rec.r_peaks is not None
        for lead in rec.metadata.lead_names:
            assert lead in rec.r_peaks
            assert len(rec.r_peaks[lead]) > 0
            assert np.all(np.diff(rec.r_peaks[lead]) >= 0)

    def test_beat_annotations(self):
        rec = load_record("sel100")
        assert rec.beat_annotations is not None
        for lead in rec.metadata.lead_names:
            assert lead in rec.beat_annotations
            ba = rec.beat_annotations[lead]
            assert isinstance(ba, BeatAnnotations)
            assert ba.label_schema == "AHA7"
            assert len(ba.peaks) > 0

    def test_record_availability(self):
        rec = load_record("sel100")
        assert rec.availability.has_r_peaks is True
        assert rec.availability.has_beat_labels is True
        assert rec.availability.has_rhythm_labels is False
        assert rec.availability.has_delineation is True

    def test_load_record_without_atr(self):
        """sel30 lacks .atr file — should still load with delineation."""
        rec = load_record("sel30")
        assert rec.delineation is not None
        assert rec.availability.has_beat_labels is False
        assert rec.availability.has_delineation is True


class TestDelineationMonotonicity:
    @pytest.mark.parametrize("record_id", ["sel100", "sel102", "sel103", "sel16265"])
    def test_monotonicity(self, record_id):
        rec = load_record(record_id)
        d = rec.delineation
        n_beats = len(d.r_peak)
        for b in range(n_beats):
            positions = [
                d.p_onset[b], d.p_peak[b], d.p_offset[b],
                d.qrs_onset[b], d.r_peak[b], d.qrs_offset[b],
                d.t_onset[b], d.t_peak[b], d.t_offset[b],
            ]
            valid = [p for p in positions if p >= 0]
            assert valid == sorted(valid), (
                f"Record {record_id}, beat {b}: "
                f"delineation not monotonic: {positions}"
            )


class TestCrossExpertConsistency:
    def test_expert1_and_expert2_same_r_peaks(self):
        """Both experts should agree on R-peak positions (from .man)."""
        rec1 = load_record("sel100", expert=1)
        rec2 = load_record("sel100", expert=2)
        # R-peaks should be identical (both from same source)
        assert np.array_equal(rec1.r_peaks["MLII"], rec2.r_peaks["MLII"])

    def test_expert2_fewer_p_waves(self):
        """Expert 2 typically annotates fewer P waves."""
        rec1 = load_record("sel100", expert=1)
        rec2 = load_record("sel100", expert=2)
        # Expert 1 has P waves, Expert 2 may not
        n_p1 = np.sum(rec1.delineation.p_peak >= 0)
        n_p2 = np.sum(rec2.delineation.p_peak >= 0)
        assert n_p1 >= n_p2


class TestEdgeCases:
    def test_load_returns_different_records(self):
        r1 = load_record("sel100")
        r2 = load_record("sel102")
        assert not np.array_equal(r1.signal[:, :100], r2.signal[:, :100])

    def test_peak_order_is_sorted(self):
        rec = load_record("sel100")
        assert np.all(np.diff(rec.r_peaks["MLII"]) >= 0)

    def test_no_negative_samples(self):
        rec = load_record("sel100")
        for lead in rec.metadata.lead_names:
            assert np.all(rec.r_peaks[lead] >= 0)
            assert np.all(rec.r_peaks[lead] < rec.metadata.signal_length)
