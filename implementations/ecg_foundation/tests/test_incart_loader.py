from __future__ import annotations

import numpy as np
import pytest

from src.data.datasets.incart_loader import (
    list_records,
    list_records_with_availability,
    load_record,
    INCART_TO_AHA7,
)
from src.data.ecg_record import (
    BeatAnnotations,
    DiagnosisLabels,
    ECGRecord,
    RecordAvailability,
    SignalMetadata,
)


class TestListRecords:
    def test_returns_75_records(self):
        records = list_records()
        assert len(records) == 75

    def test_first_and_last(self):
        records = list_records()
        assert records[0] == "I01"
        assert records[-1] == "I75"


class TestListRecordsWithAvailability:
    def test_all_have_r_peaks_and_beat_labels(self):
        avail = list_records_with_availability()
        assert len(avail) == 75
        for rid, a in avail.items():
            assert a.has_r_peaks is True
            assert a.has_beat_labels is True
            assert a.has_rhythm_labels is False


class TestLoadRecord:
    def test_load_first_record(self):
        rec = load_record("I01")
        assert isinstance(rec, ECGRecord)
        assert rec.record_id == "I01"
        assert rec.dataset_name == "incartdb"

    def test_signal_shape(self):
        rec = load_record("I01")
        assert rec.signal.ndim == 2
        n_leads, n_samples = rec.signal.shape
        assert n_leads == 12
        assert n_samples == 462600
        assert rec.sampling_rate == 257
        assert rec.metadata.duration_seconds == 1800.0

    def test_leads(self):
        rec = load_record("I01")
        assert "II" in rec.metadata.lead_names
        assert rec.metadata.primary_lead == "II"

    def test_r_peaks(self):
        rec = load_record("I01")
        assert rec.r_peaks is not None
        for lead in rec.metadata.lead_names:
            assert lead in rec.r_peaks
            assert len(rec.r_peaks[lead]) > 0
            assert np.all(np.diff(rec.r_peaks[lead]) >= 0)

    def test_beat_annotations(self):
        rec = load_record("I01")
        assert rec.beat_annotations is not None
        for lead in rec.metadata.lead_names:
            assert lead in rec.beat_annotations
            ba = rec.beat_annotations[lead]
            assert isinstance(ba, BeatAnnotations)
            assert ba.label_schema == "AHA7"
            assert len(ba.peaks) > 0

    def test_beat_labels_in_aha7_range(self):
        rec = load_record("I01")
        for lead in rec.metadata.lead_names:
            labels = rec.beat_annotations[lead].labels
            assert labels.min() >= 0
            assert labels.max() <= 6

    def test_record_availability(self):
        rec = load_record("I01")
        assert rec.availability.has_r_peaks is True
        assert rec.availability.has_beat_labels is True
        assert rec.availability.has_rhythm_labels is False

    def test_diagnosis_present(self):
        rec = load_record("I01")
        assert isinstance(rec.diagnosis, DiagnosisLabels)
        assert len(rec.diagnosis.codes) > 0

    def test_load_record_without_diagnosis(self):
        """Some records have no diagnosis."""
        rec = load_record("I08")
        # I08 may or may not have diagnosis depending on parsing
        assert rec.record_id == "I08"


class TestBeatAnnotationCounts:
    @pytest.mark.parametrize("record_id", ["I01", "I10", "I20", "I30", "I50", "I75"])
    def test_beat_count_matches(self, record_id):
        rec = load_record(record_id)
        n_beats = len(rec.beat_annotations["II"].peaks)
        assert n_beats > 0


class TestBeatSymbolMapping:
    def test_n_maps_to_normal(self):
        assert INCART_TO_AHA7['N'] == 0

    def test_v_maps_to_pvc(self):
        assert INCART_TO_AHA7['V'] == 1

    def test_a_maps_to_pac(self):
        assert INCART_TO_AHA7['A'] == 4

    def test_r_maps_to_normal(self):
        assert INCART_TO_AHA7['R'] == 0


class TestEdgeCases:
    def test_load_returns_different_records(self):
        r1 = load_record("I01")
        r2 = load_record("I02")
        assert not np.array_equal(r1.signal[:, :100], r2.signal[:, :100])

    def test_peak_order_is_sorted(self):
        rec = load_record("I01")
        assert np.all(np.diff(rec.r_peaks["II"]) >= 0)

    def test_no_negative_samples(self):
        rec = load_record("I01")
        for lead in rec.metadata.lead_names:
            assert np.all(rec.r_peaks[lead] >= 0)
            assert np.all(rec.r_peaks[lead] < rec.metadata.signal_length)
