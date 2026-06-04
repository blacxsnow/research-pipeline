from __future__ import annotations

import numpy as np
import pytest

from src.data.datasets.ptbxl_loader import (
    list_records,
    list_records_with_availability,
    load_record,
    RHYTHM_MAP,
)
from src.data.ecg_record import (
    DiagnosisLabels,
    ECGRecord,
    RecordAvailability,
    SignalMetadata,
)


class TestListRecords:
    def test_returns_records_100hz(self):
        records = list_records(sampling_rate=100)
        assert len(records) > 0
        assert len(records) == 21799

    def test_returns_records_500hz(self):
        records = list_records(sampling_rate=500)
        assert len(records) > 0


class TestListRecordsWithAvailability:
    def test_all_have_rhythm_and_diagnosis(self):
        avail = list_records_with_availability()
        for rid, a in avail.items():
            assert a.has_rhythm_labels is True
            assert a.has_diagnosis is True
            assert a.has_r_peaks is False
            assert a.has_beat_labels is False


class TestLoadRecord:
    def test_load_first_record(self):
        records = list_records(sampling_rate=100)
        rec = load_record(records[0], sampling_rate=100)
        assert isinstance(rec, ECGRecord)
        assert rec.dataset_name == "ptbxl"

    def test_signal_shape_100hz(self):
        records = list_records(sampling_rate=100)
        rec = load_record(records[0], sampling_rate=100)
        assert rec.signal.ndim == 2
        n_leads, n_samples = rec.signal.shape
        assert n_leads == 12
        assert n_samples == 1000
        assert rec.sampling_rate == 100
        assert rec.metadata.duration_seconds == 10.0

    def test_leads(self):
        records = list_records(sampling_rate=100)
        rec = load_record(records[0], sampling_rate=100)
        assert "II" in rec.metadata.lead_names
        assert rec.metadata.primary_lead == "II"

    def test_diagnosis(self):
        records = list_records(sampling_rate=100)
        rec = load_record(records[0], sampling_rate=100)
        assert isinstance(rec.diagnosis, DiagnosisLabels)
        assert len(rec.diagnosis.codes) > 0
        assert rec.diagnosis.source_system == "SCP"

    def test_rhythm_labels(self):
        records = list_records(sampling_rate=100)
        # Find a record with rhythm labels
        for rid in records[:100]:
            rec = load_record(rid, sampling_rate=100)
            if rec.rhythm_labels:
                assert isinstance(rec.rhythm_labels, list)
                assert len(rec.rhythm_labels) > 0
                return
        pytest.skip("No record with rhythm labels found")

    def test_record_availability(self):
        records = list_records(sampling_rate=100)
        rec = load_record(records[0], sampling_rate=100)
        assert rec.availability.has_r_peaks is False
        assert rec.availability.has_beat_labels is False
        assert rec.availability.has_rhythm_labels is True
        assert rec.availability.has_diagnosis is True


class TestRhythmMapping:
    def test_sr_maps_to_sinus_rhythm(self):
        assert RHYTHM_MAP['SR'] == 'Sinus rhythm'

    def test_afib_maps_to_atrial_fibrillation(self):
        assert RHYTHM_MAP['AFIB'] == 'Atrial fibrillation'

    def test_stach_maps_to_sinus_tachycardia(self):
        assert RHYTHM_MAP['STACH'] == 'Sinus tachycardia'


class TestEdgeCases:
    def test_load_returns_different_records(self):
        records = list_records(sampling_rate=100)
        r1 = load_record(records[0], sampling_rate=100)
        r2 = load_record(records[1], sampling_rate=100)
        assert not np.array_equal(r1.signal[:, :100], r2.signal[:, :100])

    def test_no_negative_samples(self):
        records = list_records(sampling_rate=100)
        rec = load_record(records[0], sampling_rate=100)
        assert rec.metadata.signal_length > 0
