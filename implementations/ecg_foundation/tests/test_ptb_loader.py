from __future__ import annotations

import os
import numpy as np
import pytest

from src.data.datasets.ptb_loader import (
    list_records,
    list_records_with_availability,
    load_record,
)
from src.data.ecg_record import (
    DiagnosisLabels,
    ECGRecord,
    RecordAvailability,
    SignalMetadata,
)


class TestListRecords:
    def test_returns_records(self):
        records = list_records()
        assert len(records) > 0
        assert len(records) == 549

    def test_record_format(self):
        records = list_records()
        assert records[0].startswith('patient')
        assert '/' in records[0]


class TestListRecordsWithAvailability:
    def test_all_have_diagnosis(self):
        avail = list_records_with_availability()
        for rid, a in avail.items():
            assert a.has_diagnosis is True
            assert a.has_r_peaks is False
            assert a.has_beat_labels is False
            assert a.has_rhythm_labels is False


class TestLoadRecord:
    def test_load_first_record(self):
        records = list_records()
        rec = load_record(records[0])
        assert isinstance(rec, ECGRecord)
        assert rec.dataset_name == "ptb"

    def test_signal_shape(self):
        records = list_records()
        rec = load_record(records[0])
        assert rec.signal.ndim == 2
        n_leads, n_samples = rec.signal.shape
        assert n_leads == 15  # 12 standard + 3 Frank leads
        assert n_samples == 38400
        assert rec.sampling_rate == 1000
        assert rec.metadata.duration_seconds == 38.4

    def test_leads(self):
        records = list_records()
        rec = load_record(records[0])
        assert "ii" in rec.metadata.lead_names
        assert rec.metadata.primary_lead == "ii"

    def test_diagnosis_mi(self):
        records = list_records()
        # Find a MI record
        for rid in records:
            rec = load_record(rid)
            if rec.diagnosis and 'Myocardial Infarction' in rec.diagnosis.codes:
                assert rec.availability.has_diagnosis is True
                return
        pytest.skip("No MI record found")

    def test_diagnosis_healthy(self):
        records = list_records()
        # Find a healthy record
        for rid in records:
            rec = load_record(rid)
            if rec.diagnosis and 'Healthy' in rec.diagnosis.codes:
                assert rec.availability.has_diagnosis is True
                return
        pytest.skip("No healthy record found")

    def test_record_availability(self):
        records = list_records()
        rec = load_record(records[0])
        assert rec.availability.has_r_peaks is False
        assert rec.availability.has_beat_labels is False
        assert rec.availability.has_rhythm_labels is False
        assert rec.availability.has_diagnosis is True


class TestDiagnosisMapping:
    def test_mi_maps_to_binary(self):
        """MI records should map to 'Myocardial Infarction'."""
        records = list_records()
        for rid in records[:50]:  # Check first 50
            rec = load_record(rid)
            if rec.diagnosis:
                assert rec.diagnosis.codes[0] in ['Myocardial Infarction', 'Healthy']
                assert rec.diagnosis.source_system == 'PTB_BINARY'

    def test_healthy_maps_to_binary(self):
        """Healthy records should map to 'Healthy'."""
        records = list_records()
        # Check CONTROLS file records
        from src.data.datasets.ptb_loader import PTB_PATH
        controls_path = os.path.join(str(PTB_PATH), 'CONTROLS')
        if os.path.exists(controls_path):
            with open(controls_path, 'r') as f:
                controls = [line.strip() for line in f if line.strip()]
            # Load first control record
            if controls:
                rec = load_record(controls[0])
                if rec.diagnosis:
                    assert rec.diagnosis.codes[0] == 'Healthy'


class TestEdgeCases:
    def test_load_returns_different_records(self):
        records = list_records()
        r1 = load_record(records[0])
        r2 = load_record(records[1])
        assert not np.array_equal(r1.signal[:, :100], r2.signal[:, :100])

    def test_no_negative_samples(self):
        records = list_records()
        rec = load_record(records[0])
        assert rec.metadata.signal_length > 0
