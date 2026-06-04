from __future__ import annotations

import numpy as np
import pytest

from src.data.datasets.ludb_loader import (
    list_records,
    list_records_with_availability,
    load_record,
    _parse_delineation,
    _parse_rhythm,
    LUDB_LEADS,
)
from src.data.ecg_record import (
    Delineation,
    DiagnosisLabels,
    ECGRecord,
    RecordAvailability,
    SignalMetadata,
)


class TestListRecords:
    def test_returns_all_200_records(self):
        records = list_records()
        assert len(records) == 200

    def test_first_and_last(self):
        records = list_records()
        assert records[0] == "1"
        assert records[-1] == "200"


class TestListRecordsWithAvailability:
    def test_all_have_delineation_rhythm_diagnosis(self):
        avail = list_records_with_availability()
        assert len(avail) == 200
        for rid, a in avail.items():
            assert a.has_r_peaks is True
            assert a.has_delineation is True
            assert a.has_rhythm_labels is True
            assert a.has_diagnosis is True

    def test_no_beat_labels(self):
        avail = list_records_with_availability()
        for a in avail.values():
            assert a.has_beat_labels is False


class TestLoadRecord:
    def test_load_first_record(self):
        rec = load_record("1")
        assert isinstance(rec, ECGRecord)
        assert rec.record_id == "1"
        assert rec.dataset_name == "ludb"

    def test_signal_shape_and_properties(self):
        rec = load_record("1")
        assert rec.signal.ndim == 2
        n_leads, n_samples = rec.signal.shape
        assert n_leads == 12
        assert n_samples == 5000
        assert rec.sampling_rate == 500
        assert rec.metadata.source_fs == 500
        assert rec.metadata.signal_length == 5000
        assert rec.metadata.duration_seconds == 10.0
        assert rec.metadata.lead_names == LUDB_LEADS
        assert rec.metadata.primary_lead == "ii"

    def test_signal_not_all_zero(self):
        rec = load_record("1")
        assert np.any(rec.signal != 0)

    def test_delineation_per_lead(self):
        rec = load_record("1")
        assert isinstance(rec.delineation, dict)
        assert set(rec.delineation.keys()) == set(LUDB_LEADS)
        for lead in LUDB_LEADS:
            d = rec.delineation[lead]
            assert isinstance(d, Delineation)
            assert len(d.p_onset) == len(d.p_peak)
            assert len(d.p_peak) == len(d.p_offset)
            assert len(d.p_offset) == len(d.qrs_onset)
            assert len(d.qrs_onset) == len(d.r_peak)
            assert len(d.r_peak) == len(d.qrs_offset)
            assert len(d.qrs_offset) == len(d.t_onset)
            assert len(d.t_onset) == len(d.t_peak)
            assert len(d.t_peak) == len(d.t_offset)
            n_beats = len(d.r_peak)
            assert n_beats >= 5  # At least 5 complete beats per lead

    def test_r_peaks_per_lead(self):
        rec = load_record("1")
        assert isinstance(rec.r_peaks, dict)
        for lead in LUDB_LEADS:
            assert lead in rec.r_peaks
            assert isinstance(rec.r_peaks[lead], np.ndarray)
            assert rec.r_peaks[lead].ndim == 1
            assert len(rec.r_peaks[lead]) > 0
            assert np.all(np.diff(rec.r_peaks[lead]) >= 0)

    def test_r_peaks_and_delineation_r_peak_same(self):
        rec = load_record("1")
        for lead in LUDB_LEADS:
            assert len(rec.r_peaks[lead]) == len(rec.delineation[lead].r_peak)
            assert np.array_equal(rec.r_peaks[lead], rec.delineation[lead].r_peak)

    def test_rhythm_labels_present(self):
        rec = load_record("1")
        assert isinstance(rec.rhythm_labels, list)
        assert len(rec.rhythm_labels) >= 1

    def test_diagnosis_present(self):
        rec = load_record("1")
        assert isinstance(rec.diagnosis, DiagnosisLabels)
        assert len(rec.diagnosis.codes) > 0
        assert rec.diagnosis.source_system == "LUDB_FREETEXT"

    def test_record_availability(self):
        rec = load_record("1")
        assert rec.availability.has_r_peaks is True
        assert rec.availability.has_beat_labels is False
        assert rec.availability.has_rhythm_labels is True
        assert rec.availability.has_delineation is True
        assert rec.availability.has_diagnosis is True

    def test_load_record_100(self):
        rec = load_record("100")
        assert rec.record_id == "100"
        assert rec.signal.shape == (12, 5000)
        assert len(rec.delineation["ii"].r_peak) == 9

    def test_load_record_200(self):
        rec = load_record("200")
        assert rec.record_id == "200"
        assert rec.signal.shape == (12, 5000)


class TestDelineationMonotonicity:
    @pytest.mark.parametrize("record_id", ["1", "50", "100", "150", "200"])
    def test_monotonicity_per_lead(self, record_id):
        rec = load_record(record_id)
        for lead in LUDB_LEADS:
            d = rec.delineation[lead]
            n_beats = len(d.r_peak)
            for b in range(n_beats):
                positions = [
                    d.p_onset[b], d.p_peak[b], d.p_offset[b],
                    d.qrs_onset[b], d.r_peak[b], d.qrs_offset[b],
                    d.t_onset[b], d.t_peak[b], d.t_offset[b],
                ]
                valid = [p for p in positions if p >= 0]
                assert valid == sorted(valid), (
                    f"Record {record_id}, lead {lead}, beat {b}: "
                    f"delineation not monotonic: {positions}"
                )


class TestPerLeadIndependence:
    def test_r_peaks_vary_across_leads(self):
        rec = load_record("100")
        r_peaks = [rec.r_peaks[lead][0] for lead in LUDB_LEADS]
        # R-peak positions should vary across leads (cardiac vector rotation)
        assert len(set(r_peaks)) > 1, (
            f"All leads have identical R-peak positions: {r_peaks}"
        )

    def test_delineation_varies_across_leads(self):
        rec = load_record("100")
        for lead_a, lead_b in [("i", "v1"), ("ii", "v5"), ("avr", "v6")]:
            d_a = rec.delineation[lead_a]
            d_b = rec.delineation[lead_b]
            # R-peak positions should differ across leads
            assert not np.array_equal(d_a.r_peak, d_b.r_peak), (
                f"R-peak identical across leads {lead_a} and {lead_b}"
            )

    def test_all_leads_have_same_beat_count(self):
        rec = load_record("100")
        beat_counts = [len(rec.delineation[lead].r_peak) for lead in LUDB_LEADS]
        assert len(set(beat_counts)) == 1, (
            f"Beat counts vary across leads: {dict(zip(LUDB_LEADS, beat_counts))}"
        )


class TestParseRhythm:
    def test_record_1_rhythm(self):
        rhythms = _parse_rhythm("1", "/home/workspace/nexus/assisted-projects/multi-ecg/database/ludb")
        assert "Sinus bradycardia" in rhythms

    def test_record_100_rhythm(self):
        rhythms = _parse_rhythm("100", "/home/workspace/nexus/assisted-projects/multi-ecg/database/ludb")
        assert "Sinus rhythm" in rhythms

    def test_record_with_afib(self):
        # Record 8 has atrial fibrillation
        rhythms = _parse_rhythm("8", "/home/workspace/nexus/assisted-projects/multi-ecg/database/ludb")
        assert "Atrial fibrillation" in rhythms


class TestParseDiagnosis:
    def test_record_1_diagnosis(self):
        rec = load_record("1")
        assert rec.diagnosis is not None
        assert any("Left ventricular hypertrophy" in c for c in rec.diagnosis.codes)

    def test_record_100_diagnosis(self):
        rec = load_record("100")
        assert rec.diagnosis is not None
        assert any("Ischemia" in c for c in rec.diagnosis.codes)


class TestEdgeCases:
    def test_load_returns_different_records(self):
        r1 = load_record("1")
        r2 = load_record("2")
        assert not np.array_equal(r1.signal[:, :100], r2.signal[:, :100])

    def test_peak_order_is_sorted(self):
        rec = load_record("100")
        for lead in LUDB_LEADS:
            assert np.all(np.diff(rec.r_peaks[lead]) >= 0)

    def test_no_negative_samples(self):
        rec = load_record("100")
        for lead in LUDB_LEADS:
            assert np.all(rec.r_peaks[lead] >= 0)
            assert np.all(rec.r_peaks[lead] < rec.metadata.signal_length)
