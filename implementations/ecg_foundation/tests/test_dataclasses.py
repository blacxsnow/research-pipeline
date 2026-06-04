from __future__ import annotations

import numpy as np
import pytest

from src.data.ecg_record import (
    SignalMetadata,
    BeatAnnotations,
    Delineation,
    DiagnosisLabels,
    RecordAvailability,
    ECGRecord,
)


# ---------------------------------------------------------------------------
# SignalMetadata
# ---------------------------------------------------------------------------

class TestSignalMetadata:
    def test_valid(self):
        sm = SignalMetadata(
            lead_names=["MLII", "V1"],
            signal_length=5000,
            duration_seconds=10.0,
            source_fs=500,
            primary_lead="MLII",
        )
        assert sm.primary_lead == "MLII"

    def test_primary_lead_not_in_list(self):
        with pytest.raises(AssertionError):
            SignalMetadata(
                lead_names=["MLII", "V1"],
                signal_length=5000,
                duration_seconds=10.0,
                source_fs=500,
                primary_lead="V2",
            )

    def test_zero_signal_length(self):
        with pytest.raises(AssertionError):
            SignalMetadata(
                lead_names=["MLII"], signal_length=0,
                duration_seconds=10.0, source_fs=500, primary_lead="MLII",
            )

    def test_zero_source_fs(self):
        with pytest.raises(AssertionError):
            SignalMetadata(
                lead_names=["MLII"], signal_length=5000,
                duration_seconds=10.0, source_fs=0, primary_lead="MLII",
            )

    def test_zero_duration(self):
        with pytest.raises(AssertionError):
            SignalMetadata(
                lead_names=["MLII"], signal_length=5000,
                duration_seconds=0.0, source_fs=500, primary_lead="MLII",
            )


# ---------------------------------------------------------------------------
# BeatAnnotations
# ---------------------------------------------------------------------------

class TestBeatAnnotations:
    def test_valid(self):
        ba = BeatAnnotations(
            peaks=np.array([100, 200, 300], dtype=np.float64),
            labels=np.array([0, 1, 0], dtype=np.int64),
            label_schema="AHA7",
        )
        assert ba.peaks.shape == (3,)

    def test_shape_mismatch(self):
        with pytest.raises(AssertionError):
            BeatAnnotations(
                peaks=np.array([100, 200]),
                labels=np.array([0, 1, 2]),
                label_schema="AHA7",
            )

    def test_not_1d(self):
        with pytest.raises(AssertionError):
            BeatAnnotations(
                peaks=np.array([[100, 200]]),
                labels=np.array([[0, 1]]),
                label_schema="AHA7",
            )

    def test_empty(self):
        with pytest.raises(AssertionError):
            BeatAnnotations(
                peaks=np.array([], dtype=np.float64),
                labels=np.array([], dtype=np.int64),
                label_schema="AHA7",
            )

    def test_not_sorted(self):
        with pytest.raises(AssertionError):
            BeatAnnotations(
                peaks=np.array([200, 100, 300], dtype=np.float64),
                labels=np.array([0, 1, 0], dtype=np.int64),
                label_schema="AHA7",
            )

    def test_empty_schema(self):
        with pytest.raises(AssertionError):
            BeatAnnotations(
                peaks=np.array([100], dtype=np.float64),
                labels=np.array([0], dtype=np.int64),
                label_schema="",
            )


# ---------------------------------------------------------------------------
# Delineation
# ---------------------------------------------------------------------------

class TestDelineation:
    @staticmethod
    def make_valid(n=3):
        return Delineation(
            p_onset=np.array([100, 200, 300], dtype=np.float64),
            p_peak=np.array([120, 220, 320], dtype=np.float64),
            p_offset=np.array([140, 240, 340], dtype=np.float64),
            qrs_onset=np.array([160, 260, 360], dtype=np.float64),
            r_peak=np.array([180, 280, 380], dtype=np.float64),
            qrs_offset=np.array([200, 300, 400], dtype=np.float64),
            t_onset=np.array([300, 400, 500], dtype=np.float64),
            t_peak=np.array([350, 450, 550], dtype=np.float64),
            t_offset=np.array([400, 500, 600], dtype=np.float64),
        )

    def test_valid(self):
        d = self.make_valid(3)
        assert len(d.p_onset) == 3

    def test_length_mismatch(self):
        with pytest.raises(AssertionError):
            Delineation(
                p_onset=np.array([100, 200]),
                p_peak=np.array([120, 220, 320]),
                p_offset=np.array([140, 240]),
                qrs_onset=np.array([160, 260]),
                r_peak=np.array([180, 280]),
                qrs_offset=np.array([200, 300]),
                t_onset=np.array([300, 400]),
                t_peak=np.array([350, 450]),
                t_offset=np.array([400, 500]),
            )

    def test_not_1d(self):
        with pytest.raises(AssertionError):
            Delineation(
                p_onset=np.array([[100, 200]]),
                p_peak=np.array([[120, 220]]),
                p_offset=np.array([[140, 240]]),
                qrs_onset=np.array([[160, 260]]),
                r_peak=np.array([[180, 280]]),
                qrs_offset=np.array([[200, 300]]),
                t_onset=np.array([[300, 400]]),
                t_peak=np.array([[350, 450]]),
                t_offset=np.array([[400, 500]]),
            )

    def test_non_monotonic(self):
        with pytest.raises(AssertionError):
            Delineation(
                p_onset=np.array([200, 100], dtype=np.float64),
                p_peak=np.array([220, 120], dtype=np.float64),
                p_offset=np.array([240, 140], dtype=np.float64),
                qrs_onset=np.array([160, 260], dtype=np.float64),
                r_peak=np.array([180, 280], dtype=np.float64),
                qrs_offset=np.array([200, 300], dtype=np.float64),
                t_onset=np.array([300, 400], dtype=np.float64),
                t_peak=np.array([350, 450], dtype=np.float64),
                t_offset=np.array([400, 500], dtype=np.float64),
            )

    def test_allows_negative_sentinel(self):
        d = Delineation(
            p_onset=np.array([100, -1], dtype=np.float64),
            p_peak=np.array([120, -1], dtype=np.float64),
            p_offset=np.array([140, -1], dtype=np.float64),
            qrs_onset=np.array([-1, 260], dtype=np.float64),
            r_peak=np.array([180, 280], dtype=np.float64),
            qrs_offset=np.array([200, 300], dtype=np.float64),
            t_onset=np.array([300, 400], dtype=np.float64),
            t_peak=np.array([350, 450], dtype=np.float64),
            t_offset=np.array([400, 500], dtype=np.float64),
        )
        assert d.r_peak[0] == 180


# ---------------------------------------------------------------------------
# DiagnosisLabels
# ---------------------------------------------------------------------------

class TestDiagnosisLabels:
    def test_valid(self):
        dl = DiagnosisLabels(
            codes=["NORM", "IMI"],
            values=np.array([1.0, 0.0], dtype=np.float32),
            source_system="SCP",
        )
        assert len(dl.codes) == 2

    def test_length_mismatch(self):
        with pytest.raises(AssertionError):
            DiagnosisLabels(
                codes=["NORM", "IMI"],
                values=np.array([1.0], dtype=np.float32),
                source_system="SCP",
            )

    def test_duplicate_codes(self):
        with pytest.raises(AssertionError):
            DiagnosisLabels(
                codes=["NORM", "NORM"],
                values=np.array([1.0, 1.0], dtype=np.float32),
                source_system="SCP",
            )

    def test_empty_codes(self):
        with pytest.raises(AssertionError):
            DiagnosisLabels(
                codes=[],
                values=np.array([], dtype=np.float32),
                source_system="SCP",
            )

    def test_empty_source_system(self):
        with pytest.raises(AssertionError):
            DiagnosisLabels(
                codes=["NORM"],
                values=np.array([1.0], dtype=np.float32),
                source_system="",
            )

    def test_normalized_codes_optional(self):
        dl = DiagnosisLabels(
            codes=["NORM"],
            values=np.array([1.0], dtype=np.float32),
            source_system="SCP",
            normalized_codes=["normal ECG"],
        )
        assert dl.normalized_codes == ["normal ECG"]


# ---------------------------------------------------------------------------
# RecordAvailability
# ---------------------------------------------------------------------------

class TestRecordAvailability:
    def test_at_least_one_true(self):
        ra = RecordAvailability(has_r_peaks=True)
        assert ra.has_r_peaks

    def test_all_false_raises(self):
        with pytest.raises(AssertionError):
            RecordAvailability()

    def test_any_true_passes(self):
        for field in ("has_r_peaks", "has_beat_labels", "has_rhythm_labels",
                      "has_delineation", "has_diagnosis"):
            ra = RecordAvailability(**{field: True})
            assert getattr(ra, field)


# ---------------------------------------------------------------------------
# ECGRecord
# ---------------------------------------------------------------------------

class TestECGRecord:
    @staticmethod
    def make_minimal(availability_kwargs=None):
        if availability_kwargs is None:
            availability_kwargs = {"has_r_peaks": True}
        return ECGRecord(
            signal=np.zeros((2, 5000), dtype=np.float32),
            sampling_rate=500,
            metadata=SignalMetadata(
                lead_names=["MLII", "V1"],
                signal_length=5000,
                duration_seconds=10.0,
                source_fs=500,
                primary_lead="MLII",
            ),
            dataset_name="mitdb",
            record_id="synth_0",
            availability=RecordAvailability(**availability_kwargs),
            r_peaks={"MLII": np.array([100, 200, 300])},
        )

    def test_valid_minimal(self):
        rec = self.make_minimal()
        assert rec.signal.shape == (2, 5000)

    def test_signal_wrong_ndim(self):
        with pytest.raises(AssertionError):
            ECGRecord(
                signal=np.zeros(5000, dtype=np.float32),
                sampling_rate=500,
                metadata=SignalMetadata(
                    lead_names=["MLII"],
                    signal_length=5000,
                    duration_seconds=10.0,
                    source_fs=500,
                    primary_lead="MLII",
                ),
                dataset_name="test",
                record_id="synth_0",
                availability=RecordAvailability(has_r_peaks=True),
                r_peaks={"MLII": np.array([100])},
            )

    def test_signal_length_mismatch(self):
        with pytest.raises(AssertionError):
            ECGRecord(
                signal=np.zeros((2, 5000), dtype=np.float32),
                sampling_rate=500,
                metadata=SignalMetadata(
                    lead_names=["MLII", "V1"],
                    signal_length=4999,
                    duration_seconds=10.0,
                    source_fs=500,
                    primary_lead="MLII",
                ),
                dataset_name="test",
                record_id="synth_0",
                availability=RecordAvailability(has_r_peaks=True),
                r_peaks={"MLII": np.array([100])},
            )

    def test_availability_consistency_rpeaks(self):
        with pytest.raises(AssertionError):
            self.make_minimal({"has_r_peaks": True, "has_beat_labels": True})

    def test_availability_consistency_beatlabels(self):
        with pytest.raises(AssertionError):
            ECGRecord(
                signal=np.zeros((2, 5000), dtype=np.float32),
                sampling_rate=500,
                metadata=SignalMetadata(
                    lead_names=["MLII", "V1"],
                    signal_length=5000,
                    duration_seconds=10.0,
                    source_fs=500,
                    primary_lead="MLII",
                ),
                dataset_name="test",
                record_id="synth_0",
                availability=RecordAvailability(has_beat_labels=True),
            )

    def test_negative_sampling_rate(self):
        with pytest.raises(AssertionError):
            ECGRecord(
                signal=np.zeros((2, 5000), dtype=np.float32),
                sampling_rate=-1,
                metadata=SignalMetadata(
                    lead_names=["MLII", "V1"],
                    signal_length=5000,
                    duration_seconds=10.0,
                    source_fs=500,
                    primary_lead="MLII",
                ),
                dataset_name="test",
                record_id="synth_0",
                availability=RecordAvailability(has_r_peaks=True),
                r_peaks={"MLII": np.array([100])},
            )
