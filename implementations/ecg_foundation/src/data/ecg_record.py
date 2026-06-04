from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class SignalMetadata:
    lead_names: list[str]
    signal_length: int
    duration_seconds: float
    source_fs: int
    primary_lead: str

    def __post_init__(self):
        assert self.primary_lead in self.lead_names, (
            f"primary_lead '{self.primary_lead}' not in lead_names {self.lead_names}"
        )
        assert self.signal_length > 0, "signal_length must be positive"
        assert self.source_fs > 0, "source_fs must be positive"
        assert self.duration_seconds > 0, "duration_seconds must be positive"


@dataclass(frozen=True)
class BeatAnnotations:
    peaks: np.ndarray
    labels: np.ndarray
    label_schema: str

    def __post_init__(self):
        assert self.peaks.shape == self.labels.shape, (
            f"peaks shape {self.peaks.shape} != labels shape {self.labels.shape}"
        )
        assert self.peaks.ndim == 1, f"peaks must be 1D, got ndim={self.peaks.ndim}"
        assert len(self.peaks) > 0, "empty BeatAnnotations"
        assert np.all(np.diff(self.peaks) >= 0), "peaks must be sorted ascending"
        assert len(self.label_schema) > 0, "label_schema must be non-empty"


@dataclass(frozen=True)
class Delineation:
    p_onset: np.ndarray
    p_peak: np.ndarray
    p_offset: np.ndarray
    qrs_onset: np.ndarray
    r_peak: np.ndarray
    qrs_offset: np.ndarray
    t_onset: np.ndarray
    t_peak: np.ndarray
    t_offset: np.ndarray

    def __post_init__(self):
        n_fields = len(self.__dataclass_fields__)
        lengths = []
        for field_name in self.__dataclass_fields__:
            arr = getattr(self, field_name)
            assert arr.ndim == 1, f"{field_name}: expected 1D, got ndim={arr.ndim}"
            lengths.append(len(arr))
        n = lengths[0]
        assert all(
            l == n for l in lengths
        ), f"all delineation arrays must have same length, got {lengths}"
        # Each beat: present values must be monotonic
        for i in range(n):
            vals = [
                self.p_onset[i],
                self.p_peak[i],
                self.p_offset[i],
                self.qrs_onset[i],
                self.r_peak[i],
                self.qrs_offset[i],
                self.t_onset[i],
                self.t_peak[i],
                self.t_offset[i],
            ]
            present = [v for v in vals if v >= 0]
            if present != sorted(present):
                raise AssertionError(
                    f"Beat {i}: delineation not monotonic, got {vals}"
                )


@dataclass(frozen=True)
class DiagnosisLabels:
    codes: list[str]
    values: np.ndarray
    source_system: str
    normalized_codes: list[str] | None = None

    def __post_init__(self):
        assert len(self.codes) == len(self.values), (
            f"codes ({len(self.codes)}) != values ({len(self.values)})"
        )
        assert len(self.codes) > 0, "empty DiagnosisLabels"
        assert len(set(self.codes)) == len(self.codes), (
            f"duplicate codes present: {self.codes}"
        )
        assert len(self.source_system) > 0, "source_system must be non-empty"


@dataclass
class RecordAvailability:
    has_r_peaks: bool = False
    has_beat_labels: bool = False
    has_rhythm_labels: bool = False
    has_delineation: bool = False
    has_diagnosis: bool = False

    def __post_init__(self):
        assert any(
            [
                self.has_r_peaks,
                self.has_beat_labels,
                self.has_rhythm_labels,
                self.has_delineation,
                self.has_diagnosis,
            ]
        ), "At least one availability field must be True"


@dataclass
class ECGRecord:
    signal: np.ndarray
    sampling_rate: int
    metadata: SignalMetadata
    dataset_name: str
    record_id: str
    availability: RecordAvailability

    r_peaks: dict[str, np.ndarray] | None = None
    beat_annotations: dict[str, BeatAnnotations] | None = None
    delineation: dict[str, Delineation] | None = None
    rhythm_labels: list[str] | None = None
    diagnosis: DiagnosisLabels | None = None

    def __post_init__(self):
        assert self.signal.ndim == 2, (
            f"signal must be 2D (leads, time), got ndim={self.signal.ndim}"
        )
        assert self.sampling_rate > 0, "sampling_rate must be positive"
        assert (
            self.metadata.signal_length == self.signal.shape[-1]
        ), f"metadata.signal_length ({self.metadata.signal_length}) != signal.shape[-1] ({self.signal.shape[-1]})"

        if self.availability.has_r_peaks:
            assert self.r_peaks is not None, (
                "has_r_peaks=True but r_peaks is None"
            )
        if self.availability.has_beat_labels:
            assert self.beat_annotations is not None, (
                "has_beat_labels=True but beat_annotations is None"
            )
        if self.availability.has_rhythm_labels:
            assert self.rhythm_labels is not None, (
                "has_rhythm_labels=True but rhythm_labels is None"
            )
        if self.availability.has_delineation:
            assert self.delineation is not None, (
                "has_delineation=True but delineation is None"
            )
        if self.availability.has_diagnosis:
            assert self.diagnosis is not None, (
                "has_diagnosis=True but diagnosis is None"
            )
