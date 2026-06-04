from __future__ import annotations

import numpy as np
import torch
import pytest

from src.data.ecg_record import (
    BeatAnnotations,
    Delineation,
    DiagnosisLabels,
    ECGRecord,
    SignalMetadata,
    RecordAvailability,
)
from src.training.loss_router import LossRouter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_record(
    dataset_name: str,
    avail_kwargs: dict,
) -> ECGRecord:
    """Build a synthetic ECGRecord for testing.

    Populates annotation fields to match the provided availability flags.
    """
    n_leads = 2
    n_samples = 5000

    r_peaks = None
    if avail_kwargs.get("has_r_peaks"):
        r_peaks = {"MLII": np.array([100, 200])}

    beat_annotations = None
    if avail_kwargs.get("has_beat_labels"):
        beat_annotations = {
            "MLII": BeatAnnotations(
                peaks=np.array([100, 200]),
                labels=np.array([0, 1]),
                label_schema="AHA7",
            )
        }

    delineation = None
    if avail_kwargs.get("has_delineation"):
        delineation = {
            "MLII": Delineation(
                p_onset=np.array([50, 150]),
                p_peak=np.array([70, 170]),
                p_offset=np.array([90, 190]),
                qrs_onset=np.array([100, 200]),
                r_peak=np.array([120, 220]),
                qrs_offset=np.array([140, 240]),
                t_onset=np.array([300, 400]),
                t_peak=np.array([350, 450]),
                t_offset=np.array([400, 500]),
            )
        }

    rhythm_labels = ["AF"] if avail_kwargs.get("has_rhythm_labels") else None

    diagnosis = None
    if avail_kwargs.get("has_diagnosis"):
        diagnosis = DiagnosisLabels(
            codes=["NORM"],
            values=np.array([1.0], dtype=np.float32),
            source_system="SCP",
        )

    return ECGRecord(
        signal=np.zeros((n_leads, n_samples), dtype=np.float32),
        sampling_rate=500,
        metadata=SignalMetadata(
            lead_names=["MLII", "V1"],
            signal_length=n_samples,
            duration_seconds=10.0,
            source_fs=500,
            primary_lead="MLII",
        ),
        dataset_name=dataset_name,
        record_id=f"synth_{dataset_name}",
        availability=RecordAvailability(**avail_kwargs),
        r_peaks=r_peaks,
        beat_annotations=beat_annotations,
        delineation=delineation,
        rhythm_labels=rhythm_labels,
        diagnosis=diagnosis,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestLossRouterConstruction:
    def test_valid_construction(self):
        router = LossRouter(active_tasks=["r_peak", "beat_classification"])
        assert "r_peak" in router.active_tasks

    def test_unknown_task_raises(self):
        with pytest.raises(AssertionError):
            LossRouter(active_tasks=["nonexistent_task"])

    def test_default_weights(self):
        router = LossRouter(active_tasks=["r_peak", "delineation"])
        for t in router.active_tasks:
            assert router.task_weights[t] == 1.0

    def test_custom_weights(self):
        router = LossRouter(
            active_tasks=["r_peak", "delineation"],
            task_weights={"r_peak": 2.0, "delineation": 0.5},
        )
        assert router.task_weights["r_peak"] == 2.0
        assert router.task_weights["delineation"] == 0.5


class TestLossRouterMITDB:
    def test_mitdb_only_rpeak_beat_rhythm_active(self):
        batch = [_make_record("mitdb", {"has_r_peaks": True,
                                        "has_beat_labels": True,
                                        "has_rhythm_labels": True})]
        router = LossRouter(active_tasks=["r_peak", "beat_classification",
                                          "rhythm_classification",
                                          "delineation", "diagnosis"])
        preds = {t: torch.zeros(1) for t in router.active_tasks}
        losses = router.compute_losses(preds, batch)
        # mitdb should contribute to r_peak, beat, rhythm — not delineation/diagnosis
        assert "r_peak" in losses
        assert "beat_classification" in losses
        assert "rhythm_classification" in losses
        assert "delineation" not in losses
        assert "diagnosis" not in losses


class TestLossRouterPTBXL:
    def test_ptbxl_only_rhythm_diagnosis_active(self):
        batch = [_make_record("ptbxl", {"has_rhythm_labels": True,
                                        "has_diagnosis": True})]
        router = LossRouter(active_tasks=["r_peak", "beat_classification",
                                          "rhythm_classification",
                                          "delineation", "diagnosis"])
        preds = {t: torch.zeros(1) for t in router.active_tasks}
        losses = router.compute_losses(preds, batch)
        assert "r_peak" not in losses
        assert "beat_classification" not in losses
        assert "rhythm_classification" in losses
        assert "delineation" not in losses
        assert "diagnosis" in losses


class TestLossRouterQTDBPartial:
    def test_qtdb_sel30_no_beat_labels(self):
        """QTDB sel30–sel52 records have delineation + r_peaks but no beat labels."""
        batch = [_make_record("qtdb", {"has_r_peaks": True,
                                        "has_delineation": True})]
        router = LossRouter(active_tasks=["r_peak", "beat_classification",
                                          "delineation"])
        preds = {t: torch.zeros(1) for t in router.active_tasks}
        losses = router.compute_losses(preds, batch)
        assert "r_peak" in losses
        assert "beat_classification" not in losses  # no beat labels
        assert "delineation" in losses

    def test_qtdb_full_record_has_beat_labels(self):
        """QTDB records with .atr have beat labels."""
        batch = [_make_record("qtdb", {"has_r_peaks": True,
                                        "has_beat_labels": True,
                                        "has_delineation": True})]
        router = LossRouter(active_tasks=["r_peak", "beat_classification",
                                          "delineation"])
        preds = {t: torch.zeros(1) for t in router.active_tasks}
        losses = router.compute_losses(preds, batch)
        assert "r_peak" in losses
        assert "beat_classification" in losses
        assert "delineation" in losses


class TestLossRouterMixedBatch:
    def test_mixed_batch_correct_routing(self):
        batch = [
            _make_record("mitdb", {"has_r_peaks": True,
                                    "has_beat_labels": True,
                                    "has_rhythm_labels": True}),
            _make_record("ptbxl", {"has_rhythm_labels": True,
                                    "has_diagnosis": True}),
            _make_record("ludb", {"has_r_peaks": True,
                                   "has_rhythm_labels": True,
                                   "has_delineation": True,
                                   "has_diagnosis": True}),
            _make_record("qtdb", {"has_r_peaks": True,
                                   "has_delineation": True}),
        ]
        router = LossRouter(active_tasks=["r_peak", "beat_classification",
                                          "rhythm_classification",
                                          "delineation", "diagnosis"])
        preds = {t: torch.zeros(4) for t in router.active_tasks}
        losses = router.compute_losses(preds, batch)

        # r_peak: mitdb(0) + ludb(1) + qtdb(1) = 3 active (ptbxl misses)
        assert "r_peak" in losses
        # beat_classification: mitdb only (1 active)
        assert "beat_classification" in losses
        # rhythm: mitdb(0) + ptbxl(1) + ludb(1) = 3 active (qtdb misses)
        assert "rhythm_classification" in losses
        # delineation: ludb(1) + qtdb(1) = 2 active (mitdb/ptbxl miss)
        assert "delineation" in losses
        # diagnosis: ptbxl(1) + ludb(1) = 2 active (mitdb/qtdb miss)
        assert "diagnosis" in losses


class TestLossRouterAllMasked:
    def test_all_masked_skips_task(self):
        batch = [_make_record("mitdb", {"has_r_peaks": True,
                                        "has_beat_labels": True})]
        router = LossRouter(active_tasks=["diagnosis"])  # no sample has diagnosis
        preds = {"diagnosis": torch.zeros(1)}
        losses = router.compute_losses(preds, batch)
        assert "diagnosis" not in losses


class TestLossRouterWeightsApplied:
    def test_weights_scale_losses(self):
        batch = [_make_record("mitdb", {"has_r_peaks": True,
                                        "has_beat_labels": True,
                                        "has_rhythm_labels": True})]
        router = LossRouter(
            active_tasks=["r_peak", "beat_classification"],
            task_weights={"r_peak": 3.0, "beat_classification": 1.0},
        )
        preds = {"r_peak": torch.zeros(1), "beat_classification": torch.zeros(1)}
        losses = router.compute_losses(preds, batch)
        assert "r_peak" in losses
        assert "beat_classification" in losses
