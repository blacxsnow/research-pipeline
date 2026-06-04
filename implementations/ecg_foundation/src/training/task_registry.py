from __future__ import annotations

from dataclasses import dataclass, field
from src.data.ecg_record import RecordAvailability


@dataclass(frozen=True)
class TaskDefinition:
    name: str
    output_type: str
    loss_fn: str
    metrics: tuple[str, ...]
    evaluation_protocol: str
    head_type: str
    requires_availability: str


TASK_REGISTRY: dict[str, TaskDefinition] = {
    "r_peak": TaskDefinition(
        name="r_peak",
        output_type="per_sample",
        loss_fn="bce_with_gaussian",
        metrics=("sensitivity", "ppv", "f1"),
        evaluation_protocol="rpeak_matching",
        head_type="RPeakHead",
        requires_availability="has_r_peaks",
    ),
    "beat_classification": TaskDefinition(
        name="beat_classification",
        output_type="per_beat",
        loss_fn="cross_entropy",
        metrics=("sensitivity", "ppv", "f1"),
        evaluation_protocol="per_beat_classification",
        head_type="BeatHead",
        requires_availability="has_beat_labels",
    ),
    "rhythm_classification": TaskDefinition(
        name="rhythm_classification",
        output_type="per_sequence",
        loss_fn="bce",
        metrics=("auc_roc", "f1"),
        evaluation_protocol="multilabel_classification",
        head_type="RhythmHead",
        requires_availability="has_rhythm_labels",
    ),
    "delineation": TaskDefinition(
        name="delineation",
        output_type="delineation_map",
        loss_fn="bce",
        metrics=("mae", "rmse"),
        evaluation_protocol="delineation_mae",
        head_type="DelineationHead",
        requires_availability="has_delineation",
    ),
    "diagnosis": TaskDefinition(
        name="diagnosis",
        output_type="per_sequence",
        loss_fn="bce",
        metrics=("auc_roc", "f1", "auc_pr"),
        evaluation_protocol="multilabel_classification",
        head_type="DiagnosticHead",
        requires_availability="has_diagnosis",
    ),
}


def validate_registry() -> None:
    """Run at import time to catch misconfiguration early."""
    valid_avail = set(RecordAvailability.__dataclass_fields__.keys())
    for name, task in TASK_REGISTRY.items():
        assert task.name == name, f"key '{name}' != task.name '{task.name}'"
        assert task.requires_availability in valid_avail, (
            f"task '{name}': invalid requires_availability "
            f"'{task.requires_availability}'; valid: {valid_avail}"
        )


validate_registry()
