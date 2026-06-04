from __future__ import annotations

from src.training.task_registry import TASK_REGISTRY

EVALUATION_REGISTRY: dict[str, str] = {
    "rpeak_matching": "RPeakEvaluator",
    "multilabel_classification": "MultiLabelEvaluator",
    "delineation_mae": "DelineationMAEEvaluator",
    "per_beat_classification": "PerBeatClassificationEvaluator",
    "binary_classification": "BinaryClassificationEvaluator",
}


def validate_evaluation_registry() -> None:
    """Ensure all task evaluation_protocol values have registry entries."""
    for task_name, task_def in TASK_REGISTRY.items():
        assert task_def.evaluation_protocol in EVALUATION_REGISTRY, (
            f"Task '{task_name}' references unknown protocol "
            f"'{task_def.evaluation_protocol}'"
        )


validate_evaluation_registry()
