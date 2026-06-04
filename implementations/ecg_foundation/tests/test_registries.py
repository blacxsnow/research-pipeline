from __future__ import annotations

import pytest

from src.data.ecg_record import RecordAvailability
from src.data.ontologies import (
    BEAT_SCHEMA_REGISTRY,
    RHYTHM_SCHEMA_REGISTRY,
    DIAGNOSIS_SCHEMA_REGISTRY,
)
from src.data.dataset_capabilities import (
    DATASET_CAPABILITIES,
    DATASET_TASK_MATRIX,
)
from src.training.task_registry import TASK_REGISTRY
from src.evaluation.evaluation_registry import EVALUATION_REGISTRY


class TestNoDuplicateTasks:
    def test_no_duplicate_task_names(self):
        assert len(TASK_REGISTRY) == len(set(TASK_REGISTRY.keys()))


class TestNoDuplicateOntologyClasses:
    def test_beat_schema_no_duplicates(self):
        for name, onto in BEAT_SCHEMA_REGISTRY.items():
            assert len(onto.classes) == len(set(onto.classes)), (
                f"duplicates in {name}"
            )

    def test_rhythm_schema_no_duplicates(self):
        for name, onto in RHYTHM_SCHEMA_REGISTRY.items():
            assert len(onto.classes) == len(set(onto.classes)), (
                f"duplicates in {name}"
            )

    def test_diagnosis_schema_no_duplicates(self):
        for name, onto in DIAGNOSIS_SCHEMA_REGISTRY.items():
            assert len(onto.classes) == len(set(onto.classes)), (
                f"duplicates in {name}"
            )


class TestEvaluationProtocolsExist:
    def test_all_task_protocols_in_registry(self):
        for task_name, task_def in TASK_REGISTRY.items():
            assert task_def.evaluation_protocol in EVALUATION_REGISTRY, (
                f"Task '{task_name}': protocol '{task_def.evaluation_protocol}' "
                f"not in EVALUATION_REGISTRY"
            )


class TestRequiresAvailabilityValid:
    def test_all_task_avail_fields_exist(self):
        valid = set(RecordAvailability.__dataclass_fields__.keys())
        for task_name, task_def in TASK_REGISTRY.items():
            assert task_def.requires_availability in valid, (
                f"Task '{task_name}': requires_availability="
                f"'{task_def.requires_availability}' not a RecordAvailability field"
            )


class TestDatasetTaskMatrixConsistency:
    def test_matrix_tasks_exist_in_task_registry(self):
        for ds_name, entry in DATASET_TASK_MATRIX.items():
            for task in entry.supported_tasks:
                assert task in TASK_REGISTRY, (
                    f"Dataset '{ds_name}' references unknown task '{task}'"
                )

    def test_matrix_keys_match_capabilities(self):
        assert set(DATASET_TASK_MATRIX.keys()) == set(DATASET_CAPABILITIES.keys()), (
            f"matrix keys {set(DATASET_TASK_MATRIX.keys())} != "
            f"capability keys {set(DATASET_CAPABILITIES.keys())}"
        )


class TestLabelQuality:
    def test_all_ontologies_have_valid_quality(self):
        for registry in (BEAT_SCHEMA_REGISTRY, RHYTHM_SCHEMA_REGISTRY,
                         DIAGNOSIS_SCHEMA_REGISTRY):
            for name, onto in registry.items():
                assert onto.label_quality in ("gold", "silver", "weak"), (
                    f"{name}: invalid quality '{onto.label_quality}'"
                )


class TestOntologySourceDatasets:
    def test_all_source_datasets_known(self):
        known = set(DATASET_CAPABILITIES.keys())
        for registry in (BEAT_SCHEMA_REGISTRY, RHYTHM_SCHEMA_REGISTRY,
                         DIAGNOSIS_SCHEMA_REGISTRY):
            for name, onto in registry.items():
                for ds in onto.source_datasets:
                    assert ds in known, (
                        f"ontology '{name}' references unknown dataset '{ds}'"
                    )
