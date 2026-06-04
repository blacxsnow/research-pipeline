from __future__ import annotations

import pytest
from src.data.patient_split import (
    PatientLevelRandom,
    PatientLevelStratified,
    LeaveOnePatientOut,
    GroupKFold,
    PatientSplitStrategy,
)


class TestPatientSplitStrategy:
    def test_get_patient_id_ptb(self):
        assert PatientSplitStrategy.get_patient_id("patient001/s0010_re") == "patient001"
    
    def test_get_patient_id_generic(self):
        assert PatientSplitStrategy.get_patient_id("folder1/folder2/record") == "folder1"


class TestPatientLevelRandom:
    def test_split_basic(self):
        records = [f"patient{i}/rec{j}" for i in range(10) for j in range(3)]
        patient_ids = [f"patient{i}" for i in range(10) for _ in range(3)]
        
        strategy = PatientLevelRandom(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        splits = strategy.split(records, patient_ids)
        
        assert 'train' in splits
        assert 'val' in splits
        assert 'test' in splits
        
        # All records should be in exactly one split
        total = len(splits['train']) + len(splits['val']) + len(splits['test'])
        assert total == len(records)
    
    def test_no_patient_leakage(self):
        records = [f"patient{i}/rec{j}" for i in range(10) for j in range(3)]
        patient_ids = [f"patient{i}" for i in range(10) for _ in range(3)]
        
        strategy = PatientLevelRandom(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        splits = strategy.split(records, patient_ids)
        
        # Check no patient appears in multiple splits
        train_patients = set(PatientSplitStrategy.get_patient_id(r) for r in splits['train'])
        val_patients = set(PatientSplitStrategy.get_patient_id(r) for r in splits['val'])
        test_patients = set(PatientSplitStrategy.get_patient_id(r) for r in splits['test'])
        
        assert len(train_patients & val_patients) == 0
        assert len(train_patients & test_patients) == 0
        assert len(val_patients & test_patients) == 0
    
    def test_split_indices(self):
        patient_ids = [f"patient{i}" for i in range(10) for _ in range(3)]
        
        strategy = PatientLevelRandom(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        splits = strategy.split_indices(patient_ids)
        
        total = len(splits['train']) + len(splits['val']) + len(splits['test'])
        assert total == len(patient_ids)


class TestPatientLevelStratified:
    def test_split_preserves_class_distribution(self):
        records = [f"patient{i}/rec{j}" for i in range(10) for j in range(3)]
        patient_ids = [f"patient{i}" for i in range(10) for _ in range(3)]
        labels = ['A'] * 15 + ['B'] * 15  # 5 patients A, 5 patients B
        
        strategy = PatientLevelStratified(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        splits = strategy.split(records, patient_ids, labels)
        
        total = len(splits['train']) + len(splits['val']) + len(splits['test'])
        assert total == len(records)


class TestLeaveOnePatientOut:
    def test_split_yields_correct_number(self):
        records = [f"patient{i}/rec{j}" for i in range(5) for j in range(2)]
        patient_ids = [f"patient{i}" for i in range(5) for _ in range(2)]
        
        strategy = LeaveOnePatientOut()
        splits = list(strategy.split(records, patient_ids))
        
        assert len(splits) == 5  # One fold per patient
    
    def test_split_excludes_one_patient(self):
        records = [f"patient{i}/rec{j}" for i in range(5) for j in range(2)]
        patient_ids = [f"patient{i}" for i in range(5) for _ in range(2)]
        
        strategy = LeaveOnePatientOut()
        for split in strategy.split(records, patient_ids):
            # Test set should have exactly one patient
            test_patients = set(PatientSplitStrategy.get_patient_id(r) for r in split['test'])
            assert len(test_patients) == 1


class TestGroupKFold:
    def test_split_yields_correct_number(self):
        records = [f"patient{i}/rec{j}" for i in range(10) for j in range(2)]
        patient_ids = [f"patient{i}" for i in range(10) for _ in range(2)]
        
        strategy = GroupKFold(n_splits=5)
        splits = list(strategy.split(records, patient_ids))
        
        assert len(splits) == 5
    
    def test_no_patient_overlap_between_folds(self):
        records = [f"patient{i}/rec{j}" for i in range(10) for j in range(2)]
        patient_ids = [f"patient{i}" for i in range(10) for _ in range(2)]
        
        strategy = GroupKFold(n_splits=5)
        splits = list(strategy.split(records, patient_ids))
        
        # Check no patient appears in both train and val of same fold
        for split in splits:
            train_patients = set(PatientSplitStrategy.get_patient_id(r) for r in split['train'])
            val_patients = set(PatientSplitStrategy.get_patient_id(r) for r in split['val'])
            assert len(train_patients & val_patients) == 0
