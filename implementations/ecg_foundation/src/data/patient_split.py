from __future__ import annotations

import numpy as np
from collections import defaultdict
from typing import Iterator


class PatientSplitStrategy:
    """Patient-level train/validation/test splitting strategies.
    
    POLICY-SPLIT-001: Train/Validation/Test must be split by Patient,
    never by Record, to prevent data leakage.
    
    Usage:
        strategy = PatientLevelStratified()
        splits = strategy.split(records, patient_ids, labels)
    """
    
    @staticmethod
    def get_patient_id(record_id: str) -> str:
        """Extract patient ID from record_id.
        
        Supports:
        - PTB: "patientXXX/sXXX_re" -> "patientXXX"
        - PTBXL: "records100/XXXXX/XXXXX_lr" -> patient_id from metadata
        - Generic: first path component
        """
        return record_id.split('/')[0]


class PatientLevelRandom(PatientSplitStrategy):
    """Random split by patient."""
    
    def __init__(self, train_ratio: float = 0.7, val_ratio: float = 0.15, 
                 test_ratio: float = 0.15, seed: int = 42):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
    
    def split(self, records: list[str], patient_ids: list[str]) -> dict[str, list[str]]:
        """Split records into train/val/test by patient."""
        rng = np.random.RandomState(self.seed)
        
        unique_patients = list(set(patient_ids))
        rng.shuffle(unique_patients)
        
        n_train = int(len(unique_patients) * self.train_ratio)
        n_val = int(len(unique_patients) * self.val_ratio)
        
        train_patients = set(unique_patients[:n_train])
        val_patients = set(unique_patients[n_train:n_train + n_val])
        test_patients = set(unique_patients[n_train + n_val:])
        
        return {
            'train': [r for r, p in zip(records, patient_ids) if p in train_patients],
            'val': [r for r, p in zip(records, patient_ids) if p in val_patients],
            'test': [r for r, p in zip(records, patient_ids) if p in test_patients],
        }
    
    def split_indices(self, patient_ids: list[str]) -> dict[str, list[int]]:
        """Split indices into train/val/test by patient."""
        rng = np.random.RandomState(self.seed)
        
        unique_patients = list(set(patient_ids))
        rng.shuffle(unique_patients)
        
        n_train = int(len(unique_patients) * self.train_ratio)
        n_val = int(len(unique_patients) * self.val_ratio)
        
        train_patients = set(unique_patients[:n_train])
        val_patients = set(unique_patients[n_train:n_train + n_val])
        test_patients = set(unique_patients[n_train + n_val:])
        
        return {
            'train': [i for i, p in enumerate(patient_ids) if p in train_patients],
            'val': [i for i, p in enumerate(patient_ids) if p in val_patients],
            'test': [i for i, p in enumerate(patient_ids) if p in test_patients],
        }


class PatientLevelStratified(PatientSplitStrategy):
    """Stratified split by patient, preserving class distribution."""
    
    def __init__(self, train_ratio: float = 0.7, val_ratio: float = 0.15,
                 test_ratio: float = 0.15, seed: int = 42):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
    
    def split(self, records: list[str], patient_ids: list[str], 
              labels: list[str | int]) -> dict[str, list[str]]:
        """Split records into train/val/test by patient, stratified by labels."""
        rng = np.random.RandomState(self.seed)
        
        # Group patients by their primary label
        patient_to_label = {}
        for r, p, l in zip(records, patient_ids, labels):
            if p not in patient_to_label:
                patient_to_label[p] = l
        
        # Group patients by label
        label_to_patients = defaultdict(list)
        for p, l in patient_to_label.items():
            label_to_patients[l].append(p)
        
        train_patients = set()
        val_patients = set()
        test_patients = set()
        
        for label, patients in label_to_patients.items():
            rng.shuffle(patients)
            n_train = int(len(patients) * self.train_ratio)
            n_val = int(len(patients) * self.val_ratio)
            
            train_patients.update(patients[:n_train])
            val_patients.update(patients[n_train:n_train + n_val])
            test_patients.update(patients[n_train + n_val:])
        
        return {
            'train': [r for r, p in zip(records, patient_ids) if p in train_patients],
            'val': [r for r, p in zip(records, patient_ids) if p in val_patients],
            'test': [r for r, p in zip(records, patient_ids) if p in test_patients],
        }
    
    def split_indices(self, patient_ids: list[str], 
                      labels: list[str | int]) -> dict[str, list[int]]:
        """Split indices into train/val/test by patient, stratified by labels."""
        rng = np.random.RandomState(self.seed)
        
        # Group patients by their primary label
        patient_to_label = {}
        for i, (p, l) in enumerate(zip(patient_ids, labels)):
            if p not in patient_to_label:
                patient_to_label[p] = l
        
        # Group patients by label
        label_to_patients = defaultdict(list)
        for p, l in patient_to_label.items():
            label_to_patients[l].append(p)
        
        train_patients = set()
        val_patients = set()
        test_patients = set()
        
        for label, patients in label_to_patients.items():
            rng.shuffle(patients)
            n_train = int(len(patients) * self.train_ratio)
            n_val = int(len(patients) * self.val_ratio)
            
            train_patients.update(patients[:n_train])
            val_patients.update(patients[n_train:n_train + n_val])
            test_patients.update(patients[n_train + n_val:])
        
        return {
            'train': [i for i, p in enumerate(patient_ids) if p in train_patients],
            'val': [i for i, p in enumerate(patient_ids) if p in val_patients],
            'test': [i for i, p in enumerate(patient_ids) if p in test_patients],
        }


class LeaveOnePatientOut(PatientSplitStrategy):
    """Leave-One-Patient-Out cross-validation."""
    
    def split(self, records: list[str], patient_ids: list[str]) -> Iterator[dict[str, list[str]]]:
        """Yield train/test splits, leaving one patient out each time."""
        unique_patients = list(set(patient_ids))
        
        for test_patient in unique_patients:
            train_records = [r for r, p in zip(records, patient_ids) if p != test_patient]
            test_records = [r for r, p in zip(records, patient_ids) if p == test_patient]
            
            yield {
                'train': train_records,
                'test': test_records,
                'val': [],  # No validation in LOPO
            }
    
    def split_indices(self, patient_ids: list[str]) -> Iterator[dict[str, list[int]]]:
        """Yield train/test indices, leaving one patient out each time."""
        unique_patients = list(set(patient_ids))
        
        for test_patient in unique_patients:
            train_indices = [i for i, p in enumerate(patient_ids) if p != test_patient]
            test_indices = [i for i, p in enumerate(patient_ids) if p == test_patient]
            
            yield {
                'train': train_indices,
                'test': test_indices,
                'val': [],
            }


class GroupKFold(PatientSplitStrategy):
    """K-Fold cross-validation grouped by patient."""
    
    def __init__(self, n_splits: int = 5, seed: int = 42):
        self.n_splits = n_splits
        self.seed = seed
    
    def split(self, records: list[str], patient_ids: list[str]) -> Iterator[dict[str, list[str]]]:
        """Yield train/val splits for each fold."""
        rng = np.random.RandomState(self.seed)
        
        unique_patients = list(set(patient_ids))
        rng.shuffle(unique_patients)
        
        fold_sizes = np.full(self.n_splits, len(unique_patients) // self.n_splits)
        fold_sizes[:len(unique_patients) % self.n_splits] += 1
        
        current = 0
        for fold_size in fold_sizes:
            test_patients = set(unique_patients[current:current + fold_size])
            train_patients = set(unique_patients) - test_patients
            
            yield {
                'train': [r for r, p in zip(records, patient_ids) if p in train_patients],
                'val': [r for r, p in zip(records, patient_ids) if p in test_patients],
                'test': [],  # Held out separately
            }
            
            current += fold_size
    
    def split_indices(self, patient_ids: list[str]) -> Iterator[dict[str, list[int]]]:
        """Yield train/val indices for each fold."""
        rng = np.random.RandomState(self.seed)
        
        unique_patients = list(set(patient_ids))
        rng.shuffle(unique_patients)
        
        fold_sizes = np.full(self.n_splits, len(unique_patients) // self.n_splits)
        fold_sizes[:len(unique_patients) % self.n_splits] += 1
        
        current = 0
        for fold_size in fold_sizes:
            test_patients = set(unique_patients[current:current + fold_size])
            
            yield {
                'train': [i for i, p in enumerate(patient_ids) if p not in test_patients],
                'val': [i for i, p in enumerate(patient_ids) if p in test_patients],
                'test': [],
            }
            
            current += fold_size
