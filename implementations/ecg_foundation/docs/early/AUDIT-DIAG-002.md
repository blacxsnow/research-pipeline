# AUDIT-DIAG-002: PTB Patient-Level Leakage Audit

## Objective

Prevent data leakage by verifying patient identifiers can be extracted and analyzing patient vs record counts per class.

## Class Distribution

| Class | Patients | Records | Records/Patient |
|-------|----------|---------|-----------------|
| Healthy | 52 | 80 | 1.54 |
| MI | 148 | 368 | 2.49 |
| Other | 90 | 101 | 1.12 |
| **Total** | **290** | **549** | **1.89** |

## Patient Identifier Format

**Record ID format**: `patientXXX/sXXX_re`

**Patient ID extraction**:
```python
patient_id = record_id.split('/')[0]  # e.g., "patient001"
```

**Verified**: Patient IDs are consistent prefixes of record IDs.

## Multi-Record Patients (Leakage Risk)

| Metric | Value |
|--------|-------|
| Total patients | 290 |
| Multi-record patients | 113 (39.0%) |
| Max records per patient | 7 |
| Mean records per patient | 1.89 |

## Leakage Scenario

**Without patient-level splitting**:
- Patient A, record 1 → train
- Patient A, record 2 → test
- **Result**: Severe data leakage (model sees same patient in train/test)

**With patient-level splitting**:
- Patient A, ALL records → train (or test, never both)
- **Result**: No leakage

## Required Splitting Strategy

### Train/Validation/Test Split

```python
def patient_level_split(records, patient_ids, train_ratio=0.7, val_ratio=0.15):
    """Split by patient, not by record."""
    unique_patients = list(set(patient_ids))
    random.shuffle(unique_patients)
    
    n_train = int(len(unique_patients) * train_ratio)
    n_val = int(len(unique_patients) * val_ratio)
    
    train_patients = set(unique_patients[:n_train])
    val_patients = set(unique_patients[n_train:n_train+n_val])
    test_patients = set(unique_patients[n_train+n_val:])
    
    # Assign ALL records of each patient to the same split
    train_records = [r for r, p in zip(records, patient_ids) if p in train_patients]
    val_records = [r for r, p in zip(records, patient_ids) if p in val_patients]
    test_records = [r for r, p in zip(records, patient_ids) if p in test_patients]
    
    return train_records, val_records, test_records
```

### Cross-Validation (Leave-One-Patient-Out)

```python
def leave_one_patient_out(records, patient_ids):
    """LOO-CV by patient."""
    unique_patients = list(set(patient_ids))
    for test_patient in unique_patients:
        train_records = [r for r, p in zip(records, patient_ids) if p != test_patient]
        test_records = [r for r, p in zip(records, patient_ids) if p == test_patient]
        yield train_records, test_records
```

## Architecture Compatibility

### ECGRecord.record_id

The `record_id` field stores the full path (`patientXXX/sXXX_re`), which includes the patient ID as a prefix.

**Patient ID extraction**: `record_id.split('/')[0]`

No architecture changes required. Patient-level splitting can be implemented at the data loader level.

## Recommended Implementation

### Option 1: Patient-Aware Dataset Class (Preferred)

```python
class PTBDataset(Dataset):
    def __init__(self, records, patient_ids, transform=None):
        self.records = records
        self.patient_ids = patient_ids
        self.transform = transform
    
    def __getitem__(self, idx):
        record = self.records[idx]
        patient_id = self.patient_ids[idx]
        # ... load record ...
        return signal, label, patient_id
```

### Option 2: Split Before Loading

```python
# Split patient IDs first
train_patients, val_patients, test_patients = patient_level_split(...)

# Then load only records from split patients
train_records = [r for r in all_records if r.split('/')[0] in train_patients]
```

## Conclusion

**Patient-level splitting is essential for PTB.** The dataset has 113 multi-record patients (39%), with up to 7 records per patient.

Patient identifiers are extractable from `record_id` without architecture changes. The splitting strategy should be implemented at the dataset/dataloader level, not in the core dataclasses.
