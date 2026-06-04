# AUDIT-DIAG-003: PTBXL Patient/Label Structure Audit

## Objective

Document patient structure, label structure, and leakage risk for PTBXL before implementing the loader.

## Patient Structure

| Metric | Value |
|--------|-------|
| Total records | 21,799 |
| Unique patients | 18,869 |
| Records per patient (min) | 1 |
| Records per patient (max) | 10 |
| Records per patient (mean) | 1.2 |
| Records per patient (median) | 1.0 |
| Multi-record patients | 2,111 (11.2%) |

**Patient ID column**: `patient_id` in ptbxl_database.csv

## Label Structure

### SCP Code Hierarchy

```
SCP Statements (71 codes)
├── Diagnostic (44 codes)
│   └── Superclasses: STTC, NORM, MI, HYP, CD
├── Form (19 codes)
└── Rhythm (12 codes)
    └── SR, AFIB, STACH, SARRH, SBRAD, PACE, SVARR, BIGU, AFLT, SVTAC, PSVT, TRIGU
```

### Superclasses (5)

| Superclass | Description |
|------------|-------------|
| NORM | Normal ECG |
| MI | Myocardial Infarction |
| STTC | ST-T Change |
| HYP | Hypertrophy |
| CD | Conduction Disturbance |

### Rhythm Codes (12)

| Code | Description | Count |
|------|-------------|-------|
| SR | Sinus Rhythm | 16,748 |
| AFIB | Atrial Fibrillation | 1,514 |
| STACH | Sinus Tachycardia | 826 |
| SARRH | Sinus Arrhythmia | 772 |
| SBRAD | Sinus Bradycardia | 637 |
| PACE | Paced Rhythm | 294 |
| SVARR | Supraventricular Arrhythmia | 157 |
| BIGU | Bigeminy | 82 |
| AFLT | Atrial Flutter | 73 |
| SVTAC | SVT Tachycardia | 27 |
| PSVT | Paroxysmal SVT | 24 |
| TRIGU | Trigeminy | 20 |

### Multi-Label Nature

Each record can have multiple SCP codes. Example:
```python
{'NORM': 100.0, 'LVOLT': 0.0, 'SR': 0.0}
```

The values represent statement scores (0-100). Codes with score > 0 are considered present.

## Leakage Risk

### Patient Identifiers

- **Exist**: Yes (`patient_id` column)
- **Multiple ECGs**: Yes (2,111 patients have 2-10 ECGs)
- **Leakage risk**: **HIGH** — must split by patient

### Required Splitting Strategy

Use `PatientLevelStratified` from `src/data/patient_split.py`:

```python
from src.data.patient_split import PatientLevelStratified

strategy = PatientLevelStratified(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
splits = strategy.split(records, patient_ids, labels)
```

### Pre-Computed Folds

PTBXL provides 10 stratification folds (`strat_fold` column). These are **record-level**, not patient-level. Use with caution:

```python
# NOT recommended for training (record-level split)
# Use for evaluation only
train_df = df[df['strat_fold'] <= 8]
val_df = df[df['strat_fold'] == 9]
test_df = df[df['strat_fold'] == 10]
```

**For training**: Always use patient-level splitting.

## Architecture Compatibility

### ECGRecord.record_id

The `record_id` field stores the full path (e.g., `records100/00000/00001_lr`). Patient ID is available via `patient_id` column in CSV.

**No architecture changes required.** Patient-level splitting can be implemented at the dataset/dataloader level.

## Recommended Implementation

### PTBXL Dataset Class

```python
class PTBXLDatabase:
    def __init__(self, ptbxl_path, sampling_rate=100):
        self.df = pd.read_csv(f"{ptbxl_path}/ptbxl_database.csv")
        self.ptbxl_path = ptbxl_path
        self.sampling_rate = sampling_rate
    
    def get_patient_ids(self):
        return self.df['patient_id'].tolist()
    
    def get_records(self):
        col = 'filename_lr' if self.sampling_rate == 100 else 'filename_hr'
        return self.df[col].tolist()
    
    def get_labels(self, task='diagnosis'):
        if task == 'rhythm':
            return self._extract_rhythm_labels()
        elif task == 'diagnosis':
            return self._extract_diagnosis_labels()
```

## Conclusion

**PTBXL requires patient-level splitting.** The dataset has 2,111 multi-record patients (11.2%), with up to 10 ECGs per patient.

Patient identifiers are available via `patient_id` column. The `PatientLevelStratified` strategy should be used for train/val/test splitting.

Architecture is stable — no changes required.
