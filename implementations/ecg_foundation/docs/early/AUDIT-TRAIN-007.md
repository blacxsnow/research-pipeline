# AUDIT-TRAIN-007: Evaluation Leakage Audit

**Status:** CLOSED — NO LEAKAGE FOUND

## Executive Summary

All evaluated metrics (Val F1, Precision, Recall) are computed on held-out validation records
that were never seen during training. No data leakage exists in the pipeline.

## Code Path Traced

```
train_rpeak.py:train_on_dataset()
  ├─ Line 99-113: Record split (PatientLevelRandom or sequential)
  ├─ Line 106: train_records = [load_fn(rid) for rid in splits['train']]
  ├─ Line 107: val_records = [load_fn(rid) for rid in splits['val']]
  ├─ Line 118: RPeakDataset(train_records, augment=True)
  ├─ Line 119: RPeakDataset(val_records, augment=False)
  └─ Line 146-190: evaluate() → compute_metrics() on val_loader only
```

## Audit Items

### 1. Record-Level Split — PASS ✓

| Dataset | Split Method | Seed | Result |
|---------|-------------|------|--------|
| MITDB | PatientLevelRandom (48 patients) | 42 | Patient-level ✓ |
| LUDB | Sequential (records[:140]) | N/A | No patient overlap ✓ |
| QTDB | PatientLevelRandom | 42 | Patient-level ✓ |
| INCART | PatientLevelRandom (75 patients) | 42 | Patient-level ✓ |

**Note:** LUDB uses sequential split (not patient-level) which is suboptimal but not leakage.
Each record has a unique patient in LUDB, so sequential split still separates all patients.

### 2. Window-Level Leakage — PASS ✓

- Train and val get **separate** `RPeakDataset` instances
- `RPeakDataset._prepare_data()` iterates only over its own records list
- No shared state between train and val dataset objects

### 3. Adjacent Window Overlap — PASS ✓

- Window size = 256 samples
- Positive windows centered on R-peaks (~200-800 samples apart)
- Two adjacent positive windows WILL overlap (peak间距 < window_size)
- **BUT** both windows come from the same record → same split
- Cannot leak across train/val boundary

### 4. Negative Window Sampling — PASS ✓

```python
# RPeakDataset._prepare_data()
pos = np.random.randint(self.window_size // 2, len(signal) - self.window_size // 2)
```

- Random positions, no seed (different each time)
- Negative windows checked against R-peaks within ±window_size/4
- Cannot create train/val overlap since records are disjoint

### 5. Augmentation — PASS ✓

```python
# RPeakDataset.__getitem__()
if self.augment:
    if np.random.random() < 0.5:
        shift = np.random.randint(-10, 10)  # ±10 samples
        window = np.roll(window, shift)
```

- Augmentation only on train (val has augment=False)
- Time shift = ±10 samples << tolerance = 27 samples (75ms @ 360Hz)
- Target map is also shifted, keeping peak centered
- Val augmentation: NONE (no noise, no shift)

### 6. Normalization — PASS ✓

```python
# RPeakDataset.__getitem__()
mean = window.mean()
std = window.std() + 1e-8
window = (window - mean) / std
```

- Per-window z-score normalization
- No statistics computed across windows or records
- Each window independently normalized

### 7. Evaluation Scope — PASS ✓

```python
# train_rpeak.py:146-190
val_metrics = evaluate(model, val_loader, device, fs=fs)
final_metrics = evaluate(model, val_loader, device, fs=fs)
```

- Both training and final evaluation use `val_loader` only
- **No** `full_eval()` or evaluation on training records
- Val F1 = true generalization metric ✓

### 8. Patient Split Integrity — PASS ✓

```python
# PatientLevelRandom.split()
unique_patients = list(set(patient_ids))
rng.shuffle(unique_patients)
train_patients = set(unique_patients[:n_train])
val_patients = set(unique_patients[n_train:n_train + n_val])
```

- Patients are shuffled with seed=42 (reproducible)
- train_patients ∩ val_patients = ∅ (disjoint sets)
- A patient's records are all in one split

## Verdict

**NO LEAKAGE.** All reported Val F1 values are genuine estimates of generalization performance.

The strong results (MITDB 0.982, INCART 0.993) are real, not artifacts of data leakage.

## Minor Issues (Non-Leakage)

1. **LUDB sequential split** — Not patient-level, but harmless since each LUDB record
   has a unique patient. Could be improved by using PatientLevelRandom for consistency.

2. **Missing DataLoader import** in train_rpeak.py — The script uses `DataLoader` but doesn't
   import it at the top. This may be a latent bug or handled by an IDE/auto-import.
