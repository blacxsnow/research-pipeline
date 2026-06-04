# INCART Data Reconnaissance Report

## 1. Record Structure

| Property | Value |
|----------|-------|
| Records | 75 |
| Patients | 32 |
| Leads | 12 (I, II, III, AVR, AVL, AVF, V1–V6) |
| Sampling rate | 257 Hz |
| Duration | 1800.0s (30 min) per record |
| Samples | 462,600 per record |
| Format | WFDB .hea + .dat + .atr |
| Citation | PhysioNet INCART Database |

## 2. Annotation Inventory

### Beat Symbols

| Symbol | Count | Meaning | AHA7 Map |
|--------|-------|---------|----------|
| N | 150,410 | Normal beat | N (0) |
| V | 20,013 | Premature ventricular contraction | V (1) |
| A | 1,944 | Atrial premature beat | P (4) |
| R | 3,174 | Right bundle branch block | N (0) |
| F | 219 | Fusion of ventricular and normal | F (2) |
| j | 92 | Nodal (junctional) escape | O (6) |
| S | 16 | Supraventricular premature | P (4) |
| Q | 6 | Unclassifiable | Q (5) |
| n | 32 | Non-beat (possibly) | ? |

### Non-Beat Symbols

| Symbol | Count | Meaning |
|--------|-------|---------|
| + | 12 | Rhythm change |
| B | 1 | Unknown (possibly beat type) |

### Total Annotations

- **Beat annotations**: 175,897 (excluding +, B, n)
- **Non-beat annotations**: 22 (+, B, n)
- **Grand total**: 175,919

## 3. Rhythm Labels

**No rhythm labels available.** Only beat-type annotations present.

## 4. Diagnosis Metadata

Diagnosis available in `files-patients-diagnoses.txt`:
- 32 patients with diagnosis strings
- Some patients have no diagnosis
- Common diagnoses: Coronary artery disease, Acute MI, Earlier MI, Transient ischemic attack, Hypertrophy, Sinus node dysfunction

## 5. Lead Inventory

All 75 records have identical lead configuration:
```
I, II, III, AVR, AVL, AVF, V1, V2, V3, V4, V5, V6
```

**Primary lead**: II (standard for ECG analysis)

## 6. Annotation Consistency

| Property | Value |
|----------|-------|
| Records | 75/75 load successfully |
| Annotation count range | 1,454 – 3,911 |
| Mean annotations | 2,346 per record |
| Total beats | ~175,900 |

## 7. Architecture Compatibility

| ECGRecord field | Can INCART populate? | Method |
|-----------------|---------------------|--------|
| signal | ✓ | `wfdb.rdsamp().T` |
| sampling_rate | ✓ | 257 |
| metadata | ✓ | 12 leads, 462,600 samples |
| dataset_name | ✓ | "incartdb" |
| r_peaks | ✓ | Beat annotation sample indices |
| beat_annotations | ✓ | AHA7 mapping (N/V/A/R/F/j/S/Q) |
| rhythm_labels | ✗ | Not available |
| delineation | ✗ | Not annotated |
| diagnosis | ✓ | From files-patients-diagnoses.txt |

**Verdict**: FIT — No architecture changes required.

## 8. Edge Cases

1. **Symbol 'n'**: 32 occurrences, lowercase, not in standard MIT-BIH set. Likely non-beat marker.
2. **Symbol 'B'**: 1 occurrence, unknown meaning. Exclude from beat labels.
3. **Symbol '+'**: 12 occurrences, rhythm changes. Exclude from beat labels.
4. **Primary lead**: II (not MLII) — differs from MITDB convention.

## 9. Recommended Loader Strategy

1. Read signals via `wfdb.rdsamp()`
2. Read annotations via `wfdb.rdann(extension='atr')`
3. Map beat symbols to AHA7:
   - N → N (0)
   - V → V (1)
   - A → P (4)
   - R → N (0) (RBBB → Normal group)
   - F → F (2)
   - j → O (6)
   - S → P (4)
   - Q → Q (5)
   - n, B, + → exclude (non-beat)
4. Extract diagnosis from files-patients-diagnoses.txt
5. No rhythm labels (unavailable)
6. No delineation (unavailable)
