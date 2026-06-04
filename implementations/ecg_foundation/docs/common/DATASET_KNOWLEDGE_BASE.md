# Dataset Knowledge Base

## MIT-BIH Arrhythmia Database (MITDB)

### Overview
| Property | Value |
|----------|-------|
| Full name | MIT-BIH Arrhythmia Database |
| Records | 48 |
| Patients | 47 (25 male, 22 female, age 23–89) |
| Leads | 2: MLII + V1/V2/V4/V5 |
| Sampling rate | 360 Hz |
| Duration | 30 minutes per record (648,000 samples) |
| Format | WFDB .hea + .dat + .atr |

### Annotation Inventory

**Beat Annotations** (~110,000 total):
| MIT Code | AHA Class | Description |
|----------|-----------|-------------|
| N / . | N | Normal beat |
| L | N | Left bundle branch block |
| R | N | Right bundle branch block |
| A | P | Atrial premature beat |
| a | P | Aberrant atrial premature |
| J | P | Nodal (junctional) premature |
| S | P | Supraventricular premature |
| V | V | Premature ventricular contraction |
| F | F | Fusion of ventricular and normal |
| e | O | Atrial escape |
| j | O | Nodal (junctional) escape |
| E | E | Ventricular escape |
| P | O | Paced beat |
| f | O | Fusion of paced and normal |
| Q / ? | Q | Unclassifiable |

**Rhythm Annotations** (via .atr rhythm change annotations):
N, AF, AFL, VT, SVT, B, T, P, BI, BII, BIII

**Other**: Signal quality markers, clinical comment annotations.

### MITDB Capabilities
| Task | Available | Detail |
|------|-----------|--------|
| R-peak detection | ✓ | Every beat annotated |
| Beat classification | ✓ | 16 codes → 7 AHA classes |
| Rhythm classification | ✓ | 11 rhythm types |
| Delineation | ✗ | Not annotated |
| Diagnosis | ✗ | Not annotated |

---

## Lobachevsky University Database (LUDB)

### Overview
| Property | Value |
|----------|-------|
| Full name | Lobachevsky University Database |
| Records | 200 |
| Patients | 200 (85 female, 115 male, age 11–90) |
| Leads | 12 standard (I, II, III, aVR, aVL, aVF, V1–V6) |
| Sampling rate | 500 Hz |
| Duration | 10 seconds per record (5,000 samples) |
| Format | Custom .hea + .dat + per-lead annotation files |
| Citation | Kalyakulina et al., IEEE Access 2020 |

### Annotation Inventory

**Delineation** (58,429 waves across all leads):
21,966 QRS, 19,666 T, 16,797 P. Each lead has a binary annotation file per record containing 7 fiducial points per beat (P onset/peak/offset, QRS onset, R peak, QRS offset, T onset, T peak, T offset).

**Rhythm** (from ludb.csv):
| Rhythm | Count |
|--------|-------|
| Sinus rhythm | 143 |
| Sinus bradycardia | 25 |
| Atrial fibrillation | 15 |
| Sinus arrhythmia | 8 |
| Sinus tachycardia | 4 |
| Atrial flutter (typical) | 3 |
| Irregular sinus rhythm | 2 |
| Wandering atrial pacemaker | co-occurring |

**Diagnosis** (free-text from ludb.csv, experimental):
Conduction abnormalities, hypertrophy, ischemia, pacing, extrasystoles.

### LUDB Capabilities
| Task | Available | Detail |
|------|-----------|--------|
| R-peak detection | ✓ | 12 leads, from QRS annotations |
| Beat classification | ✗ | No per-beat classification |
| Rhythm classification | ✓ | 8 types, label_quality=silver |
| Delineation | ✓ | 58k waves, 12 leads, label_quality=gold |
| Diagnosis | ✓ | Experimental, label_quality=weak |

---

## QT Database (QTDB)

### Overview
| Property | Value |
|----------|-------|
| Full name | QT Database |
| Records | 105 |
| Source DBs | MIT-BIH (14%), ST-T (31%), Sudden Death (23%), others |
| Leads | 2 (varies by source) |
| Sampling rate | 250 Hz |
| Duration | 15 minutes per record (225,000 samples) |
| Format | WFDB .hea + .dat + .atr + .man + .q1c/.q2c + .qt1/.qt2 |

### Annotation Inventory

**Delineation** (30+ beats per record, 2 experts):
| File | Description |
|------|-------------|
| .q1c / .q2c | Final validated (preferred) |
| .qt1 / .qt2 | First pass |

Wave points: P onset/peak/offset, QRS onset/offset, T peak/offset (+ T onset in some). Annotated via WAVE symbols (,( ),p,t,u).

**Beat Annotations** (via .atr + .man):
82 of 105 records have .atr files with beat annotations. All 105 have .man files for QRS positions.

**No rhythm labels. No diagnosis labels.**

### Partial Record Availability

| Record Range | .atr | .man | .q1c/.q2c | Tasks Enabled |
|-------------|------|------|-----------|---------------|
| sel100–sel891 (82) | ✓ | ✓ | ✓ | r_peak, beat_class, delineation |
| sel30–sel52 (23) | ✗ | ✓ | ✓ | r_peak, delineation (no beat_class) |

### QTDB Capabilities
| Task | Available | Detail |
|------|-----------|--------|
| R-peak detection | ✓ | 105 records (via .man) |
| Beat classification | ✓ | 82 records with .atr only |
| Rhythm classification | ✗ | Not annotated |
| Delineation | ✓ | 2 experts, 2 passes, gold quality |
| Diagnosis | ✗ | Not annotated |

---

## PTB-XL

### Overview
| Property | Value |
|----------|-------|
| Full name | PTB-XL ECG Database |
| Records | 21,837 |
| Patients | 18,885 |
| Leads | 12 standard |
| Sampling rate | 100 Hz (LR) / 500 Hz (HR) |
| Duration | 10 seconds |
| Format | WFDB .dat/.hea + CSV metadata |
| Citation | Wagner et al., Scientific Data 2020 |

### Annotation Inventory
| Type | Detail |
|------|--------|
| Diagnosis | 71 SCP-ECG codes, multi-label with statement probabilities (0–100) |
| Rhythm | Extracted from SCP codes marked as rhythm=True (SR, AFIB, AFLT, etc.) |
| Metadata | Age, sex, height, weight, ECG device, reporting physician |
| Folds | 10 predefined folds for standardized evaluation |

### PTB-XL Capabilities
| Task | Available | Detail |
|------|-----------|--------|
| R-peak detection | ✗ | Not annotated |
| Beat classification | ✗ | Not annotated |
| Rhythm classification | ✓ | Partial, from SCP codes, silver quality |
| Delineation | ✗ | Not annotated |
| Diagnosis | ✓ | 71 SCP codes, gold quality, multi-label |

---

## PTB Diagnostic ECG Database

### Overview
| Property | Value |
|----------|-------|
| Full name | PTB Diagnostic ECG Database |
| Records | 549 |
| Patients | 290 |
| Leads | 12–15 |
| Sampling rate | 1000 Hz |
| Format | WFDB .dat/.hea |
| Citation | PhysioNet |

### Annotation Inventory
| Type | Detail |
|------|--------|
| Diagnosis | Binary: Myocardial Infarction vs Healthy control |
| Metadata | Age, sex, diagnosis, medical history |

### PTB Capabilities
| Task | Available |
|------|-----------|
| Diagnosis | ✓ (binary, gold quality) |

---

## Chapman/Shaoxing

### Overview
| Property | Value |
|----------|-------|
| Full name | Chapman/Shaoxing 12-lead ECG Database |
| Records | ~10,646 |
| Leads | 12 standard |
| Sampling rate | 500 Hz |
| Format | .mat + .hea |
| Citation | Zheng et al., Physiol. Meas. 2020 |

### Annotation Inventory
| Type | Detail |
|------|--------|
| Diagnosis | 59 SNOMED-CT conditions, multi-label |
| Rhythm | 11 rhythm diagnoses (SR, AFIB, AF, SB, ST, SVT, etc.) |

### Chapman Capabilities
| Task | Available | Detail |
|------|-----------|--------|
| Rhythm classification | ✓ | 11 classes, gold quality |
| Diagnosis | ✓ | 59 SNOMED-CT codes, gold quality |
