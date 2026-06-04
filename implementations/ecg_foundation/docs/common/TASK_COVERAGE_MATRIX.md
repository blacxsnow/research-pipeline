# Task Coverage Matrix

## Legend

| Symbol | Meaning |
|--------|---------|
| ✓ | Available for all records |
| ~ | Partial — see notes |
| ✗ | Not available |
| ? | Not yet verified |

## Matrix

| Dataset | Records | R-Peak | Beat Class | Rhythm | Delineation | Diagnosis | Data Source |
|---------|---------|--------|-----------|--------|-------------|-----------|------------|
| **MITDB** | 48 | ✓ | ✓ (AHA7) | ✓ (11 classes) | ✗ | ✗ | WFDB .hea+.dat+.atr |
| **LUDB** | 200 | ✓ | ✗ | ✓ (8 classes) | ✓ (12 leads) | ✓ (weak) | WFDB .hea+.dat + custom per-lead ann |
| **QTDB** | 105 | ~ | ~ (82/105) | ✗ | ✓ (2 experts) | ✗ | WFDB .hea+.dat+.atr+.man+.q1c/.q2c |
| **PTB-XL** | 21,837 | ✗ | ✗ | ~ (from SCP codes) | ✗ | ✓ (71 SCP codes) | WFDB .dat/.hea + CSV |
| **PTB** | 549 | ✗ | ✗ | ✗ | ✗ | ✓ (MI vs Healthy) | WFDB .dat/.hea |
| **Chapman** | ~10,646 | ✗ | ✗ | ✓ (11 classes) | ✗ | ✓ (59 SNOMED) | .mat + .hea |
| **INCART** | ? | ? | ? | ? | ? | ? | WFDB .hea+.dat+.atr |
| **CPSC2020** | ? | ? | ? | ? | ? | ? | WFDB + .mat variants |

## Per-Dataset Detail

### MITDB (MS-1 — Complete)
| Task | Status | Notes |
|------|--------|-------|
| R-Peak | ✓ | 109,966 beats across 48 records, per-lead (shared indices) |
| Beat Class | ✓ | MIT16→AHA7 mapping, 7 classes (N/V/F/E/P/Q/O) |
| Rhythm | ✓ | 11 classes from aux_note mapping; 6 rhythms in data not in ontology (TODO-RHYTHM-001) |
| Delineation | ✗ | Not annotated |
| Diagnosis | ✗ | Not annotated |

### LUDB (MS-2 — In Progress)
| Task | Status | Notes |
|------|--------|-------|
| R-Peak | ✓ | Delineation includes R-peak per lead |
| Beat Class | ✗ | No per-beat beat-type labels (only delineation geometry) |
| Rhythm | ✓ | 8 classes from ludb.csv (Sinus rhythm, AFib, etc.) |
| Delineation | ✓ | 9 channels (P onset/peak/offset, QRS onset/R/offset, T onset/peak/offset), 12 leads independently annotated |
| Diagnosis | ✓ | Experimental (label_quality=weak): free-text clinical statements from .hea comments + ludb.csv |

### QTDB (MS-3 — Planned)
| Task | Status | Notes |
|------|--------|-------|
| R-Peak | ~ | All 105 records: .man files for QRS positions |
| Beat Class | ~ | 82/105 records have .atr (sel30–sel52 lack .atr) |
| Rhythm | ✗ | No rhythm annotations |
| Delineation | ✓ | 2 experts, 2 passes (.q1c/.q2c preferred, .qt1/.qt2 first-pass) |
| Diagnosis | ✗ | Not annotated |

### PTB-XL (MS-4+ — Planned)
| Task | Status | Notes |
|------|--------|-------|
| R-Peak | ✗ | Not annotated |
| Beat Class | ✗ | Not annotated |
| Rhythm | ~ | Extracted from SCP codes marked as rhythm, label_quality=silver |
| Delineation | ✗ | Not annotated |
| Diagnosis | ✓ | 71 SCP-ECG codes, multi-label with probabilities, label_quality=gold |

### PTB (MS-4+ — Planned)
| Task | Status | Notes |
|------|--------|-------|
| R-Peak | ✗ | Not annotated |
| Beat Class | ✗ | Not annotated |
| Rhythm | ✗ | Not annotated |
| Delineation | ✗ | Not annotated |
| Diagnosis | ✓ | Binary: Myocardial Infarction vs Healthy, label_quality=gold |

### Chapman/Shaoxing (MS-4+ — Planned)
| Task | Status | Notes |
|------|--------|-------|
| R-Peak | ✗ | Not annotated |
| Beat Class | ✗ | Not annotated |
| Rhythm | ✓ | 11 classes, label_quality=gold |
| Delineation | ✗ | Not annotated |
| Diagnosis | ✓ | 59 SNOMED-CT codes, multi-label, label_quality=gold |

### INCART (Not Yet Scoped)
| Task | Status | Notes |
|------|--------|-------|
| R-Peak | ? | .atr exists with beat annotations (I01: 2757 annotations) |
| Beat Class | ? | Has beat type symbols (N, V found in I01) — needs full inventory |
| Rhythm | ? | Not checked — may have rhythm annotations |
| Delineation | ? | Not checked |
| Diagnosis | ? | Not checked — may have diagnostic labels in metadata |

### CPSC2020 (Not Yet Scoped)
| Task | Status | Notes |
|------|--------|-------|
| All | ? | Challenge database with sub-folders (cpsc_2018, georgia, ptb, ptb-xl). Needs exploration. |

## Training Head Mapping

| Task | Head Type | Output Shape | Activation | Loss |
|------|-----------|-------------|-----------|------|
| R-Peak | RPeakHead | (leads, 1, T) | Sigmoid | BCE (with Gaussian targets) |
| Beat Class | BeatHead | (n_beats, n_classes) | LogSoftmax | CrossEntropy |
| Rhythm | RhythmHead | (n_rhythm_classes,) | Sigmoid | BCE (multi-label) |
| Delineation | DelineationHead | (leads, 9, T) | Sigmoid | BCE |
| Diagnosis | DiagnosticHead | (n_diag_classes,) | Sigmoid | BCE (multi-label) |

## Label Ontology Summary

| Schema | Task | Classes | Source Datasets |
|--------|------|---------|----------------|
| AHA7 | beat | 7 | mitdb |
| MIT16 | beat (raw) | 16 | mitdb |
| MITDB_RHYTHM | rhythm | 11 | mitdb |
| LUDB_RHYTHM | rhythm | 8 | ludb |
| CHAPMAN_RHYTHM | rhythm | 11 | chapman |
| SCP | diagnosis | 71 | ptbxl |
| CHAPMAN_SNOMED | diagnosis | 61 | chapman |
| PTB_BINARY | diagnosis | 2 | ptb |
| LUDB_FREETEXT | diagnosis | experimental | ludb |
