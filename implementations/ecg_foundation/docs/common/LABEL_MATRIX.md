# Label Matrix

## Dataset × Task Availability

| Dataset | R-Peak | Beat Class | Rhythm | Delineation | Diagnosis | Records |
|---------|--------|-----------|--------|-------------|-----------|---------|
| **MITDB** | ✓ | ✓ (16→7 AHA) | ✓ (10+) | ✗ | ✗ | 48 |
| **LUDB** | ✓ (12 leads) | ✗ | ✓ (8 types) | ✓ (58k waves) | ✓ (exp.) | 200 |
| **QTDB** | ✓ (105 recs) | partial (82) | ✗ | ✓ (2 experts) | ✗ | 82–105 |
| **PTB-XL** | ✗ | ✗ | partial (SCP) | ✗ | ✓ (71 SCP) | 21,837 |
| **PTB** | ✗ | ✗ | ✗ | ✗ | ✓ (MI/ctrl) | 549 |
| **Chapman** | ✗ | ✗ | ✓ (11) | ✗ | ✓ (59 SNOMED) | ~10,000 |

## Per-Task Details

### R-Peak Detection
| Property | Value |
|----------|-------|
| Label type | Configurable: binary / Gaussian / triangular (1, T) map |
| Primary datasets | MITDB, LUDB, QTDB |
| Missing label handling | sample.availability.has_r_peaks |
| Evaluation | TP/FP/FN via 50% window matching |

### Beat Classification
| Property | Value |
|----------|-------|
| Label type | Int per beat (AHA7: N/V/F/E/P/Q/O) |
| Schemas | MIT16 (raw), AHA7 (canonical) |
| Primary datasets | MITDB, QTDB (82 records with .atr) |
| Missing label handling | sample.availability.has_beat_labels |
| Partial availability | QTDB sel30–sel52: has_beat_labels=False → excluded per-sample |
| Evaluation | Per-class sensitivity/PPV/F1 (macro + weighted) |

### Rhythm Classification
| Property | Value |
|----------|-------|
| Label type | Multi-hot per recording |
| Schemas | MITDB_RHYTHM (11), LUDB_RHYTHM (8), CHAPMAN_RHYTHM (11) |
| Primary datasets | MITDB, LUDB, Chapman, PTB-XL (partial) |
| Missing label handling | sample.availability.has_rhythm_labels |
| Quality | MITDB=gold, LUDB=silver, Chapman=gold, PTB-XL=silver |
| Evaluation | AUC-ROC per rhythm, macro F1 |

### Delineation
| Property | Value |
|----------|-------|
| Label type | 9-channel binary probability map |
| Channels | p_onset, p_peak, p_offset, qrs_onset, r_peak, qrs_offset, t_onset, t_peak, t_offset |
| Primary datasets | LUDB (12 leads), QTDB (2 leads, 2 experts) |
| Missing label handling | sample.availability.has_delineation |
| Quality | LUDB=gold, QTDB=gold |
| Evaluation | MAE (ms) per boundary |

### Diagnosis
| Property | Value |
|----------|-------|
| Label type | Multi-label (binary or weighted) |
| Schemas | SCP (71), CHAPMAN_SNOMED (61), PTB_BINARY (2), LUDB_FREETEXT (exp.) |
| Primary datasets | PTB-XL, Chapman, PTB |
| Missing label handling | sample.availability.has_diagnosis |
| Quality | SCP=gold, CHAPMAN_SNOMED=gold, PTB_BINARY=gold, LUDB_FREETEXT=weak |
| Evaluation | AUC-ROC, AUC-PR, F1 per class |

## Encoding Reference

### Beat Label Mapping (MIT16 → AHA7)
```
N,.  → 0  (Normal)
L    → 0  (LBBB → Normal group)
R    → 0  (RBBB → Normal group)
V    → 1  (PVC)
F    → 2  (Fusion)
E    → 3  (Ventricular escape)
A,a,J,S → 4  (PAC / Supraventricular)
Q,?  → 5  (Unclassifiable)
e,j,P,f  → 6  (Other)
```

### Delineation Channel Order (9 channels)
```
0: p_onset
1: p_peak
2: p_offset
3: qrs_onset
4: r_peak
5: qrs_offset
6: t_onset
7: t_peak
8: t_offset
```
