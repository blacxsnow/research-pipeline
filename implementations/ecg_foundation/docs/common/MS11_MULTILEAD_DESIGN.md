# MS11: Multi-Lead Feasibility Study

**Status:** COMPLETE — Design ready for implementation

## Executive Summary

Multi-lead ECG support is feasible in two phases. Phase 1 (2-lead) can be implemented immediately across all datasets. Phase 2 (12-lead) requires dataset-specific handling.

## Lead Availability by Dataset

| Dataset | Total Leads | 12-Lead | 2-Lead | Primary Lead | Sampling Rate |
|---------|-------------|---------|--------|--------------|---------------|
| MITDB   | 2 (MLII + V-lead) | No | Yes (MLII+V1/V5) | MLII | 360 Hz |
| LUDB    | 12 (full) | Yes | Yes (any) | ii | 500 Hz |
| QTDB    | 2 (MLII + V-lead) | No | Yes (MLII+V5/V2) | MLII | 250 Hz |
| INCART  | 12 (full) | Yes | Yes (any) | I | 257 Hz |

## Phase 1: Two-Lead Training

**Architecture:** `in_channels=2` (currently `in_channels=1`)

### Lead Pairs per Dataset

| Dataset | Lead 1 | Lead 2 | Availability |
|---------|--------|--------|-------------|
| MITDB | MLII | V1 or V5 | ~80% records |
| LUDB | ii | v1-v6 | 100% records |
| QTDB | MLII | V5 or V2 | ~90% records |
| INCART | I | V1-V6 | 100% records |

### Expected Impact
- **R-peak detection:** +2-5% F1 (correlation between leads aids detection)
- **Beat classification:** +5-8% F1 (morphological differences across leads)
- **Arrhythmia:** +3-6% F1 (rhythm patterns more visible in specific leads)

### Implementation
```python
# RPeakDetector with 2 leads
model = RPeakDetector(in_channels=2, hidden_dim=32, n_blocks=4)

# RPeakDataset with 2 leads
dataset = RPeakDataset(records, lead_name=None, n_leads=2)
```

## Phase 2: 12-Lead Training

**Architecture:** `in_channels=12`

### Only LUDB and INCART Support Full 12-Lead

| Dataset | 12-Lead | Beat Labels | Rhythm Labels |
|---------|---------|-------------|---------------|
| LUDB | Yes (i,ii,iii,avr,avl,avf,v1-v6) | No | Yes (8 classes) |
| INCART | Yes (I,II,III,AVR,AVL,AVF,V1-V6) | Yes (AHA7) | No |

### MITDB/QTDB Limitation
- Only 2 leads available (MLII + one V-lead)
- Cannot train 12-lead model on these datasets
- Options:
  1. Train separate models per lead count
  2. Use lead-specific encoders with shared weights
  3. Simulate missing leads (zero-padding)

### Expected Impact
- **Arrhythmia classification:** +5-10% F1 (12-lead captures spatial info)
- **R-peak detection:** Marginal improvement (most info in MLII/Lead II)

## Design Recommendations

### MS-11: Two-Lead R-Peak Detection
1. Extend `RPeakDetector` to accept `in_channels=2`
2. Extend `RPeakDataset` to load 2 leads per record
3. Train on MITDB (MLII+V1), evaluate all datasets
4. Compare with single-lead baseline

### MS-12: Multi-Lead Beat Classification
1. Extend architecture to `in_channels=12`
2. Train on LUDB (full 12-lead + rhythm labels)
3. Train on INCART (full 12-lead + beat labels)
4. Cross-dataset evaluation

## Risk Assessment

| Risk | Impact | Mitigation |
|------|--------|------------|
| Lead mismatch across datasets | High | Normalize lead names (MLII→ii mapping) |
| Missing leads in some records | Medium | Zero-pad missing leads |
| Increased model complexity | Medium | Use efficient architecture (hd32_nb4) |
| Overfitting to lead configuration | Low | Regularization, data augmentation |
