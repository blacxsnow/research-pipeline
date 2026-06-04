# AUDIT-DIAG-001: PTB Diagnosis Audit

## Objective

Document the PTB diagnosis source, label format, patient count, class balance, and potential ontology mapping before implementing the loader.

## Diagnosis Source

**Location**: `.hea` file comments (lines starting with `#`)

**Key fields**:
- `# Reason for admission:` — Primary diagnosis
- `# Acute infarction (localization):` — MI localization (if applicable)
- `# Former infarction (localization):` — Previous MI
- `# Additional diagnoses:` — Comorbidities

## Label Format

### Primary Diagnosis (from "Reason for admission")

| Diagnosis | Records | Percentage |
|-----------|---------|------------|
| Myocardial infarction | 368 | 67.0% |
| Healthy control | 80 | 14.6% |
| Bundle branch block | 17 | 3.1% |
| Cardiomyopathy | 17 | 3.1% |
| Dysrhythmia | 16 | 2.9% |
| n/a | 27 | 4.9% |
| Hypertrophy | 7 | 1.3% |
| Valvular heart disease | 6 | 1.1% |
| Myocarditis | 4 | 0.7% |
| Stable angina | 2 | 0.4% |
| Heart failure (NYHA 2/3/4) | 3 | 0.5% |
| Palpitation | 1 | 0.2% |
| Unstable angina | 1 | 0.2% |

### MI Localization (if reason = "Myocardial infarction")

- anterior
- infero-latera
- infero-postero-lateral
- septal
- etc.

## Patient Count

- **Total patients**: 290
- **Total records**: 549
- **Control subjects**: 80 (from CONTROLS file)
- **MI patients**: ~368 records

## Class Balance

### Binary Classification (PTB_BINARY ontology)

| Class | Records | Percentage |
|-------|---------|------------|
| Myocardial Infarction | 368 | 67.0% |
| Healthy | 80 | 14.6% |
| Other (not in binary) | 101 | 18.4% |

**Problem**: 18.4% of records have diagnoses other than MI or Healthy (Bundle branch block, Cardiomyopathy, Dysrhythmia, etc.). These are excluded from PTB_BINARY.

### Multi-Class (Full PTB taxonomy)

13 classes with significant class imbalance:
- MI: 67.0%
- Healthy: 14.6%
- Bundle branch block: 3.1%
- Cardiomyopathy: 3.1%
- Dysrhythmia: 2.9%
- n/a: 4.9%
- Others: <2% each

## Potential Ontology Mapping

### Current: PTB_BINARY (2 classes)

```python
PTB_BINARY = LabelOntology(
    name="PTB_BINARY",
    classes=("Healthy", "Myocardial Infarction"),
    source_datasets=("ptb",),
    label_quality="gold",
    is_multilabel=False,
)
```

**Limitation**: Only uses 14.6% + 67.0% = 81.6% of records. 18.4% excluded.

### Proposed: PTB_MULTI (13 classes)

```python
PTB_MULTI = LabelOntology(
    name="PTB_MULTI",
    classes=(
        "Healthy",
        "Myocardial Infarction",
        "Bundle branch block",
        "Cardiomyopathy",
        "Dysrhythmia",
        "Hypertrophy",
        "Valvular heart disease",
        "Myocarditis",
        "Stable angina",
        "Unstable angina",
        "Heart failure",
        "Palpitation",
        "n/a",
    ),
    source_datasets=("ptb",),
    label_quality="gold",
    is_multilabel=False,
)
```

**Advantage**: Uses 100% of records. No exclusion.

**Disadvantage**: Very small classes (n=1-7) may cause training issues.

### Recommendation

**Keep PTB_BINARY** for initial training. The binary task is:
- Well-defined (MI vs Healthy)
- Balanced enough (67% vs 15%)
- Clinically meaningful
- Compatible with existing architecture

**Add PTB_MULTI** as optional extension for future multi-class experiments.

## Dataset Properties

| Property | Value |
|----------|-------|
| Leads | 15 (12 standard + 3 Frank leads) |
| Sampling rate | 1000 Hz |
| Duration | 38.4 seconds (38,400 samples) |
| Format | WFDB .hea + .dat + .xyz |
| Diagnosis source | .hea comments |
| Diagnosis format | Free-text "Reason for admission" |

## Information Loss

### PTB_BINARY → ECGRecord
- **13-class → 2-class**: Detailed diagnoses collapsed to MI vs Healthy
- **18.4% excluded**: Records with other diagnoses not used
- **Localization lost**: MI localization (anterior, inferior, etc.) not captured
- **Comorbidities lost**: Additional diagnoses (Diabetes, Hypertension) not captured

### No Information Loss in Binary Task
- **MI records**: All 368 MI records map to "Myocardial Infarction"
- **Healthy records**: All 80 healthy records map to "Healthy"
- **No ambiguity**: Every record has clear binary label

## Architecture Compatibility

### DiagnosisLabels Dataclass: VALIDATED ✓

The `DiagnosisLabels` dataclass works for PTB:

```python
DiagnosisLabels(
    codes: list[str],        # ["Myocardial Infarction"] or ["Healthy"]
    values: np.ndarray,      # [1.0]
    source_system: str,      # "PTB_BINARY"
    normalized_codes: list[str] | None = None,
)
```

### No Architecture Changes Required ✓

The `DiagnosisLabels` dataclass was NOT modified for PTB. The abstraction handles:
- MITDB: No diagnosis (N/A)
- LUDB: Free-text diagnosis (weak quality)
- QTDB: No diagnosis (N/A)
- INCART: Free-text diagnosis (from metadata file)
- PTB: Binary diagnosis (MI vs Healthy)

## Conclusion

**PTB diagnosis is compatible with existing architecture.** The PTB_BINARY ontology provides a clean binary classification task with 448 records (81.6% of database).

The remaining 18.4% (other diagnoses) are excluded but could be included in future multi-class extensions.
