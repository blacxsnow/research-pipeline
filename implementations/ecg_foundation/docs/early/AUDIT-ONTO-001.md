# AUDIT-ONTO-001: Ontology Harmonization Audit

## Objective

Document all diagnosis ontologies, analyze mappability, and identify harmonization opportunities.

## Current Ontology Inventory

### PTB_BINARY (2 classes)

| Class | Records | Percentage |
|-------|---------|------------|
| Healthy | 80 | 14.6% |
| Myocardial Infarction | 368 | 67.0% |

**Source**: PTB "Reason for admission" field
**Quality**: Gold
**Type**: Binary classification

### PTBXL_SCP (71 codes)

| Category | Count | Examples |
|----------|-------|----------|
| Diagnostic | 44 | NORM, IMI, ASMI, LVH, LAFB, IRBBB |
| Form | 19 | ABQRS, PVC, STD_, VCLVH |
| Rhythm | 12 | SR, AFIB, STACH, SARRH, SBRAD |

**Superclasses** (5):
- NORM: Normal ECG (1 code)
- MI: Myocardial Infarction (14 codes)
- STTC: ST-T Change (13 codes)
- HYP: Hypertrophy (5 codes)
- CD: Conduction Disturbance (11 codes)

**Source**: SCP-ECG statements
**Quality**: Gold
**Type**: Multi-label

### LUDB_DIAG (62 free-text strings)

| Category | Examples |
|----------|----------|
| Conduction | I degree AV block, III degree AV-block, Complete RBBB, Complete LBBB |
| Extrasystole | Atrial extrasystole, Ventricular extrasystole |
| Hypertrophy | Left atrial hypertrophy, Left ventricular hypertrophy |
| Ischemia | Anterior wall, Lateral wall, Inferior wall |

**Source**: Free-text clinical diagnosis
**Quality**: Weak
**Type**: Multi-label (free-text)

### PTB_DIAG (13 classes)

| Class | Records | Percentage |
|-------|---------|------------|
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
| Heart failure | 3 | 0.5% |
| Palpitation | 1 | 0.2% |
| Unstable angina | 1 | 0.2% |

**Source**: PTB "Reason for admission" field
**Quality**: Gold
**Type**: Multi-class

### CHAPMAN_SNOMED (59 codes)

*Pending Chapman reconnaissance*

### INCART_DIAG (free-text)

*Free-text diagnosis from metadata file*

## Ontology Mapping Analysis

### PTB_BINARY ↔ PTBXL_SCP

| PTB_BINARY | PTBXL_SCP (Superclass) | Mapping |
|------------|------------------------|---------|
| Healthy | NORM | Direct |
| Myocardial Infarction | MI | Direct |

**Mapping quality**: Excellent — 1:1 mapping at superclass level
**Information loss**: PTB_BINARY loses STTC, HYP, CD classes

### PTB_BINARY ↔ PTB_DIAG

| PTB_BINARY | PTB_DIAG | Mapping |
|------------|----------|---------|
| Healthy | Healthy control | Direct |
| Myocardial Infarction | Myocardial infarction | Direct |

**Mapping quality**: Excellent — 1:1 mapping
**Information loss**: PTB_DIAG has 11 additional classes

### PTBXL_SCP ↔ LUDB_DIAG

| PTBXL_SCP | LUDB_DIAG | Mapping |
|-----------|-----------|---------|
| NORM | (no diagnosis) | Not mappable |
| IMI, ASMI, ALMI, etc. | Ischemia: anterior wall, etc. | Partial |
| LVH, LAE, etc. | Left ventricular hypertrophy | Partial |
| IRBBB, CRBBB, etc. | Incomplete/Complete RBBB | Partial |
| 1AVB, 2AVB, 3AVB | I/III degree AV block | Partial |

**Mapping quality**: Moderate — different granularity
**Information loss**: LUDB has free-text not in SCP; SCP has codes not in LUDB

### PTBXL_SCP ↔ PTB_DIAG

| PTBXL_SCP | PTB_DIAG | Mapping |
|-----------|----------|---------|
| NORM | Healthy control | Direct |
| IMI, ASMI, etc. | Myocardial infarction | Aggregate |
| IRBBB, CRBBB, etc. | Bundle branch block | Aggregate |
| LVH, LAE, etc. | Hypertrophy | Aggregate |
| AFIB, AFLT, etc. | Dysrhythmia | Aggregate |

**Mapping quality**: Good — SCP is more granular
**Information loss**: SCP codes collapse into fewer PTB_DIAG classes

## Mutual Mappability Matrix

| From \ To | PTB_BINARY | PTBXL_SCP | PTB_DIAG | LUDB_DIAG |
|-----------|------------|-----------|----------|-----------|
| PTB_BINARY | — | ✓ Direct | ✓ Direct | ✗ |
| PTBXL_SCP | ✓ Aggregate | — | ✓ Aggregate | ✓ Partial |
| PTB_DIAG | ✓ Direct | ✓ Expand | — | ✗ |
| LUDB_DIAG | ✗ | ✓ Partial | ✗ | — |

**Legend**: ✓ = mappable, ✗ = not mappable, Partial = partial mapping

## Recommended Harmonization Strategy

### Option 1: Superclass Hierarchy (Recommended)

```
NORM (Normal)
├── PTB: Healthy
├── PTBXL: NORM
└── PTB_DIAG: Healthy control

MI (Myocardial Infarction)
├── PTB: Myocardial infarction
├── PTBXL: IMI, ASMI, ALMI, ILMI, LMI, etc. (14 codes)
└── PTB_DIAG: Myocardial infarction

STTC (ST-T Change)
├── PTBXL: STTC superclass (13 codes)
└── LUDB: Ischemia: * (6 variants)

HYP (Hypertrophy)
├── PTBXL: HYP superclass (5 codes)
├── PTB_DIAG: Hypertrophy
└── LUDB: * hypertrophy (3 variants)

CD (Conduction Disturbance)
├── PTBXL: CD superclass (11 codes)
├── PTB_DIAG: Bundle branch block
└── LUDB: * block, * AV block
```

### Option 2: Task-Specific Heads

```python
# Different heads for different ontologies
RhythmHead(input_dim, output_dim=11)  # LUDB_RHYTHM
RhythmHead(input_dim, output_dim=12)  # PTBXL_RHYTHM
DiagnosisHead(input_dim, output_dim=2)  # PTB_BINARY
DiagnosisHead(input_dim, output_dim=5)  # Superclass (NORM/MI/STTC/HYP/CD)
DiagnosisHead(input_dim, output_dim=71) # Full SCP
```

### Option 3: Hierarchical Multi-Task

```python
# Shared encoder, task-specific heads
Encoder → Superclass Head (5 classes)
        → Subclass Head (71 classes)
        → Rhythm Head (12 classes)
```

## Information Loss Assessment

| Mapping | Information Lost |
|---------|-----------------|
| PTBXL_SCP → PTB_BINARY | 69 codes collapsed to 2 |
| PTBXL_SCP → Superclass | 71 codes → 5 superclasses |
| LUDB_DIAG → PTBXL_SCP | Free-text → structured codes |
| PTB_DIAG → PTB_BINARY | 13 classes → 2 classes |

## Architecture Impact

### DiagnosisLabels Dataclass: NO CHANGE REQUIRED

The `DiagnosisLabels` dataclass is ontology-agnostic:
```python
DiagnosisLabels(
    codes: list[str],        # Any ontology codes
    values: np.ndarray,      # Confidence scores
    source_system: str,      # "PTB_BINARY", "SCP", etc.
    normalized_codes: list[str] | None = None,  # Optional harmonized codes
)
```

The `normalized_codes` field can store harmonized superclass codes while preserving original codes.

### Registry Extension

Add harmonized ontology to `src/data/ontologies.py`:

```python
SUPERCLASS_ONTOLOGY = LabelOntology(
    name="SUPERCLASS",
    description="Harmonized superclass hierarchy",
    classes=("NORM", "MI", "STTC", "HYP", "CD"),
    source_datasets=("ptb", "ptbxl", "ludb"),
    label_quality="gold",
)
```

## Conclusion

**Ontology harmonization is a registry problem, not a dataclass problem.**

The existing `DiagnosisLabels` dataclass handles all ontologies. Harmonization can be implemented via:
1. `normalized_codes` field for superclass mapping
2. Task-specific heads for different granularity levels
3. Registry extensions for new ontologies

**No architecture changes required.**
