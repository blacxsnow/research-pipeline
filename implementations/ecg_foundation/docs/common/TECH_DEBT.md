# Technical Debt Items

## TODO-RHYTHM-001: Expand MITDB_RHYTHM ontology

**Priority**: Medium
**Created**: 2026-06-01
**Related**: MS-1 MITDB Loader

### Problem

The `MITDB_RHYTHM` ontology in `src/data/ontologies.py` has 11 classes:
```python
("N", "AF", "AFL", "VT", "SVT", "B", "T", "P", "BI", "BII", "BIII")
```

However, the MITDB data contains 6 additional rhythms not in this ontology:
| Raw Annotation | Occurrences | Records | Description |
|---------------|-------------|---------|-------------|
| `(AB` | 3 | 222 | Aberrated conduction |
| `(IVR` | 4 | 124, 207 | Idioventricular rhythm |
| `(NOD` | 36 | 124, 201, 222 | Nodal (junctional) rhythm |
| `(PREX` | 103 | 230 | Pre-excitation (WPW) |
| `(SBR` | 1 | 232 | Sinus bradycardia |
| `(VFL` | 6 | 207 | Ventricular flutter |

### Current Behavior

The MITDB loader logs warnings for unmapped rhythms and excludes them from `rhythm_labels`. This means:
- Records 124, 201, 207, 222, 230, 232 have incomplete rhythm coverage
- Rhythm classification training will miss these clinically important rhythms

### Proposed Solution

1. Add 6 new classes to `MITDB_RHYTHM` ontology:
   ```python
   ("N", "AF", "AFL", "VT", "SVT", "B", "T", "P", "BI", "BII", "BIII",
    "AB", "IVR", "NOD", "PREX", "SBR", "VFL")
   ```

2. Update `MITDB_RHYTHM_MAP` in `mitdb_loader.py`:
   ```python
   "(AB": "AB",
   "(IVR": "IVR",
   "(NOD": "NOD",
   "(PREX": "PREX",
   "(SBR": "SBR",
   "(VFL": "VFL",
   ```

3. Update `tests/test_registries.py` if any tests depend on ontology size

4. Update `docs/LABEL_MATRIX.md` and `docs/DATASET_KNOWLEDGE_BASE.md`

### Impact

- MITDB rhythm labels will include all 17 rhythm types found in the data
- No architectural changes needed — ontology is designed to be extended
- Downstream: RhythmHead output dimension increases from 11 to 17

### Blocked By

Nothing — can be implemented at any time

### Resolution

Implement before MS-9 (Multi-Task Training) to ensure full rhythm coverage
