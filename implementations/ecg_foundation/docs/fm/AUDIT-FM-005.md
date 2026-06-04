# FM-005: Global Annotation Convention Audit

**Status:** Complete
**Date:** 2026-06-03
**Prerequisite:** FM-004 (Dataset Governance — Accepted)
**Next:** FM-006 (Foundation Corpus Builder)

---

## Objective

Inventory all annotation conventions across 11 datasets and identify incompatible definitions before any foundation-model training begins. The central question: do different datasets define the same label type in incompatible ways that would contaminate training if mixed?

---

## Deliverables

1. `metadata/annotation_registry.yaml` — machine-readable annotation taxonomy (versioned, 6 annotation types, 11 datasets)
2. This audit report

---

## Annotation Landscape

### By Dataset

| Dataset | Records | r_peaks | Beat Labels | Rhythm | Diagnosis | Delineation |
|---------|---------|---------|-------------|--------|-----------|-------------|
| MIMIC-IV-ECG | 800,035 | — | — | — | — | — |
| PTB-XL | 21,837 | — | — | SCP-derived | SCP-ECG | — |
| Chapman | 45,152 | — | — | SNOMED | SNOMED-CT | — |
| CPSC2020 | 43,101 | — | — | — | heterogeneous | — |
| MITDB | 48 | signed | AHA7 | MITDB_RHYTHM | — | — |
| INCART | 75 | signed | AHA7* | — | free-text | — |
| LUDB | 200 | signed | — | LUDB_RHYTHM | free-text | **full 9 LM** |
| QTDB | 105 | signed | AHA7† | — | — | **sparse, t_onset missing** |
| PTB | 549 | — | — | — | binary MI | — |
| ISP | 475 | **abs** | — | — | — | **full 9 LM** |
| BUT-PDB | 50 | ? | — | — | — | P-wave |

\* AHA7 but different mapping table (R→N conflates RBBB with normal)  
† AHA7 but only 2 of 7 classes populated (N and A)

### By Annotation Type

| Type | Datasets | Convention Count | Risk |
|------|----------|-----------------|------|
| R-peaks | 5 | **2** (signed, abs) | CRITICAL — 46.5% beats differ |
| Beat labels | 3 | 1 (AHA7) but 3 different mapping tables | MEDIUM — cross-eval incomparable |
| Rhythm | 4 | **4** independent ontologies | HIGH — no crosswalk exists |
| Diagnosis | 5 | **4** independent ontologies | HIGH — no crosswalk exists |
| Delineation | 3 | 1 landmark set, 2 peak conventions | HIGH — t_onset missing, abs vs signed |

---

## Critical Conflicts

### 1. R-Peak Convention: ISP abs vs All Others Signed (CRITICAL)

**Impact:** ISP uses absolute-value peak finding (`argmax(|signal|)`), while LUDB, QTDB, MITDB, and INCART all use signed convention (positive deflection maximum).

**Evidence (ISP-007A):**
- 46.5% of ISP beats have different R-peak positions under abs vs signed
- Median delta = 52ms (13 samples at 500 Hz, 52 at 1000 Hz)
- P95 delta affects deep negative QRS complexes (e.g., V1-V3 with negative R')

**Resolution:** 10-channel multi-task head routes ISP→`r_peak_abs` (channel 9) and all others→`r_peak_signed` (channel 4). Dataset identity determined by `record_id` prefix (`isp_` → abs, else → signed).

**Status:** Resolved in code.

### 2. Diagnosis Ontology Fragmentation (HIGH)

Four independent diagnosis ontologies with no crosswalk:

| Ontology | Datasets | Scope | Compatibility |
|----------|----------|-------|---------------|
| SCP-ECG (71 codes) | PTB-XL | Multilabel with 0-100 certainty | — |
| SNOMED-CT (52 codes) | Chapman | Multilabel, binary presence | Incompatible with SCP |
| Free-text | LUDB, INCART | Uncontrolled vocabulary | Not machine-readable |
| Binary MI | PTB | 2 classes only | Incompatible with all |

**Impact:** Cannot train a single diagnosis classifier across datasets without ontology mapping. `DiagnosisLabels.normalized_codes` field exists for future mapping but is currently unused.

**Status:** Unresolved. Requires ontology alignment research.

### 3. Rhythm Ontology Fragmentation (HIGH)

Four independent rhythm schemas:

| Ontology | Classes | Datasets |
|----------|---------|----------|
| MITDB_RHYTHM | 10 (N, AF, AFL, VT, SVT, B, T, P, BII, +) | MITDB |
| LUDB_RHYTHM | 8 (SR, AF, AFL, VT, SVT, SB, ST, AVB) | LUDB |
| CHAPMAN_RHYTHM | 11 SNOMED codes (SR, AFIB, AF, ST, SB, SVT, AT, AVNRT, AVRT, SA, SAAWR) | Chapman |
| SCP rhythm subset | 6 codes (SR, AFIB, STACH, SARRH, SBRAD, AFLT) | PTB-XL |

**Overlap analysis:**
- **SR / N**: present in all 4 (normal sinus rhythm)
- **AF / AFIB**: present in all 4 (atrial fibrillation)
- **AFL**: LUDB + MITDB (atrial flutter)
- **VT**: MITDB + LUDB (ventricular tachycardia)
- **SVT**: MITDB + Chapman (supraventricular tachycardia)
- **SB**: LUDB + Chapman + PTB-XL (sinus bradycardia)
- **ST**: LUDB + Chapman (sinus tachycardia)

**Status:** Unresolved. Partial overlap exists (SR, AF) but no complete crosswalk.

### 4. AHA7 Beat Mapping Inconsistency (MEDIUM)

All beat-labeled datasets claim to use AHA7, but mapping tables differ:

| Dataset | Native Symbols | Mapping | AHA7 Classes Populated |
|---------|---------------|---------|----------------------|
| MITDB | 16 | `MIT16_TO_AHA7` | All 7 (N,V,F,E,P,Q,O) |
| INCART | 8 | `INCART_TO_AHA7` | 6 (R→N conflates RBBB) |
| QTDB | 2 | `QTDB_TO_AHA7` | 2 (N, A) |

**Key conflict:** INCART maps R (RBBB) → N (Normal). This means RBBB beats are classified as normal in INCART but correctly labeled in MITDB (where R → N via the standard AHA7 mapping).

**Impact:** Cross-dataset beat classification evaluation is not directly comparable. A model trained on MITDB and evaluated on INCART will appear to misclassify RBBB beats.

**Status:** Unresolved. Datasets must use dataset-specific AHA7 mapping tables for evaluation.

### 5. QTDB t_onset Permanently Missing (HIGH)

QTDB's annotation format does not include T-wave onset — all `t_onset` values are -1. This means:

- Full 9-landmark models cannot train on QTDB alone (t_onset has no supervision)
- In mixed training (LUDB+QTDB), QTDB contributes 0 t_onset gradients
- The training mask (`mask[:, LM_T_ONSET] = False` for QTDB) already handles this

**Status:** Resolved in code via per-dataset masking.

---

## Compatibility Summary

### Can Datasets Be Mixed for Training?

| Training Scenario | Compatible? | Constraint |
|-------------------|-------------|------------|
| LUDB + QTDB delineation | ✅ | QTDB t_onset masked; QTDB sparse beats aligned via 150ms matching |
| LUDB + QTDB + ISP delineation | ⚠️ | ISP abs vs signed R-peak requires multi-task head routing |
| MITDB + INCART beat | ⚠️ | Different AHA7 mapping tables; eval not directly comparable |
| PTB-XL + Chapman diagnosis | ❌ | SCP vs SNOMED — no ontology crosswalk |
| PTB-XL + Chapman rhythm | ❌ | SCP rhythm subset vs SNOMED rhythm — no crosswalk |
| LUDB + MITDB rhythm | ❌ | Different ontologies (LUDB_RHYTHM vs MITDB_RHYTHM) |
| Any + ISP diagnosis | N/A | No diagnosis labels in ISP |

### Foundation Model Training

| Dataset | Role | Can Train? | Constraint |
|---------|------|-----------|------------|
| MIMIC | SSL pretraining | ✅ | No labels needed — pure waveform |
| PTB-XL | Diagnosis eval | ✅ | Use official 10-fold CV; label as-is |
| Chapman | Rhythm eval | ✅ | Use SNOMED as-is |
| LUDB | Delineation eval | ✅ | 9 landmarks, signed convention |
| QTDB | Delineation eval | ✅ | t_onset masked, sparse matched |
| MITDB | Beat eval | ✅ | External benchmark only |
| INCART | Beat eval | ✅ | External benchmark only |

---

## Key Dataset-Specific Findings

### MIMIC-IV-ECG (800,035 records)
- **No annotations.** Pure waveform data.
- Machine measurements exist in .hea headers but are not extracted by any loader.
- Potential future source: machine-measured intervals (QT, QRS, PR) as weak supervision signals.

### PTB-XL (21,837 records)
- **SCP-ECG codes** have associated 0-100 certainty values — a unique feature not present in any other dataset.
- **Stratified 10-fold** is the only official cross-dataset split in the entire project.
- **71 SCP codes** include both diagnosis and rhythm codes mixed in the same dictionary.
- Recommendation: convert certainty values to binary at threshold ≥50 or preserve as regression targets.

### Chapman (45,152 records)
- **SNOMED-CT acronym codes** are binary (1.0) — no certainty values.
- Rhythm is a subset of diagnosis codes (11 of 52), not a separate field.
- No patient IDs, 1:1 patient:record.

### ISP (475 records) — Excluded from FM-v1
- **Only dataset with abs R-peak convention.** All others use signed.
- Peaks are **computed**, not expert-annotated — derived by maximum amplitude search within onset-offset windows.
- Foundation utility reduced to Low-Medium after 5-audit investigation series.
- **Not archived** — excluded from FM-v1 specifically. The evidence supports "not suitable for FM-v1," not "never useful." Future multi-lead SSL, lead reconstruction, or 12-lead representation learning may still benefit from ISP.
- `excluded_fm_v1` status preserves the option to revisit for future model generations.

---

## Recommendations

### Immediate (Code-Level)

1. **Preserve multi-task R-peak routing.** The 10-channel head (ch4=r_peak_signed, ch9=r_peak_abs) with dataset identity routing is the correct solution and should be carried forward into the FM pipeline.

2. **Maintain QTDB t_onset masking.** The existing mask mechanism (`mask[:, LM_T_ONSET] = False` for QTDB records) is correct and must be preserved in any future dataset abstraction.

3. **Keep per-dataset AHA7 mapping tables.** Do not attempt to unify AHA7 across MITDB/INCART/QTDB — the mapping tables encode legitimate differences in native symbol sets. Cross-evaluation must use each dataset's own mapping.

### Short-Term (Pre-Training)

4. **Create ontology crosswalks.** The largest blocker for multi-dataset supervised training is the lack of normalized diagnosis and rhythm ontologies. A mapping effort (SCP ↔ SNOMED ↔ UMLS) would enable PTB-XL + Chapman joint training.

5. **Do NOT mix diagnosis or rhythm datasets for training** until ontology crosswalks exist. Train and evaluate PTB-XL and Chapman independently.

### Long-Term (Post-FM-006)

6. **Extract MIMIC machine measurements.** MIMIC .hea files contain machine-computed intervals (QTc, QRS, PR, axis). These could provide weak supervision signals for SSL pretraining.

7. **CPSC2020 sub-source audit.** When the CPSC2020 loader is built, audit each sub-source independently for annotation conventions.

---

## Next Steps

1. FM-005 accepted → **FM-006: Foundation Corpus Builder** (build the training corpus with patient-level deduplication, 500 Hz resampling, and annotation-aware routing)
2. FM-007: Pretraining Strategy Review (masked ECG modeling, contrastive, lead reconstruction)
3. FM-008: Architecture Review (fit RTX 3050 4GB)
4. FM-009: Readiness Gate
5. FM-010: Foundation Model V1
