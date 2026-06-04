# Audit Index — Research Audit Reports

> **Purpose:** Central index linking historical audit reports in `docs/` (immutable) to the new `audits/completed/` structure.
> **Historical docs/ reports are IMMUTABLE** — do not move, modify, or delete them.

---

## 1. Delineation Audits (DEL series)

| Audit | File | Status | Summary |
|-------|------|--------|---------|
| DEL-001 | [`docs/AUDIT-DEL-001.md`](../../docs/AUDIT-DEL-001.md) | Completed | Delineation baseline establishment |
| DEL-001A | [`docs/AUDIT-DELINEATION-001A.md`](../../docs/AUDIT-DELINEATION-001A.md) | Completed | LUDB delineation audit |
| DEL-001B | [`docs/AUDIT-DELINEATION-001B.md`](../../docs/AUDIT-DELINEATION-001B.md) | Completed | QTDB delineation audit |
| DEL-001C | [`docs/AUDIT-DELINEATION-001C.md`](../../docs/AUDIT-DELINEATION-001C.md) | Completed | LUDB+QTDB combined delineation |
| DEL-002 | [`docs/AUDIT-DELINEATION-002.md`](../../docs/AUDIT-DELINEATION-002.md) | Completed | Delineation comparison across datasets |
| DEL-003 | [`docs/AUDIT-DELINEATION-003.md`](../../docs/AUDIT-DELINEATION-003.md) | Completed | Delineation quality metrics |
| DEL-004 | [`docs/AUDIT-DELINEATION-004.md`](../../docs/AUDIT-DELINEATION-004.md) | Completed | Delineation error analysis |
| DEL-006 | [`docs/AUDIT-DELINEATION-006.md`](../../docs/AUDIT-DELINEATION-006.md) | Completed | Delineation integration |
| DEL-008 | [`docs/AUDIT-DELINEATION-008.md`](../../docs/AUDIT-DELINEATION-008.md) | Completed | Delineation multi-task evaluation |
| DEL-009 | [`docs/AUDIT-DELINEATION-009.md`](../../docs/AUDIT-DELINEATION-009.md) | Completed | Delineation final assessment |

---

## 2. ISP Integration Audits (ISP series)

| Audit | File | Status | Summary |
|-------|------|--------|---------|
| ISP-007A | [`docs/AUDIT-ISP.md`](../../docs/AUDIT-ISP.md) | Completed | R-peak convention mismatch analysis (46.5% abs≠signed, 52ms δ) |
| ISP-007B | [`docs/AUDIT-ISP-008A.md`](../../docs/AUDIT-ISP-008A.md) | Completed | Signed-peak fix degrades ISP (20.39→33.24ms) |
| ISP-007C | [`docs/AUDIT-ISP-008A.md`](../../docs/AUDIT-ISP-008A.md) | Completed | ISP_250 vs ISP_1000 transfer comparison |
| ISP-007D | [`docs/AUDIT-ISP-008A.md`](../../docs/AUDIT-ISP-008A.md) | Completed | Experimental split pretraining (−20-24%, overturned) |
| ISP-008A | [`docs/AUDIT-ISP-008A.md`](../../docs/AUDIT-ISP-008A.md) | Completed | Official split replication (ISP-only +7%, pretrain fails) |
| ISP-008B | [`docs/AUDIT-ISP-008B.md`](../../docs/AUDIT-ISP-008B.md) | Completed | Multi-seed stability (CV=41.8%, FAIL) |
| ISP-008C | [`docs/AUDIT-ISP-008C.md`](../../docs/AUDIT-ISP-008C.md) | Completed | 5-fold CV (CV=64.5%, model unpredictable) |
| ISP-008D | [`docs/AUDIT-ISP-008D.md`](../../docs/AUDIT-ISP-008D.md) | Completed | Pretraining ablation (all 6 cross-directions worse than scratch) |
| ISP-008E | [`docs/AUDIT-ISP-008E.md`](../../docs/AUDIT-ISP-008E.md) | Completed | Frozen encoder evaluation (141-389ms, 3-7× worse than random) |
| ISP-METHODOLOGY | [`docs/AUDIT-ISP-METHODOLOGY.md`](../../docs/AUDIT-ISP-METHODOLOGY.md) | Completed | **Final verdict: DO NOT INTEGRATE ISP** |
| MT-FINDINGS | [`docs/AUDIT-MT-FINDINGS.md`](../../docs/AUDIT-MT-FINDINGS.md) | Completed | Multi-task R-peak findings (CV=18.5% merged, do not integrate ISP) |

---

## 3. Training Audits (TRAIN series)

| Audit | File | Status | Summary |
|-------|------|--------|---------|
| TRAIN-001 | [`docs/AUDIT-TRAIN-001.md`](../../docs/AUDIT-TRAIN-001.md) | Completed | Training pipeline baseline |
| TRAIN-002 | [`docs/AUDIT-TRAIN-002.md`](../../docs/AUDIT-TRAIN-002.md) | Completed | Training configuration audit |
| TRAIN-005 | [`docs/AUDIT-TRAIN-005.md`](../../docs/AUDIT-TRAIN-005.md) | Completed | Training stability |
| TRAIN-006 | [`docs/AUDIT-TRAIN-006.md`](../../docs/AUDIT-TRAIN-006.md) | Completed | Training convergence analysis |
| TRAIN-006A | [`docs/AUDIT-TRAIN-006A.md`](../../docs/AUDIT-TRAIN-006A.md) | Completed | Training convergence sub-audit A |
| TRAIN-006B | [`docs/AUDIT-TRAIN-006B.md`](../../docs/AUDIT-TRAIN-006B.md) | Completed | Training convergence sub-audit B |
| TRAIN-006C | [`docs/AUDIT-TRAIN-006C.md`](../../docs/AUDIT-TRAIN-006C.md) | Completed | Training convergence sub-audit C |
| TRAIN-007 | [`docs/AUDIT-TRAIN-007.md`](../../docs/AUDIT-TRAIN-007.md) | Completed | Training loss analysis |
| TRAIN-009 | [`docs/AUDIT-TRAIN-009.md`](../../docs/AUDIT-TRAIN-009.md) | Completed | Training generalization |
| TRAIN-010 | [`docs/AUDIT-TRAIN-010.md`](../../docs/AUDIT-TRAIN-010.md) | Completed | Training reproducibility |
| TRAIN-011 | [`docs/AUDIT-TRAIN-011.md`](../../docs/AUDIT-TRAIN-011.md) | Completed | Training hyperparameter analysis |
| TRAIN-011B | [`docs/AUDIT-TRAIN-011B.md`](../../docs/AUDIT-TRAIN-011B.md) | Completed | Training hyperparameter sub-audit |

---

## 4. Data Audits (DATA series)

| Audit | File | Status | Summary |
|-------|------|--------|---------|
| DATA-005 | [`docs/AUDIT-DATA-005.md`](../../docs/AUDIT-DATA-005.md) | Completed | Data quality evaluation |
| DATA-006 | [`docs/AUDIT-DATA-006.md`](../../docs/AUDIT-DATA-006.md) | Completed | Data consistency check |
| DATA-007 | [`docs/AUDIT-DATA-007.md`](../../docs/AUDIT-DATA-007.md) | Completed | Data leakage analysis |

---

## 5. Model Audits (MODEL series)

| Audit | File | Status | Summary |
|-------|------|--------|---------|
| MODEL-001 | [`docs/AUDIT-MODEL-001.md`](../../docs/AUDIT-MODEL-001.md) | Completed | Model architecture audit |
| MODEL-002 | [`docs/AUDIT-MODEL-002.md`](../../docs/AUDIT-MODEL-002.md) | Completed | Model capacity analysis |
| MODEL-003 | [`docs/AUDIT-MODEL-003.md`](../../docs/AUDIT-MODEL-003.md) | Completed | Model head design |
| MODEL-004 | [`docs/AUDIT-MODEL-004.md`](../../docs/AUDIT-MODEL-004.md) | Completed | Model evaluation |

---

## 6. Ontology Audits (ONTO series)

| Audit | File | Status | Summary |
|-------|------|--------|---------|
| ONTO-001 | [`docs/AUDIT-ONTO-001.md`](../../docs/AUDIT-ONTO-001.md) | Completed | Beat label ontology |
| ONTO-002 | [`docs/AUDIT-ONTO-002.md`](../../docs/AUDIT-ONTO-002.md) | Completed | Diagnosis label ontology |

---

## 7. Diagnosis Audits (DIAG series)

| Audit | File | Status | Summary |
|-------|------|--------|---------|
| DIAG-001 | [`docs/AUDIT-DIAG-001.md`](../../docs/AUDIT-DIAG-001.md) | Completed | Diagnosis baseline |
| DIAG-002 | [`docs/AUDIT-DIAG-002.md`](../../docs/AUDIT-DIAG-002.md) | Completed | Diagnosis model evaluation |
| DIAG-003 | [`docs/AUDIT-DIAG-003.md`](../../docs/AUDIT-DIAG-003.md) | Completed | Diagnosis cross-dataset |

---

## 8. Visualization Audits (VIS series)

| Audit | File | Status | Summary |
|-------|------|--------|---------|
| VIS-001 | [`docs/AUDIT-VIS-001.md`](../../docs/AUDIT-VIS-001.md) | Completed | Visualization pipeline |
| VIS-002 | [`docs/AUDIT-VIS-002.md`](../../docs/AUDIT-VIS-002.md) | Completed | Per-beat visualization |
| VIS-003 | [`docs/AUDIT-VIS-003.md`](../../docs/AUDIT-VIS-003.md) | Completed | Aggregate visualization |

---

## 9. Other Audits

| Audit | File | Status | Summary |
|-------|------|--------|---------|
| LUDB-ROOT-001 | [`docs/AUDIT-LUDB-ROOT-001.md`](../../docs/AUDIT-LUDB-ROOT-001.md) | Completed | LUDB root mean square analysis |
| LUDB-007 | [`docs/AUDIT-LUDB-007.md`](../../docs/AUDIT-LUDB-007.md) | Completed | LUDB quality audit |
| BEAT-001 | [`docs/AUDIT-BEAT-001.md`](../../docs/AUDIT-BEAT-001.md) | Completed | Beat classification baseline |
| TRANSFER-001 | [`docs/AUDIT-TRANSFER-001.md`](../../docs/AUDIT-TRANSFER-001.md) | Completed | Transfer learning evaluation |
| METRIC-001 | [`docs/AUDIT-METRIC-001.md`](../../docs/AUDIT-METRIC-001.md) | Completed | Metric correctness |
| RETRAINING | [`docs/RETRAINING_AUDIT.md`](../../docs/RETRAINING_AUDIT.md) | Completed | Full retraining assessment |

---

## 10. FM-MS Foundation Model Program Audits

| Audit | File | Status | Summary |
|-------|------|--------|---------|
| FM-001 | `audits/completed/AUDIT-FM-001.md` | **Complete (9.5/10)** | Foundation Dataset Census |
| FM-001B | `metadata/dataset_registry.yaml` | **Complete (v3.1)** | Dataset Registry — single source of truth with lead_standard, label_type, evaluation_role, foundation_priority |
| FM-001C | `audits/completed/AUDIT-FM-001C.md` | **Accepted (v1.1)** | Patient Leakage Audit — MIMIC: HIGH (bin-stratified split designed); PTB-XL: ZERO; Chapman: ZERO |
| FM-001D | *(deferred)* | Pending | Temporal Structure Audit — chronology / longitudinal ordering for MIMIC, PTB-XL |
| FM-002 | `docs/AUDIT-FM-002.md` | **Complete (design only)** | ECGSample Specification — frozen dataclass with optional subject_id, flexible labels dict. No implementation until FM-003+. |
| FM-003 | *(planned)* | Pending | Sampling Rate Audit — inventory all fs, evaluate 4+ strategies, recommend |
| FM-004 | *(planned)* | Pending | Dataset Governance |
| FM-005 | *(planned)* | Pending | Annotation Convention Audit |
| FM-006 | *(planned)* | Pending | Foundation Benchmark Suite |
| FM-007 | *(planned)* | Pending | Pretraining Strategy Review |
| FM-008 | *(planned)* | Pending | Architecture Review |
| FM-009 | *(planned)* | Pending | Readiness Gate |
| FM-010 | *(planned)* | Pending | Foundation Model V1 Training |

---

## Audit Report Conventions

- **docs/**: Immutable historical reports (DO NOT modify)
- **audits/completed/**: Completed FM-MS-era audit documents
- **audits/active/**: In-progress FM-MS audits
- **audits/archived/**: Superseded or outdated audit iterations
- **audits/templates/**: Reusable audit templates

*Last updated: 2026-06-03*
