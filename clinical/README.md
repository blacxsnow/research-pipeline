# Clinical Infrastructure

Placeholder for clinical-grade components required for computational medicine and digital health.

## Structure

| Directory | Purpose |
|-----------|---------|
| [ontologies/](ontologies/) | Clinical ontologies: SNOMED-CT, ICD, LOINC, RxNorm |
| [regulatory/](regulatory/) | Regulatory guidance: FDA, MDR, CDS clinical decision support framework |
| [phenotypes/](phenotypes/) | Clinical phenotype definitions and algorithms |

## Design Principle

This directory exists to ensure the platform does not silently become ECG-only. When the platform expands beyond ECG into EHR, clinical NLP, or multimodal diagnostics, these directories provide the structural foundation.

Populate as regulatory or clinical requirements emerge.
