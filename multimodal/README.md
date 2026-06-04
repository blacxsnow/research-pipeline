# Multimodal Scaffolding

Structural placeholder ensuring the platform supports multiple biomedical modalities beyond ECG.

## Modalities

| Directory | Modality | Status |
|-----------|----------|--------|
| [ecg/](ecg/) | Electrocardiography | First implementation live at implementations/ecg_foundation/ |
| [eeg/](eeg/) | Electroencephalography | Future |
| [ehr/](ehr/) | Electronic Health Records | Future |
| [imaging/](imaging/) | Medical Imaging (X-ray, MRI, CT) | Future |
| [clinical_nlp/](clinical_nlp/) | Clinical Natural Language Processing | Future |
| [wearables/](wearables/) | Wearable Device Signals (PPG, accelerometry) | Future |

## Principle

When adding a new modality:

1. Create `implementations/{modality}_foundation/`
2. Use the platform templates (DATASET_INTAKE, AUDIT_TEMPLATE, MODEL_CARD)
3. Register datasets in `datasets/registry/`
4. Document modality-specific patterns in this directory
