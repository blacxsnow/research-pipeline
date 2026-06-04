# ETHICS_AND_SAFETY — Ethical Considerations

## Guiding Principles

1. **Beneficence**: Research should benefit patients and clinical practice.
2. **Non-maleficence**: Risks of harm must be identified and mitigated.
3. **Autonomy**: Patient data rights and consent must be respected.
4. **Justice**: Benefits and burdens should be distributed fairly.
5. **Transparency**: Limitations and biases must be openly documented.

## Data Ethics

| Consideration | Practice |
|---------------|----------|
| Data provenance | All datasets sourced from reputable repositories (PhysioNet, published papers) |
| Patient consent | All datasets have institutional ethics approval and patient consent |
| Privacy | Patient identifiers never stored or committed; subject IDs are anonymous |
| Licensing | All dataset licenses documented in metadata/manifests |

## Safety Considerations

| Risk | Mitigation |
|------|------------|
| Model used for clinical decision-making without validation | Document that all models are research-only; no clinical deployment |
| Over-reliance on model outputs in research | Statistical rigor; multi-seed; external validation |
| Reinforcement of healthcare disparities | Bias register; population bias documentation |
| Misinterpretation of model capabilities | Clear model cards with limitations section |
| Reproducibility crisis | Comprehensive experiment logging; frozen splits |

## Deployment Ethics

- Models must pass acceptance Level 3 (Robust) before any production consideration.
- Deployment readiness review must include bias and safety assessment.
- Monitoring must detect silent degradation.
- Users must be informed when interacting with model outputs.

## Reporting

- Ethical concerns should be documented in the relevant experiment or model card.
- Systemic ethical issues should be escalated to project governance.
