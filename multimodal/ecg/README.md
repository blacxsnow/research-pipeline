# ECG Modality

The first modality implemented on this platform. See [implementations/ecg_foundation/](../../implementations/ecg_foundation/).

## ECG-Specific Considerations

- Standard 12-lead configuration (leads I, II, III, aVR, aVL, aVF, V1-V6)
- Typical sampling rates: 250-1000 Hz (canonical 500 Hz)
- Common durations: 10s standard, up to 30min for Holter
- Key ontologies: SCP-ECG, AHA7 beat classification, SNOMED-CT for diagnosis
- Critical leakage risk: subject-level splitting (~5 ECGs/subject in MIMIC)
