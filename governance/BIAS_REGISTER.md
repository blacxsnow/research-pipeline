# BIAS_REGISTER — Tracked Biases

This register documents known biases across datasets, models, and evaluation procedures. Biases are tracked explicitly to inform interpretation, avoid overclaiming, and guide mitigation.

## Dataset Biases

### MIMIC-IV-ECG

| Bias Type | Description | Severity | Mitigation |
|-----------|-------------|----------|------------|
| Population bias | ICU patients only; not representative of general/ambulatory population | High | External validation on non-ICU datasets |
| Demographic bias | Beth Israel Deaconess Medical Center catchment; limited geographic/demographic diversity | High | Cross-dataset validation (Chapman, PTB-XL) |
| Acuity bias | ICU ECGs capture acute illness episodes; resting ECGs differ systematically | Medium | Document as ICU-specific corpus |

### PTB-XL

| Bias Type | Description | Severity | Mitigation |
|-----------|-------------|----------|------------|
| Population bias | German cardiology patients; referral bias toward abnormal findings | Medium | Cross-dataset validation |
| Label bias | Expert-provided SCP codes; inter-expert variability documented | Low | 10-fold CV with patient-disjoint splits |
| Recording bias | 100 Hz and 500 Hz versions; systematic differences in signal quality | Low | Use 500 Hz for FM evaluation |

### Chapman

| Bias Type | Description | Severity | Mitigation |
|-----------|-------------|----------|------------|
| Population bias | Chinese hospital patients; ethnic and demographic differences from MIMIC | Medium | This is actually a strength for generalization testing |
| Label bias | SNOMED-CT codes mapped from structured diagnosis; no inter-expert agreement data | Medium | Use only for rhythm classification |
| Sampling bias | 45k records from single healthcare system | Medium | Cross-dataset validation required |

### LUDB

| Bias Type | Description | Severity | Mitigation |
|-----------|-------------|----------|------------|
| Annotation bias | Single-expert delineation; no inter-expert agreement measured | High | Cross-validate against QTDB |
| Selection bias | 200 curated records; may not represent full delineation difficulty | Medium | Include QTDB for harder cases |

### QTDB

| Bias Type | Description | Severity | Mitigation |
|-----------|-------------|----------|------------|
| Annotation bias | Inter-expert disagreement exists (documented in FM-005) | Medium | Use both experts where available |
| Sampling bias | 105 records, 2 leads only; limited coverage | Medium | Use primarily as secondary benchmark |

### ISP

| Bias Type | Description | Severity | Mitigation |
|-----------|-------------|----------|------------|
| Annotation bias | R-peak absolute value convention (differs from all other datasets: 46.5% abs≠signed) | High | Excluded from FM-v1; separate multi-task head |
| Source bias | Single-institution dataset | Medium | Evaluate transferability before integration |

## Model Biases

| Bias Type | Description | Severity | Mitigation |
|-----------|-------------|----------|------------|
| Training data bias | Encoder trained primarily on MIMIC (92.3% of FM corpus) | Medium | Validate on PTB-XL, Chapman, MITDB, INCART |
| Architecture bias | Temporal CNN lacks cross-lead mechanisms | Medium | Revisit lead-aware architectures for FM-v2 |

## Evaluation Biases

| Bias Type | Description | Severity | Mitigation |
|-----------|-------------|----------|------------|
| Benchmark contamination | Risk of test data leaking into training | Critical | Subject-level splitting; frozen split hashes |
| Metric bias | AUROC overweights easy negatives; may mask failure modes | Medium | Report multiple metrics (sensitivity, PPV, F1, MAE) |
| Publication bias | Only positive results reported | Medium | Track all experiments including failed ones |
