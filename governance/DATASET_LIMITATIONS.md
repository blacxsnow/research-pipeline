# DATASET_LIMITATIONS — Known Dataset Limitations

This file documents known limitations of each dataset used in the platform.

## MIMIC-IV-ECG

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| ICU patients only; not general population | Models may overfit to ICU physiology | External validation on ambulatory datasets (PTB-XL, Chapman) |
| Machine measurements only; no expert annotations | Cannot validate SSL quality against expert labels | Use PTB-XL/Chapman linear probe as proxy |
| Single institution (BIDMC) | Geographic/demographic homogeneity | Cross-dataset generalization testing |
| Unlabeled for diagnosis/rhythm | Cannot use for supervised tasks | SSL-only role |

## PTB-XL

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| 100 Hz version available (HR version smaller) | Lower resolution may miss fine morphology | Always use 500 Hz version for FM evaluation |
| SCP code ontology not standardized across centers | Cross-dataset ontology conflicts | Do not mix PTB-XL + Chapman for training |
| Single institution (PTB, Berlin) | Geographic limitation | External validation on other institutions |

## Chapman

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| No patient IDs; 1:1 mapping assumed | Cannot verify subject-level split | Assume 1:1 per published documentation |
| SNOMED-CT codes extracted from structured diagnosis | Possible mapping errors | Manual verification on sample |
| Single healthcare system in China | Geographic/demographic specificity | Benefits: cross-population generalization testing |

## MITDB

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| Only 2 leads (MLII, V5) | Cannot evaluate 12-lead R-peak detection | Supplement with INCART (12-lead) |
| Short recordings (30 min, 48 records) | Limited diversity | Use as external benchmark only |
| 360 Hz sampling rate | Requires resampling for 500 Hz models | Resample-poly with anti-aliasing |

## LUDB

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| Single-expert delineation | No inter-expert reliability data | Cross-validate against QTDB |
| 200 records only | Small sample size | Use as primary delineation benchmark; supplement with QTDB |

## QTDB

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| 250 Hz sampling rate | Lower temporal resolution | Resample to 500 Hz |
| 2 leads only | Limited spatial coverage | 12-lead information cannot be derived |
| t_onset permanently missing | Cannot evaluate full delineation | Per-dataset masking in loss function |

## ISP

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| 1000 Hz native rate | Requires resampling for 500 Hz pipeline | Scipy.signal.resample_poly |
| Absolute R-peak convention (46.5% differ from signed) | Convention conflict with all other datasets | Excluded from FM-v1; separate multi-task head |
| Single institution | Limited diversity | Transfer tests inconclusive |

## CPSC2020

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| 43,101 records from 6 heterogeneous sub-sources | Consistency issues across sub-sources | Use only as downstream arrhythmia benchmark |
| No loader implemented | Cannot be used without implementation effort | Tracked for future development |
