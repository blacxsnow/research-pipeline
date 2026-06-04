# RISKS — Risk Register

## Technical Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Environment drift (dependency versions) | Medium | High | Freeze environments per implementation; use immutable conda envs |
| GPU incompatibility | Low | High | Always verify CUDA/torch compatibility before training runs |
| Storage exhaustion | Medium | Medium | Monitor disk usage; archive old checkpoints |

## Operational Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Context loss across agent sessions | High | Medium | Memory system as persistent state |
| Experiment duplication | Medium | Medium | Experiment registry; register before execution |
| Configuration drift across experiments | Medium | High | Standardized experiment templates |

## Dataset Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Patient leakage across splits | Medium | Critical | Subject-level splitting; leakage register |
| Label inconsistency across datasets | High | High | Annotation conventions audits |
| Dataset availability (download deprecation) | Low | High | Manifest with tree hashes; local mirrors |

## Bias Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Population bias limits generalization | High | High | Document in bias register; evaluate on external datasets |
| Annotation bias (expert subjectivity) | Medium | Medium | Inter-expert agreement audits |
| Measurement bias (different hardware) | Medium | Medium | Sampling rate and hardware provenance tracking |

## Deployment Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Model degrades in deployment environment | Medium | High | Deployment readiness checklist; environment parity testing |
| Silent failures in production | Low | Critical | Monitoring and alerting infrastructure |
