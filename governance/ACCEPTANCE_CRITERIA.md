# ACCEPTANCE_CRITERIA — Criteria for Accepting Results

## Result Acceptance Levels

### Level 1: Exploratory
- Single experiment, no replication
- Suitable for: hypothesis generation, debugging, initial exploration
- Requirements: None beyond good-faith execution

### Level 2: Validated
- Multi-seed (3+) with CV < 10%
- Internal validation complete
- Suitable for: internal project decisions
- Requirements: Seed list, hyperparameter config, dataset split hash

### Level 3: Robust
- Level 2 + external validation on held-out dataset
- Ablation evidence for claimed improvements
- Suitable for: publication-ready claims
- Requirements: All Level 2 + external eval results + ablation results

### Level 4: Production-Ready
- Level 3 + deployment validation
- Bias assessment complete
- Monitoring infrastructure in place
- Suitable for: clinical or production deployment
- Requirements: All Level 3 + deployment readiness review

## Gate Criteria

### Readiness Gate (Experiment Initiation)
- [ ] Experiment ID registered
- [ ] Dataset intake audit complete (or waived)
- [ ] Environment documented
- [ ] Success criteria defined

### Completion Gate (Experiment Close)
- [ ] Results archived
- [ ] Decision recorded
- [ ] Artifacts linked
- [ ] Acceptance level assigned

## Domain-Specific Criteria

For domain-specific acceptance criteria, see the relevant implementation:
- [ECG foundation model readiness gate](../implementations/ecg_foundation/docs/fm/AUDIT-FM-009.md)
