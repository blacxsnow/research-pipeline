# VALIDATION_RULES — Research Validation Standards

## Core Standard

Every major conclusion requires three forms of validation:

1. **Internal validation** — reproducibility within the training distribution
2. **External validation** — generalization to held-out distributions
3. **Ablation evidence** — isolation of the causal factor

## Internal Validation Rules

| Rule | Description | Threshold |
|------|-------------|-----------|
| Multi-seed stability | Run at least 3 seeds; report mean ± SD | CV < 10% for reliable results |
| Cross-validation | Use k-fold CV where feasible | Report all folds, not just best |
| Statistical significance | Report confidence intervals | 95% CI preferred |
| Reproducibility | Same seed + config yields same result | Exact match required |

## External Validation Rules

| Rule | Description | Threshold |
|------|-------------|-----------|
| Cross-dataset | Evaluate on at least one held-out dataset | Required for all major claims |
| Bidirectional | Cross-dataset transfers evaluated both ways | Required for transfer claims |
| Real-world distribution | Test set matches deployment distribution | Document any mismatch |

## Ablation Rules

| Rule | Description | Threshold |
|------|-------------|-----------|
| Control condition | Compare against appropriate baseline (random init, simpler model) | Always required |
| Component ablation | Remove or disable each claimed contribution | One ablation per component |
| Computational parity | Ablations run at same compute budget | Required for fair comparison |

## Failure Criteria

A result fails validation if:

- Single-seed only (no stability evidence)
- No external validation performed
- Ablation would contradict the claimed improvement
- Leakage source identified post-hoc
- Result not reproducible with provided seeds/config
