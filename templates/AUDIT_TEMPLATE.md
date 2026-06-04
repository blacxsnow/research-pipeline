# Audit Template

Use this template for all project audits.

```markdown
# AUDIT-{ID}: {Title}

**Status:** {Draft / In Progress / Complete / Accepted / Rejected}
**Date:** {YYYY-MM-DD}
**Lead:** {Name}

## Objective

What question does this audit answer?

## Hypothesis

What do we expect to find?

## Method

How was the audit conducted? (Dataset, model, training config, hyperparameters)

### Configuration

- **Model:**
- **Data:**
- **Training:**
- **Evaluation:**

## Results

### Key Findings

1. Finding 1
2. Finding 2
3. Finding 3

### Quantitative Results

| Metric | Value | Comparison |
|--------|-------|------------|
| Metric 1 | X | Y |

## Decision

- [ ] Accept
- [ ] Accept with revisions (document below)
- [ ] Reject (document rationale below)

## Rationale

## Artifacts

- **Report:** `docs/AUDIT-{ID}.md`
- **Results:** `results/audit_{name}.json`
- **Checkpoints:** `checkpoints/{name}.pt`

## Next Actions

1. Action 1
2. Action 2
```
