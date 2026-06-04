# Artifact Lineage

Provenance tracking for all research artifacts. Every artifact (checkpoint, result file, dataset split) should know its lineage chain.

## Lineage Chain Model

```text
checkpoint.pt
    ↓ trained_from
experiment
    ↓ used_config
hyperparameters
    ↓ used_data
dataset_version
    ↓ derived_from
raw_data
```

And separately:

```text
checkpoint.pt
    ↓ evaluated_by
evaluation_run
    ↓ produced
results.json
```

## Artifact Types

| Type | Examples | Required Provenance |
|------|----------|---------------------|
| Checkpoint | `.pt` files | Experiment ID, training config hash, dataset version, code commit |
| Result | `.json` files | Evaluation config, checkpoint hash, dataset version |
| Dataset split | `.csv` split files | Dataset version, split strategy, seed, hash |
| Log | `.log` files | Experiment ID, timestamp |
| Model card | `.md` | Model version, checkpoint hash, evaluation IDs |

## Implementation Note

Full automated lineage tracking requires tooling (PIPE-002). For now, document provenance manually in each artifact's accompanying metadata file.
