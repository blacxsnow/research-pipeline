# Model Governance

Registry, model cards, checkpoints, and evaluations for all models developed on the platform.

## Structure

| Directory | Purpose |
|-----------|---------|
| [registry/](registry/) | Central model registry |
| [model_cards/](model_cards/) | Per-model documentation cards |
| [checkpoints/](checkpoints/) | Trained model weights |
| [evaluations/](evaluations/) | Evaluation results and reports |

## Principles

- Every model gets a model card documenting purpose, training data, limitations, and biases.
- Never overwrite validated checkpoints.
- All evaluations must be reproducible.
