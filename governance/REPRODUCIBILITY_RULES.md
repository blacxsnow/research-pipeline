# REPRODUCIBILITY_RULES — Reproducibility Standards

## Hard Requirements

Every experiment must record and archive:

### Environment
- Operating system version
- Python version
- Package versions (pip freeze or conda env export)
- CUDA version
- GPU hardware

### Data
- Dataset names and versions
- Exact split definitions (file paths, or frozen split hash)
- Preprocessing steps (resampling, normalization, filtering)
- Any data filtering criteria

### Training
- Random seed(s)
- Hyperparameters (learning rate, batch size, optimizer, scheduler)
- Model architecture (exact config, parameter count)
- Training duration (epochs, steps)
- Hardware used (including whether GPU was deterministic)

### Evaluation
- Evaluation script version
- Metrics definition (exact formula)
- Post-processing steps
- Threshold selection method (if applicable)

## Recommended Practices

- Use frozen random seeds for all stochastic operations (Python, NumPy, PyTorch).
- Freeze dataset splits and verify with hashes.
- Archive evaluation scripts alongside results.
- Record wall-clock time alongside epoch/step counts.

## Verification

- Every published result must be reproducible by a reviewer using the archived configuration.
- If full reproducibility is not possible (e.g., GPU nondeterminism), document the expected variation range.
