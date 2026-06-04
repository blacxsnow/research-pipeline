# CRITICAL_RULES — Non-Negotiable Project Rules

## Environment

- Always use the project-specific Python environment (documented in ENVIRONMENT.md).
- Never use system Python for project work.
- Always invoke conda via explicit path: `/path/to/conda run -n <env> <command>`
- Do not install CPU-only torch over CUDA torch.

## Data

- Every dataset requires an intake audit before first use.
- Do not modify raw data files.
- All dataset conclusions must cite audit evidence.
- Subject-level splitting is mandatory where patient overlap exists.

## Checkpoints

- Never overwrite validated checkpoints.
- Always archive obsolete checkpoints before replacement.
- Name checkpoints with a consistent convention: `{model}_{dataset}_{config}{tags}.pt`

## Code

- Keep existing behavior as default; add new modes via flags/config.
- All experiments require a registered experiment ID before execution.
- Never commit secrets or keys to the repository.

## Methodology

- Every major conclusion requires:
  1. Internal validation
  2. External validation
  3. Ablation evidence
- Multi-seed experiments required for stochastic results.
- All cross-dataset transfers must be evaluated bidirectionally.

## Reproducibility

- Every experiment must record: seed, hyperparameters, environment, data splits.
- Results without reproducibility evidence are not accepted.
- Dataset splits must be frozen and hash-verified.

## Governance

- All biases must be documented in the bias register.
- All leakage sources must be documented in the leakage register.
- All assumptions must be tracked until validated or rejected.
