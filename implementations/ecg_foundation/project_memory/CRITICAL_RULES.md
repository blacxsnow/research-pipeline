# CRITICAL_RULES — Non-Negotiable Project Rules

## Environment
- Always use: `/home/raptor/.miniconda/envs/medresearch/bin/python`
- Never use system Python (`/usr/bin/python3`)
- Always invoke conda via: `/home/raptor/.miniconda/bin/conda run -n medresearch <command>`
- Tests: `/home/raptor/.miniconda/bin/conda run -n medresearch python -m pytest tests/ -v`
- Do NOT install CPU-only torch over CUDA torch (known failure: agent once broke CUDA support)

## Data
- Do NOT modify ISP loader (`src/data/datasets/isp_loader.py`)
- Do NOT modify historical audit result JSON files in `results/`
- New datasets require intake audit before training
- All benchmark conclusions must cite audit evidence
- **MIMIC-IV-ECG: SUBJECT-LEVEL SPLITTING IS MANDATORY.** ~5 ECGs/subject means record-level splitting will massively overestimate performance and invalidate all downstream conclusions. This is the highest-risk leakage source in the project.

## Checkpoints
- Do not overwrite validated checkpoints
- Checkpoint naming: `delineation_{dataset}_{lead}_hd{hidden_dim}_nb{n_blocks}{tags}.pt`
- Result JSON naming: `audit_train_delineation_{stage}{tags}.json`

## Code
- Keep existing behavior as default; add new modes via flags/config
- No architectural changes beyond the multi-task head (shared encoder, delineation head only)
- LANDMARKS (9) must remain unchanged for backward compatibility
- LANDMARKS_MT (10) must preserve index alignment: non-r-peak indices identical to LANDMARKS

## Methodology
- All ISP integration experiments must reference AUDIT-ISP-METHODOLOGY.md as final verdict
- Multi-seed stability: CV < 10% threshold for reliable results
- All cross-dataset transfers must be evaluated bidirectionally
- External eval on MITDB/INCART: report sensitivity, PPV, F1, localization MAE
