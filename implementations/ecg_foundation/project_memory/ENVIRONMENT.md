# ENVIRONMENT — Project Environment Configuration

## Python
- **Path:** `/home/raptor/.miniconda/envs/medresearch/bin/python`
- **Version:** 3.11.15

## Conda
- **Executable:** `/home/raptor/.miniconda/bin/conda`
- **Environment name:** `medresearch`
- **Invocation:** `/home/raptor/.miniconda/bin/conda run -n medresearch <command>`

## GPU
- **CUDA:** Available (torch 2.12.0+cu130)
- **Device:** CUDA-capable GPU
- **Fallback:** CPU (device auto-detected by `torch.cuda.is_available()`)

## PyTorch
- **Version:** 2.12.0+cu130
- **Install:** CUDA 13.0 variant

## Repository
- **Root:** `/home/workspace/nexus/assisted-projects/multi-ecg`
- **Source:** `src/` (27 .py files)
- **Scripts:** `scripts/` (40 .py files)
- **Tests:** `tests/` (12 .py files, 259 tests)

## Dataset Root
- **Path:** `/home/workspace/nexus/assisted-projects/multi-ecg/database/`
- **Datasets:** chapman, cpsc2020, incartdb, isp_delineation_dataset, ludb, mitdb, ptb, ptbxl, qtdb

## Results
- **Path:** `/home/workspace/nexus/assisted-projects/multi-ecg/results/`
- **Format:** JSON (`audit_{name}.json` or `audit_train_delineation_{stage}{tags}.json`)
- **Count:** 99 JSON result files

## Checkpoints
- **Path:** `/home/workspace/nexus/assisted-projects/multi-ecg/checkpoints/`
- **Format:** PyTorch `.pt` (state_dict only)
- **Count:** 122 checkpoint files
- **Ablation subdir:** `checkpoints/ablation/` (9 configs)

## Docs
- **Path:** `/home/workspace/nexus/assisted-projects/multi-ecg/docs/`
- **Count:** 60+ files (.md reports + .png images)

## Notification
- **Telegram Notifier:** Available and configured at `~/.config/telegram-notifier/config.yaml`
- **Python API:** `from telegram_notifier import notify` (levels: INFO, SUCCESS, WARNING, ERROR, CRITICAL)
- **CLI:** `notify-cli {INFO,SUCCESS,WARNING,ERROR,CRITICAL} [message]`
- **Use for:** Long-running training jobs (FM-010), critical audit completions, unexpected errors

## Known Failures
1. **Agent once installed CPU-only torch** — broke CUDA availability. Mitigation: only install via conda env; never run `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
2. **System Python lacks CUDA torch** — always use medresearch env for GPU training.
3. **Capacity scaling script OOM from pre-caching 40k MIMIC records** (9.6 GB → 3.6 GB limit). Mitigation: always use streaming datasets, never pre-cache full datasets. Test on 5k subsets.
