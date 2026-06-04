# ENVIRONMENT — Project Environment Configuration

## Python

- **Path:** As specified per implementation (see implementations/ecg_foundation/project_memory/ENVIRONMENT.md)
- **Version:** As specified per implementation

## Conda

- **Executable:** As specified per implementation
- **Environment name:** As specified per implementation
- **Invocation:** `/path/to/conda run -n <env> <command>`

## GPU

- **CUDA:** Available (version varies by implementation)
- **Device:** CUDA-capable GPU or CPU fallback

## Repository

- **Root:** `/home/workspace/nexus/assisted-projects/research-pipeline`
- **Platform code:** Root-level directories
- **Implementation code:** `implementations/`

## Known Failures

1. Installing CPU-only torch can break CUDA availability. Mitigation: only install via conda env.
2. System Python typically lacks necessary packages. Mitigation: always use project conda env.
3. Large datasets can exceed system RAM with naive loading. Mitigation: use streaming/lazy loading.
