# Deployment Framework

Deployment configurations for local, remote, cloud, and hybrid environments.

## Structure

| Directory | Purpose |
|-----------|---------|
| [local/](local/) | Local/laptop deployment configs |
| [remote/](remote/) | Headless server deployment configs |
| [cloud/](cloud/) | Cloud deployment (AWS, etc.) configs |
| [migration/](migration/) | Environment migration procedures |
| [runpod/](runpod/) | RunPod-specific deployment configs |
| [monitoring/](monitoring/) | Deployment health monitoring |
| [cost_tracking/](cost_tracking/) | Compute and infrastructure costs |

## Supported Targets

- Laptop (local development)
- Headless server (dedicated research workstation)
- RunPod (cloud GPU)
- AWS (future)
- Hybrid (mixed local + cloud)
