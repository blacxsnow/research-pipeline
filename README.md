# Research Pipeline Platform

A reusable biomedical AI research platform providing infrastructure for research memory, experiment tracking, dataset governance, bias management, audit workflows, literature management, hypothesis tracking, evidence graphs, artifact provenance, benchmarking, model governance, deployment readiness, and reproducibility.

This platform supports multiple biomedical modalities: ECG, EEG, medical imaging, clinical NLP, EHR, and signal processing.

## Quick Links

| Subsystem | Purpose |
|-----------|---------|
| [memory/](memory/) | Project state, decisions, assumptions, risks, operational memory |
| [governance/](governance/) | Bias register, leakage register, reproducibility rules, ethics |
| [research/](research/) | Hypotheses, evidence graph, artifact lineage (PIPE-001A) |
| [literature/](literature/) | Paper summaries, literature tracking |
| [audits/](audits/) | Intake, dataset, architecture, training, evaluation, deployment, postmortem audits |
| [datasets/](datasets/) | Registry, intake audits, metadata, policies, versioning |
| [models/](models/) | Model registry, model cards, checkpoints, evaluations |
| [experiments/](experiments/) | Experiment lifecycle management |
| [benchmarks/](benchmarks/) | Benchmark definitions, leaderboards, protocols |
| [deployment/](deployment/) | Deployment configurations (local, remote, cloud) |
| [monitoring/](monitoring/) | Training, infrastructure, cost, scientific drift monitoring |
| [clinical/](clinical/) | Clinical ontologies, regulations, phenotypes |
| [multimodal/](multimodal/) | Modality scaffolding (ECG, EEG, EHR, imaging, NLP, wearables) |
| [reports/](reports/) | Milestone, audit, deployment reports |
| [templates/](templates/) | Reusable document templates |
| [resources/](resources/) | Reference library for models, datasets, standards |
| [docs/](docs/) | Platform documentation |
| [tooling/](tooling/) | Automation scripts, validators, generators |

## First Implementation

The ECG foundation-model project lives at [implementations/ecg_foundation/](implementations/ecg_foundation/).

## Principles

1. All conclusions require audit evidence.
2. Every experiment originates from a hypothesis.
3. Every claim cites evidence (supporting and conflicting).
4. All datasets require intake audit before use.
5. Never overwrite validated artifacts.
6. Track assumptions until validated or rejected.
7. Register every experiment with start/end/decision.
8. Document biases, limitations, and leakage sources explicitly.
