# Paper Summary Template

Use this template for all literature summaries.

```markdown
# Paper Title

**Authors:** ...
**Year:** ...
**Venue:** ...

## Problem

What problem does this paper address?

## Dataset

What datasets were used? Size, domain, source?

## Architecture

What is the model architecture? Key design choices?

## Training Objective

What loss function? Self-supervised? Supervised? Multi-task?

## Evaluation

How was the model evaluated? What metrics? What baselines?

## Key Findings

What are the most important results or insights?

## Limitations

What limitations did the authors identify? What limitations do you see?

## Reusable Ideas

What ideas or techniques could be applied in this project?

## Ideas to Avoid

What approaches should not be repeated?
```

---

## Quick Reference Index

### General Foundation Models

| Model | Year | Key Idea | Reusable For |
|-------|------|----------|-------------|
| BERT | 2019 | Masked language modeling | Masked ECG modeling inspiration |
| MAE | 2021 | Masked autoencoder | Reconstruction-based SSL |
| wav2vec2 | 2020 | Contrastive speech representation | Audio-to-ECG transfer ideas |
| data2vec | 2022 | Self-supervised learning without modality-specific design | Modality-agnostic SSL |
| DINO | 2021 | Self-distillation with no labels | Vision transformer self-supervision |
| SimCLR | 2020 | Contrastive learning with augmentations | Augmentation-based SSL (deferred to v2) |
| BYOL | 2020 | Bootstrap your own latent | Non-contrastive SSL |

### Biomedical Foundation Models

| Model | Year | Modality | Reusable For |
|-------|------|----------|-------------|
| HeartBEiT | 2023 | ECG | ECG-specific masked modeling |
| ECG-FM | 2024 | ECG | ECG foundation model strategies |
| HeartLang | 2024 | ECG + Language | Multimodal ECG-language future |
| BioBERT | 2019 | Text (Clinical NLP) | NLP components (future) |
| RadImageNet | 2022 | Medical Imaging | Imaging transfer learning |
