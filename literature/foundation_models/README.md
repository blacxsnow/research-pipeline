# Foundation Models Literature

## Summary Template

See [literature/README.md](../README.md) for the paper summary template.

## Index

| Paper | Year | Key Idea |
|-------|------|----------|
| BERT | 2019 | Masked language modeling, bidirectional context |
| GPT | 2018-2023 | Autoregressive language modeling, scaling laws |
| MAE | 2021 | Masked autoencoder for vision, high masking ratio |
| wav2vec2 | 2020 | Contrastive speech representation learning |
| data2vec | 2022 | Self-supervised learning, modality-agnostic |
| DINO | 2021 | Self-distillation, patch-level features |
| SimCLR | 2020 | SimCLR contrastive learning framework |
| BYOL | 2020 | Bootstrap Your Own Latent (no negative pairs) |

## Highlight: Relevance to This Project

- **MAE**: Most relevant — masked reconstruction is our primary SSL objective (FM-007)
- **wav2vec2**: Relevant for future audio ECG integration
- **data2vec**: Relevant for future multimodal extension
- **SimCLR/BYOL**: Deferred to FM-v2 (augmentation sensitivity, batch-size requirements)
