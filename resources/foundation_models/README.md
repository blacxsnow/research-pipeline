# Foundation Models — Knowledge Repository

Reference information about known foundation model architectures and approaches. No implementation code.

## BERT

- **Type:** Transformer encoder, masked language modeling
- **Key insight:** Bidirectional context + masked prediction learns rich representations
- **Relevance:** Theoretical foundation for masked ECG modeling

## MAE (Masked Autoencoder)

- **Type:** Vision Transformer, asymmetric encoder-decoder
- **Key insight:** High masking ratio (75%) forces meaningful reconstruction; decoder processes only visible patches
- **Relevance:** Most similar to our masked ECG modeling approach

## wav2vec2

- **Type:** CNN + Transformer, contrastive + masked prediction
- **Key insight:** Quantized targets from contrastive learning + masked prediction
- **Relevance:** Audio domain is closest non-ECG modality to ECG

## data2vec

- **Type:** Modality-agnostic, self-distillation + masked prediction
- **Key insight:** Same objective works for vision, speech, text
- **Relevance:** Future multimodal extension

## DINO

- **Type:** Vision Transformer, self-distillation
- **Key insight:** Patch-level features emerge without explicit segmentation
- **Relevance:** Deferred to FM-v2

## SimCLR

- **Type:** Contrastive learning
- **Key insight:** Strong augmentations + large batch size + normalized embeddings
- **Relevance:** Deferred to FM-v2 (augmentation sensitivity, batch-size requirements)

## BYOL

- **Type:** Non-contrastive self-supervised learning
- **Key insight:** Predictor network prevents representation collapse
- **Relevance:** Deferred to FM-v2
