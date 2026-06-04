# Scientific Drift Monitoring

Tracks scientific validity metrics over time: representation quality, distribution shifts, and model decay.

## Metrics to Track

| Metric | What It Detects | Frequency |
|--------|-----------------|-----------|
| Embedding distribution shift | Input data distribution changing over time | Per evaluation run |
| Class imbalance drift | Label distribution shifting | Per dataset version |
| Representation collapse | Encoder producing trivial embeddings | Per checkpoint |
| OOD detection rate | Novel inputs outside training distribution | Per deployment |
| Benchmark score drift | Model performance degrading | Per evaluation run |

## Integration

Scientific drift monitoring should be integrated into:

1. **Training runs** — log embedding statistics, representation rank, feature variance
2. **Evaluation runs** — compare distributions against reference baselines
3. **Deployment** — monitor for OOD inputs and score degradation

## Reference Baselines

For each model, establish reference distributions at release time. Future distributions are compared against these baselines.
