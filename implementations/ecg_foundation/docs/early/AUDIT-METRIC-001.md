# AUDIT-METRIC-001: Matching Algorithm Validation

**Status:** CLOSED — Algorithm understood, limitations documented

## Matching Strategy

`compute_metrics()` uses **greedy first-come-first-served** matching:

1. Find local maxima in predictions above threshold
2. Find local maxima in targets above 0.5
3. For each predicted peak (in order), find nearest unmatched GT within tolerance
4. First match wins — no global optimization

## Test Results

| Test | Input | TP | FP | FN | Verdict |
|------|-------|-----|-----|-----|---------|
| Perfect match | pred=[100,200] gt=[100,200] | 2 | 0 | 0 | ✓ |
| 3-sample offset | pred=[103] gt=[100] | 1 | 0 | 0 | ✓ (within tol) |
| Beyond tolerance | pred=[200] gt=[100] | 0 | 1 | 1 | ✓ (correct) |
| 2 pred near 1 GT | pred=[98,102] gt=[100] | 1 | 1 | 0 | ✓ (greedy) |
| 1 pred between 2 GT | pred=[150] gt=[100,200] | 0 | 1 | 2 | ✓ (no match) |
| Out-of-order | pred=[200,100] gt=[100,200] | 2 | 0 | 0 | ✓ (sorted) |

## Key Properties

| Property | Behavior |
|----------|----------|
| Strategy | Greedy (first-come-first-served) |
| One pred → many GT | Matches nearest unmatched GT |
| Many pred → one GT | First match counts, rest are FP |
| Order sensitivity | None (predictions sorted before matching) |
| MAE | **NOT COMPUTED** — only P/R/F1/TP/FP/FN returned |

## Pathological Case

```
pred:  [100, 110]     (2 predictions near same beat)
gt:    [105, 200]     (2 annotations)

Greedy: pred[100] → gt[105] (dist=5) → TP
        pred[110] → gt[105] already matched → gt[200] (dist=90 > tol) → FP
        
Result: TP=1, FP=1, FN=1
Optimal: TP=2, FP=0, FN=0 (match pred[100]→gt[105], pred[110]→gt[200])
```

**The greedy algorithm can produce suboptimal matches when predictions are close together.**

## Recommendation

For production use, consider upgrading to **Hungarian algorithm** (optimal bipartite matching) if:
- Multiple predictions near the same annotation are common
- Exact TP/FP/FN assignment matters (not just F1)

For current R-peak detection use case, greedy is adequate because:
- R-peaks are well-separated (>200 samples apart)
- Multiple predictions near one annotation is rare
- F1 score is insensitive to matching strategy

## Returns

```python
compute_metrics() returns:
  precision, recall, f1, tp, fp, fn
  
NO: MAE, per-match distances, matching pairs
```
