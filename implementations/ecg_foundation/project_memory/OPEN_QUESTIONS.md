# OPEN_QUESTIONS — Unresolved Research Questions

## Multi-Task Architecture (Closed)
1. ~~Can multi-task R-peak heads (signed + abs) definitively resolve ISP instability?~~ **Partially: CV dropped 41.8%→18.5% but still above 10% threshold**
2. ~~Does the shared encoder benefit from seeing both R-peak conventions simultaneously?~~ **No — external eval shows degradation on INCART (F1 0.97→0.88)**
3. ~~Is the 10-channel output sufficient?~~ **Yes — but shared encoder is still confused by conflicting conventions**

## External Generalization (Closed)
4. ~~Can MITDB/INCART validate MT generalization?~~ **Yes — unified L+Q remains best**
5. ~~Does signed head outperform abs on signed datasets?~~ **Yes — MITDB F1 0.98 vs 0.35**
6. ~~Is localization MAE competitive?~~ **Yes — 7-11ms, competitive with dedicated detectors**

## Stability (Closed)
7. ~~Multi-seed CV < 10%?~~ **No — 18.5% merged, 27.2% signed, 2.6% abs**
8. ~~Inherently more stable?~~ **Abs head yes (2.6%), signed head no (27.2%)**

## Foundation Model - Data (Closed by FM-001—FM-006)
9. ~~Should MIMIC use all 12 leads or a subset?~~ **All 12 leads — embedded as spatial dimension, not flattened**
10. ~~What is the optimal sampling rate?~~ **500 Hz canonical (FM-003)**
11. ~~Chapman patient leakage?~~ **Zero — 1:1 patient:record mapping (FM-001C)**
12. ~~What is the optimal corpus composition?~~ **MIMIC (SSL) + PTB-XL (diagnosis benchmark) + Chapman (rhythm benchmark) (FM-006)**

## Foundation Model - Methodology (Closed by FM-007—FM-009)
13. ~~What SSL strategy is best?~~ **Masked ECG Modeling (time masking, 40%) (FM-007, FM-008C)**
14. ~~What is the optimal context length?~~ **Curriculum: W=1024→2048→4096 (FM-008B)**
15. ~~What encoder capacity?~~ **hd32_nb4 (169k params) — pragmatic optimum (FM-008A)**
16. ~~Are proxy benchmarks trustworthy?~~ **Yes — FM-009 confirmed: PTB-XL LP reproducible (0.8202 vs 0.8271), Chapman cross-dataset generalization (0.9611 vs 0.5344)**

## Open for FM-010
17. **Mask ratio sensitivity:** 20%/40%/60%/80% — not studied. Current default 40% from FM-008C.
18. **SSL loss function:** MAE vs MSE vs MAE + spectral loss — not compared.
19. **Curriculum schedule:** How many epochs per stage? 30/30/40? 20/40/40?
20. **Does scale alone drive FM-010 gains?** The largest gap is now pretrained vs not (Chapman +0.4268). How much does data volume (5k→800k) amplify this?

## Architecture (FM-v2, Not FM-v1)
21. Would a lead-aware architecture (Transformer, cross-lead attention) enable lead-masking SSL benefits?
22. Should hd64 be revisited for FM-v2?
23. How should variable-length inputs (10s vs 30min) be handled in a production FM?

## Ground Truth
24. What is the "ground truth" R-peak convention — signed peak or QRS extremum?
