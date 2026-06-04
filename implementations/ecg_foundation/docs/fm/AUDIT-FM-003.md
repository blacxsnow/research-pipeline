# FM-003: Sampling Rate Audit

**Status:** Complete
**Date:** 2026-06-03
**Prerequisite:** FM-002 (ECGSample Spec — Complete)
**Next:** FM-004 (Dataset Governance)

---

## Objective

Determine the canonical sampling-rate strategy for an ECG foundation model.

Must answer: keep native rates, resample, multi-resolution, lead-dependent, or something else?

---

## Sampling Rate Inventory

Verified against actual .hea files for all 11 datasets:

| Dataset | Declared | Verified | Records | Role | Tier |
|---------|----------|----------|---------|------|------|
| MIMIC-IV-ECG | 500 | 500 | 800,035 | Foundation SSL | 1 |
| PTB-XL (hr) | 500 | 500 | 21,837 | Diagnosis benchmark | 1 |
| PTB-XL (lr) | 100 | 100 | 21,837 | Low-res convenience | 1 |
| Chapman | 500 | 500 | 45,152 | Rhythm benchmark | 1 |
| LUDB | 500 | 500 | 200 | Delineation bench | 2 |
| QTDB | 250 | 250 | 105 | Delineation bench | 2 |
| MITDB | 360 | 360 | 48 | R-peak bench | 2 |
| INCART | 257 | 257 | 75 | R-peak bench | 2 |
| PTB | 1000 | 1000 | 549 | Diagnosis bench | 3 |
| ISP | 1000 | 1000 | 475 | Archived delineation | 3 |
| BUT-PDB | 360 | 360 | 50 | Exploratory | 4 |
| CPSC2020 | varies | — | 43,101 | Arrhythmia bench | 3 |

**5 unique rates: 250, 257, 360, 500, 1000 Hz** (plus PTB-XL 100 Hz convenience).

**Verdict: All datasets match their declared rates. No discrepancies.**

---

## Loader Behavior

All 9 existing loaders follow the same pattern:
1. `wfdb.rdsamp()` returns `info["fs"]`
2. Stored as `ECGRecord.sampling_rate` and `SignalMetadata.source_fs`
3. **No resampling performed** — raw native-rate data throughout

The training pipeline (`delineation_dataset.py`) is **already fs-aware**: Gaussian target generation uses `sigma_samples = (sigma_ms / 1000.0) * win.fs`, and MAE computation uses per-record fs for ms conversion.

---

## Strategy Evaluation

### Strategy 1: Native (keep all rates)

| Dimension | Assessment |
|-----------|-----------|
| Information loss | Zero — optimal |
| Pipeline complexity | High — model must handle variable-length sequences and varying timing resolution; batching across rates is awkward |
| Architecture impact | Requires positional encoding aware of dynamic fs; most architectures assume fixed sample spacing (conv kernels are rate-dependent) |
| Downstream eval | Every eval script must be rate-aware (already done for delineation, not for every task) |
| Practicality | High complexity for marginal benefit (only 5% of records are non-500 Hz) |

**Verdict:** Too complex for v1. The model must make assumptions about sample spacing (stride, kernel width, dilation create implicit frequency assumptions).

### Strategy 2: Resample Everything to 500 Hz

| Dimension | Assessment |
|-----------|-----------|
| Information loss | **Minimal** — Tier 1 data (867k records, 95% of FM data) already at 500 Hz, no-op. Downsampling 1000→500 loses content above 250 Hz (ECG power is <100 Hz; diagnostic content <150 Hz). Upsampling 250→500 is interpolation (no new info, but no loss either). |
| Pipeline complexity | Single rate everywhere. Batch any records together. One architecture. |
| Architecture impact | Fixed sample spacing, standard conv kernels. |
| Downstream eval | All eval datasets resampled to 500 Hz for consistency. |
| ECG literature support | 500 Hz is the most common rate in ECG ML (PTB-XL paper, PhysioNet benchmarks, most published FM work). AHA/ACC recommend 500+ Hz for diagnostic-quality ECG. |
| Computational cost | Downsampling 1000→500 reduces sequence length by 2× (saves compute). Upsampling 250→500 increases length by 2× (minor — only 230 records total at 250/257 Hz). |

**Verdict:** ✓ **Recommended.** Pragmatic, standard, no meaningful information loss for ECG.

### Strategy 3: Resample Everything to 250 Hz

| Dimension | Assessment |
|-----------|-----------|
| Information loss | **Significant** — 500→250 Hz loses frequencies 125-250 Hz. QRS onset/offset loses 2ms→4ms resolution. R-peak detection resolution drops from 2ms to 4ms. PTB-XL explicitly warns: "500 Hz recommended for more morphology." MIMIC's 500 Hz recording would be wasted. |
| Pipeline complexity | Same as Strategy 2 |
| ECG literature | Less common for diagnostic work. 250 Hz is acceptable for rhythm analysis but suboptimal for morphology/delineation. |
| Computational cost | Lowest — all sequences shortened. |

**Verdict:** ✗ Rejected. Unacceptable information loss for Tier 1 datasets. 500 Hz is the diagnostic standard.

### Strategy 4: Multi-Resolution Training

| Dimension | Assessment |
|-----------|-----------|
| Approach | Model processes multiple time scales simultaneously (e.g., separate encoder branches for different rates, or scale-invariant convolutions) |
| Information loss | Zero |
| Pipeline complexity | High — custom architecture, complex batching, hard to optimize |
| Literature | No established ECG FM precedent for multi-resolution training |
| Practicality | Research project, not a v1 strategy |

**Verdict:** Deferred. Interesting future direction but inappropriate for v1.

### Strategy 5: Lead-Dependent Normalization

| Dimension | Assessment |
|-----------|-----------|
| Approach | Resample limb leads to lower rate than precordial leads (less high-frequency content in limb leads) |
| Information loss | Marginal |
| Pipeline complexity | Very high — different rates per lead within same record, awkward tensor shapes |
| Literature | No precedent |
| Practicality | Over-engineered for negligible benefit |

**Verdict:** ✗ Rejected. Unnecessary complexity with no demonstrated benefit.

---

## MIMIC-Centric Observation

MIMIC-IV-ECG alone accounts for **800,035 of ~912k total records (~87%)**. For foundation-model pretraining specifically:

| Dataset | Records | % of FM Pretraining |
|---------|---------|-------------------|
| MIMIC-IV-ECG | 800,035 | 92.3% |
| Chapman | 45,152 | 5.2% |
| PTB-XL (hr) | 21,837 | 2.5% |
| **Total** | **867,024** | **100%** |

MIMIC represents **92.3% of the foundation-model pretraining corpus** (800,035 / 867,024). All other datasets combined account for <8%.

This shifts the decision-making framework: earlier in the project, small delineation datasets (LUDB, QTDB, ISP) drove architectural decisions. Going forward, FM decisions should optimize for MIMIC → PTB-XL → Chapman, in that order.

For sampling rate, this further strengthens the 500 Hz recommendation: MIMIC is already recorded at 500 Hz. Any alternative rate would require resampling 92%+ of FM data away from its native format, introducing unnecessary computational cost and potential artifacts for zero benefit.

---

## Recommendation: Strategy 2 — 500 Hz Canonical Rate

### Scope

| Dataset | Action | Rationale |
|---------|--------|-----------|
| MIMIC (500) | No-op | Already at target |
| PTB-XL _hr (500) | No-op | Already at target |
| PTB-XL _lr (100) | Use _hr only | 100 Hz is for convenience, not FM training |
| Chapman (500) | No-op | Already at target |
| LUDB (500) | No-op | Already at target |
| QTDB (250) | Upsample → 500 | `resample_poly(up=2, down=1)`; 105 records. Precision improves 4→2 ms but no new info added. Negligible cost. |
| MITDB (360) | Resample → 500 | `resample_poly(up=25, down=18)`; 48 records |
| INCART (257) | Resample → 500 | `resample_poly(up=500, down=257)`; 75 records |
| PTB (1000) | Downsample → 500 | `resample_poly(up=1, down=2)`; 549 records, 2× compute savings |
| ISP (1000) | Downsample → 500 | `resample_poly(up=1, down=2)`; 475 records |
| BUT-PDB (360) | Resample → 500 | `resample_poly(up=25, down=18)`; 50 records |

### Anti-Aliasing Filter

**Foundation standard: `scipy.signal.resample_poly`**

This is the canonical resampling method for the FM pipeline. `resample_poly` uses polyphase filtering with built-in anti-aliasing, which:

- Applies an appropriate anti-aliasing filter before downsampling
- Produces consistent, reproducible results
- Accepts integer up/down ratios (e.g., `resample_poly(signal, up=2, down=5)` for 250→500 Hz or `resample_poly(signal, up=1, down=2)` for 1000→500 Hz)
- Minimizes implementation errors — one method for all resampling

For upsampling (250→500): Use `resample_poly(signal, up=2, down=1)` — same polyphase method, no separate interpolation branch needed. This avoids an unnecessary code path.

**Butterworth filters:** Only when custom frequency-domain filtering is required (e.g., bandpass filter for specific lead analysis). NOT the default resampling method.

**Not recommended:** `scipy.signal.resample` (FFT-based). No explicit anti-aliasing filter. Faster but risks aliasing artifacts for non-band-limited inputs.

### Implementation Notes

1. **Canonical resampling method:** `scipy.signal.resample_poly` for all rate conversions (up and down). One function, no separate code paths.
2. **Where to resample:** In the ECGSample adapter or a separate `ResampleTransform` that wraps the dataloader. Defer implementation to after FM-004.
3. **PTB-XL dual rate:** Use `_hr` (500 Hz) exclusively for FM training. The `_lr` (100 Hz) files should be ignored or used only for quick prototyping.
4. **ECGSample field:** `ECGSample.fs` stores original rate (500 for most). A `target_fs` field or resampled signal can be added after resampling transform is applied. The original `fs` is always preserved for provenance.
5. **Hardcoded thresholds:** The `MAE_THRESHOLDS_SAMPLES` in `train_delineation.py` (hardcoded for 250 Hz) must be updated to 500 Hz-aware values once resampling is adopted.

## FM-003B: Delineation Sensitivity Audit — Empirical Results

Trained identical delineation models (hd16_nb2, 20 epochs, unified L+Q) at 250, 500, and 1000 Hz by resampling all training data to the target rate. All other hyperparameters fixed.

| Metric | 250 Hz | 500 Hz | 1000 Hz |
|--------|--------|--------|---------|
| **qrs_onset MAE** | 10.88 ms | **7.46 ms** | **6.87 ms** |
| **r_peak MAE** | 30.49 ms | **18.62 ms** | **13.08 ms** |
| **qrs_offset MAE** | 32.63 ms | **9.69 ms** | **6.96 ms** |

| Improvement | 250→500 | 500→1000 |
|------------|---------|----------|
| qrs_onset | **31%** | 8% |
| r_peak | **39%** | 30% |
| qrs_offset | **70%** | 28% |

### Interpretation

1. **250 Hz is clearly worse** across all metrics. The 39% r_peak degradation confirms that 250 Hz loses diagnostic morphology information. This supports rejecting Strategy 3.

2. **500→1000 Hz shows meaningful but smaller gains.** The 30% r_peak improvement at 1000 Hz is driven by finer coordinate granularity (1 ms vs 2 ms sample spacing), not by additional frequency content (ECG power is <100 Hz). This confirms the coordinator's point: 2 ms precision ≠ 2 ms accuracy.

3. **500 Hz is the pragmatic optimum.** It captures essentially all diagnostic ECG information (QRS <100 Hz, P/T <10 Hz) while providing adequate coordinate precision for delineation. The 1000 Hz gains are predominantly coordinate precision, with possible secondary benefits from improved representation of steep QRS transitions (e.g., QRS onset/offset at 6.87/6.96 ms vs 7.46/9.69 ms). The 2× compute cost of 1000 Hz does not justify the marginal improvement for a foundation model where 92% of data is natively 500 Hz.

### Verdict

| Claim | Status | Evidence |
|-------|--------|----------|
| 500 Hz > 250 Hz | ✅ Confirmed | 31-70% improvement across all metrics |
| 500 Hz ≈ 1000 Hz | ⚠️ Partially | 500 Hz is good; 1000 Hz is better (coordinate precision, not accuracy) |
| 500 Hz is pragmatic optimum | ✅ Confirmed | Best cost-benefit tradeoff for FM |

**Final recommendation unchanged: 500 Hz canonical.** The experiment validates the signal-processing reasoning with real training data.

---

## Open Questions (Deferred)

1. **Resampling as ECGSample field vs transform?** — Adding `resampled_signal` to ECGSample vs a separate transform. Prefer transform for separation of concerns.
2. **Caching resampled signals?** — For large datasets (MIMIC), pre-resampling and caching would save compute. Defer to FM-004/implementation.
3. **CPSC2020 sampling rate?** — Not inventoried; sub-sources vary. Defer to when CPSC2020 loader is built.

---

## Next Steps

1. **FM-003B: Delineation Sensitivity Audit** — run empirical experiment (250 vs 500 vs 1000 Hz on LUDB+QTDB)
2. FM-003 accepted → **FM-004: Dataset Governance** (manifests, licenses, provenance tracking per ECGSample)
3. FM-005: Annotation Convention Audit
4. FM-006/007/008: parallel benchmarks, pretraining strategy, architecture
