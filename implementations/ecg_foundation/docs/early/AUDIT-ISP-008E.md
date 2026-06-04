# AUDIT-ISP-008E: Frozen Encoder Audit

**Date**: 2026-06-02  
**Objective**: Determine whether ISP's pretrained encoder learns generalizable ECG representations (frozen encoder helps) or merely provides a better initialization point (improvement only after full fine-tuning).

## Methodology

1. Train ISP-only model (hd32_nb4, official split)
2. Freeze encoder weights (`--freeze-encoder`)
3. Train **head only** (297 trainable parameters) on LUDB and QTDB separately
4. Compare against: scratch (random init), full fine-tune (ISP→target)

| Condition | Trainable Params | Encoder | Head |
|:----------|:----------------:|:-------:|:----:|
| Scratch (random init) | 166,889 | Random → trained | Random → trained |
| Full fine-tune (ISP→target) | 166,889 | ISP → trained | Random → trained |
| **Frozen encoder** | **297** | **ISP → frozen** | **Random → trained** |

## Results

| Condition | LUDB | QTDB |
|:----------|:----:|:----:|
| Scratch (random init) | **45.08 ms** | **50.15 ms** |
| Full fine-tune (ISP→target) | 54.69 ms (+21.3%) | 59.00 ms (+17.6%) |
| **Frozen encoder** | **141.23 ms (+213%)** | **388.98 ms (+676%)** |

## Interpretation

### If frozen encoder helped → ISP learned generalizable ECG representations

Result: ❌ **Frozen ISP encoder is worse than random initialization**.

- LUDB: 141.23 ms vs 45.08 ms (3.1× worse)
- QTDB: 388.98 ms vs 50.15 ms (7.8× worse)

The frozen encoder produces probability maps that are entirely misaligned with LUDB/QTDB landmarks. The head (297 params, ~3 conv layers) cannot adjust the encoder's feature space.

### If full fine-tune helped more than scratch → ISP provides better initialization

Result: ❌ **Full fine-tune is worse than scratch**.

- ISP→LUDB: 54.69 ms vs 45.08 ms scratch (+21.3%)
- ISP→QTDB: 59.00 ms vs 50.15 ms scratch (+17.6%)

The ISP encoder's feature space is actively harmful — it requires more data/epochs to overwrite than training from random initialization.

### Root Cause

The frozen encoder failure is explained by ISP's label convention mismatch:

- ISP encoder learns to detect **abs-based R-peaks** (argmax of absolute signal)
- LUDB/QTDB labels use **signed R-peaks** (argmax of signal)
- The encoder's QRS detection filters are tuned for max-abs, which selects S-wave troughs in 46.5% of mixed R+S QRS complexes
- A frozen encoder cannot adapt its QRS detection to signed convention
- The head alone lacks capacity to remap the encoder's feature space

At 1000 Hz, ISP's temporal feature extraction also overfits to high-resolution patterns. When applied to 250 Hz (QTDB) signals, the encoder's filters span different temporal scales than optimal for the target.

## Verdict

**ISP does not learn generalizable ECG representations**. The features are specific to ISP's annotation convention (abs R-peaks) and sampling rate (1000 Hz). Neither frozen transfer nor full fine-tuning outperforms training from scratch on LUDB or QTDB.

ISP training should be treated as domain-specific — useful only for ISP evaluation benchmarks, not as a source of reusable ECG features.
