# Task Flow

## System Data Flow

```
  ┌──────┐  ┌──────┐  ┌───────┐  ┌───────┐  ┌──────┐  ┌────────┐
  │MITDB │  │LUDB  │  │QTDB   │  │PTBXL  │  │PTB   │  │Chapman │
  │.dat  │  │.dat  │  │.dat   │  │.dat   │  │.dat  │  │.mat    │
  │.atr  │  │.i..v6│  │.q1c   │  │.csv   │  │.hea  │  │.hea    │
  └──┬───┘  └──┬───┘  └──┬────┘  └──┬────┘  └──┬───┘  └──┬─────┘
     │         │         │         │         │         │
     ▼         ▼         ▼         ▼         ▼         ▼
  ┌─────────────────────────────────────────────────────────────┐
  │                    DATASET LOADERS                           │
  │  (MITDBLoader, LUDBLoader, QTDBLoader, PTBXLLoader, ...)    │
  │  Each normalizes to ECGRecord                                │
  └─────────────────────────┬───────────────────────────────────┘
                            │
                            ▼
  ┌─────────────────────────────────────────────────────────────┐
  │                    ECGRecord (unified)                       │
  │  • signal: (ch, T) float32                                  │
  │  • metadata.primary_lead: "MLII"                            │
  │  • r_peaks: {"MLII": [...], "V1": [...]}                    │
  │  • beat_annotations: {"MLII": BeatAnnotations(...)}          │
  │  • delineation: {"ii": Delineation(...)}                     │
  │  • rhythm_labels: ["AFIB"]                                   │
  │  • diagnosis: DiagnosisLabels(...)                           │
  │  • availability: RecordAvailability(...)                     │
  └─────────────────────────┬───────────────────────────────────┘
                            │
                            ▼
  ┌─────────────────────────────────────────────────────────────┐
  │                    ECGDataset                                 │
  │  • Multi-source collation (includes ALL records)             │
  │  • __getitem__ returns ECGRecord                              │
  │  • No filtering based on tasks                                │
  └─────────────────────────┬───────────────────────────────────┘
                            │
                            ▼
  ┌─────────────────────────────────────────────────────────────┐
  │              ECGEncoder (shared backbone)                    │
  │  latent_seq: (B, C', T')   — for per-sample tasks           │
  │  latent_pool: (B, C')      — for per-sequence tasks         │
  └─────────────────────────┬───────────────────────────────────┘
                            │
         ┌──────────────────┼──────────────────┐
         ▼                  ▼                  ▼
  ┌────────────┐    ┌──────────────┐    ┌──────────────┐
  │ RPeakHead  │    │ DelineationHead  │  BeatHead    │
  │ →(B,1,T)   │    │ →(B,9,T)         │  →(B,K_beat) │
  └─────┬──────┘    └───────┬──────────┘  └──────┬───────┘
        │                   │                    │
        ▼                   ▼                    ▼
  ┌─────────────────────────────────────────────────────────────┐
  │                    LOSSROUTER                                │
  │  For each (sample, task): check sample.availability          │
  │  → compute or mask                                           │
  │                                                              │
  │  Returns: {task_name: masked_mean_loss}                      │
  └─────────────────────────┬───────────────────────────────────┘
                            │
                            ▼
               total_loss = Σ task_weights[t] × losses[t]
                            │
                            ▼
                      backward + optimizer.step()
```

## Per-Sample Loss Routing — Worked Examples

### Example A: MITDB `x_234`

Active tasks: `[r_peak, beat_classification, rhythm_classification, delineation, diagnosis]`

RecordAvailability: `{has_r_peaks=T, has_beat_labels=T, has_rhythm_labels=T, has_delineation=F, has_diagnosis=F}`

```
r_peak:           ✓ mask=1  → contributes to batch avg
beat_class:       ✓ mask=1  → contributes
rhythm_class:     ✓ mask=1  → contributes
delineation:      ✗ mask=0  → masked out
diagnosis:        ✗ mask=0  → masked out
```

### Example B: PTB-XL `00001`

RecordAvailability: `{has_r_peaks=F, has_beat_labels=F, has_rhythm_labels=T, has_delineation=F, has_diagnosis=T}`

```
r_peak:           ✗ mask=0  → masked out
beat_class:       ✗ mask=0  → masked out
rhythm_class:     ✓ mask=1  → contributes
delineation:      ✗ mask=0  → masked out
diagnosis:        ✓ mask=1  → contributes
```

### Example C: LUDB `1`

RecordAvailability: `{has_r_peaks=T, has_beat_labels=F, has_rhythm_labels=T, has_delineation=T, has_diagnosis=T}`

```
r_peak:           ✓ mask=1  → contributes
beat_class:       ✗ mask=0  → masked out
rhythm_class:     ✓ mask=1  → contributes
delineation:      ✓ mask=1  → contributes
diagnosis:        ✓ mask=1  → contributes
```

### Example D: QTDB `sel30` (no .atr)

RecordAvailability: `{has_r_peaks=T, has_beat_labels=F, has_delineation=T, has_rhythm_labels=F, has_diagnosis=F}`

```
r_peak:           ✓ mask=1  → contributes (from .man file)
beat_class:       ✗ mask=0  → masked out (no .atr)
delineation:      ✓ mask=1  → contributes
rhythm_class:     ✗ mask=0  → masked out
diagnosis:        ✗ mask=0  → masked out
```

### Example E: Mixed Batch [MITDB, PTBXL, LUDB, QTDB_sel30]

Batch-level loss averaging:
```
                     MITDB   PTBXL   LUDB    QTDB    batch avg
r_peak:              ✓       ✗       ✓       ✓       (loss_r0 + loss_r2 + loss_r3) / 3
beat_class:          ✓       ✗       ✗       ✗       loss_b0 / 1
rhythm_class:        ✓       ✓       ✓       ✗       (loss_rh0 + loss_rh1 + loss_rh2) / 3
delineation:         ✗       ✗       ✓       ✓       (loss_d2 + loss_d3) / 2
diagnosis:           ✗       ✓       ✓       ✗       (loss_di1 + loss_di2) / 2
```

No dataset filter applied at construction. All 4 records in dataset. Routing is runtime-only.
