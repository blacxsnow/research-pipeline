# MITDB Data Reconnaissance Report

## 1 Record Structure

Six representative records examined:

| Record | Files | Leads | FS | Duration | Comment |
|--------|-------|-------|----|----------|---------|
| 100 | .atr .dat .hea .xws | MLII, V5 | 360 Hz | 30.1 min (650,000) | Normal sinus |
| 101 | .atr .dat .hea .xws | MLII, V1 | 360 Hz | 30.1 min | Normal sinus |
| 105 | .atr .dat .hea .xws | MLII, V1 | 360 Hz | 30.1 min | High noise |
| 108 | .atr .at_ .dat .hea .xws | MLII, V1 | 360 Hz | 30.1 min | +.at_ file (unused) |
| 200 | .atr .dat .hea .xws | MLII, V1 | 360 Hz | 30.1 min | 148 rhythm changes |
| 207 | .atr .dat .hea .xws | MLII, V1 | 360 Hz | 30.1 min | VF, IVR, SVTA |

All 48 records: 2 leads, 360 Hz, 650,000 samples, 30 min exactly.

## 2 Annotation Structure

- `.atr` files contain **mixed** annotations: beat labels, rhythm changes (+), quality markers (~), artifacts (|), comments ("), VF boundaries (\[, \]).
- Beat labels and non-beat markers share the same annotation stream.
- Rhythm changes use symbol `+` with the rhythm string stored in `aux_note`.
- `aux_note` is empty for beat labels — only rhythm-change annotations have content.
- Some records have only 1 rhythm change (e.g., 100, 105, 108); others have many (200 has 148).
- `+` annotations always appear at beat-sample positions (no separate timeline).

## 3 Beat-Label Inventory

| Symbol | Count | Is Beat | AHA7 Map | Meaning |
|--------|-------|---------|----------|---------|
| N | 75,052 | YES | N | Normal beat |
| / | 7,028 | YES | O | Paced beat (alt) |
| L | 8,075 | YES | N | Left bundle branch block |
| R | 7,259 | YES | N | Right bundle branch block |
| V | 7,130 | YES | V | Premature ventricular contraction |
| ! | 472 | YES | V | Ventricular flutter wave |
| F | 803 | YES | F | Fusion of V and normal |
| A | 2,546 | YES | P | Atrial premature beat |
| a | 150 | YES | P | Aberrated atrial premature |
| J | 83 | YES | P | Nodal premature |
| S | 2 | YES | P | Supraventricular premature |
| E | 106 | YES | E | Ventricular escape |
| e | 16 | YES | O | Atrial escape |
| j | 229 | YES | O | Nodal escape |
| P | 0 | YES | O | Paced beat (not seen in data) |
| f | 982 | YES | O | Fusion of paced and normal |
| Q | 33 | YES | Q | Unclassifiable |
| . | 0 | YES | N | Normal (alt, not seen) |
| ? | 0 | YES | Q | Unclassifiable (alt, not seen) |
| x | 193 | NO | — | Non-conducted P-wave |
| + | 1,291 | NO | — | Rhythm change |
| ~ | 616 | NO | — | Signal quality |
| \| | 132 | NO | — | Artifact |
| " | 437 | NO | — | Comment |
| [ | 6 | NO | — | VF start marker |
| ] | 6 | NO | — | VF end marker |

**Total beats: 109,966** | **Non-beats: 2,681** | **Grand total: 112,647**

### Mapping verification

AHA7 mappings verified against MIT16 symbol set — all 19 beat symbols map correctly.

**Edge cases found**:
- `!` (ventricular flutter wave) = 472 occurrences in record 207 — mapped to V (PVC class per AHA7 convention)
- `x` (non-conducted P-wave) = 193 occurrences — NOT a QRS, excluded from beat labels
- `[` / `]` (VF markers) = 6 each — excluded from beat labels

## 4 Rhythm Inventory

| Raw | Count | In Ontology? | Mapped | Records | Meaning |
|-----|-------|-------------|--------|---------|---------|
| (N | 530 | YES | N | 42/48 | Normal sinus rhythm |
| (AFIB | 107 | YES | AF | 8 records | Atrial fibrillation |
| (AFL | 45 | YES | AFL | 3 records | Atrial flutter |
| (VT | 61 | YES | VT | 13 records | Ventricular tachycardia |
| (SVTA | 26 | YES | SVT | 7 records | SVT |
| (B | 221 | YES | B | 12 records | Bigeminy |
| (T | 83 | YES | T | 12 records | Trigeminy |
| (P | 60 | YES | P | 4 records | Paced rhythm |
| (BII | 5 | YES | BII | 1 record | 2° heart block |
| (AB | 3 | **MISSING** | — | 1 record (222) | Aberrated conduction |
| (IVR | 4 | **MISSING** | — | 2 records | Idioventricular rhythm |
| (NOD | 36 | **MISSING** | — | 3 records | Nodal rhythm |
| (PREX | 103 | **MISSING** | — | 1 record (230) | Pre-excitation/WPW |
| (SBR | 1 | **MISSING** | — | 1 record (232) | Sinus bradycardia |
| (VFL | 6 | **MISSING** | — | 1 record (207) | Ventricular flutter |
| MISSB | 428 | N/A | — | 2 records (219, 231) | Missing beat marker (not a rhythm) |
| PSE | 3 | N/A | — | 1 record (219) | Pseudospike (not a rhythm) |
| TS | 6 | N/A | — | 3 records | Trigeminy (short form — redundant with (T) |

### Rhythm ontology gaps

**6 rhythms** present in MITDB data but missing from `MITDB_RHYTHM` ontology:

| Rhythms | Found in | Suggestion |
|---------|----------|-----------|
| (AB (Aberrated) | 222 | Add to ontology — distinct clinical finding |
| (IVR (Idioventricular) | 124, 207 | Add to ontology — distinct rhythm |
| (NOD (Nodal) | 124, 201, 222 | Add to ontology — distinct rhythm |
| (PREX (Pre-excitation) | 230 | Add to ontology — distinct rhythm |
| (SBR (Sinus Brady) | 232 | Add to ontology — distinct rhythm |
| (VFL (Vent Flutter) | 207 | Add to ontology — distinct rhythm |

MISSB/PSE/TS are not rhythms — correctly excluded.

## 5 Lead Inventory

**MLII is NOT always present.** Two exceptions:
- **Record 102**: [`V5`, `V2`] — no MLII at all
- **Record 104**: [`V5`, `V2`] — no MLII at all

**MLII is not always first.** One exception:
- **Record 114**: [`V5`, `MLII`] — MLII is second lead

Second lead varies: V1 (most common), V2, V4, V5.

**Implication**: Do not hardcode `lead_names[0]` as the primary lead. Use `primary_lead` from SignalMetadata explicitly.

## 6 Annotation Consistency Audit

| Property | Finding |
|----------|---------|
| Beat ↔ R-peak identity | **beat labels ARE R-peaks** — same sample indices, 1:1 |
| Duplicate positions | **Zero duplicates** across all 48 records |
| Beat count match (48/48) | All records match reference counts ±1 |
| Min beat spacing | 52 samples (144 ms, record 207 during VF) |
| Max beat spacing | 925 samples (2569 ms, record 207) |

**Conclusion**: No consistency issues. Beat counts directly translate to R-peak counts.

## 7 Architecture Compatibility Assessment

| ECGRecord field | Can MITDB populate? | Method |
|-----------------|-------------------|--------|
| signal | ✓ | `wfdb.rdsamp().T` → (leads, time) |
| sampling_rate | ✓ | `info['fs']` |
| metadata.lead_names | ✓ | `info['sig_name']` |
| metadata.signal_length | ✓ | `sig.shape[0]` |
| metadata.duration_seconds | ✓ | `signal_length / fs` |
| metadata.source_fs | ✓ | `info['fs']` |
| metadata.primary_lead | ✓ | `'MLII'` if present, else `lead_names[0]` |
| dataset_name | ✓ | `"mitdb"` |
| record_id | ✓ | WFDB record name |
| availability | ✓ | All True for r_peak, beat_label, rhythm_label |
| r_peaks | ✓ | Beat sample indices, per-lead dict |
| beat_annotations | ✓ | AHA7 labels via MIT16→AHA7 mapping |
| rhythm_labels | ✓ | Mapped from aux_note (ontology gaps logged) |
| delineation | N/A | Not annotated |
| diagnosis | N/A | Not annotated |

**Verdict: EXACT FIT.** No changes to existing data model required.

## 8 Recommended Loader Strategy

1. **Primary lead**: Use `'MLII'` if present in lead_names, fall back to `lead_names[0]`.
2. **R-peaks**: Extract beat sample indices from `.atr`, filter to `BEAT_SYMBOLS` set, store per-lead (same indices shared).
3. **Beat annotations**: Map MIT16 symbols to AHA7 classes via `MIT16_TO_AHA7` dict, create `BeatAnnotations(peaks, labels, schema="AHA7")`.
4. **Non-beat filtering**: Exclude `x`, `+`, `~`, `|`, `"`, `[`, `]` from beat labels.
5. **Rhythm extraction**: Parse `aux_note` on `+` annotations, strip null bytes, map via `MITDB_RHYTHM_MAP`, skip MISSB/PSE/TS, log warnings for unmapped rhythms.
6. **Multi-segment records**: 102 has a `102-0.atr` segment with identical annotations — skip `-0` variants, use main `.atr`.
7. **Edge cases**:
   - 207: VF markers (`!`, `[`, `]`) — `!` maps to AHA7 V, `[`/`]` excluded
   - 108: `x` annotations (excluded), no special handling needed
   - 200: 148 rhythm changes → many rhythm annotations
   - 102/104: no MLII lead → primary_lead=`lead_names[0]`
   - 114: MLII is second lead → primary_lead still resolved correctly
8. **Ontology gap**: Log warnings for (AB, (IVR, (NOD, (PREX, (SBR, (VFL.

All findings validate the loader implementation that was produced — no design changes needed.
