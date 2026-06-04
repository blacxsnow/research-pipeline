# AUDIT-DEL-001: Delineation Cross-Dataset Validation

## Objective

Validate that the `Delineation` dataclass abstraction works identically for LUDB and QTDB without modification.

## Field Comparison

| Field | LUDB | QTDB | Notes |
|-------|------|------|-------|
| p_onset | ✓ | ✓* | QTDB: -1 when not annotated by expert |
| p_peak | ✓ | ✓* | QTDB: -1 when not annotated by expert |
| p_offset | ✓ | ✓* | QTDB: -1 when not annotated by expert |
| qrs_onset | ✓ | ✓ | Both datasets provide QRS onset |
| r_peak | ✓ | ✓ | Both datasets provide R-peak position |
| qrs_offset | ✓ | ✓ | Both datasets provide QRS offset |
| t_onset | ✓ | ✗ | QTDB: ALWAYS -1 (sentinel) — not annotated |
| t_peak | ✓ | ✓ | Both datasets provide T-peak position |
| t_offset | ✓ | ✓ | Both datasets provide T-offset |

**Legend**: ✓ = always available, ✓* = sometimes available, ✗ = never available

## Normalization Strategy

Both datasets store delineation positions as **sample indices** (int64):
- LUDB: 500 Hz, positions in [0, 5000)
- QTDB: 250 Hz, positions in [0, 225000)

No normalization applied — raw sample indices stored in `Delineation` fields.

Conversion to time: `t_seconds = sample_index / sampling_rate`

## Missing Information

### LUDB Missing Information
- **Beat 0 P wave**: First beat has no preceding P wave → `p_onset = p_peak = p_offset = -1`
- **Source**: Per-lead binary annotations via WFDB `.i`, `.ii`, etc.

### QTDB Missing Information
- **T onset**: NEVER available → `t_onset = -1` for all beats
- **P waves (Expert 2)**: Expert 2 rarely annotates P waves → `p_onset = p_peak = p_offset = -1`
- **U waves**: Present in some records but NOT in `Delineation` dataclass → ignored
- **Source**: Per-record annotations via WFDB `.q1c` (Expert 1) or `.q2c` (Expert 2)

## Dataset-Specific Quirks

### LUDB
1. **WFDB block ordering**: Blocks of 9 = (QRS, T, NEXT_BEAT_P), NOT temporally ordered
2. **Per-lead independence**: All 12 leads have identical annotation counts but positions vary (SD ≈ 5.7 samples for R-peak)
3. **Beat 0**: P wave from block N-1 doesn't exist → sentinel -1
4. **Extra 3 annotations**: Each record ends with QRS onset/peak/offset of a partial beat

### QTDB
1. **Variable block size**: 5, 7, 8, or 10 annotations per beat depending on P/U wave presence
2. **T onset missing**: Annotators only marked T peak and T offset
3. **U waves**: Some records have U-wave annotations (`u` symbol) — not in dataclass
4. **Expert disagreement**: Expert 1 annotates P waves; Expert 2 usually doesn't
5. **Partial records**: 23 records (sel30–sel52) lack `.atr` files → `has_beat_labels=False`
6. **Sampling rate**: 250 Hz (vs LUDB 500 Hz) — affects time conversion

## Information Loss

### LUDB → Delineation
- **No information loss**: All 9 fields populated (except beat 0 P wave)
- **Beat count**: 5–8 complete beats per lead (10-second recording)

### QTDB → Delineation
- **T onset lost**: Always sentinel -1. Could be estimated from T peak and QRS offset but NOT done (raw annotation preserved)
- **U waves lost**: Not in dataclass. Could be added as optional field but NOT done (architecture freeze pending)
- **Expert 2 P waves lost**: Expert 2 rarely annotates P waves → many beats have sentinel -1 for P fields
- **Beat count**: 5–30 beats per record (15-minute recording)

## Architecture Stability Assessment

### Delineation Dataclass: VALIDATED ✓

The `Delineation` dataclass works for both LUDB and QTDB:

```python
Delineation(
    p_onset: np.ndarray,     # LUDB: always available; QTDB: sometimes -1
    p_peak: np.ndarray,      # LUDB: always available; QTDB: sometimes -1
    p_offset: np.ndarray,    # LUDB: always available; QTDB: sometimes -1
    qrs_onset: np.ndarray,   # Both: always available
    r_peak: np.ndarray,      # Both: always available
    qrs_offset: np.ndarray,  # Both: always available
    t_onset: np.ndarray,     # LUDB: always available; QTDB: ALWAYS -1
    t_peak: np.ndarray,      # Both: always available
    t_offset: np.ndarray,    # Both: always available
)
```

### Sentinel Convention: VALIDATED ✓

- `-1` = field not available (not "missing" or "error")
- All 9 fields are `np.ndarray` of same length (one entry per beat)
- Monotonicity: valid positions are always sorted ascending

### No Architecture Changes Required ✓

The `Delineation` dataclass was NOT modified for QTDB. The abstraction handles:
- LUDB: 12 leads, 9 fields, all populated (except beat 0 P)
- QTDB: 2 leads, 9 fields, T onset always -1, P sometimes -1

## Recommendations

1. **T onset estimation**: Optional post-processing step (not in dataclass)
   - Method: `t_onset = qrs_offset + (t_peak - qrs_offset) * 0.3`
   - Only for datasets where T onset is missing (QTDB)

2. **U wave support**: Optional extension to `Delineation` (not now)
   - Add `u_peak`, `u_offset` fields if needed for specific datasets
   - Would require architecture decision

3. **Expert aggregation**: For QTDB, choose Expert 1 (more complete)
   - Expert 1 annotates P waves; Expert 2 usually doesn't
   - Expert 1 has more annotations overall

## Conclusion

**Delineation abstraction is dataset-agnostic.** Both LUDB and QTDB plug in cleanly without modification. The sentinel convention (`-1` for missing fields) handles all cases.

Architecture is stable for delineation tasks.
