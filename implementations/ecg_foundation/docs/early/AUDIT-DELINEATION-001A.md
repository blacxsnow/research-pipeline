# AUDIT-DELINEATION-001A: Dataset Structure & Annotation Inventory

**Status:** COMPLETE

## Summary

| Dataset | Records | With Delineation | Without | Landmarks Available |
|---------|---------|-----------------|---------|---------------------|
| QTDB | 105 | 105 | 0 | 7/9 |
| LUDB | 200 | 200 | 0 | 9/9 |
| MITDB | 48 | 0 | 48 | N/A (R-peak only) |
| INCART | 75 | 0 | 75 | N/A (R-peak only) |

## QTDB Details

- Expert 1 (`.q1c`): 105/105 records
- Expert 2 (`.q2c`): 11/105 records
- Records with `.q2c`: 11

### Per-Landmark Availability (Expert 1)

| Landmark | Records |
|----------|---------|
| p_onset | 97/105 |
| p_peak | 97/105 |
| p_offset | 0/105 |
| qrs_onset | 104/105 |
| r_peak | 104/105 |
| qrs_offset | 104/105 |
| t_onset | 0/105 |
| t_peak | 60/105 |
| t_offset | 60/105 |

## LUDB Details

### Per-Landmark Availability

| Landmark | Records |
|----------|---------|
| p_onset | 2112/200 |
| p_peak | 2112/200 |
| p_offset | 2112/200 |
| qrs_onset | 2396/200 |
| r_peak | 2400/200 |
| qrs_offset | 2396/200 |
| t_onset | 2397/200 |
| t_peak | 2397/200 |
| t_offset | 2397/200 |

### Per-Lead Landmark Coverage

| Lead | p_onset | p_peak | p_offset | qrs_onset | r_peak | qrs_offset | t_onset | t_peak | t_offset |
|------|---|---|---|---|---|---|---|---|---|
| avf | 176 | 176 | 176 | 199 | 200 | 199 | 200 | 200 | 200 |
| avl | 176 | 176 | 176 | 200 | 200 | 200 | 200 | 200 | 200 |
| avr | 176 | 176 | 176 | 199 | 200 | 199 | 200 | 200 | 200 |
| i | 176 | 176 | 176 | 200 | 200 | 200 | 200 | 200 | 200 |
| ii | 176 | 176 | 176 | 199 | 200 | 199 | 200 | 200 | 200 |
| iii | 176 | 176 | 176 | 199 | 200 | 199 | 200 | 200 | 200 |
| v1 | 176 | 176 | 176 | 200 | 200 | 200 | 198 | 198 | 198 |
| v2 | 176 | 176 | 176 | 200 | 200 | 200 | 199 | 199 | 199 |
| v3 | 176 | 176 | 176 | 200 | 200 | 200 | 200 | 200 | 200 |
| v4 | 176 | 176 | 176 | 200 | 200 | 200 | 200 | 200 | 200 |
| v5 | 176 | 176 | 176 | 200 | 200 | 200 | 200 | 200 | 200 |
| v6 | 176 | 176 | 176 | 200 | 200 | 200 | 200 | 200 | 200 |

**Elapsed:** 7.3s