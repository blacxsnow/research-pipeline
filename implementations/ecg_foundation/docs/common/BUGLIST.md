# Buglist: Planner-Suggested Fixes

Generated 2026-06-01 from planner analysis. Each bug verified against actual code.

---

## TIER 0 — BLOCKERS

| # | File | Issue | Status |
|---|------|-------|--------|
| 0.1 | `scripts/train_rpeak.py:124` | Missing `DataLoader` import | **FIXED** — added `from torch.utils.data import DataLoader` |
| 0.2 | `scripts/benchmark_all.py:127-135` | Val metrics use only last batch | **FIXED** — moved `all_p.append`/`all_t.append` inside for loop |
| 0.3 | `scripts/benchmark_all.py:145` | No `makedirs` for `CKPT_DIR` | **FIXED** — added `os.makedirs(CKPT_DIR, exist_ok=True)` |
| 0.3b | `scripts/retrain_ludb_only.py:14` | No `makedirs` for `CKPT_DIR` | **FIXED** — added `os.makedirs` for both dirs |

---

## TIER 1 — TRAINING CORRECTNESS

| # | File | Issue | Status |
|---|------|-------|--------|
| 1.1 | `src/training/rpeak_training.py:123-126` | Time-shift aug doesn't shift targets | **FIXED** — added `target = np.roll(target, shift)` |
| 1.2 | `src/data/datasets/ludb_loader.py:294-296` | Dead code after return | **FIXED** — removed unreachable code |
| 1.3 | `src/models/rpeak_detector.py:34-49` | Duplicate `RPeakHead` class | **FIXED** — removed first definition (kept second, identical) |

---

## TIER 2 — ARCHITECTURE INTEGRITY (placeholder/stub code)

| # | File | Issue | Status |
|---|------|-------|--------|
| 2.1 | `src/training/loss_router.py` | `_raw_loss` returns 0.0 | OPEN — placeholder for MS-1+ |
| 2.2 | `src/evaluation/evaluation_registry.py` | All evaluators are strings | OPEN — MS-1+ |
| 2.3 | `src/training/task_registry.py:14` | 4/5 head types don't exist | OPEN — MS-1+ |
| 2.4 | `src/models/encoder_registry.py` | Not integrated with `rpeak_detector.py` | OPEN — MS-1+ |
| 2.5 | `scripts/benchmark_all.py:65-73` | No patient-level split | OPEN — legacy script |

---

## TIER 3 — LUDB RESIDUAL ANALYSIS

| # | Issue | Status |
|---|-------|--------|
| 3.1 | LUDB F1=0.856 vs others >0.99 | OPEN — active investigation |
| 3.2 | Per-record LUDB metrics not aggregated | OPEN |
| 3.3 | Multi-lead not utilized | OPEN — MS-11 pending approval |

---

## TIER 4 — CODE QUALITY & CLEANUP

| # | File | Issue | Status |
|---|------|-------|--------|
| 4.1 | `src/data/datasets/__init__.py` | Only exports MITDB | OPEN |
| 4.2 | `src/training/rpeak_training.py:89` | Negative sampling 1:2 ratio hardcoded | OPEN |
| 4.3 | `target_generator.py` vs `rpeak_training.py` | Duplicate default values | OPEN |
| 4.4 | `training_results.json` | Failed run logged | OPEN |

---

## TIER 5 — MISSING FEATURES (MS-11+)

| # | Feature | Status |
|---|---------|--------|
| 5.1 | Multi-lead R-peak model | DESIGNED, NOT APPROVED |
| 5.2 | Beat classification head | No implementation |
| 5.3 | Delineation head | No implementation |
| 5.4 | Rhythm/Diagnosis heads | No implementation |
| 5.5 | Cross-dataset training | Single-dataset only |
| 5.6 | CLI argument parsing | All hyperparameters hardcoded |
| 5.7 | CPSC2020 dataset loader | Data exists, no loader |

---

## Summary

**Fixed:** 7 bugs (0.1, 0.2, 0.3, 0.3b, 1.1, 1.2, 1.3)
**Open:** 17 items (TIER 2-5, all future scope or investigation items)

None of the fixes affect existing trained checkpoints.
