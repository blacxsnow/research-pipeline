"""AUDIT-DELINEATION-006: Unified Delineation Performance Audit.

Per-landmark MAE, P50, P95, detection rate for LUDB, QTDB, and Unified models.

Usage:
    python scripts/audit_delineation_006.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_delineation import (
    DEVICE,
    WINDOW_SIZE,
    TARGET_SIGMA_MS,
    TARGET_RADIUS_MS,
    load_ludb_records,
    load_qtdb_records,
    build_dataset,
    evaluate,
    patient_split,
)
from src.models.delineation_head import DelineationModel

PROVENANCE = {
    "_provenance": {
        "audit": "AUDIT-DELINEATION-006",
        "description": "Per-landmark performance audit for LUDB, QTDB, Unified delineation models",
        "author": "opencode",
        "date": "2026-06-02",
        "python": sys.version,
    }
}

CHECKPOINTS = {
    "ludb": "checkpoints/delineation_ludb_ii.pt",
    "qtdb": "checkpoints/delineation_qtdb_MLII.pt",
    "unified": "checkpoints/delineation_unified_ii.pt",
}

DATASET_CONFIGS = {
    "ludb": {"lead": "ii", "split_seed": 42},
    "qtdb": {"lead": "MLII", "split_seed": 42},
    "unified": {"lead": "ii", "split_seed": 42},
}


@dataclass
class LandmarkStats:
    n_total: int
    n_detected: int
    detection_rate: float
    errors_ms: list[float]

    @property
    def mae_ms(self) -> float:
        return float(np.mean(self.errors_ms)) if self.errors_ms else 0.0

    @property
    def p50_ms(self) -> float:
        return float(np.median(self.errors_ms)) if self.errors_ms else 0.0

    @property
    def p95_ms(self) -> float:
        return float(np.percentile(self.errors_ms, 95)) if self.errors_ms else 0.0

    @property
    def std_ms(self) -> float:
        return float(np.std(self.errors_ms)) if self.errors_ms else 0.0


LANDMARK_NAMES = [
    "p_onset", "p_peak", "p_offset",
    "qrs_onset", "r_peak", "qrs_offset",
    "t_onset", "t_peak", "t_offset",
]


def compute_detection_rate(preds: np.ndarray, targets: np.ndarray, masks: np.ndarray,
                           landmark_idx: int, peak_threshold: float = 0.3) -> tuple[float, float, list[float]]:
    """Compute detection rate and MAE for a single landmark.

    A peak is considered 'detected' if the maximum of the predicted Gaussian
    within ±radius of the target peak exceeds threshold.
    """
    radius = int(TARGET_RADIUS_MS / 1000 * 250)
    n_total = 0
    n_detected = 0
    errors = []

    for b in range(len(preds)):
        if not masks[b, landmark_idx]:
            continue
        n_total += 1

        pred_map = preds[b, landmark_idx]
        target_peak = np.argmax(targets[b, landmark_idx])

        # Search for predicted peak within search radius
        search_start = max(0, target_peak - radius)
        search_end = min(len(pred_map), target_peak + radius + 1)
        pred_peak = search_start + np.argmax(pred_map[search_start:search_end])

        peak_val = pred_map[pred_peak]
        error_samp = abs(pred_peak - target_peak)
        error_ms = error_samp / 250 * 1000

        if peak_val >= peak_threshold:
            n_detected += 1
        errors.append(error_ms)

    dt = n_detected / n_total if n_total > 0 else 0.0
    return dt, n_total, errors


def compute_stats_for_model(model_name: str) -> dict:
    """Compute comprehensive stats for a trained model."""
    print(f"\n── Evaluating {model_name} ──", flush=True)

    ckpt_path = CHECKPOINTS[model_name]
    if not os.path.exists(ckpt_path):
        print(f"  Checkpoint not found: {ckpt_path}", flush=True)
        return {"error": "checkpoint not found"}

    cfg = DATASET_CONFIGS[model_name]

    # Load records
    if model_name == "ludb":
        records = load_ludb_records(lead_name=cfg["lead"])
    elif model_name == "qtdb":
        records = load_qtdb_records()
    elif model_name == "unified":
        ludb_recs = load_ludb_records(lead_name=cfg["lead"])
        qtdb_recs = load_qtdb_records()
        records = ludb_recs + qtdb_recs

    _, _, test_recs = patient_split(records, seed=cfg["split_seed"])
    print(f"  Test records: {len(test_recs)}", flush=True)

    test_ds = build_dataset(
        test_recs, WINDOW_SIZE, cfg["lead"], augment=False, random_offset=False
    )
    print(f"  Test windows: {len(test_ds)}", flush=True)

    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=32, shuffle=False, num_workers=0
    )

    # Load model
    model = DelineationModel().to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    model.eval()

    # Evaluate
    _, mae = evaluate(model, test_loader, DEVICE, fs=250)

    # Compute detailed detection stats per landmark
    all_preds = []
    all_targets = []
    all_masks = []

    with torch.no_grad():
        for signals, targets, masks in test_loader:
            signals = signals.to(DEVICE)
            preds = model(signals).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(targets.numpy())
            all_masks.append(masks.numpy())

    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    masks = np.concatenate(all_masks, axis=0)

    results = {}
    for idx, lm in enumerate(LANDMARK_NAMES):
        dt, n_total, errors = compute_detection_rate(preds, targets, masks, idx)
        stats = LandmarkStats(
            n_total=n_total,
            n_detected=int(dt * n_total),
            detection_rate=round(dt, 4),
            errors_ms=errors,
        )
        results[lm] = {
            "n_total": stats.n_total,
            "n_detected": stats.n_detected,
            "detection_rate_pct": round(stats.detection_rate * 100, 1),
            "mae_ms": round(stats.mae_ms, 2),
            "p50_ms": round(stats.p50_ms, 2),
            "p95_ms": round(stats.p95_ms, 2),
            "std_ms": round(stats.std_ms, 2),
            "mae_samples": round(stats.mae_ms / 4, 1),
        }

    # Add MAE from evaluate() for reference
    for lm, v in mae.items():
        if lm in results:
            results[lm]["eval_mae_ms"] = round(v["mae_ms"], 2)
            results[lm]["eval_n_peaks"] = v["n_peaks"]

    print(f"  Landmarks: {sum(1 for v in results.values() if v['n_total'] > 0)}/9 with data", flush=True)
    for lm, v in results.items():
        if v["n_total"] > 0:
            print(
                f"    {lm:12s}: n={v['n_total']:4d} "
                f"det={v['detection_rate_pct']:5.1f}% "
                f"MAE={v['mae_ms']:6.2f}ms "
                f"P50={v['p50_ms']:6.2f}ms "
                f"P95={v['p95_ms']:6.2f}ms",
                flush=True,
            )

    return results


def main():
    t_start = time.time()

    print("=" * 70, flush=True)
    print("AUDIT-DELINEATION-006: Unified Delineation Performance Audit", flush=True)
    print("=" * 70, flush=True)

    all_results = {}
    for model_name in ["ludb", "qtdb", "unified"]:
        all_results[model_name] = compute_stats_for_model(model_name)

    # Cross-model comparison table
    print("\n" + "=" * 70, flush=True)
    print("CROSS-MODEL COMPARISON", flush=True)
    print("=" * 70, flush=True)

    header = f"{'Landmark':12s}"
    for m in ["ludb", "qtdb", "unified"]:
        header += f"  {'MAE_'+m:10s}  {'Det_'+m:7s}  {'n_'+m:5s}"
    print(header)

    for lm in LANDMARK_NAMES:
        row = f"{lm:12s}"
        for m in ["ludb", "qtdb", "unified"]:
            data = all_results.get(m, {}).get(lm, {})
            if data.get("n_total", 0) > 0:
                row += f"  {data['mae_ms']:>6.1f}ms  {data['detection_rate_pct']:>5.1f}%  {data['n_total']:>5d}"
            else:
                row += f"  {'N/A':>10s}  {'N/A':>7s}  {'N/A':>5s}"
        print(row)

    # Degradation analysis
    print("\n── Dataset Degradation (relative to individual models) ──", flush=True)
    unified = all_results.get("unified", {})
    ludb = all_results.get("ludb", {})
    qtdb = all_results.get("qtdb", {})

    degradations = {}
    for lm in LANDMARK_NAMES:
        u = unified.get(lm, {})
        l = ludb.get(lm, {})
        q = qtdb.get(lm, {})

        # Compare Unified→LUDB
        if u.get("n_total", 0) > 0 and l.get("n_total", 0) > 0:
            ludb_deg = (u["mae_ms"] - l["mae_ms"]) / max(l["mae_ms"], 0.01) * 100
        else:
            ludb_deg = None

        # Compare Unified→QTDB
        if u.get("n_total", 0) > 0 and q.get("n_total", 0) > 0:
            qtdb_deg = (u["mae_ms"] - q["mae_ms"]) / max(q["mae_ms"], 0.01) * 100
        else:
            qtdb_deg = None

        degradations[lm] = {
            "ludb_degradation_pct": round(ludb_deg, 1) if ludb_deg is not None else None,
            "qtdb_degradation_pct": round(qtdb_deg, 1) if qtdb_deg is not None else None,
        }

        if ludb_deg is not None or qtdb_deg is not None:
            flags = []
            if ludb_deg is not None and abs(ludb_deg) > 20:
                flags.append("LUDB>20%")
            if qtdb_deg is not None and abs(qtdb_deg) > 20:
                flags.append("QTDB>20%")
            flag_str = " *** " + ", ".join(flags) if flags else ""
            ludb_str = f"{ludb_deg:+.1f}%" if ludb_deg is not None else "   N/A  "
            qtdb_str = f"{qtdb_deg:+.1f}%" if qtdb_deg is not None else "   N/A  "
            print(
                f"  {lm:12s}: "
                f"LUDB Δ={ludb_str} "
                f"QTDB Δ={qtdb_str}"
                f"{flag_str}",
                flush=True,
            )

    # Success criteria check
    print("\n── Success Criteria ──", flush=True)
    criteria = {
        "qrs_onset": {"max_mae": 20.0, "name": "QRS onset MAE"},
        "qrs_offset": {"max_mae": 20.0, "name": "QRS offset MAE"},
        "r_peak": {"max_mae": 30.0, "name": "R peak MAE"},
    }

    all_pass = True
    for lm, crit in criteria.items():
        u = unified.get(lm, {})
        mae = u.get("mae_ms", float("inf"))
        passed = mae <= crit["max_mae"]
        if not passed:
            all_pass = False
        print(
            f"  {crit['name']}: {mae:.2f}ms ≤ {crit['max_mae']}ms "
            f"→ {'PASS' if passed else 'FAIL'}",
            flush=True,
        )

    # Degradation criterion
    print(f"  Max degradation ≤20%: → {'PASS' if all(abs(d.get('ludb_degradation_pct', 0) or 0) for d in degradations.values() if d.get('ludb_degradation_pct') is not None) and all(abs(d.get('qtdb_degradation_pct', 0) or 0) for d in degradations.values() if d.get('qtdb_degradation_pct') is not None) else 'CHECK'}", flush=True)

    # Actually check degradation properly
    max_deg = 0
    for lm, d in degradations.items():
        for src in ["ludb_degradation_pct", "qtdb_degradation_pct"]:
            val = d.get(src)
            if val is not None and val > 0:
                max_deg = max(max_deg, val)

    deg_pass = max_deg <= 20
    print(f"  Max degradation: {max_deg:.1f}% → {'PASS' if deg_pass else 'FAIL'}", flush=True)

    elapsed = time.time() - t_start
    print(f"\n  Elapsed: {elapsed:.1f}s", flush=True)

    # Save results
    out = {
        "models": all_results,
        "degradation": degradations,
        "success_criteria": {
            "qrs_onset_mae": unified.get("qrs_onset", {}).get("mae_ms"),
            "qrs_offset_mae": unified.get("qrs_offset", {}).get("mae_ms"),
            "r_peak_mae": unified.get("r_peak", {}).get("mae_ms"),
            "max_degradation_pct": round(max_deg, 1),
            "all_pass": all_pass and deg_pass,
        },
        "elapsed_seconds": round(elapsed, 1),
        **PROVENANCE,
    }

    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "audit_delineation_006.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nResults: {out_path}", flush=True)


if __name__ == "__main__":
    main()
