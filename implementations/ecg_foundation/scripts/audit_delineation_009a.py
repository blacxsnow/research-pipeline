"""AUDIT-DELINEATION-009A: Detection–Localization Decoupling.

For every landmark: Detection Rate, MAE(TP only), MAE(All).

Usage:
    python scripts/audit_delineation_009a.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train_delineation import (
    DEVICE, WINDOW_SIZE,
    load_ludb_records, load_qtdb_records, build_dataset, patient_split,
    _find_peaks,
)
from src.models.delineation_head import DelineationModel
from src.training.delineation_dataset import LANDMARKS

PROVENANCE = {
    "_provenance": {
        "audit": "AUDIT-DELINEATION-009A",
        "description": "Detection–Localization Decoupling for all landmarks",
        "author": "opencode",
        "date": "2026-06-02",
    }
}

SEARCH_RADIUS_MS = 60.0


def decouple_metrics(preds, targets, masks, fs_arr):
    """Compute Detection Rate, MAE(TP only), and MAE(All) per landmark."""
    n = len(preds)
    results = {}

    for lm_idx, lm_name in enumerate(LANDMARKS):
        all_errors_ms = []
        n_total = 0
        n_detected = 0
        tp_errors_ms = []

        for i in range(n):
            if not masks[i, lm_idx]:
                continue
            n_total += 1
            fs = int(fs_arr[i])
            tol_samp = int(SEARCH_RADIUS_MS / 1000.0 * fs)

            pred_peaks = _find_peaks(preds[i, lm_idx], threshold=0.3)
            target_peaks = _find_peaks(targets[i, lm_idx], threshold=0.3)

            if len(target_peaks) == 0:
                continue

            for tp in target_peaks:
                if len(pred_peaks) > 0:
                    dists = np.abs(pred_peaks - tp)
                    min_dist = np.min(dists)
                else:
                    min_dist = WINDOW_SIZE

                error_ms = min_dist / fs * 1000.0
                all_errors_ms.append(error_ms)

                if min_dist <= tol_samp:
                    n_detected += 1
                    tp_errors_ms.append(error_ms)

        det_rate = n_detected / n_total if n_total > 0 else 0.0
        mae_tp = float(np.mean(tp_errors_ms)) if tp_errors_ms else 0.0
        mae_all = float(np.mean(all_errors_ms)) if all_errors_ms else 0.0

        results[lm_name] = {
            "n_total": n_total,
            "n_detected": n_detected,
            "detection_rate_pct": round(det_rate * 100, 1),
            "mae_tp_only_ms": round(mae_tp, 2),
            "mae_all_beats_ms": round(mae_all, 2),
        }

    return results


def main():
    t_start = time.time()
    print("AUDIT-DELINEATION-009A: Detection–Localization Decoupling", flush=True)
    print("=" * 60, flush=True)

    for model_label, ckpt_path, ds_key, hd, nb in [
        ("Unified hd16_nb2", "checkpoints/delineation_unified_ii_hd16_nb2.pt", "hd16", 16, 2),
        ("Unified hd32_nb4", "checkpoints/delineation_unified_ii_hd32_nb4.pt", "hd32", 32, 4),
        ("Unified hd64_nb4", "checkpoints/delineation_unified_ii_hd64_nb4.pt", "hd64", 64, 4),
    ]:
        if not os.path.exists(ckpt_path):
            print(f"\n  Skipping {model_label}: checkpoint not found", flush=True)
            continue

        print(f"\n── {model_label} ──", flush=True)

        ludb_recs = load_ludb_records(lead_name="ii")
        qtdb_recs = load_qtdb_records()
        all_recs = ludb_recs + qtdb_recs
        _, _, test_recs = patient_split(all_recs, seed=42)

        test_ds = build_dataset(test_recs, WINDOW_SIZE, "ii", augment=False, random_offset=False)
        test_loader = torch.utils.data.DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

        model = DelineationModel(hidden_dim=hd, n_blocks=nb).to(DEVICE)
        model.load_state_dict(torch.load(ckpt_path, weights_only=True))
        model.eval()

        all_preds, all_targets, all_masks, all_fs = [], [], [], []
        with torch.no_grad():
            for sig, tar, mask, fs_vals in test_loader:
                pred = model(sig.to(DEVICE)).cpu().numpy()
                all_preds.append(pred)
                all_targets.append(tar.numpy())
                all_masks.append(mask.numpy())
                all_fs.append(fs_vals.numpy())

        preds = np.concatenate(all_preds)
        targets = np.concatenate(all_targets)
        masks = np.concatenate(all_masks)
        fs_arr = np.concatenate(all_fs)

        metrics = decouple_metrics(preds, targets, masks, fs_arr)

        print(f"  {'Landmark':12s}  {'Det%':>6s}  {'MAE(TP)':>8s}  {'MAE(All)':>10s}  {'n':>5s}", flush=True)
        sep = "─" * 47
        print(f"  {sep}", flush=True)
        for lm_name in LANDMARKS:
            m = metrics[lm_name]
            if m["n_total"] > 0:
                print(f"  {lm_name:12s}  {m['detection_rate_pct']:>5.1f}%  {m['mae_tp_only_ms']:>7.1f}ms  {m['mae_all_beats_ms']:>9.1f}ms  {m['n_total']:>5d}", flush=True)

        # Save per-model results
        out_path = f"results/audit_delineation_009a_{ds_key}.json"
        with open(out_path, "w") as f:
            json.dump({"model": model_label, "metrics": metrics, **PROVENANCE}, f, indent=2)

    print(f"\nTotal time: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
