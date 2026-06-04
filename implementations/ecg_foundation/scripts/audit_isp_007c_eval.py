#!/usr/bin/env python3
"""AUDIT-ISP-007C: Evaluate ISP models at 1000/500/250 Hz on LUDB and QTDB.

Usage:
    python scripts/audit_isp_007c_eval.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.delineation_head import DelineationModel
from src.training.delineation_dataset import DelineationDataset, LANDMARKS
from src.training.target_generator import DelineationTargetConfig

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TARGET_SIGMA_MS = 20.0
TARGET_RADIUS_MS = 60.0
WINDOW_SIZE = 256

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

CHECKPOINTS = {
    "ISP_1000": "checkpoints/delineation_isp_ii_hd32_nb4_isp_only.pt",
    "ISP_500": "checkpoints/delineation_isp_ii_hd32_nb4_r500hz_r500hz.pt",
    "ISP_250": "checkpoints/delineation_isp_ii_hd32_nb4_r250hz_r250hz.pt",
}


def _find_peaks(signal_1d, threshold=0.3):
    peaks = []
    for i in range(1, len(signal_1d) - 1):
        if signal_1d[i] > threshold and signal_1d[i] > signal_1d[i - 1] and signal_1d[i] > signal_1d[i + 1]:
            peaks.append(i)
    return np.array(peaks, dtype=np.int64)


def compute_mae_per_landmark(preds, targets, masks, fs=250):
    n_landmarks = 9
    n = len(preds)
    fs_arr = np.full(n, fs, dtype=np.int64) if isinstance(fs, (int, float)) else np.asarray(fs, dtype=np.int64)
    all_errors = {i: [] for i in range(n_landmarks)}
    for lm_idx in range(n_landmarks):
        pred_lm = preds[:, lm_idx, :]
        target_lm = targets[:, lm_idx, :]
        mask_lm = masks[:, lm_idx]
        for i in range(n):
            if not mask_lm[i]:
                continue
            pred_peaks = _find_peaks(pred_lm[i], threshold=0.3)
            target_peaks = _find_peaks(target_lm[i], threshold=0.3)
            if len(target_peaks) == 0:
                continue
            for tp in target_peaks:
                if len(pred_peaks) > 0:
                    dists = np.abs(pred_peaks - tp)
                    min_dist = np.min(dists)
                else:
                    min_dist = WINDOW_SIZE
                all_errors[lm_idx].append((min_dist, int(fs_arr[i])))
    result = {}
    for lm_idx in range(n_landmarks):
        errors = all_errors[lm_idx]
        if not errors:
            result[LANDMARKS[lm_idx]] = {"mae_samples": 0.0, "mae_ms": 0.0, "n_peaks": 0}
            continue
        samp_errors = np.array([e[0] for e in errors], dtype=np.float64)
        fs_vals = np.array([e[1] for e in errors], dtype=np.int64)
        ms_errors = samp_errors / fs_vals * 1000.0
        result[LANDMARKS[lm_idx]] = {
            "mae_samples": round(float(np.mean(samp_errors)), 2),
            "mae_ms": round(float(np.mean(ms_errors)), 2),
            "n_peaks": len(errors),
        }
    return result


def load_ludb_test_records():
    from src.data.datasets.ludb_loader import list_records, load_record
    records = list_records()
    loaded = []
    for rid in records:
        try:
            rec = load_record(rid)
            if rec.delineation is not None and rec.r_peaks is not None:
                rec.record_id = "ludb_" + rid
                loaded.append(rec)
        except Exception:
            pass
    return loaded


def load_qtdb_test_records():
    from src.data.datasets.qtdb_loader import list_records, load_record
    records = list_records()
    loaded = []
    for rid in records:
        try:
            rec = load_record(rid, expert=1)
            if rec.delineation is not None and rec.r_peaks is not None:
                loaded.append(rec)
        except Exception:
            pass
    return loaded


def patient_split(records, train_ratio=0.7, val_ratio=0.15, seed=42):
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(records))
    n = len(records)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_recs = [records[i] for i in indices[:n_train]]
    val_recs = [records[i] for i in indices[n_train:n_train + n_val]]
    test_recs = [records[i] for i in indices[n_train + n_val:]]
    return train_recs, val_recs, test_recs


def evaluate_model(model_path, test_loader, fs):
    model = DelineationModel(in_channels=1, hidden_dim=32, n_blocks=4, n_landmarks=9).to(DEVICE)
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location=DEVICE))
    model.eval()

    all_preds, all_targets, all_masks, all_fs = [], [], [], []

    with torch.no_grad():
        for signal, target, mask, batch_fs in test_loader:
            signal = signal.to(DEVICE)
            pred = model(signal)
            all_preds.append(pred.cpu().numpy())
            all_targets.append(target.numpy())
            all_masks.append(mask.numpy())
            all_fs.append(batch_fs.numpy())

    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    masks = np.concatenate(all_masks, axis=0)
    fs_arr = np.concatenate(all_fs, axis=0)

    mae = compute_mae_per_landmark(preds, targets, masks, fs=fs_arr)
    avg_mae = np.mean([v["mae_ms"] for v in mae.values() if v["n_peaks"] > 0]) if any(v["n_peaks"] > 0 for v in mae.values()) else float("inf")
    return avg_mae, mae


def main():
    print("=" * 70, flush=True)
    print("AUDIT-ISP-007C: Sampling Rate Transfer Evaluation", flush=True)
    print("=" * 70, flush=True)

    # Load LUDB and QTDB test sets
    print("\n── Loading LUDB test set ──", flush=True)
    ludb_recs = load_ludb_test_records()
    _, _, ludb_test = patient_split(ludb_recs, seed=42)
    config = DelineationTargetConfig(sigma_ms=TARGET_SIGMA_MS, kernel_radius_ms=TARGET_RADIUS_MS)
    ludb_ds = DelineationDataset(ludb_test, window_size=WINDOW_SIZE, lead_name="ii",
                                 target_config=config, augment=False, random_offset=False)
    ludb_loader = DataLoader(ludb_ds, batch_size=256, shuffle=False, num_workers=0)
    print(f"  {len(ludb_test)} records, {len(ludb_ds)} windows", flush=True)

    print("\n── Loading QTDB test set ──", flush=True)
    qtdb_recs = load_qtdb_test_records()
    _, _, qtdb_test = patient_split(qtdb_recs, seed=42)
    qtdb_ds = DelineationDataset(qtdb_test, window_size=WINDOW_SIZE, lead_name="MLII",
                                 target_config=config, augment=False, random_offset=False)
    qtdb_loader = DataLoader(qtdb_ds, batch_size=256, shuffle=False, num_workers=0)
    print(f"  {len(qtdb_test)} records, {len(qtdb_ds)} windows", flush=True)

    # Evaluate each ISP model
    results = {}
    for model_name, ckpt_path in CHECKPOINTS.items():
        if not os.path.exists(ckpt_path):
            print(f"\n  SKIP {model_name}: checkpoint not found ({ckpt_path})", flush=True)
            continue

        print(f"\n── Evaluating {model_name} ──", flush=True)

        # Parse training fs from model name
        train_fs = int(model_name.split("_")[1])

        print(f"  Train fs: {train_fs} Hz", flush=True)
        print(f"  Model: {ckpt_path}", flush=True)

        # Evaluate on LUDB
        ludb_mae_avg, ludb_mae = evaluate_model(ckpt_path, ludb_loader, fs=train_fs)
        print(f"  → LUDB: avg MAE = {ludb_mae_avg:.2f} ms", flush=True)
        for lm, v in ludb_mae.items():
            if v["n_peaks"] > 0:
                print(f"      {lm:12s}: {v['mae_ms']:6.2f}ms (n={v['n_peaks']})", flush=True)

        # Evaluate on QTDB
        qtdb_mae_avg, qtdb_mae = evaluate_model(ckpt_path, qtdb_loader, fs=train_fs)
        print(f"  → QTDB: avg MAE = {qtdb_mae_avg:.2f} ms", flush=True)
        for lm, v in qtdb_mae.items():
            if v["n_peaks"] > 0:
                print(f"      {lm:12s}: {v['mae_ms']:6.2f}ms (n={v['n_peaks']})", flush=True)

        results[model_name] = {
            "train_fs": train_fs,
            "checkpoint": ckpt_path,
            "ludb": {
                "avg_mae_ms": round(float(ludb_mae_avg), 2),
                "per_landmark": {k: v for k, v in ludb_mae.items() if v["n_peaks"] > 0},
            },
            "qtdb": {
                "avg_mae_ms": round(float(qtdb_mae_avg), 2),
                "per_landmark": {k: v for k, v in qtdb_mae.items() if v["n_peaks"] > 0},
            },
        }

    # Print transfer matrix
    print("\n" + "=" * 70, flush=True)
    print("TRANSFER MATRIX: ISP(fs) → LUDB / QTDB", flush=True)
    print("=" * 70, flush=True)
    print(f"{'Train':12s} {'→LUDB':>10s} {'→QTDB':>10s}", flush=True)
    print("-" * 34, flush=True)
    for model_name in sorted(results.keys()):
        r = results[model_name]
        print(f"{model_name:12s} {r['ludb']['avg_mae_ms']:>8.2f}ms {r['qtdb']['avg_mae_ms']:>8.2f}ms", flush=True)

    # Save
    out_path = os.path.join(RESULTS_DIR, "audit_isp_007c_transfer.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
