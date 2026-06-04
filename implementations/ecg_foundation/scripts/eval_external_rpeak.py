#!/usr/bin/env python3
"""Evaluate delineation models on external R-peak datasets (MITDB, INCART).

Usage:
    python scripts/eval_external_rpeak.py

Outputs:
    results/audit_eval_external_rpeak.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.datasets.mitdb_loader import list_records as mitdb_list, load_record as load_mitdb
from src.data.datasets.incart_loader import list_records as incart_list, load_record as load_incart
from src.models.delineation_head import DelineationModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WINDOW_SIZE = 256
STRIDE = 64  # 64 = ~2.6s/record, 4 = ~42s/record
PEAK_THRESHOLD = 0.3
TOLERANCE_MS = 75.0
REFRACTORY_MS = 250.0

CKPT_DIR = Path("checkpoints")
OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)

# ── Model Registry ──
MODELS = {
    "ludb": {
        "path": CKPT_DIR / "delineation_ludb_ii.pt",
        "hidden_dim": 32, "n_blocks": 4, "n_landmarks": 9,
        "r_peak_channel": 4,
    },
    "unified": {
        "path": CKPT_DIR / "delineation_unified_ii_hd16_nb2.pt",
        "hidden_dim": 16, "n_blocks": 2, "n_landmarks": 9,
        "r_peak_channel": 4,
    },
    "mt_signed": {
        "path": CKPT_DIR / "delineation_unified_isp_ii_hd16_nb2_mt_hd16_nb2_seed42.pt",
        "hidden_dim": 16, "n_blocks": 2, "n_landmarks": 10,
        "r_peak_channel": 4,  # r_peak_signed
    },
    "mt_abs": {
        "path": CKPT_DIR / "delineation_unified_isp_ii_hd16_nb2_mt_hd16_nb2_seed42.pt",
        "hidden_dim": 16, "n_blocks": 2, "n_landmarks": 10,
        "r_peak_channel": 9,  # r_peak_abs
    },
}


def sliding_window_inference(signal, model, fs, channel=4):
    """Run full-signal sliding window inference.

    Returns:
        peaks: np.ndarray of sample indices where R-peaks detected
    """
    n = len(signal)
    starts = list(range(0, n - WINDOW_SIZE + 1, STRIDE))
    out = np.zeros(n, dtype=np.float32)
    wt = np.zeros(n, dtype=np.float32)

    wins = []
    for s in starts:
        w = signal[s:s + WINDOW_SIZE].astype(np.float32)
        w = (w - w.mean()) / (w.std() + 1e-8)
        wins.append(w)
    wins = np.array(wins)

    with torch.no_grad():
        for i in range(0, len(wins), 256):
            batch = torch.tensor(wins[i:i + 256]).unsqueeze(1).to(DEVICE)
            preds = model(batch).cpu().numpy()  # (B, L, W)
            for j in range(preds.shape[0]):
                idx = i + j
                if idx < len(starts):
                    s = starts[idx]
                    out[s:s + WINDOW_SIZE] += preds[j, channel, :]
                    wt[s:s + WINDOW_SIZE] += 1

    wt[wt == 0] = 1
    out /= wt
    distance = int(fs * REFRACTORY_MS / 1000.0)
    peaks, _ = find_peaks(out, height=PEAK_THRESHOLD, distance=distance)
    return peaks


def compute_detection_metrics(detected, ground_truth, tol_samples, fs):
    """Compute F1, precision, recall, and localization MAE.

    detected: np.ndarray of detected peak sample indices
    ground_truth: np.ndarray of ground truth peak sample indices
    tol_samples: matching tolerance in samples
    fs: sampling rate in Hz

    Returns dict with f1, precision, recall, tp, fp, fn, mae_ms, mae_samples
    """
    detected = np.asarray(detected, dtype=np.int64)
    ground_truth = np.asarray(ground_truth, dtype=np.int64)

    tp = 0
    matched_gt = set()
    matched_d = set()
    local_errors = []  # sample errors for TP matches

    for d_idx, d in enumerate(detected):
        best_dist = tol_samples + 1
        best_gt = -1
        for gt_idx, gt in enumerate(ground_truth):
            if gt_idx in matched_gt:
                continue
            dist = abs(int(d) - int(gt))
            if dist <= tol_samples and dist < best_dist:
                best_dist = dist
                best_gt = gt_idx
        if best_gt >= 0:
            tp += 1
            matched_gt.add(best_gt)
            matched_d.add(d_idx)
            local_errors.append(best_dist)

    fp = len(detected) - tp
    fn = len(ground_truth) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Localization MAE (only for TP matches)
    if local_errors:
        mae_samples = float(np.mean(local_errors))
        mae_ms = mae_samples / fs * 1000.0
    else:
        mae_samples = 0.0
        mae_ms = 0.0

    return {
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "mae_ms": round(mae_ms, 2),
        "mae_samples": round(mae_samples, 2),
        "n_gt": len(ground_truth),
        "n_pred": len(detected),
    }


def load_records(dataset_name):
    """Load records for a dataset."""
    if dataset_name == "mitdb":
        records = []
        for rid in mitdb_list():
            try:
                rec = load_mitdb(rid)
                records.append(rec)
            except Exception as e:
                print(f"  Failed to load MITDB {rid}: {e}")
    elif dataset_name == "incart":
        records = []
        for rid in incart_list():
            try:
                rec = load_incart(rid)
                records.append(rec)
            except Exception as e:
                print(f"  Failed to load INCART {rid}: {e}")
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    print(f"  Loaded {len(records)} records")
    return records


def evaluate_model_on_dataset(model, model_name, records, dataset_name, fs, default_lead):
    """Evaluate a model on a list of records for a given dataset."""
    per_record = []
    tol_samples = int(TOLERANCE_MS * fs / 1000.0)

    for rec in records:
        try:
            lead_names = rec.metadata.lead_names
            primary = getattr(rec.metadata, "primary_lead", default_lead)
            if primary in lead_names:
                lead = primary
            elif default_lead in lead_names:
                lead = default_lead
            else:
                lead = lead_names[0]
            lead_idx = lead_names.index(lead)

            signal = rec.signal[lead_idx]
            r_peaks_dict = rec.r_peaks
            if isinstance(r_peaks_dict, dict) and lead in r_peaks_dict:
                gt_peaks = np.array(r_peaks_dict[lead], dtype=np.int64)
            elif isinstance(r_peaks_dict, dict) and len(r_peaks_dict) > 0:
                gt_peaks = np.array(list(r_peaks_dict.values())[0], dtype=np.int64)
            else:
                gt_peaks = np.array([], dtype=np.int64)
            if len(gt_peaks) == 0:
                continue

            detected_peaks = sliding_window_inference(signal, model, fs, channel=model_name.get("r_peak_channel", 4))

            metrics = compute_detection_metrics(detected_peaks, gt_peaks, tol_samples, fs)
            metrics["record_id"] = rec.record_id
            metrics["n_gt"] = len(gt_peaks)
            metrics["n_pred"] = len(detected_peaks)
            per_record.append(metrics)
        except Exception as e:
            print(f"    Error on {rec.record_id}: {e}")
            import traceback
            traceback.print_exc()

    # Aggregate
    if not per_record:
        return {"f1": 0, "precision": 0, "recall": 0, "tp": 0, "fp": 0, "fn": 0, "mae_ms": 0, "n_records": 0}

    total_tp = sum(r["tp"] for r in per_record)
    total_fp = sum(r["fp"] for r in per_record)
    total_fn = sum(r["fn"] for r in per_record)
    n_det = total_tp + total_fp
    n_gt = total_tp + total_fn
    agg_p = total_tp / n_det if n_det > 0 else 0
    agg_r = total_tp / n_gt if n_gt > 0 else 0
    agg_f1 = 2 * agg_p * agg_r / (agg_p + agg_r) if (agg_p + agg_r) > 0 else 0

    # Aggregate MAE (mean of per-record MAEs weighted by n_peaks)
    total_mae_weighted = sum(r["mae_ms"] * r["tp"] for r in per_record)
    total_tp_all = sum(r["tp"] for r in per_record)
    agg_mae = total_mae_weighted / total_tp_all if total_tp_all > 0 else 0

    # Also compute macro-average F1
    f1s = np.array([r["f1"] for r in per_record])

    return {
        "f1_aggregate": round(agg_f1, 4),
        "f1_mean": round(float(np.mean(f1s)), 4),
        "f1_std": round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else 0.0,
        "precision": round(agg_p, 4),
        "recall": round(agg_r, 4),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "mae_ms": round(agg_mae, 2),
        "n_records": len(per_record),
        "n_gt_total": n_gt,
        "per_record": per_record,
    }


def main():
    print("=" * 70)
    print("EXTERNAL R-PEAK EVALUATION")
    print("=" * 70)

    # ── Load datasets ──
    print("\n── Loading MITDB ──")
    mitdb_records = load_records("mitdb")
    print("── Loading INCART ──")
    incart_records = load_records("incart")

    # ── Evaluate each model ──
    results = {}
    t_start = time.time()

    for model_name, cfg in MODELS.items():
        ckpt_path = cfg["path"]
        if not ckpt_path.exists():
            print(f"\n  Skipping {model_name}: checkpoint not found at {ckpt_path}")
            continue

        print(f"\n── Evaluating {model_name} ──")
        model = DelineationModel(
            in_channels=1,
            hidden_dim=cfg["hidden_dim"],
            n_blocks=cfg["n_blocks"],
            n_landmarks=cfg["n_landmarks"],
        ).to(DEVICE)
        state = torch.load(ckpt_path, weights_only=True, map_location=DEVICE)
        model.load_state_dict(state)
        model.eval()

        ds_results = {}
        for ds_name, records, fs in [
            ("mitdb", mitdb_records, 360),
            ("incart", incart_records, 257),
        ]:
            default_lead = "MLII" if ds_name == "mitdb" else "II"
            print(f"  Dataset: {ds_name} (fs={fs})")
            r = evaluate_model_on_dataset(model, cfg, records, ds_name, fs, default_lead)
            ds_results[ds_name] = r
            print(f"    F1={r['f1_aggregate']:.4f} P={r['precision']:.4f} R={r['recall']:.4f} "
                  f"MAE={r['mae_ms']:.2f}ms TP={r['tp']} FP={r['fp']} FN={r['fn']}")

        results[model_name] = ds_results

    elapsed = time.time() - t_start
    print(f"\n── Summary ──")
    print(f"{'Model':<15} {'MITDB F1':>10} {'MITDB MAE':>12} {'INCART F1':>10} {'INCART MAE':>12}")
    for model_name in MODELS:
        if model_name not in results:
            continue
        for ds_name in ("mitdb", "incart"):
            key = f"{ds_name.upper()} F1"
        ds_results = results[model_name]
        m_f1 = ds_results.get("mitdb", {}).get("f1_aggregate", 0)
        m_mae = ds_results.get("mitdb", {}).get("mae_ms", 0)
        i_f1 = ds_results.get("incart", {}).get("f1_aggregate", 0)
        i_mae = ds_results.get("incart", {}).get("mae_ms", 0)
        print(f"{model_name:<15} {m_f1:>8.4f}  {m_mae:>8.2f}ms  {i_f1:>8.4f}  {i_mae:>8.2f}ms")

    # ── Save results ──
    # Remove per_record from results for JSON
    results_serializable = {}
    for model_name, ds_results in results.items():
        results_serializable[model_name] = {}
        for ds_name, r in ds_results.items():
            results_serializable[model_name][ds_name] = {k: v for k, v in r.items() if k != "per_record"}
            results_serializable[model_name][ds_name]["n_records"] = r["n_records"]

    out_path = OUT_DIR / "audit_eval_external_rpeak.json"
    with open(out_path, "w") as f:
        json.dump({
            "models_evaluated": list(results.keys()),
            "results": results_serializable,
            "_metadata": {
                "tolerance_ms": TOLERANCE_MS,
                "peak_threshold": PEAK_THRESHOLD,
                "refractory_ms": REFRACTORY_MS,
                "window_size": WINDOW_SIZE,
                "stride": STRIDE,
                "elapsed_seconds": round(elapsed, 1),
            },
        }, f, indent=2)
    print(f"\nResults saved to {out_path}")
    print(f"Total time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
