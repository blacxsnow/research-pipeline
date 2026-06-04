#!/usr/bin/env python3
"""
AUDIT-TRANSFER-002: Threshold Sweep
Evaluates the unified R-peak model at multiple thresholds across all 4 test splits.
Hypothesis: QTDB precision recovers at higher thresholds (~0.40).
"""
import sys, os, time, json, gc
sys.path.insert(0, '/home/workspace/nexus/assisted-projects/multi-ecg')

import numpy as np
import torch
from src.models.rpeak_detector import RPeakDetector
from src.data.datasets.mitdb_loader import load_record as load_mitdb
from src.data.datasets.ludb_loader import load_record as load_ludb
from src.data.datasets.qtdb_loader import load_record as load_qtdb
from src.data.datasets.incart_loader import load_record as load_incart
from src.data.patient_split import PatientLevelRandom
from scipy.signal import find_peaks as _find_peaks

CKPT_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/checkpoints/rpeak_unified_resnet_random_offset.pt"
OUT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
WINDOW_SIZE = 256
STRIDE = 4

THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

DATASET_CFGS = {
    "MITDB": {"load_fn": load_mitdb, "records": [f"{i}" for i in [100,101,102,103,104,105,106,107,108,109,
        111,112,113,114,115,116,117,118,119,121,122,123,124,200,201,202,203,205,
        207,208,209,210,212,213,214,215,217,219,220,221,222,223,228,230,231,232,233,234]],
        "fs": 360, "lead": "MLII"},
    "QTDB": {"load_fn": load_qtdb, "records": sorted([f.replace('.hea','')
        for f in os.listdir("/home/workspace/nexus/assisted-projects/multi-ecg/database/qtdb") if f.endswith('.hea')]),
        "fs": 250, "lead": "MLII"},
    "INCART": {"load_fn": load_incart, "records": [f"I{i:02d}" for i in range(1, 76)],
        "fs": 257, "lead": "II"},
    "LUDB": {"load_fn": load_ludb, "records": [str(i) for i in range(1, 201)],
        "fs": 500, "lead": "ii"},
}


def get_test_records(ds_name, seed=SEED):
    cfg = DATASET_CFGS[ds_name]
    records = []
    for rid in cfg["records"]:
        try:
            r = cfg["load_fn"](rid)
            if r.r_peaks and any(len(v) > 0 for v in r.r_peaks.values()):
                records.append(r)
        except Exception:
            pass
    patient_ids = [r.record_id for r in records]
    strategy = PatientLevelRandom(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=seed)
    splits = strategy.split(patient_ids, patient_ids)
    id_set = {r.record_id: r for r in records}
    return [id_set[rid] for rid in splits['test'] if rid in id_set]


def sliding_window_inference(signal, model, fs=360, threshold=0.3):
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
            preds = model(batch).cpu().numpy()[:, 0, :]
            for j in range(preds.shape[0]):
                idx = i + j
                if idx < len(starts):
                    s = starts[idx]
                    out[s:s + WINDOW_SIZE] += preds[j]
                    wt[s:s + WINDOW_SIZE] += 1
    wt[wt == 0] = 1
    out /= wt
    peaks, _ = _find_peaks(out, height=threshold, distance=int(fs * 0.25))
    return peaks


def calc_f1(detected, true, tol):
    tp, used = 0, set()
    for d in detected:
        for t_idx, t in enumerate(true):
            if t_idx not in used and abs(d - t) <= tol:
                tp += 1; used.add(t_idx); break
    fp = len(detected) - tp
    fn = len(true) - tp
    p = tp / (tp + fp) if (tp + fp) > 0 else 0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
    return {'f1': f1, 'precision': p, 'recall': r, 'tp': tp, 'fp': fp, 'fn': fn}


def evaluate(model, records, fs, threshold):
    tol = int(fs * 0.075)
    total_tp, total_fp, total_fn = 0, 0, 0
    for rec in records:
        sig = rec.signal[rec.metadata.lead_names.index(rec.metadata.primary_lead)]
        ann = np.array(rec.r_peaks[rec.metadata.primary_lead])
        if len(ann) == 0:
            continue
        pred = sliding_window_inference(sig, model, fs=fs, threshold=threshold)
        m = calc_f1(pred, ann, tol)
        total_tp += m['tp']
        total_fp += m['fp']
        total_fn += m['fn']
    n_det = total_tp + total_fp
    n_gt = total_tp + total_fn
    p = total_tp / n_det if n_det > 0 else 0
    r = total_tp / n_gt if n_gt > 0 else 0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
    return {'f1': round(f1, 4), 'precision': round(p, 4), 'recall': round(r, 4),
            'tp': total_tp, 'fp': total_fp, 'fn': total_fn}


def main():
    t_start = time.time()

    print("=" * 70, flush=True)
    print("AUDIT-TRANSFER-002: Threshold Sweep", flush=True)
    print("=" * 70, flush=True)

    # Load model
    model = RPeakDetector(encoder="resnet").to(DEVICE)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    print(f"  Model: {CKPT_PATH}", flush=True)
    print(f"  Thresholds: {THRESHOLDS}", flush=True)

    # Load test splits
    print("\n── Loading test splits ──", flush=True)
    test_splits = {}
    for ds_name in DATASET_CFGS:
        test_splits[ds_name] = get_test_records(ds_name)
        print(f"  {ds_name}: {len(test_splits[ds_name])} test records", flush=True)

    # Sweep
    print("\n── Threshold Sweep ──", flush=True)
    matrix = {}
    for thresh in THRESHOLDS:
        print(f"\n  Threshold={thresh:.2f}", flush=True)
        matrix[thresh] = {}
        for ds_name in DATASET_CFGS:
            fs = DATASET_CFGS[ds_name]["fs"]
            result = evaluate(model, test_splits[ds_name], fs, thresh)
            matrix[thresh][ds_name] = result
            print(f"    {ds_name}: F1={result['f1']:.4f} P={result['precision']:.4f} R={result['recall']:.4f}", flush=True)
        gc.collect()

    # Find optimal threshold per dataset
    print("\n── Optimal Thresholds ──", flush=True)
    optimal = {}
    for ds_name in DATASET_CFGS:
        best_thresh = max(THRESHOLDS, key=lambda t: matrix[t][ds_name]['f1'])
        best_f1 = matrix[best_thresh][ds_name]['f1']
        optimal[ds_name] = {'threshold': best_thresh, 'f1': best_f1}
        print(f"  {ds_name}: best threshold={best_thresh:.2f} (F1={best_f1:.4f})", flush=True)

    # Summary table
    print(f"\n{'='*70}", flush=True)
    header = f"{'Thresh':>7s} | {'MITDB F1':>8s} | {'QTDB F1':>8s} | {'INCART F1':>9s} | {'LUDB F1':>8s} | {'Mean F1':>8s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for thresh in THRESHOLDS:
        f1s = [matrix[thresh][ds]['f1'] for ds in DATASET_CFGS]
        mean_f1 = np.mean(f1s)
        print(f"{thresh:7.2f} | {matrix[thresh]['MITDB']['f1']:8.4f} | {matrix[thresh]['QTDB']['f1']:8.4f} | "
              f"{matrix[thresh]['INCART']['f1']:9.4f} | {matrix[thresh]['LUDB']['f1']:8.4f} | {mean_f1:8.4f}", flush=True)

    # Save
    results = {
        "metadata": {
            "architecture": "ResNet1D hd32_nb4",
            "checkpoint": CKPT_PATH,
            "thresholds": THRESHOLDS,
            "stride": STRIDE,
            "window": WINDOW_SIZE,
            "device": str(DEVICE),
        },
        "matrix": {str(t): matrix[t] for t in THRESHOLDS},
        "optimal": optimal,
    }
    json_path = os.path.join(OUT_DIR, "audit_transfer_002.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    total_time = time.time() - t_start
    print(f"\n  Results: {json_path}", flush=True)
    print(f"  Total time: {total_time/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
