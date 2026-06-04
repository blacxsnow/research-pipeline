#!/usr/bin/env python3
"""
AUDIT-TRANSFER-001: Cross-Dataset Generalization Matrix

Train 4 models (MITDB, QTDB, INCART, LUDB), evaluate each on all 4 datasets.
Produces a 4x4 transfer matrix showing whether the network learned universal
ECG morphology or dataset-specific statistical properties.

MANDATORY PROVENANCE HEADER — Every benchmark, audit, plot, and report must state:
  Dataset | Checkpoint | Training Dataset | Inference Dataset | Sampling Rate |
  Window Length | Threshold | Evaluation Protocol

No conclusions drawn until provenance header is present.
"""
import sys, os, json, csv, time, subprocess, gc, traceback
sys.path.insert(0, '/home/workspace/nexus/assisted-projects/multi-ecg')

import numpy as np
import wfdb
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.models.rpeak_detector import RPeakDetector
from src.data.patient_split import PatientLevelRandom

# ── Telegram Notifications ──
APP_NAME = "AUDIT-TRANSFER-001"

def notify(level, msg):
    """Send Telegram notification. Non-blocking, swallows errors."""
    try:
        subprocess.run(
            ["notify-cli", level, msg, "--app", APP_NAME],
            capture_output=True, timeout=10
        )
    except Exception:
        pass

# ── Paths ──
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/checkpoints"
OUT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/results"
LUDB_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/database/ludb"
MITDB_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/database/mitdb"
QTDB_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/database/qtdb"
INCART_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/database/incartdb"

os.makedirs(OUT_DIR, exist_ok=True)

# ── Constants ──
R_SYMBOLS = {'N', 'L', 'R', 'a', 'A', 'J', 'e', 'j'}
DATASETS = ["MITDB", "QTDB", "INCART", "LUDB"]

PROVENANCE = {
    "MITDB": {"lead": "MLII", "fs": 360, "checkpoint": "rpeak_mitdb_resnet_random_offset.pt"},
    "QTDB":  {"lead": "MLII", "fs": 250, "checkpoint": "rpeak_qtdb_resnet_random_offset.pt"},
    "INCART": {"lead": "II", "fs": 257, "checkpoint": "rpeak_incart_resnet_random_offset.pt"},
    "LUDB":  {"lead": "ii", "fs": 500, "checkpoint": "rpeak_ludb_resnet_random_offset.pt"},
}

# ── Record Lists ──
ALL_RECORDS = {
    "MITDB": [f"{i}" for i in [100,101,102,103,104,105,106,107,108,109,
                                111,112,113,114,115,116,117,118,119,
                                121,122,123,124,200,201,202,203,205,
                                207,208,209,210,212,213,214,215,217,
                                219,220,221,222,223,228,230,231,232,233,234]],
    "LUDB":  [str(i) for i in range(1, 201)],
    "QTDB":  sorted([f.replace('.hea','') for f in os.listdir(QTDB_PATH) if f.endswith('.hea')]),
    "INCART": [f"I{i:02d}" for i in range(1, 76)],
}

# ── Test Splits (PatientLevelRandom, seed=42, 70/15/15) ──
def get_test_split(ds_name):
    records = ALL_RECORDS[ds_name]
    patient_ids = records
    strategy = PatientLevelRandom(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42)
    splits = strategy.split(records, patient_ids)
    return splits['test']

# ── Reused Functions ──
def sliding_window_inference(signal, model, fs=360, window_size=256, stride=4, threshold=0.3):
    from scipy.signal import find_peaks as _find_peaks
    n = len(signal)
    starts = list(range(0, n - window_size + 1, stride))
    out = np.zeros(n, dtype=np.float32)
    wt = np.zeros(n, dtype=np.float32)
    wins = []
    for s in starts:
        w = signal[s:s + window_size].astype(np.float32)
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
                    out[s:s + window_size] += preds[j]
                    wt[s:s + window_size] += 1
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
    fp = len(detected) - tp; fn = len(true) - tp
    p = tp/(tp+fp) if (tp+fp)>0 else 0
    r = tp/(tp+fn) if (tp+fn)>0 else 0
    f1 = 2*p*r/(p+r) if (p+r)>0 else 0
    return {'f1': f1, 'precision': p, 'recall': r, 'tp': tp, 'fp': fp, 'fn': fn}


def load_signal_and_gt(dataset, record_id):
    p = PROVENANCE[dataset]
    fs = p["fs"]

    if dataset == "MITDB":
        sig, _ = wfdb.rdsamp(os.path.join(MITDB_PATH, record_id))
        ann = wfdb.rdann(os.path.join(MITDB_PATH, record_id), 'atr')
        leads = wfdb.rdheader(os.path.join(MITDB_PATH, record_id)).sig_name
        idx = leads.index(p['lead']) if p['lead'] in leads else 0
        sig = sig[:, idx]
        gt = np.array([ann.sample[i] for i in range(len(ann.sample)) if ann.symbol[i] in R_SYMBOLS])
    elif dataset == "QTDB":
        sig, _ = wfdb.rdsamp(os.path.join(QTDB_PATH, record_id))
        ann = wfdb.rdann(os.path.join(QTDB_PATH, record_id), 'atr')
        leads = wfdb.rdheader(os.path.join(QTDB_PATH, record_id)).sig_name
        idx = leads.index(p['lead']) if p['lead'] in leads else 0
        sig = sig[:, idx]
        gt = np.array([ann.sample[i] for i in range(len(ann.sample)) if ann.symbol[i] in R_SYMBOLS])
    elif dataset == "INCART":
        sig, _ = wfdb.rdsamp(os.path.join(INCART_PATH, record_id))
        ann = wfdb.rdann(os.path.join(INCART_PATH, record_id), 'atr')
        leads = wfdb.rdheader(os.path.join(INCART_PATH, record_id)).sig_name
        idx = leads.index(p['lead']) if p['lead'] in leads else 0
        sig = sig[:, idx]
        gt = np.array([ann.sample[i] for i in range(len(ann.sample)) if ann.symbol[i] in R_SYMBOLS])
    elif dataset == "LUDB":
        sig, _ = wfdb.rdsamp(os.path.join(LUDB_PATH, "data", record_id))
        ann = wfdb.rdann(os.path.join(LUDB_PATH, "data", record_id), 'ii')
        leads = wfdb.rdheader(os.path.join(LUDB_PATH, "data", record_id)).sig_name
        idx = leads.index(p['lead']) if p['lead'] in leads else 0
        sig = sig[:, idx]
        samples = list(ann.sample)
        symbols = list(ann.symbol)
        gt = np.array([samples[i] for i in range(len(samples)) if symbols[i] == 'N'])
    return sig.astype(np.float32), gt, fs


def load_model(train_ds):
    p = PROVENANCE[train_ds]
    ckpt_path = os.path.join(CKPT_DIR, p["checkpoint"])
    model = RPeakDetector(encoder="resnet").to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════
def main():
    t_start = time.time()
    notify("INFO", f"Started\nDevice: {DEVICE}\nThreshold: 0.3 | Stride: 4 | Window: 256\n4 models × 4 datasets = 16 cells")

    print("=" * 70, flush=True)
    print("AUDIT-TRANSFER-001: Cross-Dataset Generalization Matrix", flush=True)
    print("=" * 70, flush=True)
    print(f"Device: {DEVICE}", flush=True)

    matrix = {}
    per_record_rows = []
    cell_count = 0

    for train_ds in DATASETS:
        t_model = time.time()
        print(f"\n{'='*60}", flush=True)
        print(f"Loading model trained on {train_ds}", flush=True)
        print(f"{'='*60}", flush=True)
        model = load_model(train_ds)
        matrix[train_ds] = {}
        notify("INFO", f"Model loaded: {train_ds}\nEvaluating on 4 datasets...")

        for test_ds in DATASETS:
            fs = PROVENANCE[test_ds]["fs"]
            tol = int(fs * 0.075)

            if train_ds == test_ds:
                records = get_test_split(test_ds)
                split_label = "test_split"
            else:
                records = ALL_RECORDS[test_ds]
                split_label = "all_records"

            cell_count += 1
            print(f"\n  [{cell_count}/16] {train_ds} → {test_ds} ({split_label}, {len(records)} records)...", flush=True)

            per_record = []
            n_warn = 0
            for ri, rid in enumerate(records):
                try:
                    sig, gt, _ = load_signal_and_gt(test_ds, rid)
                    pred = sliding_window_inference(sig, model, fs=fs, threshold=0.3)
                    metrics = calc_f1(pred, gt, tol)
                    per_record.append({
                        'record_id': rid,
                        'f1': metrics['f1'],
                        'precision': metrics['precision'],
                        'recall': metrics['recall'],
                        'tp': metrics['tp'],
                        'fp': metrics['fp'],
                        'fn': metrics['fn'],
                    })
                    per_record_rows.append({
                        'train_dataset': train_ds,
                        'test_dataset': test_ds,
                        'record_id': rid,
                        'f1': metrics['f1'],
                        'precision': metrics['precision'],
                        'recall': metrics['recall'],
                        'tp': metrics['tp'],
                        'fp': metrics['fp'],
                        'fn': metrics['fn'],
                    })
                    if (ri + 1) % 20 == 0:
                        print(f"    ... {ri+1}/{len(records)} records done", flush=True)
                except Exception as e:
                    print(f"    WARN: {rid} failed: {e}", flush=True)
                    n_warn += 1
                gc.collect()

            if per_record:
                f1s = [r['f1'] for r in per_record]
                total_tp = sum(r['tp'] for r in per_record)
                total_fp = sum(r['fp'] for r in per_record)
                total_fn = sum(r['fn'] for r in per_record)
                n_det = total_tp + total_fp
                n_gt = total_tp + total_fn
                agg_p = total_tp / n_det if n_det > 0 else 0
                agg_r = total_tp / n_gt if n_gt > 0 else 0
                agg_f1 = 2 * agg_p * agg_r / (agg_p + agg_r) if (agg_p + agg_r) > 0 else 0

                cell = {
                    'f1_mean': float(np.mean(f1s)),
                    'f1_std': float(np.std(f1s)),
                    'f1_aggregate': float(agg_f1),
                    'precision': float(agg_p),
                    'recall': float(agg_r),
                    'tp': total_tp,
                    'fp': total_fp,
                    'fn': total_fn,
                    'n_records': len(per_record),
                    'split': split_label,
                }
                matrix[train_ds][test_ds] = cell
                status = f"F1={agg_f1:.4f} TP={total_tp} FP={total_fp} FN={total_fn}"
                print(f"    {status} [{len(per_record)} records{f', {n_warn} failed' if n_warn else ''}]", flush=True)
                notify("SUCCESS", f"[{cell_count}/16] {train_ds}→{test_ds}\n{status}\n{len(per_record)} records")
            else:
                matrix[train_ds][test_ds] = {'f1_mean': 0, 'f1_std': 0, 'f1_aggregate': 0,
                                              'precision': 0, 'recall': 0, 'tp': 0, 'fp': 0, 'fn': 0,
                                              'n_records': 0, 'split': split_label}
                print(f"    NO RECORDS LOADED", flush=True)
                notify("WARNING", f"[{cell_count}/16] {train_ds}→{test_ds}\nNO RECORDS LOADED")

        elapsed = time.time() - t_model
        print(f"\n  {train_ds} done in {elapsed:.0f}s", flush=True)
        notify("INFO", f"Model {train_ds} complete ({elapsed:.0f}s)\n{cell_count}/16 cells done")

    # ── Transfer Ratios ──
    print(f"\n{'='*60}", flush=True)
    print("Computing Transfer Ratios", flush=True)

    transfer_ratios = {}
    for train_ds in DATASETS:
        transfer_ratios[train_ds] = {}
        self_f1 = matrix[train_ds][train_ds]['f1_aggregate']
        for test_ds in DATASETS:
            cross_f1 = matrix[train_ds][test_ds]['f1_aggregate']
            ratio = cross_f1 / self_f1 if self_f1 > 0 else 0
            transfer_ratios[train_ds][test_ds] = float(ratio)

    # ── Asymmetry Analysis ──
    print(f"\n{'='*60}", flush=True)
    print("Asymmetry Analysis", flush=True)

    pairs = [
        ("MITDB", "QTDB"), ("MITDB", "INCART"), ("MITDB", "LUDB"),
        ("QTDB", "INCART"), ("QTDB", "LUDB"), ("INCART", "LUDB"),
    ]
    asymmetry = {}
    for ds_a, ds_b in pairs:
        f1_a_to_b = matrix[ds_a][ds_b]['f1_aggregate']
        f1_b_to_a = matrix[ds_b][ds_a]['f1_aggregate']
        asym = f1_a_to_b - f1_b_to_a
        asymmetry[f"{ds_a}-{ds_b}"] = {
            f"f1_{ds_a}_to_{ds_b}": float(f1_a_to_b),
            f"f1_{ds_b}_to_{ds_a}": float(f1_b_to_a),
            "asymmetry": float(asym),
        }
        print(f"  {ds_a}→{ds_b}: {f1_a_to_b:.4f}  |  {ds_b}→{ds_a}: {f1_b_to_a:.4f}  |  asym: {asym:+.4f}", flush=True)

    # ── Save JSON ──
    json_output = {
        "metadata": {
            "architecture": "ResNet1D hd32_nb4",
            "threshold": 0.3,
            "stride": 4,
            "window": 256,
            "normalization": "per-window z-score",
            "evaluation": "sliding_window",
        },
        "matrix": matrix,
        "transfer_ratios": transfer_ratios,
        "asymmetry": asymmetry,
    }
    json_path = os.path.join(OUT_DIR, "transfer_matrix.json")
    with open(json_path, 'w') as f:
        json.dump(json_output, f, indent=2)
    print(f"\nSaved: {json_path}", flush=True)

    # ── Save per-record CSV ──
    csv_path = os.path.join(OUT_DIR, "transfer_per_record.csv")
    if per_record_rows:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=per_record_rows[0].keys())
            writer.writeheader()
            writer.writerows(per_record_rows)
        print(f"Saved: {csv_path}", flush=True)

    # ── Save matrix CSV ──
    csv_matrix_path = os.path.join(OUT_DIR, "transfer_matrix.csv")
    with open(csv_matrix_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["train", "test", "f1_mean", "f1_std", "f1_aggregate", "precision", "recall",
                          "tp", "fp", "fn", "n_records", "split", "transfer_ratio"])
        for train_ds in DATASETS:
            for test_ds in DATASETS:
                cell = matrix[train_ds][test_ds]
                ratio = transfer_ratios[train_ds][test_ds]
                writer.writerow([
                    train_ds, test_ds,
                    f"{cell['f1_mean']:.4f}", f"{cell['f1_std']:.4f}", f"{cell['f1_aggregate']:.4f}",
                    f"{cell['precision']:.4f}", f"{cell['recall']:.4f}",
                    cell['tp'], cell['fp'], cell['fn'], cell['n_records'], cell['split'],
                    f"{ratio:.4f}",
                ])
    print(f"Saved: {csv_matrix_path}", flush=True)

    # ── Heatmap ──
    print(f"\nGenerating heatmap...", flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    f1_mat = np.zeros((4, 4))
    for i, tds in enumerate(DATASETS):
        for j, teds in enumerate(DATASETS):
            f1_mat[i, j] = matrix[tds][teds]['f1_aggregate']

    im = axes[0].imshow(f1_mat, cmap='RdYlGn', vmin=0, vmax=1, aspect='equal')
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(DATASETS, rotation=45, ha='right')
    axes[0].set_yticks(range(4))
    axes[0].set_yticklabels(DATASETS)
    axes[0].set_xlabel('Test Dataset')
    axes[0].set_ylabel('Train Dataset')
    axes[0].set_title('F1 Score')
    for i in range(4):
        for j in range(4):
            val = f1_mat[i, j]
            axes[0].text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=9,
                         color='white' if val < 0.5 else 'black')
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    ratio_mat = np.full((4, 4), np.nan)
    for i, tds in enumerate(DATASETS):
        for j, teds in enumerate(DATASETS):
            if i != j:
                ratio_mat[i, j] = transfer_ratios[tds][teds]

    im2 = axes[1].imshow(ratio_mat, cmap='RdYlGn', vmin=0, vmax=1, aspect='equal')
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels(DATASETS, rotation=45, ha='right')
    axes[1].set_yticks(range(4))
    axes[1].set_yticklabels(DATASETS)
    axes[1].set_xlabel('Test Dataset')
    axes[1].set_ylabel('Train Dataset')
    axes[1].set_title('Transfer Ratio (Cross / Self)')
    for i in range(4):
        for j in range(4):
            if i != j:
                val = ratio_mat[i, j]
                if not np.isnan(val):
                    axes[1].text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=9,
                                 color='white' if val < 0.5 else 'black')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    fig.suptitle('AUDIT-TRANSFER-001: Cross-Dataset Generalization Matrix', fontsize=13, y=1.02)
    plt.tight_layout()
    heatmap_path = os.path.join(OUT_DIR, "transfer_heatmap.png")
    fig.savefig(heatmap_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {heatmap_path}", flush=True)

    # ── Summary ──
    total_time = time.time() - t_start
    print(f"\n{'='*70}", flush=True)
    print("TRANSFER MATRIX (F1 Aggregate)", flush=True)
    print(f"{'='*70}", flush=True)
    header = f"{'Train':>8s} | {'Test':>8s} | {'F1':>8s} | {'Prec':>8s} | {'Rec':>8s} | {'TP':>6s} | {'FP':>6s} | {'FN':>6s} | {'N':>4s} | {'Ratio':>8s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for tds in DATASETS:
        for teds in DATASETS:
            cell = matrix[tds][teds]
            ratio = transfer_ratios[tds][teds]
            print(f"{tds:>8s} | {teds:>8s} | {cell['f1_aggregate']:8.4f} | {cell['precision']:8.4f} | {cell['recall']:8.4f} | "
                  f"{cell['tp']:6d} | {cell['fp']:6d} | {cell['fn']:6d} | {cell['n_records']:4d} | {ratio:8.4f}", flush=True)

    notify("SUCCESS", f"AUDIT-TRANSFER-001 COMPLETE\nTotal time: {total_time/60:.1f} min\n16 cells evaluated")

    summary_lines = []
    for tds in DATASETS:
        row = " | ".join(f"{matrix[tds][td]['f1_aggregate']:.3f}" for td in DATASETS)
        summary_lines.append(f"{tds}: {row}")
    summary = "\n".join(summary_lines)
    notify("SUCCESS", f"Transfer Matrix:\n{summary}")

    print(f"\nDone in {total_time/60:.1f} min.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        tb = traceback.format_exc()
        notify("CRITICAL", f"AUDIT-TRANSFER-001 FAILED\n{type(e).__name__}: {e}\n\nTraceback:\n{tb[-500:]}")
        print(f"\nFATAL ERROR: {e}", flush=True)
        print(tb, flush=True)
        sys.exit(1)
