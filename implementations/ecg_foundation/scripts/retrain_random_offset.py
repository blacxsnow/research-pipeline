#!/usr/bin/env python3
"""Retrain all 4 datasets with random-offset windows + sliding-window benchmark."""
import sys, os, time, json
sys.path.insert(0, '/home/workspace/nexus/assisted-projects/multi-ecg')

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.rpeak_detector import RPeakDetector
from src.training.rpeak_training import RPeakDataset, compute_loss, compute_metrics
from src.data.datasets.mitdb_loader import load_record as load_mitdb
from src.data.datasets.ludb_loader import load_record as load_ludb
from src.data.datasets.qtdb_loader import load_record as load_qtdb
from src.data.datasets.incart_loader import load_record as load_incart
from src.data.patient_split import PatientLevelRandom

CKPT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/checkpoints"
OUT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/results"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
N_EPOCHS = 40
BATCH_SIZE = 64
WINDOW_SIZE = 256

DATASETS = {
    'MITDB': {
        'load_fn': load_mitdb,
        'records': [f"{i}" for i in [100,101,102,103,104,105,106,107,108,109,
                                      111,112,113,114,115,116,117,118,119,
                                      121,122,123,124,200,201,202,203,205,
                                      207,208,209,210,212,213,214,215,217,
                                      219,220,221,222,223,228,230,231,232,233,234]],
        'fs': 360,
    },
    'LUDB': {
        'load_fn': load_ludb,
        'records': [str(i) for i in range(1, 201)],
        'fs': 500,
    },
    'QTDB': {
        'load_fn': load_qtdb,
        'records': [f"sel{i}" for i in [100,102,103,104,106,107,108,109,111,112,
                                         114,115,116,117,121,122,123,124,201,202,
                                         203,207,208,209,210,212,213,214,215,217,
                                         219,220,221,222,223,228,230,231,232,233,
                                         234,802,803,804,805,806,807,808,809,810,
                                         811,812,820,821,822,823,824,825,826,827,
                                         828,829,840,841,842,843,844,845,846,847,
                                         848,849,850,851,852,853,854,855,856,857,
                                         858,859,860,861,862,863,864,865,866,867,
                                         868,869,870,871,872,873,874,875,876,877,
                                         878,879,880,881,882,883,884,885,886,887,
                                         888,889,890,891]],
        'fs': 250,
    },
    'INCART': {
        'load_fn': load_incart,
        'records': [f"I{i:02d}" for i in range(1, 76)],
        'fs': 257,
    },
}


def split_records(records, ds_name, seed=SEED):
    if ds_name in ['MITDB', 'QTDB', 'INCART']:
        patient_ids = [r.record_id.split('/')[0] for r in records]
        strategy = PatientLevelRandom(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=seed)
        record_ids = [r.record_id for r in records]
        splits = strategy.split(record_ids, patient_ids)
        train_recs = [r for r in records if r.record_id in splits['train']]
        val_recs = [r for r in records if r.record_id in splits['val']]
        test_recs = [r for r in records if r.record_id in splits['test']]
    else:
        np.random.seed(seed)
        indices = np.random.permutation(len(records))
        n_train = int(len(records) * 0.7)
        n_val = int(len(records) * 0.15)
        train_recs = [records[i] for i in indices[:n_train]]
        val_recs = [records[i] for i in indices[n_train:n_train+n_val]]
        test_recs = [records[i] for i in indices[n_train+n_val:]]
    return train_recs, val_recs, test_recs


def sliding_window_inference(signal, model, window_size=256, stride=128, threshold=0.3):
    """Run model on sliding windows with per-window normalization."""
    n_samples = len(signal)
    starts = list(range(0, n_samples - window_size + 1, stride))
    all_peaks = []
    for s in starts:
        w = signal[s:s+window_size].astype(np.float32)
        mean = w.mean()
        std = w.std() + 1e-8
        w = (w - mean) / std
        x = torch.tensor(w).unsqueeze(0).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred = model(x).cpu().numpy().flatten()
        for i in range(1, len(pred) - 1):
            if pred[i] > threshold and pred[i] > pred[i-1] and pred[i] > pred[i+1]:
                all_peaks.append(s + i)
    all_peaks = sorted(set(all_peaks))
    merged = []
    for p in all_peaks:
        if not merged or p - merged[-1] > 50:
            merged.append(p)
    return np.array(merged)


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


def train_and_benchmark(ds_name, load_fn, record_ids, fs):
    ckpt_name = f'rpeak_{ds_name.lower()}_resnet_random_offset.pt'
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)

    print(f"\n{'='*60}")
    print(f"Training {ds_name} with random-offset windows")
    print(f"{'='*60}")

    t0 = time.time()
    records = []
    for rid in record_ids:
        try:
            r = load_fn(rid)
            if r.r_peaks and any(len(v) > 0 for v in r.r_peaks.values()):
                records.append(r)
        except Exception:
            pass
    print(f"Loaded {len(records)} records in {time.time()-t0:.1f}s")

    train_recs, val_recs, test_recs = split_records(records, ds_name)
    print(f"Train: {len(train_recs)}, Val: {len(val_recs)}, Test: {len(test_recs)}")

    train_ds = RPeakDataset(train_recs, window_size=WINDOW_SIZE, augment=False, random_offset=True)
    val_ds = RPeakDataset(val_recs, window_size=WINDOW_SIZE, augment=False, random_offset=False)
    test_ds = RPeakDataset(test_recs, window_size=WINDOW_SIZE, augment=False, random_offset=False)
    print(f"Windows: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = RPeakDetector(encoder="resnet").to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    best_f1 = 0.0
    best_epoch = 0
    patience = 0

    for epoch in range(N_EPOCHS):
        t_ep = time.time()
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = compute_loss(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        all_p, all_t = [], []
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                pred = model(x)
                val_loss += compute_loss(pred, y).item()
                all_p.append(pred.cpu().numpy())
                all_t.append(y.cpu().numpy())

        m = compute_metrics(np.concatenate(all_p), np.concatenate(all_t), fs=fs)
        ep_time = time.time() - t_ep

        if m['f1'] > best_f1:
            best_f1 = m['f1']
            best_epoch = epoch + 1
            patience = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience += 1

        if epoch % 5 == 0 or epoch == N_EPOCHS-1 or m['f1'] == best_f1:
            print(f"  Epoch {epoch+1:2d} [{ep_time:.0f}s] loss={train_loss/len(train_loader):.4f} "
                  f"val_f1={m['f1']:.4f}{'*' if m['f1']==best_f1 else ''}")

        if patience >= 10:
            print(f"  Early stop at epoch {epoch+1}")
            break

    print(f"Best val F1 (centered): {best_f1:.4f} @ epoch {best_epoch}")

    # ---- SLIDING WINDOW BENCHMARK ----
    print(f"\n  Sliding-window benchmark (stride=128, threshold=0.3)...")
    model.load_state_dict(torch.load(ckpt_path))

    per_record = []
    all_f1s = []
    for rec in test_recs:
        sig = rec.signal[rec.metadata.lead_names.index(rec.metadata.primary_lead)]
        ann = np.array(rec.r_peaks[rec.metadata.primary_lead])
        if len(ann) == 0:
            continue

        model_peaks = sliding_window_inference(sig, model, stride=128, threshold=0.3)
        tol = int(75 * fs / 1000)
        metrics = calc_f1(model_peaks, ann, tol)
        all_f1s.append(metrics['f1'])

        # Also try multiple thresholds
        threshold_results = {}
        for thresh in [0.15, 0.2, 0.25, 0.3, 0.4]:
            mp = sliding_window_inference(sig, model, stride=128, threshold=thresh)
            threshold_results[thresh] = calc_f1(mp, ann, tol)

        per_record.append({
            'record': rec.record_id,
            'f1': round(metrics['f1'], 4),
            'precision': round(metrics['precision'], 4),
            'recall': round(metrics['recall'], 4),
            'tp': metrics['tp'], 'fp': metrics['fp'], 'fn': metrics['fn'],
            'n_ann': len(ann),
            'n_pred': len(model_peaks),
            'threshold_sweep': {str(k): {'f1': round(v['f1'], 4), 'tp': v['tp'], 'fp': v['fp'], 'fn': v['fn']}
                               for k, v in threshold_results.items()},
        })

    # Find best threshold across all records
    best_thresh_f1 = {}
    for thresh in [0.15, 0.2, 0.25, 0.3, 0.4]:
        thresh_f1s = [r['threshold_sweep'][str(thresh)]['f1'] for r in per_record]
        best_thresh_f1[thresh] = round(np.mean(thresh_f1s), 4) if thresh_f1s else 0

    best_thresh = max(best_thresh_f1, key=best_thresh_f1.get)
    overall_f1 = np.mean(all_f1s) if all_f1s else 0

    total_time = time.time() - t0
    print(f"\n  {ds_name} done in {total_time:.0f}s")
    print(f"  Centered-window val F1: {best_f1:.4f}")
    print(f"  Sliding-window test F1 (thresh=0.3): {overall_f1:.4f}")
    print(f"  Threshold sweep: {best_thresh_f1}")
    print(f"  Best threshold: {best_thresh} (F1={best_thresh_f1[best_thresh]:.4f})")

    worst = sorted(per_record, key=lambda x: x['f1'])[:3]
    best = sorted(per_record, key=lambda x: x['f1'], reverse=True)[:3]
    print(f"  Worst: {[(r['record'], r['f1']) for r in worst]}")
    print(f"  Best:  {[(r['record'], r['f1']) for r in best]}")

    return {
        'dataset': ds_name,
        'centered_val_f1': round(best_f1, 4),
        'sliding_test_f1': round(overall_f1, 4),
        'threshold_sweep_mean': best_thresh_f1,
        'best_threshold': best_thresh,
        'best_threshold_f1': best_thresh_f1[best_thresh],
        'n_test_records': len(per_record),
        'best_epoch': best_epoch,
        'per_record': sorted(per_record, key=lambda x: x['f1']),
        'time_s': round(total_time),
    }


def main():
    all_results = {}
    for ds_name, cfg in DATASETS.items():
        try:
            result = train_and_benchmark(ds_name, cfg['load_fn'], cfg['records'], cfg['fs'])
            all_results[ds_name] = result
        except Exception as e:
            print(f"ERROR on {ds_name}: {e}")
            import traceback; traceback.print_exc()
            all_results[ds_name] = {'error': str(e)}

    with open(os.path.join(OUT_DIR, 'retrain_random_offset.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print("RETRAIN RANDOM-OFFSET BENCHMARK SUMMARY")
    print(f"{'='*60}")
    print(f"{'Dataset':8s} | {'Centered':>8s} | {'Sliding':>8s} | {'Best Thresh':>11s} | {'Time':>5s}")
    print("-" * 60)
    for ds, r in all_results.items():
        if 'error' not in r:
            print(f"{ds:8s} | {r['centered_val_f1']:8.4f} | {r['sliding_test_f1']:8.4f} | "
                  f"{r['best_threshold']:>5.2f}={r['best_threshold_f1']:.4f} | {r['time_s']:4d}s")


if __name__ == '__main__':
    main()
