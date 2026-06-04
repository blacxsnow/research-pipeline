#!/usr/bin/env python3
"""AUDIT-TRAIN-006C: Full Cross-Dataset ResNet Benchmark."""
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

CKPT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/checkpoints"
OUT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/results"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
N_EPOCHS = 30
BATCH_SIZE = 64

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


def split_records(records, seed=SEED):
    np.random.seed(seed)
    indices = np.random.permutation(len(records))
    n_train = int(len(records) * 0.7)
    n_val = int(len(records) * 0.15)
    train = [records[i] for i in indices[:n_train]]
    val = [records[i] for i in indices[n_train:n_train+n_val]]
    test = [records[i] for i in indices[n_train+n_val:]]
    return train, val, test


def train_and_evaluate(ds_name, load_fn, record_ids, fs):
    print(f"\n{'='*60}")
    print(f"Training ResNet on {ds_name} ({len(record_ids)} records)")
    print(f"{'='*60}")

    t0 = time.time()
    records = []
    for rid in record_ids:
        try:
            r = load_fn(rid)
            if r.r_peaks and any(len(v) > 0 for v in r.r_peaks.values()):
                records.append(r)
        except Exception as e:
            pass
    print(f"Loaded {len(records)} records in {time.time()-t0:.1f}s")

    train_recs, val_recs, test_recs = split_records(records)
    print(f"Train: {len(train_recs)}, Val: {len(val_recs)}, Test: {len(test_recs)}")

    t0 = time.time()
    train_ds = RPeakDataset(train_recs, window_size=256, augment=False)
    val_ds = RPeakDataset(val_recs, window_size=256, augment=False)
    test_ds = RPeakDataset(test_recs, window_size=256, augment=False)
    print(f"Windows: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)} [{time.time()-t0:.1f}s]")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = RPeakDetector(encoder="resnet").to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    best_f1 = 0.0
    best_epoch = 0
    patience = 0
    epoch_times = []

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
        epoch_times.append(ep_time)

        if m['f1'] > best_f1:
            best_f1 = m['f1']
            best_epoch = epoch + 1
            patience = 0
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, f'rpeak_{ds_name.lower()}_resnet.pt'))
        else:
            patience += 1

        if epoch % 5 == 0 or epoch == N_EPOCHS-1 or m['f1'] == best_f1:
            print(f"  Epoch {epoch+1:2d} [{ep_time:.0f}s] loss={train_loss/len(train_loader):.4f} "
                  f"val_f1={m['f1']:.4f} (P={m['precision']:.3f} R={m['recall']:.3f}){'*' if m['f1']==best_f1 else ''}")

        if patience >= 8:
            print(f"  Early stop at epoch {epoch+1}")
            break

    print(f"Best val F1: {best_f1:.4f} @ epoch {best_epoch}")

    # Load best and evaluate on test
    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, f'rpeak_{ds_name.lower()}_resnet.pt')))

    # Per-record evaluation on val set
    per_record = []
    model.eval()
    for rec in val_recs:
        ds_rec = RPeakDataset([rec], window_size=256, augment=False)
        if len(ds_rec) == 0:
            continue
        loader = DataLoader(ds_rec, batch_size=BATCH_SIZE, shuffle=False)
        preds, targs = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(DEVICE)
                preds.append(model(x).cpu().numpy())
                targs.append(y.cpu().numpy())
        pm = compute_metrics(np.concatenate(preds), np.concatenate(targs), fs=fs)
        per_record.append({
            'record': rec.record_id,
            'f1': round(pm['f1'], 4),
            'precision': round(pm['precision'], 4),
            'recall': round(pm['recall'], 4),
            'tp': int(pm['tp']),
            'fp': int(pm['fp']),
            'fn': int(pm['fn']),
        })

    # Overall val metrics
    all_p, all_t = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x)
            all_p.append(pred.cpu().numpy())
            all_t.append(y.cpu().numpy())
    overall = compute_metrics(np.concatenate(all_p), np.concatenate(all_t), fs=fs)

    total_time = time.time() - t0
    print(f"\n{ds_name} done in {total_time:.0f}s. Overall val F1: {overall['f1']:.4f}")

    return {
        'dataset': ds_name,
        'overall_f1': round(overall['f1'], 4),
        'overall_precision': round(overall['precision'], 4),
        'overall_recall': round(overall['recall'], 4),
        'best_epoch': best_epoch,
        'n_train': len(train_recs),
        'n_val': len(val_recs),
        'n_windows_train': len(train_ds),
        'n_windows_val': len(val_ds),
        'per_record': sorted(per_record, key=lambda x: x['f1']),
        'time_s': round(total_time),
    }


def main():
    all_results = {}
    for ds_name, cfg in DATASETS.items():
        try:
            result = train_and_evaluate(ds_name, cfg['load_fn'], cfg['records'], cfg['fs'])
            all_results[ds_name] = result
        except Exception as e:
            print(f"ERROR on {ds_name}: {e}")
            import traceback; traceback.print_exc()
            all_results[ds_name] = {'error': str(e)}

    with open(os.path.join(OUT_DIR, 'audit_train_006c.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for ds, r in all_results.items():
        if 'error' not in r:
            print(f"  {ds:8s} | F1={r['overall_f1']:.4f} P={r['overall_precision']:.4f} R={r['overall_recall']:.4f} | {r['time_s']}s")
            # Worst 3
            worst = r['per_record'][:3]
            best = r['per_record'][-3:]
            worst_str = ", ".join(x["record"] + "(" + f'{x["f1"]:.3f}' + ")" for x in worst)
            best_str = ", ".join(x["record"] + "(" + f'{x["f1"]:.3f}' + ")" for x in best)
            print(f"           | Worst: {worst_str}")
            print(f"           | Best:  {best_str}")
        else:
            print(f"  {ds:8s} | ERROR: {r['error']}")


if __name__ == '__main__':
    main()
