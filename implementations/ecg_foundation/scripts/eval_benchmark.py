#!/usr/bin/env python3
"""Evaluate saved ResNet checkpoints — per-record metrics."""
import sys, os, json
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
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
BATCH_SIZE = 64

DATASETS = {
    'MITDB': {'load_fn': load_mitdb, 'ckpt': 'rpeak_mitdb_resnet.pt', 'fs': 360,
              'records': [f"{i}" for i in [100,101,102,103,104,105,106,107,108,109,
                                           111,112,113,114,115,116,117,118,119,
                                           121,122,123,124,200,201,202,203,205,
                                           207,208,209,210,212,213,214,215,217,
                                           219,220,221,222,223,228,230,231,232,233,234]]},
    'LUDB': {'load_fn': load_ludb, 'ckpt': 'rpeak_ludb_resnet.pt', 'fs': 500,
             'records': [str(i) for i in range(1, 201)]},
    'QTDB': {'load_fn': load_qtdb, 'ckpt': 'rpeak_qtdb_resnet.pt', 'fs': 250,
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
                                              888,889,890,891]]},
    'INCART': {'load_fn': load_incart, 'ckpt': 'rpeak_incart_resnet.pt', 'fs': 257,
               'records': [f"I{i:02d}" for i in range(1, 76)]},
}


def split_records(records, seed=SEED):
    np.random.seed(seed)
    indices = np.random.permutation(len(records))
    n_train = int(len(records) * 0.7)
    n_val = int(len(records) * 0.15)
    return ([records[i] for i in indices[:n_train]],
            [records[i] for i in indices[n_train:n_train+n_val]],
            [records[i] for i in indices[n_train+n_val:]])


def eval_dataset(ds_name, cfg):
    print(f"\n{'='*60}")
    print(f"Evaluating {ds_name}")
    print(f"{'='*60}")

    records = []
    for rid in cfg['records']:
        try:
            r = cfg['load_fn'](rid)
            if r.r_peaks and any(len(v) > 0 for v in r.r_peaks.values()):
                records.append(r)
        except:
            pass
    print(f"  Loaded {len(records)} records")

    _, val_recs, test_recs = split_records(records)

    model = RPeakDetector(encoder="resnet").to(DEVICE)
    ckpt_path = os.path.join(CKPT_DIR, cfg['ckpt'])
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()
    print(f"  Loaded checkpoint: {cfg['ckpt']}")

    per_record = []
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
        pm = compute_metrics(np.concatenate(preds), np.concatenate(targs), fs=cfg['fs'])
        per_record.append({
            'record': rec.record_id,
            'f1': round(pm['f1'], 4),
            'precision': round(pm['precision'], 4),
            'recall': round(pm['recall'], 4),
            'tp': int(pm['tp']),
            'fp': int(pm['fp']),
            'fn': int(pm['fn']),
        })

    per_record.sort(key=lambda x: x['f1'])

    # Overall
    all_p, all_t = [], []
    val_loader = DataLoader(RPeakDataset(val_recs, window_size=256, augment=False),
                            batch_size=BATCH_SIZE, shuffle=False)
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(DEVICE)
            all_p.append(model(x).cpu().numpy())
            all_t.append(y.cpu().numpy())
    overall = compute_metrics(np.concatenate(all_p), np.concatenate(all_t), fs=cfg['fs'])

    # Stats
    f1s = [r['f1'] for r in per_record]
    print(f"  Val F1: mean={np.mean(f1s):.4f} std={np.std(f1s):.4f} "
          f"min={np.min(f1s):.4f} max={np.max(f1s):.4f}")
    print(f"  Overall: F1={overall['f1']:.4f} P={overall['precision']:.4f} R={overall['recall']:.4f}")

    # Worst 5
    worst5 = ", ".join(r["record"] + "(" + f"{r['f1']:.3f}" + ")" for r in per_record[:5])
    best5 = ", ".join(r["record"] + "(" + f"{r['f1']:.3f}" + ")" for r in per_record[-5:])
    print(f"  Worst 5: {worst5}")
    print(f"  Best 5:  {best5}")

    return {
        'dataset': ds_name,
        'overall_f1': round(overall['f1'], 4),
        'overall_precision': round(overall['precision'], 4),
        'overall_recall': round(overall['recall'], 4),
        'mean_f1': round(float(np.mean(f1s)), 4),
        'std_f1': round(float(np.std(f1s)), 4),
        'min_f1': round(float(np.min(f1s)), 4),
        'max_f1': round(float(np.max(f1s)), 4),
        'n_records': len(per_record),
        'per_record': per_record,
    }


def main():
    all_results = {}
    for ds_name, cfg in DATASETS.items():
        try:
            all_results[ds_name] = eval_dataset(ds_name, cfg)
        except Exception as e:
            import traceback; traceback.print_exc()
            all_results[ds_name] = {'error': str(e)}

    with open(os.path.join(OUT_DIR, 'audit_train_006c.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    for ds, r in all_results.items():
        if 'error' not in r:
            print(f"  {ds:8s} | F1={r['overall_f1']:.4f} P={r['overall_precision']:.4f} R={r['overall_recall']:.4f} "
                  f"| mean±std={r['mean_f1']:.4f}±{r['std_f1']:.4f} | {r['n_records']} records")
        else:
            print(f"  {ds:8s} | ERROR: {r['error']}")


if __name__ == '__main__':
    main()
