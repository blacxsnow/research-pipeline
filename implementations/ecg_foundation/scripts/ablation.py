#!/usr/bin/env python3
"""AUDIT-TRAIN-009: ResNet Ablation Study."""
import sys, os, time, json
sys.path.insert(0, '/home/workspace/nexus/assisted-projects/multi-ecg')

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.rpeak_detector import RPeakDetector
from src.training.rpeak_training import RPeakDataset, compute_loss, compute_metrics
from src.data.datasets.mitdb_loader import load_record as load_mitdb

CKPT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/checkpoints/ablation"
OUT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/results"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
N_EPOCHS = 20
BATCH_SIZE = 64
MAX_RECORDS = 48  # Use all MITDB records

# Load data once
print(f"Loading MITDB records...")
all_records = [load_mitdb(f"{i}") for i in 
    [100,101,102,103,104,105,106,107,108,109,111,112,113,114,115,116,117,118,119,
     121,122,123,124,200,201,202,203,205,207,208,209,210,212,213,214,215,217,
     219,220,221,222,223,228,230,231,232,233,234]]
all_records = [r for r in all_records if r.r_peaks and any(len(v)>0 for v in r.r_peaks.values())]
print(f"  {len(all_records)} records loaded")

np.random.seed(SEED)
indices = np.random.permutation(len(all_records))
n_train = int(len(all_records) * 0.7)
n_val = int(len(all_records) * 0.15)
train_recs = [all_records[i] for i in indices[:n_train]]
val_recs = [all_records[i] for i in indices[n_train:n_train+n_val]]

train_ds = RPeakDataset(train_recs, window_size=256, augment=False)
val_ds = RPeakDataset(val_recs, window_size=256, augment=False)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
print(f"  Windows: train={len(train_ds)}, val={len(val_ds)}")

# Ablation configs: (hidden_dim, n_blocks)
configs = [
    (32, 2), (32, 3), (32, 4),
    (64, 2), (64, 3), (64, 4),
    (128, 2), (128, 3), (128, 4),
]

results = []
for hd, nb in configs:
    name = f"hd{hd}_nb{nb}"
    print(f"\n{'='*50}")
    print(f"Config: hidden_dim={hd}, n_blocks={nb}")

    model = RPeakDetector(encoder="resnet", hidden_dim=hd, n_blocks=nb).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_f1 = 0.0
    best_epoch = 0

    t0 = time.time()
    for epoch in range(N_EPOCHS):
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
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(DEVICE)
                all_p.append(model(x).cpu().numpy())
                all_t.append(y.cpu().numpy())
        m = compute_metrics(np.concatenate(all_p), np.concatenate(all_t), fs=360)

        if m['f1'] > best_f1:
            best_f1 = m['f1']
            best_epoch = epoch + 1
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, f'{name}.pt'))

        if epoch % 5 == 0 or epoch == N_EPOCHS-1 or m['f1'] == best_f1:
            print(f"    Epoch {epoch+1:2d} loss={train_loss/len(train_loader):.4f} "
                  f"f1={m['f1']:.4f}{'*' if m['f1']==best_f1 else ''}")

    elapsed = time.time() - t0
    print(f"  Best F1: {best_f1:.4f} @ epoch {best_epoch} [{elapsed:.0f}s]")
    results.append({
        'hidden_dim': hd, 'n_blocks': nb, 'params': n_params,
        'best_f1': round(best_f1, 4), 'best_epoch': best_epoch,
        'time_s': round(elapsed),
    })

with open(os.path.join(OUT_DIR, 'audit_train_009.json'), 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*60}")
print("ABLATION RESULTS")
print(f"{'='*60}")
print(f"{'Config':<15} {'Params':>8} {'F1':>7} {'Epoch':>6} {'Time':>6}")
print(f"{'-'*15} {'-'*8} {'-'*7} {'-'*6} {'-'*6}")
for r in results:
    print(f"hd{r['hidden_dim']}_nb{r['n_blocks']:<7} {r['params']:>8,} {r['best_f1']:>7.4f} {r['best_epoch']:>6} {r['time_s']:>5}s")
