#!/usr/bin/env python3
"""Retrain LUDB only with corrected symbol-based R-peak extraction."""
import sys, os, time, json
sys.path.insert(0, '/home/workspace/nexus/assisted-projects/multi-ecg')

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.rpeak_detector import RPeakDetector
from src.training.rpeak_training import RPeakDataset, compute_loss, compute_metrics
from src.data.datasets.ludb_loader import load_record as load_ludb

CKPT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/checkpoints"
OUT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/results"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
N_EPOCHS = 40
BATCH_SIZE = 64
WINDOW_SIZE = 256

print(f"Device: {DEVICE}")
print(f"Training LUDB with corrected symbol-based R-peak extraction")

records = []
for i in range(1, 201):
    try:
        r = load_ludb(str(i))
        if r.r_peaks and any(len(v) > 0 for v in r.r_peaks.values()):
            records.append(r)
    except Exception as e:
        print(f"  Skip record {i}: {e}")
print(f"Loaded {len(records)} records")

np.random.seed(SEED)
indices = np.random.permutation(len(records))
n_train = int(len(records) * 0.7)
n_val = int(len(records) * 0.15)
train_recs = [records[i] for i in indices[:n_train]]
val_recs = [records[i] for i in indices[n_train:n_train+n_val]]
test_recs = [records[i] for i in indices[n_train+n_val:]]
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
ckpt_path = os.path.join(CKPT_DIR, 'rpeak_ludb_resnet_random_offset.pt')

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

    m = compute_metrics(np.concatenate(all_p), np.concatenate(all_t), fs=500)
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
        print(f"  Early stopping at epoch {epoch+1}")
        break

print(f"\nBest val F1: {best_f1:.4f} at epoch {best_epoch}")


def sliding_window_inference(signal, model, window_size=256, stride=128, threshold=0.4):
    n_samples = len(signal)
    all_peaks = []
    for s in range(0, n_samples - window_size + 1, stride):
        w = signal[s:s+window_size].astype(np.float32)
        w = (w - w.mean()) / (w.std() + 1e-8)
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


def calc_f1(detected, true, tol=50):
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


model.load_state_dict(torch.load(ckpt_path, weights_only=True))
model.eval()

print(f"\nSliding-window benchmark (threshold=0.4):")
test_results = []
for rec in test_recs:
    sig = rec.signal[rec.metadata.lead_names.index(rec.metadata.primary_lead)]
    true_peaks = rec.r_peaks.get(rec.metadata.primary_lead, np.array([]))
    if len(true_peaks) == 0:
        continue
    det = sliding_window_inference(sig, model, threshold=0.4)
    m = calc_f1(det, true_peaks, tol=50)
    test_results.append(m)

avg_f1 = np.mean([r['f1'] for r in test_results])
avg_p = np.mean([r['precision'] for r in test_results])
avg_r = np.mean([r['recall'] for r in test_results])
total_tp = sum(r['tp'] for r in test_results)
total_fp = sum(r['fp'] for r in test_results)
total_fn = sum(r['fn'] for r in test_results)
print(f"  Test F1={avg_f1:.4f} P={avg_p:.4f} R={avg_r:.4f} (TP={total_tp} FP={total_fp} FN={total_fn})")

result = {
    'dataset': 'LUDB',
    'checkpoint': ckpt_path,
    'best_val_f1': best_f1,
    'best_epoch': best_epoch,
    'test_f1': avg_f1,
    'test_precision': avg_p,
    'test_recall': avg_r,
    'threshold': 0.4,
    'window': WINDOW_SIZE,
}
with open(os.path.join(OUT_DIR, 'retrain_ludb_corrected.json'), 'w') as f:
    json.dump(result, f, indent=2)
print(f"Saved results to retrain_ludb_corrected.json")
