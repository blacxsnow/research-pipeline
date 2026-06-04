#!/usr/bin/env python3
"""
AUDIT-TRAIN-011: Unified R-Peak Detection — Multi-Dataset Training
Trains a single ResNet1D hd32_nb4 on MITDB+QTDB+INCART+LUDB with
explicit 16/16/16/16 per-batch balanced sampling.
"""
import sys, os, time, json, gc
sys.path.insert(0, '/home/workspace/nexus/assisted-projects/multi-ecg')

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.data import ConcatDataset
import traceback

from src.models.rpeak_detector import RPeakDetector
from src.training.rpeak_training import RPeakDataset, compute_loss, compute_metrics
from src.training.target_generator import RPeakTargetConfig
from src.data.datasets.mitdb_loader import load_record as load_mitdb
from src.data.datasets.ludb_loader import load_record as load_ludb
from src.data.datasets.qtdb_loader import load_record as load_qtdb
from src.data.datasets.incart_loader import load_record as load_incart
from src.data.patient_split import PatientLevelRandom

CKPT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/checkpoints"
OUT_DIR  = "/home/workspace/nexus/assisted-projects/multi-ecg/results"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
N_EPOCHS = 40
EARLY_STOP = 10
BATCH_SIZE = 64
PER_DS_BATCH = 16  # 16 windows from each dataset per batch
WINDOW_SIZE = 256
LR = 1e-3
THRESHOLD = 0.3
STRIDE = 4

# ── Dataset Configs ──
DATASET_CFGS = {
    "MITDB": {
        "load_fn": load_mitdb,
        "records": [f"{i}" for i in [100,101,102,103,104,105,106,107,108,109,
                                      111,112,113,114,115,116,117,118,119,
                                      121,122,123,124,200,201,202,203,205,
                                      207,208,209,210,212,213,214,215,217,
                                      219,220,221,222,223,228,230,231,232,233,234]],
        "fs": 360,
        "lead": "MLII",
    },
    "QTDB": {
        "load_fn": load_qtdb,
        "records": sorted([f.replace('.hea','')
                           for f in os.listdir("/home/workspace/nexus/assisted-projects/multi-ecg/database/qtdb")
                           if f.endswith('.hea')]),
        "fs": 250,
        "lead": "MLII",
    },
    "INCART": {
        "load_fn": load_incart,
        "records": [f"I{i:02d}" for i in range(1, 76)],
        "fs": 257,
        "lead": "II",
    },
    "LUDB": {
        "load_fn": load_ludb,
        "records": [str(i) for i in range(1, 201)],
        "fs": 500,
        "lead": "ii",
    },
}


# ══════════════════════════════════════════════════════════════════════
# BALANCED BATCH SAMPLER
# ══════════════════════════════════════════════════════════════════════
class BalancedBatchSampler(Sampler):
    """Yields index batches with PER_DS_BATCH samples from each sub-dataset."""

    def __init__(self, dataset_sizes: list[int], per_ds: int, batch_size: int):
        """
        dataset_sizes: list of lengths for each sub-dataset in ConcatDataset order
        per_ds: number of samples per dataset per batch (e.g. 16)
        batch_size: total batch size (e.g. 64)
        """
        self.dataset_sizes = dataset_sizes
        self.per_ds = per_ds
        self.batch_size = batch_size
        self.n_datasets = len(dataset_sizes)

        # Build per-dataset index pools
        self.pools = []
        offset = 0
        for sz in dataset_sizes:
            self.pools.append(list(range(offset, offset + sz)))
            offset += sz

        # Compute number of full batches (limited by smallest dataset)
        self.n_batches = min(sz // per_ds for sz in dataset_sizes)
        self._rng = np.random.RandomState(SEED)

    def __iter__(self):
        # Shuffle each pool
        shuffled = []
        for pool in self.pools:
            p = pool.copy()
            self._rng.shuffle(p)
            shuffled.append(p)

        for _ in range(self.n_batches):
            batch = []
            for ds_pool in shuffled:
                batch.extend(ds_pool[:self.per_ds])
                # Rotate: move used items to end
                ds_pool[:] = ds_pool[self.per_ds:] + ds_pool[:self.per_ds]
            yield batch

    def __len__(self):
        return self.n_batches


# ══════════════════════════════════════════════════════════════════════
# LOAD AND SPLIT
# ══════════════════════════════════════════════════════════════════════
def load_dataset(ds_name, cfg):
    """Load all records for a dataset, return list of ECGRecord."""
    records = []
    fails = 0
    for rid in cfg["records"]:
        try:
            r = cfg["load_fn"](rid)
            if r.r_peaks and any(len(v) > 0 for v in r.r_peaks.values()):
                records.append(r)
            else:
                fails += 1
        except Exception:
            fails += 1
    print(f"  {ds_name}: loaded {len(records)} records ({fails} failed)")
    return records


def patient_split(records, ds_name, seed=SEED):
    """Patient-level 70/15/15 split. Returns (train, val, test) lists of ECGRecord."""
    patient_ids = [r.record_id for r in records]
    strategy = PatientLevelRandom(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=seed)
    splits = strategy.split(patient_ids, patient_ids)
    id_set = {r.record_id: r for r in records}
    train = [id_set[rid] for rid in splits['train'] if rid in id_set]
    val   = [id_set[rid] for rid in splits['val']   if rid in id_set]
    test  = [id_set[rid] for rid in splits['test']  if rid in id_set]
    return train, val, test


# ══════════════════════════════════════════════════════════════════════
# SLIDING WINDOW INFERENCE (BATCHED)
# ══════════════════════════════════════════════════════════════════════
def sliding_window_inference(signal, model, fs=360, threshold=0.3):
    from scipy.signal import find_peaks as _find_peaks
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


def evaluate_on_dataset(model, records, ds_name, fs, threshold=THRESHOLD):
    """Evaluate model on a list of records. Returns per-record metrics and aggregate."""
    tol = int(fs * 0.075)  # 75ms tolerance
    per_record = []
    for rec in records:
        sig = rec.signal[rec.metadata.lead_names.index(rec.metadata.primary_lead)]
        ann = np.array(rec.r_peaks[rec.metadata.primary_lead])
        if len(ann) == 0:
            continue
        pred = sliding_window_inference(sig, model, fs=fs, threshold=threshold)
        m = calc_f1(pred, ann, tol)
        m['record_id'] = rec.record_id
        m['n_gt'] = len(ann)
        m['n_pred'] = len(pred)
        per_record.append(m)

    if not per_record:
        return {'f1': 0, 'precision': 0, 'recall': 0, 'tp': 0, 'fp': 0, 'fn': 0,
                'n_records': 0, 'per_record': []}

    total_tp = sum(r['tp'] for r in per_record)
    total_fp = sum(r['fp'] for r in per_record)
    total_fn = sum(r['fn'] for r in per_record)
    n_det = total_tp + total_fp
    n_gt = total_tp + total_fn
    agg_p = total_tp / n_det if n_det > 0 else 0
    agg_r = total_tp / n_gt if n_gt > 0 else 0
    agg_f1 = 2 * agg_p * agg_r / (agg_p + agg_r) if (agg_p + agg_r) > 0 else 0

    return {
        'f1': round(agg_f1, 4),
        'precision': round(agg_p, 4),
        'recall': round(agg_r, 4),
        'tp': total_tp, 'fp': total_fp, 'fn': total_fn,
        'n_records': len(per_record),
        'per_record': per_record,
    }


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════
def main():
    t_start = time.time()

    print("=" * 70, flush=True)
    print("AUDIT-TRAIN-011: Unified R-Peak Detection", flush=True)
    print("=" * 70, flush=True)
    print(f"Device: {DEVICE}", flush=True)
    print(f"Config: {N_EPOCHS} epochs, early_stop={EARLY_STOP}, batch={BATCH_SIZE}, "
          f"per_ds={PER_DS_BATCH}, lr={LR}, window={WINDOW_SIZE}, stride={STRIDE}, threshold={THRESHOLD}", flush=True)

    # ── 1. Load all datasets ──
    print("\n── Loading datasets ──", flush=True)
    all_records = {}
    for ds_name, cfg in DATASET_CFGS.items():
        all_records[ds_name] = load_dataset(ds_name, cfg)

    # ── 2. Patient-level split each dataset ──
    print("\n── Patient-level splits ──", flush=True)
    splits = {}
    for ds_name in DATASET_CFGS:
        train, val, test = patient_split(all_records[ds_name], ds_name)
        splits[ds_name] = {'train': train, 'val': val, 'test': test}
        print(f"  {ds_name}: train={len(train)}, val={len(val)}, test={len(test)}", flush=True)

    # ── 3. Build per-dataset RPeakDatasets ──
    print("\n── Building window datasets ──", flush=True)
    ds_train = {}
    ds_val = {}
    for ds_name in DATASET_CFGS:
        ds_train[ds_name] = RPeakDataset(
            splits[ds_name]['train'], window_size=WINDOW_SIZE,
            augment=False, random_offset=True,
        )
        ds_val[ds_name] = RPeakDataset(
            splits[ds_name]['val'], window_size=WINDOW_SIZE,
            augment=False, random_offset=False,
        )
        print(f"  {ds_name}: train_windows={len(ds_train[ds_name])}, val_windows={len(ds_val[ds_name])}", flush=True)

    # ── 4. Concatenate for training ──
    all_train_datasets = [ds_train[ds_name] for ds_name in DATASET_CFGS]
    concat_train = ConcatDataset(all_train_datasets)
    all_val_datasets = [ds_val[ds_name] for ds_name in DATASET_CFGS]
    concat_val = ConcatDataset(all_val_datasets)

    train_sizes = [len(ds_train[ds_name]) for ds_name in DATASET_CFGS]
    print(f"\n  Total train windows: {len(concat_train)}", flush=True)
    print(f"  Per-dataset sizes: {dict(zip(DATASET_CFGS.keys(), train_sizes))}", flush=True)
    print(f"  Total val windows: {len(concat_val)}", flush=True)

    # ── 5. Balanced batch sampler ──
    sampler = BalancedBatchSampler(train_sizes, per_ds=PER_DS_BATCH, batch_size=BATCH_SIZE)
    print(f"  Batches per epoch: {len(sampler)}", flush=True)

    train_loader = DataLoader(concat_train, batch_sampler=sampler, num_workers=0)
    val_loader = DataLoader(concat_val, batch_size=256, shuffle=False, num_workers=0)

    # ── 6. Model ──
    model = RPeakDetector(encoder="resnet").to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Model params: {n_params:,}", flush=True)

    # ── 7. Training loop ──
    ckpt_path = os.path.join(CKPT_DIR, "rpeak_unified_resnet_random_offset.pt")
    best_f1 = 0.0
    best_epoch = 0
    patience = 0
    history = []

    print(f"\n── Training ──", flush=True)
    for epoch in range(N_EPOCHS):
        t_ep = time.time()

        # Train
        model.train()
        train_loss = 0.0
        n_batches = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = compute_loss(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            n_batches += 1

        # Validate
        model.eval()
        all_p, all_t = [], []
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                pred = model(x)
                val_loss += compute_loss(pred, y).item()
                all_p.append(pred.cpu().numpy())
                all_t.append(y.cpu().numpy())

        # Compute aggregate val metrics (using first dataset's fs as proxy — val is just for early stopping)
        m = compute_metrics(np.concatenate(all_p), np.concatenate(all_t), fs=360)
        ep_time = time.time() - t_ep
        avg_train_loss = train_loss / max(n_batches, 1)
        avg_val_loss = val_loss / max(len(val_loader), 1)

        # Early stopping on centered val F1
        if m['f1'] > best_f1:
            best_f1 = m['f1']
            best_epoch = epoch + 1
            patience = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience += 1

        history.append({
            'epoch': epoch + 1,
            'train_loss': round(avg_train_loss, 6),
            'val_loss': round(avg_val_loss, 6),
            'val_f1': round(m['f1'], 4),
            'time_s': round(ep_time),
        })

        if epoch % 5 == 0 or epoch == N_EPOCHS - 1 or m['f1'] == best_f1:
            print(f"  Epoch {epoch+1:2d} [{ep_time:.0f}s] "
                  f"train_loss={avg_train_loss:.4f} val_loss={avg_val_loss:.4f} "
                  f"val_f1={m['f1']:.4f}{'*' if m['f1'] == best_f1 else ''}", flush=True)

        if patience >= EARLY_STOP:
            print(f"  Early stop at epoch {epoch+1}", flush=True)
            break

    train_time = time.time() - t_start
    print(f"\n  Training complete: best_val_f1={best_f1:.4f} @ epoch {best_epoch} [{train_time:.0f}s]", flush=True)

    # ── 8. Load best and evaluate on all test splits ──
    print(f"\n── Evaluation: Test Splits (Sliding Window) ──", flush=True)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.eval()

    eval_results = {}
    for ds_name in DATASET_CFGS:
        fs = DATASET_CFGS[ds_name]["fs"]
        test_records = splits[ds_name]['test']
        print(f"\n  {ds_name} (test_split, {len(test_records)} records, fs={fs})...", flush=True)
        result = evaluate_on_dataset(model, test_records, ds_name, fs)
        eval_results[ds_name] = result
        print(f"    F1={result['f1']:.4f} P={result['precision']:.4f} R={result['recall']:.4f} "
              f"TP={result['tp']} FP={result['fp']} FN={result['fn']} [{result['n_records']} records]", flush=True)
        gc.collect()

    # ── 9. Evaluate on ALL records (same as transfer audit) ──
    print(f"\n── Evaluation: All Records ──", flush=True)
    eval_all = {}
    for ds_name in DATASET_CFGS:
        fs = DATASET_CFGS[ds_name]["fs"]
        all_recs = all_records[ds_name]
        print(f"\n  {ds_name} (all_records, {len(all_recs)} records, fs={fs})...", flush=True)
        result = evaluate_on_dataset(model, all_recs, ds_name, fs)
        eval_all[ds_name] = result
        print(f"    F1={result['f1']:.4f} P={result['precision']:.4f} R={result['recall']:.4f} "
              f"TP={result['tp']} FP={result['fp']} FN={result['fn']} [{result['n_records']} records]", flush=True)
        gc.collect()

    # ── 10. Load specialized checkpoints for comparison ──
    print(f"\n── Loading Specialized Models for Comparison ──", flush=True)
    specialized_eval = {}
    for ds_name in DATASET_CFGS:
        ckpt_name = f"rpeak_{ds_name.lower()}_resnet_random_offset.pt"
        spec_ckpt = os.path.join(CKPT_DIR, ckpt_name)
        if not os.path.exists(spec_ckpt):
            print(f"  {ds_name}: checkpoint not found, skipping", flush=True)
            continue
        spec_model = RPeakDetector(encoder="resnet").to(DEVICE)
        spec_model.load_state_dict(torch.load(spec_ckpt, map_location=DEVICE, weights_only=True))
        spec_model.eval()
        fs = DATASET_CFGS[ds_name]["fs"]
        test_records = splits[ds_name]['test']
        print(f"  {ds_name} specialized (test_split, {len(test_records)} records)...", flush=True)
        result = evaluate_on_dataset(spec_model, test_records, ds_name, fs)
        specialized_eval[ds_name] = result
        print(f"    F1={result['f1']:.4f} TP={result['tp']} FP={result['fp']} FN={result['fn']}", flush=True)
        del spec_model
        gc.collect()

    # ── 11. Delta table ──
    print(f"\n── Unified vs Specialized Delta ──", flush=True)
    delta = {}
    for ds_name in DATASET_CFGS:
        unified_f1 = eval_results.get(ds_name, {}).get('f1', 0)
        spec_f1 = specialized_eval.get(ds_name, {}).get('f1', 0)
        d = unified_f1 - spec_f1
        delta[ds_name] = {
            'unified_f1': unified_f1,
            'specialized_f1': spec_f1,
            'delta': round(d, 4),
            'pass': abs(d) <= 0.02,
        }
        status = "PASS" if delta[ds_name]['pass'] else "FAIL"
        print(f"  {ds_name}: unified={unified_f1:.4f}  specialized={spec_f1:.4f}  "
              f"delta={d:+.4f}  [{status}]", flush=True)

    # ── 12. Save checkpoint (already saved during training) ──
    total_time = time.time() - t_start
    print(f"\n  Checkpoint: {ckpt_path}", flush=True)
    print(f"  Total time: {total_time/60:.1f} min", flush=True)

    # ── 13. Save results JSON ──
    results = {
        "metadata": {
            "architecture": "ResNet1D hd32_nb4",
            "training_datasets": list(DATASET_CFGS.keys()),
            "n_epochs": N_EPOCHS,
            "best_epoch": best_epoch,
            "early_stop": EARLY_STOP,
            "batch_size": BATCH_SIZE,
            "per_ds_batch": PER_DS_BATCH,
            "lr": LR,
            "window": WINDOW_SIZE,
            "stride": STRIDE,
            "threshold": THRESHOLD,
            "normalization": "per-window z-score",
            "augment": False,
            "random_offset": True,
            "sampling": "balanced_16_per_ds",
            "device": str(DEVICE),
            "n_params": n_params,
        },
        "training": {
            "best_val_f1": round(best_f1, 4),
            "history": history,
        },
        "evaluation": {
            "test_split": eval_results,
            "all_records": eval_all,
        },
        "specialized": {
            ds: {k: v for k, v in m.items() if k != 'per_record'}
            for ds, m in specialized_eval.items()
        },
        "delta": delta,
    }

    json_path = os.path.join(OUT_DIR, "audit_train_011.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results: {json_path}", flush=True)

    # ── 14. Summary table ──
    print(f"\n{'='*70}", flush=True)
    print("UNIFIED vs SPECIALIZED (Test Split)", flush=True)
    print(f"{'='*70}", flush=True)
    header = f"{'Dataset':8s} | {'Unified':>8s} | {'Specialized':>11s} | {'Delta':>8s} | {'Status':>6s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for ds_name in DATASET_CFGS:
        d = delta[ds_name]
        status = "PASS" if d['pass'] else "FAIL"
        print(f"{ds_name:8s} | {d['unified_f1']:8.4f} | {d['specialized_f1']:11.4f} | "
              f"{d['delta']:+8.4f} | {status:>6s}", flush=True)

    all_pass = all(d['pass'] for d in delta.values())
    print(f"\nOverall: {'ALL PASS' if all_pass else 'SOME FAILURES'}", flush=True)

    return results


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        tb = traceback.format_exc()
        print(f"\nFATAL ERROR: {e}", flush=True)
        print(tb, flush=True)
        sys.exit(1)
