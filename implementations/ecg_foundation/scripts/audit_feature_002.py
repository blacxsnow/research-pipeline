#!/usr/bin/env python3
"""
AUDIT-FEATURE-002: Probe Classifier Comparison
5 probes testing what the unified model's embeddings encode.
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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.decomposition import PCA

CKPT_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/checkpoints/rpeak_unified_resnet_random_offset.pt"
OUT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
N_SAMPLES = 1000
WINDOW_SIZE = 256

DATASET_CFGS = {
    "MITDB": {"load_fn": load_mitdb, "records": [f"{i}" for i in [100,101,102,103,104,105,106,107,108,109,
        111,112,113,114,115,116,117,118,119,121,122,123,124,200,201,202,203,205,
        207,208,209,210,212,213,214,215,217,219,220,221,222,223,228,230,231,232,233,234]],
        "fs": 360},
    "QTDB": {"load_fn": load_qtdb, "records": sorted([f.replace('.hea','')
        for f in os.listdir("/home/workspace/nexus/assisted-projects/multi-ecg/database/qtdb") if f.endswith('.hea')]),
        "fs": 250},
    "INCART": {"load_fn": load_incart, "records": [f"I{i:02d}" for i in range(1, 76)],
        "fs": 257},
    "LUDB": {"load_fn": load_ludb, "records": [str(i) for i in range(1, 201)],
        "fs": 500},
}

# Lead family mapping for probe 5
LIMB_LEADS = {'I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'MLII', 'ii'}
PRECORDIAL_LEADS = {'V1', 'V2', 'V3', 'V4', 'V5', 'V6'}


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


def extract_embeddings(model, windows, batch_size=256):
    embeddings = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch = torch.tensor(windows[i:i+batch_size]).unsqueeze(1).to(DEVICE)
            feat = model.get_features(batch)
            flat = feat.cpu().numpy().reshape(feat.shape[0], -1)
            embeddings.append(flat)
    return np.concatenate(embeddings)


def sample_windows_standard(records, n_pos, n_neg, rng):
    """Standard per-window z-score normalization (probe 1, 3, 4)."""
    pos_windows, neg_windows = [], []
    all_sigs = [(rec.signal[rec.metadata.lead_names.index(rec.metadata.primary_lead)],
                 rec.r_peaks.get(rec.metadata.primary_lead, np.array([])))
                for rec in records]
    while len(pos_windows) < n_pos:
        sig, ann = all_sigs[rng.randint(0, len(all_sigs))]
        if len(ann) == 0: continue
        peak = ann[rng.randint(0, len(ann))]
        half = WINDOW_SIZE // 2
        s = int(peak) - half
        if s < 0 or s + WINDOW_SIZE >= len(sig): continue
        w = sig[s:s+WINDOW_SIZE].copy().astype(np.float32)
        w = (w - w.mean()) / (w.std() + 1e-8)
        pos_windows.append(w)
    while len(neg_windows) < n_neg:
        sig, ann = all_sigs[rng.randint(0, len(all_sigs))]
        pos = rng.randint(WINDOW_SIZE // 2, len(sig) - WINDOW_SIZE // 2)
        if len(ann) > 0:
            nearby = ann[(ann >= pos - WINDOW_SIZE // 4) & (ann < pos + WINDOW_SIZE // 4)]
            if len(nearby) > 0: continue
        s = pos - WINDOW_SIZE // 2
        w = sig[s:s+WINDOW_SIZE].copy().astype(np.float32)
        w = (w - w.mean()) / (w.std() + 1e-8)
        neg_windows.append(w)
    return np.array(pos_windows), np.array(neg_windows)


def sample_windows_record_whitened(records, n_pos, n_neg, rng):
    """Record-level z-score normalization (probe 2)."""
    pos_windows, neg_windows = [], []
    all_sigs = []
    for rec in records:
        sig = rec.signal[rec.metadata.lead_names.index(rec.metadata.primary_lead)].copy().astype(np.float32)
        mean, std = sig.mean(), sig.std() + 1e-8
        sig = (sig - mean) / std
        ann = rec.r_peaks.get(rec.metadata.primary_lead, np.array([]))
        all_sigs.append((sig, ann))
    while len(pos_windows) < n_pos:
        sig, ann = all_sigs[rng.randint(0, len(all_sigs))]
        if len(ann) == 0: continue
        peak = ann[rng.randint(0, len(ann))]
        half = WINDOW_SIZE // 2
        s = int(peak) - half
        if s < 0 or s + WINDOW_SIZE >= len(sig): continue
        w = sig[s:s+WINDOW_SIZE].copy()
        pos_windows.append(w)
    while len(neg_windows) < n_neg:
        sig, ann = all_sigs[rng.randint(0, len(all_sigs))]
        pos = rng.randint(WINDOW_SIZE // 2, len(sig) - WINDOW_SIZE // 2)
        if len(ann) > 0:
            nearby = ann[(ann >= pos - WINDOW_SIZE // 4) & (ann < pos + WINDOW_SIZE // 4)]
            if len(nearby) > 0: continue
        s = pos - WINDOW_SIZE // 2
        w = sig[s:s+WINDOW_SIZE].copy()
        neg_windows.append(w)
    return np.array(pos_windows), np.array(neg_windows)


def sample_windows_multi_lead(records, n_per_lead, rng):
    """Sample windows from non-primary leads for probe 5."""
    lead_data = {}  # lead_name -> list of (signal, ann)
    for rec in records:
        for lead in rec.metadata.lead_names:
            if lead == rec.metadata.primary_lead:
                continue
            family = "limb" if lead in LIMB_LEADS else "precordial" if lead in PRECORDIAL_LEADS else None
            if family is None:
                continue
            idx = rec.metadata.lead_names.index(lead)
            sig = rec.signal[idx]
            ann = rec.r_peaks.get(lead, np.array([])) if rec.r_peaks else np.array([])
            if family not in lead_data:
                lead_data[family] = []
            lead_data[family].append((sig, ann))

    windows = []
    labels = []
    for family, data_list in lead_data.items():
        count = 0
        while count < n_per_lead:
            sig, ann = data_list[rng.randint(0, len(data_list))]
            if len(ann) == 0:
                continue
            peak = ann[rng.randint(0, len(ann))]
            half = WINDOW_SIZE // 2
            s = int(peak) - half
            if s < 0 or s + WINDOW_SIZE >= len(sig):
                continue
            w = sig[s:s+WINDOW_SIZE].copy().astype(np.float32)
            w = (w - w.mean()) / (w.std() + 1e-8)
            windows.append(w)
            labels.append(family)
            count += 1
    return np.array(windows), np.array(labels)


def run_probe(name, embeddings, labels, n_folds=5):
    """Run logistic regression probe with n-fold CV. PCA to 50 dims first."""
    pca = PCA(n_components=50, random_state=SEED)
    emb_reduced = pca.fit_transform(embeddings)
    var_explained = pca.explained_variance_ratio_.sum()
    clf = LogisticRegression(max_iter=5000, random_state=SEED)
    scores = cross_val_score(clf, emb_reduced, labels, cv=n_folds, scoring='accuracy')
    return {
        "accuracy_mean": round(float(scores.mean()), 4),
        "accuracy_std": round(float(scores.std()), 4),
        "per_fold": [round(float(s), 4) for s in scores],
        "n_samples": len(labels),
        "n_classes": len(set(labels)),
        "pca_var_explained": round(float(var_explained), 4),
    }


def main():
    t_start = time.time()
    print("=" * 70, flush=True)
    print("AUDIT-FEATURE-002: Probe Classifier Comparison", flush=True)
    print("=" * 70, flush=True)

    model = RPeakDetector(encoder="resnet").to(DEVICE)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    rng = np.random.RandomState(SEED)

    # Load test splits
    print("\n── Loading test splits ──", flush=True)
    test_splits = {}
    for ds_name in DATASET_CFGS:
        test_splits[ds_name] = get_test_records(ds_name)
        print(f"  {ds_name}: {len(test_splits[ds_name])} records", flush=True)

    # ── Probe 1: Dataset ID (standard per-window z-score) ──
    print("\n── Probe 1: Dataset ID (standard) ──", flush=True)
    all_emb, all_ds = [], []
    for ds_name in DATASET_CFGS:
        pos, neg = sample_windows_standard(test_splits[ds_name], N_SAMPLES, N_SAMPLES, rng)
        emb = extract_embeddings(model, np.concatenate([pos, neg]))
        all_emb.append(emb)
        all_ds.extend([ds_name] * len(emb))
        print(f"  {ds_name}: {len(emb)} embeddings", flush=True)
        del pos, neg; gc.collect()
    emb1 = np.concatenate(all_emb)
    probe1 = run_probe("Dataset ID (standard)", emb1, np.array(all_ds))
    print(f"  Accuracy: {probe1['accuracy_mean']:.4f} ± {probe1['accuracy_std']:.4f}", flush=True)

    # ── Probe 2: Dataset ID (record-whitened) ──
    print("\n── Probe 2: Dataset ID (record-whitened) ──", flush=True)
    all_emb2, all_ds2 = [], []
    for ds_name in DATASET_CFGS:
        pos, neg = sample_windows_record_whitened(test_splits[ds_name], N_SAMPLES, N_SAMPLES, rng)
        emb = extract_embeddings(model, np.concatenate([pos, neg]))
        all_emb2.append(emb)
        all_ds2.extend([ds_name] * len(emb))
        print(f"  {ds_name}: {len(emb)} embeddings", flush=True)
        del pos, neg; gc.collect()
    emb2 = np.concatenate(all_emb2)
    probe2 = run_probe("Dataset ID (record-whitened)", emb2, np.array(all_ds2))
    print(f"  Accuracy: {probe2['accuracy_mean']:.4f} ± {probe2['accuracy_std']:.4f}", flush=True)
    print(f"  Delta from probe1: {probe2['accuracy_mean'] - probe1['accuracy_mean']:+.4f}", flush=True)

    # ── Probe 3: Sampling Rate ──
    print("\n── Probe 3: Sampling Rate ──", flush=True)
    fs_map = {"MITDB": 360, "QTDB": 250, "INCART": 257, "LUDB": 500}
    all_fs = [fs_map[ds] for ds in all_ds]
    probe3 = run_probe("Sampling Rate", emb1, np.array(all_fs))
    print(f"  Accuracy: {probe3['accuracy_mean']:.4f} ± {probe3['accuracy_std']:.4f}", flush=True)

    # ── Probe 4: R-peak presence (reuse from probe 1) ──
    print("\n── Probe 4: R-peak Presence ──", flush=True)
    all_class = np.array([1] * (N_SAMPLES * 4) + [0] * (N_SAMPLES * 4))
    probe4 = run_probe("R-peak Presence", emb1, all_class)
    print(f"  Accuracy: {probe4['accuracy_mean']:.4f} ± {probe4['accuracy_std']:.4f}", flush=True)

    # ── Probe 5: Lead Family ──
    print("\n── Probe 5: Lead Family ──", flush=True)
    all_emb5, all_fam = [], []
    for ds_name in ["MITDB", "INCART", "QTDB"]:
        wins, fams = sample_windows_multi_lead(test_splits[ds_name], 500, rng)
        if len(wins) > 0:
            emb = extract_embeddings(model, wins)
            all_emb5.append(emb)
            all_fam.extend(fams)
            print(f"  {ds_name}: {len(emb)} embeddings ({', '.join(set(fams))})", flush=True)
        del wins; gc.collect()
    if all_emb5:
        emb5 = np.concatenate(all_emb5)
        probe5 = run_probe("Lead Family", emb5, np.array(all_fam))
        print(f"  Accuracy: {probe5['accuracy_mean']:.4f} ± {probe5['accuracy_std']:.4f}", flush=True)
    else:
        probe5 = {"accuracy_mean": 0, "accuracy_std": 0, "per_fold": [], "n_samples": 0, "n_classes": 0}
        print("  No multi-lead data available", flush=True)

    # ── Summary ──
    print(f"\n{'='*70}", flush=True)
    print("PROBE COMPARISON SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)
    probes = {
        "probe1_dataset_id_standard": probe1,
        "probe2_dataset_id_record_whitened": probe2,
        "probe3_sampling_rate": probe3,
        "probe4_rpeak_presence": probe4,
        "probe5_lead_family": probe5,
    }
    for name, p in probes.items():
        print(f"  {name}: {p['accuracy_mean']:.4f} ± {p['accuracy_std']:.4f} "
              f"(n={p['n_samples']}, classes={p['n_classes']})", flush=True)

    random_baseline = 1 / 4
    print(f"\n  Random baseline (4 classes): {random_baseline:.4f}", flush=True)
    print(f"  Probe 1 leakage: {probe1['accuracy_mean'] > 0.35}", flush=True)
    record_whitened_delta = probe2['accuracy_mean'] - probe1['accuracy_mean']
    print(f"  Record-whitening effect: {record_whitened_delta:+.4f}", flush=True)
    if abs(record_whitened_delta) < 0.05:
        print(f"  → Dataset identity survives record-level normalization (morphological encoding)", flush=True)
    elif record_whitened_delta < -0.15:
        print(f"  → Per-window statistics were driving dataset leakage", flush=True)
    else:
        print(f"  → Mixed: both per-window stats and morphology contribute", flush=True)

    results = {
        "metadata": {
            "architecture": "ResNet1D hd32_nb4",
            "checkpoint": CKPT_PATH,
            "n_samples_per_class": N_SAMPLES,
            "device": str(DEVICE),
        },
        "probes": probes,
        "analysis": {
            "random_baseline_4class": round(random_baseline, 4),
            "probe1_leakage": bool(probe1['accuracy_mean'] > 0.35),
            "record_whitening_delta": round(float(record_whitened_delta), 4),
            "record_whitening_interpretation": (
                "morphological_encoding" if abs(record_whitened_delta) < 0.05
                else "per_window_stats" if record_whitened_delta < -0.15
                else "mixed"
            ),
        },
    }
    json_path = os.path.join(OUT_DIR, "audit_feature_002.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results: {json_path}", flush=True)
    print(f"  Total time: {(time.time() - t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
