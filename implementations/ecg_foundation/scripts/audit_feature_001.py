#!/usr/bin/env python3
"""
AUDIT-FEATURE-001: Embedding Visualization + Dataset-ID Probe
Extracts bottleneck embeddings from the unified R-peak model,
visualizes with PCA/UMAP, and tests if dataset identity leaks into embeddings.
"""
import sys, os, time, json, gc
sys.path.insert(0, '/home/workspace/nexus/assisted-projects/multi-ecg')

import numpy as np
import torch
from torch.utils.data import DataLoader
from src.models.rpeak_detector import RPeakDetector
from src.training.rpeak_training import RPeakDataset
from src.data.datasets.mitdb_loader import load_record as load_mitdb
from src.data.datasets.ludb_loader import load_record as load_ludb
from src.data.datasets.qtdb_loader import load_record as load_qtdb
from src.data.datasets.incart_loader import load_record as load_incart
from src.data.patient_split import PatientLevelRandom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import silhouette_score
import umap

OUT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/results/audit_feature_001"
CKPT_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/checkpoints/rpeak_unified_resnet_random_offset.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
N_SAMPLES_PER_CLASS = 1000
WINDOW_SIZE = 256

DATASET_CFGS = {
    "MITDB": {"load_fn": load_mitdb, "records": [f"{i}" for i in [100,101,102,103,104,105,106,107,108,109,
        111,112,113,114,115,116,117,118,119,121,122,123,124,200,201,202,203,205,
        207,208,209,210,212,213,214,215,217,219,220,221,222,223,228,230,231,232,233,234]]},
    "QTDB": {"load_fn": load_qtdb, "records": sorted([f.replace('.hea','')
        for f in os.listdir("/home/workspace/nexus/assisted-projects/multi-ecg/database/qtdb") if f.endswith('.hea')])},
    "INCART": {"load_fn": load_incart, "records": [f"I{i:02d}" for i in range(1, 76)]},
    "LUDB": {"load_fn": load_ludb, "records": [str(i) for i in range(1, 201)]},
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


def sample_windows(records, n_pos, n_neg, rng):
    """Sample positive (R-peak centered) and negative (no R-peak) windows."""
    pos_windows, neg_windows = [], []
    all_signals = []

    for rec in records:
        lead_idx = rec.metadata.lead_names.index(rec.metadata.primary_lead)
        sig = rec.signal[lead_idx]
        all_signals.append((sig, rec.r_peaks.get(rec.metadata.primary_lead, np.array([])), rec.record_id))

    # Sample positive windows (centered on R-peak)
    total_peaks = sum(len(ann) for _, ann, _ in all_signals if len(ann) > 0)
    while len(pos_windows) < n_pos:
        sig, ann, rid = all_signals[rng.randint(0, len(all_signals))]
        if len(ann) == 0:
            continue
        peak = ann[rng.randint(0, len(ann))]
        half = WINDOW_SIZE // 2
        start = int(peak) - half
        end = start + WINDOW_SIZE
        if start < 0 or end >= len(sig):
            continue
        w = sig[start:end].copy().astype(np.float32)
        w = (w - w.mean()) / (w.std() + 1e-8)
        pos_windows.append(w)

    # Sample negative windows (no R-peak within ±window/4)
    while len(neg_windows) < n_neg:
        sig, ann, rid = all_signals[rng.randint(0, len(all_signals))]
        pos = rng.randint(WINDOW_SIZE // 2, len(sig) - WINDOW_SIZE // 2)
        if len(ann) > 0:
            nearby = ann[(ann >= pos - WINDOW_SIZE // 4) & (ann < pos + WINDOW_SIZE // 4)]
            if len(nearby) > 0:
                continue
        start = pos - WINDOW_SIZE // 2
        end = pos + WINDOW_SIZE // 2
        w = sig[start:end].copy().astype(np.float32)
        w = (w - w.mean()) / (w.std() + 1e-8)
        neg_windows.append(w)

    return np.array(pos_windows), np.array(neg_windows)


def extract_embeddings(model, windows, batch_size=256):
    """Extract bottleneck embeddings from model."""
    embeddings = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch = torch.tensor(windows[i:i+batch_size]).unsqueeze(1).to(DEVICE)
            feat = model.get_features(batch)  # (B, 32, 32)
            flat = feat.cpu().numpy().reshape(feat.shape[0], -1)  # (B, 1024)
            embeddings.append(flat)
    return np.concatenate(embeddings)


def main():
    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.RandomState(SEED)

    print("=" * 70, flush=True)
    print("AUDIT-FEATURE-001: Embedding Visualization + Dataset-ID Probe", flush=True)
    print("=" * 70, flush=True)

    # ── 1. Load model ──
    print("\n── Loading model ──", flush=True)
    model = RPeakDetector(encoder="resnet").to(DEVICE)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    print(f"  Checkpoint: {CKPT_PATH}", flush=True)
    print(f"  Device: {DEVICE}", flush=True)

    # ── 2. Sample windows per dataset ──
    print("\n── Sampling windows ──", flush=True)
    all_embeddings = []
    all_labels_ds = []
    all_labels_class = []  # 0=neg, 1=pos

    for ds_name in DATASET_CFGS:
        print(f"\n  {ds_name}...", flush=True)
        test_recs = get_test_records(ds_name)
        print(f"    Test records: {len(test_recs)}", flush=True)

        pos_wins, neg_wins = sample_windows(test_recs, N_SAMPLES_PER_CLASS, N_SAMPLES_PER_CLASS, rng)
        print(f"    Positive windows: {len(pos_wins)}, Negative windows: {len(neg_wins)}", flush=True)

        # Extract embeddings
        pos_emb = extract_embeddings(model, pos_wins)
        neg_emb = extract_embeddings(model, neg_wins)
        print(f"    Embedding shape: {pos_emb.shape}", flush=True)

        all_embeddings.append(pos_emb)
        all_embeddings.append(neg_emb)
        all_labels_ds.extend([ds_name] * len(pos_emb))
        all_labels_ds.extend([ds_name] * len(neg_emb))
        all_labels_class.extend([1] * len(pos_emb))
        all_labels_class.extend([0] * len(neg_emb))

        del pos_wins, neg_wins, pos_emb, neg_emb
        gc.collect()

    embeddings = np.concatenate(all_embeddings)
    labels_ds = np.array(all_labels_ds)
    labels_class = np.array(all_labels_class)
    print(f"\n  Total embeddings: {embeddings.shape}", flush=True)

    # ── 3. PCA ──
    print("\n── PCA Analysis ──", flush=True)
    pca50 = PCA(n_components=50, random_state=SEED)
    emb_50d = pca50.fit_transform(embeddings)
    print(f"  50-component variance explained: {pca50.explained_variance_ratio_.sum():.3f}", flush=True)

    pca2 = PCA(n_components=2, random_state=SEED)
    emb_2d = pca2.fit_transform(embeddings)
    print(f"  2-component variance explained: {pca2.explained_variance_ratio_.sum():.3f}", flush=True)

    # PCA colored by dataset
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = {'MITDB': '#e41a1c', 'QTDB': '#377eb8', 'INCART': '#4daf4a', 'LUDB': '#984ea3'}
    for ds in DATASET_CFGS:
        mask = labels_ds == ds
        ax.scatter(emb_2d[mask, 0], emb_2d[mask, 1], c=colors[ds], label=ds, alpha=0.3, s=5)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title('AUDIT-FEATURE-001: PCA Colored by Dataset')
    ax.legend(markerscale=5)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "pca_by_dataset.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: pca_by_dataset.png", flush=True)

    # PCA colored by class
    fig, ax = plt.subplots(figsize=(10, 8))
    for cls, name, marker in [(1, 'R-Peak', 'o'), (0, 'Non-R-Peak', 'x')]:
        mask = labels_class == cls
        ax.scatter(emb_2d[mask, 0], emb_2d[mask, 1], c=['#e41a1c' if cls else '#377eb8'],
                   label=name, alpha=0.3, s=5, marker=marker)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title('AUDIT-FEATURE-001: PCA Colored by Class')
    ax.legend(markerscale=5)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "pca_by_class.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: pca_by_class.png", flush=True)

    # ── 4. UMAP ──
    print("\n── UMAP Analysis ──", flush=True)
    reducer = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1, random_state=SEED)
    emb_umap = reducer.fit_transform(embeddings)
    print(f"  UMAP shape: {emb_umap.shape}", flush=True)

    # UMAP colored by dataset
    fig, ax = plt.subplots(figsize=(10, 8))
    for ds in DATASET_CFGS:
        mask = labels_ds == ds
        ax.scatter(emb_umap[mask, 0], emb_umap[mask, 1], c=colors[ds], label=ds, alpha=0.3, s=5)
    ax.set_xlabel('UMAP1')
    ax.set_ylabel('UMAP2')
    ax.set_title('AUDIT-FEATURE-001: UMAP Colored by Dataset')
    ax.legend(markerscale=5)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "umap_by_dataset.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: umap_by_dataset.png", flush=True)

    # UMAP colored by class
    fig, ax = plt.subplots(figsize=(10, 8))
    for cls, name, marker in [(1, 'R-Peak', 'o'), (0, 'Non-R-Peak', 'x')]:
        mask = labels_class == cls
        ax.scatter(emb_umap[mask, 0], emb_umap[mask, 1], c=['#e41a1c' if cls else '#377eb8'],
                   label=name, alpha=0.3, s=5, marker=marker)
    ax.set_xlabel('UMAP1')
    ax.set_ylabel('UMAP2')
    ax.set_title('AUDIT-FEATURE-001: UMAP Colored by Class')
    ax.legend(markerscale=5)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "umap_by_class.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: umap_by_class.png", flush=True)

    # ── 5. Silhouette Score ──
    print("\n── Silhouette Score ──", flush=True)
    sil_ds = silhouette_score(emb_50d, labels_ds, sample_size=min(5000, len(emb_50d)), random_state=SEED)
    sil_class = silhouette_score(emb_50d, labels_class, sample_size=min(5000, len(emb_50d)), random_state=SEED)
    print(f"  Silhouette (dataset): {sil_ds:.4f}", flush=True)
    print(f"  Silhouette (class):   {sil_class:.4f}", flush=True)

    # ── 6. Dataset-ID Probe ──
    print("\n── Dataset-ID Probe (Logistic Regression) ──", flush=True)
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    scores = cross_val_score(clf, emb_50d, labels_ds, cv=5, scoring='accuracy')
    print(f"  5-fold CV accuracy: {scores.mean():.4f} ± {scores.std():.4f}", flush=True)
    print(f"  Per-fold: {[f'{s:.4f}' for s in scores]}", flush=True)
    print(f"  Random baseline: {1/len(DATASET_CFGS):.4f}", flush=True)

    # ── 7. Save results ──
    results = {
        "metadata": {
            "architecture": "ResNet1D hd32_nb4",
            "checkpoint": CKPT_PATH,
            "n_samples_per_class": N_SAMPLES_PER_CLASS,
            "n_datasets": len(DATASET_CFGS),
            "embedding_dim": int(embeddings.shape[1]),
            "device": str(DEVICE),
        },
        "pca": {
            "n_components_50_var_explained": round(float(pca50.explained_variance_ratio_.sum()), 4),
            "n_components_2_var_explained": round(float(pca2.explained_variance_ratio_.sum()), 4),
        },
        "silhouette": {
            "dataset_labels": round(float(sil_ds), 4),
            "class_labels": round(float(sil_class), 4),
        },
        "dataset_probe": {
            "cv_accuracy_mean": round(float(scores.mean()), 4),
            "cv_accuracy_std": round(float(scores.std()), 4),
            "per_fold": [round(float(s), 4) for s in scores],
            "random_baseline": round(1 / len(DATASET_CFGS), 4),
            "leakage_detected": bool(scores.mean() > 0.35),
        },
        "per_dataset_sample_counts": {
            ds: int(np.sum(labels_ds == ds)) for ds in DATASET_CFGS
        },
    }

    json_path = os.path.join(OUT_DIR, "probe_results.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results: {json_path}", flush=True)

    total_time = time.time() - t_start
    print(f"\n  Total time: {total_time/60:.1f} min", flush=True)

    # Summary
    print(f"\n{'='*70}", flush=True)
    print("SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"  PCA 2-var explained:   {results['pca']['n_components_2_var_explained']:.3f}", flush=True)
    print(f"  PCA 50-var explained:  {results['pca']['n_components_50_var_explained']:.3f}", flush=True)
    print(f"  Silhouette (dataset):  {results['silhouette']['dataset_labels']:.4f}", flush=True)
    print(f"  Silhouette (class):    {results['silhouette']['class_labels']:.4f}", flush=True)
    print(f"  Dataset probe accuracy: {results['dataset_probe']['cv_accuracy_mean']:.4f} "
          f"(baseline={results['dataset_probe']['random_baseline']:.4f})", flush=True)
    print(f"  Leakage detected:      {results['dataset_probe']['leakage_detected']}", flush=True)


if __name__ == "__main__":
    main()
