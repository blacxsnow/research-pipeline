"""
FM-010A-Extended: Pre-Stage 3 Validation Suite

Run after FM-010A (basic sanity) to scientifically validate
the Stage 2 checkpoint before committing ~45h to Stage 3.

Tiers:
  1. Statistical Reconstruction Audit  (n=1000, histograms, lead-wise)
  2. ECG Component Audit               (error near QRS/T/P/baseline)
  3. Rare Morphology Audit             (NORM / AF / BBB / PVC panels)
  4. UMAP Embedding                    (PTB-XL + Chapman latent space)
  5. Nearest Neighbor Retrieval        (query + top 5 panels)
  6. Linear Probe Dry Run              (repeat FM-009 with Stage 2 ckpt)

Usage:
  env PYTHONPATH=/path/to/proj \\
    /home/raptor/.miniconda/envs/medresearch/bin/python \\
    scripts/fm010a_extended.py
"""

import os, sys, time, json, random, csv, gc, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import umap

from src.models.rpeak_detector import ResNet1DEncoder

# ── Paths ──
PROJECT_ROOT = Path("/home/workspace/nexus/assisted-projects/multi-ecg")
MIMIC_DIR = PROJECT_ROOT / "database" / "mimic-iv-ecg" / "files"
SPLIT_PATH = PROJECT_ROOT / "foundation_corpus" / "splits" / "mimic_iv_ecg_splits.csv"
PTBXL_DIR = PROJECT_ROOT / "database" / "ptbxl"
CHAPMAN_DIR = PROJECT_ROOT / "database" / "chapman"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "fm010_stage2_final.pt"
OUTPUT_DIR = PROJECT_ROOT / "foundation_corpus" / "visual_sanity" / "extended"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_LEADS = 12
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SEED = 42

# ── SCP Classes (PTB-XL) ──
SCP_CLASSES = [
    "NDT", "NST_", "DIG", "LNGQT", "NORM", "IMI", "ASMI", "LVH", "LAFB",
    "ISC_", "IRBBB", "1AVB", "IVCD", "ISCAL", "CRBBB", "CLBBB", "ILMI",
    "LAO/LAE", "AMI", "ALMI", "ISCIN", "INJAS", "LMI", "ISCIL", "LPFB",
    "ISCAS", "INJAL", "ISCLA", "RVH", "ANEUR", "RAO/RAE", "EL", "WPW",
    "ILBBB", "IPLMI", "ISCAN", "IPMI", "SEHYP", "INJIN", "INJLA", "PMI",
    "3AVB", "INJIL", "2AVB", "ABQRS", "PVC", "STD_", "VCLVH", "QWAVE",
    "LOWT", "NT_", "PAC", "LPR", "INVT", "LVOLT", "HVOLT", "TAB_",
    "STE_", "PRC(S)", "SR", "AFIB", "STACH", "SARRH", "SBRAD", "PACE",
    "SVARR", "BIGU", "AFLT", "SVTAC", "PSVT", "TRIGU",
]
N_SCP = len(SCP_CLASSES)
SCP_TO_IDX = {c: i for i, c in enumerate(SCP_CLASSES)}

CHAPMAN_CLASSES = ["SR", "AF", "SB", "ST", "SVTA"]
N_CHAPMAN = len(CHAPMAN_CLASSES)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

TIER_DIRS_TPL = {
    "tier1": "tier1_reconstruction",
    "tier2": "tier2_component",
    "tier3": "tier3_morphology",
    "tier4": "tier4_umap",
    "tier5": "tier5_neighbors",
    "tier6": "tier6_linear_probe",
}
TIER_DIRS = {k: OUTPUT_DIR / v for k, v in TIER_DIRS_TPL.items()}

# ═══════════════════════════════════════════════════════════════
# SHARED: Model & Data Utilities
# ═══════════════════════════════════════════════════════════════

def read_mimic_dat(path):
    raw = np.fromfile(path, dtype=np.int16)
    n = raw.shape[0] // N_LEADS
    return raw.reshape((n, N_LEADS)).T.astype(np.float32) / 200.0


def load_subject_split(split_csv, split_name="train"):
    subjects = set()
    with open(split_csv) as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 2 and parts[1] == split_name:
                subjects.add(parts[0])
    return subjects


def get_mimic_records(subjects, max_records=None):
    records = []
    for prefix in sorted(os.listdir(MIMIC_DIR)):
        ppath = MIMIC_DIR / prefix
        if not ppath.is_dir():
            continue
        for subj in sorted(os.listdir(ppath)):
            if subj not in subjects:
                continue
            spath = ppath / subj
            if not spath.is_dir():
                continue
            for study in sorted(os.listdir(spath)):
                study_path = spath / study
                if not study_path.is_dir():
                    continue
                for fname in os.listdir(study_path):
                    if fname.endswith(".hea"):
                        rec_id = fname.replace(".hea", "")
                        records.append({
                            "subject_id": subj,
                            "study_id": study,
                            "record_id": rec_id,
                            "dat_path": study_path / f"{rec_id}.dat",
                        })
                        if max_records and len(records) >= max_records:
                            return records
    return records


class SSLModel(nn.Module):
    def __init__(self, hidden_dim=32, n_blocks=4):
        super().__init__()
        self.encoder = ResNet1DEncoder(in_channels=12, hidden_dim=hidden_dim, n_blocks=n_blocks)
        self.head = nn.Conv1d(hidden_dim, 12, kernel_size=1)

    def forward(self, x):
        f = self.encoder(x)
        x = self.head(f)
        x = nn.functional.interpolate(x, size=x.shape[-1] * 8, mode="linear", align_corners=False)
        return x

    def get_features(self, x):
        return self.encoder(x).mean(dim=-1)


def load_checkpoint(model, path):
    state = torch.load(path, map_location=DEVICE)
    model.load_state_dict(state["model_state"])


def load_mimic_window(rec, window_size=2048):
    signal = read_mimic_dat(str(rec["dat_path"]))
    W = window_size
    max_start = max(0, signal.shape[1] - W)
    start = random.randint(0, max_start) if max_start > 0 else 0
    if max_start <= 0:
        signal = np.pad(signal, ((0, 0), (0, W - signal.shape[1])))[:, :W]
    else:
        signal = signal[:, start:start + W]
    m = signal.mean(axis=1, keepdims=True)
    s = signal.std(axis=1, keepdims=True)
    s = np.where(s < 1e-8, 1.0, s)
    signal = (signal - m) / s
    return signal


def time_mask(window, mask_ratio=0.4):
    W = window.shape[1]
    masked = window.copy()
    mask = np.zeros(W, dtype=np.float32)
    n_mask = int(W * mask_ratio)
    n_spans = max(1, n_mask // 200)
    for _ in range(n_spans):
        span = min(200, n_mask - int(mask.sum()))
        if span <= 0:
            break
        start = random.randint(0, W - span)
        masked[:, start:start + span] = 0.0
        mask[start:start + span] = 1.0
    return masked, mask


def zscore(signal):
    m = signal.mean(axis=-1, keepdims=True)
    s = signal.std(axis=-1, keepdims=True)
    s = np.where(s < 1e-8, 1.0, s)
    return (signal - m) / s


def batch_features(model, record_ids, load_fn, batch_size=64, desc=""):
    model.eval()
    all_feat = []
    skipped = 0
    n_total = len(record_ids)
    t0 = time.time()
    for i in range(0, n_total, batch_size):
        batch_ids = record_ids[i:i + batch_size]
        batch_x = []
        for rid in batch_ids:
            sig = zscore(load_fn(rid))
            if np.any(np.isnan(sig)):
                skipped += 1
                continue
            batch_x.append(torch.from_numpy(sig).float())
        if len(batch_x) == 0:
            continue
        with torch.no_grad():
            x = torch.stack(batch_x).to(DEVICE)
            feats = model.get_features(x).cpu().numpy()
            valid_mask = ~np.any(np.isnan(feats), axis=1)
            if valid_mask.sum() > 0:
                all_feat.append(feats[valid_mask])
            skipped += (~valid_mask).sum()
        if (i // batch_size) % 20 == 0:
            pct = 100.0 * (i + batch_size) / n_total
            ep = time.time() - t0
            rate = (i + batch_size) / ep if ep > 0 else 0
            eta = (n_total - i - batch_size) / rate if rate > 0 else 0
            print(f"    [{desc}] {i}-{min(i+batch_size, n_total)}/{n_total} ({pct:.0f}%) eta={eta:.0f}s")
    if skipped:
        print(f"  ⚠ [{desc}] skipped {skipped}/{n_total} NaN records")
    total = sum(len(f) for f in all_feat)
    print(f"  >> [{desc}] {total} records in {time.time()-t0:.0f}s")
    return np.concatenate(all_feat) if all_feat else np.empty((0, 32))


def load_feature_single(model, load_fn, rid):
    sig = zscore(load_fn(rid))
    with torch.no_grad():
        x = torch.from_numpy(sig).float().unsqueeze(0).to(DEVICE)
        return model.get_features(x).cpu().numpy().squeeze()


# ── PTB-XL Loading (lazy, disk-based) ──

def load_ptbxl_signal(rid):
    dat_path = PTBXL_DIR / f"{rid}.dat"
    raw = np.fromfile(dat_path, dtype=np.int16)
    n = raw.shape[0] // 12
    sig = raw.reshape((n, 12)).T.astype(np.float32) / 1000.0
    if sig.shape[1] < 5000:
        sig = np.pad(sig, ((0, 0), (0, 5000 - sig.shape[1])))
    else:
        sig = sig[:, :5000]
    return sig


def load_ptbxl_meta():
    csv_path = PTBXL_DIR / "ptbxl_database.csv"
    labels, split_map = {}, {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = row["filename_hr"].replace(".dat", "")
            fold = int(row["strat_fold"])
            dat_path = PTBXL_DIR / f"{rid}.dat"
            if not dat_path.exists():
                continue
            split_map[rid] = fold
            scp_str = row.get("scp_codes", "{}")
            scp_dict = eval(scp_str) if isinstance(scp_str, str) else {}
            label = np.zeros(N_SCP, dtype=np.float32)
            for code in scp_dict:
                if code in SCP_TO_IDX:
                    label[SCP_TO_IDX[code]] = 1.0
            labels[rid] = label
    train_ids = [rid for rid, f in split_map.items() if f <= 8]
    test_ids = [rid for rid, f in split_map.items() if f == 10]
    val_ids = [rid for rid, f in split_map.items() if f == 9]
    print(f"  PTB-XL: {len(labels)} loaded, train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    return labels, train_ids, val_ids, test_ids


# ── Chapman Loading (lazy, disk-based) ──

def load_chapman_signal(rid):
    import wfdb
    hea_path = CHAPMAN_DIR / f"{rid}.hea"
    sig, _ = wfdb.rdsamp(str(hea_path.with_suffix("")))
    sig = sig.T.astype(np.float32)
    sig = np.nan_to_num(sig, nan=0.0)
    if sig.shape[1] < 5000:
        sig = np.pad(sig, ((0, 0), (0, 5000 - sig.shape[1])))
    else:
        sig = sig[:, :5000]
    return sig


def load_chapman_meta():
    import wfdb
    labels, split_map = {}, {}
    rng = random.Random(42)
    RHYTHM_MAP = {
        "426783006": "SR", "164889003": "AF", "164890007": "AF",
        "426177001": "SB", "427084000": "ST", "426761007": "SVT",
        "713422000": "SVT", "233896004": "SVT", "233897008": "SVT",
    }
    chap_idx = {c: i for i, c in enumerate(CHAPMAN_CLASSES)}
    hea_files = sorted(CHAPMAN_DIR.rglob("*.hea"))
    for hea_path in hea_files:
        rel = hea_path.relative_to(CHAPMAN_DIR)
        rid = str(rel.with_suffix(""))
        try:
            _, info = wfdb.rdsamp(str(hea_path.with_suffix("")), sampto=1)
            rhythm_label = np.zeros(N_CHAPMAN, dtype=np.float32)
            for comment in info.get("comments", []):
                if comment.startswith("Dx:"):
                    for code in comment.split("Dx:")[1].strip().split(","):
                        code = code.strip()
                        if code in RHYTHM_MAP:
                            rhythm_label[chap_idx[RHYTHM_MAP[code]]] = 1.0
            if rhythm_label.sum() == 0:
                rhythm_label[chap_idx["SR"]] = 1.0
            labels[rid] = rhythm_label
            split_map[rid] = rng.random()
        except Exception:
            continue
    all_ids = list(labels.keys())
    rng.shuffle(all_ids)
    n = len(all_ids)
    train_ids = all_ids[:int(n * 0.8)]
    val_ids = all_ids[int(n * 0.8):int(n * 0.9)]
    test_ids = all_ids[int(n * 0.9):]
    print(f"  Chapman: {len(labels)} loaded, train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    return labels, train_ids, val_ids, test_ids


# ═══════════════════════════════════════════════════════════════
# TIER 1: Statistical Reconstruction Audit
# ═══════════════════════════════════════════════════════════════

def run_tier1(model, val_records, n=1000):
    print("\n" + "=" * 60)
    print("TIER 1: Statistical Reconstruction Audit")
    print("=" * 60)

    lead_metrics = {li: {"mse_masked": [], "mse_unmasked": [], "corr_masked": [], "corr_unmasked": []}
                    for li in range(N_LEADS)}
    all_masked_mse = []

    for idx in range(n):
        rec = val_records[idx % len(val_records)]
        window = load_mimic_window(rec)
        corrupted, mask = time_mask(window)
        inp = torch.from_numpy(corrupted).float().unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            out = model(inp)
        recon = out.squeeze(0).cpu().numpy()
        orig = window

        mask_t = mask.reshape(1, -1)
        for li in range(N_LEADS):
            err = (recon[li] - orig[li])
            mse_m = (err ** 2 * mask).sum() / (mask.sum() + 1e-8)
            mse_u = (err ** 2 * (1 - mask)).sum() / ((1 - mask).sum() + 1e-8)
            lead_metrics[li]["mse_masked"].append(float(mse_m))
            lead_metrics[li]["mse_unmasked"].append(float(mse_u))
            def corr(a, b):
                if a.std() < 1e-8 or b.std() < 1e-8:
                    return 0.0
                return float(np.corrcoef(a, b)[0, 1])
            lead_metrics[li]["corr_masked"].append(corr(recon[li] * mask, orig[li] * mask))
            lead_metrics[li]["corr_unmasked"].append(corr(recon[li] * (1 - mask), orig[li] * (1 - mask)))

        all_masked_mse.append(float(((recon - orig) ** 2 * mask_t).mean()))

        if (idx + 1) % 200 == 0:
            print(f"  [{idx+1}/{n}]")

    print(f"  Done. Computing statistics...")

    # Per-lead summary
    lead_summary = {}
    for li in range(N_LEADS):
        lead_summary[LEAD_NAMES[li]] = {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v)),
                "p5": float(np.percentile(v, 5)), "p25": float(np.percentile(v, 25)),
                "p50": float(np.median(v)), "p75": float(np.percentile(v, 75)),
                "p95": float(np.percentile(v, 95))}
            for k, v in lead_metrics[li].items()
        }

    # Aggregate
    agg = {k: {"mean": float(np.mean([lead_metrics[li][k] for li in range(N_LEADS)])),
               "median": float(np.median([lead_metrics[li][k] for li in range(N_LEADS)]))}
           for k in ["mse_masked", "mse_unmasked", "corr_masked", "corr_unmasked"]}

    # Histograms
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    titles = ["Masked MSE per lead", "Unmasked MSE per lead", "Masked Correlation per lead", "Unmasked Correlation per lead"]
    keys = ["mse_masked", "mse_unmasked", "corr_masked", "corr_unmasked"]
    colors = ["red", "blue", "green", "purple"]
    for ax, key, title, color in zip(axes.flat, keys, titles, colors):
        all_vals = []
        for li in range(N_LEADS):
            all_vals.extend(lead_metrics[li][key])
        ax.hist(all_vals, bins=80, alpha=0.7, color=color, density=True)
        ax.axvline(np.median(all_vals), color="k", linestyle="--", label=f"median={np.median(all_vals):.4f}")
        ax.set_xlabel(key)
        ax.set_ylabel("Density")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Tier 1: Reconstruction Error Distributions (n=%d)" % n, fontsize=14)
    fig.tight_layout()
    fig.savefig(TIER_DIRS["tier1"] / "histograms.png", dpi=150)
    plt.close(fig)

    # Lead-wise boxplot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, key, title in zip(axes, ["mse_masked", "corr_masked"], ["Masked MSE by Lead", "Masked Correlation by Lead"]):
        data = [lead_metrics[li][key] for li in range(N_LEADS)]
        bp = ax.boxplot(data, labels=LEAD_NAMES, showfliers=False, patch_artist=True)
        for patch in bp["boxes"]:
            patch.set_alpha(0.6)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Tier 1: Lead-wise Reconstruction Quality", fontsize=14)
    fig.tight_layout()
    fig.savefig(TIER_DIRS["tier1"] / "leadwise_boxplot.png", dpi=150)
    plt.close(fig)

    result = {"n": n, "lead_summary": lead_summary, "aggregate": agg}
    with open(TIER_DIRS["tier1"] / "results.json", "w") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"  Tier 1 aggregate masked MSE: {agg['mse_masked']['mean']:.4f} (median {agg['mse_masked']['median']:.4f})")
    print(f"  Tier 1 aggregate masked corr: {agg['corr_masked']['mean']:.4f} (median {agg['corr_masked']['median']:.4f})")
    return result


# ═══════════════════════════════════════════════════════════════
# TIER 2: ECG Component Audit
# ═══════════════════════════════════════════════════════════════

def detect_rpeaks(signal, fs=500):
    lead_ii = signal[1]
    peaks, _ = find_peaks(lead_ii, distance=int(0.3 * fs), prominence=0.5)
    return peaks


def compute_component_errors(recon, orig, mask, peaks, fs=500):
    W = orig.shape[1]
    # QRS: ±60ms around each R-peak
    # T wave: 200-400ms after R-peak
    # P wave: 200-100ms before R-peak
    # Baseline: everything else
    qrs_mask = np.zeros(W, dtype=bool)
    t_mask = np.zeros(W, dtype=bool)
    p_mask = np.zeros(W, dtype=bool)

    qrs_half = int(0.06 * fs)
    t_start = int(0.2 * fs)
    t_end = int(0.4 * fs)
    p_start = int(0.2 * fs)
    p_end = int(0.1 * fs)

    for p in peaks:
        qrs_mask[max(0, p - qrs_half):min(W, p + qrs_half)] = True
        t_mask[max(0, p + t_start):min(W, p + t_end)] = True
        p_mask[max(0, p - p_start):min(W, p - p_end)] = True

    # Baseline = not QRS, not T, not P
    baseline_mask = ~(qrs_mask | t_mask | p_mask)

    components = {"qrs": qrs_mask, "t_wave": t_mask, "p_wave": p_mask, "baseline": baseline_mask}
    errors = {}
    for name, cmask in components.items():
        if cmask.sum() == 0:
            continue
        per_lead = []
        for li in range(N_LEADS):
            e = (recon[li][cmask] - orig[li][cmask]) ** 2
            per_lead.append(e.mean())
        err_total = (recon[:, cmask] - orig[:, cmask]) ** 2
        errors[name] = {
            "mse": float(err_total.mean()),
            "lead_mse": {LEAD_NAMES[li]: float(per_lead[li]) for li in range(N_LEADS)},
            "n_samples": int(cmask.sum()),
        }
    return errors


def run_tier2(model, val_records, n=500):
    print("\n" + "=" * 60)
    print("TIER 2: ECG Component Audit")
    print("=" * 60)

    component_buckets = defaultdict(list)

    for idx in range(n):
        rec = val_records[idx % len(val_records)]
        window = load_mimic_window(rec)
        peaks = detect_rpeaks(window)
        if len(peaks) < 2:
            continue
        corrupted, mask = time_mask(window)
        inp = torch.from_numpy(corrupted).float().unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            out = model(inp)
        recon = out.squeeze(0).cpu().numpy()

        errors = compute_component_errors(recon, window, mask, peaks)
        for comp, vals in errors.items():
            component_buckets[comp].append(vals["mse"])

        if (idx + 1) % 100 == 0:
            print(f"  [{idx+1}/{n}]")

    comps = ["qrs", "t_wave", "p_wave", "baseline"]
    comp_labels = ["QRS", "T Wave", "P Wave", "Baseline"]
    summary = {}
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    data = []
    labels = []
    for comp, clabel in zip(comps, comp_labels):
        vals = component_buckets[comp]
        summary[comp] = {
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "std": float(np.std(vals)),
            "p5": float(np.percentile(vals, 5)),
            "p95": float(np.percentile(vals, 95)),
            "n": len(vals),
        }
        data.append(vals)
        labels.append(f"{clabel}\n(n={len(vals)})")
        print(f"  {clabel:10s}: MSE={np.mean(vals):.4f} median={np.median(vals):.4f} (n={len(vals)})")

    bp = ax.boxplot(data, labels=labels, showfliers=False, patch_artist=True)
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#95a5a6"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax.set_ylabel("MSE")
    ax.set_title("Tier 2: Reconstruction Error by ECG Component")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(TIER_DIRS["tier2"] / "component_error.png", dpi=150)
    plt.close(fig)

    with open(TIER_DIRS["tier2"] / "results.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary


# ═══════════════════════════════════════════════════════════════
# TIER 3: Rare Morphology Audit
# ═══════════════════════════════════════════════════════════════

def run_tier3(model, ptbxl_labels, ptbxl_test):
    print("\n" + "=" * 60)
    print("TIER 3: Rare Morphology Audit")
    print("=" * 60)

    morphology_groups = {
        "NORM": "NORM",
        "AFIB": "AFIB",
        "CLBBB": "CLBBB",
        "PVC": "PVC",
        "PACE": "PACE",
    }

    group_records = defaultdict(list)
    for rid in ptbxl_test:
        lbl = ptbxl_labels.get(rid, np.zeros(N_SCP))
        for cls_name in morphology_groups.values():
            if cls_name in SCP_TO_IDX and lbl[SCP_TO_IDX[cls_name]] > 0:
                group_records[cls_name].append(rid)
                break

    n_per_group = 20
    fig, axes = plt.subplots(len(morphology_groups), 3, figsize=(18, 3 * len(morphology_groups)))

    for row, (group_name, cls_name) in enumerate(morphology_groups.items()):
        ids = group_records[cls_name]
        if len(ids) < n_per_group:
            print(f"  WARNING: {group_name} only has {len(ids)} records")
            ids = ids * ((n_per_group // max(len(ids), 1)) + 1)
        selected = ids[:n_per_group]
        rng_shuffle = random.Random(42)
        rng_shuffle.shuffle(selected)
        ex = selected[0]

        sig = zscore(load_ptbxl_signal(ex))
        feat = load_feature_single(model, load_ptbxl_signal, ex)

        ax0 = axes[row, 0]
        t = np.arange(sig.shape[1])
        ax0.plot(t, sig[1], "k-", linewidth=0.5)
        ax0.set_xlim(0, len(t))
        ax0.set_ylabel(f"{group_name}")
        if row == 0:
            ax0.set_title("Lead II Signal (test record)")

        ax1 = axes[row, 1]
        ax1.hist(feat, bins=30, color="steelblue", alpha=0.7, edgecolor="white")
        if row == 0:
            ax1.set_title("Embedding Histogram")

        ax2 = axes[row, 2]
        ax2.plot(feat, "b-", linewidth=0.5, alpha=0.7)
        if row == 0:
            ax2.set_title(f"Embedding Vector ({len(feat)}-dim)")

        print(f"  {group_name}: {ex}, embedding dim={len(feat)}")

    fig.suptitle("Tier 3: Morphology Embedding Comparison", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(TIER_DIRS["tier3"] / "morphology_panels.png", dpi=150)
    plt.close(fig)

    # By-group feature collection for UMAP comparison
    group_feats = {}
    for group_name, cls_name in morphology_groups.items():
        ids = group_records[cls_name][:50]
        feats = []
        for rid in ids:
            f = load_feature_single(model, load_ptbxl_signal, rid)
            feats.append(f)
        group_feats[group_name] = np.array(feats)

    all_X = np.concatenate(list(group_feats.values()))
    all_labels = []
    for gname, gfeat in group_feats.items():
        all_labels.extend([gname] * len(gfeat))

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    embed_2d = reducer.fit_transform(all_X)

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    colors = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12", "#9b59b6"]
    for gi, gname in enumerate(morphology_groups):
        mask = np.array(all_labels) == gname
        ax.scatter(embed_2d[mask, 0], embed_2d[mask, 1], c=colors[gi % len(colors)],
                   label=gname, alpha=0.7, s=20, edgecolors="none")
    ax.set_title("UMAP: Embedding by Morphology Group (PTB-XL test)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(TIER_DIRS["tier3"] / "morphology_umap.png", dpi=150)
    plt.close(fig)
    print(f"  Morphology UMAP saved.")

    result = {"groups": {g: len(v) for g, v in group_records.items()}}
    with open(TIER_DIRS["tier3"] / "results.json", "w") as f:
        json.dump(result, f, indent=2, default=str)
    return result


# ═══════════════════════════════════════════════════════════════
# TIER 4: UMAP Embedding Visualization
# ═══════════════════════════════════════════════════════════════

def run_tier4(model, ptbxl_labels, ptbxl_test, chap_labels, chap_test):
    print("\n" + "=" * 60)
    print("TIER 4: UMAP Embedding")
    print("=" * 60)

    BATCH_SIZE = 64

    print("  PTB-XL feature extraction...")
    ptbxl_feat = batch_features(model, ptbxl_test, load_ptbxl_signal, BATCH_SIZE, "ptbxl_t4")
    ptbxl_diag = []
    for rid in ptbxl_test:
        lbl = ptbxl_labels.get(rid, np.zeros(N_SCP))
        active = np.where(lbl > 0)[0]
        code = SCP_CLASSES[active[0]] if len(active) > 0 else "OTHER"
        ptbxl_diag.append(code)

    print("  Chapman feature extraction...")
    chap_feat = batch_features(model, chap_test, load_chapman_signal, BATCH_SIZE, "chap_t4")
    chap_diag = []
    for rid in chap_test:
        lbl = chap_labels.get(rid, np.zeros(N_CHAPMAN))
        active = np.where(lbl > 0)[0]
        code = CHAPMAN_CLASSES[active[0]] if len(active) > 0 else "SR"
        chap_diag.append(code)

    print("  UMAP PTB-XL...")
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=42)
    ptbxl_2d = reducer.fit_transform(ptbxl_feat)

    top_diags = ["NORM", "AFIB", "CLBBB", "CRBBB", "PVC", "LVH", "AMI", "STD_", "ISC_", "IMI"]
    colors_map = plt.cm.tab10
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    for i, diag in enumerate(top_diags):
        mask = np.array(ptbxl_diag) == diag
        if mask.sum() == 0:
            continue
        ax.scatter(ptbxl_2d[mask, 0], ptbxl_2d[mask, 1],
                   c=[colors_map(i)], label=f"{diag} ({mask.sum()})",
                   alpha=0.6, s=5, edgecolors="none")
    others = ~np.isin(ptbxl_diag, top_diags)
    if others.sum() > 0:
        ax.scatter(ptbxl_2d[others, 0], ptbxl_2d[others, 1],
                   c="gray", label=f"Other ({others.sum()})",
                   alpha=0.3, s=3, edgecolors="none")
    ax.set_title("UMAP: PTB-XL Embedding by Diagnosis")
    ax.legend(fontsize=6, markerscale=2, loc="upper right")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(TIER_DIRS["tier4"] / "ptbxl_umap.png", dpi=150)
    plt.close(fig)
    print(f"  PTB-XL UMAP: {ptbxl_2d.shape[0]} points")

    print("  UMAP Chapman...")
    reducer2 = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=42)
    chap_2d = reducer2.fit_transform(chap_feat)

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    colors2 = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12", "#9b59b6"]
    for i, cls in enumerate(CHAPMAN_CLASSES):
        mask = np.array(chap_diag) == cls
        if mask.sum() == 0:
            continue
        ax.scatter(chap_2d[mask, 0], chap_2d[mask, 1],
                   c=colors2[i], label=f"{cls} ({mask.sum()})",
                   alpha=0.6, s=5, edgecolors="none")
    ax.set_title("UMAP: Chapman Embedding by Rhythm")
    ax.legend(fontsize=8, markerscale=2)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(TIER_DIRS["tier4"] / "chapman_umap.png", dpi=150)
    plt.close(fig)
    print(f"  Chapman UMAP: {chap_2d.shape[0]} points")

    return {"ptbxl_n": len(ptbxl_feat), "chapman_n": len(chap_feat)}


# ═══════════════════════════════════════════════════════════════
# TIER 5: Nearest Neighbor Retrieval
# ═══════════════════════════════════════════════════════════════

def run_tier5(model, ptbxl_test):
    print("\n" + "=" * 60)
    print("TIER 5: Nearest Neighbor Retrieval")
    print("=" * 60)

    BATCH_SIZE = 64
    NPool = 500
    NQueries = 5
    NNeighbors = 5

    pool_ids = ptbxl_test[:NPool]
    query_ids = ptbxl_test[NPool:NPool + NQueries]

    print(f"  Computing features for {len(pool_ids)} pool + {len(query_ids)} queries...")
    pool_feat = batch_features(model, pool_ids, load_ptbxl_signal, BATCH_SIZE, "pool")
    query_feat = batch_features(model, query_ids, load_ptbxl_signal, BATCH_SIZE, "query")

    pool_feat_norm = pool_feat / (np.linalg.norm(pool_feat, axis=1, keepdims=True) + 1e-8)
    query_feat_norm = query_feat / (np.linalg.norm(query_feat, axis=1, keepdims=True) + 1e-8)

    fig, axes = plt.subplots(NQueries, NNeighbors + 1, figsize=(16, 3 * NQueries))

    for qi, qid in enumerate(query_ids):
        q_sig = zscore(load_ptbxl_signal(qid))
        q_vec = query_feat_norm[qi:qi + 1]
        sims = pool_feat_norm @ q_vec.T
        sims = sims.squeeze()
        top_indices = np.argsort(-sims)[:NNeighbors]
        top_ids = [pool_ids[idx] for idx in top_indices]

        ax = axes[qi, 0]
        t = np.arange(q_sig.shape[1])
        ax.plot(t, q_sig[1], "b-", linewidth=0.5)
        ax.set_xlim(0, len(t))
        ax.set_ylabel(f"Query {qi+1}")
        if qi == 0:
            ax.set_title("Query")
        ax.set_xticks([])
        ax.set_yticks([])

        for ni, (nid, sim) in enumerate(zip(top_ids, sims[top_indices])):
            n_sig = zscore(load_ptbxl_signal(nid))
            ax = axes[qi, ni + 1]
            ax.plot(t, n_sig[1], "k-", linewidth=0.5, alpha=0.7)
            ax.set_xlim(0, len(t))
            ax.set_title(f"sim={sim:.3f}", fontsize=8)
            if qi == 0:
                ax.set_title(f"#{ni+1}\nsim={sim:.3f}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Tier 5: Nearest Neighbor Retrieval (query → top 5 by cosine sim)", fontsize=14)
    fig.tight_layout()
    fig.savefig(TIER_DIRS["tier5"] / "neighbor_panels.png", dpi=150)
    plt.close(fig)
    print(f"  Neighbor panels saved.")

    all_sims = []
    for i in range(min(200, len(pool_feat_norm))):
        v = pool_feat_norm[i:i + 1]
        sims = pool_feat_norm @ v.T
        sims = sims.squeeze()
        top5 = np.sort(sims)[-6:-1]
        all_sims.extend(top5.tolist())
    avg_top5_sim = float(np.mean(all_sims))
    print(f"  Average top-5 cosine similarity: {avg_top5_sim:.4f}")

    result = {"queries": NQueries, "neighbors": NNeighbors,
              "pool_size": NPool, "avg_top5_sim": avg_top5_sim}
    with open(TIER_DIRS["tier5"] / "results.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


# ═══════════════════════════════════════════════════════════════
# TIER 6: Linear Probe Dry Run
# ═══════════════════════════════════════════════════════════════

def linear_probe(train_feat, train_lbl, test_feat, test_lbl, n_classes, class_names, desc=""):
    class_scores = {}
    t0 = time.time()
    for cls_idx in range(n_classes):
        y_train = train_lbl[:, cls_idx]
        y_test = test_lbl[:, cls_idx]
        if y_train.sum() < 5:
            continue
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs",
                                  class_weight="balanced", random_state=42)
        clf.fit(train_feat, y_train)
        yp = clf.predict_proba(test_feat)[:, 1]
        try:
            auc = roc_auc_score(y_test, yp)
        except ValueError:
            auc = None
        class_scores[class_names[cls_idx]] = auc
        if cls_idx % 20 == 0 and cls_idx > 0:
            elapsed = time.time() - t0
            rate = cls_idx / elapsed if elapsed > 0 else 0
            eta_s = (n_classes - cls_idx) / rate if rate > 0 else 0
            print(f"    [{desc}] {cls_idx}/{n_classes} classes, eta={eta_s:.0f}s")
    aurocs = [v for v in class_scores.values() if v is not None]
    macro = float(np.mean(aurocs)) if aurocs else 0.0
    print(f"  >> [{desc}] {len(aurocs)} classes, macro_auroc={macro:.4f}")
    return macro, class_scores


def run_tier6(model, ptbxl_labels, ptbxl_train, ptbxl_test,
              chap_labels, chap_train, chap_test):
    print("\n" + "=" * 60)
    print("TIER 6: Linear Probe Dry Run")
    print("=" * 60)

    BATCH_SIZE = 64

    print("  PTB-XL features...")
    ptbxl_train_feat = batch_features(model, ptbxl_train, load_ptbxl_signal, BATCH_SIZE, "ptbxl_train_lp")
    ptbxl_test_feat = batch_features(model, ptbxl_test, load_ptbxl_signal, BATCH_SIZE, "ptbxl_test_lp")
    ptbxl_train_lbl = np.stack([ptbxl_labels[rid] for rid in ptbxl_train])
    ptbxl_test_lbl = np.stack([ptbxl_labels[rid] for rid in ptbxl_test])

    print("  PTB-XL logistic regression...")
    macro_ptbxl, ptbxl_scores = linear_probe(
        ptbxl_train_feat, ptbxl_train_lbl, ptbxl_test_feat, ptbxl_test_lbl,
        N_SCP, SCP_CLASSES, "ptbxl_lp")

    # PTB-XL: compute per-class AUROC summary
    ptbxl_scores_clean = {k: v for k, v in ptbxl_scores.items() if v is not None}
    top_classes = sorted(ptbxl_scores_clean.items(), key=lambda x: -x[1])[:10]
    bottom_classes = sorted(ptbxl_scores_clean.items(), key=lambda x: x[1])[:5]
    print(f"  PTB-XL LP: macro={macro_ptbxl:.4f}")
    print(f"    Top: {top_classes[:5]}")
    print(f"    Bottom: {bottom_classes}")

    # Chapman linear probe
    print("  Chapman features...")
    chap_train_feat = batch_features(model, chap_train, load_chapman_signal, BATCH_SIZE, "chap_train_lp")
    chap_test_feat = batch_features(model, chap_test, load_chapman_signal, BATCH_SIZE, "chap_test_lp")
    chap_train_lbl = np.stack([chap_labels[rid] for rid in chap_train])
    chap_test_lbl = np.stack([chap_labels[rid] for rid in chap_test])

    print("  Chapman logistic regression...")
    macro_chap, chap_scores = linear_probe(
        chap_train_feat, chap_train_lbl, chap_test_feat, chap_test_lbl,
        N_CHAPMAN, CHAPMAN_CLASSES, "chap_lp")

    print(f"  Chapman LP: macro={macro_chap:.4f}")

    # Compare with FM-009 results
    fm009_ref = {"ptbxl_lp": 0.8202, "chapman_lp": 0.5344}  # FM-009 random baseline Chapman
    result = {
        "ptbxl_linear_probe": macro_ptbxl,
        "chapman_linear_probe": macro_chap,
        "ptbxl_vs_fm009": macro_ptbxl - fm009_ref["ptbxl_lp"],
        "chapman_vs_random": macro_chap - fm009_ref["chapman_lp"],
        "fm009_reference": fm009_ref,
    }
    print(f"  PTB-XL: {macro_ptbxl:.4f} (FM-009 reference: {fm009_ref['ptbxl_lp']:.4f}, Δ={result['ptbxl_vs_fm009']:+.4f})")
    print(f"  Chapman: {macro_chap:.4f} (Random reference: {fm009_ref['chapman_lp']:.4f}, Δ={result['chapman_vs_random']:+.4f})")

    with open(TIER_DIRS["tier6"] / "results.json", "w") as f:
        json.dump(result, f, indent=2)

    # Save per-class scores for PTB-XL
    ptbxl_scores_serial = {k: float(v) if v is not None else None for k, v in ptbxl_scores.items()}
    with open(TIER_DIRS["tier6"] / "ptbxl_per_class.json", "w") as f:
        json.dump(ptbxl_scores_serial, f, indent=2)

    return result


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="FM-010A-Extended Validation Suite")
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINT_PATH),
                        help="Path to model checkpoint")
    parser.add_argument("--output", type=str, default=str(OUTPUT_DIR),
                        help="Output directory")
    parser.add_argument("--tiers", type=str, default=None,
                        help="Comma-separated tier numbers to run (e.g. '4,6'). Default: all")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    out_dir = Path(args.output)
    tiers_to_run = [int(t.strip()) for t in args.tiers.split(",")] if args.tiers else None

    print("=" * 70)
    print("FM-010A-Extended: Validation Suite")
    print("=" * 70)
    print(f"Checkpoint: {ckpt_path}")
    print(f"Output: {out_dir}")
    print(f"Tiers: {tiers_to_run or 'all'}")
    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    t_start = time.time()

    # Override output paths for tier functions
    TIER_DIRS.clear()
    for k, v in TIER_DIRS_TPL.items():
        TIER_DIRS[k] = out_dir / k
    if tiers_to_run is None:
        for d in TIER_DIRS.values():
            d.mkdir(parents=True, exist_ok=True)

    # Load model
    print("\nLoading model...")
    model = SSLModel(hidden_dim=32, n_blocks=4).to(DEVICE)
    state = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(state["model_state"])
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {params:,}")

    def should_run(tier):
        return tiers_to_run is None or tier in tiers_to_run

    results = {}

    if should_run(1) or should_run(2):
        # Load MIMIC val records (shared across Tiers 1-2)
        print("\nLoading MIMIC val subjects...")
        val_subjects = load_subject_split(SPLIT_PATH, "val")
        val_records = get_mimic_records(val_subjects, max_records=2000)
        print(f"  {len(val_records)} records")

        # ── Tier 1 ──
        if should_run(1):
            t1 = time.time()
            r1 = run_tier1(model, val_records, n=1000)
            print(f"  [{time.time()-t1:.0f}s]")
            results["tier1_reconstruction"] = {
                "n": r1["n"],
                "masked_mse_mean": r1["aggregate"]["mse_masked"]["mean"],
                "masked_corr_mean": r1["aggregate"]["corr_masked"]["mean"],
            }

        # ── Tier 2 ──
        if should_run(2):
            t2 = time.time()
            r2 = run_tier2(model, val_records, n=500)
            print(f"  [{time.time()-t2:.0f}s]")
            results["tier2_component"] = {
                comp: {"mse_mean": r2[comp]["mean"], "mse_median": r2[comp]["median"]}
                for comp in ["qrs", "t_wave", "p_wave", "baseline"]
            }

        del val_records
        gc.collect()

    if should_run(3) or should_run(4) or should_run(5) or should_run(6):
        # Load PTB-XL + Chapman metadata only
        print("\nLoading PTB-XL and Chapman metadata...")
        ptbxl_labels, ptbxl_train, ptbxl_val, ptbxl_test = load_ptbxl_meta()
        chap_labels, chap_train, chap_val, chap_test = load_chapman_meta()

        # ── Tier 3 ──
        if should_run(3):
            t3 = time.time()
            r3 = run_tier3(model, ptbxl_labels, ptbxl_test)
            print(f"  [{time.time()-t3:.0f}s]")
            results["tier3_morphology"] = r3

        # ── Tier 4 ──
        if should_run(4):
            t4 = time.time()
            r4 = run_tier4(model, ptbxl_labels, ptbxl_test, chap_labels, chap_test)
            print(f"  [{time.time()-t4:.0f}s]")
            results["tier4_umap"] = r4

        # ── Tier 5 ──
        if should_run(5):
            t5 = time.time()
            r5 = run_tier5(model, ptbxl_test)
            print(f"  [{time.time()-t5:.0f}s]")
            results["tier5_neighbors"] = r5

        # ── Tier 6 ──
        if should_run(6):
            t6 = time.time()
            r6 = run_tier6(model, ptbxl_labels, ptbxl_train, ptbxl_test,
                           chap_labels, chap_train, chap_test)
            print(f"  [{time.time()-t6:.0f}s]")
            results["tier6_linear_probe"] = r6

    total_time = time.time() - t_start

    # ══ Summary ══
    print("\n" + "=" * 70)
    print("FM-010A-Extended SUMMARY")
    print("=" * 70)
    summary = {
        "total_time_min": round(total_time / 60, 1),
        "checkpoint": str(ckpt_path),
        **results,
    }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(json.dumps(summary, indent=2, default=str))
    print(f"\nTotal time: {total_time/60:.1f} min")
    print(f"All outputs: {out_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
