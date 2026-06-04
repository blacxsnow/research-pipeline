"""
FM-009: Readiness Gate

Validates that proxy benchmark rankings (FM-008A/B/C) are trustworthy
by comparing SSL-pretrained vs randomly initialized models across
multiple downstream tasks.

Protocol:
  SSL:   hd32_nb4, time masking, W=2048, 5k MIMIC, 30ep
  Eval1: PTB-XL linear probe  (reproducibility — should match FM-008C)
  Eval2: PTB-XL full fine-tune (SSL benefit: pretrained vs random)
  Eval3: Chapman linear probe  (generalization to different task/dataset)

Pass criteria:
  - PTB-XL linear probe: macro AUROC >= 0.795 (within 0.01 of FM-008C)
  - PTB-XL full FT: pretrained > random by >= 0.02 AUROC
  - Chapman linear probe: pretrained > random by >= 0.01 AUROC
"""

import os, sys, time, gc, json, random, csv
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

from src.models.rpeak_detector import ResNet1DEncoder

PROJECT_ROOT = Path("/home/workspace/nexus/assisted-projects/multi-ecg")
MIMIC_DIR = PROJECT_ROOT / "database" / "mimic-iv-ecg" / "files"
PTBXL_DIR = PROJECT_ROOT / "database" / "ptbxl"
CHAPMAN_DIR = PROJECT_ROOT / "database" / "chapman"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
SUBSET_SIZE = 5000
WINDOW_SIZE = 2048
N_EPOCHS_SSL = 30
N_EPOCHS_FT = 20
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
LR_FT = 5e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

N_LEADS = 12
CHECKPOINT_PATH = CHECKPOINT_DIR / "fm009_readiness_gate.pt"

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

# ── Chapman rhythm classes ──
CHAPMAN_RHYTHM = ["SR", "AF", "AF", "SB", "ST", "SVTA"]  # simplified
CHAPMAN_CLASSES = ["SR", "AF", "SB", "ST", "SVTA"]
N_CHAPMAN = len(CHAPMAN_CLASSES)
CHAPMAN_TO_IDX = {c: i for i, c in enumerate(CHAPMAN_CLASSES)}


# ── MIMIC Streaming (same as FM-008A/B/C) ──

def read_mimic_dat(path):
    raw = np.fromfile(path, dtype=np.int16)
    n = raw.shape[0] // N_LEADS
    return raw.reshape((n, N_LEADS)).T.astype(np.float32) / 200.0


class MimicSSLStream(torch.utils.data.Dataset):
    def __init__(self, records, window_size=2048):
        self.records = records
        self.window_size = window_size

    def __len__(self):
        return len(self.records) * 3

    def _load_window(self, dat_path):
        signal = read_mimic_dat(str(dat_path))
        W = self.window_size
        max_start = max(0, signal.shape[1] - W)
        start = random.randint(0, max_start) if max_start > 0 else 0
        if max_start <= 0:
            signal = np.pad(signal, ((0,0),(0,W-signal.shape[1])))[:, :W]
        else:
            signal = signal[:, start:start+W]
        m, s = signal.mean(axis=1, keepdims=True), signal.std(axis=1, keepdims=True)
        s = np.where(s < 1e-8, 1.0, s)
        signal = (signal - m) / s
        return signal

    def _time_mask(self, window):
        W = self.window_size
        masked = window.copy()
        mask = np.zeros(W, dtype=np.float32)
        n_mask = int(W * 0.4)
        n_spans = max(1, n_mask // 200)
        for _ in range(n_spans):
            span = min(200, n_mask - int(mask.sum()))
            if span <= 0:
                break
            start = random.randint(0, W - span)
            masked[:, start:start+span] = 0.0
            mask[start:start+span] = 1.0
        return masked, mask

    def __getitem__(self, idx):
        rec = self.records[idx % len(self.records)]
        window = self._load_window(rec["dat_path"])
        corrupted, mask = self._time_mask(window)
        return {
            "signal": torch.from_numpy(corrupted).float(),
            "target": torch.from_numpy(window).float(),
            "mask": torch.from_numpy(mask).float(),
        }


# ── SSL Model ──

class SSLModel(nn.Module):
    def __init__(self, hidden_dim=32, n_blocks=4):
        super().__init__()
        self.encoder = ResNet1DEncoder(in_channels=12, hidden_dim=hidden_dim, n_blocks=n_blocks)
        self.head = nn.Conv1d(hidden_dim, 12, kernel_size=1)

    def forward(self, x):
        f = self.encoder(x)
        x = self.head(f)
        x = nn.functional.interpolate(x, size=x.shape[-1]*8, mode="linear", align_corners=False)
        return x

    def get_features(self, x):
        f = self.encoder(x)
        return f.mean(dim=-1)


# ── PTB-XL Data ──

def load_ptbxl():
    csv_path = PTBXL_DIR / "ptbxl_database.csv"
    signals, labels, split_map = {}, {}, {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = row["filename_hr"].replace(".dat", "")
            fold = int(row["strat_fold"])
            dat_path = PTBXL_DIR / f"{rid}.dat"
            if not dat_path.exists():
                continue
            try:
                raw = np.fromfile(dat_path, dtype=np.int16)
                if raw.shape[0] == 0:
                    continue
                n = raw.shape[0] // 12
                sig = raw.reshape((n, 12)).T.astype(np.float32) / 1000.0
                if sig.shape[1] < 5000:
                    sig = np.pad(sig, ((0,0),(0,5000-sig.shape[1])))
                else:
                    sig = sig[:, :5000]
                signals[rid] = sig
                split_map[rid] = fold
                scp_str = row.get("scp_codes", "{}")
                scp_dict = eval(scp_str) if isinstance(scp_str, str) else {}
                label = np.zeros(N_SCP, dtype=np.float32)
                for code in scp_dict:
                    if code in SCP_TO_IDX:
                        label[SCP_TO_IDX[code]] = 1.0
                labels[rid] = label
            except Exception:
                continue
    train_ids = [rid for rid, f in split_map.items() if rid in signals and f <= 8]
    test_ids = [rid for rid, f in split_map.items() if rid in signals and f == 10]
    val_ids = [rid for rid, f in split_map.items() if rid in signals and f == 9]
    print(f"  PTB-XL: {len(signals)} loaded, train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    return signals, labels, train_ids, val_ids, test_ids


def load_chapman():
    """Load Chapman ECG data — rhythm classification."""
    import wfdb
    signals, labels, split_map = {}, {}, {}
    rng = random.Random(42)

    # SNOMED rhythm code mapping
    RHYTHM_MAP = {
        "426783006": "SR",
        "164889003": "AF",  # AFIB
        "164890007": "AF",  # Atrial Flutter
        "426177001": "SB",
        "427084000": "ST",
        "426761007": "SVT",
        "713422000": "SVT",  # AT
        "233896004": "SVT",  # AVNRT
        "233897008": "SVT",  # AVRT
    }
    CHAPMAN_TO_IDX = {c: i for i, c in enumerate(CHAPMAN_CLASSES)}

    hea_files = sorted(CHAPMAN_DIR.rglob("*.hea"))
    for hea_path in hea_files:
        rel_path = hea_path.relative_to(CHAPMAN_DIR)
        rid = str(rel_path.with_suffix(""))
        try:
            sig, info = wfdb.rdsamp(str(hea_path.with_suffix("")))
            # Extract Dx codes from comments
            rhythm_label = np.zeros(N_CHAPMAN, dtype=np.float32)
            for comment in info.get("comments", []):
                if comment.startswith("Dx:"):
                    codes_str = comment.split("Dx:")[1].strip()
                    for code in codes_str.split(","):
                        code = code.strip()
                        if code in RHYTHM_MAP:
                            cls = RHYTHM_MAP[code]
                            rhythm_label[CHAPMAN_TO_IDX[cls]] = 1.0
            # Default to SR if no rhythm code found
            if rhythm_label.sum() == 0:
                rhythm_label[CHAPMAN_TO_IDX["SR"]] = 1.0

            signal_data = sig.T.astype(np.float32)
            if not np.all(np.isfinite(signal_data)):
                continue
            if signal_data.shape[1] < 5000:
                signal_data = np.pad(signal_data, ((0,0),(0,5000-signal_data.shape[1])))
            else:
                signal_data = signal_data[:, :5000]
            signals[rid] = signal_data
            labels[rid] = rhythm_label
            split_map[rid] = rng.random()
        except Exception as e:
            continue

    all_ids = list(signals.keys())
    rng.shuffle(all_ids)
    n = len(all_ids)
    train_ids = all_ids[:int(n*0.8)]
    val_ids = all_ids[int(n*0.8):int(n*0.9)]
    test_ids = all_ids[int(n*0.9):]
    print(f"  Chapman: {len(signals)} loaded, train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    return signals, labels, train_ids, val_ids, test_ids


# ── Evaluation Helpers ──

def extract_features(model, record_ids, signals, batch_size=64, desc="feat"):
    model.eval()
    model = model.to(DEVICE)
    all_feat = []
    n_total = len(record_ids)
    n_batches = (n_total + batch_size - 1) // batch_size
    t0 = time.time()
    for i in range(0, n_total, batch_size):
        batch_ids = record_ids[i:i+batch_size]
        batch_x = []
        for rid in batch_ids:
            sig = signals[rid].copy()
            m, s = sig.mean(axis=1, keepdims=True), sig.std(axis=1, keepdims=True)
            s = np.where(s < 1e-8, 1.0, s)
            sig = (sig - m) / s
            batch_x.append(torch.from_numpy(sig).float())
        if not batch_x:
            continue
        with torch.no_grad():
            x = torch.stack(batch_x).to(DEVICE)
            all_feat.append(model.get_features(x).cpu().numpy())
        batch_idx = i // batch_size + 1
        if batch_idx % 30 == 0 or batch_idx == n_batches:
            pct = 100.0 * batch_idx / n_batches
            eta_s = (time.time() - t0) / batch_idx * (n_batches - batch_idx)
            print(f"    [{desc}] batch={batch_idx}/{n_batches} ({pct:.0f}%) eta={eta_s:.0f}s")
    print(f"  >> [{desc}] DONE: {n_total} records in {time.time()-t0:.0f}s")
    return np.concatenate(all_feat)


def linear_probe(train_feat, train_lbl, test_feat, test_lbl, n_classes, class_names, desc="probe"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    class_scores = {}
    t0 = time.time()
    for cls_idx in range(n_classes):
        y_train, y_test = train_lbl[:, cls_idx], test_lbl[:, cls_idx]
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
        if cls_idx % 10 == 0 and cls_idx > 0:
            elapsed = time.time() - t0
            rate = cls_idx / elapsed if elapsed > 0 else 0
            eta_s = (n_classes - cls_idx) / rate if rate > 0 else 0
            print(f"    [{desc}] {cls_idx}/{n_classes} classes, eta={eta_s:.0f}s")
    aurocs = [v for v in class_scores.values() if v is not None]
    macro = float(np.mean(aurocs)) if aurocs else 0.0
    print(f"  >> [{desc}] DONE: {len(aurocs)} classes, macro_auroc={macro:.4f}, elapsed={time.time()-t0:.0f}s")
    return macro, class_scores


# ── SSL Training ──

def train_ssl(model, dataset, n_epochs=30, model_name="ssl"):
    n_total = len(dataset)
    n_batches_total = (n_total + BATCH_SIZE - 1) // BATCH_SIZE
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True
    )
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    t0 = time.time()
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for step, batch in enumerate(loader):
            sig = batch["signal"].to(DEVICE)
            tgt = batch["target"].to(DEVICE)
            msk = batch["mask"].to(DEVICE)
            out = model(sig)
            loss = ((out - tgt) ** 2 * msk.unsqueeze(1)).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            n_batches += 1
            if step > 0 and step % 50 == 0:
                steps_per_s = (step + 1) / (time.time() - (t0 + epoch * (time.time()-t0)/(epoch+1) if epoch > 0 else 0))
                eta_s = (n_batches_total - step - 1) / (steps_per_s or 1)
                pct = 100.0 * (epoch * n_batches_total + step) / (n_epochs * n_batches_total)
                print(f"    [{model_name}] ep={epoch+1}/{n_epochs} step={step+1}/{n_batches_total} "
                      f"({pct:.1f}%) loss={total_loss/n_batches:.6f} eta_ep={eta_s:.0f}s")
        avg_loss = total_loss / n_batches
        ep_time = time.time() - t0 - (epoch * (time.time()-t0)/(epoch+1) if epoch > 0 else 0)
        print(f"  >> [{model_name}] Epoch {epoch+1}/{n_epochs}: loss={avg_loss:.6f}, "
              f"elapsed={(time.time()-t0)/60:.1f}min")
    return model


def find_mimic_records(limit=5000):
    records = []
    for prefix in sorted(os.listdir(MIMIC_DIR)):
        ppath = MIMIC_DIR / prefix
        if not ppath.is_dir():
            continue
        for subj in sorted(os.listdir(ppath)):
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
                            "subject_id": subj, "study_id": study,
                            "record_id": rec_id,
                            "dat_path": study_path / f"{rec_id}.dat",
                        })
                        if len(records) >= limit:
                            return records
    return records


# ── Full Fine-Tuning on PTB-XL ──

class PTBXLClassifier(nn.Module):
    def __init__(self, encoder, n_classes, freeze_encoder=False):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(32, n_classes)
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def get_features(self, x):
        f = self.encoder(x)
        return f.mean(dim=-1)

    def forward(self, x):
        f = self.encoder(x)
        f_pooled = f.mean(dim=-1)
        return self.classifier(f_pooled)


def fine_tune_ptbxl(encoder, train_ids, val_ids, signals, labels, n_epochs=10, desc="ft"):
    model = PTBXLClassifier(encoder, n_classes=N_SCP).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_FT)
    criterion = nn.BCEWithLogitsLoss()

    train_sigs = [signals[rid] for rid in train_ids]
    train_lbls = np.stack([labels[rid] for rid in train_ids])
    val_sigs = [signals[rid] for rid in val_ids]
    val_lbls = np.stack([labels[rid] for rid in val_ids])

    def make_batches(sigs, lbls, batch_size):
        idxs = list(range(len(sigs)))
        random.shuffle(idxs)
        for i in range(0, len(idxs), batch_size):
            batch_idx = idxs[i:i+batch_size]
            batch_x = []
            for bi in batch_idx:
                sig = sigs[bi].copy()
                m, s = sig.mean(axis=1, keepdims=True), sig.std(axis=1, keepdims=True)
                sig = (sig - m) / (s + 1e-8)
                batch_x.append(torch.from_numpy(sig).float())
            yield torch.stack(batch_x), torch.from_numpy(lbls[batch_idx]).float()

    t0 = time.time()
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for x, y in make_batches(train_sigs, train_lbls, BATCH_SIZE):
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            n_batches += 1
        avg_loss = total_loss / n_batches
        print(f"    [{desc}] Epoch {epoch+1}/{n_epochs}: train_loss={avg_loss:.4f}, "
              f"elapsed={(time.time()-t0)/60:.1f}min")
    return model


def evaluate_ptbxl(model, test_ids, signals, labels, desc="eval"):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for i in range(0, len(test_ids), BATCH_SIZE):
            batch_ids = test_ids[i:i+BATCH_SIZE]
            batch_x = []
            for rid in batch_ids:
                sig = signals[rid].copy()
                m, s = sig.mean(axis=1, keepdims=True), sig.std(axis=1, keepdims=True)
                sig = (sig - m) / (s + 1e-8)
                batch_x.append(torch.from_numpy(sig).float())
            x = torch.stack(batch_x).to(DEVICE)
            all_preds.append(torch.sigmoid(model(x)).cpu().numpy())
            all_targets.append(np.stack([labels[rid] for rid in batch_ids]))
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    from sklearn.metrics import roc_auc_score
    aurocs = []
    for c in range(N_SCP):
        if y_true[:, c].sum() < 5:
            continue
        try:
            aurocs.append(roc_auc_score(y_true[:, c], y_pred[:, c]))
        except ValueError:
            continue
    macro = float(np.mean(aurocs)) if aurocs else 0.0
    print(f"  >> [{desc}] PTB-XL full FT: macro_auroc={macro:.4f} ({len(aurocs)} classes)")
    return macro


# ── Main ──

def main():
    print("=" * 70)
    print("FM-009: Readiness Gate")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"\nProtocol:")
    print(f"  1. Train SSL: hd32_nb4, time masking, W={WINDOW_SIZE}, {N_EPOCHS_SSL}ep, 5k MIMIC")
    print(f"  2. PTB-XL linear probe (reproducibility — target >= 0.795)")
    print(f"  3. PTB-XL full fine-tune (SSL benefit — pretrained vs random)")
    print(f"  4. Chapman linear probe (generalization to different task)")
    print(f"\nPass criteria:")
    print(f"  - PTB-XL linear probe: macro AUROC >= 0.795")
    print(f"  - PTB-XL full FT: pretrained > random by >= 0.02")
    print(f"  - Chapman linear probe: pretrained > random by >= 0.01")
    print()

    results = {"passed": {}, "metrics": {}}

    # Step 1: Build MIMIC subset
    print("Step 1: Building MIMIC subset...")
    mimic_records = find_mimic_records(limit=SUBSET_SIZE)
    print(f"  {len(mimic_records)} records")

    # Step 2: Load PTB-XL + Chapman
    print("\nStep 2: Loading downstream datasets...")
    ptbxl_signals, ptbxl_labels, ptbxl_train, ptbxl_val, ptbxl_test = load_ptbxl()
    chap_signals, chap_labels, chap_train, chap_val, chap_test = load_chapman()

    # Step 3: Train SSL, save checkpoint
    print("\nStep 3: Training SSL (hd32_nb4, time masking, W=2048)...")
    model = SSLModel(hidden_dim=32, n_blocks=4)
    params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {params:,}")

    train_ds = MimicSSLStream(mimic_records, window_size=WINDOW_SIZE)
    t0 = time.time()
    model = train_ssl(model, train_ds, n_epochs=N_EPOCHS_SSL, model_name="fm009")
    ssl_min = (time.time() - t0) / 60

    # Save checkpoint
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"  Checkpoint saved to {CHECKPOINT_PATH}")

    # Also create random-init model for comparison
    random_model = SSLModel(hidden_dim=32, n_blocks=4)
    random_model.eval()

    # Step 4: PTB-XL linear probe
    print("\nStep 4: PTB-XL linear probe...")
    train_feat = extract_features(model, ptbxl_train, ptbxl_signals, desc="ptbxl_train_feat")
    test_feat = extract_features(model, ptbxl_test, ptbxl_signals, desc="ptbxl_test_feat")
    train_lbl = np.stack([ptbxl_labels[rid] for rid in ptbxl_train])
    test_lbl = np.stack([ptbxl_labels[rid] for rid in ptbxl_test])
    macro_lp, _ = linear_probe(train_feat, train_lbl, test_feat, test_lbl, N_SCP, SCP_CLASSES, desc="ptbxl_lp")
    results["metrics"]["ptbxl_linear_probe"] = macro_lp
    passed_lp = macro_lp >= 0.795
    results["passed"]["ptbxl_linear_probe"] = passed_lp
    print(f"  >> PASS={passed_lp} (target >= 0.795, actual={macro_lp:.4f})")

    # Step 5: PTB-XL full fine-tuning (pretrained vs random)
    print("\nStep 5: PTB-XL full fine-tuning...")

    # 5a: Pretrained
    print("  Fine-tuning pretrained encoder...")
    ft_pretrained = fine_tune_ptbxl(model.encoder, ptbxl_train, ptbxl_val, ptbxl_signals, ptbxl_labels, n_epochs=N_EPOCHS_FT, desc="ft_pretrained")
    auROC_ft_pre = evaluate_ptbxl(ft_pretrained, ptbxl_test, ptbxl_signals, ptbxl_labels, desc="ft_pretrained")
    results["metrics"]["ptbxl_full_ft_pretrained"] = auROC_ft_pre

    # 5b: Random
    print("  Fine-tuning random encoder...")
    ft_random = fine_tune_ptbxl(random_model.encoder, ptbxl_train, ptbxl_val, ptbxl_signals, ptbxl_labels, n_epochs=N_EPOCHS_FT, desc="ft_random")
    auROC_ft_rand = evaluate_ptbxl(ft_random, ptbxl_test, ptbxl_signals, ptbxl_labels, desc="ft_random")
    results["metrics"]["ptbxl_full_ft_random"] = auROC_ft_rand

    ft_gap = auROC_ft_pre - auROC_ft_rand
    passed_ft = ft_gap >= 0.02
    results["passed"]["ptbxl_full_finetune"] = passed_ft
    print(f"  >> Pretrained={auROC_ft_pre:.4f}, Random={auROC_ft_rand:.4f}, Gap={ft_gap:.4f}")
    print(f"  >> PASS={passed_ft} (target gap >= 0.02)")

    # Step 6: Chapman linear probe
    print("\nStep 6: Chapman linear probe...")
    chap_train_feat = extract_features(model, chap_train, chap_signals, desc="chap_train_feat")
    chap_test_feat = extract_features(model, chap_test, chap_signals, desc="chap_test_feat")
    chap_train_lbl = np.stack([chap_labels[rid] for rid in chap_train])
    chap_test_lbl = np.stack([chap_labels[rid] for rid in chap_test])
    macro_chap, _ = linear_probe(chap_train_feat, chap_train_lbl, chap_test_feat, chap_test_lbl, N_CHAPMAN, CHAPMAN_CLASSES, desc="chapman_lp")
    results["metrics"]["chapman_linear_probe"] = macro_chap

    # Random baseline for Chapman
    chap_rnd_feat = extract_features(random_model, chap_test, chap_signals, desc="chap_rnd_feat")
    chap_rnd_lbl = np.stack([chap_labels[rid] for rid in chap_test])
    macro_chap_rnd, _ = linear_probe(chap_train_feat, chap_train_lbl, chap_rnd_feat, chap_test_lbl, N_CHAPMAN, CHAPMAN_CLASSES, desc="chapman_rnd")

    chap_gap = macro_chap - macro_chap_rnd
    passed_chap = chap_gap >= 0.01
    results["passed"]["chapman_linear_probe"] = passed_chap
    print(f"  >> Pretrained={macro_chap:.4f}, Random={macro_chap_rnd:.4f}, Gap={chap_gap:.4f}")
    print(f"  >> PASS={passed_chap} (target gap >= 0.01)")

    # Summary
    all_passed = all(results["passed"].values())
    print("\n" + "=" * 70)
    print("FM-009 READINESS GATE RESULTS")
    print("=" * 70)
    for check, passed in results["passed"].items():
        print(f"  {check:40s} {'✅ PASS' if passed else '❌ FAIL'}")
    print(f"\n  Overall: {'✅ PASS' if all_passed else '❌ FAIL'}")
    if all_passed:
        print("\n  FM-v1 recipe LOCKED:")
        print("    Encoder: ResNet1DEncoder(hd32_nb4, 169k params)")
        print("    Sampling rate: 500 Hz")
        print("    SSL: Masked ECG Modeling (time masking)")
        print("    Curriculum: W=1024 -> 2048 -> 4096")
        print("    Data: MIMIC-IV-ECG (800k SSL)")
        print("\n  Ready for FM-010.")
    else:
        print("\n  Proxy not validated. Investigate before FM-010.")

    results["overall_pass"] = all_passed
    results["ssl_train_min"] = round(ssl_min, 1)
    out_path = PROJECT_ROOT / "foundation_corpus" / "readiness_gate_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {out_path}")


if __name__ == "__main__":
    main()
