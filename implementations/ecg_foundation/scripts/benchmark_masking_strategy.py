"""
FM-008C: Masking Strategy Audit

Compares 3 masking strategies for SSL pretraining:
  1. Time masking  — mask random time spans (current approach)
  2. Lead masking  — mask entire leads, reconstruct from remaining leads
  3. Hybrid masking — mask time spans AND entire leads simultaneously

Fixed: hd32_nb4, W=2048, 5k MIMIC subset, linear probe on PTB-XL.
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
SUBSET_SIZE = 5000
WINDOW_SIZE = 2048
N_EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

N_LEADS = 12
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
N_CLASSES = len(SCP_CLASSES)
SCP_TO_IDX = {c: i for i, c in enumerate(SCP_CLASSES)}


# ── Masking Strategies ──

class TimeMasking:
    """Standard time masking — mask random spans across all leads.
    Returns mask of shape (W,) where 1 = masked element.
    """
    def __init__(self, mask_ratio=0.4, mask_span=200):
        self.mask_ratio = mask_ratio
        self.mask_span = mask_span

    def __call__(self, window, W):
        masked = window.copy()
        mask = np.zeros(W, dtype=np.float32)
        n_mask = int(W * self.mask_ratio)
        n_spans = max(1, n_mask // self.mask_span)
        for _ in range(n_spans):
            span = min(self.mask_span, n_mask - int(mask.sum()))
            if span <= 0:
                break
            start = random.randint(0, W - span)
            masked[:, start:start+span] = 0.0
            mask[start:start+span] = 1.0
        return masked, mask


class LeadMasking:
    """Lead masking — randomly mask some entire leads.
    Returns mask of shape (12, W) where 1 = masked element.
    n_masked_leads: number of leads to mask entirely (default 3 of 12 = 25%).
    """
    def __init__(self, n_masked_leads=3):
        self.n_masked_leads = n_masked_leads

    def __call__(self, window, W):
        masked = window.copy()
        mask = np.zeros((N_LEADS, W), dtype=np.float32)
        leads = random.sample(range(N_LEADS), self.n_masked_leads)
        for lead in leads:
            masked[lead, :] = 0.0
            mask[lead, :] = 1.0
        return masked, mask


class HybridMasking:
    """Hybrid masking — mask time spans AND entire leads simultaneously.
    Returns mask of shape (12, W) where 1 = masked element.
    """
    def __init__(self, mask_ratio=0.4, mask_span=200, n_masked_leads=2):
        self.time_masker = TimeMasking(mask_ratio, mask_span)
        self.lead_masker = LeadMasking(n_masked_leads)

    def __call__(self, window, W):
        masked = window.copy()
        _, time_mask = self.time_masker(window, W)
        _, lead_mask = self.lead_masker(window, W)

        # Apply time masking
        time_mask_bc = np.broadcast_to(time_mask.reshape(1, W), (N_LEADS, W))
        masked[time_mask_bc > 0] = 0.0

        # Apply lead masking
        masked[lead_mask > 0] = 0.0

        # Combined mask
        mask = np.maximum(time_mask_bc, lead_mask)
        return masked, mask


MASK_STRATEGIES = {
    "time": TimeMasking(mask_ratio=0.4, mask_span=200),
    "lead": LeadMasking(n_masked_leads=3),
    "hybrid": HybridMasking(mask_ratio=0.4, mask_span=200, n_masked_leads=2),
}

# Mask shapes per strategy
MASK_SHAPES = {
    "time": (WINDOW_SIZE,),        # (W,) -> unsqueezed to (1, W)
    "lead": (N_LEADS, WINDOW_SIZE),  # (12, W)
    "hybrid": (N_LEADS, WINDOW_SIZE),# (12, W)
}


# ── Streaming MIMIC Dataset ──

def read_mimic_dat(path):
    raw = np.fromfile(path, dtype=np.int16)
    n = raw.shape[0] // N_LEADS
    return raw.reshape((n, N_LEADS)).T.astype(np.float32) / 200.0


class MimicSSLStream(torch.utils.data.Dataset):
    def __init__(self, records, window_size=2048, strategy="time"):
        self.records = records
        self.window_size = window_size
        self.strategy = strategy
        self.mask_fn = MASK_STRATEGIES[strategy]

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

    def __getitem__(self, idx):
        rec = self.records[idx % len(self.records)]
        window = self._load_window(rec["dat_path"])
        corrupted, mask = self.mask_fn(window, self.window_size)
        return {
            "signal": torch.from_numpy(corrupted).float(),
            "target": torch.from_numpy(window).float(),
            "mask": torch.from_numpy(mask).float(),
        }


# ── SSL Model (hd32_nb4 fixed) ──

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


# ── PTB-XL Linear Probe ──

def load_ptbxl_data():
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
                label = np.zeros(N_CLASSES, dtype=np.float32)
                for code in scp_dict:
                    if code in SCP_TO_IDX:
                        label[SCP_TO_IDX[code]] = 1.0
                labels[rid] = label
            except Exception:
                continue

    train_ids = [rid for rid, f in split_map.items() if rid in signals and f <= 8]
    test_ids = [rid for rid, f in split_map.items() if rid in signals and f == 10]
    print(f"  PTB-XL: {len(signals)} loaded, train={len(train_ids)}, test={len(test_ids)}")
    return signals, labels, train_ids, test_ids


def extract_features(model, record_ids, signals, batch_size=64, desc="features"):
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
        if batch_idx % 20 == 0 or batch_idx == n_batches:
            pct = 100.0 * batch_idx / n_batches
            eta_s = (time.time() - t0) / batch_idx * (n_batches - batch_idx)
            print(f"    [{desc}] batch={batch_idx}/{n_batches} ({pct:.0f}%) eta={eta_s:.0f}s")

    print(f"  >> [{desc}] DONE: {n_total} records in {time.time()-t0:.0f}s")
    return np.concatenate(all_feat)


def evaluate_linear_probe(train_feat, train_lbl, test_feat, test_lbl, desc="probe"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    n_classes = len(SCP_CLASSES)
    class_scores = {}
    t0 = time.time()
    n_evaluated = 0

    for cls_idx, cls_name in enumerate(SCP_CLASSES):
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
        class_scores[cls_name] = {
            "n_train_pos": int(y_train.sum()),
            "n_test_pos": int(y_test.sum()),
            "auroc": round(auc, 4) if auc is not None else None,
        }
        n_evaluated += 1

        if n_evaluated % 15 == 0:
            elapsed = time.time() - t0
            rate = n_evaluated / elapsed if elapsed > 0 else 0
            eta_s = (n_classes - n_evaluated) / rate if rate > 0 else 0
            print(f"    [{desc}] {cls_name}: trained {n_evaluated}/{n_classes} classes "
                  f"({100*n_evaluated/n_classes:.0f}%) eta={eta_s:.0f}s")

    aurocs = [s["auroc"] for s in class_scores.values() if s["auroc"] is not None]
    macro = float(np.mean(aurocs)) if aurocs else 0.0
    print(f"  >> [{desc}] DONE: {n_evaluated} classes, macro_auroc={macro:.4f}, "
          f"elapsed={time.time()-t0:.0f}s")
    return macro, class_scores


def train_ssl(model, dataset, n_epochs=20, batch_size=64, model_name="model", strategy="time"):
    n_total = len(dataset)
    n_batches_total = (n_total + batch_size - 1) // batch_size
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True
    )
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    t_run_start = time.time()

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0
        t_ep_start = time.time()

        for step, batch in enumerate(loader):
            sig = batch["signal"].to(DEVICE)
            tgt = batch["target"].to(DEVICE)
            msk = batch["mask"].to(DEVICE)
            out = model(sig)

            # Per-channel masking: apply mask appropriately
            if strategy == "time":
                # mask shape (W,) -> unsqueeze to (1, W) -> broadcast to (12, W)
                loss = ((out - tgt) ** 2 * msk.unsqueeze(1)).mean()
            else:
                # mask shape (12, W) -> apply directly
                loss = ((out - tgt) ** 2 * msk).mean()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            n_batches += 1

            if step > 0 and step % 25 == 0:
                steps_per_s = (step + 1) / (time.time() - t_ep_start)
                eta_s = (n_batches_total - step - 1) / steps_per_s if steps_per_s > 0 else 0
                cum_epochs = epoch * n_batches_total + step
                total_steps = n_epochs * n_batches_total
                pct = 100.0 * cum_epochs / total_steps
                elapsed_h = (time.time() - t_run_start) / 3600
                eta_total_s = (total_steps - cum_epochs) / (cum_epochs / (time.time() - t_run_start)) if cum_epochs > 0 else 0
                print(f"    [{model_name}] ep={epoch+1}/{n_epochs} step={step+1}/{n_batches_total} "
                      f"({pct:.1f}%) loss={total_loss/n_batches:.6f} "
                      f"eta_ep={eta_s:.0f}s eta_total={eta_total_s/3600:.1f}h "
                      f"elapsed={elapsed_h:.1f}h")

        avg_loss = total_loss / n_batches
        ep_time = time.time() - t_ep_start
        throughput = n_total / ep_time
        print(f"  >> [{model_name}] Epoch {epoch+1}/{n_epochs} DONE: loss={avg_loss:.6f}, "
              f"{ep_time:.0f}s ({throughput:.0f} windows/s), "
              f"total_elapsed={(time.time()-t_run_start)/3600:.1f}h")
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
                            "subject_id": subj,
                            "study_id": study,
                            "record_id": rec_id,
                            "dat_path": study_path / f"{rec_id}.dat",
                        })
                        if len(records) >= limit:
                            return records
    return records


def main():
    print("=" * 70)
    print("FM-008C: Masking Strategy Audit")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"RAM-safe: streaming .dat reads, no pre-caching")
    print(f"  Subset: {SUBSET_SIZE} MIMIC records")
    print(f"  Model: hd32_nb4 (169k params, fixed)")
    print(f"  Window: W={WINDOW_SIZE} ({WINDOW_SIZE/500:.1f}s @ 500 Hz)")
    print(f"  Strategies: time, lead, hybrid")
    print(f"  Epochs per config: {N_EPOCHS}, batch_size: {BATCH_SIZE}")
    print(f"  Evaluation: linear probe on PTB-XL ({N_CLASSES} SCP classes)")
    print()

    # Step 1: Build MIMIC subset (shared across configs)
    print("Step 1: Building MIMIC subset...")
    mimic_records = find_mimic_records(limit=SUBSET_SIZE)
    print(f"  {len(mimic_records)} records")

    # Step 2: Load PTB-XL (shared)
    print("\nStep 2: Loading PTB-XL...")
    ptbxl_signals, ptbxl_labels, ptbxl_train_ids, ptbxl_test_ids = load_ptbxl_data()

    # Step 3: Masking strategy sweep
    print("\nStep 3: Masking strategy comparison...")
    strategies = ["time", "lead", "hybrid"]
    results = {}

    for strategy in strategies:
        print(f"\n  {'='*50}")
        print(f"  Strategy: {strategy}")
        mask_desc = {
            "time": "mask 40% time spans across all leads",
            "lead": "mask 3 of 12 leads entirely (25%)",
            "hybrid": "mask 40% time + 2 entire leads",
        }
        print(f"    {mask_desc[strategy]}")
        print(f"  {'='*50}")

        model = SSLModel(hidden_dim=32, n_blocks=4)
        params = sum(p.numel() for p in model.parameters())
        print(f"  Params: {params:,}")

        train_ds = MimicSSLStream(mimic_records, window_size=WINDOW_SIZE, strategy=strategy)
        print(f"  Dataset: {len(mimic_records)} records x 3 windows = {len(train_ds)} samples")

        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
        gc.collect()

        t0 = time.time()
        model = train_ssl(model, train_ds, n_epochs=N_EPOCHS, batch_size=BATCH_SIZE,
                          model_name=strategy, strategy=strategy)
        train_min = (time.time() - t0) / 60

        peak_vram_gb = 0.0
        if DEVICE.type == "cuda":
            peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)

        total_windows = len(train_ds) * N_EPOCHS
        throughput = total_windows / (train_min * 60)

        print(f"  Extracting PTB-XL features...")
        train_feat = extract_features(model, ptbxl_train_ids, ptbxl_signals, desc=f"{strategy}_train_feat")
        test_feat = extract_features(model, ptbxl_test_ids, ptbxl_signals, desc=f"{strategy}_test_feat")
        train_lbl = np.stack([ptbxl_labels[rid] for rid in ptbxl_train_ids])
        test_lbl = np.stack([ptbxl_labels[rid] for rid in ptbxl_test_ids])

        print(f"  Linear probe...")
        macro_auroc, class_scores = evaluate_linear_probe(train_feat, train_lbl, test_feat, test_lbl, desc=f"{strategy}_probe")

        results[strategy] = {
            "strategy": strategy,
            "description": mask_desc[strategy],
            "params": params,
            "train_min": round(train_min, 1),
            "throughput_windows_per_s": round(throughput, 0),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "macro_auroc": round(macro_auroc, 4),
            "n_classes": len(class_scores),
        }
        print(f"  macro_auroc={macro_auroc:.4f}, train={train_min:.1f}min, "
              f"throughput={throughput:.0f} w/s, vram={peak_vram_gb:.3f} GB")

        out_path = PROJECT_ROOT / "foundation_corpus" / "masking_strategy_results.json"
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  >> Intermediate results saved to {out_path}")

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "=" * 70)
    print("MASKING STRATEGY RESULTS")
    print("=" * 70)
    header = f"{'Strategy':>10} | {'Duration':>8} | {'Throughput':>12} | {'VRAM':>8} | {'Macro AUROC':>12}"
    print(header)
    print("-" * len(header))
    for strat in strategies:
        r = results[strat]
        print(f"{r['strategy']:>10} | {r['train_min']:>7.1f}m | {r['throughput_windows_per_s']:>10.0f}w/s | "
              f"{r['peak_vram_gb']:>7.3f}G | {r['macro_auroc']:>12.4f}")

    if len(results) >= 2:
        best = max(results, key=lambda k: results[k]["macro_auroc"])
        worst = min(results, key=lambda k: results[k]["macro_auroc"])
        gap = results[best]["macro_auroc"] - results[worst]["macro_auroc"]
        print(f"\n  Best: {best} ({results[best]['macro_auroc']:.4f})")
        print(f"  Worst: {worst} ({results[worst]['macro_auroc']:.4f})")
        print(f"  Gap: {gap:.4f}")
        if gap > 0.01:
            print(f"  VERDICT: Masking strategy matters (gap > 0.01). Recommend {best}.")
        else:
            print(f"  VERDICT: Masking strategies produce similar results (gap <= 0.01).")
        print(f"  Recommendation: Select {best} for FM-v1.")

    out_path = PROJECT_ROOT / "foundation_corpus" / "masking_strategy_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {out_path}")


if __name__ == "__main__":
    main()
