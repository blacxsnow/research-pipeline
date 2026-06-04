"""
FM-007B: End-to-End Throughput Audit

Measures actual ECGs/sec using real MIMIC records, real dataloader,
real augmentations, and real masking — no synthetic data.

Compares:
  - Raw disk I/O (read .dat → numpy)
  - Window extraction
  - Z-score normalization
  - Time masking
  - Full forward+backward pass

Expected: 2-5x slowdown vs synthetic benchmark (FM-007A).
"""

import os, sys, time, gc, random
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from collections import defaultdict

from src.models.rpeak_detector import ResNet1DEncoder

MIMIC_DIR = Path("/home/workspace/nexus/assisted-projects/multi-ecg/database/mimic-iv-ecg/files")
N_LEADS = 12
TARGET_FS = 500
TOTAL_MIMIC = 800035


def find_mimic_records(limit: int = 1000) -> list[dict]:
    """Find MIMIC records: returns list of {subject_id, study_id, record_id, hea_path}."""
    records = []
    for prefix in sorted(os.listdir(MIMIC_DIR))[:50]:  # limit scan to 50 prefixes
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
                            "hea_path": study_path / fname,
                            "dat_path": study_path / f"{rec_id}.dat",
                        })
                        if len(records) >= limit:
                            return records
    return records


def read_mimic_dat(dat_path: str, n_leads: int = 12) -> np.ndarray:
    """Read MIMIC .dat file (WFDB format 16, interleaved int16).
    
    Returns: (n_leads, n_samples) float32 array in physical units (mV).
    """
    raw = np.fromfile(dat_path, dtype=np.int16)
    n_samples = raw.shape[0] // n_leads
    signal = raw.reshape((n_samples, n_leads)).T  # (n_leads, n_samples)
    # Convert to mV: WFDB format 16 uses gain=200, so physical = digital / 200
    signal = signal.astype(np.float32) / 200.0
    return signal


class MimicDataset:
    """MIMIC dataset for end-to-end throughput benchmarking.
    
    Reads real .dat files, extracts random windows, normalizes, masks.
    """
    
    def __init__(self, records: list[dict], window_size: int = 2048,
                 mask_ratio: float = 0.4, mask_span: int = 200):
        self.records = records
        self.window_size = window_size
        self.mask_ratio = mask_ratio
        self.mask_span = mask_span  # mask span in samples
    
    def __len__(self):
        return len(self.records) * 5  # 5 windows per record
    
    def _load_record(self, idx: int) -> np.ndarray:
        """Load a MIMIC record and return signal."""
        rec = self.records[idx % len(self.records)]
        signal = read_mimic_dat(str(rec["dat_path"]))
        return signal  # (12, 5000)
    
    def _extract_window(self, signal: np.ndarray) -> np.ndarray:
        """Extract random window."""
        max_start = signal.shape[1] - self.window_size
        if max_start <= 0:
            # Pad if signal is shorter than window
            pad = self.window_size - signal.shape[1]
            signal = np.pad(signal, ((0, 0), (0, pad)))
            start = 0
        else:
            start = random.randint(0, max_start)
        return signal[:, start:start + self.window_size]  # (12, W)
    
    def _normalize(self, window: np.ndarray) -> np.ndarray:
        """Per-lead z-score normalization."""
        means = window.mean(axis=1, keepdims=True)
        stds = window.std(axis=1, keepdims=True)
        stds = np.where(stds < 1e-8, 1.0, stds)
        return (window - means) / stds
    
    def _time_mask(self, window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply random contiguous time masking. Returns (masked_signal, mask)."""
        mask = np.zeros((self.window_size,), dtype=np.float32)
        n_mask = int(self.window_size * self.mask_ratio)
        
        # Create a few contiguous masked spans
        n_spans = max(1, n_mask // self.mask_span)
        masked = window.copy()
        mask_indicator = mask.copy()
        
        for _ in range(n_spans):
            span_len = min(self.mask_span, n_mask - int(mask_indicator.sum()))
            if span_len <= 0:
                break
            start = random.randint(0, self.window_size - span_len)
            masked[:, start:start + span_len] = 0.0
            mask_indicator[start:start + span_len] = 1.0
        
        return masked, mask_indicator
    
    def __getitem__(self, idx: int):
        signal = self._load_record(idx)
        window = self._extract_window(signal)
        window = self._normalize(window)
        corrupted, mask = self._time_mask(window)
        return {
            "signal": torch.from_numpy(corrupted).float(),       # (12, W)
            "target": torch.from_numpy(window).float(),           # (12, W)
            "mask": torch.from_numpy(mask).float(),               # (W,)
        }


class SSLModel(nn.Module):
    def __init__(self, hidden_dim=16, n_blocks=2):
        super().__init__()
        self.encoder = ResNet1DEncoder(in_channels=12, hidden_dim=hidden_dim, n_blocks=n_blocks)
        self.head = nn.Conv1d(hidden_dim, 12, kernel_size=1)
    
    def forward(self, x):
        x = self.encoder(x)  # (B, hd, W//8)
        x = self.head(x)     # (B, 12, W//8)
        x = nn.functional.interpolate(
            x, size=x.shape[-1] * 8, mode="linear", align_corners=False
        )
        return x


def benchmark_pipeline(dataset, model, batch_size=128, n_epochs=2, device="cuda"):
    """Run end-to-end benchmark with real data."""
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True,
    )
    
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Measure one epoch
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    
    n_batches = 0
    n_samples = 0
    t_start = time.time()
    
    for batch in loader:
        signal = batch["signal"].to(device)
        target = batch["target"].to(device)
        mask = batch["mask"].to(device)
        
        out = model(signal)  # (B, 12, W)
        loss = ((out - target) ** 2 * mask.unsqueeze(1)).mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        n_batches += 1
        n_samples += signal.shape[0]
        
        if n_batches >= 20:  # limit to 20 batches for benchmark
            break
    
    torch.cuda.synchronize()
    elapsed = time.time() - t_start
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    
    ecgs_per_sec = n_samples / elapsed
    epoch_hours = TOTAL_MIMIC / ecgs_per_sec / 3600
    
    return {
        "n_samples": n_samples,
        "n_batches": n_batches,
        "elapsed_s": round(elapsed, 2),
        "ecgs_per_sec": round(ecgs_per_sec, 1),
        "samples_per_sec": round(n_samples / elapsed, 1),
        "peak_vram_gb": round(peak_vram, 3),
        "vram_pct": round(peak_vram / 3.68 * 100, 1),
        "epoch_hours": round(epoch_hours, 2),
        "100_epochs_h": round(epoch_hours * 100, 1),
    }


def main():
    print("=" * 70)
    print("FM-007B: End-to-End Throughput Audit")
    print("=" * 70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # Find MIMIC records
    print("\nFinding MIMIC records...")
    records = find_mimic_records(limit=200)
    print(f"  Found {len(records)} records")
    
    if len(records) == 0:
        print("  ERROR: No MIMIC records found")
        return
    
    # Test read speed first
    print("\n--- Raw I/O benchmark ---")
    t0 = time.time()
    n = min(100, len(records))
    for i in range(n):
        signal = read_mimic_dat(str(records[i]["dat_path"]))
    io_time = time.time() - t0
    print(f"  Read {n} records: {io_time:.2f}s ({n/io_time:.0f} records/s)")
    print(f"  Signal shape: {signal.shape}")
    
    # End-to-end benchmarks
    print("\n--- End-to-end benchmarks ---")
    
    configs = [
        ("hd16_nb2, W=1024, bs=128",  16, 2, 1024, 128),
        ("hd16_nb2, W=2048, bs=128",  16, 2, 2048, 128),
        ("hd16_nb2, W=4096, bs=64",   16, 2, 4096, 64),
        ("hd32_nb4, W=2048, bs=64",   32, 4, 2048, 64),
    ]
    
    results = []
    for label, hd, nb, W, bs in configs:
        print(f"\n  Benchmark: {label}")
        try:
            ds = MimicDataset(records, window_size=W, mask_ratio=0.4, mask_span=200)
            model = SSLModel(hidden_dim=hd, n_blocks=nb)
            r = benchmark_pipeline(ds, model, batch_size=bs, device=device)
            r["config"] = label
            r["W"] = W
            r["bs"] = bs
            results.append(r)
            print(f"    ECGs/s: {r['ecgs_per_sec']:.0f} | VRAM: {r['peak_vram_gb']:.2f}G | "
                  f"100 epochs: {r['100_epochs_h']:.0f}h ({r['100_epochs_h']/24:.1f}d)")
        except Exception as e:
            print(f"    FAILED: {e}")
    
    # Comparison table
    print("\n" + "=" * 70)
    print("COMPARISON: Synthetic vs Real Data")
    print("=" * 70)
    print(f"{'Config':>35} | {'Sync ECGs/s':>12} | {'Real ECGs/s':>12} | {'Slowdown':>9}")
    print("-" * 72)
    
    # Reference synthetic numbers from FM-007A
    syn_ref = {
        (1024, 128): 3193,
        (2048, 128): 1499,
        (4096, 64):  906,
    }
    
    for r in results:
        key = (r["W"], r["bs"])
        syn = syn_ref.get(key, "N/A")
        real = r["ecgs_per_sec"]
        if isinstance(syn, (int, float)):
            slowdown = syn / real if real > 0 else float('inf')
            print(f"{r['config']:>35} | {syn:>12.0f} | {real:>12.0f} | {slowdown:>8.1f}x")
        else:
            print(f"{r['config']:>35} | {str(syn):>12} | {real:>12.0f} | {'?':>9}")
    
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    if results:
        worst = max(r['100_epochs_h'] for r in results) if results else 0
        print(f"  Worst-case 100 epochs: {worst:.0f}h ({worst/24:.1f}d)")
        print(f"  Curriculum (1+2+3): estimate below")
        print(f"  FM-010 feasibility: {'YES' if worst < 336 else 'NEEDS OPTIMIZATION'} (336h = 14d limit)")
    print()


if __name__ == "__main__":
    main()
