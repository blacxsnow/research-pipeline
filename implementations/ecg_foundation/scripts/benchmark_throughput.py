"""
FM-007A: Throughput Benchmark

Measures actual ECGs/sec, VRAM, and GPU utilization for the proposed
12-lead SSL encoder at multiple window lengths and batch sizes.

Window lengths:
  W=1024 (2s at 500 Hz)
  W=2048 (4s)
  W=4096 (8s)

This benchmark answers:
  - Can 100 epochs of MIMIC pretraining complete in <14 days?
  - What is the maximum feasible batch size per window length?
  - Is VRAM a binding constraint or are we compute-bound?
"""

import time
import gc
import torch
import torch.nn as nn
import numpy as np

from src.models.rpeak_detector import ResNet1DEncoder


class SSLEncoder(nn.Module):
    """Multi-lead encoder for SSL pretraining.

    Architecture:
      Lead Embedding (after stem):
        nn.Embedding(12, hidden_dim) — added to stem output
        Broadcast over temporal dimension: (B, hd, W//8)

      Encoder: ResNet1DEncoder with in_channels=12

    Input:  (B, 12, W)
    Output: (B, hidden_dim, W//8)
    """

    def __init__(self, hidden_dim: int = 16, n_blocks: int = 2):
        super().__init__()
        self.encoder = ResNet1DEncoder(
            in_channels=12, hidden_dim=hidden_dim, n_blocks=n_blocks
        )
        self.lead_embedding = nn.Embedding(12, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder.stem(x)       # (B, 32, W)
        x = self.encoder.stage1(x)     # (B, 64, W//2)
        x = self.encoder.stage2(x)     # (B, hd, W//4)
        # Inject lead embedding after stage 2 (before final downsampling)
        # Shape: (B, hd, W//4) + (12, hd) broadcast -> (B, hd, W//4)
        lead_ids = self.lead_embedding.weight.sum(dim=0, keepdim=True)  # (1, hd)
        x = x + lead_ids.unsqueeze(-1)  # (B, hd, W//4)
        x = self.encoder.stage3(x)     # (B, hd, W//8)
        return x


class SSLModel(nn.Module):
    """Full SSL model: encoder + reconstruction head."""

    def __init__(self, hidden_dim: int = 16, n_blocks: int = 2):
        super().__init__()
        self.encoder = SSLEncoder(hidden_dim=hidden_dim, n_blocks=n_blocks)
        self.head = nn.Conv1d(hidden_dim, 12, kernel_size=1)  # reconstruct 12 leads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)          # (B, hd, W//8)
        recon = self.head(features)         # (B, 12, W//8)
        recon = nn.functional.interpolate(
            recon, size=x.shape[-1], mode="linear", align_corners=False
        )                                   # (B, 12, W)
        return recon


def benchmark_config(model, batch_size: int, window_size: int, device: torch.device,
                     n_warmup: int = 10, n_measure: int = 50) -> dict:
    """Measure throughput and VRAM for a single config."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    x = torch.randn(batch_size, 12, window_size, device=device)
    model = model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Warmup
    for _ in range(n_warmup):
        out = model(x)
        loss = out.mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    # Measure
    torch.cuda.synchronize(device)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(n_measure):
        out = model(x)
        loss = out.mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    end_event.record()

    torch.cuda.synchronize(device)
    elapsed_ms = start_event.elapsed_time(end_event)
    elapsed_s = elapsed_ms / 1000.0

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)  # GB
    current_vram = torch.cuda.memory_allocated(device) / (1024 ** 3)

    total_ecgs = batch_size * n_measure
    ecgs_per_sec = total_ecgs / elapsed_s
    windows_per_sec = n_measure / elapsed_s

    return {
        "batch_size": batch_size,
        "window_size": window_size,
        "window_sec": window_size / 500.0,
        "n_measure": n_measure,
        "total_time_s": round(elapsed_s, 2),
        "ecgs_per_sec": round(ecgs_per_sec, 1),
        "windows_per_sec": round(windows_per_sec, 1),
        "ms_per_step": round(elapsed_ms / n_measure, 2),
        "peak_vram_gb": round(peak_vram, 3),
        "current_vram_gb": round(current_vram, 3),
        "vram_pct": round(peak_vram / 3.68 * 100, 1),
        "epoch_hours": round((800035 / ecgs_per_sec) / 3600, 2) if ecgs_per_sec > 0 else float('inf'),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print()

    # Model configs
    configs = [
        ("hd16_nb2 (small)", 16, 2),
        ("hd32_nb4 (medium)", 32, 4),
        ("hd64_nb4 (large)", 64, 4),
    ]

    batch_sizes = [64, 128, 256]
    window_sizes = [1024, 2048, 4096]

    # First, compare window sizes at fixed model/batch
    print("=" * 80)
    print("BENCHMARK A: Window length sweep (hd16_nb2, bs=128)")
    print("=" * 80)
    model = SSLModel(hidden_dim=16, n_blocks=2)
    model.to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {params:,}")
    print()
    print(f"{'W':>6} | {'W(s)':>5} | {'bs':>4} | {'ECGs/s':>8} | {'ms/step':>8} | {'VRAM':>6} | {'epoch':>8}")
    print("-" * 60)
    for W in window_sizes:
        r = benchmark_config(model, batch_size=128, window_size=W, device=device)
        print(f"{W:>6} | {r['window_sec']:>5.1f} | {r['batch_size']:>4} | "
              f"{r['ecgs_per_sec']:>8.0f} | {r['ms_per_step']:>8.2f} | "
              f"{r['peak_vram_gb']:>5.2f}G | {r['epoch_hours']:>7.1f}h")

    # Then, batch size sweep at each window size
    print()
    print("=" * 80)
    print("BENCHMARK B: Batch size sweep (hd16_nb2)")
    print("=" * 80)
    print(f"{'W':>6} | {'bs':>4} | {'ECGs/s':>8} | {'ms/step':>8} | {'VRAM':>6} | {'epoch':>8}")
    print("-" * 54)
    for W in window_sizes:
        for bs in batch_sizes:
            try:
                r = benchmark_config(model, batch_size=bs, window_size=W, device=device)
                print(f"{W:>6} | {bs:>4} | {r['ecgs_per_sec']:>8.0f} | "
                      f"{r['ms_per_step']:>8.2f} | {r['peak_vram_gb']:>5.2f}G | "
                      f"{r['epoch_hours']:>7.1f}h")
            except RuntimeError as e:
                print(f"{W:>6} | {bs:>4} | OOM: {str(e)[:50]}")

    # Finally, model size sweep
    print()
    print("=" * 80)
    print("BENCHMARK C: Model size sweep (bs=128, W=2048)")
    print("=" * 80)
    print(f"{'Model':>20} | {'Params':>8} | {'ECGs/s':>8} | {'ms/step':>8} | {'VRAM':>6} | {'epoch':>8}")
    print("-" * 70)
    for name, hd, nb in configs:
        m = SSLModel(hidden_dim=hd, n_blocks=nb)
        m.to(device)
        p = sum(p.numel() for p in m.parameters())
        try:
            r = benchmark_config(m, batch_size=128, window_size=2048, device=device)
            print(f"{name:>20} | {p:>8,} | {r['ecgs_per_sec']:>8.0f} | "
                  f"{r['ms_per_step']:>8.2f} | {r['peak_vram_gb']:>5.2f}G | "
                  f"{r['epoch_hours']:>7.1f}h")
        except RuntimeError as e:
            print(f"{name:>20} | {p:>8,} | OOM: {str(e)[:50]}")

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    # Best config for each window size (hd16_nb2, max batch size that fits)
    print()
    print("Recommended configs for MIMIC pretraining (80k ECGs, 100 epochs):")
    for W in [1024, 2048, 4096]:
        for bs in [256, 128, 64]:
            try:
                r = benchmark_config(model, batch_size=bs, window_size=W, device=device)
                total_hours = r["epoch_hours"] * 100
                print(f"  W={W:>5} ({W/500:.1f}s), bs={bs:>3}: {r['ecgs_per_sec']:>7.0f} ECGs/s, "
                      f"{r['peak_vram_gb']:.2f}G VRAM, 100 epochs ≈ {total_hours:.0f}h ({total_hours/24:.1f}d)")
                break
            except RuntimeError:
                continue


if __name__ == "__main__":
    main()
