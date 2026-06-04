"""
FM-010A: Quick Visual Sanity Check

Run after Stage 2 completes. Checks for catastrophic failure before Stage 3.

Deliverables:
  - 16 reconstruction comparison plots (Lead II)
  - 4 error heatmaps (all 12 leads)
  - Loss curves (train + val)
  - Summary metrics

Usage:
  /home/raptor/.miniconda/envs/medresearch/bin/python scripts/fm010a_visual_sanity.py
"""

import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pathlib import Path

from src.models.rpeak_detector import ResNet1DEncoder

PROJECT_ROOT = Path("/home/workspace/nexus/assisted-projects/multi-ecg")
MIMIC_DIR = PROJECT_ROOT / "database" / "mimic-iv-ecg" / "files"
SPLIT_PATH = PROJECT_ROOT / "foundation_corpus" / "splits" / "mimic_iv_ecg_splits.csv"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "fm010_stage2_final.pt"
OUTPUT_DIR = PROJECT_ROOT / "foundation_corpus" / "visual_sanity"
LOG_FILE = PROJECT_ROOT / "foundation_corpus" / "logs" / "fm010_stage2_run.log"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_LEADS = 12
N_EXAMPLES = 16
SEED = 42

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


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


def find_mimic_records_by_subject(subjects, max_records=None):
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


def load_window(rec, window_size=2048):
    signal = read_mimic_dat(str(rec["dat_path"]))
    W = window_size
    max_start = max(0, signal.shape[1] - W)
    start = np.random.randint(0, max_start) if max_start > 0 else 0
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
        start = np.random.randint(0, W - span)
        masked[:, start:start + span] = 0.0
        mask[start:start + span] = 1.0
    return masked, mask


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


def load_checkpoint(model, path):
    state = torch.load(path, map_location=DEVICE)
    model.load_state_dict(state["model_state"])
    return state.get("epoch", 0), state.get("stage", 1)


def parse_loss_curves(log_path):
    epochs = []
    train_losses = []
    val_epochs = []
    val_losses = []
    best_val = float("inf")
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if "Epoch" in line and "train_loss=" in line and "step=" not in line:
                parts = line.split()
                ep_str = parts[2] if len(parts) > 2 else ""
                ep = int(ep_str.split("/")[0].rstrip(":"))
                loss = float(line.split("train_loss=")[-1].split(",")[0])
                if not epochs or epochs[-1] != ep:
                    epochs.append(ep)
                    train_losses.append(loss)
            elif "Validation:" in line and "val_loss=" in line:
                val_loss = float(line.split("val_loss=")[-1])
                val_epochs.append(epochs[-1] if epochs else 0)
                val_losses.append(val_loss)
                if val_loss < best_val:
                    best_val = val_loss
    return epochs, train_losses, val_epochs, val_losses, best_val


def plot_loss_curves(epochs, train_losses, val_epochs, val_losses, best_val, save_path):
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.plot(epochs, train_losses, "b-", label="Train", linewidth=1.5)
    if val_epochs:
        ax.plot(val_epochs, val_losses, "ro-", label="Val", linewidth=1.5, markersize=5)
        ax.axhline(best_val, color="g", linestyle="--", alpha=0.5, label=f"Best val = {best_val:.6f}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (masked only)")
    ax.set_title("FM-010 Stage 2 — Loss Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_reconstructions(examples, save_path):
    n = len(examples)
    fig, axes = plt.subplots(n, 3, figsize=(18, 3 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    for i, ex in enumerate(examples):
        t = np.arange(ex["orig"].shape[-1])
        li = ex["lead_idx"]

        ax0 = axes[i, 0]
        ax0.plot(t, ex["orig"][li], "k-", linewidth=0.5, alpha=0.7)
        ax0.plot(t, ex["corrupted"][li], "r-", linewidth=0.5, alpha=0.4)
        ax0.set_ylabel(f"Lead {ex['lead_name']}")
        if i == 0:
            ax0.set_title("Original vs Masked (red)")
        ax0.set_xlim(0, len(t))

        ax1 = axes[i, 1]
        ax1.plot(t, ex["orig"][li], "k-", linewidth=0.5, alpha=0.4, label="Original")
        ax1.plot(t, ex["recon"][li], "b-", linewidth=0.7, label="Reconstructed")
        for s in range(0, len(t), 200):
            if ex["mask"][s] > 0:
                ax1.axvspan(s, min(s+200, len(t)), color="red", alpha=0.05)
        if i == 0:
            ax1.set_title("Original vs Reconstruction")
        ax1.set_xlim(0, len(t))
        if i == n - 1:
            ax1.legend(fontsize=8, loc="lower right")

        ax2 = axes[i, 2]
        err = ex["recon"][li] - ex["orig"][li]
        ax2.plot(t, err, "purple", linewidth=0.5)
        ax2.fill_between(t, 0, err, color="purple", alpha=0.15)
        ax2.axhline(0, color="gray", linewidth=0.3)
        if i == 0:
            ax2.set_title("Reconstruction Error")
        ax2.set_xlim(0, len(t))

    fig.suptitle("FM-010A: Reconstruction Sanity Check", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_error_heatmaps(examples, save_path):
    fig, axes = plt.subplots(4, 1, figsize=(14, 10))
    for i in range(4):
        ex = examples[i]
        err = (ex["recon"] - ex["orig"]) * ex["mask"].reshape(1, -1)
        masked_err = np.where(ex["mask"] > 0, err, np.nan)
        im = axes[i].imshow(masked_err, aspect="auto", cmap="RdBu_r",
                            vmin=-1.5, vmax=1.5, interpolation="nearest")
        axes[i].set_yticks(range(len(LEAD_NAMES)))
        axes[i].set_yticklabels(LEAD_NAMES, fontsize=7)
        axes[i].set_xlabel("Time (samples)")
        axes[i].set_title(f"Example {i+1}: Lead-wise Error in Masked Regions")
        plt.colorbar(im, ax=axes[i], fraction=0.02, pad=0.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    np.random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output: {OUTPUT_DIR}")

    print("Loading model...")
    model = SSLModel(hidden_dim=32, n_blocks=4).to(DEVICE)
    model.eval()
    epoch, stage = load_checkpoint(model, CHECKPOINT_PATH)
    print(f"  Checkpoint: Stage {stage}, Epoch {epoch}")

    print("Loading val subjects...")
    val_subjects = load_subject_split(SPLIT_PATH, "val")
    val_records = find_mimic_records_by_subject(val_subjects, max_records=500)
    print(f"  Val records: {len(val_records)}")

    print("Generating reconstructions...")
    examples = []
    metrics_sum = {"mse_masked": 0.0, "mse_unmasked": 0.0, "corr_masked": 0.0, "corr_unmasked": 0.0}

    for idx in range(N_EXAMPLES):
        rec = val_records[idx % len(val_records)]
        window = load_window(rec)
        corrupted, mask = time_mask(window)

        inp = torch.from_numpy(corrupted).float().unsqueeze(0).to(DEVICE)
        tgt = torch.from_numpy(window).float()

        with torch.no_grad():
            out = model(inp)

        recon = out.squeeze(0).cpu().numpy()
        orig = tgt.numpy()

        mask_t = mask.reshape(1, -1)

        per_element_mse_masked = ((recon - orig) ** 2 * mask_t).sum() / (mask_t.sum() * 12 + 1e-8)
        per_element_mse_unmasked = ((recon - orig) ** 2 * (1 - mask_t)).sum() / ((1 - mask_t).sum() * 12 + 1e-8)

        recon_masked = recon * mask_t
        orig_masked = orig * mask_t
        recon_unmasked = recon * (1 - mask_t)
        orig_unmasked = orig * (1 - mask_t)

        def corr(a, b):
            a = a.ravel()
            b = b.ravel()
            if a.std() < 1e-8 or b.std() < 1e-8:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])

        c_masked = corr(recon_masked, orig_masked)
        c_unmasked = corr(recon_unmasked, orig_unmasked)

        metrics_sum["mse_masked"] += per_element_mse_masked
        metrics_sum["mse_unmasked"] += per_element_mse_unmasked
        metrics_sum["corr_masked"] += c_masked
        metrics_sum["corr_unmasked"] += c_unmasked

        examples.append({
            "orig": orig,
            "corrupted": corrupted,
            "recon": recon,
            "mask": mask,
            "lead_idx": 1,
            "lead_name": "II",
            "record_id": rec["record_id"],
        })

    avg = {k: v / N_EXAMPLES for k, v in metrics_sum.items()}
    print("\n=== Per-Element Metrics (avg over 16 examples) ===")
    print(f"  Masked MSE:   {avg['mse_masked']:.6f}")
    print(f"  Unmasked MSE: {avg['mse_unmasked']:.6f}")
    print(f"  Masked corr:   {avg['corr_masked']:.4f}")
    print(f"  Unmasked corr: {avg['corr_unmasked']:.4f}")
    print(f"  Expected masked MSE (from train loss 0.236 / 0.4): {0.236/0.4:.6f}")

    pass_flags = {
        "masked_mse < 1.0": avg["mse_masked"] < 1.0,
        "masked_corr > 0.4": avg["corr_masked"] > 0.4,
        "unmasked_mse < 0.5": avg["mse_unmasked"] < 0.5,
        "unmasked_corr > 0.7": avg["corr_unmasked"] > 0.7,
    }
    print("\n=== Sanity Check Flags ===")
    for k, v in pass_flags.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    all_pass = all(pass_flags.values())
    print(f"\n  >>> OVERALL: {'ALL CHECKS PASS' if all_pass else 'SOME CHECKS FAILED'} <<<")

    serializable = {
        "avg": {k: float(v) for k, v in avg.items()},
        "checks": {k: bool(v) for k, v in pass_flags.items()},
        "overall_pass": bool(all_pass),
    }
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(serializable, f, indent=2)

    print("Plotting reconstruction comparisons...")
    plot_reconstructions(examples, OUTPUT_DIR / "reconstructions.png")

    print("Plotting error heatmaps...")
    plot_error_heatmaps(examples, OUTPUT_DIR / "error_heatmaps.png")

    if LOG_FILE.exists():
        print("Plotting loss curves...")
        epochs, train_losses, val_epochs, val_losses, best_val = parse_loss_curves(LOG_FILE)
        plot_loss_curves(epochs, train_losses, val_epochs, val_losses, best_val,
                         OUTPUT_DIR / "loss_curves.png")
        print(f"  Best val loss: {best_val:.6f}")

    print(f"\nDone. Results in {OUTPUT_DIR}")
    print(f"  {OUTPUT_DIR / 'reconstructions.png'}")
    print(f"  {OUTPUT_DIR / 'error_heatmaps.png'}")
    print(f"  {OUTPUT_DIR / 'loss_curves.png'}")
    print(f"  {OUTPUT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
