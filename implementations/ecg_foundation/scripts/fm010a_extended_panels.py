"""
FM-010A-Extended: 256-sample Original/Masked/Reconstruction/Error panels.
Uses Stage 2 checkpoint, MIMIC val records.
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
OUTPUT_DIR = PROJECT_ROOT / "foundation_corpus" / "visual_sanity" / "extended"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_LEADS = 12
N_EXAMPLES = 256
SEED = 42
np.random.seed(SEED)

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


def main():
    out_dir = OUTPUT_DIR / "recon_panels_256"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Output: {out_dir}")
    print("Loading model...")
    model = SSLModel(hidden_dim=32, n_blocks=4).to(DEVICE)
    load_checkpoint(model, CHECKPOINT_PATH)
    model.eval()
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")

    print("Loading val subjects...")
    val_subjects = load_subject_split(SPLIT_PATH, "val")
    val_records = find_mimic_records_by_subject(val_subjects, max_records=2000)
    print(f"  Val records: {len(val_records)}")

    print(f"Generating {N_EXAMPLES} reconstructions...")
    lead_metrics = {li: {"mse_masked": [], "mse_unmasked": [], "corr_masked": [], "corr_unmasked": []}
                    for li in range(N_LEADS)}

    for idx in range(N_EXAMPLES):
        rec = val_records[idx % len(val_records)]
        window = load_window(rec)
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

        if (idx + 1) % 50 == 0:
            print(f"  [{idx+1}/{N_EXAMPLES}]")

    # Aggregate metrics
    agg = {k: {"mean": float(np.mean([lead_metrics[li][k] for li in range(N_LEADS)])),
               "median": float(np.median([lead_metrics[li][k] for li in range(N_LEADS)]))}
           for k in ["mse_masked", "mse_unmasked", "corr_masked", "corr_unmasked"]}
    print(f"\nAggregate metrics:")
    print(f"  Masked MSE:   {agg['mse_masked']['mean']:.4f} (median {agg['mse_masked']['median']:.4f})")
    print(f"  Unmasked MSE: {agg['mse_unmasked']['mean']:.4f}")
    print(f"  Masked corr:   {agg['corr_masked']['mean']:.4f}")
    print(f"  Unmasked corr: {agg['corr_unmasked']['mean']:.4f}")

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(agg, f, indent=2)

    # Plot 4-column panels: Original / Masked / Reconstruction / Error
    print("Plotting reconstruction panels (4 columns)...")
    cols = 4
    rows = 16  # 16 rows × 4 cols = 64 panels per figure, 4 figures total
    examples_per_fig = rows * 1
    n_figures = (N_EXAMPLES + examples_per_fig - 1) // examples_per_fig

    for fig_idx in range(n_figures):
        start_idx = fig_idx * examples_per_fig
        end_idx = min(start_idx + examples_per_fig, N_EXAMPLES)
        batch_n = end_idx - start_idx

        fig, axes = plt.subplots(batch_n, cols, figsize=(20, 2.5 * batch_n))
        if batch_n == 1:
            axes = axes.reshape(1, -1)

        for row in range(batch_n):
            idx = start_idx + row
            rec = val_records[idx % len(val_records)]
            window = load_window(rec)
            corrupted, mask = time_mask(window)
            inp = torch.from_numpy(corrupted).float().unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                out = model(inp)
            recon = out.squeeze(0).cpu().numpy()
            orig = window
            li = 1  # Lead II
            t = np.arange(orig.shape[-1])

            # Col 0: Original
            ax = axes[row, 0]
            ax.plot(t, orig[li], "k-", linewidth=0.4)
            ax.set_xlim(0, len(t))
            ax.set_ylabel(f"Ex {idx+1}" if row < batch_n - 1 else f"Ex {idx+1}\nLead II")
            if row == 0:
                ax.set_title("Original")
            ax.set_xticks([])
            ax.set_yticks([])

            # Col 1: Masked
            ax = axes[row, 1]
            ax.plot(t, corrupted[li], "r-", linewidth=0.4, alpha=0.6)
            ax.set_xlim(0, len(t))
            masked_regions = np.where(mask > 0)[0]
            if len(masked_regions) > 0:
                ax.axvspan(masked_regions[0], masked_regions[-1], color="red", alpha=0.08)
            if row == 0:
                ax.set_title("Masked Input")
            ax.set_xticks([])
            ax.set_yticks([])

            # Col 2: Reconstruction vs Original
            ax = axes[row, 2]
            ax.plot(t, orig[li], "k-", linewidth=0.3, alpha=0.4)
            ax.plot(t, recon[li], "b-", linewidth=0.4)
            if row == 0:
                ax.set_title("Reconstruction")
            ax.set_xlim(0, len(t))
            ax.set_xticks([])
            ax.set_yticks([])

            # Col 3: Error
            ax = axes[row, 3]
            err = recon[li] - orig[li]
            ax.plot(t, err, "purple", linewidth=0.3)
            ax.fill_between(t, 0, err, color="purple", alpha=0.1)
            ax.axhline(0, color="gray", linewidth=0.2)
            if row == 0:
                ax.set_title("Error (Recon-Orig)")
            ax.set_xlim(0, len(t))
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(f"FM-010A-Extended: Recon Panels (Stage 2) — Batch {fig_idx+1}/{n_figures}", fontsize=12, y=1.01)
        fig.tight_layout()
        save_path = out_dir / f"recon_panels_batch{fig_idx+1}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {save_path}")

    # Also save the aggregate metrics as lead-wise boxplot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, key, title in zip(axes, ["mse_masked", "corr_masked"],
                              ["Masked MSE by Lead (n=256)", "Masked Correlation by Lead (n=256)"]):
        data = [lead_metrics[li][key] for li in range(N_LEADS)]
        bp = ax.boxplot(data, labels=LEAD_NAMES, showfliers=False, patch_artist=True)
        for patch in bp["boxes"]:
            patch.set_alpha(0.6)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    fig.suptitle("FM-010A-Extended: Lead-wise Metrics (256 samples, Stage 2)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "leadwise_metrics.png", dpi=150)
    plt.close(fig)
    print(f"  Saved leadwise_metrics.png")

    print(f"\nDone. All outputs in {out_dir}")


if __name__ == "__main__":
    main()
