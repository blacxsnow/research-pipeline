"""
FM-010: Foundation Model V1 — Curriculum Pretraining on MIMIC-IV-ECG.

Usage:
  # Full run
  python scripts/fm010_pretrain.py --stage 3 --init checkpoints/fm010_stage2_final.pt

  # Incremental (e.g. 6 epochs/night)
  python scripts/fm010_pretrain.py --stage 3 --resume checkpoints/fm010_stage3_latest.pt --epochs 6

  # Dry-run hardware probe
  python scripts/fm010_pretrain.py --stage 3 --init checkpoints/fm010_stage2_final.pt --max-records 5000

  # With auto-validation at milestones
  python scripts/fm010_pretrain.py --stage 3 --resume checkpoints/fm010_stage3_latest.pt --epochs 6 --validate
"""

import os, sys, time, json, random, argparse
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

from src.models.rpeak_detector import ResNet1DEncoder

PROJECT_ROOT = Path("/home/workspace/nexus/assisted-projects/multi-ecg")
MIMIC_DIR = PROJECT_ROOT / "database" / "mimic-iv-ecg" / "files"
SPLIT_PATH = PROJECT_ROOT / "foundation_corpus" / "splits" / "mimic_iv_ecg_splits.csv"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
LOG_DIR = PROJECT_ROOT / "foundation_corpus" / "logs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_LEADS = 12

# Stage config
STAGE_CONFIG = {
    1: {"window": 1024, "epochs": 30, "batch_size": 256, "lr": 1e-3, "num_workers": 4},
    2: {"window": 2048, "epochs": 30, "batch_size": 128, "lr": 1e-3, "num_workers": 2},
    3: {"window": 4096, "epochs": 40, "batch_size": 64, "lr": 5e-4, "num_workers": 2},
}

SEED = 42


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


class MimicSSLStream(torch.utils.data.Dataset):
    def __init__(self, records, window_size=1024):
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
            signal = np.pad(signal, ((0, 0), (0, W - signal.shape[1])))[:, :W]
        else:
            signal = signal[:, start:start + W]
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
            masked[:, start:start + span] = 0.0
            mask[start:start + span] = 1.0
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


def save_checkpoint(model, optimizer, epoch, stage, path, metrics=None):
    state = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "stage": stage,
        "metrics": metrics or {},
    }
    torch.save(state, path)


def load_checkpoint(model, optimizer, path):
    state = torch.load(path, map_location=DEVICE)
    model.load_state_dict(state["model_state"])
    if optimizer is not None and "optimizer_state" in state:
        optimizer.load_state_dict(state["optimizer_state"])
    return state.get("epoch", 0), state.get("stage", 1)


def validate(model, val_loader):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch in val_loader:
            sig = batch["signal"].to(DEVICE)
            tgt = batch["target"].to(DEVICE)
            msk = batch["mask"].to(DEVICE)
            out = model(sig)
            loss = ((out - tgt) ** 2 * msk.unsqueeze(1)).mean()
            total_loss += loss.item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def main():
    parser = argparse.ArgumentParser(description="FM-010: Foundation Model V1 Pretraining")
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2, 3],
                        help="Curriculum stage (1=morphology, 2=beat, 3=rhythm)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--init", type=str, default=None,
                        help="Path to previous stage checkpoint for initialization")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Number of epochs for this run (overrides stage config)")
    parser.add_argument("--max-records", type=int, default=None,
                        help="Limit number of training records (for testing)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override batch size from stage config")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Override num_workers from stage config")
    parser.add_argument("--validate", action="store_true",
                        help="Run FM-010A-Extended validation at milestone epochs")
    parser.add_argument("--no-validate", action="store_true",
                        help="Skip auto-validation even at milestones")
    args = parser.parse_args()

    # Seed only on fresh runs; on resume, RNG state continues naturally
    # (since DataLoader shuffle uses its own sampler, and random.randint
    #  calls in Dataset produce new windows each epoch regardless)
    if not args.resume:
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)

    stage = args.stage
    cfg = STAGE_CONFIG[stage]
    WINDOW_SIZE = cfg["window"]
    NUM_EPOCHS = args.epochs or cfg["epochs"]
    BATCH_SIZE = args.batch_size or cfg["batch_size"]
    NUM_WORKERS = args.num_workers if args.num_workers is not None else cfg.get("num_workers", 0)
    LEARNING_RATE = cfg["lr"]

    print("=" * 70)
    print(f"FM-010: Foundation Model V1 — Stage {stage}")
    print(f"  W={WINDOW_SIZE}, run_epochs={NUM_EPOCHS}, bs={BATCH_SIZE}, lr={LEARNING_RATE}, workers={NUM_WORKERS}")
    print(f"  Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"fm010_stage{stage}.log"
    log_fh = open(log_file, "w")
    def log(msg):
        print(msg)
        log_fh.write(msg + "\n")
        log_fh.flush()

    log(f"\nStep 1: Loading MIMIC split (train)...")
    train_subjects = load_subject_split(SPLIT_PATH, "train")
    val_subjects = load_subject_split(SPLIT_PATH, "val")
    log(f"  Train subjects: {len(train_subjects)}")
    log(f"  Val subjects: {len(val_subjects)}")

    log(f"\nStep 2: Finding MIMIC records...")
    train_records = find_mimic_records_by_subject(train_subjects, max_records=args.max_records)
    val_records = find_mimic_records_by_subject(val_subjects, max_records=min(5000, args.max_records or 999999))
    log(f"  Train records: {len(train_records)}")
    log(f"  Val records: {len(val_records)}")
    log(f"  Windows per epoch: {len(train_records) * 3:,}")

    log(f"\nStep 3: Building model (hd32_nb4)...")
    model = SSLModel(hidden_dim=32, n_blocks=4).to(DEVICE)
    params = sum(p.numel() for p in model.parameters())
    log(f"  Params: {params:,}")

    start_epoch = 0
    if args.resume:
        log(f"  Resuming from: {args.resume}")
        start_epoch = load_checkpoint(model, None, args.resume)[0]
        log(f"  Resumed at epoch {start_epoch}")
    elif args.init:
        log(f"  Initializing from: {args.init}")
        init_state = torch.load(args.init, map_location=DEVICE)
        enc_state = {k: v for k, v in init_state["model_state"].items() if k.startswith("encoder.")}
        model.load_state_dict(enc_state, strict=False)
        log(f"  Loaded encoder weights from stage {init_state.get('stage', '?')}")

    log(f"\nStep 4: Preparing dataloaders...")
    train_ds = MimicSSLStream(train_records, window_size=WINDOW_SIZE)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True
    )
    val_ds = MimicSSLStream(val_records, window_size=WINDOW_SIZE)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    if args.resume:
        load_checkpoint(model, optimizer, args.resume)

    end_epoch = start_epoch + NUM_EPOCHS
    n_batches_total = (len(train_ds) + BATCH_SIZE - 1) // BATCH_SIZE
    log(f"  Steps per epoch: {n_batches_total}")
    log(f"  Workers: {NUM_WORKERS}")
    log(f"  Epochs this run: {start_epoch} → {end_epoch}")

    log(f"\nStep 5: Training...")
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    best_val_loss = float("inf")
    t_start = time.time()

    VALIDATION_MILESTONES = {6, 12, 18, 24, 30, 36}

    for epoch in range(start_epoch, end_epoch):
        global_epoch = epoch + 1
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        t_ep = time.time()

        for step, batch in enumerate(train_loader):
            sig = batch["signal"].to(DEVICE)
            tgt = batch["target"].to(DEVICE)
            msk = batch["mask"].to(DEVICE)

            out = model(sig)
            loss = ((out - tgt) ** 2 * msk.unsqueeze(1)).mean()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            n_batches += 1

            if step > 0 and step % 200 == 0:
                elapsed = time.time() - t_ep
                steps_per_s = (step + 1) / elapsed if elapsed > 0 else 1
                eta_s = (n_batches_total - step - 1) / (steps_per_s or 1)
                pct = 100.0 * step / n_batches_total
                avg_batch_loss = epoch_loss / n_batches
                log(f"    ep={global_epoch} step={step+1}/{n_batches_total} "
                    f"({pct:.0f}%) loss={avg_batch_loss:.6f} eta={eta_s:.0f}s")

        avg_epoch_loss = epoch_loss / max(n_batches, 1)
        ep_time = time.time() - t_ep
        total_time = time.time() - t_start
        log(f"  >> Epoch {global_epoch}: train_loss={avg_epoch_loss:.6f}, "
            f"ep_time={ep_time:.0f}s, total={total_time/3600:.1f}h")

        # Validation
        if global_epoch % 5 == 0:
            val_loss = validate(model, val_loader)
            log(f"  >> Validation: val_loss={val_loss:.6f}")
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, global_epoch, stage, CHECKPOINT_DIR / f"fm010_stage{stage}_best.pt",
                                {"train_loss": avg_epoch_loss, "val_loss": val_loss})
                log(f"  >> New best val_loss. Saved.")

        # Auto-validation at milestones
        run_validation = (args.validate and not args.no_validate
                          and global_epoch in VALIDATION_MILESTONES)
        if run_validation:
            log(f"  >> Milestone {global_epoch}: running FM-010A validation...")
            val_ckpt = CHECKPOINT_DIR / f"fm010_stage{stage}_ep{global_epoch}.pt"
            save_checkpoint(model, optimizer, global_epoch, stage, val_ckpt,
                            {"train_loss": avg_epoch_loss})
            milestone_dir = LOG_DIR.parent / "visual_sanity" / "extended" / f"milestone_{global_epoch}"
            milestone_dir.mkdir(parents=True, exist_ok=True)
            import subprocess
            env = os.environ.copy()
            env["PYTHONPATH"] = str(PROJECT_ROOT)
            subprocess.run([
                sys.executable, str(PROJECT_ROOT / "scripts" / "fm010a_extended.py"),
                "--checkpoint", str(val_ckpt),
                "--output", str(milestone_dir),
                "--tiers", "4,6",
            ], env=env, cwd=str(PROJECT_ROOT))
            log(f"  >> Milestone validation saved to {milestone_dir}")

        # Save per-epoch checkpoint
        ckpt_path = CHECKPOINT_DIR / f"fm010_stage{stage}_ep{global_epoch}.pt"
        save_checkpoint(model, optimizer, global_epoch, stage, ckpt_path,
                        {"train_loss": avg_epoch_loss})

        # Save latest (for resume)
        save_checkpoint(model, optimizer, global_epoch, stage,
                        CHECKPOINT_DIR / f"fm010_stage{stage}_latest.pt",
                        {"train_loss": avg_epoch_loss})

    # Final checkpoint
    final_path = CHECKPOINT_DIR / f"fm010_stage{stage}_final.pt"
    save_checkpoint(model, optimizer, end_epoch, stage, final_path,
                    {"train_loss": avg_epoch_loss})
    total_time = time.time() - t_start
    log(f"\n{'=' * 70}")
    log(f"FM-010 Stage {stage} COMPLETE")
    log(f"  Total time: {total_time/3600:.1f}h ({total_time/86400:.2f}d)")
    log(f"  Final checkpoint: {final_path}")
    log(f"  Log: {log_file}")
    log(f"{'=' * 70}")

    log_fh.close()


if __name__ == "__main__":
    main()
