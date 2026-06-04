#!/usr/bin/env python3
"""Train delineation model on LUDB, QTDB, ISP, or combinations.

Usage:
    python scripts/train_delineation.py --dataset ludb
    python scripts/train_delineation.py --dataset qtdb
    python scripts/train_delineation.py --dataset unified --isp-split official

Outputs:
    results/audit_train_delineation_<stage>.json
    checkpoints/delineation_<dataset>_<lead>.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.delineation_head import DelineationModel
from src.training.delineation_dataset import DelineationDataset, LANDMARKS, LANDMARKS_MT
from src.training.target_generator import DelineationTargetConfig

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training hyperparameters
N_EPOCHS = 40
BATCH_SIZE = 64
WINDOW_SIZE = 256
LEARNING_RATE = 1e-3
EARLY_STOP_PATIENCE = 10
TARGET_SIGMA_MS = 20.0
TARGET_RADIUS_MS = 60.0

# Landmark-specific MAE thresholds (samples @ 250Hz)
# Thresholds in milliseconds (fs-invariant). Converted to samples at eval time.
MAE_THRESHOLDS_MS = {
    "r_peak": 8,
    "qrs_onset": 15,
    "qrs_offset": 15,
    "t_peak": 20,
    "t_offset": 25,
    "p_onset": 20,
    "p_peak": 20,
    "p_offset": 20,
    "t_onset": 20,
}


def load_ludb_records(lead_name: str = "ii"):
    """Load LUDB records with delineation."""
    from src.data.datasets.ludb_loader import list_records, load_record

    records = list_records()
    loaded = []
    for rid in records:
        try:
            rec = load_record(rid)
            if rec.delineation is not None and rec.r_peaks is not None:
                rec.record_id = "ludb_" + rid  # ensure globally unique
                loaded.append(rec)
        except Exception as e:
            logger.warning("Failed to load LUDB %s: %s", rid, e)
    return loaded


def load_qtdb_records():
    """Load QTDB records with delineation (Expert 1)."""
    from src.data.datasets.qtdb_loader import list_records, load_record

    records = list_records()
    loaded = []
    for rid in records:
        try:
            rec = load_record(rid, expert=1)
            if rec.delineation is not None and rec.r_peaks is not None:
                loaded.append(rec)
        except Exception as e:
            logger.warning("Failed to load QTDB %s: %s", rid, e)
    return loaded


def resample_records(records, target_fs):
    """Resample all records to target_fs, scaling annotations."""
    from scipy import signal as scipy_signal
    from src.data.ecg_record import Delineation, ECGRecord, SignalMetadata, RecordAvailability

    out = []
    for rec in records:
        orig_fs = rec.sampling_rate
        if orig_fs == target_fs:
            out.append(rec)
            continue

        scale = target_fs / orig_fs
        n_target = int(round(rec.signal.shape[1] * scale))
        new_signal = scipy_signal.resample(rec.signal, n_target, axis=1)

        new_del = None
        if rec.delineation is not None:
            new_del = {}
            del_items = rec.delineation.items() if isinstance(rec.delineation, dict) else {rec.metadata.primary_lead: rec.delineation}.items()
            for lead, del_obj in del_items:
                kwargs = {}
                for field in Delineation.__dataclass_fields__:
                    arr = getattr(del_obj, field)
                    kwargs[field] = np.where(arr >= 0, (arr * scale + 0.5).astype(np.int64), -1) if arr is not None else None
                new_del[lead] = Delineation(**kwargs)

        new_rpeaks = None
        if rec.r_peaks is not None:
            new_rpeaks = {lead: (rp * scale + 0.5).astype(np.int64) for lead, rp in rec.r_peaks.items()}

        metadata = SignalMetadata(
            lead_names=rec.metadata.lead_names,
            signal_length=n_target,
            duration_seconds=n_target / target_fs,
            source_fs=target_fs,
            primary_lead=rec.metadata.primary_lead,
        )

        rec_out = ECGRecord(
            signal=new_signal, sampling_rate=target_fs, metadata=metadata,
            dataset_name=rec.dataset_name, record_id=rec.record_id,
            availability=rec.availability, r_peaks=new_rpeaks, delineation=new_del,
            beat_annotations=rec.beat_annotations,
            rhythm_labels=rec.rhythm_labels,
            diagnosis=rec.diagnosis,
        )
        out.append(rec_out)
    return out


def load_isp_records():
    """Load ISP delineation records (train + test)."""
    from src.data.datasets.isp_loader import list_records, load_record

    records = list_records()
    loaded = []
    for rid in records:
        try:
            rec = load_record(rid)
            if rec.delineation is not None:
                rec.record_id = "isp_" + rid  # ensure globally unique
                loaded.append(rec)
        except Exception as e:
            logger.warning("Failed to load ISP %s: %s", rid, e)
    return loaded


def load_isp_signed_records():
    """Load ISP records with signed R-peak convention."""
    from src.data.datasets.isp_signed_loader import list_records, load_record

    records = list_records()
    loaded = []
    for rid in records:
        try:
            rec = load_record(rid)
            if rec.delineation is not None:
                rec.record_id = "isp_signed_" + rid
                loaded.append(rec)
        except Exception as e:
            logger.warning("Failed to load ISP signed %s: %s", rid, e)
    return loaded


def patient_split(records, train_ratio=0.7, val_ratio=0.15, seed=42):
    """Simple random split by record (no patient ID in LUDB/QTDB)."""
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(records))
    n = len(records)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_recs = [records[i] for i in indices[:n_train]]
    val_recs = [records[i] for i in indices[n_train:n_train + n_val]]
    test_recs = [records[i] for i in indices[n_train + n_val:]]
    return train_recs, val_recs, test_recs


def compute_mae_per_landmark(preds, targets, masks, fs=250, landmarks=None):
    """Compute MAE in samples and ms per landmark.

    preds: (N, L, W) — predicted probability maps
    targets: (N, L, W) — target Gaussian maps
    masks: (N, L) — which landmarks are valid
    fs: int or (N,) array — per-sample sampling rates (scalar = uniform)
    landmarks: list of landmark names, default LANDMARKS
    """
    if landmarks is None:
        landmarks = LANDMARKS
    n_landmarks = len(landmarks)
    n = len(preds)
    fs_arr = np.full(n, fs, dtype=np.int64) if isinstance(fs, (int, float)) else np.asarray(fs, dtype=np.int64)

    # Collect per-sample errors with their fs
    all_errors = {i: [] for i in range(n_landmarks)}  # list of (error_samples, fs)

    for lm_idx in range(n_landmarks):
        pred_lm = preds[:, lm_idx, :]
        target_lm = targets[:, lm_idx, :]
        mask_lm = masks[:, lm_idx]

        for i in range(n):
            if not mask_lm[i]:
                continue

            pred_peaks = _find_peaks(pred_lm[i], threshold=0.3)
            target_peaks = _find_peaks(target_lm[i], threshold=0.3)

            if len(target_peaks) == 0:
                continue

            for tp in target_peaks:
                if len(pred_peaks) > 0:
                    dists = np.abs(pred_peaks - tp)
                    min_dist = np.min(dists)
                else:
                    min_dist = WINDOW_SIZE
                all_errors[lm_idx].append((min_dist, int(fs_arr[i])))

    # Average with correct ms conversion per sample
    result = {}
    for lm_idx in range(n_landmarks):
        errors = all_errors[lm_idx]
        if not errors:
            result[landmarks[lm_idx]] = {"mae_samples": 0.0, "mae_ms": 0.0, "n_peaks": 0}
            continue

        samp_errors = np.array([e[0] for e in errors], dtype=np.float64)
        fs_vals = np.array([e[1] for e in errors], dtype=np.int64)
        ms_errors = samp_errors / fs_vals * 1000.0

        result[landmarks[lm_idx]] = {
            "mae_samples": round(float(np.mean(samp_errors)), 2),
            "mae_ms": round(float(np.mean(ms_errors)), 2),
            "n_peaks": len(errors),
        }

    return result


def _find_peaks(signal_1d, threshold=0.3):
    """Find local peaks in 1D signal."""
    peaks = []
    for i in range(1, len(signal_1d) - 1):
        if signal_1d[i] > threshold and signal_1d[i] > signal_1d[i - 1] and signal_1d[i] > signal_1d[i + 1]:
            peaks.append(i)
    return np.array(peaks, dtype=np.int64)


def train_epoch(model, loader, optimizer, device, n_landmarks=9, landmark_weights=None):
    """Train for one epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    if landmark_weights is not None:
        lw = torch.as_tensor(landmark_weights, dtype=torch.float, device=device)

    for signal, target, mask, _ in loader:
        signal = signal.to(device)    # (B, 1, W)
        target = target.to(device)    # (B, L, W)
        mask = mask.to(device)        # (B, L)

        optimizer.zero_grad()
        pred = model(signal)          # (B, L, W)

        # Masked weighted BCE loss per channel
        loss = 0.0
        n_valid = 0
        for lm_idx in range(n_landmarks):
            if mask[:, lm_idx].sum() == 0:
                continue
            pred_lm = pred[:, lm_idx, :]    # (B, W)
            target_lm = target[:, lm_idx, :]  # (B, W)
            mask_lm = mask[:, lm_idx]        # (B,)

            pred_valid = pred_lm[mask_lm]
            target_valid = target_lm[mask_lm]

            if len(pred_valid) == 0:
                continue

            lm_loss = nn.functional.binary_cross_entropy(
                pred_valid, target_valid
            )
            if landmark_weights is not None:
                lm_loss = lm_loss * lw[lm_idx]
            loss += lm_loss
            n_valid += 1

        if n_valid > 0:
            loss = loss / n_valid
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def evaluate(model, loader, device, fs=250, n_landmarks=9, landmarks=None, landmark_weights=None):
    """Evaluate on validation/test set. Returns loss + MAE per landmark."""
    if landmarks is None:
        landmarks = LANDMARKS
    model.eval()
    all_preds = []
    all_targets = []
    all_masks = []
    all_fs = []
    total_loss = 0.0
    n_batches = 0
    if landmark_weights is not None:
        lw = torch.as_tensor(landmark_weights, dtype=torch.float, device=device)

    with torch.no_grad():
        for signal, target, mask, batch_fs in loader:
            signal = signal.to(device)
            target = target.to(device)
            mask_mask = mask.to(device)
            all_fs.append(batch_fs.numpy())

            pred = model(signal)

            # Loss
            loss = 0.0
            n_valid = 0
            for lm_idx in range(n_landmarks):
                if mask_mask[:, lm_idx].sum() == 0:
                    continue
                pred_lm = pred[:, lm_idx, :]
                target_lm = target[:, lm_idx, :]
                mask_lm = mask_mask[:, lm_idx]
                pred_valid = pred_lm[mask_lm]
                target_valid = target_lm[mask_lm]
                if len(pred_valid) == 0:
                    continue
                lm_loss = nn.functional.binary_cross_entropy(pred_valid, target_valid)
                if landmark_weights is not None:
                    lm_loss = lm_loss * lw[lm_idx]
                loss += lm_loss
                n_valid += 1
            if n_valid > 0:
                total_loss += (loss / n_valid).item()
            n_batches += 1

            all_preds.append(pred.cpu().numpy())
            all_targets.append(target.cpu().numpy())
            all_masks.append(mask.numpy())

    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    masks = np.concatenate(all_masks, axis=0)
    fs_arr = np.concatenate(all_fs, axis=0)

    mae = compute_mae_per_landmark(preds, targets, masks, fs=fs_arr, landmarks=landmarks)
    avg_loss = total_loss / max(n_batches, 1)

    return avg_loss, mae


def build_dataset(records, window_size, lead_name, augment, random_offset, multi_task_rpeak=False):
    """Build dataset with signal caching for fast training."""
    target_config = DelineationTargetConfig(
        sigma_ms=TARGET_SIGMA_MS,
        kernel_radius_ms=TARGET_RADIUS_MS,
    )
    ds = DelineationDataset(
        records,
        window_size=window_size,
        lead_name=lead_name,
        target_config=target_config,
        augment=augment,
        random_offset=random_offset,
        multi_task_rpeak=multi_task_rpeak,
    )
    return ds


def main():
    parser = argparse.ArgumentParser(description="Train delineation model")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["ludb", "qtdb", "unified", "isp", "isp_signed", "unified_isp"],
                        help="Dataset to train on")
    parser.add_argument("--lead", type=str, default=None,
                        help="Lead name (default: primary lead)")
    parser.add_argument("--epochs", type=int, default=N_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--hidden-dim", type=int, default=32,
                        help="Encoder hidden dimension (default: 32)")
    parser.add_argument("--n-blocks", type=int, default=4,
                        help="Number of ResNet blocks (default: 4)")
    parser.add_argument("--tag", type=str, default=None,
                        help="Optional tag for output filenames")
    parser.add_argument("--data-fraction", type=float, default=1.0,
                        help="Fraction of training windows to use (0-1, default: 1.0)")
    parser.add_argument("--save-every-epoch", action="store_true",
                        help="Save checkpoint at every epoch, not just best")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility")
    parser.add_argument("--resample-fs", type=int, default=None,
                        help="Resample ISP signals to target Hz (e.g., 500 or 250)")
    parser.add_argument("--init-from", type=str, default=None,
                        help="Checkpoint path to initialize encoder from (head is randomly reinitialized)")
    parser.add_argument("--landmark-weights", type=float, nargs='+', default=None,
                        help="Per-landmark BCE loss weights, 9 for standard or 10 for multi-task (default: uniform)")
    parser.add_argument("--balance-landmarks", action="store_true",
                        help="Auto-compute inverse-frequency landmark weights from training data")
    parser.add_argument("--isp-split", type=str, default="experimental",
                        choices=["official", "experimental"],
                        help="ISP split: 'official' uses train_data/test_data; 'experimental' uses patient_split (default)")
    parser.add_argument("--freeze-encoder", action="store_true",
                        help="Freeze encoder weights (train head only)")
    parser.add_argument("--multi-task-rpeak", action="store_true",
                        help="Use 10-channel multi-task R-peak head (r_peak_signed + r_peak_abs)")
    parser.add_argument("--cv-total", type=int, default=None,
                        help="Total folds for K-fold CV (requires --cv-fold)")
    parser.add_argument("--cv-fold", type=int, default=None,
                        help="Which fold to use as test set (0-indexed, requires --cv-total)")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (RuntimeError, TypeError):
            pass

    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    global logger
    logger = logging.getLogger(__name__)

    t_start = time.time()
    print("=" * 70, flush=True)
    print(f"DELINEATION TRAINING: {args.dataset.upper()}", flush=True)
    print("=" * 70, flush=True)

    # Load data
    print("\n── Loading records ──", flush=True)
    if args.dataset == "ludb":
        records = load_ludb_records(lead_name=args.lead or "ii")
        lead = args.lead or "ii"
    elif args.dataset == "qtdb":
        records = load_qtdb_records()
        lead = args.lead or "MLII"
    elif args.dataset == "unified":
        ludb_recs = load_ludb_records(lead_name=args.lead or "ii")
        qtdb_recs = load_qtdb_records()
        records = ludb_recs + qtdb_recs
        lead = args.lead or "ii"
    elif args.dataset == "isp":
        records = load_isp_records()
        lead = args.lead or "ii"
    elif args.dataset == "isp_signed":
        records = load_isp_signed_records()
        lead = args.lead or "ii"
    elif args.dataset == "unified_isp":
        ludb_recs = load_ludb_records(lead_name=args.lead or "ii")
        qtdb_recs = load_qtdb_records()
        isp_recs = load_isp_records()
        records = ludb_recs + qtdb_recs + isp_recs
        lead = args.lead or "ii"
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    print(f"  Loaded {len(records)} records", flush=True)

    # Resample if requested (sampling-rate sensitivity study)
    if args.resample_fs is not None:
        rates = {rec.sampling_rate for rec in records}
        print(f"  Resampling {len(records)} records ({sorted(rates)} Hz → {args.resample_fs} Hz)", flush=True)
        records = resample_records(records, args.resample_fs)
        lead = args.lead or "ii"
        if args.tag:
            args.tag = f"{args.tag}_r{args.resample_fs}hz"
        else:
            args.tag = f"r{args.resample_fs}hz"

    # Split (CV, official ISP, or experimental patient_split)
    if args.cv_total is not None and args.cv_fold is not None:
        # K-fold cross-validation
        rng = np.random.RandomState(args.seed or SEED)
        indices = rng.permutation(len(records))
        fold_size = len(records) // args.cv_total
        test_start = args.cv_fold * fold_size
        test_end = test_start + fold_size if args.cv_fold < args.cv_total - 1 else len(records)
        test_idx = set(range(test_start, test_end))
        train_idx = [i for i in range(len(records)) if i not in test_idx]
        # Carve val from train (use last 15% of train indices)
        n_val = max(1, int(len(train_idx) * 0.15))
        val_idx = train_idx[-n_val:]
        train_idx = train_idx[:-n_val]
        train_recs = [records[i] for i in train_idx]
        val_recs = [records[i] for i in val_idx]
        test_recs = [records[i] for i in test_idx]
        print(f"  CV fold {args.cv_fold}/{args.cv_total}: Train={len(train_recs)}, Val={len(val_recs)}, Test={len(test_recs)}", flush=True)
    elif args.isp_split == "official" and args.dataset in ("isp", "isp_signed", "unified_isp"):
        # Official ISP split: train_data as train+val, test_data as test
        test_recs = [r for r in records if r.record_id.startswith("isp_test_")]
        train_candidates = [r for r in records if not r.record_id.startswith("isp_test_")]
        # Carve val from train
        rng = np.random.RandomState(args.seed or SEED)
        indices = rng.permutation(len(train_candidates))
        n_val = max(1, int(len(train_candidates) * 0.15))
        train_recs = [train_candidates[i] for i in indices[:-n_val]]
        val_recs = [train_candidates[i] for i in indices[-n_val:]]
        print(f"  ISP official split: Train={len(train_recs)}, Val={len(val_recs)}, Test={len(test_recs)}", flush=True)
    else:
        # Experimental: random patient_split
        train_recs, val_recs, test_recs = patient_split(records, seed=args.seed or SEED)
        print(f"  Train: {len(train_recs)}, Val: {len(val_recs)}, Test: {len(test_recs)}", flush=True)

    # Determine if multi-task R-peak
    multi_task_rpeak = args.multi_task_rpeak
    n_landmarks = 10 if multi_task_rpeak else 9
    landmarks_list = LANDMARKS_MT if multi_task_rpeak else LANDMARKS

    # Build datasets
    print("\n── Building datasets ──", flush=True)
    train_ds = build_dataset(
        train_recs, args.window_size, lead, augment=True, random_offset=True,
        multi_task_rpeak=multi_task_rpeak,
    )
    val_ds = build_dataset(
        val_recs, args.window_size, lead, augment=False, random_offset=False,
        multi_task_rpeak=multi_task_rpeak,
    )
    test_ds = build_dataset(
        test_recs, args.window_size, lead, augment=False, random_offset=False,
        multi_task_rpeak=multi_task_rpeak,
    )

    print(f"  Train: {len(train_ds)} windows", flush=True)
    print(f"  Val: {len(val_ds)} windows", flush=True)
    print(f"  Test: {len(test_ds)} windows", flush=True)

    # Data bottleneck: subsample training windows
    if args.data_fraction < 1.0:
        n_orig = len(train_ds.windows)
        n_keep = max(1, int(n_orig * args.data_fraction))
        rng = np.random.RandomState(42)
        keep_idx = rng.choice(n_orig, size=n_keep, replace=False)
        train_ds.windows = [train_ds.windows[i] for i in sorted(keep_idx)]
        print(f"  Subsampled train: {n_orig} → {len(train_ds.windows)} ({args.data_fraction*100:.0f}%)", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    # Model
    print("\n── Model ──", flush=True)
    model = DelineationModel(
        in_channels=1, hidden_dim=args.hidden_dim, n_blocks=args.n_blocks, n_landmarks=n_landmarks
    ).to(DEVICE)

    # Initialize encoder from pretrained checkpoint (if provided)
    pretrained_tag = ""
    if args.init_from:
        ckpt = torch.load(args.init_from, weights_only=True, map_location=DEVICE)
        encoder_keys = {k.replace("encoder.", ""): v
                        for k, v in ckpt.items() if k.startswith("encoder.")}
        missing, unexpected = model.encoder.load_state_dict(encoder_keys, strict=False)
        if missing:
            print(f"  Encoder init — missing keys: {missing}", flush=True)
        if unexpected:
            print(f"  Encoder init — unexpected keys: {unexpected}", flush=True)
        # Randomly reinitialize head (don't load head weights from checkpoint)
        model.head.apply(lambda m: m.reset_parameters() if hasattr(m, 'reset_parameters') else None)
        print(f"  Encoder initialized from: {args.init_from}", flush=True)
        print(f"  Head randomly reinitialized (weights discarded)", flush=True)
        pretrained_tag = "_pretrained"

    # Freeze encoder if requested (for frozen encoder audit)
    frozen_tag = ""
    if args.freeze_encoder:
        for param in model.encoder.parameters():
            param.requires_grad = False
        print(f"  Encoder frozen ({sum(p.numel() for p in model.encoder.parameters()):,} params frozen)", flush=True)
        frozen_tag = "_frozen"

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}", flush=True)

    # Landmark balance weights (inverse frequency)
    landmark_weights = None
    if args.balance_landmarks:
        lm_counts = np.zeros(n_landmarks, dtype=np.float64)
        for _, _, mask, _ in train_loader:
            lm_counts += mask.sum(axis=0).numpy()
        valid = lm_counts > 0
        inv_freq = np.where(valid, 1.0 / lm_counts, 0.0)
        # Normalize so mean weight of valid landmarks = 1.0
        inv_freq[valid] = inv_freq[valid] / inv_freq[valid].mean()
        landmark_weights = inv_freq.tolist()
        print(f"  Landmark weights (inverse frequency):", flush=True)
        for i, w in enumerate(landmark_weights):
            print(f"    {landmarks_list[i]:12s}: {w:.3f}  (count={int(lm_counts[i])})", flush=True)
    elif args.landmark_weights is not None:
        landmark_weights = args.landmark_weights
        print(f"  Landmark weights (manual): {landmark_weights}", flush=True)

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    # Checkpoint path
    ckpt_dir = "checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    seed_suffix = f"_seed{args.seed}" if args.seed is not None else ""
    split_suffix = f"_{args.isp_split}" if args.isp_split == "official" else ""
    tag_suffix = f"_{args.tag}" if args.tag else ""
    tag_suffix += pretrained_tag + frozen_tag + seed_suffix + split_suffix
    ckpt_path = os.path.join(ckpt_dir, f"delineation_{args.dataset}_{lead}_hd{args.hidden_dim}_nb{args.n_blocks}{tag_suffix}.pt")

    # Training loop
    print(f"\n── Training ({args.epochs} epochs, early stop {EARLY_STOP_PATIENCE}) ──", flush=True)
    best_val_loss = float("inf")
    best_epoch = 0
    patience = 0
    history = []

    for epoch in range(args.epochs):
        t_epoch = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, DEVICE,
                                 n_landmarks=n_landmarks, landmark_weights=landmark_weights)
        val_loss, val_mae = evaluate(model, val_loader, DEVICE, fs=250,
                                     n_landmarks=n_landmarks, landmarks=landmarks_list,
                                     landmark_weights=landmark_weights)

        elapsed = time.time() - t_epoch

        epoch_info = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_mae": val_mae,
            "elapsed_s": round(elapsed, 1),
        }
        history.append(epoch_info)

        # Checkpoint by val_loss (not MAE — MAE penalizes missed peaks with 512 samples,
        # making it unstable for landmarks with few test samples)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            patience = 0
            torch.save(model.state_dict(), ckpt_path)
            marker = " *"
        else:
            patience += 1
            marker = ""

        # Save every epoch (for epoch stability audit)
        if args.save_every_epoch:
            ep_path = ckpt_path.replace(".pt", f"_ep{epoch+1:02d}.pt")
            torch.save(model.state_dict(), ep_path)

        # Print compact status (merge MT R-peaks for display)
        display_mae = dict(val_mae)
        if multi_task_rpeak and "r_peak_signed" in display_mae and "r_peak_abs" in display_mae:
            n_s = display_mae["r_peak_signed"]["n_peaks"]
            n_a = display_mae["r_peak_abs"]["n_peaks"]
            if n_s + n_a > 0:
                merged_ms = (
                    display_mae["r_peak_signed"]["mae_ms"] * n_s +
                    display_mae["r_peak_abs"]["mae_ms"] * n_a
                ) / (n_s + n_a)
                merged_samp = (
                    display_mae["r_peak_signed"]["mae_samples"] * n_s +
                    display_mae["r_peak_abs"]["mae_samples"] * n_a
                ) / (n_s + n_a)
                display_mae["r_peak"] = {
                    "mae_ms": round(merged_ms, 2),
                    "mae_samples": round(merged_samp, 2),
                    "n_peaks": n_s + n_a,
                }
        mae_str = " | ".join([
            f"{lm}:{v['mae_ms']:.1f}ms"
            for lm, v in display_mae.items()
            if v["n_peaks"] > 0 and lm in ("r_peak", "qrs_onset", "t_peak")
        ])
        print(
            f"  Epoch {epoch+1:2d}/{args.epochs}: "
            f"train={train_loss:.4f} val={val_loss:.4f} "
            f"mae=[{mae_str}]{marker}",
            flush=True,
        )

        if patience >= EARLY_STOP_PATIENCE:
            print(f"  Early stop at epoch {epoch+1}", flush=True)
            break

    # Evaluate on test set
    print(f"\n── Test Evaluation (best epoch {best_epoch}) ──", flush=True)
    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    test_loss, test_mae = evaluate(model, test_loader, DEVICE, fs=250,
                                   n_landmarks=n_landmarks, landmarks=landmarks_list,
                                   landmark_weights=landmark_weights)

    # Merge MT R-peaks for avg MAE (weighted by n_peaks)
    test_mae_final = dict(test_mae)
    if multi_task_rpeak and "r_peak_signed" in test_mae and "r_peak_abs" in test_mae:
        n_s = test_mae["r_peak_signed"]["n_peaks"]
        n_a = test_mae["r_peak_abs"]["n_peaks"]
        if n_s + n_a > 0:
            merged_ms = (
                test_mae["r_peak_signed"]["mae_ms"] * n_s +
                test_mae["r_peak_abs"]["mae_ms"] * n_a
            ) / (n_s + n_a)
            merged_samp = (
                test_mae["r_peak_signed"]["mae_samples"] * n_s +
                test_mae["r_peak_abs"]["mae_samples"] * n_a
            ) / (n_s + n_a)
            test_mae_final["r_peak"] = {
                "mae_ms": round(merged_ms, 2),
                "mae_samples": round(merged_samp, 2),
                "n_peaks": n_s + n_a,
            }

    avg_test_mae = np.mean([
        v["mae_ms"] for v in test_mae_final.values() if v["n_peaks"] > 0
    ]) if any(v["n_peaks"] > 0 for v in test_mae_final.values()) else float("inf")

    print(f"  Test loss: {test_loss:.4f}", flush=True)
    print(f"  Test avg MAE: {avg_test_mae:.2f}ms", flush=True)
    for lm, v in test_mae_final.items():
        if v["n_peaks"] > 0:
            thresh_ms = MAE_THRESHOLDS_MS.get(lm)
            status = "PASS" if thresh_ms is not None and v["mae_ms"] <= thresh_ms else (
                "PASS" if thresh_ms is None else "FAIL"
            )
            print(f"    {lm:12s}: {v['mae_ms']:6.2f}ms ({v['mae_samples']:.1f} samples) n={v['n_peaks']} {status}", flush=True)

    elapsed = time.time() - t_start

    # Save results
    results = {
        "dataset": args.dataset,
        "lead": lead,
        "n_records": len(records),
        "n_train": len(train_recs),
        "n_val": len(val_recs),
        "n_test": len(test_recs),
        "n_train_windows": len(train_ds),
        "n_val_windows": len(val_ds),
        "n_test_windows": len(test_ds),
        "best_epoch": best_epoch,
        "best_val_loss": round(float(best_val_loss), 4),
        "hidden_dim": args.hidden_dim,
        "n_blocks": args.n_blocks,
        "test_loss": round(test_loss, 4),
        "test_avg_mae_ms": round(float(avg_test_mae), 2),
        "test_mae": test_mae_final,
        "_multi_task_rpeak": multi_task_rpeak,
        "history": history,
        "_metadata": {
            "elapsed_seconds": round(elapsed, 1),
            "seed": args.seed or SEED,
            "device": str(DEVICE),
            "n_params": n_params,
            "target_sigma_ms": TARGET_SIGMA_MS,
            "target_radius_ms": TARGET_RADIUS_MS,
            "init_from": args.init_from,
            "landmark_weights": landmark_weights,
            "isp_split": args.isp_split,
            "freeze_encoder": args.freeze_encoder,
            "cv_fold": args.cv_fold,
            "cv_total": args.cv_total,
        },
    }

    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    stage = "001" if args.dataset == "ludb" else "002" if args.dataset == "qtdb" else "003"
    result_tag = f"_{args.tag}" if args.tag else ""
    result_tag += pretrained_tag + frozen_tag + seed_suffix + split_suffix
    out_json = os.path.join(out_dir, f"audit_train_delineation_{stage}{result_tag}.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults: {out_json}", flush=True)
    print(f"Checkpoint: {ckpt_path}", flush=True)
    print(f"Total time: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
