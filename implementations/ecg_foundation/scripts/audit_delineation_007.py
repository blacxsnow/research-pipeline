"""AUDIT-DELINEATION-007: T-onset Detection Visualization.

Visualizes worst-50 FN and worst-50 localization-error T-onset detections
with raw ECG morphology and probability maps. Per-dataset breakdown.

Usage:
    python scripts/audit_delineation_007.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train_delineation import (
    DEVICE, WINDOW_SIZE, TARGET_SIGMA_MS, TARGET_RADIUS_MS,
    load_ludb_records, load_qtdb_records, build_dataset, patient_split, evaluate,
    _find_peaks,
)
from src.models.delineation_head import DelineationModel
from src.training.delineation_dataset import LANDMARKS

PROVENANCE = {
    "_provenance": {
        "audit": "AUDIT-DELINEATION-007",
        "description": "T-onset detection visualization — worst FN and localization errors",
        "author": "opencode",
        "date": "2026-06-02",
    }
}

T_ONSET_IDX = LANDMARKS.index("t_onset")
SEARCH_RADIUS_MS = 60.0  # search radius in milliseconds (converted per-record)

OUT_DIR = "results/audit_delineation_007"
os.makedirs(OUT_DIR, exist_ok=True)


def classify_t_onset_detections(preds, targets, masks, signals, fs_list, record_ids, dataset_names):
    """Classify each T-onset GT peak as TP or FN, with metadata.

    Returns list of dicts with signal, GT position, pred position, class,
    fs, record_id, dataset_name, pred_probability, gt_amplitude.
    """
    results = []

    for b in range(len(preds)):
        if not masks[b, T_ONSET_IDX]:
            continue

        pred_map = preds[b, T_ONSET_IDX]
        target_map = targets[b, T_ONSET_IDX]
        signal = signals[b, 0, :]
        fs = int(fs_list[b])
        rid = record_ids[b]
        ds_name = dataset_names[b]
        tol_samp = int(SEARCH_RADIUS_MS / 1000.0 * fs)

        gt_peaks = _find_peaks(target_map, threshold=0.3)
        pred_peaks = _find_peaks(pred_map, threshold=0.3)

        if len(gt_peaks) == 0:
            continue

        for gp in gt_peaks:
            if pred_peaks.size > 0:
                dists = np.abs(pred_peaks - gp)
                min_dist = np.min(dists)
                best_pred = int(pred_peaks[np.argmin(dists)])
                pred_prob = float(pred_map[best_pred])
            else:
                min_dist = WINDOW_SIZE
                best_pred = -1
                pred_prob = 0.0

            is_tp = min_dist <= tol_samp
            gt_amplitude = float(signal[gp]) if 0 <= gp < len(signal) else 0.0
            pred_amplitude = float(signal[best_pred]) if 0 <= best_pred < len(signal) else 0.0

            results.append({
                "class": "TP" if is_tp else "FN",
                "signal": signal.copy(),
                "pred_map": pred_map.copy(),
                "target_map": target_map.copy(),
                "gt_pos": int(gp),
                "pred_pos": best_pred,
                "error_samp": int(min_dist) if min_dist < WINDOW_SIZE else WINDOW_SIZE,
                "error_ms": min_dist / fs * 1000.0 if min_dist < WINDOW_SIZE else (WINDOW_SIZE / fs * 1000.0),
                "pred_prob": pred_prob,
                "gt_amplitude": gt_amplitude,
                "pred_amplitude": pred_amplitude,
                "fs": fs,
                "record_id": rid,
                "dataset": ds_name,
            })

    return results


def estimate_noise_level(signal, window_size=256):
    """Estimate noise as high-frequency RMS."""
    if len(signal) < 4:
        return 0.01
    highfreq = np.diff(signal, 2)  # second difference = high-pass
    return float(np.std(highfreq)) if len(highfreq) > 0 else 0.01


def estimate_t_amplitude(signal, gt_pos, fs, search_ms=100):
    """Estimate T-wave amplitude relative to signal baseline."""
    half = int(search_ms / 1000.0 * fs / 2)
    lo = max(0, gt_pos - half)
    hi = min(len(signal), gt_pos + half)
    if hi - lo < 2:
        return 0.0
    baseline = np.median(signal[max(0, gt_pos - 2*half):max(0, gt_pos - half)]) if gt_pos > 2*half else 0.0
    peak_val = signal[gt_pos]
    return float(abs(peak_val - baseline))


def classify_morphology(det, signal):
    """Classify failure morphology category."""
    gt = det["gt_pos"]
    fs = det["fs"]
    hr_half = int(0.4 * fs)  # ~400ms search window for rate estimation
    lo = max(0, gt - hr_half)
    hi = min(len(signal), gt + hr_half)

    # Estimate noise level
    noise = estimate_noise_level(signal)

    # Estimate T amplitude
    t_amp = estimate_t_amplitude(signal, gt, fs)

    # Check for nearby U wave (merged T-U)
    next_peak = gt
    for offset in range(1, min(120, len(signal) - gt)):
        if signal[gt + offset] > signal[next_peak]:
            next_peak = gt + offset
    dist_to_next_peak = next_peak - gt
    next_peak_amp = signal[next_peak] if next_peak < len(signal) else 0.0
    has_u_wave = (120 / fs * 1000) < dist_to_next_peak < (250 / fs * 1000) and next_peak_amp > 0.5 * t_amp

    # Estimate heart rate from signal
    if hi - lo > fs:  # at least 1 second of data
        # Count zero crossings as rough rate estimate
        segment = signal[lo:hi]
        zc = np.sum(np.diff(np.signbit(segment))) if len(segment) > 1 else 0
        hr_est = zc * 60.0 / (len(segment) / fs) / 2  # each QRS = 2 crossings
    else:
        hr_est = 72

    is_tachy = hr_est > 100

    # Classify
    if t_amp < 0.05 * np.std(signal):
        return "low_amplitude_T"
    if is_tachy:
        return "tachycardia"
    if has_u_wave:
        return "merged_T_U"
    if noise > 3.0 * np.median([estimate_noise_level(signal[max(0,gt-50):min(len(signal),gt+50)]) for _ in range(1)]):
        return "noisy_baseline"
    return "other"


def plot_beat_with_probability(ax, signal, pred_map, target_map, gt_pos, pred_pos, det_class, title):
    """Plot ECG signal + probability map on dual axes."""
    color = "red" if det_class == "FN" else "blue"

    ax.plot(signal, color="black", linewidth=0.8, label="ECG")
    ax.axvline(gt_pos, color="green", linestyle="--", linewidth=1.5, label=f"GT ({gt_pos})")
    if pred_pos >= 0:
        ax.axvline(pred_pos, color=color, linestyle=":", linewidth=1.5, label=f"Pred ({pred_pos})")
    ax.set_ylabel("ECG", fontsize=7, color="black")
    ax.tick_params(labelsize=6)
    ax.set_xlim(0, len(signal) - 1)

    # Probability map on secondary axis
    ax2 = ax.twinx()
    ax2.fill_between(range(len(pred_map)), pred_map, alpha=0.3, color=color, label="Pred prob")
    ax2.plot(target_map, color="green", linewidth=0.6, linestyle="--", alpha=0.5, label="GT prob")
    ax2.set_ylabel("Prob", fontsize=7, color=color)
    ax2.set_ylim(-0.1, 1.1)
    ax2.tick_params(labelsize=6)

    ax.set_title(title, fontsize=7)
    ax.legend(fontsize=5, loc="upper right")


def plot_localization_histogram(errors_ms, tp_count, fn_count, out_path):
    """Plot histogram of localization errors for TP detections."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(errors_ms, bins=40, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(np.median(errors_ms), color="red", linestyle="--",
               label=f"Median={np.median(errors_ms):.1f}ms")
    ax.axvline(np.percentile(errors_ms, 95), color="orange", linestyle=":",
               label=f"P95={np.percentile(errors_ms, 95):.1f}ms")
    ax.set_xlabel("Localization Error (ms)", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_title(f"T-onset Localization Error Distribution (TP={tp_count}, FN={fn_count})", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    t_start = time.time()
    print("AUDIT-DELINEATION-007: T-onset Detection Visualization", flush=True)
    print("=" * 60, flush=True)

    ckpt_path = "checkpoints/delineation_unified_ii.pt"
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}", flush=True)
        return

    # Load unified dataset
    print("\n── Loading records ──", flush=True)
    ludb_recs = load_ludb_records(lead_name="ii")
    qtdb_recs = load_qtdb_records()
    all_recs = ludb_recs + qtdb_recs
    _, _, test_recs = patient_split(all_recs, seed=42)
    print(f"  Test records: {len(test_recs)}", flush=True)

    # Build test dataset
    test_ds = build_dataset(test_recs, WINDOW_SIZE, "ii", augment=False, random_offset=False)
    print(f"  Test windows: {len(test_ds)}", flush=True)

    # Collect dataset_name and record_id per window
    record_ids = []
    dataset_names = []
    for win in test_ds.windows:
        record_ids.append(win.record_id)
        # Determine dataset from record_id prefix
        ds = "ludb" if win.record_id.isdigit() else "qtdb"
        dataset_names.append(ds)

    # Build a custom loader that includes metadata
    class MetadataLoader(torch.utils.data.DataLoader):
        def __init__(self, dataset, record_ids, dataset_names, **kwargs):
            self.meta_record_ids = record_ids
            self.meta_dataset_names = dataset_names
            super().__init__(dataset, **kwargs)

        def __iter__(self):
            base_iter = super().__iter__()
            batch_start = 0
            for batch in base_iter:
                signals, targets, masks, fs_vals = batch
                bsize = len(signals)
                rid_batch = self.meta_record_ids[batch_start:batch_start + bsize]
                ds_batch = self.meta_dataset_names[batch_start:batch_start + bsize]
                batch_start += bsize
                yield signals, targets, masks, fs_vals, rid_batch, ds_batch

    test_loader = MetadataLoader(
        test_ds, record_ids, dataset_names,
        batch_size=32, shuffle=False, num_workers=0,
    )

    # Load model
    model = DelineationModel().to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    model.eval()

    # Run inference with metadata
    print("\n── Running inference ──", flush=True)
    all_preds = []
    all_targets = []
    all_signals = []
    all_masks = []
    all_fs = []
    all_rids = []
    all_ds = []

    with torch.no_grad():
        for signals, targets, masks, fs_vals, rids, ds_names in test_loader:
            signals_dev = signals.to(DEVICE)
            preds = model(signals_dev).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(targets.numpy())
            all_signals.append(signals.numpy())
            all_masks.append(masks.numpy())
            all_fs.extend(fs_vals.numpy().tolist())
            all_rids.extend(rids)
            all_ds.extend(ds_names)

    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    signals = np.concatenate(all_signals, axis=0)
    masks = np.concatenate(all_masks, axis=0)

    # Classify T-onset detections
    detections = classify_t_onset_detections(
        preds, targets, masks, signals, all_fs, all_rids, all_ds
    )
    print(f"  Total T-onset GT beats: {len(detections)}", flush=True)

    tps = [d for d in detections if d["class"] == "TP"]
    fns = [d for d in detections if d["class"] == "FN"]
    print(f"  TP: {len(tps)}, FN: {len(fns)}", flush=True)
    print(f"  Detection rate: {len(tps) / len(detections) * 100:.1f}%", flush=True)

    # ── Per-dataset breakdown ──
    print("\n── Per-Dataset Breakdown ──", flush=True)
    for ds_name in ["ludb", "qtdb"]:
        ds_dets = [d for d in detections if d["dataset"] == ds_name]
        ds_tp = [d for d in ds_dets if d["class"] == "TP"]
        ds_fn = [d for d in ds_dets if d["class"] == "FN"]
        if ds_dets:
            print(f"  {ds_name:5s}: {len(ds_dets):4d} total, "
                  f"{len(ds_tp):4d} TP, {len(ds_fn):4d} FN, "
                  f"rate={len(ds_tp)/len(ds_dets)*100:.1f}%", flush=True)
            if ds_tp:
                ds_errs = [d["error_ms"] for d in ds_tp]
                print(f"         TP MAE={np.mean(ds_errs):.1f}ms P50={np.median(ds_errs):.1f}ms "
                      f"P95={np.percentile(ds_errs,95):.1f}ms", flush=True)
        else:
            print(f"  {ds_name:5s}: 0 T-onset annotations", flush=True)

    # ── Select worst 50 FN + worst 50 localization errors ──
    # Worst FN: highest GT amplitude (model missed the most prominent T-waves)
    fns_sorted = sorted(fns, key=lambda d: d["gt_amplitude"], reverse=True)
    worst_fn = fns_sorted[:min(50, len(fns_sorted))]

    # Worst TP: highest localization error
    tps_sorted = sorted(tps, key=lambda d: d["error_ms"], reverse=True)
    worst_loc = tps_sorted[:min(50, len(tps_sorted))]

    sampled = worst_fn + worst_loc
    print(f"\n  Plotting {len(sampled)} beats "
          f"({len(worst_fn)} worst FN, {len(worst_loc)} worst localization)", flush=True)

    # Failure morphology breakdown (for FN only)
    print("\n── FN Morphology Breakdown ──", flush=True)
    morph_counts = Counter()
    for d in worst_fn:
        morph = classify_morphology(d, d["signal"])
        morph_counts[morph] += 1
    for morph, count in morph_counts.most_common():
        print(f"  {morph:20s}: {count:3d}", flush=True)

    # Plot grid
    n_cols = 5
    n_rows = (len(sampled) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 5, n_rows * 2.5))
    axes = axes.flatten()

    for i, d in enumerate(sampled):
        ax = axes[i]
        title = f"{d['dataset']} {d['record_id']} {d['class']} err={d['error_ms']:.0f}ms"
        plot_beat_with_probability(ax, d["signal"], d["pred_map"], d["target_map"],
                                    d["gt_pos"], d["pred_pos"], d["class"], title)

    for i in range(len(sampled), len(axes)):
        axes[i].set_visible(False)

    plt.suptitle(f"AUDIT-DELINEATION-007: T-onset — Worst FN (n={len(worst_fn)}) + Worst Loc Err (n={len(worst_loc)})",
                 fontsize=12)
    plt.tight_layout()
    out_png = os.path.join(OUT_DIR, "t_onset_detections.png")
    fig.savefig(out_png, dpi=150)
    print(f"\nSaved: {out_png}", flush=True)
    plt.close(fig)

    # Localization error histogram
    tp_errors_ms = [d["error_ms"] for d in tps]
    hist_png = os.path.join(OUT_DIR, "localization_histogram.png")
    plot_localization_histogram(tp_errors_ms, len(tps), len(fns), hist_png)
    print(f"Saved: {hist_png}", flush=True)

    # ── Summary table ──
    print("\n── Summary Table ──", flush=True)
    header = f"{'Dataset':8s} {'Total':>6s} {'TP':>6s} {'FN':>6s} {'Rate':>7s} {'MAE':>8s} {'P50':>8s} {'P95':>8s}"
    print(header, flush=True)
    print("─" * len(header), flush=True)
    for ds_name in ["ludb", "qtdb", "all"]:
        if ds_name == "all":
            ds_dets = detections
        else:
            ds_dets = [d for d in detections if d["dataset"] == ds_name]
        ds_tp = [d for d in ds_dets if d["class"] == "TP"]
        ds_fn = [d for d in ds_dets if d["class"] == "FN"]
        rate = len(ds_tp) / len(ds_dets) * 100 if ds_dets else 0
        if ds_tp:
            errs = [d["error_ms"] for d in ds_tp]
            mae = np.mean(errs)
            p50 = np.median(errs)
            p95 = np.percentile(errs, 95)
        else:
            mae = p50 = p95 = 0
        print(f"  {ds_name:6s} {len(ds_dets):>6d} {len(ds_tp):>6d} {len(ds_fn):>6d} "
              f"{rate:>6.1f}% {mae:>7.1f}ms {p50:>7.1f}ms {p95:>7.1f}ms", flush=True)

    # ── Save metadata ──
    out_json = os.path.join(OUT_DIR, "detection_metadata.json")
    meta = {
        "n_total_gt_beats": len(detections),
        "n_tp": len(tps),
        "n_fn": len(fns),
        "detection_rate_pct": round(len(tps) / len(detections) * 100, 1),
        "n_plotted": len(sampled),
        "n_plotted_fn": len(worst_fn),
        "n_plotted_loc_err": len(worst_loc),
        "fn_morphology_breakdown": dict(morph_counts),
        "per_dataset": {},
        "localization_error_ms": {
            "mean": round(float(np.mean(tp_errors_ms)), 2) if tp_errors_ms else 0,
            "p50": round(float(np.median(tp_errors_ms)), 2) if tp_errors_ms else 0,
            "p95": round(float(np.percentile(tp_errors_ms, 95)), 2) if tp_errors_ms else 0,
            "std": round(float(np.std(tp_errors_ms)), 2) if tp_errors_ms else 0,
        },
        "elapsed_seconds": round(time.time() - t_start, 1),
        **PROVENANCE,
    }
    for ds_name in ["ludb", "qtdb"]:
        ds_dets = [d for d in detections if d["dataset"] == ds_name]
        ds_tp = [d for d in ds_dets if d["class"] == "TP"]
        ds_fn = [d for d in ds_dets if d["class"] == "FN"]
        ds_errs = [d["error_ms"] for d in ds_tp]
        meta["per_dataset"][ds_name] = {
            "total": len(ds_dets),
            "tp": len(ds_tp),
            "fn": len(ds_fn),
            "rate_pct": round(len(ds_tp) / len(ds_dets) * 100, 1) if ds_dets else 0,
            "mae_ms": round(float(np.mean(ds_errs)), 2) if ds_errs else None,
            "p50_ms": round(float(np.median(ds_errs)), 2) if ds_errs else None,
            "p95_ms": round(float(np.percentile(ds_errs, 95)), 2) if ds_errs else None,
        }

    with open(out_json, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved: {out_json}", flush=True)
    print(f"Total time: {meta['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
