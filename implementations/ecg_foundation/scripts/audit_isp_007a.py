#!/usr/bin/env python3
"""AUDIT-ISP-007A: Peak Convention Quantification.

For every ISP QRS in Lead II, compute:
  peak_abs = argmax(|signal|)
  peak_pos = argmax(signal)
  peak_neg = argmin(signal)

Report delta distances in ms to determine whether sign mismatch
implies localization mismatch.

Usage:
    python scripts/audit_isp_007a.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.datasets.isp_loader import ISP_BASE, list_records, load_record

LEAD = "ii"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def compute_qrs_peaks(signal_ch, qrs_onset, qrs_offset):
    """Compute three peak definitions within QRS window.

    Returns:
        dict with positions (samples) and amplitudes
    """
    seg = signal_ch[qrs_onset:qrs_offset]
    seg_len = len(seg)
    if seg_len == 0:
        return None

    peak_abs_idx = int(abs(seg).argmax())
    peak_pos_idx = int(seg.argmax())
    peak_neg_idx = int(seg.argmin())

    return {
        "abs_position": int(qrs_onset + peak_abs_idx),
        "positive_position": int(qrs_onset + peak_pos_idx),
        "negative_position": int(qrs_onset + peak_neg_idx),
        "abs_amplitude": float(abs(seg).max()),
        "positive_amplitude": float(seg.max()),
        "negative_amplitude": float(seg.min()),
        "qrs_duration_samples": seg_len,
    }


def main():
    print("=" * 70, flush=True)
    print("AUDIT-ISP-007A: Peak Convention Quantification", flush=True)
    print("=" * 70, flush=True)

    records = list_records()
    print(f"Loading {len(records)} records...", flush=True)

    all_beats = []
    n_loaded = 0
    n_errors = 0

    for rid in records:
        try:
            rec = load_record(rid)
            n_loaded += 1
        except Exception as e:
            n_errors += 1
            continue

        if rec.delineation is None or LEAD not in rec.delineation:
            continue
        del_obj = rec.delineation[LEAD]
        lead_idx = rec.metadata.lead_names.index(LEAD)
        sig_ch = rec.signal[lead_idx]
        fs = rec.sampling_rate

        for bi in range(len(del_obj.qrs_onset)):
            qrs_on = del_obj.qrs_onset[bi]
            qrs_off = del_obj.qrs_offset[bi]
            if qrs_on < 0 or qrs_off <= qrs_on:
                continue

            result = compute_qrs_peaks(sig_ch, qrs_on, qrs_off)
            if result is None:
                continue

            # Distances in ms between abs and signed peaks
            delta_abs_pos = abs(result["abs_position"] - result["positive_position"])
            delta_abs_neg = abs(result["abs_position"] - result["negative_position"])
            delta_pos_neg = abs(result["positive_position"] - result["negative_position"])

            result["delta_abs_vs_pos_samples"] = int(delta_abs_pos)
            result["delta_abs_vs_pos_ms"] = round(delta_abs_pos / fs * 1000.0, 2)
            result["delta_abs_vs_neg_ms"] = round(delta_abs_neg / fs * 1000.0, 2)
            result["delta_pos_vs_neg_ms"] = round(delta_pos_neg / fs * 1000.0, 2)
            result["record_id"] = rec.record_id
            result["beat_idx"] = bi
            result["fs"] = fs

            # Categorize peak type
            if result["abs_position"] == result["positive_position"]:
                result["abs_peak_type"] = "positive"
            elif result["abs_position"] == result["negative_position"]:
                result["abs_peak_type"] = "negative"
            else:
                result["abs_peak_type"] = "neither"

            # S/R amplitude ratio (|S| = |negative_amplitude|, R = positive_amplitude)
            r_amp = result["positive_amplitude"]
            s_amp = abs(result["negative_amplitude"])
            result["sr_amplitude_ratio"] = round(
                s_amp / r_amp if r_amp > 0 else float("inf"), 3
            )

            all_beats.append(result)

    n_total = len(all_beats)
    print(f"\nLoaded: {n_loaded}, Errors: {n_errors}, QRS beats: {n_total}", flush=True)

    if n_total == 0:
        print("No QRS data found.", flush=True)
        return

    # ── Core classification ──
    abs_eq_pos = sum(1 for b in all_beats if b["abs_peak_type"] == "positive")
    abs_eq_neg = sum(1 for b in all_beats if b["abs_peak_type"] == "negative")
    abs_eq_neither = sum(1 for b in all_beats if b["abs_peak_type"] == "neither")

    deltas_abs_pos_ms = np.array([b["delta_abs_vs_pos_ms"] for b in all_beats])
    deltas_abs_neg_ms = np.array([b["delta_abs_vs_neg_ms"] for b in all_beats])
    deltas_pos_neg_ms = np.array([b["delta_pos_vs_neg_ms"] for b in all_beats])
    sr_ratios = np.array([b["sr_amplitude_ratio"] for b in all_beats])

    # ── Delta distance distributions ──
    def percentile_summary(arr, label="ms"):
        if len(arr) == 0:
            return {}
        return {
            "mean": round(float(np.mean(arr)), 2),
            "std": round(float(np.std(arr)), 2),
            "p5": round(float(np.percentile(arr, 5)), 2),
            "p25": round(float(np.percentile(arr, 25)), 2),
            "p50": round(float(np.median(arr)), 2),
            "p75": round(float(np.percentile(arr, 75)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "max": round(float(np.max(arr)), 2),
        }

    delta_summary = {
        "abs_vs_positive_ms": percentile_summary(deltas_abs_pos_ms),
        "abs_vs_negative_ms": percentile_summary(deltas_abs_neg_ms),
        "positive_vs_negative_ms": percentile_summary(deltas_pos_neg_ms),
        "sr_amplitude_ratio": percentile_summary(sr_ratios),
    }

    # ── Report ──
    print("\n── PEAK CONVENTION CLASSIFICATION ──", flush=True)
    print(f"  abs peak == positive peak: {abs_eq_pos} ({abs_eq_pos/n_total*100:.1f}%)", flush=True)
    print(f"  abs peak == negative peak: {abs_eq_neg} ({abs_eq_neg/n_total*100:.1f}%)", flush=True)
    print(f"  abs peak == neither:       {abs_eq_neither} ({abs_eq_neither/n_total*100:.1f}%)", flush=True)

    print("\n── DISTANCE: abs→positive (ms) ──", flush=True)
    ds = delta_summary["abs_vs_positive_ms"]
    print(f"  mean={ds['mean']}, p50={ds['p50']}, p95={ds['p95']}, max={ds['max']}", flush=True)

    print("\n── DISTANCE: abs→negative (ms) ──", flush=True)
    ds = delta_summary["abs_vs_negative_ms"]
    print(f"  mean={ds['mean']}, p50={ds['p50']}, p95={ds['p95']}, max={ds['max']}", flush=True)

    print("\n── S/R AMPLITUDE RATIO ──", flush=True)
    ds = delta_summary["sr_amplitude_ratio"]
    print(f"  mean={ds['mean']}, p50={ds['p50']}, p95={ds['p95']}, max={ds['max']}", flush=True)

    # ── KEY QUESTION: when abs ≠ pos, how big is the distance? ──
    mismatch_beats = [b for b in all_beats if b["abs_peak_type"] != "positive"]
    n_mismatch = len(mismatch_beats)
    if n_mismatch > 0:
        mm_deltas = np.array([b["delta_abs_vs_pos_ms"] for b in mismatch_beats])
        print(f"\n── WHEN abs ≠ pos (n={n_mismatch}): abs→pos distance (ms) ──", flush=True)
        print(f"  mean={np.mean(mm_deltas):.2f}, p50={np.median(mm_deltas):.2f}, "
              f"p95={np.percentile(mm_deltas, 95):.2f}, max={np.max(mm_deltas):.2f}", flush=True)

        # Threshold analysis
        for thresh_ms in [10, 20, 30, 50, 100]:
            within = sum(1 for d in mm_deltas if d <= thresh_ms)
            print(f"  abs→pos ≤ {thresh_ms}ms: {within}/{n_mismatch} ({within/n_mismatch*100:.1f}%)", flush=True)

    # ── Context: QRS duration distribution ──
    qrs_durations = np.array([b["qrs_duration_samples"] for b in all_beats])
    # Convert to ms using each beat's fs
    qrs_durations_ms = np.array([
        b["qrs_duration_samples"] / b["fs"] * 1000.0 for b in all_beats
    ])
    print(f"\n── QRS DURATION (ms) ──", flush=True)
    print(f"  mean={qrs_durations_ms.mean():.1f}, p50={np.median(qrs_durations_ms):.1f}, "
          f"p95={np.percentile(qrs_durations_ms, 95):.1f}", flush=True)

    # ── Interpret ──
    print("\n── INTERPRETATION ──", flush=True)
    p50_delta = delta_summary["abs_vs_positive_ms"]["p50"]
    p95_delta = delta_summary["abs_vs_positive_ms"]["p95"]

    if p50_delta <= 5:
        print(f"  p50 abs→pos = {p50_delta}ms ≤ 5ms: Sign mismatch does NOT imply", flush=True)
        print(f"  localization mismatch for most beats.", flush=True)
    elif p50_delta <= 20:
        print(f"  p50 abs→pos = {p50_delta}ms (5-20ms): Moderate localization shift.", flush=True)
        print(f"  Partial contributor to transfer failure.", flush=True)
    else:
        print(f"  p50 abs→pos = {p50_delta}ms > 20ms: Significant localization mismatch.", flush=True)
        print(f"  Primary contributor to transfer failure.", flush=True)

    if p95_delta >= 50:
        print(f"  p95 abs→pos = {p95_delta}ms ≥ 50ms: Many beats have extreme mismatch.", flush=True)
    else:
        print(f"  p95 abs→pos = {p95_delta}ms < 50ms: Mismatch is bounded.", flush=True)

    # ── Save ──
    results = {
        "n_total_qrs": n_total,
        "n_loaded": n_loaded,
        "n_errors": n_errors,
        "classification": {
            "abs_eq_positive": abs_eq_pos,
            "abs_eq_positive_pct": round(abs_eq_pos / n_total * 100, 1),
            "abs_eq_negative": abs_eq_neg,
            "abs_eq_negative_pct": round(abs_eq_neg / n_total * 100, 1),
            "abs_eq_neither": abs_eq_neither,
            "abs_eq_neither_pct": round(abs_eq_neither / n_total * 100, 1),
        },
        "delta_distributions_ms": delta_summary,
        "mismatch_analysis": {
            "n_mismatch": n_mismatch,
            "mean_delta": round(float(np.mean(mm_deltas)), 2) if n_mismatch > 0 else 0,
            "p50_delta": round(float(np.median(mm_deltas)), 2) if n_mismatch > 0 else 0,
            "p95_delta": round(float(np.percentile(mm_deltas, 95)), 2) if n_mismatch > 0 else 0,
            "pct_within_10ms": round(sum(1 for d in mm_deltas if d <= 10) / n_mismatch * 100, 1) if n_mismatch > 0 else 0,
            "pct_within_20ms": round(sum(1 for d in mm_deltas if d <= 20) / n_mismatch * 100, 1) if n_mismatch > 0 else 0,
            "pct_within_50ms": round(sum(1 for d in mm_deltas if d <= 50) / n_mismatch * 100, 1) if n_mismatch > 0 else 0,
        } if n_mismatch > 0 else None,
        "qrs_duration_ms": {
            "mean": round(float(qrs_durations_ms.mean()), 1),
            "p50": round(float(np.median(qrs_durations_ms)), 1),
            "p95": round(float(np.percentile(qrs_durations_ms, 95)), 1),
        },
        "conclusion": (
            "LOCALIZATION_MISMATCH" if p50_delta > 20 else
            "MODERATE_MISMATCH" if p50_delta > 5 else
            "SIGN_ONLY_MISMATCH"
        ),
    }

    out_path = os.path.join(RESULTS_DIR, "audit_isp_007a.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
