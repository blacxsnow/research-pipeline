#!/usr/bin/env python3
"""AUDIT-ISP-007: Annotation Convention Mismatch Audit.

Quantify whether ISP's algorithmically derived peaks (max-abs-amplitude)
agree with expert-defined peak conventions used in LUDB/QTDB.

Key question: When ISP computes r_peak = argmax(|signal|) within QRS
onset-offset, does this select the same sample as an expert would?

Risks:
  1. SIGN CONVENTION: In lead II, QRS has R↑ (positive) then S↓ (negative).
     If |S| > |R|, argmax(|signal|) selects S-wave trough, not R-peak.
  2. T-WAVE POLARITY: Inverted or biphasic T-waves may have peak at
     negative deflection.
  3. P-WAVE: Usually monophasic positive in lead II; lower risk.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.datasets.isp_loader import ISP_BASE, list_records, load_record

LEAD = "ii"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def check_peak_sign_convention(rec, lead: str = LEAD):
    """For each QRS complex, check whether the derived 'R-peak' lands on
    a positive (R-wave) or negative (S-wave) deflection.

    Returns a list of dicts with beat-level info.
    """
    if rec.delineation is None or lead not in rec.delineation:
        return []

    del_obj = rec.delineation[lead]
    lead_idx = rec.metadata.lead_names.index(lead)
    sig_ch = rec.signal[lead_idx]

    beats = []
    for bi in range(len(del_obj.r_peak)):
        rp = del_obj.r_peak[bi]
        if rp < 0:
            continue
        qrs_onset = del_obj.qrs_onset[bi]
        qrs_offset = del_obj.qrs_offset[bi]

        # Signal amplitude at derived R-peak
        val_at_rpeak = sig_ch[rp]

        # For context: max positive and max negative in QRS window
        if qrs_onset >= 0 and qrs_offset > qrs_onset:
            seg = sig_ch[qrs_onset:qrs_offset]
            max_pos = seg.max()
            max_neg = seg.min()
            r_amplitude = max_pos
            s_amplitude = abs(max_neg) if max_neg < 0 else 0.0
        else:
            r_amplitude = max(val_at_rpeak, 0)
            s_amplitude = max(-val_at_rpeak, 0)

        is_signed_negative = val_at_rpeak < 0
        r_dominates = r_amplitude >= s_amplitude

        beats.append({
            "beat_idx": int(bi),
            "record_id": rec.record_id,
            "r_peak": int(rp),
            "val_at_rpeak": float(val_at_rpeak),
            "r_amplitude": float(r_amplitude),
            "s_amplitude": float(s_amplitude),
            "is_signed_negative": bool(is_signed_negative),
            "r_dominates": bool(r_dominates),
            "s_dominates": bool(not r_dominates and s_amplitude > r_amplitude),
        })

    return beats


def check_t_peak_sign(rec, lead: str = LEAD):
    """Check if T-peak derived from argmax(|signal|) lands on positive
    or negative deflection. T waves can be inverted in pathology.

    Also check if the T-wave morphology is monophasic (single dominant
    peak) or biphasic.
    """
    if rec.delineation is None or lead not in rec.delineation:
        return []

    del_obj = rec.delineation[lead]
    lead_idx = rec.metadata.lead_names.index(lead)
    sig_ch = rec.signal[lead_idx]

    beats = []
    for bi in range(len(del_obj.t_peak)):
        tp = del_obj.t_peak[bi]
        if tp < 0:
            continue
        t_onset = del_obj.t_onset[bi]
        t_offset = del_obj.t_offset[bi]

        val_at_tpeak = sig_ch[tp]

        if t_onset >= 0 and t_offset > t_onset:
            seg = sig_ch[t_onset:t_offset]
            max_pos = seg.max()
            max_neg = seg.min()
            # Biphasic detection: both positive and negative >30% of max amplitude
            pos_mag = max_pos
            neg_mag = abs(max_neg)
            total = pos_mag + neg_mag
            is_biphasic = (total > 0 and pos_mag > 0.3 * total and neg_mag > 0.3 * total)
        else:
            pos_mag = max(val_at_tpeak, 0)
            neg_mag = max(-val_at_tpeak, 0)
            is_biphasic = False

        beats.append({
            "beat_idx": int(bi),
            "record_id": rec.record_id,
            "t_peak": int(tp),
            "val_at_tpeak": float(val_at_tpeak),
            "positive_amplitude": float(pos_mag),
            "negative_amplitude": float(neg_mag),
            "is_negative": bool(val_at_tpeak < 0),
            "is_biphasic": bool(is_biphasic),
        })

    return beats


def check_p_peak_sign(rec, lead: str = LEAD):
    """P waves are normally positive in lead II. Check for inverted P waves."""
    if rec.delineation is None or lead not in rec.delineation:
        return []

    del_obj = rec.delineation[lead]
    lead_idx = rec.metadata.lead_names.index(lead)
    sig_ch = rec.signal[lead_idx]

    beats = []
    for bi in range(len(del_obj.p_peak)):
        pp = del_obj.p_peak[bi]
        if pp < 0:
            continue

        val_at_ppeak = sig_ch[pp]
        beats.append({
            "beat_idx": int(bi),
            "record_id": rec.record_id,
            "p_peak": int(pp),
            "val_at_ppeak": float(val_at_ppeak),
            "is_negative": bool(val_at_ppeak < 0),
        })

    return beats


def main():
    print("=" * 70, flush=True)
    print("AUDIT-ISP-007: Annotation Convention Mismatch", flush=True)
    print("=" * 70, flush=True)

    records = list_records()
    print(f"\nLoading {len(records)} records...", flush=True)

    r_peak_results = []
    t_peak_results = []
    p_peak_results = []

    n_loaded = 0
    n_errors = 0
    for rid in records:
        try:
            rec = load_record(rid)
            n_loaded += 1
            r_peak_results.extend(check_peak_sign_convention(rec))
            t_peak_results.extend(check_t_peak_sign(rec))
            p_peak_results.extend(check_p_peak_sign(rec))
        except Exception as e:
            n_errors += 1
            print(f"  Error loading {rid}: {e}", flush=True)

    print(f"\nLoaded: {n_loaded}, Errors: {n_errors}", flush=True)

    # ── R-peak analysis ──
    print("\n── R-PEAK SIGN CONVENTION ──", flush=True)
    n_r = len(r_peak_results)
    if n_r > 0:
        n_negative = sum(1 for b in r_peak_results if b["is_signed_negative"])
        n_s_dominant = sum(1 for b in r_peak_results if b["s_dominates"])
        n_r_dominant = sum(1 for b in r_peak_results if b["r_dominates"])

        print(f"  Total QRS beats: {n_r}", flush=True)
        print(f"  R-peak on NEGATIVE deflection (S-wave): {n_negative} ({n_negative/n_r*100:.1f}%)",
              flush=True)
        print(f"  S-wave dominates |S| > |R|: {n_s_dominant} ({n_s_dominant/n_r*100:.1f}%)",
              flush=True)
        print(f"  R-wave dominates |R| >= |S|: {n_r_dominant} ({n_r_dominant/n_r*100:.1f}%)",
              flush=True)

        # Per-records with negative R-peaks
        neg_records = set(b["record_id"] for b in r_peak_results if b["is_signed_negative"])
        print(f"  Records with any negative 'R-peak': {len(neg_records)}", flush=True)
    else:
        print("  No R-peak data available", flush=True)

    # ── T-peak analysis ──
    print("\n── T-PEAK SIGN & MORPHOLOGY ──", flush=True)
    n_t = len(t_peak_results)
    if n_t > 0:
        n_t_neg = sum(1 for b in t_peak_results if b["is_negative"])
        n_t_biphasic = sum(1 for b in t_peak_results if b["is_biphasic"])

        print(f"  Total T-wave beats: {n_t}", flush=True)
        print(f"  T-peak on NEGATIVE deflection: {n_t_neg} ({n_t_neg/n_t*100:.1f}%)",
              flush=True)
        print(f"  Biphasic T-waves (both + and - >30% of span): {n_t_biphasic} ({n_t_biphasic/n_t*100:.1f}%)",
              flush=True)

        neg_t_records = set(b["record_id"] for b in t_peak_results if b["is_negative"])
        print(f"  Records with any negative T-peak: {len(neg_t_records)}", flush=True)
    else:
        print("  No T-peak data available", flush=True)

    # ── P-peak analysis ──
    print("\n── P-PEAK SIGN ──", flush=True)
    n_p = len(p_peak_results)
    if n_p > 0:
        n_p_neg = sum(1 for b in p_peak_results if b["is_negative"])
        print(f"  Total P-wave beats: {n_p}", flush=True)
        print(f"  P-peak on NEGATIVE deflection (inverted P): {n_p_neg} ({n_p_neg/n_p*100:.1f}%)",
              flush=True)
    else:
        print("  No P-peak data available", flush=True)

    # ── Summary ──
    print("\n── SUMMARY ──", flush=True)
    print(f"  ISP-derived peaks use argmax(|signal|) within onset-offset window.", flush=True)
    print(f"  In LUDB/QTDB, experts mark peaks by visual inspection.", flush=True)

    has_s_sign_mismatch = n_r > 0 and n_negative > 0

    if has_s_sign_mismatch:
        print(f"\n  ⚠ SIGN CONVENTION MISMATCH DETECTED:", flush=True)
        print(f"    {n_negative}/{n_r} ({n_negative/n_r*100:.1f}%) 'R-peaks' are actually", flush=True)
        print(f"    S-wave troughs (negative deflection). argmax(|signal|) in lead II", flush=True)
        print(f"    picks the deepest S-wave when |S| > |R|.", flush=True)
    else:
        print(f"\n  ✓ No sign convention mismatch detected.", flush=True)

    # Save results
    results = {
        "n_records": n_loaded,
        "n_errors": n_errors,
        "r_peak": {
            "total_beats": n_r,
            "negative_deflection": int(n_negative) if n_r > 0 else 0,
            "negative_pct": round(n_negative / n_r * 100, 1) if n_r > 0 else 0.0,
            "s_dominant": int(n_s_dominant) if n_r > 0 else 0,
            "r_dominant": int(n_r_dominant) if n_r > 0 else 0,
            "records_with_negative_rpeak": len(neg_records) if n_r > 0 else 0,
        },
        "t_peak": {
            "total_beats": n_t,
            "negative_deflection": int(n_t_neg) if n_t > 0 else 0,
            "negative_pct": round(n_t_neg / n_t * 100, 1) if n_t > 0 else 0.0,
            "biphasic": int(n_t_biphasic) if n_t > 0 else 0,
            "biphasic_pct": round(n_t_biphasic / n_t * 100, 1) if n_t > 0 else 0.0,
            "records_with_negative_tpeak": len(neg_t_records) if n_t > 0 else 0,
        },
        "p_peak": {
            "total_beats": n_p,
            "negative_deflection": int(n_p_neg) if n_p > 0 else 0,
            "negative_pct": round(n_p_neg / n_p * 100, 1) if n_p > 0 else 0.0,
        },
        "conclusion": (
            "SIGN_MISMATCH" if has_s_sign_mismatch else "NO_MISMATCH"
        ),
    }

    out_path = os.path.join(RESULTS_DIR, "audit_isp_007.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
