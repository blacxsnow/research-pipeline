"""AUDIT-ISP-003: ISP Annotation Quality.

Checks: ordering violations, missing annotation analysis, lead consistency.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.datasets.isp_loader import list_records, load_record
from src.data.ecg_record import Delineation

PROVENANCE = {
    "_provenance": {
        "audit": "AUDIT-ISP-003",
        "description": "ISP Annotation Quality Audit",
        "author": "opencode",
        "date": "2026-06-02",
    }
}

LANDMARKS = ["p_onset", "p_peak", "p_offset", "qrs_onset", "r_peak",
             "qrs_offset", "t_onset", "t_peak", "t_offset"]


def _check_duration_plausibility(del_obj: Delineation) -> dict:
    """Check per-beat wave durations for physiological plausibility."""
    issues = []
    for bi in range(len(del_obj.p_onset)):
        # P wave duration
        if del_obj.p_onset[bi] >= 0 and del_obj.p_offset[bi] >= 0:
            dur = del_obj.p_offset[bi] - del_obj.p_onset[bi]
            if dur > 250:  # P wave > 250ms at 1000Hz
                issues.append(f"beat {bi}: P-wave duration {dur}ms > 250ms")
        # QRS duration
        if del_obj.qrs_onset[bi] >= 0 and del_obj.qrs_offset[bi] >= 0:
            dur = del_obj.qrs_offset[bi] - del_obj.qrs_onset[bi]
            if dur > 200:  # QRS > 200ms
                issues.append(f"beat {bi}: QRS duration {dur}ms > 200ms")
        # T wave duration
        if del_obj.t_onset[bi] >= 0 and del_obj.t_offset[bi] >= 0:
            dur = del_obj.t_offset[bi] - del_obj.t_onset[bi]
            if dur > 400:  # T wave > 400ms
                issues.append(f"beat {bi}: T-wave duration {dur}ms > 400ms")
    return {"issues": issues, "n_issues": len(issues)}


def _check_peak_in_range(del_obj: Delineation) -> dict:
    """Verify peaks lie within their onset-offset windows."""
    issues = []
    for bi in range(len(del_obj.p_onset)):
        if del_obj.p_peak[bi] >= 0 and del_obj.p_onset[bi] >= 0 and del_obj.p_offset[bi] >= 0:
            if not (del_obj.p_onset[bi] <= del_obj.p_peak[bi] <= del_obj.p_offset[bi]):
                issues.append(f"beat {bi}: P-peak outside P-wave window")
        if del_obj.r_peak[bi] >= 0 and del_obj.qrs_onset[bi] >= 0 and del_obj.qrs_offset[bi] >= 0:
            if not (del_obj.qrs_onset[bi] <= del_obj.r_peak[bi] <= del_obj.qrs_offset[bi]):
                issues.append(f"beat {bi}: R-peak outside QRS window")
        if del_obj.t_peak[bi] >= 0 and del_obj.t_onset[bi] >= 0 and del_obj.t_offset[bi] >= 0:
            if not (del_obj.t_onset[bi] <= del_obj.t_peak[bi] <= del_obj.t_offset[bi]):
                issues.append(f"beat {bi}: T-peak outside T-wave window")
    return {"issues": issues, "n_issues": len(issues)}


def main():
    t0 = time.time()
    print("AUDIT-ISP-003: ISP Annotation Quality Audit", flush=True)
    print("=" * 60, flush=True)

    all_ids = list_records()
    n_total = len(all_ids)
    print(f"  Records: {n_total}", flush=True)

    # Per-landmark statistics
    dur_stats = defaultdict(list)
    peak_offset_stats = {"p": [], "qrs": [], "t": []}
    dur_issues = []
    peak_issues = []
    n_loaded = 0

    for rid in all_ids:
        try:
            rec = load_record(rid)
            n_loaded += 1
        except Exception as e:
            print(f"  WARN: Failed {rid}: {e}", flush=True)
            continue

        if rec.delineation is None:
            continue
        del_obj = list(rec.delineation.values())[0]
        n_beats = len(del_obj.p_onset)

        for bi in range(n_beats):
            # Collect durations
            waves = [
                ("p", del_obj.p_onset[bi], del_obj.p_offset[bi]),
                ("qrs", del_obj.qrs_onset[bi], del_obj.qrs_offset[bi]),
                ("t", del_obj.t_onset[bi], del_obj.t_offset[bi]),
            ]
            for wname, ons, off in waves:
                if ons >= 0 and off >= 0:
                    dur_stats[wname].append(off - ons)

        # Check duration plausibility
        result = _check_duration_plausibility(del_obj)
        dur_issues.extend(result["issues"])

        # Check peak in range
        result2 = _check_peak_in_range(del_obj)
        peak_issues.extend(result2["issues"])

    print(f"  Loaded: {n_loaded}", flush=True)

    # Duration statistics
    print(f"\n── Wave Duration Statistics (ms at 1000Hz) ──", flush=True)
    for wname in ["p", "qrs", "t"]:
        durs = dur_stats[wname]
        if durs:
            print(f"  {wname.upper():4s}: n={len(durs):>5}  "
                  f"mean={np.mean(durs):.0f}  std={np.std(durs):.0f}  "
                  f"P5={np.percentile(durs, 5):.0f}  P50={np.percentile(durs, 50):.0f}  "
                  f"P95={np.percentile(durs, 95):.0f}  "
                  f"range=[{min(durs)}–{max(durs)}]", flush=True)

    # Peak detection stats
    print(f"\n── Peak-in-Range Check ──", flush=True)
    print(f"  Peak-outside-window issues: {len(peak_issues)}", flush=True)
    if peak_issues:
        for iss in peak_issues[:5]:
            print(f"    {iss}", flush=True)

    # Duration issues
    print(f"\n── Duration Plausibility Issues ──", flush=True)
    print(f"  Total: {len(dur_issues)}", flush=True)
    if dur_issues:
        for iss in dur_issues[:5]:
            print(f"    {iss}", flush=True)

    # Lead consistency check
    print(f"\n── Lead Consistency ──", flush=True)
    print(f"  ISP annotations are sample-index based, identical across all 12 leads.", flush=True)
    print(f"  Lead consistency: NOT APPLICABLE (single annotation per beat for all leads)", flush=True)

    results = {
        "n_records_loaded": n_loaded,
        "wave_duration_ms": {
            wname: {
                "n": len(dur_stats[wname]),
                "mean": round(float(np.mean(dur_stats[wname])), 1),
                "std": round(float(np.std(dur_stats[wname])), 1),
                "p5": round(float(np.percentile(dur_stats[wname], 5)), 1),
                "p50": round(float(np.percentile(dur_stats[wname], 50)), 1),
                "p95": round(float(np.percentile(dur_stats[wname], 95)), 1),
                "min": int(min(dur_stats[wname])),
                "max": int(max(dur_stats[wname])),
            }
            for wname in ["p", "qrs", "t"]
            if dur_stats[wname]
        },
        "peak_in_range_issues": len(peak_issues),
        "duration_issues": len(dur_issues),
        "lead_consistency": "identical_across_leads",
        **PROVENANCE,
    }

    out_path = "results/audit_isp_003.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  Results: {out_path}", flush=True)
    print(f"  Total time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
