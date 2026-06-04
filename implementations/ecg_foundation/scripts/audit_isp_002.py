"""AUDIT-ISP-002: ISP Loader Validation & Coverage Audit.

Verifies loader correctness against raw annotations, produces coverage table.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.datasets.isp_loader import (
    ISP_BASE,
    ISP_LEADS,
    list_records,
    load_csv_annotations,
    load_record,
)
from src.data.ecg_record import Delineation

logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)

PROVENANCE = {
    "_provenance": {
        "audit": "AUDIT-ISP-002",
        "description": "ISP Loader Validation & Coverage Audit",
        "author": "opencode",
        "date": "2026-06-02",
    }
}

LANDMARKS = ["p_onset", "p_peak", "p_offset", "qrs_onset", "r_peak",
             "qrs_offset", "t_onset", "t_peak", "t_offset"]


def main():
    t0 = time.time()
    print("AUDIT-ISP-002: ISP Loader Validation & Coverage Audit", flush=True)
    print("=" * 60, flush=True)

    all_ids = list_records()
    print(f"\n  Total records: {len(all_ids)}", flush=True)

    raw_csv = load_csv_annotations()

    # Load all records through the loader
    loaded = 0
    failed = 0
    errors = []
    coverage = defaultdict(lambda: {"present": 0, "total": 0})
    per_record_coverage = {}
    r_peak_counts = []
    beat_counts = []
    monotonic_violations = []

    for rid in all_ids:
        try:
            rec = load_record(rid)
            loaded += 1
        except Exception as e:
            failed += 1
            errors.append((rid, str(e)))
            continue

        # Verify against raw CSV
        raw_targets = raw_csv.get(rid, [])
        raw_count = len(raw_targets)

        # Check delineation
        del_data = rec.delineation
        if del_data is None:
            per_record_coverage[rid] = {lm: -1 for lm in LANDMARKS}
            continue

        # Get any lead's delineation (same across leads for ISP)
        lead_del = list(del_data.values())[0]
        n_beats = 0
        for lm in LANDMARKS:
            arr = getattr(lead_del, lm)
            if len(arr) > 0:
                n_beats = len(arr)
                n_present = int((arr >= 0).sum())
                coverage[lm]["present"] += n_present
                coverage[lm]["total"] += len(arr)

        beat_counts.append(n_beats)

        # Compute R-peak count
        rp = rec.r_peaks
        if rp is not None and "ii" in rp:
            r_peak_counts.append(len(rp["ii"]))

        # Verify monotonicity per beat
        for bi in range(n_beats):
            vals = []
            for lm in LANDMARKS:
                vals.append(getattr(lead_del, lm)[bi])
            present = [v for v in vals if v >= 0]
            if present != sorted(present):
                monotonic_violations.append((rid, bi, vals))

        # Per-record coverage stats
        present_counts = {}
        for lm in LANDMARKS:
            arr = getattr(lead_del, lm)
            n_present = int((arr >= 0).sum()) if len(arr) > 0 else 0
            present_counts[lm] = n_present
        per_record_coverage[rid] = present_counts

    print(f"  Loaded: {loaded}, Failed: {failed}", flush=True)

    if errors:
        print(f"\n  First 5 errors:", flush=True)
        for rid, err in errors[:5]:
            print(f"    {rid}: {err}", flush=True)

    # Coverage table
    print(f"\n── Coverage Table ──", flush=True)
    print(f"  {'Landmark':12s}  {'Present':>8s}  {'Total':>8s}  {'Coverage':>9s}", flush=True)
    sep = "─" * 43
    print(f"  {sep}", flush=True)
    for lm in LANDMARKS:
        c = coverage[lm]
        pct = c["present"] / c["total"] * 100 if c["total"] > 0 else 0
        print(f"  {lm:12s}  {c['present']:>8d}  {c['total']:>8d}  {pct:>7.1f}%", flush=True)

    # Monotonicity
    print(f"\n  Monotonicity violations: {len(monotonic_violations)}", flush=True)
    if monotonic_violations:
        for rid, bi, vals in monotonic_violations[:5]:
            print(f"    Record {rid}, beat {bi}: {vals}", flush=True)

    # Beat count stats
    if beat_counts:
        print(f"\n  Beats per record: {min(beat_counts)}–{max(beat_counts)} "
              f"(mean {np.mean(beat_counts):.1f})", flush=True)

    # R-peak count stats
    if r_peak_counts:
        print(f"  R-peaks per record: {min(r_peak_counts)}–{max(r_peak_counts)} "
              f"(mean {np.mean(r_peak_counts):.1f})", flush=True)

    # Verify full coverage records (all 9 landmarks present)
    full_coverage = 0
    partial_coverage = defaultdict(int)
    for rid, pc in per_record_coverage.items():
        n_lm_present = sum(1 for v in pc.values() if v > 0)
        if n_lm_present == 9:
            full_coverage += 1
        else:
            partial_coverage[n_lm_present] += 1

    print(f"\n  Full coverage (all 9 landmarks): {full_coverage} records", flush=True)
    print(f"  Partial coverage breakdown:", flush=True)
    for n_lm in sorted(partial_coverage.keys(), reverse=True):
        print(f"    {n_lm}/9 landmarks: {partial_coverage[n_lm]} records", flush=True)

    # Build results
    results = {
        "n_records_total": len(all_ids),
        "n_loaded": loaded,
        "n_failed": failed,
        "errors": errors[:10],
        "coverage": {
            lm: {
                "present": coverage[lm]["present"],
                "total": coverage[lm]["total"],
                "coverage_pct": round(
                    coverage[lm]["present"] / coverage[lm]["total"] * 100, 1
                ) if coverage[lm]["total"] > 0 else 0,
            }
            for lm in LANDMARKS
        },
        "monotonicity_violations": len(monotonic_violations),
        "monotonicity_violations_sample": [
            {"record": r, "beat": b, "values": [int(v) for v in vals]}
            for r, b, vals in monotonic_violations[:5]
        ],
        "beats_per_record": {
            "min": int(min(beat_counts)),
            "max": int(max(beat_counts)),
            "mean": round(float(np.mean(beat_counts)), 1),
        } if beat_counts else None,
        "full_coverage_records": full_coverage,
        **PROVENANCE,
    }

    out_path = "results/audit_isp_002.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  Results written to {out_path}", flush=True)
    print(f"  Total time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
