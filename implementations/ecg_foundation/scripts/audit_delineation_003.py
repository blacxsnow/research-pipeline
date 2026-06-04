#!/usr/bin/env python3
"""AUDIT-DELINEATION-003: Cross-Lead Consistency Audit (LUDB)

For each beat in LUDB, compare landmark positions across all 6 leads.
Determines physiological lead variation.

Outputs:
    results/audit_delineation_003.json
    docs/AUDIT-DELINEATION-003.md
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SEED = 42
np.random.seed(SEED)

LANDMARKS = [
    "p_onset", "p_peak", "p_offset",
    "qrs_onset", "r_peak", "qrs_offset",
    "t_onset", "t_peak", "t_offset",
]


def compute_cross_lead_stats(delineation_dict: dict) -> dict:
    """Compute cross-lead statistics for one record.

    For each landmark, compute pairwise differences between leads.
    Returns dict of landmark -> {mean_shift, std_shift, max_shift, ...}.
    """
    lead_names = sorted(delineation_dict.keys())
    n_leads = len(lead_names)
    if n_leads < 2:
        return {}

    results = {}
    for lm in LANDMARKS:
        # Collect values per lead
        lead_vals = {}
        for lead in lead_names:
            del_obj = delineation_dict[lead]
            arr = getattr(del_obj, lm, None)
            if arr is not None and len(arr) > 0:
                # Filter to valid (>= 0) values
                valid = arr[arr >= 0]
                if len(valid) > 0:
                    lead_vals[lead] = valid

        if len(lead_vals) < 2:
            continue

        # Use the lead with most valid values as reference
        ref_lead = max(lead_vals.keys(), key=lambda k: len(lead_vals[k]))
        ref_vals = lead_vals[ref_lead]
        n_beats = len(ref_vals)

        # For each other lead, compute pairwise differences
        all_diffs = []
        per_lead_diffs = {}

        for lead in lead_names:
            if lead == ref_lead or lead not in lead_vals:
                continue

            other_vals = lead_vals[lead]
            n_common = min(n_beats, len(other_vals))
            if n_common == 0:
                continue

            diffs = other_vals[:n_common].astype(np.float64) - ref_vals[:n_common].astype(np.float64)
            all_diffs.extend(diffs.tolist())
            per_lead_diffs[f"{ref_lead}_vs_{lead}"] = {
                "mean_diff": round(float(np.mean(diffs)), 2),
                "std_diff": round(float(np.std(diffs)), 2),
                "max_abs_diff": round(float(np.max(np.abs(diffs))), 2),
                "n_beats": n_common,
            }

        if not all_diffs:
            continue

        all_diffs = np.array(all_diffs)
        results[lm] = {
            "n_leads_with_data": len(lead_vals),
            "reference_lead": ref_lead,
            "mean_shift": round(float(np.mean(all_diffs)), 2),
            "std_shift": round(float(np.std(all_diffs)), 2),
            "max_shift": round(float(np.max(np.abs(all_diffs))), 2),
            "p95_shift": round(float(np.percentile(np.abs(all_diffs), 95)), 2),
            "n_pairs": len(all_diffs),
            "per_lead_pair": per_lead_diffs,
        }

    return results


def main():
    t_start = time.time()
    print("=" * 70, flush=True)
    print("AUDIT-DELINEATION-003: Cross-Lead Consistency Audit (LUDB)", flush=True)
    print("=" * 70, flush=True)

    from src.data.datasets.ludb_loader import list_records, load_record

    records = list_records()
    print(f"  LUDB: {len(records)} records", flush=True)

    aggregate = {}
    for lm in LANDMARKS:
        aggregate[lm] = []

    per_record = []

    for rid in records:
        rec = load_record(rid)
        if rec.delineation is None or rec.r_peaks is None:
            per_record.append({"record_id": rid, "status": "no_delineation"})
            continue

        del_dict = rec.delineation
        if not isinstance(del_dict, dict):
            per_record.append({"record_id": rid, "status": "single_lead"})
            continue

        if len(del_dict) < 2:
            per_record.append({"record_id": rid, "status": "insufficient_leads"})
            continue

        stats = compute_cross_lead_stats(del_dict)
        for lm in LANDMARKS:
            if lm in stats and stats[lm].get("n_pairs", 0) > 0:
                aggregate[lm].append({
                    "mean_shift": stats[lm]["mean_shift"],
                    "std_shift": stats[lm]["std_shift"],
                    "max_shift": stats[lm]["max_shift"],
                    "p95_shift": stats[lm]["p95_shift"],
                })

        per_record.append({
            "record_id": rid,
            "n_leads": len(del_dict),
            "landmarks": {lm: {
                "mean_shift": stats.get(lm, {}).get("mean_shift", 0),
                "std_shift": stats.get(lm, {}).get("std_shift", 0),
                "max_shift": stats.get(lm, {}).get("max_shift", 0),
            } for lm in LANDMARKS if lm in stats},
        })

        if len(records) <= 20 or len(per_record) <= 5:
            print(f"  {rid}: {len(del_dict)} leads", flush=True)

    # Aggregate
    agg_summary = {}
    for lm in LANDMARKS:
        if not aggregate[lm]:
            agg_summary[lm] = {"n_records": 0}
            continue

        means = [d["mean_shift"] for d in aggregate[lm]]
        stds = [d["std_shift"] for d in aggregate[lm]]
        maxes = [d["max_shift"] for d in aggregate[lm]]
        p95s = [d["p95_shift"] for d in aggregate[lm]]

        agg_summary[lm] = {
            "n_records": len(aggregate[lm]),
            "mean_of_means": round(float(np.mean(means)), 2),
            "mean_of_stds": round(float(np.mean(stds)), 2),
            "max_of_maxes": round(float(np.max(maxes)), 2),
            "p95_of_p95s": round(float(np.percentile(p95s, 95)), 2) if p95s else 0,
        }

    elapsed = time.time() - t_start

    full_results = {
        "aggregate": agg_summary,
        "per_record": per_record,
        "_metadata": {"elapsed_seconds": round(elapsed, 1), "seed": SEED},
    }

    out_json = "results/audit_delineation_003.json"
    os.makedirs("results", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(full_results, f, indent=2, default=str)
    print(f"\nResults: {out_json}", flush=True)

    # Write report
    lines = [
        "# AUDIT-DELINEATION-003: Cross-Lead Consistency Audit (LUDB)",
        "",
        "**Status:** COMPLETE",
        "",
        "## Summary",
        "",
        "| Landmark | Records | Mean Shift (samples) | Mean Std | Max Shift | P95 Shift |",
        "|----------|---------|---------------------|----------|-----------|-----------|",
    ]

    for lm in LANDMARKS:
        a = agg_summary.get(lm, {})
        if a.get("n_records", 0) == 0:
            lines.append(f"| {lm} | 0 | - | - | - | - |")
            continue
        lines.append(
            f"| {lm} | {a['n_records']} | {a['mean_of_means']:.2f} "
            f"| {a['mean_of_stds']:.2f} | {a['max_of_maxes']:.2f} | {a['p95_of_p95s']:.2f} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "- **R-peak**: Should have minimal cross-lead shift (fiducial point)",
        "- **QRS onset/offset**: Expected to vary slightly across leads",
        "- **P/T landmarks**: May vary more due to lead-specific morphology",
        "",
        f"**Elapsed:** {elapsed:.1f}s",
    ])

    os.makedirs("docs", exist_ok=True)
    with open("docs/AUDIT-DELINEATION-003.md", "w") as f:
        f.write("\n".join(lines))
    print(f"Report: docs/AUDIT-DELINEATION-003.md", flush=True)

    print(f"\nTotal time: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
