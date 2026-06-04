#!/usr/bin/env python3
"""AUDIT-DELINEATION-002: Physiological Ordering Audit

Verifies temporal ordering for every beat:
    p_onset ≤ p_peak ≤ p_offset ≤ qrs_onset ≤ r_peak ≤ qrs_offset ≤ t_onset ≤ t_peak ≤ t_offset

Outputs:
    results/audit_delineation_002.json
    docs/AUDIT-DELINEATION-002.md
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

# Ordered sequence of landmarks for physiological ordering
LANDMARK_ORDER = [
    "p_onset", "p_peak", "p_offset",
    "qrs_onset", "r_peak", "qrs_offset",
    "t_onset", "t_peak", "t_offset",
]

# Pairs to check: (left, right) means left ≤ right
ORDER_PAIRS = [
    ("p_onset", "p_peak"),
    ("p_peak", "p_offset"),
    ("p_offset", "qrs_onset"),
    ("qrs_onset", "r_peak"),
    ("r_peak", "qrs_offset"),
    ("qrs_offset", "t_onset"),
    ("t_onset", "t_peak"),
    ("t_peak", "t_offset"),
]


def check_ordering(delineation) -> list[dict]:
    """Check physiological ordering for all beats in a Delineation.

    Returns list of violations: [{beat_idx, left, right, left_val, right_val, gap_samples}]
    """
    n_beats = len(delineation.r_peak)
    violations = []

    for i in range(n_beats):
        for left_lm, right_lm in ORDER_PAIRS:
            left_val = int(getattr(delineation, left_lm)[i])
            right_val = int(getattr(delineation, right_lm)[i])

            # Skip if either is -1 (missing)
            if left_val < 0 or right_val < 0:
                continue

            if left_val > right_val:
                violations.append({
                    "beat_idx": i,
                    "left": left_lm,
                    "right": right_lm,
                    "left_val": left_val,
                    "right_val": right_val,
                    "gap_samples": left_val - right_val,
                })

    return violations


def audit_dataset(name: str, load_fn, list_fn) -> dict:
    """Audit physiological ordering for an entire dataset."""
    records = list_fn()
    print(f"  {name}: {len(records)} records", flush=True)

    total_beats = 0
    total_violations = 0
    violation_by_pair = {}
    per_record = []

    for rid in records:
        rec = load_fn(rid)
        if rec.delineation is None or rec.r_peaks is None:
            per_record.append({"record_id": rid, "n_beats": 0, "n_violations": 0})
            continue

        del_obj = rec.delineation
        if isinstance(del_obj, dict):
            # For LUDB, check all leads — but use the primary lead
            del_obj = list(del_obj.values())[0]

        n_beats = len(del_obj.r_peak)
        total_beats += n_beats

        violations = check_ordering(del_obj)
        total_violations += len(violations)

        for v in violations:
            pair_key = f"{v['left']} > {v['right']}"
            violation_by_pair[pair_key] = violation_by_pair.get(pair_key, 0) + 1

        per_record.append({
            "record_id": rid,
            "n_beats": n_beats,
            "n_violations": len(violations),
            "violation_rate": round(len(violations) / n_beats * 100, 2) if n_beats > 0 else 0.0,
            "violations": violations[:5],  # Store first 5
        })

        if len(records) <= 20 or rid in records[:5]:
            pass  # Print all for small datasets

    violation_rate = round(total_violations / total_beats * 100, 2) if total_beats > 0 else 0.0

    return {
        "n_records": len(records),
        "total_beats": total_beats,
        "total_violations": total_violations,
        "violation_rate_pct": violation_rate,
        "violation_by_pair": violation_by_pair,
        "per_record": per_record,
    }


def main():
    t_start = time.time()
    print("=" * 70, flush=True)
    print("AUDIT-DELINEATION-002: Physiological Ordering Audit", flush=True)
    print("=" * 70, flush=True)

    results = {}

    # QTDB
    print("\n── QTDB ──", flush=True)
    from src.data.datasets.qtdb_loader import list_records as qtdb_list, load_record as qtdb_load
    results["qtdb"] = audit_dataset("QTDB", qtdb_load, qtdb_list)

    # LUDB
    print("\n── LUDB ──", flush=True)
    from src.data.datasets.ludb_loader import list_records as ludb_list, load_record as ludb_load
    results["ludb"] = audit_dataset("LUDB", ludb_load, ludb_list)

    elapsed = time.time() - t_start
    results["_metadata"] = {"elapsed_seconds": round(elapsed, 1), "seed": SEED}

    # Save JSON
    out_json = "results/audit_delineation_002.json"
    os.makedirs("results", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults: {out_json}", flush=True)

    # Write report
    lines = [
        "# AUDIT-DELINEATION-002: Physiological Ordering Audit",
        "",
        "**Status:** COMPLETE",
        "",
        "## Summary",
        "",
        "| Dataset | Records | Total Beats | Violations | Violation Rate |",
        "|---------|---------|-------------|------------|----------------|",
    ]

    for ds in ["qtdb", "ludb"]:
        r = results[ds]
        lines.append(
            f"| {ds.upper()} | {r['n_records']} | {r['total_beats']} "
            f"| {r['total_violations']} | {r['violation_rate_pct']:.2f}% |"
        )

    # Violation pairs
    lines.extend([
        "",
        "## Violation Pairs (Across All Datasets)",
        "",
        "| Pair | Count |",
        "|------|-------|",
    ])

    all_pairs = {}
    for ds in ["qtdb", "ludb"]:
        for pair, count in results[ds].get("violation_by_pair", {}).items():
            all_pairs[pair] = all_pairs.get(pair, 0) + count

    for pair, count in sorted(all_pairs.items(), key=lambda x: -x[1]):
        lines.append(f"| {pair} | {count} |")

    # Worst records
    lines.extend([
        "",
        "## Worst Records (Top 10 by violation count)",
        "",
        "| Dataset | Record | Beats | Violations | Rate | Worst Pair |",
        "|---------|--------|-------|------------|------|------------|",
    ])

    worst = []
    for ds in ["qtdb", "ludb"]:
        for rec in results[ds].get("per_record", []):
            if rec["n_violations"] > 0:
                worst.append((ds, rec))
    worst.sort(key=lambda x: -x[1]["n_violations"])

    for ds, rec in worst[:10]:
        worst_pair = ""
        if rec.get("violations"):
            v = rec["violations"][0]
            worst_pair = f"{v['left']} > {v['right']}"
        lines.append(
            f"| {ds.upper()} | {rec['record_id']} | {rec['n_beats']} "
            f"| {rec['n_violations']} | {rec['violation_rate']:.2f}% | {worst_pair} |"
        )

    lines.extend([
        "",
        f"**Elapsed:** {elapsed:.1f}s",
    ])

    os.makedirs("docs", exist_ok=True)
    with open("docs/AUDIT-DELINEATION-002.md", "w") as f:
        f.write("\n".join(lines))
    print(f"Report: docs/AUDIT-DELINEATION-002.md", flush=True)

    print(f"\nTotal time: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
