#!/usr/bin/env python3
"""AUDIT-DELINEATION-001A: Dataset Structure & Annotation Inventory

Verifies what delineation annotations exist across all datasets.
Builds complete coverage tables.

Outputs:
    results/audit_delineation_001a.json
    docs/AUDIT-DELINEATION-001A.md
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SEED = 42
np.random.seed(SEED)

LANDMARKS = [
    "p_onset", "p_peak", "p_offset",
    "qrs_onset", "r_peak", "qrs_offset",
    "t_onset", "t_peak", "t_offset",
]


def audit_qtdb():
    """Audit QTDB delineation structure."""
    from src.data.datasets.qtdb_loader import list_records, load_record

    records = list_records()
    print(f"  QTDB: {len(records)} records", flush=True)

    results = {
        "n_records": len(records),
        "records_with_delineation": 0,
        "records_without_delineation": 0,
        "records_with_q2c": 0,
        "expert1_available": 0,
        "expert2_available": 0,
        "per_landmark_available": {lm: 0 for lm in LANDMARKS},
        "per_record": [],
    }

    for rid in records:
        rec = load_record(rid, expert=1)
        has_del = rec.delineation is not None and rec.r_peaks is not None
        if has_del:
            results["records_with_delineation"] += 1
            del_obj = rec.delineation
            if isinstance(del_obj, dict):
                del_obj = list(del_obj.values())[0]
            n_beats = len(del_obj.r_peak) if del_obj.r_peak is not None else 0
            for lm in LANDMARKS:
                arr = getattr(del_obj, lm, None)
                if arr is not None and len(arr) > 0:
                    n_valid = int(np.sum(arr >= 0))
                    if n_valid > 0:
                        results["per_landmark_available"][lm] += 1
        else:
            results["records_without_delineation"] += 1

        # Check expert 2
        q2c_path = os.path.join(
            str(Path(__file__).resolve().parent.parent / "database" / "qtdb"),
            f"{rid}.q2c",
        )
        if os.path.exists(q2c_path):
            results["records_with_q2c"] += 1
            results["expert2_available"] += 1

        if has_del:
            results["expert1_available"] += 1

        results["per_record"].append({
            "record_id": rid,
            "has_delineation": has_del,
            "n_beats": n_beats if has_del else 0,
            "has_q2c": os.path.exists(q2c_path),
        })

    return results


def audit_ludb():
    """Audit LUDB delineation structure."""
    from src.data.datasets.ludb_loader import list_records, load_record

    records = list_records()
    print(f"  LUDB: {len(records)} records", flush=True)

    results = {
        "n_records": len(records),
        "records_with_delineation": 0,
        "records_without_delineation": 0,
        "per_landmark_available": {lm: 0 for lm in LANDMARKS},
        "per_lead_landmark": {},
        "per_record": [],
    }

    for rid in records:
        rec = load_record(rid)
        has_del = rec.delineation is not None and rec.r_peaks is not None
        if has_del:
            results["records_with_delineation"] += 1
            del_dict = rec.delineation
            if not isinstance(del_dict, dict):
                del_dict = {"lead0": del_dict}

            total_beats = 0
            for lead_name, del_obj in del_dict.items():
                n_beats = len(del_obj.r_peak) if del_obj.r_peak is not None else 0
                total_beats = max(total_beats, n_beats)

                if lead_name not in results["per_lead_landmark"]:
                    results["per_lead_landmark"][lead_name] = {lm: 0 for lm in LANDMARKS}

                for lm in LANDMARKS:
                    arr = getattr(del_obj, lm, None)
                    if arr is not None and len(arr) > 0:
                        n_valid = int(np.sum(arr >= 0))
                        if n_valid > 0:
                            results["per_landmark_available"][lm] += 1
                            results["per_lead_landmark"][lead_name][lm] += 1
        else:
            results["records_without_delineation"] += 1

        results["per_record"].append({
            "record_id": rid,
            "has_delineation": has_del,
            "n_leads": len(del_dict) if has_del and isinstance(del_dict, dict) else 0,
            "n_beats": total_beats if has_del else 0,
        })

    return results


def audit_mitdb():
    """Audit MITDB — no delineation expected."""
    from src.data.datasets.mitdb_loader import list_records, load_record

    records = list_records()
    print(f"  MITDB: {len(records)} records", flush=True)

    results = {
        "n_records": len(records),
        "records_with_delineation": 0,
        "records_without_delineation": len(records),
        "note": "MITDB has no P/QRS/T delineation annotations",
    }

    for rid in records[:3]:
        rec = load_record(rid)
        has_del = rec.delineation is not None and rec.r_peaks is not None
        if has_del:
            results["records_with_delineation"] += 1
            results["records_without_delineation"] -= 1

    return results


def audit_incart():
    """Audit INCART — no delineation expected."""
    from src.data.datasets.incart_loader import list_records, load_record

    records = list_records()
    print(f"  INCART: {len(records)} records", flush=True)

    results = {
        "n_records": len(records),
        "records_with_delineation": 0,
        "records_without_delineation": len(records),
        "note": "INCART has no P/QRS/T delineation annotations",
    }

    for rid in records[:3]:
        rec = load_record(rid)
        has_del = rec.delineation is not None and rec.r_peaks is not None
        if has_del:
            results["records_with_delineation"] += 1
            results["records_without_delineation"] -= 1

    return results


def write_report(results: dict, elapsed: float):
    """Write markdown report."""
    lines = [
        "# AUDIT-DELINEATION-001A: Dataset Structure & Annotation Inventory",
        "",
        "**Status:** COMPLETE",
        "",
        "## Summary",
        "",
        "| Dataset | Records | With Delineation | Without | Landmarks Available |",
        "|---------|---------|-----------------|---------|---------------------|",
    ]

    for ds_name, ds_key in [("QTDB", "qtdb"), ("LUDB", "ludb"), ("MITDB", "mitdb"), ("INCART", "incart")]:
        r = results[ds_key]
        n = r["n_records"]
        w = r.get("records_with_delineation", 0)
        wo = r.get("records_without_delineation", n)
        if ds_key in ("qtdb", "ludb"):
            lm_count = sum(1 for v in r.get("per_landmark_available", {}).values() if v > 0)
            lm_str = f"{lm_count}/9"
        else:
            lm_str = "N/A (R-peak only)"
        lines.append(f"| {ds_name} | {n} | {w} | {wo} | {lm_str} |")

    # QTDB details
    q = results["qtdb"]
    lines.extend([
        "",
        "## QTDB Details",
        "",
        f"- Expert 1 (`.q1c`): {q['expert1_available']}/{q['n_records']} records",
        f"- Expert 2 (`.q2c`): {q['expert2_available']}/{q['n_records']} records",
        f"- Records with `.q2c`: {q['records_with_q2c']}",
        "",
        "### Per-Landmark Availability (Expert 1)",
        "",
        "| Landmark | Records |",
        "|----------|---------|",
    ])
    for lm in LANDMARKS:
        count = q["per_landmark_available"].get(lm, 0)
        lines.append(f"| {lm} | {count}/{q['n_records']} |")

    # LUDB details
    l = results["ludb"]
    lines.extend([
        "",
        "## LUDB Details",
        "",
        "### Per-Landmark Availability",
        "",
        "| Landmark | Records |",
        "|----------|---------|",
    ])
    for lm in LANDMARKS:
        count = l["per_landmark_available"].get(lm, 0)
        lines.append(f"| {lm} | {count}/{l['n_records']} |")

    if l["per_lead_landmark"]:
        lines.extend([
            "",
            "### Per-Lead Landmark Coverage",
            "",
            "| Lead | " + " | ".join(LANDMARKS) + " |",
            "|------|" + "|".join(["---"] * len(LANDMARKS)) + "|",
        ])
        for lead_name in sorted(l["per_lead_landmark"].keys()):
            vals = [str(l["per_lead_landmark"][lead_name].get(lm, 0)) for lm in LANDMARKS]
            lines.append(f"| {lead_name} | " + " | ".join(vals) + " |")

    lines.extend([
        "",
        f"**Elapsed:** {elapsed:.1f}s",
    ])

    return "\n".join(lines)


def main():
    t_start = time.time()
    print("=" * 70, flush=True)
    print("AUDIT-DELINEATION-001A: Dataset Structure & Annotation Inventory", flush=True)
    print("=" * 70, flush=True)

    results = {}
    for ds_name, audit_fn in [
        ("qtdb", audit_qtdb),
        ("ludb", audit_ludb),
        ("mitdb", audit_mitdb),
        ("incart", audit_incart),
    ]:
        print(f"\n── {ds_name.upper()} ──", flush=True)
        results[ds_name] = audit_fn()

    elapsed = time.time() - t_start
    results["_metadata"] = {
        "elapsed_seconds": round(elapsed, 1),
        "seed": SEED,
    }

    # Save JSON
    out_json = "results/audit_delineation_001a.json"
    os.makedirs("results", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults: {out_json}", flush=True)

    # Save report
    report = write_report(results, elapsed)
    os.makedirs("docs", exist_ok=True)
    with open("docs/AUDIT-DELINEATION-001A.md", "w") as f:
        f.write(report)
    print(f"Report: docs/AUDIT-DELINEATION-001A.md", flush=True)

    print(f"\nTotal time: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
