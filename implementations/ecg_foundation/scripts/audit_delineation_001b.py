#!/usr/bin/env python3
"""AUDIT-DELINEATION-001B: Annotation Coverage Audit

Determines how many beats contain each landmark for every record.

Outputs:
    results/audit_delineation_001b.json
    docs/AUDIT-DELINEATION-001B.md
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


def compute_coverage(delineation) -> dict[str, dict]:
    """Compute per-landmark coverage for a Delineation object.

    Returns dict of landmark -> {n_total, n_available, coverage_pct}.
    """
    n_beats = len(delineation.r_peak) if delineation.r_peak is not None else 0
    if n_beats == 0:
        return {lm: {"n_total": 0, "n_available": 0, "coverage_pct": 0.0} for lm in LANDMARKS}

    result = {}
    for lm in LANDMARKS:
        arr = getattr(delineation, lm, None)
        if arr is None or len(arr) == 0:
            result[lm] = {"n_total": n_beats, "n_available": 0, "coverage_pct": 0.0}
        else:
            n_valid = int(np.sum(arr >= 0))
            result[lm] = {
                "n_total": n_beats,
                "n_available": n_valid,
                "coverage_pct": round(n_valid / n_beats * 100, 2) if n_beats > 0 else 0.0,
            }
    return result


def audit_qtdb():
    """Audit QTDB annotation coverage per record."""
    from src.data.datasets.qtdb_loader import list_records, load_record

    records = list_records()
    print(f"  QTDB: {len(records)} records", flush=True)

    per_record = []
    aggregate = {lm: {"total_beats": 0, "total_available": 0} for lm in LANDMARKS}

    for rid in records:
        rec = load_record(rid, expert=1)
        if rec.delineation is None or rec.r_peaks is None:
            per_record.append({"record_id": rid, "n_beats": 0, "coverage": {}})
            continue

        del_obj = rec.delineation
        if isinstance(del_obj, dict):
            del_obj = list(del_obj.values())[0]

        coverage = compute_coverage(del_obj)
        for lm in LANDMARKS:
            aggregate[lm]["total_beats"] += coverage[lm]["n_total"]
            aggregate[lm]["total_available"] += coverage[lm]["n_available"]

        per_record.append({
            "record_id": rid,
            "n_beats": coverage["r_peak"]["n_total"],
            "coverage": {lm: coverage[lm]["coverage_pct"] for lm in LANDMARKS},
        })

    overall = {}
    for lm in LANDMARKS:
        t = aggregate[lm]["total_beats"]
        a = aggregate[lm]["total_available"]
        overall[lm] = {
            "total_beats": t,
            "total_available": a,
            "coverage_pct": round(a / t * 100, 2) if t > 0 else 0.0,
        }

    return {"per_record": per_record, "overall": overall}


def audit_ludb():
    """Audit LUDB annotation coverage per record and lead."""
    from src.data.datasets.ludb_loader import list_records, load_record

    records = list_records()
    print(f"  LUDB: {len(records)} records", flush=True)

    per_record = []
    aggregate = {lm: {"total_beats": 0, "total_available": 0} for lm in LANDMARKS}

    for rid in records:
        rec = load_record(rid)
        if rec.delineation is None or rec.r_peaks is None:
            per_record.append({"record_id": rid, "n_leads": 0, "n_beats": 0, "coverage": {}})
            continue

        del_dict = rec.delineation
        if not isinstance(del_dict, dict):
            del_dict = {"lead0": del_dict}

        lead_coverage = {}
        max_beats = 0
        for lead_name, del_obj in del_dict.items():
            coverage = compute_coverage(del_obj)
            lead_coverage[lead_name] = {lm: coverage[lm]["coverage_pct"] for lm in LANDMARKS}
            max_beats = max(max_beats, coverage["r_peak"]["n_total"])
            for lm in LANDMARKS:
                aggregate[lm]["total_beats"] += coverage[lm]["n_total"]
                aggregate[lm]["total_available"] += coverage[lm]["n_available"]

        per_record.append({
            "record_id": rid,
            "n_leads": len(del_dict),
            "n_beats": max_beats,
            "coverage": lead_coverage,
        })

    overall = {}
    for lm in LANDMARKS:
        t = aggregate[lm]["total_beats"]
        a = aggregate[lm]["total_available"]
        overall[lm] = {
            "total_beats": t,
            "total_available": a,
            "coverage_pct": round(a / t * 100, 2) if t > 0 else 0.0,
        }

    return {"per_record": per_record, "overall": overall}


def write_report(results: dict, elapsed: float):
    """Write markdown report."""
    lines = [
        "# AUDIT-DELINEATION-001B: Annotation Coverage Audit",
        "",
        "**Status:** COMPLETE",
        "",
        "## Overall Coverage",
        "",
        "### QTDB (Expert 1)",
        "",
        "| Landmark | Total Beats | Available | Coverage |",
        "|----------|-------------|-----------|----------|",
    ]

    for lm in LANDMARKS:
        o = results["qtdb"]["overall"].get(lm, {})
        lines.append(f"| {lm} | {o.get('total_beats', 0)} | {o.get('total_available', 0)} | {o.get('coverage_pct', 0):.1f}% |")

    lines.extend([
        "",
        "### LUDB (All Leads Combined)",
        "",
        "| Landmark | Total Beats | Available | Coverage |",
        "|----------|-------------|-----------|----------|",
    ])

    for lm in LANDMARKS:
        o = results["ludb"]["overall"].get(lm, {})
        lines.append(f"| {lm} | {o.get('total_beats', 0)} | {o.get('total_available', 0)} | {o.get('coverage_pct', 0):.1f}% |")

    # Per-record summary
    lines.extend([
        "",
        "## Per-Record Summary (QTDB, first 10 records)",
        "",
        "| Record | Beats | Pon | Ppk | Poff | Qon | R | Qoff | Ton | Tpk | Toff |",
        "|--------|-------|-----|-----|------|-----|---|------|-----|-----|------|",
    ])

    for rec in results["qtdb"]["per_record"][:10]:
        c = rec.get("coverage", {})
        vals = [f"{c.get(lm, 0):.0f}" if c.get(lm, 0) > 0 else "-" for lm in LANDMARKS]
        lines.append(f"| {rec['record_id']} | {rec['n_beats']} | " + " | ".join(vals) + " |")

    lines.extend([
        "",
        f"**Elapsed:** {elapsed:.1f}s",
    ])

    return "\n".join(lines)


def main():
    t_start = time.time()
    print("=" * 70, flush=True)
    print("AUDIT-DELINEATION-001B: Annotation Coverage Audit", flush=True)
    print("=" * 70, flush=True)

    results = {}
    for ds_name, audit_fn in [("qtdb", audit_qtdb), ("ludb", audit_ludb)]:
        print(f"\n── {ds_name.upper()} ──", flush=True)
        results[ds_name] = audit_fn()

    elapsed = time.time() - t_start
    results["_metadata"] = {"elapsed_seconds": round(elapsed, 1), "seed": SEED}

    out_json = "results/audit_delineation_001b.json"
    os.makedirs("results", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults: {out_json}", flush=True)

    report = write_report(results, elapsed)
    os.makedirs("docs", exist_ok=True)
    with open("docs/AUDIT-DELINEATION-001B.md", "w") as f:
        f.write(report)
    print(f"Report: docs/AUDIT-DELINEATION-001B.md", flush=True)

    print(f"\nTotal time: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
