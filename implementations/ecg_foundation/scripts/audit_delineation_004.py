#!/usr/bin/env python3
"""AUDIT-DELINEATION-004: QTDB Delineation Density Audit

Determines how many R-peaks actually have delineation vs total R-peaks.

The QTDB `.q1c` file contains sparse annotations — only a subset of beats
have full P-QRS-T delineation. The `.atr` file contains ALL R-peaks.

This audit quantifies the gap.

Outputs:
    results/audit_delineation_004.json
    docs/AUDIT-DELINEATION-004.md
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import wfdb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SEED = 42
np.random.seed(SEED)

QTDB_PATH = Path(os.environ.get(
    "QTDB_PATH",
    "/home/workspace/nexus/assisted-projects/multi-ecg/database/qtdb",
))


def main():
    t_start = time.time()
    print("=" * 70, flush=True)
    print("AUDIT-DELINEATION-004: QTDB Delineation Density Audit", flush=True)
    print("=" * 70, flush=True)

    hea_files = sorted(Path(QTDB_PATH).glob("sel*.hea"))
    records = [f.stem for f in hea_files]
    print(f"  QTDB: {len(records)} records", flush=True)

    per_record = []
    total_atr = 0
    total_q1c = 0
    total_delineated = 0

    for rid in records:
        path = os.path.join(str(QTDB_PATH), rid)

        # Count R-peaks from .atr (ALL beats)
        n_atr = 0
        atr_path = f"{path}.atr"
        if os.path.exists(atr_path):
            ann = wfdb.rdann(path, extension="atr")
            # Filter to R-peak symbols only
            R_SYMBOLS = {'N', 'L', 'R', 'B', 'A', 'a', 'J', 'S', 'V',
                         'r', 'F', 'e', 'j', 'n', 'E', '/'}
            n_atr = sum(1 for s in ann.symbol if s in R_SYMBOLS)

        # Count delineated beats from .q1c (sparse — only annotated beats)
        n_q1c = 0
        q1c_path = f"{path}.q1c"
        if os.path.exists(q1c_path):
            ann = wfdb.rdann(path, extension="q1c")
            n_q1c = sum(1 for s in ann.symbol if s == 'N')

        coverage = round(n_q1c / n_atr * 100, 2) if n_atr > 0 else 0.0

        total_atr += n_atr
        total_q1c += n_q1c
        total_delineated += n_q1c

        per_record.append({
            "record_id": rid,
            "n_atr_r_peaks": n_atr,
            "n_q1c_delineated": n_q1c,
            "coverage_pct": coverage,
            "gap": n_atr - n_q1c,
        })

    overall_coverage = round(total_delineated / total_atr * 100, 2) if total_atr > 0 else 0.0

    elapsed = time.time() - t_start

    full_results = {
        "n_records": len(records),
        "total_atr_r_peaks": total_atr,
        "total_q1c_delineated": total_delineated,
        "overall_coverage_pct": overall_coverage,
        "per_record": per_record,
        "_metadata": {"elapsed_seconds": round(elapsed, 1), "seed": SEED},
    }

    out_json = "results/audit_delineation_004.json"
    os.makedirs("results", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(full_results, f, indent=2, default=str)
    print(f"\nResults: {out_json}", flush=True)

    # Write report
    lines = [
        "# AUDIT-DELINEATION-004: QTDB Delineation Density Audit",
        "",
        "**Status:** COMPLETE",
        "",
        "## Summary",
        "",
        f"- Total records: {len(records)}",
        f"- Total R-peaks (.atr, filtered): {total_atr}",
        f"- Total delineated beats (.q1c, N symbols): {total_delineated}",
        f"- **Overall coverage: {overall_coverage:.1f}%**",
        "",
        "## Per-Record Coverage",
        "",
        "| Record | ATR R-peaks | Q1C Delineated | Coverage | Gap |",
        "|--------|-------------|----------------|----------|-----|",
    ]

    for rec in per_record:
        lines.append(
            f"| {rec['record_id']} | {rec['n_atr_r_peaks']} "
            f"| {rec['n_q1c_delineated']} | {rec['coverage_pct']:.1f}% "
            f"| {rec['gap']} |"
        )

    # Coverage distribution
    coverages = [r["coverage_pct"] for r in per_record if r["n_atr_r_peaks"] > 0]
    if coverages:
        lines.extend([
            "",
            "## Coverage Distribution",
            "",
            f"- Mean: {np.mean(coverages):.1f}%",
            f"- Median: {np.median(coverages):.1f}%",
            f"- Min: {np.min(coverages):.1f}%",
            f"- Max: {np.max(coverages):.1f}%",
            f"- Std: {np.std(coverages):.1f}%",
            "",
            "### Records with < 50% coverage",
            "",
        ])
        low_cov = [r for r in per_record if r["coverage_pct"] < 50 and r["n_atr_r_peaks"] > 0]
        if low_cov:
            for r in low_cov:
                lines.append(f"- {r['record_id']}: {r['coverage_pct']:.1f}% ({r['n_q1c_delineated']}/{r['n_atr_r_peaks']})")
        else:
            lines.append("- None")

    lines.extend([
        "",
        "## Implications for Delineation Training",
        "",
        "- Only ~{:.0f}% of beats have full P-QRS-T delineation".format(overall_coverage),
        "- Training on sparse annotations requires careful handling",
        "- Consider: (a) train only on annotated beats, (b) use unlabeled beats for self-supervision",
        "",
        f"**Elapsed:** {elapsed:.1f}s",
    ])

    os.makedirs("docs", exist_ok=True)
    with open("docs/AUDIT-DELINEATION-004.md", "w") as f:
        f.write("\n".join(lines))
    print(f"Report: docs/AUDIT-DELINEATION-004.md", flush=True)

    print(f"\nTotal time: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
