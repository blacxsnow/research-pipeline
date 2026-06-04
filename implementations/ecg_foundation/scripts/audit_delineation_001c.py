#!/usr/bin/env python3
"""AUDIT-DELINEATION-001C: Inter-Expert Agreement Audit

Quantifies E1 vs E2 disagreement for QTDB delineation.

Metrics per landmark:
    Mean difference, Median difference, Std deviation, P95 deviation
    ICC (intraclass correlation)
    Agreement within: 4ms, 8ms, 20ms, 40ms

Outputs:
    results/audit_delineation_001c.json
    results/audit_delineation_001c/agreement_<landmark>.png
    results/audit_delineation_001c/inter_expert_pairs.parquet
    docs/AUDIT-DELINEATION-001C.md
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

AGREEMENT_THRESHOLDS_MS = [4, 8, 20, 40]


def compute_icc(x: np.ndarray, y: np.ndarray) -> float:
    """Compute ICC(3,1) — two-way random, single measures."""
    n = len(x)
    if n < 3:
        return 0.0

    mean_x = np.mean(x)
    mean_y = np.mean(y)
    mean_all = (mean_x + mean_y) / 2

    ss_total = np.sum((x - mean_all) ** 2) + np.sum((y - mean_all) ** 2)
    ss_between = n * ((mean_x - mean_all) ** 2 + (mean_y - mean_all) ** 2)
    ss_error = ss_total - ss_between

    ms_between = ss_between / (n - 1) if n > 1 else 0
    ms_error = ss_error / (2 * (n - 1)) if n > 1 else 0

    if ms_between + ms_error == 0:
        return 1.0

    icc = (ms_between - ms_error) / (ms_between + ms_error)
    return float(icc)


def align_beats(e1_del, e2_del, fs: int) -> dict[str, dict]:
    """Align E1 and E2 beats by nearest R-peak match.

    Returns dict of landmark -> {e1_samples, e2_samples, diffs_ms}.
    """
    e1_r = e1_del.r_peak
    e2_r = e2_del.r_peak

    if len(e1_r) == 0 or len(e2_r) == 0:
        return {}

    # Match E2 peaks to nearest E1 peak (greedy 1:1 matching)
    e1_used = set()
    matches = []  # (e1_idx, e2_idx)

    for e2_idx in range(len(e2_r)):
        dists = np.abs(e1_r - e2_r[e2_idx])
        sorted_idx = np.argsort(dists)
        for e1_idx in sorted_idx:
            if e1_idx not in e1_used:
                matches.append((e1_idx, e2_idx))
                e1_used.add(e1_idx)
                break

    if not matches:
        return {}

    results = {}
    for lm in LANDMARKS:
        e1_arr = getattr(e1_del, lm)
        e2_arr = getattr(e2_del, lm)

        e1_vals = []
        e2_vals = []

        for e1_idx, e2_idx in matches:
            v1 = int(e1_arr[e1_idx]) if e1_arr[e1_idx] >= 0 else None
            v2 = int(e2_arr[e2_idx]) if e2_arr[e2_idx] >= 0 else None
            if v1 is not None and v2 is not None:
                e1_vals.append(v1)
                e2_vals.append(v2)

        if not e1_vals:
            continue

        e1_np = np.array(e1_vals, dtype=np.float64)
        e2_np = np.array(e2_vals, dtype=np.float64)
        diffs = e2_np - e1_np
        diffs_ms = diffs / fs * 1000.0

        icc = compute_icc(e1_np, e2_np)

        agreement = {}
        for thresh in AGREEMENT_THRESHOLDS_MS:
            n_within = int(np.sum(np.abs(diffs_ms) <= thresh))
            agreement[f"within_{thresh}ms"] = {
                "count": n_within,
                "total": len(diffs_ms),
                "pct": round(n_within / len(diffs_ms) * 100, 2) if len(diffs_ms) > 0 else 0.0,
            }

        results[lm] = {
            "n_pairs": len(diffs_ms),
            "mean_diff_ms": round(float(np.mean(diffs_ms)), 3),
            "median_diff_ms": round(float(np.median(diffs_ms)), 3),
            "std_diff_ms": round(float(np.std(diffs_ms)), 3),
            "p95_diff_ms": round(float(np.percentile(np.abs(diffs_ms), 95)), 3),
            "max_diff_ms": round(float(np.max(np.abs(diffs_ms))), 3),
            "icc": round(icc, 4),
            "agreement": agreement,
        }

    return results


def plot_bland_altman(e1_vals: np.ndarray, e2_vals: np.ndarray, lm: str, fs: int,
                      out_dir: str):
    """Generate Bland-Altman plot for a landmark."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    mean_vals = (e1_vals + e2_vals) / 2.0
    diff_vals = (e2_vals - e1_vals) / fs * 1000.0

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(mean_vals / fs * 1000.0, diff_vals, alpha=0.3, s=8, c="steelblue")

    mean_diff = np.mean(diff_vals)
    std_diff = np.std(diff_vals)
    ax.axhline(mean_diff, color="red", linestyle="--", label=f"Mean: {mean_diff:.2f}ms")
    ax.axhline(mean_diff + 1.96 * std_diff, color="gray", linestyle=":",
               label=f"±1.96 SD")
    ax.axhline(mean_diff - 1.96 * std_diff, color="gray", linestyle=":")
    ax.axhline(0, color="black", linewidth=0.5)

    ax.set_xlabel(f"Mean of E1 and E2 (ms)")
    ax.set_ylabel(f"Difference E2 - E1 (ms)")
    ax.set_title(f"Bland-Altman: {lm} (n={len(e1_vals)})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"agreement_{lm}.png"), dpi=120)
    plt.close(fig)


def main():
    t_start = time.time()
    print("=" * 70, flush=True)
    print("AUDIT-DELINEATION-001C: Inter-Expert Agreement Audit", flush=True)
    print("=" * 70, flush=True)

    from src.data.datasets.qtdb_loader import list_records, load_record

    records = list_records()
    print(f"  QTDB: {len(records)} records", flush=True)

    # Collect all pairs across records
    all_pairs = {lm: {"e1": [], "e2": []} for lm in LANDMARKS}
    per_record_results = []

    n_loaded = 0
    n_with_expert2 = 0
    for rid in records:
        rec1 = load_record(rid, expert=1)
        rec2 = load_record(rid, expert=2)

        n_loaded += 1

        if rec1.delineation is None or rec2.delineation is None:
            per_record_results.append({"record_id": rid, "status": "missing_delineation"})
            continue

        del1 = rec1.delineation
        del2 = rec2.delineation
        if isinstance(del1, dict):
            del1 = list(del1.values())[0]
        if isinstance(del2, dict):
            del2 = list(del2.values())[0]

        if len(del1.r_peak) == 0 or len(del2.r_peak) == 0:
            per_record_results.append({"record_id": rid, "status": "empty_delineation"})
            continue

        n_with_expert2 += 1
        fs = rec1.metadata.source_fs

        landmark_results = align_beats(del1, del2, fs)
        for lm in LANDMARKS:
            if lm in landmark_results and landmark_results[lm]["n_pairs"] > 0:
                # Use the same matching from align_beats (E2→E1 direction)
                e1_arr = getattr(del1, lm)
                e2_arr = getattr(del2, lm)
                e1_r = del1.r_peak
                e2_r = del2.r_peak

                # Reproduce the same matching as align_beats: E2→E1
                e1_used = set()
                for e2_idx in range(len(e2_r)):
                    dists = np.abs(e1_r - e2_r[e2_idx])
                    sorted_idx = np.argsort(dists)
                    for e1_idx in sorted_idx:
                        if e1_idx not in e1_used:
                            v1 = int(e1_arr[e1_idx])
                            v2 = int(e2_arr[e2_idx])
                            if v1 >= 0 and v2 >= 0:
                                all_pairs[lm]["e1"].append(v1)
                                all_pairs[lm]["e2"].append(v2)
                            e1_used.add(e1_idx)
                            break

        n_beats = len(del1.r_peak)
        per_record_results.append({
            "record_id": rid,
            "status": "ok",
            "n_beats_e1": n_beats,
            "n_beats_e2": len(del2.r_peak),
            "landmarks": {lm: landmark_results.get(lm, {}).get("n_pairs", 0) for lm in LANDMARKS},
        })

        if n_loaded % 20 == 0:
            print(f"  Loaded {n_loaded}/{len(records)}...", flush=True)

    # Aggregate across all records
    print("\n  Computing aggregate metrics...", flush=True)
    aggregate = {}
    out_dir = "results/audit_delineation_001c"
    os.makedirs(out_dir, exist_ok=True)

    for lm in LANDMARKS:
        e1 = np.array(all_pairs[lm]["e1"], dtype=np.float64)
        e2 = np.array(all_pairs[lm]["e2"], dtype=np.float64)

        if len(e1) == 0:
            aggregate[lm] = {"n_pairs": 0}
            continue

        fs = 250  # QTDB default
        diffs = e2 - e1
        diffs_ms = diffs / fs * 1000.0

        icc = compute_icc(e1, e2)

        agreement = {}
        for thresh in AGREEMENT_THRESHOLDS_MS:
            n_within = int(np.sum(np.abs(diffs_ms) <= thresh))
            agreement[f"within_{thresh}ms"] = {
                "count": n_within,
                "total": len(diffs_ms),
                "pct": round(n_within / len(diffs_ms) * 100, 2),
            }

        aggregate[lm] = {
            "n_pairs": len(diffs_ms),
            "mean_diff_ms": round(float(np.mean(diffs_ms)), 3),
            "median_diff_ms": round(float(np.median(diffs_ms)), 3),
            "std_diff_ms": round(float(np.std(diffs_ms)), 3),
            "p95_diff_ms": round(float(np.percentile(np.abs(diffs_ms), 95)), 3),
            "max_diff_ms": round(float(np.max(np.abs(diffs_ms))), 3),
            "icc": round(icc, 4),
            "agreement": agreement,
        }

        # Bland-Altman plot
        plot_bland_altman(e1, e2, lm, fs, out_dir)

    # Save parquet
    try:
        import pandas as rows_list
        rows = []
        for lm in LANDMARKS:
            e1 = np.array(all_pairs[lm]["e1"], dtype=np.float64)
            e2 = np.array(all_pairs[lm]["e2"], dtype=np.float64)
            if len(e1) == 0:
                continue
            for i in range(len(e1)):
                rows.append({
                    "landmark": lm,
                    "e1_sample": int(e1[i]),
                    "e2_sample": int(e2[i]),
                    "diff_samples": int(e2[i] - e1[i]),
                    "diff_ms": round(float((e2[i] - e1[i]) / 250 * 1000), 3),
                })
        df = rows_list.DataFrame(rows)
        df.to_parquet(os.path.join(out_dir, "inter_expert_pairs.parquet"), index=False)
        print(f"  Saved parquet: {out_dir}/inter_expert_pairs.parquet", flush=True)
    except Exception as e:
        print(f"  Parquet save failed: {e}", flush=True)

    elapsed = time.time() - t_start

    full_results = {
        "aggregate": aggregate,
        "per_record": per_record_results,
        "n_loaded": n_loaded,
        "n_with_expert2": n_with_expert2,
        "_metadata": {"elapsed_seconds": round(elapsed, 1), "seed": SEED, "fs": 250},
    }

    out_json = "results/audit_delineation_001c.json"
    os.makedirs("results", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(full_results, f, indent=2, default=str)
    print(f"\nResults: {out_json}", flush=True)

    # Write report
    lines = [
        "# AUDIT-DELINEATION-001C: Inter-Expert Agreement Audit",
        "",
        "**Status:** COMPLETE",
        "",
        f"## Summary",
        "",
        f"- Records loaded: {n_loaded}",
        f"- Records with Expert 2: {n_with_expert2}",
        "",
        "## Aggregate Agreement (All Records)",
        "",
        "| Landmark | N Pairs | Mean Δ (ms) | Median Δ (ms) | Std (ms) | P95 (ms) | ICC | ≤4ms | ≤8ms | ≤20ms | ≤40ms |",
        "|----------|---------|-------------|---------------|----------|----------|-----|------|------|-------|-------|",
    ]

    for lm in LANDMARKS:
        a = aggregate.get(lm, {})
        if a.get("n_pairs", 0) == 0:
            lines.append(f"| {lm} | 0 | - | - | - | - | - | - | - | - | - |")
            continue
        agr = a.get("agreement", {})
        lines.append(
            f"| {lm} | {a['n_pairs']} | {a['mean_diff_ms']:.2f} | {a['median_diff_ms']:.2f} "
            f"| {a['std_diff_ms']:.2f} | {a['p95_diff_ms']:.2f} | {a['icc']:.3f} "
            f"| {agr.get('within_4ms', {}).get('pct', 0):.1f}% "
            f"| {agr.get('within_8ms', {}).get('pct', 0):.1f}% "
            f"| {agr.get('within_20ms', {}).get('pct', 0):.1f}% "
            f"| {agr.get('within_40ms', {}).get('pct', 0):.1f}% |"
        )

    lines.extend([
        "",
        "## Decision Criteria",
        "",
        "- **Strong agreement** (ICC > 0.9, >90% within 20ms): Use AVG of E1/E2",
        "- **Moderate agreement** (ICC 0.7-0.9): AVG + document disagreement",
        "- **Weak agreement** (ICC < 0.7): Train E1/E2 separately",
        "",
        "## Bland-Altman Plots",
        "",
        f"Saved to: `results/audit_delineation_001c/agreement_<landmark>.png`",
        "",
        f"**Elapsed:** {elapsed:.1f}s",
    ])

    os.makedirs("docs", exist_ok=True)
    with open("docs/AUDIT-DELINEATION-001C.md", "w") as f:
        f.write("\n".join(lines))
    print(f"Report: docs/AUDIT-DELINEATION-001C.md", flush=True)

    print(f"\nTotal time: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
