"""AUDIT-ISP-001: ISP Dataset Inventory.

Complete inventory of the ISP ECG Delineation Dataset.
"""
from __future__ import annotations

import ast  # noqa: S301 — safe eval of literal tuple lists
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import wfdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BASE = Path("database/isp_delineation_dataset")
TRAIN_CSV = BASE / "train_isp_delineation_data.csv"
TEST_CSV = BASE / "test_isp_delineation_data.csv"
TRAIN_DATA = BASE / "train_data"
TEST_DATA = BASE / "test_data"

PROVENANCE = {
    "_provenance": {
        "audit": "AUDIT-ISP-001",
        "description": "Dataset Inventory — ISP ECG Delineation Dataset",
        "author": "opencode",
        "date": "2026-06-02",
    }
}


def load_csv(path):
    """Load CSV and parse target annotations."""
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["target"] = ast.literal_eval(row["target"])
            row["file_name"] = int(row["file_name"])
            row["age"] = int(row["age"])
            row["sex"] = int(row["sex"])
            rows.append(row)
    return rows


def parse_wfdb_header(hea_path):
    """Parse .hea file for metadata."""
    with open(hea_path) as f:
        lines = f.readlines()
    header = lines[0].strip().split()
    rec_name = header[0]
    n_leads = int(header[1])
    fs = int(header[2])
    n_samples = int(header[3])
    return {"rec_name": rec_name, "n_leads": n_leads, "fs": fs, "n_samples": n_samples}


def main():
    t0 = time.time()
    print("AUDIT-ISP-001: ISP Dataset Inventory", flush=True)
    print("=" * 60, flush=True)

    # Load CSV annotations
    train_rows = load_csv(TRAIN_CSV)
    test_rows = load_csv(TEST_CSV)
    all_rows = train_rows + test_rows

    print(f"\n  CSV records: {len(train_rows)} train + {len(test_rows)} test = {len(all_rows)} total", flush=True)

    # Verify all header files exist
    train_hea = list(TRAIN_DATA.glob("*.hea"))
    test_hea = list(TEST_DATA.glob("*.hea"))
    hea_ids = set(int(f.stem) for f in train_hea + test_hea)
    csv_ids = set(r["file_name"] for r in all_rows)
    missing_hea = csv_ids - hea_ids
    missing_csv = hea_ids - csv_ids
    if missing_hea:
        print(f"  WARNING: CSV records without .hea: {sorted(missing_hea)}", flush=True)
    if missing_csv:
        print(f"  WARNING: .hea files without CSV: {sorted(missing_csv)}", flush=True)

    total_hea = len(train_hea) + len(test_hea)
    print(f"  WFDB records (.hea files): {len(train_hea)} train + {len(test_hea)} test = {total_hea} total", flush=True)

    # Sampling rate analysis
    fs_vals = set()
    n_samples_vals = set()
    n_leads_vals = set()
    leads_set = set()
    durations = []
    for hea_path in sorted(train_hea) + sorted(test_hea):
        hdr = parse_wfdb_header(hea_path)
        fs_vals.add(hdr["fs"])
        n_samples_vals.add(hdr["n_samples"])
        n_leads_vals.add(hdr["n_leads"])
        durations.append(hdr["n_samples"] / hdr["fs"])

    print(f"\n  Sampling rate(s): {fs_vals} Hz", flush=True)
    print(f"  Sample count(s): {n_samples_vals}", flush=True)
    print(f"  Lead count(s): {n_leads_vals}", flush=True)
    print(f"  Duration: {min(durations):.1f}–{max(durations):.1f}s (mean {np.mean(durations):.1f}s)", flush=True)

    # Lead names
    if n_leads_vals == {12}:
        print(f"  Leads: i, ii, iii, avr, avl, avf, v1, v2, v3, v4, v5, v6", flush=True)

    # Annotation / Wave type analysis
    wave_types_seen = set()
    wave_type_counts = Counter()
    total_annotations = 0
    records_with_types = defaultdict(set)
    n_beats_per_record = []
    n_annotations_per_record = []

    for r in all_rows:
        targets = r["target"]
        total_annotations += len(targets)
        n_annotations_per_record.append(len(targets))
        types_in = set()
        for wt, onset, offset in targets:
            wave_types_seen.add(wt)
            wave_type_counts[wt] += 1
            types_in.add(wt)
            records_with_types[wt].add(r["file_name"])
        n_beats = len(set(t[0] for t in targets))  # approximate beats by unique wave cycles
        n_beats_per_record.append(len(targets) // 3 if len(types_in) == 3 else len(targets))

    print(f"\n── Annotation Analysis ──", flush=True)
    print(f"  Total annotations: {total_annotations}", flush=True)
    print(f"  Wave types found: {sorted(wave_types_seen)}", flush=True)
    for wt in sorted(wave_types_seen):
        n_recs = len(records_with_types[wt])
        print(f"    Type {wt}: {wave_type_counts[wt]:>5} annotations across {n_recs:>3} records", flush=True)

    # Determine annotation pattern per record
    pattern_counter = Counter()
    for r in all_rows:
        types_seq = tuple(t[0] for t in r["target"])
        pattern_counter[types_seq] += 1

    print(f"\n  Unique annotation patterns: {len(pattern_counter)}", flush=True)
    for pattern, count in pattern_counter.most_common(5):
        # Truncate display if needed
        if len(pattern) > 30:
            pat_str = f"{pattern[:10]}...({len(pattern)} total)"
        else:
            pat_str = str(pattern)
        print(f"    {pat_str:50s} {count:>3} records", flush=True)

    # Single wave type records
    single_type = defaultdict(int)
    for r in all_rows:
        types = set(t[0] for t in r["target"])
        if len(types) == 1:
            single_type[list(types)[0]] += 1
    print(f"\n  Records with single wave type: {sum(single_type.values())}", flush=True)
    for wt, cnt in sorted(single_type.items()):
        print(f"    Type {wt}: {cnt} records", flush=True)

    # Patient demographics
    ages = [r["age"] for r in all_rows]
    sexes = Counter(r["sex"] for r in all_rows)
    print(f"\n── Demographics ──", flush=True)
    print(f"  Age range: {min(ages)}–{max(ages)} (mean {np.mean(ages):.1f})", flush=True)
    print(f"  Sex: 0={sexes[0]}, 1={sexes[1]} (0=female, 1=male?)", flush=True)

    # Estimate annotation density
    total_signal_len = 0
    for hea_path in sorted(train_hea) + sorted(test_hea):
        hdr = parse_wfdb_header(hea_path)
        total_signal_len += hdr["n_samples"]
    density = total_annotations / total_signal_len * 100  # per 100 samples
    print(f"\n  Annotation density: {density:.2f} annotations per 100 samples", flush=True)
    print(f"  Annotation per record: {np.mean(n_annotations_per_record):.1f} avg ({min(n_annotations_per_record)}–{max(n_annotations_per_record)})", flush=True)

    # Build output
    results = {
        "n_records": {
            "train": len(train_rows),
            "test": len(test_rows),
            "total": len(all_rows),
        },
        "wfdb_files": {
            "train": len(train_hea),
            "test": len(test_hea),
            "total": total_hea,
        },
        "sampling_rate_hz": list(fs_vals),
        "lead_count": list(n_leads_vals),
        "lead_names": ["i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6"],
        "duration_s": {"min": round(min(durations), 1), "max": round(max(durations), 1), "mean": round(float(np.mean(durations)), 1)},
        "total_annotations": total_annotations,
        "wave_types": {str(wt): {"count": wave_type_counts[wt], "records": len(records_with_types[wt])} for wt in sorted(wave_types_seen)},
        "single_wave_type_records": {str(wt): cnt for wt, cnt in sorted(single_type.items())},
        "demographics": {
            "age_min": int(min(ages)),
            "age_max": int(max(ages)),
            "age_mean": round(float(np.mean(ages)), 1),
            "sex_counts": {"female": sexes[0], "male": sexes[1]},
        },
        "annotation_density_pct": round(float(density), 2),
        "annotations_per_record": {
            "mean": round(float(np.mean(n_annotations_per_record)), 1),
            "min": int(min(n_annotations_per_record)),
            "max": int(max(n_annotations_per_record)),
        },
        **PROVENANCE,
    }

    out_path = "results/audit_isp_001.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  Results written to {out_path}", flush=True)
    print(f"  Total time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
