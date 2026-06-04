#!/usr/bin/env python3
"""
AUDIT-QTDB-001A: Annotation Verification
Deep inspection of QTDB's 6 worst records to verify annotation correctness.
"""
import sys, os, json
sys.path.insert(0, '/home/workspace/nexus/assisted-projects/multi-ecg')

import numpy as np
import wfdb
from collections import Counter

QTDB_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/database/qtdb"
OUT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/results"

WORST_RECORDS = {
    "high_fp": ["sel40", "sel48", "sel49"],
    "high_fn": ["sele0110", "sele0114", "sele0136"],
}

R_SYMBOLS = {'N', 'L', 'R', 'B', 'A', 'a', 'J', 'S', 'V', 'r', 'F', 'e', 'j', 'n', 'E', '/'}


def check_record(record_id):
    """Full verification of a single QTDB record."""
    path = os.path.join(QTDB_PATH, record_id)
    result = {"record_id": record_id}

    # File existence
    result["files"] = {}
    for ext in ['.hea', '.dat', '.atr', '.man', '.q1c', '.q2c']:
        result["files"][ext] = os.path.exists(path + ext)

    # Signal info
    sig, info = wfdb.rdsamp(path)
    result["n_leads"] = sig.shape[1]
    result["lead_names"] = list(info["sig_name"])
    result["fs"] = int(info["fs"])
    result["n_samples"] = sig.shape[0]
    result["duration_seconds"] = round(sig.shape[0] / info["fs"], 1)
    result["duration_minutes"] = round(sig.shape[0] / info["fs"] / 60, 1)

    # Primary lead
    primary = "MLII" if "MLII" in result["lead_names"] else result["lead_names"][0]
    result["primary_lead"] = primary
    primary_idx = result["lead_names"].index(primary)

    # .atr analysis
    result["atr"] = None
    if result["files"][".atr"]:
        ann = wfdb.rdann(path, "atr")
        symbols = list(ann.symbol)
        samples = np.array(ann.sample)
        c = Counter(symbols)
        result["atr"] = {
            "n_annotations": len(samples),
            "symbol_counts": dict(c),
            "unique_symbols": sorted(set(symbols)),
            "has_r_peak_symbols": bool(set(symbols) & R_SYMBOLS),
            "r_peak_count": sum(1 for s in symbols if s in R_SYMBOLS),
            "non_r_peak_count": sum(1 for s in symbols if s not in R_SYMBOLS),
            "first_20_samples": samples[:20].tolist(),
            "first_20_symbols": symbols[:20],
        }

    # .man analysis
    result["man"] = None
    if result["files"][".man"]:
        ann = wfdb.rdann(path, "man")
        symbols = list(ann.symbol)
        samples = np.array(ann.sample)
        c = Counter(symbols)
        result["man"] = {
            "n_annotations": len(samples),
            "symbol_counts": dict(c),
            "unique_symbols": sorted(set(symbols)),
            "r_peak_count": sum(1 for s in symbols if s in R_SYMBOLS),
        }

    # Current loader behavior (what the loader actually returns)
    # Simulate qtdb_loader.py logic
    r_peaks_from_atr = None
    if result["files"][".atr"]:
        ann = wfdb.rdann(path, "atr")
        r_peaks_from_atr = np.array(ann.sample, dtype=np.int64)  # ALL samples, no filtering
    elif result["files"][".man"]:
        ann = wfdb.rdann(path, "man")
        r_peaks_from_atr = np.array(ann.sample, dtype=np.int64)

    result["loader_behavior"] = {
        "source": ".atr" if result["files"][".atr"] else ".man" if result["files"][".man"] else "none",
        "n_r_peaks_current": len(r_peaks_from_atr) if r_peaks_from_atr is not None else 0,
        "filtering_applied": "NONE (all annotation samples used as R-peaks)" if result["files"][".atr"] else "N/A",
    }

    # Correct behavior (filter to R-peak symbols only)
    if result["files"][".atr"]:
        ann = wfdb.rdann(path, "atr")
        symbols = list(ann.symbol)
        samples = np.array(ann.sample, dtype=np.int64)
        beat_mask = np.array([s in R_SYMBOLS for s in symbols], dtype=bool)
        r_peaks_correct = samples[beat_mask]
        result["correct_behavior"] = {
            "source": ".atr (filtered to R-peak symbols)",
            "n_r_peaks_correct": len(r_peaks_correct),
            "n_dropped": len(samples) - len(r_peaks_correct),
            "dropped_symbols": dict(Counter(s for s, m in zip(symbols, beat_mask) if not m)),
        }
    elif result["files"][".man"]:
        result["correct_behavior"] = {
            "source": ".man (no filtering needed — only N symbols)",
            "n_r_peaks_correct": r_peaks_from_atr.shape[0] if r_peaks_from_atr is not None else 0,
            "n_dropped": 0,
            "dropped_symbols": {},
        }
    else:
        result["correct_behavior"] = {"source": "none", "n_r_peaks_correct": 0}

    # Discrepancy
    current = result["loader_behavior"]["n_r_peaks_current"]
    correct = result["correct_behavior"]["n_r_peaks_correct"]
    result["discrepancy"] = {
        "current_minus_correct": current - correct,
        "percent_inflated": round((current - correct) / correct * 100, 1) if correct > 0 else None,
        "needs_fix": current != correct,
    }

    # Check .q1c vs .atr conflation
    result["q1c_analysis"] = None
    if result["files"][".q1c"]:
        ann_q1c = wfdb.rdann(path, "q1c")
        q1c_symbols = list(ann_q1c.symbol)
        q1c_samples = np.array(ann_q1c.sample)
        c = Counter(q1c_symbols)
        result["q1c_analysis"] = {
            "n_annotations": len(q1c_samples),
            "symbol_counts": dict(c),
            "unique_symbols": sorted(set(q1c_symbols)),
        }

        # Check overlap between .atr and .q1c
        if result["files"][".atr"]:
            ann_atr = wfdb.rdann(path, "atr")
            atr_samples = set(ann_atr.sample)
            q1c_samples_set = set(ann_q1c.sample)
            overlap = atr_samples & q1c_samples_set
            result["q1c_analysis"]["overlap_with_atr"] = len(overlap)
            result["q1c_analysis"]["atr_total"] = len(atr_samples)
            result["q1c_analysis"]["q1c_total"] = len(q1c_samples_set)

    return result


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 70, flush=True)
    print("AUDIT-QTDB-001A: Annotation Verification", flush=True)
    print("=" * 70, flush=True)

    all_results = {}
    all_records = WORST_RECORDS["high_fp"] + WORST_RECORDS["high_fn"]

    for record_id in all_records:
        print(f"\n── {record_id} ──", flush=True)
        result = check_record(record_id)
        all_results[record_id] = result

        # Print summary
        print(f"  Files: {', '.join(k for k, v in result['files'].items() if v)}", flush=True)
        print(f"  Signal: {result['n_leads']} leads, {result['fs']}Hz, "
              f"{result['duration_minutes']:.1f} min ({result['n_samples']} samples)", flush=True)
        print(f"  Primary lead: {result['primary_lead']}", flush=True)

        if result["atr"]:
            print(f"  .atr: {result['atr']['n_annotations']} annotations, "
                  f"symbols={result['atr']['unique_symbols']}", flush=True)
            print(f"    R-peak symbols: {result['atr']['r_peak_count']}, "
                  f"non-R-peak: {result['atr']['non_r_peak_count']}", flush=True)

        if result["man"]:
            print(f"  .man: {result['man']['n_annotations']} annotations, "
                  f"symbols={result['man']['unique_symbols']}", flush=True)

        print(f"  Loader: source={result['loader_behavior']['source']}, "
              f"n_r_peaks={result['loader_behavior']['n_r_peaks_current']}", flush=True)
        print(f"  Correct: source={result['correct_behavior']['source']}, "
              f"n_r_peaks={result['correct_behavior']['n_r_peaks_correct']}", flush=True)

        d = result["discrepancy"]
        if d["needs_fix"]:
            print(f"  *** DISCREPANCY: current={result['loader_behavior']['n_r_peaks_current']}, "
                  f"correct={result['correct_behavior']['n_r_peaks_correct']}, "
                  f"inflated by {d['percent_inflated']:.1f}% ***", flush=True)
            dropped = result['correct_behavior'].get('dropped_symbols', {})
            if dropped:
                print(f"  Dropped symbols: {dropped}", flush=True)
        else:
            print(f"  OK: no discrepancy", flush=True)

        if result["q1c_analysis"]:
            q = result["q1c_analysis"]
            print(f"  .q1c: {q['n_annotations']} annotations, symbols={q['unique_symbols']}", flush=True)
            if "overlap_with_atr" in q:
                print(f"    Overlap with .atr: {q['overlap_with_atr']} samples", flush=True)

    # Decision gate
    print(f"\n{'='*70}", flush=True)
    print("DECISION GATE", flush=True)
    print(f"{'='*70}", flush=True)
    any_needs_fix = any(r["discrepancy"]["needs_fix"] for r in all_results.values())
    if any_needs_fix:
        print("ANNOTATIONS ARE WRONG — .atr includes non-R-peak symbols", flush=True)
        print("Action needed: fix qtdb_loader.py to filter .atr to R-peak symbols only", flush=True)
        for rid, r in all_results.items():
            if r["discrepancy"]["needs_fix"]:
                print(f"  {rid}: inflated by {r['discrepancy']['percent_inflated']:.1f}% "
                      f"({r['loader_behavior']['n_r_peaks_current']} → {r['correct_behavior']['n_r_peaks_correct']})", flush=True)
    else:
        print("ANNOTATIONS VERIFIED CORRECT", flush=True)

    # Save
    json_path = os.path.join(OUT_DIR, "audit_qtdb_001a.json")
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n  Results: {json_path}", flush=True)


if __name__ == "__main__":
    main()
