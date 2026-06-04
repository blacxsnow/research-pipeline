"""AUDIT-DELINEATION-008: Training Integrity & Convergence Validation.

Five-phase audit:

Phase A — Effective sample count (unique beats, windows, duplicates)
Phase B — Learning curves (train_loss, val_loss across epochs)
Phase C — Memorization (train vs val vs test per-landmark)
Phase D — Unified gain validation (cross-model comparison)
Phase E — Dataset contribution (per-dataset window counts)

Usage:
    python scripts/audit_delineation_008.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train_delineation import (
    DEVICE, WINDOW_SIZE, TARGET_SIGMA_MS, TARGET_RADIUS_MS,
    load_ludb_records, load_qtdb_records, build_dataset, patient_split, evaluate,
    LANDMARKS,
)
from src.models.delineation_head import DelineationModel

PROVENANCE = {
    "_provenance": {
        "audit": "AUDIT-DELINEATION-008",
        "description": "Training integrity & convergence validation",
        "author": "opencode",
        "date": "2026-06-02",
        "python": sys.version,
    }
}

RESULT_JSON = "results/audit_delineation_008.json"
PLOT_PNG = "results/audit_delineation_008_learning_curves.png"
CSV_PATH = "results/audit_delineation_008_memorization.csv"

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


# ── Phase A: Effective Sample Count ──────────────────────────────────────────

def phase_a_effective_sample_count():
    """Count unique beats, windows, duplicates for each dataset split."""
    print("\n" + "=" * 70, flush=True)
    print("PHASE A: Effective Sample Count", flush=True)
    print("=" * 70, flush=True)

    results = {}
    for ds_name, (recs, lead) in [
        ("ludb", (load_ludb_records(lead_name="ii"), "ii")),
        ("qtdb", (load_qtdb_records(), "MLII")),
        ("unified", (load_ludb_records(lead_name="ii") + load_qtdb_records(), "ii")),
    ]:
        print(f"\n── {ds_name.upper()} ──", flush=True)
        train, val, test = patient_split(recs, seed=42)

        ds_results = {}
        for split_name, split_recs in [("train", train), ("val", val), ("test", test)]:
            ds = build_dataset(split_recs, WINDOW_SIZE, lead, augment=False, random_offset=False)

            n_records = len(split_recs)
            n_windows = len(ds.windows)

            # Count unique beats (unique R-peak centers)
            centers = []
            n_delineated = 0
            records_with_delineation = set()
            for win in ds.windows:
                rp = win.r_peak_positions[0] if len(win.r_peak_positions) > 0 else -1
                abs_pos = win.start + rp
                centers.append((win.record_id, int(abs_pos)))
                if win.mask.sum() > 1:  # has at least one non-r_peak landmark
                    n_delineated += 1
                records_with_delineation.add(win.record_id)

            unique_centers = len(set(centers))
            n_duplicates = n_windows - unique_centers
            dup_frac = n_duplicates / n_windows if n_windows > 0 else 0.0

            # Count positive/negative windows
            n_positive = sum(1 for win in ds.windows if win.mask.sum() > 1)
            n_negative = n_windows - n_positive

            # Count unique beats per record
            beats_per_record = Counter(c[0] for c in centers)
            unique_beats = sum(beats_per_record.values())

            entry = {
                "records": n_records,
                "records_with_delineation": len(records_with_delineation),
                "unique_window_centers": unique_centers,
                "duplicate_windows": n_duplicates,
                "duplicate_fraction": round(dup_frac, 4),
                "generated_windows": n_windows,
                "positive_windows": n_positive,
                "negative_windows": n_negative,
                "window_per_beat_ratio": round(n_windows / unique_centers, 2) if unique_centers > 0 else 0.0,
                "delineated_beats": n_delineated,
            }
            ds_results[split_name] = entry

            print(
                f"  {split_name:6s}: {n_records:3d} records, "
                f"{unique_centers:4d} unique beats, "
                f"{n_windows:4d} windows "
                f"(pos={n_positive:4d}, neg={n_negative:4d}, "
                f"dup={n_duplicates:3d}, "
                f"dup_frac={dup_frac:.2%})",
                flush=True,
            )

        results[ds_name] = ds_results

    return results


# ── Phase B: Learning Curves ─────────────────────────────────────────────────

def phase_b_learning_curves():
    """Extract training histories from JSON results."""
    print("\n" + "=" * 70, flush=True)
    print("PHASE B: Learning Curves", flush=True)
    print("=" * 70, flush=True)

    histories = {}
    for ds_name, result_file in [
        ("ludb", "results/audit_train_delineation_001.json"),
        ("qtdb", "results/audit_train_delineation_002.json"),
        ("unified", "results/audit_train_delineation_003.json"),
    ]:
        if not os.path.exists(result_file):
            print(f"  {ds_name}: results not found at {result_file}", flush=True)
            histories[ds_name] = {"history": [], "best_epoch": None}
            continue

        with open(result_file) as f:
            data = json.load(f)

        hist = data.get("history", [])
        histories[ds_name] = {
            "history": hist,
            "best_epoch": data.get("best_epoch"),
            "best_val_loss": data.get("best_val_loss"),
            "test_loss": data.get("test_loss"),
        }

        print(f"\n── {ds_name.upper()} (best epoch={data.get('best_epoch')}, "
              f"best_val_loss={data.get('best_val_loss')}) ──", flush=True)
        print(f"  {'Epoch':6s}  {'Train Loss':10s}  {'Val Loss':10s}", flush=True)
        for h in hist:
            marker = " *" if h["epoch"] == data.get("best_epoch") else ""
            print(f"  {h['epoch']:6d}  {h['train_loss']:10.4f}  {h['val_loss']:10.4f}{marker}", flush=True)

        # Statistical analysis: variance in last 5 epochs
        if len(hist) >= 5:
            last_val = [h["val_loss"] for h in hist[-5:]]
            val_std = np.std(last_val)
            val_mean = np.mean(last_val)
            print(f"  Last 5 val_loss: mean={val_mean:.4f} std={val_std:.4f} "
                  f"cv={val_std/val_mean*100:.1f}%", flush=True)
            if val_std < 0.01:
                print(f"  → Plateau detected (std={val_std:.4f} < 0.01)", flush=True)

        # Check: is best epoch really the best?
        if len(hist) >= 2:
            val_losses = [h["val_loss"] for h in hist]
            actual_best_idx = np.argmin(val_losses)
            reported_best = data.get("best_epoch", 0)
            if reported_best != actual_best_idx + 1:
                print(f"  ⚠ Best epoch mismatch: reported={reported_best}, "
                      f"actual minimum at epoch {actual_best_idx + 1}", flush=True)

    return histories


# ── Phase C: Memorization Audit ──────────────────────────────────────────────

def phase_c_memorization():
    """Evaluate model on train/val/test splits and compare per-landmark."""
    print("\n" + "=" * 70, flush=True)
    print("PHASE C: Memorization Audit", flush=True)
    print("=" * 70, flush=True)

    results = {}
    for model_name, ckpt_name, ds_loader, ds_lead in [
        ("ludb", "checkpoints/delineation_ludb_ii.pt",
         lambda: load_ludb_records(lead_name="ii"), "ii"),
        ("qtdb", "checkpoints/delineation_qtdb_MLII.pt",
         lambda: load_qtdb_records(), "MLII"),
        ("unified", "checkpoints/delineation_unified_ii.pt",
         lambda: load_ludb_records(lead_name="ii") + load_qtdb_records(), "ii"),
    ]:
        ckpt_path = Path(ckpt_name)
        if not ckpt_path.exists():
            print(f"\n  {model_name}: checkpoint not found at {ckpt_name}", flush=True)
            results[model_name] = None
            continue

        print(f"\n── {model_name.upper()} ──", flush=True)
        recs = ds_loader()
        train, val, test = patient_split(recs, seed=42)

        model = DelineationModel().to(DEVICE)
        model.load_state_dict(torch.load(str(ckpt_path), weights_only=True))
        model.eval()

        split_results = {}
        for split_name, split_recs in [("train", train), ("val", val), ("test", test)]:
            ds = build_dataset(split_recs, WINDOW_SIZE, ds_lead, augment=False, random_offset=False)
            loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
            _, mae = evaluate(model, loader, DEVICE, fs=250)

            split_results[split_name] = {
                lm: {"mae_ms": v["mae_ms"], "n_peaks": v["n_peaks"]}
                for lm, v in mae.items()
            }

        # Print comparison
        header = f"  {'Landmark':12s}"
        for sp in ["train", "val", "test"]:
            header += f"  {'MAE_'+sp:8s}  {'n_'+sp:5s}"
        print(header, flush=True)

        for lm in LANDMARKS:
            row = f"  {lm:12s}"
            for sp in ["train", "val", "test"]:
                data = split_results[sp].get(lm, {})
                if data.get("n_peaks", 0) > 0:
                    row += f"  {data['mae_ms']:>6.1f}ms  {data['n_peaks']:>5d}"
                else:
                    row += f"  {'N/A':>8s}  {'N/A':>5s}"
            print(row, flush=True)

        # Check for memorization indicators
        mem_flags = []
        for lm in LANDMARKS:
            t = split_results["train"].get(lm, {})
            e = split_results["test"].get(lm, {})
            if t.get("n_peaks", 0) > 0 and e.get("n_peaks", 0) > 0:
                ratio = e["mae_ms"] / max(t["mae_ms"], 0.01)
                if ratio > 3.0 and e["mae_ms"] > 20:
                    mem_flags.append(f"{lm}: train={t['mae_ms']:.1f}ms test={e['mae_ms']:.1f}ms (ratio={ratio:.1f}x)")

        if mem_flags:
            print(f"  ⚠ Potential memorization:", flush=True)
            for flag in mem_flags:
                print(f"    {flag}", flush=True)
        else:
            print(f"  ✓ No memorization indicators detected", flush=True)

        results[model_name] = split_results

    return results


# ── Phase D: Unified Gain Validation ─────────────────────────────────────────

def phase_d_unified_gain_validation():
    """Cross-model comparison using saved AUDIT-006 results and training results."""
    print("\n" + "=" * 70, flush=True)
    print("PHASE D: Unified Gain Validation", flush=True)
    print("=" * 70, flush=True)

    # Try to load AUDIT-006 results
    if os.path.exists("results/audit_delineation_006.json"):
        with open("results/audit_delineation_006.json") as f:
            audit_006 = json.load(f)
    else:
        audit_006 = None

    # Load individual training results for best-test comparison
    training_results = {}
    for ds_name, result_file in [
        ("ludb", "results/audit_train_delineation_001.json"),
        ("qtdb", "results/audit_train_delineation_002.json"),
        ("unified", "results/audit_train_delineation_003.json"),
    ]:
        if os.path.exists(result_file):
            with open(result_file) as f:
                training_results[ds_name] = json.load(f)

    # Build table
    print(f"\n  {'Landmark':12s}  {'LUDB':>10s}  {'QTDB':>10s}  {'Unified':>10s}  {'ΔvsBest':>10s}", flush=True)

    unified = training_results.get("unified", {})
    ludb = training_results.get("ludb", {})
    qtdb = training_results.get("qtdb", {})

    gains = {}
    for lm in LANDMARKS:
        u_mae = unified.get("test_mae", {}).get(lm, {}).get("mae_ms")
        l_mae = ludb.get("test_mae", {}).get(lm, {}).get("mae_ms")
        q_mae = qtdb.get("test_mae", {}).get(lm, {}).get("mae_ms")

        if u_mae is None:
            continue

        # Determine best single model for this landmark
        candidates = []
        if l_mae is not None:
            candidates.append(("LUDB", l_mae))
        if q_mae is not None:
            candidates.append(("QTDB", q_mae))

        if not candidates:
            continue

        best_name, best_mae = min(candidates, key=lambda x: x[1])
        delta = u_mae - best_mae
        delta_pct = delta / max(best_mae, 0.01) * 100

        gains[lm] = {
            "unified_mae_ms": round(u_mae, 2),
            "ludb_mae_ms": round(l_mae, 2) if l_mae else None,
            "qtdb_mae_ms": round(q_mae, 2) if q_mae else None,
            "best_single_name": best_name,
            "best_single_mae_ms": round(best_mae, 2),
            "delta_vs_best_ms": round(delta, 2),
            "delta_vs_best_pct": round(delta_pct, 1),
        }

        l_str = f"{l_mae:.1f}ms" if l_mae else "N/A"
        q_str = f"{q_mae:.1f}ms" if q_mae else "N/A"
        delta_str = f"{delta_pct:+.1f}%" if abs(delta_pct) < 500 else f"{delta:+.1f}ms"
        print(f"  {lm:12s}  {l_str:>10s}  {q_str:>10s}  {u_mae:>6.1f}ms  {delta_str:>10s}", flush=True)

    # Count improvements
    n_improved = sum(1 for v in gains.values() if v["delta_vs_best_ms"] < -0.5)
    n_degraded = sum(1 for v in gains.values() if v["delta_vs_best_ms"] > 0.5)
    n_neutral = sum(1 for v in gains.values() if abs(v["delta_vs_best_ms"]) <= 0.5)
    print(f"  ─────────────────────────────────────────────", flush=True)
    print(f"  Improved: {n_improved}, Degraded: {n_degraded}, Neutral: {n_neutral}", flush=True)

    return gains


# ── Phase E: Dataset Contribution ────────────────────────────────────────────

def phase_e_dataset_contribution():
    """Count per-dataset contribution to unified training."""
    print("\n" + "=" * 70, flush=True)
    print("PHASE E: Dataset Contribution Audit", flush=True)
    print("=" * 70, flush=True)

    ludb_recs = load_ludb_records(lead_name="ii")
    qtdb_recs = load_qtdb_records()

    train_l, val_l, test_l = patient_split(ludb_recs, seed=42)
    train_q, val_q, test_q = patient_split(qtdb_recs, seed=42)

    # Build per-dataset windows
    ludb_ds = build_dataset(train_l + val_l + test_l, WINDOW_SIZE, "ii", augment=False, random_offset=False)
    qtdb_ds = build_dataset(train_q + val_q + test_q, WINDOW_SIZE, "MLII", augment=False, random_offset=False)
    unified_ds = build_dataset(
        ludb_recs + qtdb_recs, WINDOW_SIZE, "ii", augment=False, random_offset=False
    )

    # Count windows with delineation per dataset
    ludb_delineated = sum(1 for w in ludb_ds.windows if w.mask.sum() > 1)
    qtdb_delineated = sum(1 for w in qtdb_ds.windows if w.mask.sum() > 1)

    # Count unique beats
    ludb_beats = set()
    for w in ludb_ds.windows:
        rp = w.r_peak_positions[0] if len(w.r_peak_positions) > 0 else -1
        ludb_beats.add((w.record_id, w.start + rp))

    qtdb_beats = set()
    for w in qtdb_ds.windows:
        rp = w.r_peak_positions[0] if len(w.r_peak_positions) > 0 else -1
        qtdb_beats.add((w.record_id, w.start + rp))

    dashes = "─" * 40
    print(f"\n  {'Metric':40s}  {'LUDB':>8s}  {'QTDB':>8s}  {'Unified':>8s}", flush=True)
    print(f"  {dashes}  {'─'*8}  {'─'*8}  {'─'*8}", flush=True)
    print(f"  {'Records':40s}  {len(ludb_recs):>8d}  {len(qtdb_recs):>8d}  {len(ludb_recs)+len(qtdb_recs):>8d}", flush=True)
    print(f"  {'Total windows':40s}  {len(ludb_ds):>8d}  {len(qtdb_ds):>8d}  {len(unified_ds):>8d}", flush=True)
    print(f"  {'Windows with delineation':40s}  {ludb_delineated:>8d}  {qtdb_delineated:>8d}  {ludb_delineated+qtdb_delineated:>8d}", flush=True)
    print(f"  {'Unique beats':40s}  {len(ludb_beats):>8d}  {len(qtdb_beats):>8d}  {len(ludb_beats.union(qtdb_beats)):>8d}", flush=True)

    total_windows = len(unified_ds)
    ludb_frac = len(ludb_ds) / total_windows * 100 if total_windows else 0
    qtdb_frac = len(qtdb_ds) / total_windows * 100 if total_windows else 0
    print(f"  {'Window fraction':40s}  {ludb_frac:>7.1f}%  {qtdb_frac:>7.1f}%  {'100.0%':>8s}", flush=True)

    total_delineated = ludb_delineated + qtdb_delineated
    print(f"  {'Delineated fraction':40s}  {ludb_delineated/max(total_delineated,1)*100:>7.1f}%  {qtdb_delineated/max(total_delineated,1)*100:>7.1f}%  {'100.0%':>8s}", flush=True)

    return {
        "ludb": {"records": len(ludb_recs), "windows": len(ludb_ds), "windows_with_delineation": ludb_delineated, "unique_beats": len(ludb_beats)},
        "qtdb": {"records": len(qtdb_recs), "windows": len(qtdb_ds), "windows_with_delineation": qtdb_delineated, "unique_beats": len(qtdb_beats)},
        "unified": {"records": len(ludb_recs) + len(qtdb_recs), "windows": len(unified_ds), "windows_with_delineation": ludb_delineated + qtdb_delineated, "unique_beats": len(ludb_beats.union(qtdb_beats))},
        "ludb_window_fraction": round(ludb_frac, 1),
        "qtdb_window_fraction": round(qtdb_frac, 1),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    t_start = time.time()
    print("=" * 70, flush=True)
    print("AUDIT-DELINEATION-008: Training Integrity & Convergence Validation", flush=True)
    print("=" * 70, flush=True)

    # Phase A
    sample_counts = phase_a_effective_sample_count()

    # Phase B
    learning_curves_data = phase_b_learning_curves()

    # Phase C
    memorization = phase_c_memorization()

    # Phase D
    gains = phase_d_unified_gain_validation()

    # Phase E
    contribution = phase_e_dataset_contribution()

    # ── Generate learning curve plot ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, (ds_name, ax) in enumerate(zip(["ludb", "qtdb", "unified"], axes)):
        hc = learning_curves_data.get(ds_name, {})
        hist = hc.get("history", [])
        if hist:
            epochs = [h["epoch"] for h in hist]
            train_losses = [h["train_loss"] for h in hist]
            val_losses = [h["val_loss"] for h in hist]
            best_ep = hc.get("best_epoch", epochs[-1] if epochs else 0)

            ax.plot(epochs, train_losses, "b-", label="train_loss", linewidth=1.5)
            ax.plot(epochs, val_losses, "r-", label="val_loss", linewidth=1.5)
            ax.axvline(best_ep, color="gray", linestyle=":", alpha=0.7, label=f"best (ep {best_ep})")
            ax.set_xlabel("Epoch", fontsize=10)
            ax.set_ylabel("Loss", fontsize=10)
            ax.set_title(f"{ds_name.upper()}", fontsize=12)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)

    plt.suptitle("AUDIT-DELINEATION-008: Learning Curves", fontsize=14)
    plt.tight_layout()
    fig.savefig(PLOT_PNG, dpi=150)
    print(f"\nPlot: {PLOT_PNG}", flush=True)
    plt.close(fig)

    # ── Generate memorization CSV ──
    with open(CSV_PATH, "w") as f:
        f.write("model,landmark,split,mae_ms,n_peaks\n")
        for model_name, model_data in memorization.items():
            if model_data is None:
                continue
            for split_name, split_data in model_data.items():
                for lm, lm_data in split_data.items():
                    f.write(f"{model_name},{lm},{split_name},{lm_data['mae_ms']},{lm_data['n_peaks']}\n")
    print(f"CSV: {CSV_PATH}", flush=True)

    # ── Consolidate ──
    elapsed = time.time() - t_start
    result = {
        "phase_a_effective_sample_count": sample_counts,
        "phase_b_learning_curves": learning_curves_data,
        "phase_c_memorization": {
            k: v for k, v in memorization.items()
        },
        "phase_d_unified_gain_validation": gains,
        "phase_e_dataset_contribution": contribution,
        "elapsed_seconds": round(elapsed, 1),
        **PROVENANCE,
    }

    with open(RESULT_JSON, "w") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"\nJSON: {RESULT_JSON}", flush=True)
    print(f"\nTotal time: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
