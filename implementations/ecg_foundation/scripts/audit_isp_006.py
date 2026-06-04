"""AUDIT-ISP-006: 3×3 Delineation Transfer Matrix (LUDB, QTDB, ISP).

Evaluates each model on all three datasets.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train_delineation import (
    DEVICE, WINDOW_SIZE,
    load_ludb_records, load_qtdb_records, load_isp_records,
    build_dataset, patient_split, evaluate,
)
from src.models.delineation_head import DelineationModel
from src.training.delineation_dataset import LANDMARKS

PROVENANCE = {
    "_provenance": {
        "audit": "AUDIT-ISP-006",
        "description": "3×3 Delineation Transfer Matrix",
        "author": "opencode",
        "date": "2026-06-02",
    }
}

# Model definitions: (label, checkpoint_path, hidden_dim, n_blocks)
MODELS = [
    ("LUDB", "checkpoints/delineation_ludb_ii_baseline.pt", 32, 4),
    ("QTDB", "checkpoints/delineation_qtdb_MLII_baseline.pt", 32, 4),
    ("ISP",  "checkpoints/delineation_isp_ii_hd32_nb4_isp_only.pt", 32, 4),
]

# Key landmarks for the transfer matrix
KEY_LMS = ["qrs_onset", "r_peak", "qrs_offset", "t_peak"]


def load_test_set(dataset_name: str):
    """Load the TEST portion of a dataset (via patient_split)."""
    if dataset_name == "ludb":
        recs = load_ludb_records(lead_name="ii")
    elif dataset_name == "qtdb":
        recs = load_qtdb_records()
    elif dataset_name == "isp":
        recs = load_isp_records()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    _, _, test_recs = patient_split(recs, seed=42)
    ds = build_dataset(test_recs, WINDOW_SIZE, "ii", augment=False, random_offset=False)
    return DataLoader(ds, batch_size=32, shuffle=False, num_workers=0), test_recs


def main():
    t0 = time.time()
    print("AUDIT-ISP-006: 3×3 Delineation Transfer Matrix", flush=True)
    print("=" * 60, flush=True)

    matrix = {}

    for dataset_name in ["ludb", "qtdb", "isp"]:
        test_loader, test_recs = load_test_set(dataset_name)
        n_test = len(test_recs)
        print(f"\n── Test set: {dataset_name.upper()} ({n_test} records, {len(test_loader.dataset)} windows) ──", flush=True)

        for model_label, ckpt, hd, nb in MODELS:
            if not Path(ckpt).exists():
                print(f"  [SKIP] {model_label}: checkpoint not found", flush=True)
                matrix[(model_label, dataset_name)] = None
                continue

            model = DelineationModel(hidden_dim=hd, n_blocks=nb).to(DEVICE)
            model.load_state_dict(torch.load(ckpt, weights_only=True))
            model.eval()

            test_loss, test_mae = evaluate(model, test_loader, DEVICE)

            key_results = {}
            for lm in KEY_LMS:
                v = test_mae.get(lm, {})
                key_results[lm] = {
                    "mae_ms": round(v.get("mae_ms", 0), 2),
                    "n": v.get("n_peaks", 0),
                }

            avg_mae = np.mean([
                test_mae[lm]["mae_ms"]
                for lm in LANDMARKS
                if test_mae.get(lm, {}).get("n_peaks", 0) > 0
            ])

            print(f"  {model_label:6s}: loss={test_loss:.4f}  avg_mae={avg_mae:.2f}ms  "
                  f"qrs_o={key_results['qrs_onset']['mae_ms']:.1f}  "
                  f"r={key_results['r_peak']['mae_ms']:.1f}  "
                  f"qrs_f={key_results['qrs_offset']['mae_ms']:.1f}  "
                  f"t_p={key_results['t_peak']['mae_ms']:.1f}", flush=True)

            matrix[(model_label, dataset_name)] = {
                "train_on": model_label,
                "test_on": dataset_name,
                "test_loss": round(float(test_loss), 4),
                "avg_mae_ms": round(float(avg_mae), 2),
                "mae": key_results,
            }

    # Build structured output
    datasets = ["ludb", "qtdb", "isp"]
    models = ["LUDB", "QTDB", "ISP"]
    out = {
        "matrix": {
            m: {
                d: matrix.get((m, d), None)
                for d in datasets
            }
            for m in models
        },
        "summary": {
            d: {
                m: matrix[(m, d)]["avg_mae_ms"] if matrix.get((m, d)) else None
                for m in models
            }
            for d in datasets
        },
        **PROVENANCE,
    }

    out_path = "results/audit_isp_006_transfer_matrix.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n── Transfer Matrix Summary (avg_mae_ms) ──", flush=True)
    print(f"  {'Train→':>10s}  {'LUDB':>8s}  {'QTDB':>8s}  {'ISP':>8s}", flush=True)
    sep = "─" * 38
    print(f"  {sep}", flush=True)
    for m in models:
        vals = [f"{matrix.get((m, d), {}).get('avg_mae_ms', 'N/A'):>7.1f}" if matrix.get((m, d)) else "     N/A" for d in datasets]
        print(f"  {m:>8s} →  {vals[0]}  {vals[1]}  {vals[2]}", flush=True)
    print(f"\n  Results: {out_path}", flush=True)
    print(f"  Total time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
