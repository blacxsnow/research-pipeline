"""AUDIT-DELINEATION-009B: Evaluate epoch stability at epochs 2/6/10/14."""
import json, sys, torch, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.train_delineation import (
    DEVICE, WINDOW_SIZE, load_ludb_records, load_qtdb_records,
    build_dataset, patient_split, evaluate,
)
from src.models.delineation_head import DelineationModel

for ep in [2, 6, 10, 14]:
    ckpt = f"checkpoints/delineation_unified_ii_hd16_nb2_datafrac_100_ep{ep:02d}.pt"
    if not Path(ckpt).exists():
        print(f"  Skipping ep{ep}: checkpoint not found", flush=True)
        continue

    ludb = load_ludb_records(lead_name="ii")
    qtdb = load_qtdb_records()
    _, _, test_recs = patient_split(ludb + qtdb, seed=42)
    test_ds = build_dataset(test_recs, WINDOW_SIZE, "ii", augment=False, random_offset=False)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    model = DelineationModel(hidden_dim=16, n_blocks=2).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    model.eval()

    test_loss, test_metrics = evaluate(model, test_loader, DEVICE)
    mae_vals = {k: v["mae_ms"] for k, v in test_metrics.items()}
    print(f"Epoch {ep:2d}: loss={test_loss:.4f}  avg_mae={np.mean(list(mae_vals.values())):.2f}ms  "
          f"qrs_o={mae_vals['qrs_onset']:.1f}  r={mae_vals['r_peak']:.1f}  "
          f"qrs_f={mae_vals['qrs_offset']:.1f}  t_p={mae_vals['t_peak']:.1f}", flush=True)

    with open(f"results/audit_delineation_009b_ep{ep}.json", "w") as f:
        json.dump({"epoch": ep, "test_loss": round(test_loss, 4),
                    "test_mae": {k: round(v["mae_ms"], 2) for k, v in test_metrics.items()}}, f, indent=2)
