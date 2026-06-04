import json, sys, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.train_delineation import (
    DEVICE, WINDOW_SIZE, load_ludb_records, load_qtdb_records,
    build_dataset, patient_split, evaluate,
)
from src.models.delineation_head import DelineationModel
from src.training.delineation_dataset import LANDMARKS

records = load_ludb_records(lead_name="ii") + load_qtdb_records()
_, _, test_recs = patient_split(records, seed=42)
test_ds = build_dataset(test_recs, WINDOW_SIZE, "ii", augment=False, random_offset=False)
test_loader = torch.utils.data.DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

# Data bottleneck: evaluate all datafrac checkpoints
for frac in [25, 50, 75, 100]:
    ckpt = f"checkpoints/delineation_unified_ii_hd16_nb2_datafrac_{frac}.pt"
    if not Path(ckpt).exists():
        print(f"Skip frac={frac}: no checkpoint", flush=True)
        continue
    model = DelineationModel(hidden_dim=16, n_blocks=2).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    model.eval()
    test_loss, test_mae = evaluate(model, test_loader, DEVICE)
    vals = [v["mae_ms"] for v in test_mae.values() if v["n_peaks"] > 0]
    avg = np.mean(vals)
    det = {}
    for lm in LANDMARKS:
        v = test_mae[lm]
        # quick detection rate estimate
        det[lm] = round(v.get("mae_ms", 0), 1)
    det["avg_mae"] = round(avg, 2)
    det["loss"] = round(test_loss, 4)
    print(f"  datafrac={frac:>3}%  loss={test_loss:.4f}  avg_mae={avg:.2f}ms  "
          f"qrs_o={test_mae['qrs_onset']['mae_ms']:.1f}  r={test_mae['r_peak']['mae_ms']:.1f}  "
          f"t_p={test_mae['t_peak']['mae_ms']:.1f}", flush=True)

# Same-seed sweep
print("\n Same-Seed Architecture Comparison", flush=True)
for label, hd, nb in [("hd16_nb2", 16, 2), ("hd32_nb4", 32, 4), ("hd64_nb4", 64, 4)]:
    ckpt = f"checkpoints/delineation_unified_ii_hd{hd}_nb{nb}_seed42_{label}.pt"
    if not Path(ckpt).exists():
        # try alternate path
        ckpt = f"checkpoints/delineation_unified_ii_hd{hd}_nb{nb}_seed42_hd{hd}.pt"
    if not Path(ckpt).exists():
        continue
    model = DelineationModel(hidden_dim=hd, n_blocks=nb).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    model.eval()
    test_loss, test_mae = evaluate(model, test_loader, DEVICE)
    vals = [v["mae_ms"] for v in test_mae.values() if v["n_peaks"] > 0]
    avg = np.mean(vals)
    params = sum(p.numel() for p in model.parameters())
    print(f"  {label:12s}  loss={test_loss:.4f}  avg_mae={avg:.2f}ms  params={params//1000}K", flush=True)
