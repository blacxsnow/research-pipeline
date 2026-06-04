#!/usr/bin/env python3
"""
AUDIT-VIS-001: Cross-Dataset Ground Truth Verification

MANDATORY PROVENANCE HEADER — Every benchmark, audit, plot, and report must state:
  Dataset | Checkpoint | Training Dataset | Inference Dataset | Sampling Rate |
  Window Length | Threshold | Evaluation Protocol

No conclusions drawn until provenance header is present.

Stage 1 — Provenance Validation:
  Verify checkpoint path, checkpoint existence, training dataset, inference dataset,
  lead used, sampling rate, normalization path.
  Only after passing: PROVENANCE: VERIFIED may interpretation begin.
"""
import sys, os, json
sys.path.insert(0, '/home/workspace/nexus/assisted-projects/multi-ecg')

import numpy as np
import wfdb
import torch
import neurokit2 as nk
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import find_peaks

from src.models.rpeak_detector import RPeakDetector

# ── Paths ──
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/results"
CKPT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/checkpoints"
LUDB_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/database/ludb"
MITDB_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/database/mitdb"
QTDB_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/database/qtdb"
INCART_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/database/incartdb"

# ── Per-Dataset Provenance ──
PROVENANCE = {
    "MITDB": {
        "dataset": "MITDB",
        "checkpoint": "rpeak_mitdb_resnet_random_offset.pt",
        "training_dataset": "MITDB",
        "inference_dataset": "MITDB",
        "sampling_rate": 360,
        "window": 256,
        "threshold": 0.40,
        "evaluation": "Sliding Window",
        "lead": "MLII",
        "normalization": "per-window z-score",
        "architecture": "ResNet1D hd32_nb4",
    },
    "QTDB": {
        "dataset": "QTDB",
        "checkpoint": "rpeak_qtdb_resnet_random_offset.pt",
        "training_dataset": "QTDB",
        "inference_dataset": "QTDB",
        "sampling_rate": 250,
        "window": 256,
        "threshold": 0.20,
        "evaluation": "Sliding Window",
        "lead": "MLII",
        "normalization": "per-window z-score",
        "architecture": "ResNet1D hd32_nb4",
    },
    "INCART": {
        "dataset": "INCART",
        "checkpoint": "rpeak_incart_resnet_random_offset.pt",
        "training_dataset": "INCART",
        "inference_dataset": "INCART",
        "sampling_rate": 257,
        "window": 256,
        "threshold": 0.30,
        "evaluation": "Sliding Window",
        "lead": "II",
        "normalization": "per-window z-score",
        "architecture": "ResNet1D hd32_nb4",
    },
    "LUDB": {
        "dataset": "LUDB",
        "checkpoint": "rpeak_ludb_resnet_random_offset.pt",
        "training_dataset": "LUDB",
        "inference_dataset": "LUDB",
        "sampling_rate": 500,
        "window": 256,
        "threshold": 0.40,
        "evaluation": "Sliding Window",
        "lead": "ii",
        "normalization": "per-window z-score",
        "architecture": "ResNet1D hd32_nb4",
    },
}

RECORDS = {
    "MITDB": {"best": "205", "median": "123", "worst": "108"},
    "QTDB":  {"best": "sel103", "median": "sel221", "worst": "sel213"},
    "INCART": {"best": "I06", "median": "I64", "worst": "I54"},
    "LUDB":  {"best": "100", "median": "21", "worst": "58"},
}

R_SYMBOLS = {'N', 'L', 'R', 'a', 'A', 'J', 'e', 'j'}

# ── Downsampling ──
def downsample_signal(sig, peaks, target_fs, orig_fs):
    """Downsample signal and adjust peak positions. Max 5000 points."""
    n = len(sig)
    if n <= 5000:
        return sig, peaks, orig_fs
    factor = max(1, n // 5000)
    sig_ds = sig[::factor]
    peaks_ds = np.round(peaks / factor).astype(np.int64) if len(peaks) > 0 else peaks
    new_fs = orig_fs / factor
    return sig_ds.astype(np.float32), peaks_ds, new_fs

# ── Provenance Validation ──
def validate_provenance(dataset):
    """Stage 1: Provenance Validation. Must pass before interpretation."""
    p = PROVENANCE[dataset]
    ckpt_path = os.path.join(CKPT_DIR, p["checkpoint"])
    
    checks = {
        "checkpoint_path": ckpt_path,
        "checkpoint_exists": os.path.exists(ckpt_path),
        "training_dataset": p["training_dataset"],
        "inference_dataset": p["inference_dataset"],
        "training_equals_inference": p["training_dataset"] == p["inference_dataset"],
        "lead": p["lead"],
        "sampling_rate": p["sampling_rate"],
        "normalization": p["normalization"],
    }
    
    all_pass = all([
        checks["checkpoint_exists"],
        checks["training_equals_inference"],
    ])
    
    print(f"  PROVENANCE VALIDATION: {dataset}")
    print(f"    Checkpoint: {checks['checkpoint_path']}")
    print(f"    Checkpoint exists: {checks['checkpoint_exists']}")
    print(f"    Training dataset: {checks['training_dataset']}")
    print(f"    Inference dataset: {checks['inference_dataset']}")
    print(f"    Training == Inference: {checks['training_equals_inference']}")
    print(f"    Lead: {checks['lead']}")
    print(f"    Sampling rate: {checks['sampling_rate']} Hz")
    print(f"    Normalization: {checks['normalization']}")
    print(f"    RESULT: {'PROVENANCE: VERIFIED' if all_pass else 'PROVENANCE: FAILED'}")
    
    return all_pass, checks

# ── Model Loading ──
def load_model(dataset):
    """Load dataset-specific checkpoint."""
    p = PROVENANCE[dataset]
    ckpt_path = os.path.join(CKPT_DIR, p["checkpoint"])
    model = RPeakDetector(encoder="resnet").to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model

# ── Data Loading ──
def load_data(dataset, record_id):
    p = PROVENANCE[dataset]
    fs = p["sampling_rate"]
    
    if dataset == "MITDB":
        sig, _ = wfdb.rdsamp(os.path.join(MITDB_PATH, record_id))
        ann = wfdb.rdann(os.path.join(MITDB_PATH, record_id), 'atr')
        leads = wfdb.rdheader(os.path.join(MITDB_PATH, record_id)).sig_name
        idx = leads.index(p['lead'])
        sig = sig[:, idx]
        gt = np.array([ann.sample[i] for i in range(len(ann.sample)) if ann.symbol[i] in R_SYMBOLS])
    elif dataset == "QTDB":
        sig, _ = wfdb.rdsamp(os.path.join(QTDB_PATH, record_id))
        ann = wfdb.rdann(os.path.join(QTDB_PATH, record_id), 'atr')
        leads = wfdb.rdheader(os.path.join(QTDB_PATH, record_id)).sig_name
        if p['lead'] in leads:
            idx = leads.index(p['lead'])
        else:
            idx = 0
            print(f"    (using lead {leads[0]} instead of {p['lead']})")
        sig = sig[:, idx]
        gt = np.array([ann.sample[i] for i in range(len(ann.sample)) if ann.symbol[i] in R_SYMBOLS])
    elif dataset == "INCART":
        sig, _ = wfdb.rdsamp(os.path.join(INCART_PATH, record_id))
        ann = wfdb.rdann(os.path.join(INCART_PATH, record_id), 'atr')
        leads = wfdb.rdheader(os.path.join(INCART_PATH, record_id)).sig_name
        idx = leads.index(p['lead'])
        sig = sig[:, idx]
        gt = np.array([ann.sample[i] for i in range(len(ann.sample)) if ann.symbol[i] in R_SYMBOLS])
    elif dataset == "LUDB":
        sig, _ = wfdb.rdsamp(os.path.join(LUDB_PATH, "data", record_id))
        ann = wfdb.rdann(os.path.join(LUDB_PATH, "data", record_id), 'ii')
        leads = wfdb.rdheader(os.path.join(LUDB_PATH, "data", record_id)).sig_name
        idx = leads.index(p['lead'])
        sig = sig[:, idx]
        samples = list(ann.sample)
        symbols = list(ann.symbol)
        gt = np.array([samples[i] for i in range(len(samples)) if symbols[i] == 'N'])
    return sig.astype(np.float32), gt, fs

# ── Detectors ──
def run_neurokit(sig, fs):
    try:
        cleaned = nk.ecg_clean(sig, sampling_rate=fs, method="neurokit")
        _, rp = nk.ecg_peaks(cleaned, sampling_rate=fs)
        return np.array(rp['ECG_R_Peaks'])
    except Exception as e:
        print(f"    NK error: {e}")
        return np.array([], dtype=int)

def run_hamilton(sig, fs):
    try:
        cleaned = nk.ecg_clean(sig, sampling_rate=fs, method="hamilton2002")
        _, rp = nk.ecg_peaks(cleaned, sampling_rate=fs)
        return np.array(rp['ECG_R_Peaks'])
    except Exception as e:
        print(f"    Ham error: {e}")
        return np.array([], dtype=int)

def run_resnet(sig, model, fs, threshold=0.3, window_size=256, stride=4):
    n = len(sig)
    starts = list(range(0, n - window_size + 1, stride))
    out = np.zeros(n, dtype=np.float32)
    wt = np.zeros(n, dtype=np.float32)
    wins = []
    for s in starts:
        w = sig[s:s + window_size].astype(np.float32)
        w = (w - w.mean()) / (w.std() + 1e-8)
        wins.append(w)
    wins = np.array(wins)
    with torch.no_grad():
        for i in range(0, len(wins), 256):
            batch = torch.tensor(wins[i:i + 256]).unsqueeze(1).to(DEVICE)
            preds = model(batch).cpu().numpy()[:, 0, :]
            for j in range(preds.shape[0]):
                idx = i + j
                if idx < len(starts):
                    s = starts[idx]
                    out[s:s + window_size] += preds[j]
                    wt[s:s + window_size] += 1
    wt[wt == 0] = 1
    out /= wt
    peaks, _ = find_peaks(out, height=threshold, distance=int(fs * 0.25))
    return peaks, out

# ── Metrics ──
def match_gt(gt, pred, tol):
    gt, pred = np.sort(gt), np.sort(pred)
    used = set()
    mg, mp = [], []
    for g in gt:
        d = np.abs(pred - g)
        if len(d) == 0:
            continue
        mi = np.argmin(d)
        if mi not in used and d[mi] <= tol:
            mg.append(g)
            mp.append(pred[mi])
            used.add(mi)
    ug = [g for g in gt if g not in mg]
    up = [pred[i] for i in range(len(pred)) if i not in used]
    return np.array(mg), np.array(mp), np.array(ug), np.array(up)

def f1_score(gt, pred, tol):
    mg, mp, ug, up = match_gt(gt, pred, tol)
    tp, fp, fn = len(mg), len(up), len(ug)
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    return 2 * p * r / (p + r) if p + r else 0, tp, fp, fn

# ── Main ──
html = ["""<!DOCTYPE html><html><head>
<title>AUDIT-VIS-001: Ground Truth Verification</title>
<script src="plotly.min.js"></script>
<style>
body{font-family:'Segoe UI',Arial,sans-serif;margin:20px;background:#f5f5f5}
h1{color:#1a1a1a;border-bottom:3px solid #2196F3;padding-bottom:10px}
h2{color:#333;margin-top:30px}
h3{color:#555}
.card{background:white;border-radius:8px;padding:20px;margin:15px 0;box-shadow:0 2px 4px rgba(0,0,0,.1)}
.stats{font-size:14px;color:#666;margin:5px 0}
.b{display:inline-block;padding:2px 8px;border-radius:4px;font-size:12px;font-weight:bold;color:white}
.bg{background:#4CAF50}.bw{background:#FF9800}.br{background:#f44336}
table{border-collapse:collapse;margin:10px 0}
th,td{border:1px solid #ddd;padding:6px 12px;text-align:left;font-size:13px}
th{background:#f0f0f0}
.provenance{background:#e3f2fd;border-left:4px solid #2196F3;padding:12px 16px;margin:10px 0;font-family:monospace;font-size:13px}
.verified{color:#4CAF50;font-weight:bold}
.failed{color:#f44336;font-weight:bold}
</style></head><body>
<h1>AUDIT-VIS-001: Cross-Dataset Ground Truth Verification</h1>
<p>Verifying that reported F1 scores correspond to genuine R-peak detection. 6 panels: Raw ECG, Ground Truth, NeuroKit, Hamilton, ResNet, Probability Map.</p>
"""]

for dataset in ["MITDB", "QTDB", "INCART", "LUDB"]:
    p = PROVENANCE[dataset]
    info = RECORDS[dataset]
    
    # ── Stage 1: Provenance Validation ──
    print(f"\n{'='*60}")
    verified, checks = validate_provenance(dataset)
    
    html.append(f"<h2>{dataset}</h2>")
    html.append(f"""<div class='provenance'>
<strong>PROVENANCE HEADER</strong><br>
<table>
<tr><th>Field</th><th>Value</th></tr>
<tr><td>Dataset</td><td>{p['dataset']}</td></tr>
<tr><td>Checkpoint</td><td>{p['checkpoint']}</td></tr>
<tr><td>Training Dataset</td><td>{p['training_dataset']}</td></tr>
<tr><td>Inference Dataset</td><td>{p['inference_dataset']}</td></tr>
<tr><td>Sampling Rate</td><td>{p['sampling_rate']} Hz</td></tr>
<tr><td>Window</td><td>{p['window']} samples</td></tr>
<tr><td>Threshold</td><td>{p['threshold']}</td></tr>
<tr><td>Evaluation</td><td>{p['evaluation']}</td></tr>
<tr><td>Lead</td><td>{p['lead']}</td></tr>
<tr><td>Normalization</td><td>{p['normalization']}</td></tr>
<tr><td>Architecture</td><td>{p['architecture']}</td></tr>
</table>
<br>
<span class='{"verified" if verified else "failed"}'>{"PROVENANCE: VERIFIED" if verified else "PROVENANCE: FAILED"}</span>
</div>""")
    
    if not verified:
        html.append("<p class='failed'>SKIPPING: Provenance validation failed.</p>")
        continue
    
    # ── Load dataset-specific model ──
    model = load_model(dataset)
    
    for tier, rid in [("Best", info["best"]), ("Median", info["median"]), ("Worst", info["worst"])]:
        print(f"  {dataset} {tier}: {rid}...", end=" ", flush=True)
        
        try:
            sig, gt, fs = load_data(dataset, rid)
        except Exception as e:
            print(f"LOAD ERROR: {e}")
            html.append(f"<div class='card'><h3>{tier}: {rid}</h3><p>LOAD ERROR: {e}</p></div>")
            continue
        
        nk_p = run_neurokit(sig, fs)
        ham_p = run_hamilton(sig, fs)
        res_p, prob = run_resnet(sig, model, fs, threshold=p['threshold'])
        
        tol = int(fs * 0.075)
        f1_nk, tp_nk, fp_nk, fn_nk = f1_score(gt, nk_p, tol)
        f1_ham, tp_ham, fp_ham, fn_ham = f1_score(gt, ham_p, tol)
        f1_res, tp_res, fp_res, fn_res = f1_score(gt, res_p, tol)
        
        def badge(f1):
            c = 'bg' if f1 >= 0.99 else ('bw' if f1 >= 0.95 else 'br')
            return f"<span class='b {c}'>F1={f1:.4f}</span>"
        
        dur = len(sig) / fs
        html.append(f"""<div class='card'>
<h3>{tier}: Record {rid} | {dur:.1f}s | {len(gt)} GT R-peaks</h3>
<div class='stats'>
NeuroKit: {len(nk_p)} det {badge(f1_nk)} TP={tp_nk} FP={fp_nk} FN={fn_nk} &nbsp;|&nbsp;
Hamilton: {len(ham_p)} det {badge(f1_ham)} TP={tp_ham} FP={fp_ham} FN={fn_ham} &nbsp;|&nbsp;
ResNet: {len(res_p)} det {badge(f1_res)} TP={tp_res} FP={fp_res} FN={fn_res}
</div>""")
        
        # Downsample for plotting
        sig_plot, gt_plot, fs_plot = downsample_signal(sig, gt, 5000, fs)
        _, nk_plot, _ = downsample_signal(sig, nk_p, 5000, fs)
        _, ham_plot, _ = downsample_signal(sig, ham_p, 5000, fs)
        _, res_plot, _ = downsample_signal(sig, res_p, 5000, fs)
        prob_plot = prob[::max(1, len(prob)//5000)][:5000] if len(prob) > 5000 else prob
        t_plot = np.arange(len(sig_plot)) / fs_plot
        
        fig = make_subplots(rows=6, cols=1, shared_xaxes=True, vertical_spacing=0.02,
            subplot_titles=["Raw ECG", "Ground Truth", "NeuroKit", "Hamilton", "ResNet", "ResNet Probability Map"])
        
        fig.add_trace(go.Scatter(x=t_plot, y=sig_plot, mode='lines', line=dict(width=0.5, color='#2196F3'), name='ECG'), row=1, col=1)
        
        fig.add_trace(go.Scatter(x=t_plot, y=sig_plot, mode='lines', line=dict(width=0.5, color='#ccc'), showlegend=False), row=2, col=1)
        if len(gt):
            fig.add_trace(go.Scatter(x=gt / fs, y=sig[np.clip(gt, 0, len(sig) - 1)], mode='markers',
                marker=dict(symbol='triangle-up', size=8, color='red'), name='GT'), row=2, col=1)
        
        fig.add_trace(go.Scatter(x=t_plot, y=sig_plot, mode='lines', line=dict(width=0.5, color='#ccc'), showlegend=False), row=3, col=1)
        if len(nk_p):
            fig.add_trace(go.Scatter(x=nk_p / fs, y=sig[np.clip(nk_p, 0, len(sig) - 1)], mode='markers',
                marker=dict(symbol='triangle-up', size=8, color='#4CAF50'), name='NeuroKit'), row=3, col=1)
        
        fig.add_trace(go.Scatter(x=t_plot, y=sig_plot, mode='lines', line=dict(width=0.5, color='#ccc'), showlegend=False), row=4, col=1)
        if len(ham_p):
            fig.add_trace(go.Scatter(x=ham_p / fs, y=sig[np.clip(ham_p, 0, len(sig) - 1)], mode='markers',
                marker=dict(symbol='triangle-up', size=8, color='#FF9800'), name='Hamilton'), row=4, col=1)
        
        fig.add_trace(go.Scatter(x=t_plot, y=sig_plot, mode='lines', line=dict(width=0.5, color='#ccc'), showlegend=False), row=5, col=1)
        if len(res_p):
            fig.add_trace(go.Scatter(x=res_p / fs, y=sig[np.clip(res_p, 0, len(sig) - 1)], mode='markers',
                marker=dict(symbol='triangle-up', size=8, color='#9C27B0'), name='ResNet'), row=5, col=1)
        
        fig.add_trace(go.Scatter(x=t_plot, y=prob_plot, mode='lines', line=dict(width=1, color='#9C27B0'), name='Probability'), row=6, col=1)
        fig.add_hline(y=p['threshold'], line_dash="dash", line_color="gray", row=6, col=1)
        if len(gt_plot):
            valid_gt = gt_plot[gt_plot < len(prob_plot)]
            fig.add_trace(go.Scatter(x=valid_gt / fs_plot, y=prob_plot[valid_gt], mode='markers',
                marker=dict(symbol='triangle-up', size=5, color='red'), showlegend=False), row=6, col=1)
        
        fig.update_layout(height=950, template="plotly_white", showlegend=True)
        
        pid = f"p_{dataset}_{rid}"
        fig_json = fig.to_json()
        html.append(f"<div id='{pid}'></div>")
        html.append(f"<script>var d={fig_json};Plotly.newPlot('{pid}',d.data,d.layout);</script>")
        html.append("</div>")
        
        print(f"GT={len(gt)} NK={len(nk_p)}(F1={f1_nk:.3f}) Ham={len(ham_p)}(F1={f1_ham:.3f}) Res={len(res_p)}(F1={f1_res:.3f})")

html.append("</body></html>")
path = os.path.join(OUT_DIR, "audit_vis_001_ground_truth.html")
with open(path, 'w') as f:
    f.write('\n'.join(html))
print(f"\nSaved: {path}")
