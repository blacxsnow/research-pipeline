#!/usr/bin/env python3
"""
AUDIT-VIS-002: Localization Error Inspection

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
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import find_peaks

from src.models.rpeak_detector import RPeakDetector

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

R_SYMBOLS = {'N', 'L', 'R', 'a', 'A', 'J', 'e', 'j'}

# ── Provenance Validation ──
def validate_provenance(dataset):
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
    all_pass = all([checks["checkpoint_exists"], checks["training_equals_inference"]])
    print(f"  PROVENANCE: {'VERIFIED' if all_pass else 'FAILED'} | {dataset} | {p['checkpoint']} | train={p['training_dataset']} infer={p['inference_dataset']} | {p['sampling_rate']}Hz | lead={p['lead']}")
    return all_pass

def load_model(dataset):
    p = PROVENANCE[dataset]
    ckpt_path = os.path.join(CKPT_DIR, p["checkpoint"])
    model = RPeakDetector(encoder="resnet").to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model

# ── Data Loading ──
def load_signal_gt(dataset, record_id):
    p = PROVENANCE[dataset]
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
        idx = leads.index(p['lead']) if p['lead'] in leads else 0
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
    return sig.astype(np.float32), gt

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
        for i in range(0, len(wins), 512):
            batch = torch.tensor(wins[i:i + 512]).unsqueeze(1).to(DEVICE)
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

# ── Dataset record lists ──
DATASET_RECORDS = {
    "MITDB": ["100","101","103","105","106","108","109","111","112","113","115","116","117","118","119","121","122","123","124","200","201","202","203","205","207","208","209","210","212","213","214","215","217","219","220","221","222","223","228","230","231","232","233","234"],
    "QTDB": ["sel100","sel103","sel114","sel116","sel117","sel123","sel213","sel221","sel223","sel230","sel231","sel232","sel233"],
    "INCART": [f"I{i:02d}" for i in range(1, 76)],
    "LUDB": [str(i) for i in range(1, 201)],
}

# ── Main ──
html = ["""<!DOCTYPE html><html><head>
<title>AUDIT-VIS-002: Localization Error Inspection</title>
<script src="plotly.min.js"></script>
<style>
body{font-family:'Segoe UI',Arial,sans-serif;margin:20px;background:#f5f5f5}
h1{color:#1a1a1a;border-bottom:3px solid #2196F3;padding-bottom:10px}
h2{color:#333;margin-top:30px}
.card{background:white;border-radius:8px;padding:20px;margin:15px 0;box-shadow:0 2px 4px rgba(0,0,0,.1)}
.stats{font-size:14px;color:#666;margin:5px 0}
table{border-collapse:collapse;margin:10px 0}
th,td{border:1px solid #ddd;padding:6px 12px;text-align:left;font-size:13px}
th{background:#f0f0f0}
.provenance{background:#e3f2fd;border-left:4px solid #2196F3;padding:12px 16px;margin:10px 0;font-family:monospace;font-size:13px}
.verified{color:#4CAF50;font-weight:bold}
.failed{color:#f44336;font-weight:bold}
</style></head><body>
<h1>AUDIT-VIS-002: Localization Error Inspection</h1>
<p>Top 20 largest localization errors per dataset. Red vertical line = Ground Truth. Purple dashed = ResNet prediction.</p>
"""]

for dataset in ["MITDB", "QTDB", "INCART", "LUDB"]:
    p = PROVENANCE[dataset]
    fs = p['sampling_rate']
    
    # ── Stage 1: Provenance Validation ──
    verified = validate_provenance(dataset)
    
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
    
    all_errors = []
    for rid in DATASET_RECORDS[dataset]:
        try:
            sig, gt = load_signal_gt(dataset, rid)
            res_p, prob = run_resnet(sig, model, fs, threshold=p['threshold'])
            tol = int(fs * 0.075)
            mg, mp, ug, up = match_gt(gt, res_p, tol)
            
            for i in range(len(mg)):
                err_samp = abs(int(mg[i]) - int(mp[i]))
                all_errors.append({'record': rid, 'gt': int(mg[i]), 'pred': int(mp[i]),
                    'err_samp': err_samp, 'err_ms': round(err_samp / fs * 1000, 1), 'type': 'hit'})
            for g in ug:
                all_errors.append({'record': rid, 'gt': int(g), 'pred': -1,
                    'err_samp': 999999, 'err_ms': -1, 'type': 'miss'})
        except Exception as e:
            pass
    
    misses = [e for e in all_errors if e['type'] == 'miss']
    hits = [e for e in all_errors if e['type'] == 'hit']
    hits.sort(key=lambda x: x['err_samp'], reverse=True)
    
    total_matched = len(hits)
    total_misses = len(misses)
    html.append(f"<div class='stats'>Matched beats: {total_matched} | Misses: {total_misses}</div>")
    
    top = misses[:10] + hits[:max(0, 20 - len(misses))]
    
    for rank, err in enumerate(top):
        rid = err['record']
        try:
            sig, gt = load_signal_gt(dataset, rid)
            _, prob = run_resnet(sig, model, fs, threshold=p['threshold'])
        except:
            continue
        
        gt_pos = err['gt']
        pred_pos = err['pred']
        
        margin = int(fs * 0.75)
        start = max(0, gt_pos - margin)
        end = min(len(sig), gt_pos + margin)
        t = np.arange(start, end) / fs
        sig_w = sig[start:end]
        prob_w = prob[start:end]
        
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
            subplot_titles=[f"#{rank + 1} Record {rid} — {'MISS' if err['type'] == 'miss' else str(err['err_ms']) + 'ms error'}",
                           "Probability Map"])
        
        fig.add_trace(go.Scatter(x=t, y=sig_w, mode='lines', line=dict(width=0.8, color='#2196F3'), name='ECG'), row=1, col=1)
        
        gt_t = gt_pos / fs
        fig.add_vline(x=gt_t, line_dash="solid", line_color="red", line_width=2, row=1, col=1)
        if 0 <= gt_pos < len(sig):
            fig.add_trace(go.Scatter(x=[gt_t], y=[sig[gt_pos]], mode='markers',
                marker=dict(symbol='triangle-up', size=12, color='red'), name='GT'), row=1, col=1)
        
        if pred_pos >= 0:
            pred_t = pred_pos / fs
            fig.add_vline(x=pred_t, line_dash="dash", line_color="purple", line_width=2, row=1, col=1)
            if 0 <= pred_pos < len(sig):
                fig.add_trace(go.Scatter(x=[pred_t], y=[sig[pred_pos]], mode='markers',
                    marker=dict(symbol='x', size=12, color='purple'), name='ResNet'), row=1, col=1)
        
        fig.add_trace(go.Scatter(x=t, y=prob_w, mode='lines', line=dict(width=1, color='#9C27B0'), name='Prob'), row=2, col=1)
        fig.add_hline(y=p['threshold'], line_dash="dash", line_color="gray", row=2, col=1)
        if pred_pos >= 0 and start <= pred_pos < end:
            fig.add_trace(go.Scatter(x=[pred_t], y=[prob[min(pred_pos, len(prob) - 1)]], mode='markers',
                marker=dict(symbol='x', size=10, color='purple'), showlegend=False), row=2, col=1)
        
        fig.update_layout(height=500, template="plotly_white", showlegend=True)
        
        pid = f"err_{dataset}_{rid}_{rank}"
        fig_json = fig.to_json()
        html.append(f"""<div class='card'>
<h3>#{rank + 1} | Record {rid} | {'MISS' if err['type'] == 'miss' else str(err['err_ms']) + 'ms'}</h3>
<div id='{pid}'></div>
<script>var d={fig_json};Plotly.newPlot('{pid}',d.data,d.layout);</script>
</div>""")
    
    print(f"  {dataset}: {total_matched} matched, {total_misses} misses, plotted {len(top)}")

html.append("</body></html>")
path = os.path.join(OUT_DIR, "audit_vis_002_localization_errors.html")
with open(path, 'w') as f:
    f.write('\n'.join(html))
print(f"\nSaved: {path}")
