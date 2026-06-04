#!/usr/bin/env python3
"""
AUDIT-VIS-001: Cross-Dataset Ground Truth Verification
AUDIT-VIS-002: Localization Error Inspection

Generates interactive Plotly HTML visualizations for all 4 datasets.
"""
import sys, os
sys.path.insert(0, '/home/workspace/nexus/assisted-projects/multi-ecg')

import numpy as np
import json
import wfdb
import torch
import neurokit2 as nk
from scipy.signal import butter, filtfilt

from src.models.rpeak_detector import RPeakDetector

# ── Config ──────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/results"
LUDB_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/database/ludb"
MITDB_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/database/mitdb"
QTDB_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/database/qtdb"
INCART_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/database/incartdb"

# Load ResNet model
model = RPeakDetector(encoder="resnet").to(DEVICE)
model.load_state_dict(torch.load("/home/workspace/nexus/assisted-projects/multi-ecg/checkpoints/rpeak_ludb_resnet_random_offset_corrected.pt", map_location=DEVICE))
model.eval()

# ── Record Selection ────────────────────────────────────────────────────
RECORDS = {
    "MITDB": {"best": "205", "median": "123", "worst": "108", "fs": 360, "primary_lead": "MLII", "path_type": "mitdb"},
    "QTDB":  {"best": "sel103", "median": "sel853", "worst": "sel213", "fs": 250, "primary_lead": "MLII", "path_type": "qtdb"},
    "INCART": {"best": "I06", "median": "I64", "worst": "I54", "fs": 257, "primary_lead": "II", "path_type": "incart"},
    "LUDB":  {"best": "100", "median": "21", "worst": "58", "fs": 500, "primary_lead": "ii", "path_type": "ludb"},
}

# ── Helpers ─────────────────────────────────────────────────────────────
def bandpass_filter(signal, lowcut=0.5, highcut=40.0, fs=360, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)

def load_signal_and_gt(dataset, record_id):
    """Load raw signal and ground truth R-peaks."""
    info = RECORDS[dataset]
    fs = info['fs']
    
    if dataset == "MITDB":
        path = os.path.join(MITDB_PATH, record_id)
        sig, _ = wfdb.rdsamp(path)
        ann = wfdb.rdann(path, 'atr')
        # Filter to MLII
        lead_names = wfdb.rdheader(path).sig_name
        mlii_idx = lead_names.index(info['primary_lead'])
        signal = sig[:, mlii_idx]
        # R-peaks: symbols N, L, R, a, A, J, e, j
        r_symbols = {'N', 'L', 'R', 'a', 'A', 'J', 'e', 'j'}
        gt = np.array([ann.sample[i] for i in range(len(ann.sample)) if ann.symbol[i] in r_symbols])
        
    elif dataset == "QTDB":
        path = os.path.join(QTDB_PATH, record_id)
        sig, _ = wfdb.rdsamp(path)
        ann = wfdb.rdann(path, 'atr')
        lead_names = wfdb.rdheader(path).sig_name
        mlii_idx = lead_names.index(info['primary_lead'])
        signal = sig[:, mlii_idx]
        r_symbols = {'N', 'L', 'R', 'a', 'A', 'J', 'e', 'j'}
        gt = np.array([ann.sample[i] for i in range(len(ann.sample)) if ann.symbol[i] in r_symbols])
        
    elif dataset == "INCART":
        path = os.path.join(INCART_PATH, record_id)
        sig, _ = wfdb.rdsamp(path)
        ann = wfdb.rdann(path, 'atr')
        lead_names = wfdb.rdheader(path).sig_name
        ii_idx = lead_names.index(info['primary_lead'])
        signal = sig[:, ii_idx]
        r_symbols = {'N', 'L', 'R', 'a', 'A', 'J', 'e', 'j'}
        gt = np.array([ann.sample[i] for i in range(len(ann.sample)) if ann.symbol[i] in r_symbols])
        
    elif dataset == "LUDB":
        path = os.path.join(LUDB_PATH, "data", record_id)
        sig, _ = wfdb.rdsamp(path)
        ann = wfdb.rdann(path, 'ii')
        lead_names = wfdb.rdheader(path).sig_name
        ii_idx = lead_names.index(info['primary_lead'])
        signal = sig[:, ii_idx]
        samples = list(ann.sample)
        n_blocks = len(samples) // 9
        gt = np.array([samples[b*9 + 4] for b in range(n_blocks)])
    
    return signal, gt, fs

def run_neurokit(signal, fs):
    """Run NeuroKit2 default R-peak detector."""
    try:
        _, rpeaks = nk.ecg_peaks(signal, sampling_rate=fs, method="default")
        return np.array(rpeaks['ECG_R_Peaks'])
    except Exception:
        return np.array([], dtype=int)

def run_hamilton(signal, fs):
    """Run Hamilton2002 R-peak detector."""
    try:
        rpeaks = nk.ecg_findpeaks(signal, method="hamilton2002", sampling_rate=fs)
        return np.array(rpeaks['ECG_R_Peaks'])
    except Exception:
        return np.array([], dtype=int)

def run_resnet(signal, fs, window_size=256, stride=4, threshold=0.3):
    """Run ResNet model with sliding window."""
    n_samples = len(signal)
    starts = list(range(0, n_samples - window_size + 1, stride))
    output = np.zeros(n_samples)
    weight = np.zeros(n_samples)
    
    windows = []
    for s in starts:
        w = signal[s:s+window_size].astype(np.float32)
        mean = w.mean()
        std = w.std() + 1e-8
        w = (w - mean) / std
        windows.append(w)
    
    windows = np.array(windows)
    with torch.no_grad():
        for i in range(0, len(windows), 256):
            batch = torch.tensor(windows[i:i+256]).unsqueeze(1).to(DEVICE)
            preds = model(batch).cpu().numpy()[:, 0, :]
            for j in range(preds.shape[0]):
                idx = i + j
                if idx < len(starts):
                    s = starts[idx]
                    for k in range(window_size):
                        pos = s + k
                        if 0 <= pos < n_samples:
                            output[pos] += preds[j, k]
                            weight[pos] += 1
    
    weight[weight == 0] = 1
    output /= weight
    
    # Find peaks in probability map
    from scipy.signal import find_peaks
    peaks, props = find_peaks(output, height=threshold, distance=int(fs*0.25))
    return peaks, output

def match_peaks(gt, pred, tolerance_samples):
    """Match GT to predictions with tolerance."""
    gt = np.sort(gt)
    pred = np.sort(pred)
    matched_gt = []
    matched_pred = []
    unmatched_gt = []
    unmatched_pred = []
    
    used = set()
    for g in gt:
        dists = np.abs(pred - g)
        if len(dists) == 0:
            unmatched_gt.append(g)
            continue
        min_idx = np.argmin(dists)
        if min_idx in used or dists[min_idx] > tolerance_samples:
            unmatched_gt.append(g)
        else:
            matched_gt.append(g)
            matched_pred.append(pred[min_idx])
            used.add(min_idx)
    
    for i, p in enumerate(pred):
        if i not in used:
            unmatched_pred.append(p)
    
    return np.array(matched_gt), np.array(matched_pred), np.array(unmatched_gt), np.array(unmatched_pred)

def compute_f1(gt, pred, tolerance_samples):
    matched_gt, matched_pred, unmatched_gt, unmatched_pred = match_peaks(gt, pred, tolerance_samples)
    tp = len(matched_gt)
    fp = len(unmatched_pred)
    fn = len(unmatched_gt)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return f1, tp, fp, fn

# ── AUDIT-VIS-001: Generate Plots ──────────────────────────────────────
def generate_vis_001():
    print("AUDIT-VIS-001: Cross-Dataset Ground Truth Verification")
    print("=" * 60)
    
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    
    html_parts = []
    html_parts.append("""<!DOCTYPE html>
<html>
<head>
<title>AUDIT-VIS-001: Cross-Dataset Ground Truth Verification</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
body { font-family: 'Segoe UI', Arial, sans-serif; margin: 20px; background: #f5f5f5; }
h1 { color: #1a1a1a; border-bottom: 3px solid #2196F3; padding-bottom: 10px; }
h2 { color: #333; margin-top: 30px; }
h3 { color: #555; margin-top: 20px; }
.record-card { background: white; border-radius: 8px; padding: 20px; margin: 15px 0; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
.stats { font-size: 14px; color: #666; margin: 5px 0; }
.plot-container { width: 100%; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-weight: bold; color: white; }
.badge-good { background: #4CAF50; }
.badge-warn { background: #FF9800; }
.badge-bad { background: #f44336; }
</style>
</head>
<body>
<h1>AUDIT-VIS-001: Cross-Dataset Ground Truth Verification</h1>
<p>Verifying that ~0.99 F1 scores correspond to genuine R-peak detection.</p>
""")
    
    for dataset, info in RECORDS.items():
        html_parts.append(f"<h2>{dataset}</h2>")
        
        for tier, record_id in [("Best", info["best"]), ("Median", info["median"]), ("Worst", info["worst"])]:
            print(f"  Processing {dataset} {tier}: {record_id}...")
            
            try:
                signal, gt, fs = load_signal_and_gt(dataset, record_id)
            except Exception as e:
                print(f"    ERROR loading: {e}")
                html_parts.append(f"<div class='record-card'><h3>{tier}: {record_id}</h3><p>ERROR: {e}</p></div>")
                continue
            
            nk_peaks = run_neurokit(signal, fs)
            ham_peaks = run_hamilton(signal, fs)
            resnet_peaks, prob_map = run_resnet(signal, fs, threshold=0.3)
            
            tol = int(fs * 0.075)  # 75ms tolerance
            f1_gt, _, _, _ = compute_f1(gt, gt, tol)
            f1_nk, tp_nk, fp_nk, fn_nk = compute_f1(gt, nk_peaks, tol)
            f1_ham, tp_ham, fp_ham, fn_ham = compute_f1(gt, ham_peaks, tol)
            f1_res, tp_res, fp_res, fn_res = compute_f1(gt, resnet_peaks, tol)
            
            # Badge
            def badge(f1):
                if f1 >= 0.99: return f"<span class='badge badge-good'>F1={f1:.4f}</span>"
                elif f1 >= 0.95: return f"<span class='badge badge-warn'>F1={f1:.4f}</span>"
                else: return f"<span class='badge badge-bad'>F1={f1:.4f}</span>"
            
            html_parts.append(f"""
<div class='record-card'>
<h3>{tier}: Record {record_id} | {len(signal)/fs:.1f}s | {len(gt)} GT beats</h3>
<div class='stats'>
GT: {len(gt)} R-peaks | 
NeuroKit: {len(nk_peaks)} detected {badge(f1_nk)} TP={tp_nk} FP={fp_nk} FN={fn_nk} |
Hamilton: {len(ham_peaks)} detected {badge(f1_ham)} TP={tp_ham} FP={fp_ham} FN={fn_ham} |
ResNet: {len(resnet_peaks)} detected {badge(f1_res)} TP={tp_res} FP={fp_res} FN={fn_res}
</div>
""")
            
            # Create 6-panel plot
            fig = make_subplots(
                rows=6, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.02,
                subplot_titles=["Raw ECG", "Ground Truth R-Peaks", "NeuroKit", "Hamilton", "ResNet", "ResNet Probability Map"]
            )
            
            t = np.arange(len(signal)) / fs
            
            # Panel 1: Raw ECG
            fig.add_trace(go.Scatter(x=t, y=signal, mode='lines', line=dict(width=0.5, color='#2196F3'), name='ECG'), row=1, col=1)
            
            # Panel 2: Ground Truth
            fig.add_trace(go.Scatter(x=t, y=signal, mode='lines', line=dict(width=0.5, color='#ccc'), showlegend=False), row=2, col=1)
            gt_t = gt / fs
            fig.add_trace(go.Scatter(x=gt_t, y=[signal[int(g)] for g in gt], mode='markers', marker=dict(symbol='triangle-up', size=8, color='red'), name='GT'), row=2, col=1)
            
            # Panel 3: NeuroKit
            fig.add_trace(go.Scatter(x=t, y=signal, mode='lines', line=dict(width=0.5, color='#ccc'), showlegend=False), row=3, col=1)
            if len(nk_peaks) > 0:
                nk_t = nk_peaks / fs
                fig.add_trace(go.Scatter(x=nk_t, y=[signal[min(int(p), len(signal)-1)] for p in nk_peaks], mode='markers', marker=dict(symbol='triangle-up', size=8, color='#4CAF50'), name='NeuroKit'), row=3, col=1)
            
            # Panel 4: Hamilton
            fig.add_trace(go.Scatter(x=t, y=signal, mode='lines', line=dict(width=0.5, color='#ccc'), showlegend=False), row=4, col=1)
            if len(ham_peaks) > 0:
                ham_t = ham_peaks / fs
                fig.add_trace(go.Scatter(x=ham_t, y=[signal[min(int(p), len(signal)-1)] for p in ham_peaks], mode='markers', marker=dict(symbol='triangle-up', size=8, color='#FF9800'), name='Hamilton'), row=4, col=1)
            
            # Panel 5: ResNet
            fig.add_trace(go.Scatter(x=t, y=signal, mode='lines', line=dict(width=0.5, color='#ccc'), showlegend=False), row=5, col=1)
            if len(resnet_peaks) > 0:
                res_t = resnet_peaks / fs
                fig.add_trace(go.Scatter(x=res_t, y=[signal[min(int(p), len(signal)-1)] for p in resnet_peaks], mode='markers', marker=dict(symbol='triangle-up', size=8, color='#9C27B0'), name='ResNet'), row=5, col=1)
            
            # Panel 6: Probability Map
            fig.add_trace(go.Scatter(x=t, y=prob_map, mode='lines', line=dict(width=1, color='#9C27B0'), name='Probability'), row=6, col=1)
            fig.add_hline(y=0.3, line_dash="dash", line_color="gray", row=6, col=1)
            # Mark GT positions on probability map
            fig.add_trace(go.Scatter(x=gt_t, y=[prob_map[min(int(g), len(prob_map)-1)] for g in gt], mode='markers', marker=dict(symbol='triangle-up', size=6, color='red'), showlegend=False), row=6, col=1)
            
            fig.update_layout(
                height=900,
                title_text=f"{dataset} Record {record_id} ({tier})",
                showlegend=True,
                template="plotly_white"
            )
            
            html_parts.append(f"<div class='plot-container' id='plot_{dataset}_{record_id}'></div>")
            html_parts.append(f"<script>Plotly.newPlot('plot_{dataset}_{record_id}', {fig.to_json()}.data, {fig.to_json()}.layout);</script>")
            html_parts.append("</div>")
    
    html_parts.append("</body></html>")
    
    html_path = os.path.join(OUT_DIR, "audit_vis_001_ground_truth.html")
    with open(html_path, 'w') as f:
        f.write('\n'.join(html_parts))
    print(f"\nSaved: {html_path}")

# ── AUDIT-VIS-002: Localization Error Inspection ───────────────────────
def generate_vis_002():
    print("\nAUDIT-VIS-002: Localization Error Inspection")
    print("=" * 60)
    
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    
    html_parts = []
    html_parts.append("""<!DOCTYPE html>
<html>
<head>
<title>AUDIT-VIS-002: Localization Error Inspection</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
body { font-family: 'Segoe UI', Arial, sans-serif; margin: 20px; background: #f5f5f5; }
h1 { color: #1a1a1a; border-bottom: 3px solid #2196F3; padding-bottom: 10px; }
h2 { color: #333; margin-top: 30px; }
h3 { color: #555; margin-top: 20px; }
.record-card { background: white; border-radius: 8px; padding: 20px; margin: 15px 0; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
.stats { font-size: 14px; color: #666; margin: 5px 0; }
.error-badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-weight: bold; color: white; background: #f44336; }
</style>
</head>
<body>
<h1>AUDIT-VIS-002: Localization Error Inspection</h1>
<p>Top 50 largest localization errors per dataset.</p>
""")
    
    for dataset, info in RECORDS.items():
        html_parts.append(f"<h2>{dataset}</h2>")
        
        # Load ALL records from this dataset to find top 50 errors
        all_errors = []
        
        if dataset == "MITDB":
            records = ["100","101","103","105","106","108","109","111","112","113","115","116","117","118","119","121","122","123","124","200","201","202","203","205","207","208","209","210","212","213","214","215","217","219","220","221","222","223","228","230","231","232","233","234"]
            fs = 360
        elif dataset == "QTDB":
            records = ["sel100","sel103","sel104","sel105","sel106","sel107","sel108","sel109","sel114","sel116","sel117","sel118","sel121","sel122","sel123","sel124","sel213","sel217","sel219","sel220","sel221","sel223","sel230","sel231","sel232","sel233","sel234","sel301","sel302","sel303","sel304","sel305","sel306","sel307","sel308","sel310","sel311","sel312","sel314","sel315","sel316","sel317","sel318","sel319","sel320","sel321","sel322","sel323","sel324","sel325","sel326","sel327","sel328","sel329","sel330","sel331","sel332","sel333","sel334","sel335","sel336","sel337","sel338","sel339","sel340","sel341","sel342","sel343","sel344","sel345","sel346","sel347","sel348","sel349","sel350","sel351","sel352","sel353","sel354","sel355","sel356","sel357","sel358","sel359","sel360","sel361","sel362","sel363","sel364","sel365","sel366","sel367","sel368","sel369","sel370","sel371","sel372","sel373","sel374","sel375","sel377","sel378","sel379","sel380","sel381","sel382","sel383","sel384","sel385","sel386","sel387","sel388","sel389","sel390","sel391","sel392","sel393","sel394","sel395","sel396","sel397","sel398","sel399","sel400","sel401","sel402","sel403","sel404","sel405","sel406","sel407","sel408","sel409","sel410","sel411","sel412","sel413","sel414","sel415","sel416","sel417","sel418","sel419","sel420","sel421","sel422","sel423","sel424","sel425","sel426","sel427","sel428","sel429","sel430","sel431","sel432","sel433","sel434","sel435","sel436","sel437","sel438","sel439","sel440","sel441","sel442","sel443","sel444","sel445","sel446","sel447","sel448","sel449","sel450","sel451","sel452","sel453","sel454","sel455","sel456","sel457","sel458","sel459","sel460","sel461","sel462","sel463","sel464","sel465","sel466","sel467","sel468","sel469","sel470","sel471","sel472","sel473","sel474","sel475","sel476","sel477","sel478","sel479","sel480","sel481","sel482","sel483","sel484","sel485","sel486","sel487","sel488","sel489","sel490","sel491","sel492","sel493","sel494","sel495","sel496","sel497","sel498","sel499","sel500","sel501","sel502","sel503","sel504","sel505","sel506","sel507","sel508","sel509","sel510","sel511","sel512","sel513","sel514","sel515","sel516","sel517","sel518","sel519","sel520","sel521","sel522","sel523","sel524","sel525","sel526","sel527","sel528","sel529","sel530","sel531","sel532","sel533","sel534","sel535","sel536","sel537","sel538","sel539","sel540","sel541","sel542","sel543","sel544","sel545","sel546","sel547","sel548","sel549","sel550","sel551","sel552","sel553","sel554","sel555","sel556","sel557","sel558","sel559","sel560","sel561","sel562","sel563","sel564","sel565","sel566","sel567","sel568","sel569","sel570","sel571","sel572","sel573","sel574","sel575","sel576","sel577","sel578","sel579","sel580","sel581","sel582","sel583","sel584","sel585","sel586","sel587","sel588","sel589","sel590","sel591","sel592","sel593","sel594","sel595","sel596","sel597","sel598","sel599","sel600","sel601","sel602","sel603","sel604","sel605","sel606","sel607","sel608","sel609","sel610","sel611","sel612","sel613","sel614","sel615","sel616","sel617","sel618","sel619","sel620","sel621","sel622","sel623","sel624","sel625","sel626","sel627","sel628","sel629","sel630","sel631","sel632","sel633","sel634","sel635","sel636","sel637","sel638","sel639","sel640","sel641","sel642","sel643","sel644","sel645","sel646","sel647","sel648","sel649","sel650","sel651","sel652","sel653","sel654","sel655","sel656","sel657","sel658","sel659","sel660","sel661","sel662","sel663","sel664","sel665","sel666","sel667","sel668","sel669","sel670","sel671","sel672","sel673","sel674","sel675","sel676","sel677","sel678","sel679","sel680","sel681","sel682","sel683","sel684","sel685","sel686","sel687","sel688","sel689","sel690","sel691","sel692","sel693","sel694","sel695","sel696","sel697","sel698","sel699","sel700","sel701","sel702","sel703","sel704","sel705","sel706","sel707","sel708","sel709","sel710","sel711","sel712","sel713","sel714","sel715","sel716","sel717","sel718","sel719","sel720","sel721","sel722","sel723","sel724","sel725","sel726","sel727","sel728","sel729","sel730","sel731","sel732","sel733","sel734","sel735","sel736","sel737","sel738","sel739","sel740","sel741","sel742","sel743","sel744","sel745","sel746","sel747","sel748","sel749","sel750","sel751","sel752","sel753","sel754","sel755","sel756","sel757","sel758","sel759","sel760","sel761","sel762","sel763","sel764","sel765","sel766","sel767","sel768","sel769","sel770","sel771","sel772","sel773","sel774","sel775","sel776","sel777","sel778","sel779","sel780","sel781","sel782","sel783","sel784","sel785","sel786","sel787","sel788","sel789","sel790","sel791","sel792","sel793","sel794","sel795","sel796","sel797","sel798","sel799","sel800","sel801","sel802","sel803","sel804","sel805","sel806","sel807","sel808","sel809","sel810","sel811","sel812","sel813","sel814","sel815","sel816","sel817","sel818","sel819","sel820","sel821","sel822","sel823","sel824","sel825","sel826","sel827","sel828","sel829","sel830","sel831","sel832","sel833","sel834","sel835","sel836","sel837","sel838","sel839","sel840","sel841","sel842","sel843","sel844","sel845","sel846","sel847","sel848","sel849","sel850","sel851","sel852","sel853","sel854","sel855","sel856","sel857","sel858","sel859","sel860","sel861","sel862","sel863","sel864","sel865","sel866","sel867","sel868","sel869","sel870","sel871","sel872","sel873","sel874","sel875","sel876","sel877","sel878","sel879","sel880","sel881","sel882","sel883","sel884","sel885","sel886","sel887","sel888","sel889","sel890","sel891"]
            fs = 250
        elif dataset == "INCART":
            records = [f"I{i:02d}" for i in range(1, 76)]
            fs = 257
        elif dataset == "LUDB":
            records = [str(i) for i in range(1, 201)]
            fs = 500
        
        for record_id in records:
            try:
                signal, gt, fs = load_signal_and_gt(dataset, record_id)
                _, prob_map = run_resnet(signal, fs, threshold=0.1)
                
                from scipy.signal import find_peaks
                resnet_peaks, _ = find_peaks(prob_map, height=0.3, distance=int(fs*0.25))
                
                tol = int(fs * 0.075)
                matched_gt, matched_pred, unmatched_gt, unmatched_pred = match_peaks(gt, resnet_peaks, tol)
                
                # Compute per-GT localization error (in samples)
                for i in range(len(matched_gt)):
                    error = abs(matched_gt[i] - matched_pred[i])
                    error_ms = error / fs * 1000
                    all_errors.append({
                        'record': record_id,
                        'gt_pos': int(matched_gt[i]),
                        'pred_pos': int(matched_pred[i]),
                        'error_samples': int(error),
                        'error_ms': round(error_ms, 1),
                        'gt_val': float(signal[min(int(matched_gt[i]), len(signal)-1)]),
                        'pred_val': float(signal[min(int(matched_pred[i]), len(signal)-1)]),
                    })
                
                for g in unmatched_gt:
                    all_errors.append({
                        'record': record_id,
                        'gt_pos': int(g),
                        'pred_pos': -1,
                        'error_samples': -1,
                        'error_ms': -1,
                        'gt_val': float(signal[min(int(g), len(signal)-1)]),
                        'pred_val': 0,
                    })
            except Exception as e:
                pass
        
        # Sort by error (misses first, then by error descending)
        misses = [e for e in all_errors if e['error_samples'] == -1]
        hits = [e for e in all_errors if e['error_samples'] != -1]
        hits.sort(key=lambda x: x['error_samples'], reverse=True)
        top50 = misses[:50] + hits[:max(0, 50-len(misses))]
        
        html_parts.append(f"<div class='stats'>Total matched beats: {len(hits)} | Misses: {len(misses)}</div>")
        
        # Plot top 50 errors
        for rank, err in enumerate(top50[:20]):  # Plot top 20 for space
            rid = err['record']
            try:
                signal, gt, fs = load_signal_and_gt(dataset, rid)
                _, prob_map = run_resnet(signal, fs, threshold=0.1)
            except:
                continue
            
            gt_pos = err['gt_pos']
            pred_pos = err['pred_pos']
            
            # Extract ±500ms window around the GT position
            margin = int(fs * 0.5)
            start = max(0, gt_pos - margin)
            end = min(len(signal), gt_pos + margin)
            t = np.arange(start, end) / fs
            sig_window = signal[start:end]
            prob_window = prob_map[start:end]
            
            fig = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.05,
                subplot_titles=[
                    f"Error: {err['error_ms']}ms | Record {rid} | Beat {rank+1}",
                    "Probability Map"
                ]
            )
            
            # ECG
            fig.add_trace(go.Scatter(x=t, y=sig_window, mode='lines', line=dict(width=0.8, color='#2196F3'), name='ECG'), row=1, col=1)
            
            # GT marker
            gt_t = gt_pos / fs
            fig.add_vline(x=gt_t, line_dash="solid", line_color="red", line_width=2, row=1, col=1)
            fig.add_trace(go.Scatter(x=[gt_t], y=[signal[min(gt_pos, len(signal)-1)]], mode='markers', marker=dict(symbol='triangle-up', size=12, color='red'), name='GT'), row=1, col=1)
            
            # Pred marker
            if pred_pos >= 0:
                pred_t = pred_pos / fs
                fig.add_vline(x=pred_t, line_dash="dash", line_color="purple", line_width=2, row=1, col=1)
                fig.add_trace(go.Scatter(x=[pred_t], y=[signal[min(pred_pos, len(signal)-1)]], mode='markers', marker=dict(symbol='x', size=12, color='purple'), name='ResNet'), row=1, col=1)
            else:
                html_parts[0]  # just to track misses
            
            # Probability map
            fig.add_trace(go.Scatter(x=t, y=prob_window, mode='lines', line=dict(width=1, color='#9C27B0'), name='Prob'), row=2, col=1)
            fig.add_hline(y=0.3, line_dash="dash", line_color="gray", row=2, col=1)
            if pred_pos >= 0 and start <= pred_pos < end:
                fig.add_trace(go.Scatter(x=[pred_t], y=[prob_map[min(pred_pos, len(prob_map)-1)]], mode='markers', marker=dict(symbol='x', size=10, color='purple'), showlegend=False), row=2, col=1)
            
            fig.update_layout(height=500, template="plotly_white", showlegend=True)
            
            if err['error_samples'] == -1:
                err_label = "MISS"
            else:
                err_label = f"{err['error_ms']}ms"
            
            html_parts.append(f"""
<div class='record-card'>
<h3>#{rank+1} | Record {rid} | Error: {err_label}</h3>
<div class='plot-container' id='err_{dataset}_{rid}_{rank}'></div>
<script>Plotly.newPlot('err_{dataset}_{rid}_{rank}', {fig.to_json()}.data, {fig.to_json()}.layout);</script>
</div>
""")
    
    html_parts.append("</body></html>")
    
    html_path = os.path.join(OUT_DIR, "audit_vis_002_localization_errors.html")
    with open(html_path, 'w') as f:
        f.write('\n'.join(html_parts))
    print(f"Saved: {html_path}")

# ── Main ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    generate_vis_001()
    generate_vis_002()
    print("\nDone.")
