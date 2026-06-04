#!/usr/bin/env python3
"""
AUDIT-QTDB-001B: Visual Inspection
Diagnostic plots for QTDB's worst records — full trace + zoomed views.
"""
import sys, os, json, gc
sys.path.insert(0, '/home/workspace/nexus/assisted-projects/multi-ecg')

import numpy as np
import torch
from scipy.signal import find_peaks as _find_peaks
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.models.rpeak_detector import RPeakDetector
from src.data.datasets.qtdb_loader import load_record as load_qtdb
from src.data.patient_split import PatientLevelRandom

CKPT_PATH = "/home/workspace/nexus/assisted-projects/multi-ecg/checkpoints/rpeak_unified_resnet_random_offset.pt"
OUT_DIR = "/home/workspace/nexus/assisted-projects/multi-ecg/results/audit_qtdb_001"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WINDOW_SIZE = 256
STRIDE = 4
FS = 250

WORST_RECORDS = ["sel40", "sel48", "sel49", "sele0110", "sele0114", "sele0136"]

QTDB_RECORDS = sorted([f.replace('.hea', '')
    for f in os.listdir("/home/workspace/nexus/assisted-projects/multi-ecg/database/qtdb")
    if f.endswith('.hea')])


def get_test_records():
    records = []
    for rid in QTDB_RECORDS:
        try:
            r = load_qtdb(rid)
            if r.r_peaks and any(len(v) > 0 for v in r.r_peaks.values()):
                records.append(r)
        except Exception:
            pass
    patient_ids = [r.record_id for r in records]
    strategy = PatientLevelRandom(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42)
    splits = strategy.split(patient_ids, patient_ids)
    id_set = {r.record_id: r for r in records}
    return [id_set[rid] for rid in splits['test'] if rid in id_set]


def sliding_window_inference(signal, model, threshold=0.3):
    n = len(signal)
    starts = list(range(0, n - WINDOW_SIZE + 1, STRIDE))
    out = np.zeros(n, dtype=np.float32)
    wt = np.zeros(n, dtype=np.float32)
    wins = []
    for s in starts:
        w = signal[s:s + WINDOW_SIZE].astype(np.float32)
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
                    out[s:s + WINDOW_SIZE] += preds[j]
                    wt[s:s + WINDOW_SIZE] += 1
    wt[wt == 0] = 1
    out /= wt
    peaks, _ = _find_peaks(out, height=threshold, distance=int(FS * 0.25))
    return peaks, out


def calc_f1(detected, true, tol):
    tp, used = 0, set()
    for d in detected:
        for t_idx, t in enumerate(true):
            if t_idx not in used and abs(d - t) <= tol:
                tp += 1; used.add(t_idx); break
    fp = len(detected) - tp
    fn = len(true) - tp
    return tp, fp, fn


def make_plots(rec, gt_peaks, pred_peaks, tp_idx, fp_indices, fn_indices, record_id):
    sig = rec.signal[rec.metadata.lead_names.index(rec.metadata.primary_lead)]
    tol = int(FS * 0.075)

    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=[
            f"{record_id} — Full Recording ({len(sig)/FS:.0f}s)",
            f"{record_id} — Worst 10s Segment",
            f"{record_id} — Second Worst 10s Segment",
        ],
        vertical_spacing=0.08,
        row_heights=[0.35, 0.325, 0.325],
    )

    time_full = np.arange(len(sig)) / FS

    # Full recording
    fig.add_trace(go.Scatter(
        x=time_full, y=sig, mode='lines', name='ECG',
        line=dict(width=0.5, color='#333'), showlegend=True,
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=gt_peaks / FS, y=sig[gt_peaks], mode='markers', name='GT',
        marker=dict(size=4, color='blue', symbol='diamond'),
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=pred_peaks / FS, y=sig[pred_peaks], mode='markers', name='Pred',
        marker=dict(size=4, color='red', symbol='x'),
    ), row=1, col=1)

    # Find worst 10s segments
    segments = []
    for fn_sample in fn_indices:
        center = fn_sample
        s = max(0, center - FS * 5)
        e = min(len(sig), center + FS * 5)
        n_fn_in_seg = sum(1 for f in fn_indices if s <= f <= e)
        n_fp_in_seg = sum(1 for f in fp_indices if s <= f <= e)
        segments.append((s, e, -(n_fn_in_seg + n_fp_in_seg), "fn"))

    for fp_sample in fp_indices:
        center = fp_sample
        s = max(0, center - FS * 5)
        e = min(len(sig), center + FS * 5)
        n_fn_in_seg = sum(1 for f in fn_indices if s <= f <= e)
        n_fp_in_seg = sum(1 for f in fp_indices if s <= f <= e)
        segments.append((s, e, -(n_fn_in_seg + n_fp_in_seg), "fp"))

    segments.sort(key=lambda x: x[2])

    for row_idx, seg in enumerate(segments[:2], start=2):
        s, e, _, _ = seg
        t_seg = np.arange(s, e) / FS
        seg_sig = sig[s:e]

        fig.add_trace(go.Scatter(
            x=t_seg, y=seg_sig, mode='lines', name=f'ECG (zoom)',
            line=dict(width=0.8, color='#333'), showlegend=(row_idx == 2),
        ), row=row_idx, col=1)

        # TP (green)
        tp_in_seg = gt_peaks[(gt_peaks >= s) & (gt_peaks < e)]
        fig.add_trace(go.Scatter(
            x=tp_in_seg / FS, y=sig[tp_in_seg], mode='markers', name='TP',
            marker=dict(size=8, color='green', symbol='circle'),
            showlegend=(row_idx == 2),
        ), row=row_idx, col=1)

        # FP (red)
        fp_in_seg = pred_peaks[(pred_peaks >= s) & (pred_peaks < e)]
        fp_not_tp = [p for p in fp_in_seg if not any(abs(p - t) <= tol for t in gt_peaks)]
        if fp_not_tp:
            fp_arr = np.array(fp_not_tp)
            fig.add_trace(go.Scatter(
                x=fp_arr / FS, y=sig[fp_arr], mode='markers', name='FP',
                marker=dict(size=10, color='red', symbol='x'),
                showlegend=(row_idx == 2),
            ), row=row_idx, col=1)

        # FN (orange)
        fn_in_seg = [f for f in fn_indices if s <= f < e]
        if fn_in_seg:
            fn_arr = np.array(fn_in_seg)
            fig.add_trace(go.Scatter(
                x=fn_arr / FS, y=sig[fn_arr], mode='markers', name='FN',
                marker=dict(size=10, color='orange', symbol='triangle-down'),
                showlegend=(row_idx == 2),
            ), row=row_idx, col=1)

    fig.update_layout(
        height=1200, width=1400,
        title_text=f"AUDIT-QTDB-001B: {record_id}",
        template='plotly_white',
    )
    for i in range(1, 4):
        fig.update_xaxes(title_text="Time (s)" if i == 3 else "", row=i, col=1)
        fig.update_yaxes(title_text="Amplitude" if i == 2 else "", row=i, col=1)

    return fig


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 70, flush=True)
    print("AUDIT-QTDB-001B: Visual Inspection", flush=True)
    print("=" * 70, flush=True)

    # Load model
    model = RPeakDetector(encoder="resnet").to(DEVICE)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True))
    model.eval()

    # Get test records
    test_recs = get_test_records()
    test_dict = {r.record_id: r for r in test_recs}

    findings = {}

    for record_id in WORST_RECORDS:
        print(f"\n── {record_id} ──", flush=True)
        if record_id not in test_dict:
            print(f"  SKIP: not in test split", flush=True)
            continue

        rec = test_dict[record_id]
        sig = rec.signal[rec.metadata.lead_names.index(rec.metadata.primary_lead)]
        gt = np.array(rec.r_peaks[rec.metadata.primary_lead])

        # Inference
        pred_peaks, prob_signal = sliding_window_inference(sig, model, threshold=0.3)

        # Match
        tol = int(FS * 0.075)
        tp, fp, fn = calc_f1(pred_peaks, gt, tol)

        tp_set = set()
        for d in pred_peaks:
            for t_idx, t in enumerate(gt):
                if t_idx not in tp_set and abs(d - t) <= tol:
                    tp_set.add(t_idx)
                    break

        gt_tp = gt[list(tp_set)]
        gt_fn_idx = [gt[i] for i in range(len(gt)) if i not in tp_set]
        fp_idx = [p for p in pred_peaks if not any(abs(p - t) <= tol for t in gt)]

        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0

        print(f"  GT: {len(gt)} peaks, Pred: {len(pred_peaks)} peaks", flush=True)
        print(f"  TP={tp} FP={fp} FN={fn} F1={f1:.4f} P={p:.4f} R={r:.4f}", flush=True)

        findings[record_id] = {
            "n_gt": len(gt), "n_pred": len(pred_peaks),
            "tp": tp, "fp": fp, "fn": fn,
            "f1": round(f1, 4), "precision": round(p, 4), "recall": round(r, 4),
            "gt_source": ".atr" if rec.availability.has_beat_labels else ".man",
        }

        # Generate plot
        fig = make_plots(rec, gt, pred_peaks, gt_tp, np.array(fp_idx), np.array(gt_fn_idx), record_id)
        fig.write_html(os.path.join(OUT_DIR, f"{record_id}.html"), include_plotlyjs='cdn')
        print(f"  Saved: {record_id}.html", flush=True)

        gc.collect()

    # Summary
    print(f"\n{'='*70}", flush=True)
    print("FINDINGS SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)
    for rid, f in findings.items():
        print(f"  {rid}: GT={f['n_gt']} Pred={f['n_pred']} "
              f"TP={f['tp']} FP={f['fp']} FN={f['fn']} "
              f"F1={f['f1']:.4f} ({f['gt_source']})", flush=True)

    json_path = os.path.join(OUT_DIR, "findings.json")
    with open(json_path, 'w') as f:
        json.dump(findings, f, indent=2)
    print(f"\n  Findings: {json_path}", flush=True)


if __name__ == "__main__":
    main()
