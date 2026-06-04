from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Optional

from src.data.ecg_record import ECGRecord
from src.training.target_generator import RPeakTargetConfig, TargetGenerator


class RPeakDataset(Dataset):
    """Dataset for R-peak detection training."""
    
    def __init__(
        self,
        records: list[ECGRecord],
        window_size: int = 256,
        lead_name: Optional[str] = None,
        target_config: Optional[RPeakTargetConfig] = None,
        augment: bool = False,
        random_offset: bool = False,
    ):
        self.records = records
        self.window_size = window_size
        self.lead_name = lead_name
        self.target_config = target_config or RPeakTargetConfig(
            method="gaussian",
            sigma_ms=20,
            kernel_radius_ms=60,
        )
        self.target_gen = TargetGenerator()
        self.augment = augment
        self.random_offset = random_offset
        
        # Pre-compute windows and targets
        self.windows = []
        self.targets = []
        self._prepare_data()
    
    def _prepare_data(self):
        """Extract windows with R-peaks at random or centered positions."""
        for record in self.records:
            # Get lead index
            if self.lead_name:
                lead_idx = record.metadata.lead_names.index(self.lead_name)
            else:
                lead_idx = record.metadata.lead_names.index(record.metadata.primary_lead)
            
            signal = record.signal[lead_idx]
            fs = record.sampling_rate
            
            # Get R-peaks
            if record.r_peaks and record.metadata.primary_lead in record.r_peaks:
                r_peaks = record.r_peaks[record.metadata.primary_lead]
            else:
                continue
            
            margin = self.window_size // 8  # 32 samples margin
            
            # Positive windows
            for peak in r_peaks:
                if self.random_offset:
                    # R-peak at random position within window
                    peak_pos = np.random.randint(margin, self.window_size - margin)
                else:
                    # R-peak at center (legacy behavior)
                    peak_pos = self.window_size // 2
                
                start = peak - peak_pos
                end = start + self.window_size
                
                if start < 0 or end >= len(signal):
                    continue
                
                window = signal[start:end].copy()
                target = self.target_gen.r_peak_map(
                    np.array([peak_pos]),
                    self.window_size,
                    fs,
                    self.target_config,
                )[0]
                
                self.windows.append(window.astype(np.float32))
                self.targets.append(target.astype(np.float32))
            
            # Negative windows (random positions without R-peaks)
            n_negatives = len(r_peaks) // 2
            for _ in range(n_negatives):
                pos = np.random.randint(self.window_size // 2, len(signal) - self.window_size // 2)
                
                nearby_peaks = r_peaks[
                    (r_peaks >= pos - self.window_size // 4) & 
                    (r_peaks < pos + self.window_size // 4)
                ]
                if len(nearby_peaks) > 0:
                    continue
                
                start = pos - self.window_size // 2
                end = pos + self.window_size // 2
                
                window = signal[start:end].copy()
                target = np.zeros(self.window_size, dtype=np.float32)
                
                self.windows.append(window)
                self.targets.append(target)
    
    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, idx):
        window = self.windows[idx]
        target = self.targets[idx]
        
        # Augmentation
        if self.augment:
            # Add Gaussian noise
            if np.random.random() < 0.5:
                noise = np.random.normal(0, 0.01, window.shape)
                window = window + noise
            
            # Random time shift
            if np.random.random() < 0.5:
                shift = np.random.randint(-10, 10)
                window = np.roll(window, shift)
                target = np.roll(target, shift)
        
        # Normalize
        mean = window.mean()
        std = window.std() + 1e-8
        window = (window - mean) / std
        
        # Reshape for model: (1, window_size)
        window = window[np.newaxis, :]
        
        return (
            torch.from_numpy(window).float(),
            torch.from_numpy(target[np.newaxis, :]).float(),
        )


def compute_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Compute weighted BCE loss for R-peak detection."""
    weight = torch.ones_like(targets)
    weight[targets > 0.5] = pos_weight
    
    loss = nn.functional.binary_cross_entropy(
        predictions, targets, weight=weight
    )
    return loss


def compute_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
    tolerance_ms: float = 75.0,
    fs: int = 360,
) -> dict[str, float]:
    """Compute precision, recall, F1 with tolerance."""
    tolerance_samples = int(tolerance_ms * fs / 1000)
    
    # Flatten if 2D
    if predictions.ndim > 1:
        predictions = predictions.flatten()
    if targets.ndim > 1:
        targets = targets.flatten()
    
    # Find peaks in predictions
    pred_peaks = []
    for i in range(1, len(predictions) - 1):
        if (predictions[i] > threshold and 
            predictions[i] > predictions[i-1] and 
            predictions[i] > predictions[i+1]):
            pred_peaks.append(i)
    
    # Find peaks in targets
    true_peaks = []
    for i in range(1, len(targets) - 1):
        if (targets[i] > 0.5 and 
            targets[i] > targets[i-1] and 
            targets[i] > targets[i+1]):
            true_peaks.append(i)
    
    # Match predictions to ground truth
    tp = 0
    matched_true = set()
    
    for pred in pred_peaks:
        for i, true in enumerate(true_peaks):
            if i not in matched_true and abs(pred - true) <= tolerance_samples:
                tp += 1
                matched_true.add(i)
                break
    
    fp = len(pred_peaks) - tp
    fn = len(true_peaks) - tp
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'fn': fn,
    }
