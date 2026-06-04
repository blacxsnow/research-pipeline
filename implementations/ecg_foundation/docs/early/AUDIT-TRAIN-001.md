# AUDIT-TRAIN-001: R-Peak Detection Training Strategy

## Objective

Document the training strategy for CNN + R-Peak Head before implementation.

## 1. Input Shape Strategy

### Fixed-Length Windows

All inputs will be **fixed-length windows** centered on candidate positions:

```
Input shape: (n_leads, window_size)
```

### Window Size

| Dataset | FS | R-peak width | Window (256 samples) | Window (512 samples) |
|---------|-----|--------------|----------------------|----------------------|
| MITDB | 360 Hz | ~36-43 samples | 711ms | 1422ms |
| LUDB | 500 Hz | ~50 samples | 512ms | 1024ms |
| QTDB | 250 Hz | ~25 samples | 1024ms | 2048ms |
| INCART | 257 Hz | ~26 samples | 996ms | 1992ms |

**Selected**: `window_size = 256` samples

**Rationale**:
- Captures full QRS complex (80-120ms)
- Provides sufficient context for R-peak localization
- Balanced between temporal resolution and computational cost

## 2. Lead Handling

### Strategy: Lead Selection

Since datasets have different lead counts (2, 12, or 15), we need a consistent approach.

**Option A: Primary Lead Only** (Recommended for MS-9)
- Use primary lead (MLII for MITDB/QTDB, II for LUDB/INCART)
- Input shape: `(1, 256)`
- Simplest approach, proven effective

**Option B: Fixed Lead Set**
- Use 6 standard leads: I, II, III, aVR, aVL, aVF
- Input shape: `(6, 256)`
- More robust, requires lead alignment

**Option C: All Leads**
- Pad/truncate to fixed lead count
- Input shape: `(12, 256)`
- Most information, most complex

**Selected**: Option A (Primary Lead Only) for MS-9

**Rationale**:
- Simplest to implement and debug
- Proven effective in literature
- Can be extended to multi-lead later

## 3. Normalization

### Strategy: Per-Sample Z-Score

```python
def normalize(signal):
    """Z-score normalization per sample."""
    mean = signal.mean()
    std = signal.std() + 1e-8
    return (signal - mean) / std
```

**Rationale**:
- Handles different ADC gains across datasets
- Invariant to signal amplitude variations
- Standard approach in ECG literature

### Alternative: Min-Max Normalization

```python
def normalize_minmax(signal):
    """Min-max normalization to [0, 1]."""
    min_val = signal.min()
    max_val = signal.max()
    return (signal - min_val) / (max_val - min_val + 1e-8)
```

**Not recommended**: Sensitive to outliers (e.g., noise spikes).

## 4. Target Generation

### Strategy: Gaussian Peak Maps

From `RPeakTargetConfig`:

```python
config = RPeakTargetConfig(
    method="gaussian",
    sigma_ms=20,      # ~7 samples at 360Hz
    kernel_radius_ms=60,  # ~22 samples at 360Hz
)
```

**Target shape**: `(1, 256)` — same as input window

### Target Generation Process

1. For each R-peak at position `p`:
   - Create Gaussian centered at `p` with `sigma = 20ms`
   - Kernel radius: `60ms` (3σ rule)
2. For multiple R-peaks in window:
   - Sum individual Gaussians (overlap handling)
3. Clip to [0, 1] range

### Visual Example

```
Input:    [baseline noise] [QRS complex] [baseline noise]
Target:   [0.0 ... 0.0] [0.2 0.5 1.0 0.5 0.2] [0.0 ... 0.0]
                         ^ R-peak at center
```

## 5. Loss Function

### Strategy: Weighted BCE Loss

```python
loss = BCELoss(pos_weight=10.0)  # Weight positive class higher
```

**Rationale**:
- R-peaks are sparse (~1% of samples)
- Weighted BCE handles class imbalance
- Smooth gradient for optimization

### Alternative: Focal Loss

```python
def focal_loss(pred, target, gamma=2.0, alpha=0.25):
    """Focal loss for hard example mining."""
    bce = F.binary_cross_entropy(pred, target, reduction='none')
    pt = torch.exp(-bce)
    focal = alpha * (1 - pt) ** gamma * bce
    return focal.mean()
```

**Not recommended for MS-9**: More complex, harder to debug.

## 6. Data Splitting

### Strategy: Patient-Level Split

From `PatientSplitStrategy`:

```python
strategy = PatientLevelRandom(
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42,
)
splits = strategy.split(records, patient_ids)
```

**POLICY-SPLIT-001**: Mandatory for MITDB, QTDB, INCART (multi-record patients).

### Dataset-Specific Splits

| Dataset | Patients | Multi-record | Strategy |
|---------|----------|--------------|----------|
| MITDB | 47 | 1 (patient 102) | PatientLevelRandom |
| LUDB | 200 | 0 | Random split OK |
| QTDB | 105 | 0 | Random split OK |
| INCART | 32 | 0 | Random split OK |

## 7. Training Configuration

### Hyperparameters

```python
config = {
    'batch_size': 32,
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'epochs': 50,
    'patience': 10,  # Early stopping
    'window_size': 256,
    'n_leads': 1,
    'pos_weight': 10.0,
}
```

### Optimizer

```python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-4,
)
```

### Scheduler

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5
)
```

## 8. Evaluation Metrics

### Primary: F1 Score with Tolerance

```python
def compute_metrics(pred_peaks, true_peaks, tolerance_ms=75):
    """Compute precision, recall, F1 with tolerance."""
    tolerance_samples = int(tolerance_ms * fs / 1000)
    
    # Match predictions to ground truth within tolerance
    tp, fp, fn = match_peaks(pred_peaks, true_peaks, tolerance_samples)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return precision, recall, f1
```

### Tolerance Thresholds

| Tolerance | Description | Expected Performance |
|-----------|-------------|---------------------|
| 50ms | Strict | Lower F1, higher precision |
| 75ms | Standard | Balanced |
| 120ms | Relaxed | Higher F1, higher recall |

**Selected**: 75ms (standard tolerance)

## 9. Architecture

### CNN Encoder

```python
class CNNEncoder(nn.Module):
    def __init__(self, in_channels=1, hidden_dim=64):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 32, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(64, hidden_dim, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # x: (batch, 1, 256)
        x = self.relu(self.conv1(x))  # (batch, 32, 256)
        x = self.pool(x)              # (batch, 32, 128)
        x = self.relu(self.conv2(x))  # (batch, 64, 128)
        x = self.pool(x)              # (batch, 64, 64)
        x = self.relu(self.conv3(x))  # (batch, 64, 64)
        return x
```

### R-Peak Head

```python
class RPeakHead(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.conv = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x: (batch, 64, 64)
        x = self.conv(x)      # (batch, 1, 64)
        x = self.sigmoid(x)   # (batch, 1, 64)
        return x
```

### Full Model

```python
class RPeakDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = CNNEncoder(in_channels=1, hidden_dim=64)
        self.head = RPeakHead(hidden_dim=64)
    
    def forward(self, x):
        features = self.encoder(x)
        output = self.head(features)
        return output
```

## 10. Training Loop Pseudocode

```python
for epoch in range(epochs):
    model.train()
    for batch in train_loader:
        signals, targets = batch  # (B, 1, 256), (B, 1, 256)
        
        # Forward pass
        predictions = model(signals)
        loss = criterion(predictions, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # Validation
    model.eval()
    val_loss = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in val_loader:
            signals, targets = batch
            predictions = model(signals)
            val_loss += criterion(predictions, targets)
            all_preds.append(predictions)
            all_targets.append(targets)
    
    # Compute metrics
    precision, recall, f1 = compute_metrics(all_preds, all_targets)
    
    # Early stopping
    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), 'best_model.pt')
    else:
        patience_counter += 1
        if patience_counter >= patience:
            break
```

## Conclusion

The training strategy is:
- **Input**: 256-sample window, single lead (primary)
- **Normalization**: Per-sample z-score
- **Target**: Gaussian peak maps
- **Loss**: Weighted BCE
- **Splitting**: Patient-level (POLICY-SPLIT-001)
- **Evaluation**: F1 with 75ms tolerance

Architecture is ready for implementation.
