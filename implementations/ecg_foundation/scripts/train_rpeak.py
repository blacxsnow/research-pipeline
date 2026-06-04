from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import json
import os
from pathlib import Path

from src.models.rpeak_detector import RPeakDetector
from src.training.rpeak_training import (
    RPeakDataset,
    compute_loss,
    compute_metrics,
)
from src.data.datasets.mitdb_loader import load_record as load_mitdb
from src.data.datasets.ludb_loader import load_record as load_ludb
from src.data.datasets.qtdb_loader import load_record as load_qtdb
from src.data.datasets.incart_loader import load_record as load_incart
from src.data.patient_split import PatientLevelRandom


def train_epoch(model, dataloader, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    n_batches = 0
    
    for batch_idx, (signals, targets) in enumerate(dataloader):
        signals = signals.to(device)
        targets = targets.to(device)
        
        predictions = model(signals)
        loss = compute_loss(predictions, targets)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches


def evaluate(model, dataloader, device, fs=360):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for signals, targets in dataloader:
            signals = signals.to(device)
            targets = targets.to(device)
            
            predictions = model(signals)
            loss = compute_loss(predictions, targets)
            
            total_loss += loss.item()
            all_preds.append(predictions.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    
    # Concatenate all predictions
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    # Compute metrics
    metrics = compute_metrics(all_preds[:, 0, :], all_targets[:, 0, :], fs=fs)
    metrics['loss'] = total_loss / len(dataloader)
    
    return metrics


def train_on_dataset(
    dataset_name: str,
    load_fn,
    record_ids: list[str],
    device: torch.device,
    output_dir: str = "checkpoints",
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    window_size: int = 256,
):
    """Train R-peak detector on a single dataset."""
    print(f"\n{'='*60}")
    print(f"Training on {dataset_name}")
    print(f"{'='*60}")
    
    # Load records
    print(f"Loading {len(record_ids)} records...")
    records = [load_fn(rid) for rid in record_ids]
    
    # Get sampling rate
    fs = records[0].sampling_rate
    
    # Split by patient (if applicable)
    if dataset_name in ['MITDB', 'QTDB', 'INCART']:
        # Extract patient IDs from record IDs
        patient_ids = [rid.split('/')[0] for rid in record_ids]
        strategy = PatientLevelRandom(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        splits = strategy.split(record_ids, patient_ids)
        
        train_records = [load_fn(rid) for rid in splits['train']]
        val_records = [load_fn(rid) for rid in splits['val']]
    else:
        # LUDB: no multi-record patients
        n_train = int(len(records) * 0.7)
        n_val = int(len(records) * 0.15)
        train_records = records[:n_train]
        val_records = records[n_train:n_train+n_val]
    
    print(f"Train: {len(train_records)} records, Val: {len(val_records)} records")
    
    # Create datasets
    train_dataset = RPeakDataset(train_records, window_size=window_size, augment=True)
    val_dataset = RPeakDataset(val_records, window_size=window_size, augment=False)
    
    print(f"Train: {len(train_dataset)} windows, Val: {len(val_dataset)} windows")
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    model = RPeakDetector(in_channels=1, hidden_dim=32, encoder="resnet", n_blocks=4).to(device)
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    history = []
    
    for epoch in range(epochs):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, device)
        
        # Validate
        val_metrics = evaluate(model, val_loader, device, fs=fs)
        
        # Scheduler
        scheduler.step(val_metrics['loss'])
        
        # Early stopping
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            patience_counter = 0
            
            # Save best model
            os.makedirs(output_dir, exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'val_loss': val_metrics['loss'],
                'val_f1': val_metrics['f1'],
            }, os.path.join(output_dir, f'{dataset_name}_best.pt'))
        else:
            patience_counter += 1
        
        # Log
        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_metrics['loss'],
            'val_precision': val_metrics['precision'],
            'val_recall': val_metrics['recall'],
            'val_f1': val_metrics['f1'],
        })
        
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch:3d}: train_loss={train_loss:.4f}, val_loss={val_metrics['loss']:.4f}, "
                  f"val_f1={val_metrics['f1']:.3f}")
        
        if patience_counter >= 10:
            print(f"Early stopping at epoch {epoch}")
            break
    
    # Load best model and evaluate
    checkpoint = torch.load(os.path.join(output_dir, f'{dataset_name}_best.pt'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    final_metrics = evaluate(model, val_loader, device, fs=fs)
    print(f"\nFinal: val_loss={final_metrics['loss']:.4f}, val_f1={final_metrics['f1']:.3f}")
    
    return final_metrics, history


def main():
    """Main training script."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Dataset configurations
    datasets = {
        'MITDB': {
            'load_fn': load_mitdb,
            'records': [f"{i}" for i in [100,101,102,103,104,105,106,107,108,109,
                                          111,112,113,114,115,116,117,118,119,
                                          121,122,123,124,200,201,202,203,205,
                                          207,208,209,210,212,213,214,215,217,
                                          219,220,221,222,223,228,230,231,232,233,234]],
        },
        'LUDB': {
            'load_fn': load_ludb,
            'records': [str(i) for i in range(1, 201)],
        },
        'QTDB': {
            'load_fn': load_qtdb,
            'records': [f"sel{i}" for i in [100,102,103,104,106,107,108,109,111,112,
                                             114,115,116,117,121,122,123,124,201,202,
                                             203,207,208,209,210,212,213,214,215,217,
                                             219,220,221,222,223,228,230,231,232,233,
                                             234,802,803,804,805,806,807,808,809,810,
                                             811,812,820,821,822,823,824,825,826,827,
                                             828,829,840,841,842,843,844,845,846,847,
                                             848,849,850,851,852,853,854,855,856,857,
                                             858,859,860,861,862,863,864,865,866,867,
                                             868,869,870,871,872,873,874,875,876,877,
                                             878,879,880,881,882,883,884,885,886,887,
                                             888,889,890,891]],
        },
        'INCART': {
            'load_fn': load_incart,
            'records': [f"I{i:02d}" for i in range(1, 76)],
        },
    }
    
    # Results
    all_results = {}
    
    # Train on each dataset
    for dataset_name, config in datasets.items():
        try:
            metrics, history = train_on_dataset(
                dataset_name=dataset_name,
                load_fn=config['load_fn'],
                record_ids=config['records'][:10],  # Use subset for quick testing
                device=device,
                output_dir=f"checkpoints/{dataset_name}",
                epochs=20,  # Reduced for quick testing
            )
            all_results[dataset_name] = metrics
        except Exception as e:
            print(f"Error training on {dataset_name}: {e}")
            all_results[dataset_name] = {'error': str(e)}
    
    # Save results
    with open('training_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\n" + "="*60)
    print("Training Complete")
    print("="*60)
    for dataset, metrics in all_results.items():
        if 'error' not in metrics:
            print(f"{dataset}: F1={metrics['f1']:.3f}, Precision={metrics['precision']:.3f}, Recall={metrics['recall']:.3f}")
        else:
            print(f"{dataset}: ERROR - {metrics['error']}")


if __name__ == '__main__':
    main()
