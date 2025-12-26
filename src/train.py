"""
Professional training script with run tracking, CSV logging, and integrity checks
"""
import os
import sys
import time
import json
import csv
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import pandas as pd
import yaml

# Limit GPU memory usage to 90% to prevent laptop shutdown
torch.cuda.set_per_process_memory_fraction(0.9)

from config import (
    MODELS_DIR, LOGS_DIR, config,
    LEARNING_RATE, EPOCHS, EARLY_STOPPING_PATIENCE,
    RANDOM_SEED, MIXED_PRECISION, LR_REDUCTION_PATIENCE, LR_REDUCTION_FACTOR,
    OPTIMIZER_TYPE, WEIGHT_DECAY, MOMENTUM,
    generate_run_name, get_run_dir
)
from data_loader import get_data_loaders
from models import get_model
from dataset_utils import check_dataset_integrity, compute_dataset_statistics
from logger import MetricsLogger, save_experiment_info


def set_seed(seed: int = RANDOM_SEED):
    """Set random seed for reproducibility"""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_optimizer(model, optimizer_type: str, lr: float):
    """
    Get optimizer based on config
    
    Args:
        model: Model to optimize
        optimizer_type: Type of optimizer (adam, sgd, adamw)
        lr: Learning rate
    
    Returns:
        Optimizer instance
    """
    if optimizer_type.lower() == 'adam':
        return optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    elif optimizer_type.lower() == 'sgd':
        return optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    elif optimizer_type.lower() == 'adamw':
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_type}")


def train_epoch(model, dataloader, criterion, optimizer, device, use_amp=False, scaler=None):
    """Train for one epoch with optional mixed precision"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        # Mixed precision training
        if use_amp and scaler is not None:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{running_loss / (pbar.n + 1):.4f}',
            'acc': f'{100. * correct / total:.2f}%'
        })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """Validate model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validation")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{running_loss / (pbar.n + 1):.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def train_model(model_name: str = None, run_name: str = None, 
                check_integrity: bool = True, compute_stats: bool = True):
    """
    Professional training with experiment tracking
    
    Args:
        model_name: Model architecture (if None, uses config default)
        run_name: Custom run name (if None, auto-generates)
        check_integrity: Whether to check dataset integrity before training
        compute_stats: Whether to compute dataset statistics
    """
    # Set seed
    set_seed()
    
    # Model name
    if model_name is None:
        model_name = config['model']['architecture']
    
    # Generate run name
    if run_name is None:
        run_name = generate_run_name(model_name)
    
    print("\n" + "=" * 80)
    print(f"STARTING TRAINING RUN: {run_name}")
    print("=" * 80)
    
    # Dataset integrity check
    if check_integrity:
        print("\n Running dataset integrity check...")
        stats = check_dataset_integrity(verbose=True)
        
        # Check for corrupted files
        total_corrupted = sum(len(s['corrupted']) for s in stats.values())
        if total_corrupted > 0:
            print(f"\n  WARNING: Found {total_corrupted} corrupted images!")
            response = input("Continue training anyway? (y/n): ")
            if response.lower() != 'y':
                print("Aborting training.")
                return None
    
    # Compute/load dataset statistics
    if compute_stats:
        print("\n Computing dataset statistics...")
        compute_dataset_statistics(save=True)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
    
    # Create run directory
    run_dir = get_run_dir(run_name, MODELS_DIR)
    log_dir = get_run_dir(run_name, LOGS_DIR)
    
    print(f"\n Run directory: {run_dir}")
    print(f" Log directory: {log_dir}")
    
    # Save experiment info
    exp_config = {
        'model_name': model_name,
        'batch_size': config['training']['batch_size'],
        'learning_rate': config['training']['learning_rate'],
        'epochs': config['training']['epochs'],
        'optimizer': config['optimizer']['type'],
        'seed': RANDOM_SEED,
        'mixed_precision': MIXED_PRECISION,
        'device': str(device),
    }
    save_experiment_info(run_dir, model_name, exp_config)
    
    # Save full config
    config_save_path = run_dir / "full_config.yaml"
    with open(config_save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    # Initialize logger
    metrics_logger = MetricsLogger(log_dir)
    metrics_logger.save_config(exp_config)
    
    # Data loaders
    print("\n Loading data...")
    train_loader, val_loader, test_loader = get_data_loaders(
        batch_size=config['training']['batch_size']
    )
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Test batches: {len(test_loader)}")
    
    # Model
    print(f"\n  Creating {model_name} model...")
    pretrained = config['model']['pretrained'] if model_name != 'custom_cnn' else False
    model = get_model(model_name, pretrained=pretrained)
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = get_optimizer(model, OPTIMIZER_TYPE, config['training']['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', 
        patience=LR_REDUCTION_PATIENCE, 
        factor=LR_REDUCTION_FACTOR
    )
    
    # Mixed precision scaler
    scaler = GradScaler() if MIXED_PRECISION and device.type == 'cuda' else None
    
    # TensorBoard
    writer = SummaryWriter(log_dir)
    
    # Training loop
    best_val_acc = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    
    print(f"\n Starting training for {config['training']['epochs']} epochs...")
    print("=" * 80 + "\n")
    
    start_time = time.time()
    
    for epoch in range(config['training']['epochs']):
        epoch_start = time.time()
        
        print(f"Epoch {epoch + 1}/{config['training']['epochs']}")
        print("-" * 80)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device,
            use_amp=MIXED_PRECISION, scaler=scaler
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Epoch time
        epoch_time = time.time() - epoch_start
        
        # Logging
        print(f"\n Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f" Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        print(f"⏱  Learning Rate: {current_lr:.6f} | Epoch Time: {epoch_time:.1f}s")
        
        # Log to CSV
        metrics_logger.log_epoch(epoch + 1, train_loss, train_acc, val_loss, val_acc, current_lr)
        
        # TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Accuracy/val', val_acc, epoch)
        writer.add_scalar('Learning_Rate', current_lr, epoch)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            epochs_no_improve = 0
            
            checkpoint = {
                'epoch': epoch + 1,
                'model_name': model_name,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'config': exp_config,
                'run_name': run_name,
            }
            
            save_path = run_dir / f"{model_name}_best.pth"
            torch.save(checkpoint, save_path)
            print(f" Saved best model (val_acc: {val_acc:.2f}%)")
        else:
            epochs_no_improve += 1
        
        print()
        
        # Early stopping
        if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
            print(f" Early stopping triggered after {epoch + 1} epochs")
            print(f"   Best validation accuracy: {best_val_acc:.2f}% at epoch {best_epoch}")
            break
    
    # Training complete
    total_time = time.time() - start_time
    
    writer.close()
    
    # Plot training curves
    metrics_logger.plot_training_curves()
    
    # Save summary
    summary = metrics_logger.save_summary(
        best_epoch, best_val_acc, epoch + 1, total_params, model_name
    )
    
    print("\n" + "=" * 80)
    print(" TRAINING COMPLETE!")
    print("=" * 80)
    print(f"Best validation accuracy: {best_val_acc:.2f}% at epoch {best_epoch}")
    print(f"Total training time: {total_time / 60:.1f} minutes")
    print(f"Model saved to: {save_path}")
    print(f"Logs saved to: {log_dir}")
    print(f"Metrics CSV: {metrics_logger.metrics_file}")
    print("=" * 80 + "\n")
    
    return model, summary


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Ranjana Script model")
    parser.add_argument('--model', type=str, default=None,
                       choices=['custom_cnn', 'vgg16', 'resnet18', 'resnet34', 'resnet50', 
                               'efficientnet_b0', 'efficientnet_b1'],
                       help='Model architecture (default: from config.yaml)')
    parser.add_argument('--run-name', type=str, default=None,
                       help='Custom run name (default: auto-generated)')
    parser.add_argument('--no-integrity-check', action='store_true',
                       help='Skip dataset integrity check')
    parser.add_argument('--no-stats', action='store_true',
                       help='Skip dataset statistics computation')
    
    args = parser.parse_args()
    
    train_model(
        model_name=args.model,
        run_name=args.run_name,
        check_integrity=not args.no_integrity_check,
        compute_stats=not args.no_stats
    )
