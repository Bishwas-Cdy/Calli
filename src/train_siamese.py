"""
Training script for Siamese Network
Branch 2: Similarity scoring
"""
import argparse
import torch
import torch.optim as optim
from pathlib import Path
import time
from datetime import datetime

from config import config, MODELS_DIR, LOGS_DIR
from siamese_network import SiameseNetwork, ContrastiveLoss, count_parameters
from siamese_dataset import get_siamese_data_loaders
from logger import MetricsLogger, save_experiment_info


def set_seed(seed=42):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


def train_epoch(model, dataloader, criterion, optimizer, device, scaler=None):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for img1, img2, labels in dataloader:
        img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        if scaler:
            # Mixed precision training
            with torch.amp.autocast('cuda'):
                emb1, emb2 = model(img1, img2)
                loss = criterion(emb1, emb2, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            emb1, emb2 = model(img1, img2)
            loss = criterion(emb1, emb2, labels)
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item() * img1.size(0)
        
        # Calculate accuracy based on Euclidean distance
        with torch.no_grad():
            distance = torch.nn.functional.pairwise_distance(emb1, emb2)
            # If distance < 0.5, predict similar (0), else dissimilar (1)
            predictions = (distance >= 0.5).float()  # distance >= 0.5 -> dissimilar (1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    
    return epoch_loss, epoch_acc


def validate_epoch(model, dataloader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for img1, img2, labels in dataloader:
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            
            emb1, emb2 = model(img1, img2)
            loss = criterion(emb1, emb2, labels)
            
            running_loss += loss.item() * img1.size(0)
            
            # Calculate accuracy based on Euclidean distance
            distance = torch.nn.functional.pairwise_distance(emb1, emb2)
            # If distance < 0.5, predict similar (0), else dissimilar (1)
            predictions = (distance >= 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    
    return epoch_loss, epoch_acc


def train_siamese(config, backbone='efficientnet_b0', pretrained_path=None, 
                  embedding_dim=128, margin=1.0, seed=42):
    """
    Main training function for Siamese Network
    
    Args:
        config: Configuration dictionary
        backbone: Base model architecture
        pretrained_path: Path to pretrained classification model
        embedding_dim: Embedding dimension
        margin: Contrastive loss margin
        seed: Random seed
    """
    set_seed(seed)
    
    # Generate run name and directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    run_name = f"{timestamp}_siamese_{backbone}_seed{seed}"
    
    run_models_dir = MODELS_DIR / run_name
    run_logs_dir = LOGS_DIR / run_name
    run_models_dir.mkdir(parents=True, exist_ok=True)
    run_logs_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*70)
    print(f"Starting Siamese Network Training: {run_name}")
    print("="*70 + "\n")
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # GPU memory management
    if torch.cuda.is_available():
        gpu_memory_fraction = config['hardware'].get('gpu_memory_fraction', 0.9)
        torch.cuda.set_per_process_memory_fraction(gpu_memory_fraction)
        print(f"GPU memory limited to {gpu_memory_fraction*100}%\n")
    
    # Load data
    print("Loading Siamese pair datasets...")
    train_loader, val_loader, test_loader = get_siamese_data_loaders(
        root_dir=config['paths']['data_dir'],
        batch_size=config['training']['batch_size'],
        pairs_per_class=config.get('siamese', {}).get('pairs_per_class', 100),
        num_workers=config['hardware']['num_workers']
    )
    
    # Create model
    print(f"\nInitializing Siamese Network...")
    model = SiameseNetwork(
        backbone=backbone,
        embedding_dim=embedding_dim,
        pretrained_path=pretrained_path
    )
    model = model.to(device)
    
    print(f"\nTotal trainable parameters: {count_parameters(model):,}\n")
    
    # Loss and optimizer
    criterion = ContrastiveLoss(margin=margin)
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, 
        patience=config['training']['lr_reduction_patience']
    )
    
    # Mixed precision
    scaler = torch.amp.GradScaler('cuda') if config['hardware']['mixed_precision'] else None
    
    # Logger
    logger = MetricsLogger(run_logs_dir)
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    
    print("Starting training...\n")
    print(f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Time':<10}")
    print("-" * 70)
    
    for epoch in range(1, config['training']['epochs'] + 1):
        epoch_start = time.time()
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        
        # Validate
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)
        
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log metrics
        logger.log_epoch(epoch, train_loss, train_acc, val_loss, val_acc, current_lr)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        epoch_time = time.time() - epoch_start
        
        print(f"{epoch:<8} {train_loss:<12.4f} {train_acc:<12.2f} {val_loss:<12.4f} {val_acc:<12.2f} {epoch_time:<10.1f}s")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'config': config,
                'backbone': backbone,
                'embedding_dim': embedding_dim,
                'margin': margin
            }
            
            checkpoint_path = run_models_dir / f"siamese_{backbone}_best.pth"
            torch.save(checkpoint, checkpoint_path)
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config['training']['early_stopping_patience']:
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break
    
    print("\n" + "="*70)
    print("Training complete!")
    print("="*70)
    
    # Save final artifacts (metrics CSV already saved during training)
    logger.plot_training_curves()
    
    save_experiment_info(run_logs_dir, f'siamese_{backbone}', {
        'run_name': run_name,
        'model': f'siamese_{backbone}',
        'backbone': backbone,
        'embedding_dim': embedding_dim,
        'margin': margin,
        'best_val_loss': best_val_loss,
        'total_epochs': epoch,
        'pretrained_path': pretrained_path,
        **config  # Include full config
    })
    
    print(f"\nBest validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {checkpoint_path}")
    print(f"Logs saved to: {run_logs_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Siamese Network")
    parser.add_argument('--backbone', type=str, default='efficientnet_b0',
                       choices=['custom_cnn', 'resnet18', 'efficientnet_b0'],
                       help='Backbone architecture')
    parser.add_argument('--pretrained', type=str, default=None,
                       help='Path to pretrained classification model checkpoint')
    parser.add_argument('--embedding-dim', type=int, default=128,
                       help='Embedding dimension')
    parser.add_argument('--margin', type=float, default=1.0,
                       help='Contrastive loss margin')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Config is already imported at the top
    # Auto-find pretrained checkpoint if not specified
    if args.pretrained is None and args.backbone:
        import glob
        # Exclude siamese runs, only look for classification runs
        run_dirs = sorted(glob.glob(str(MODELS_DIR / f"*_{args.backbone}_seed*")))
        run_dirs = [d for d in run_dirs if 'siamese' not in d]
        if run_dirs:
            latest_run = run_dirs[-1]
            pretrained_path = f"{latest_run}/{args.backbone}_best.pth"
            print(f"Auto-detected pretrained checkpoint: {pretrained_path}\n")
            args.pretrained = pretrained_path
    
    # Train
    train_siamese(
        config=config,
        backbone=args.backbone,
        pretrained_path=args.pretrained,
        embedding_dim=args.embedding_dim,
        margin=args.margin,
        seed=args.seed
    )
