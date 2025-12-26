"""
Resume Siamese Network training from checkpoint
"""
import argparse
import torch
import torch.optim as optim
from pathlib import Path
import time

from config import config, MODELS_DIR, LOGS_DIR
from siamese_network import SiameseNetwork, ContrastiveLoss
from siamese_dataset import get_siamese_data_loaders
from logger import MetricsLogger, save_experiment_info


def resume_training(checkpoint_path, additional_epochs=50):
    """Resume training from checkpoint"""
    
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print("="*70)
    print(f"Resuming Siamese Network Training")
    print(f"Checkpoint: {checkpoint_path}")
    print("="*70 + "\n")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # GPU memory management
    if torch.cuda.is_available():
        gpu_memory_fraction = config['hardware'].get('gpu_memory_fraction', 0.9)
        torch.cuda.set_per_process_memory_fraction(gpu_memory_fraction)
        print(f"GPU memory limited to {gpu_memory_fraction*100}%\n")
    
    # Load checkpoint
    print("Loading checkpoint...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    backbone = checkpoint['backbone']
    embedding_dim = checkpoint['embedding_dim']
    margin = checkpoint['margin']
    start_epoch = checkpoint['epoch'] + 1
    
    print(f"  Backbone: {backbone}")
    print(f"  Embedding dim: {embedding_dim}")
    print(f"  Resuming from epoch: {start_epoch}")
    print(f"  Previous best val acc: {checkpoint['val_acc']:.2f}%")
    print(f"  Previous best val loss: {checkpoint['val_loss']:.4f}\n")
    
    # Get run directory from checkpoint path
    run_models_dir = checkpoint_path.parent
    run_name = run_models_dir.name
    run_logs_dir = LOGS_DIR / run_name
    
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
        pretrained_path=None  # Don't reload pretrained, we have checkpoint
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    print(" Loaded model from checkpoint\n")
    
    # Loss and optimizer
    criterion = ContrastiveLoss(margin=margin)
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, 
        patience=config['training']['lr_reduction_patience']
    )
    
    # Mixed precision
    scaler = torch.amp.GradScaler('cuda') if config['hardware']['mixed_precision'] else None
    
    # Logger (append to existing)
    logger = MetricsLogger(run_logs_dir)
    
    # Training loop
    best_val_loss = checkpoint['val_loss']
    best_val_acc = checkpoint['val_acc']
    patience_counter = 0
    
    print(f"Resuming training for {additional_epochs} more epochs...\n")
    print(f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Time':<10}")
    print("-" * 70)
    
    end_epoch = start_epoch + additional_epochs
    
    for epoch in range(start_epoch, end_epoch + 1):
        epoch_start = time.time()
        
        # Train
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for img1, img2, labels in train_loader:
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            if scaler:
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
            
            with torch.no_grad():
                distance = torch.nn.functional.pairwise_distance(emb1, emb2)
                predictions = (distance >= 0.5).float()
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
        
        train_loss = running_loss / total
        train_acc = 100.0 * correct / total
        
        # Validate
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for img1, img2, labels in val_loader:
                img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
                
                emb1, emb2 = model(img1, img2)
                loss = criterion(emb1, emb2, labels)
                
                running_loss += loss.item() * img1.size(0)
                
                distance = torch.nn.functional.pairwise_distance(emb1, emb2)
                predictions = (distance >= 0.5).float()
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
        
        val_loss = running_loss / total
        val_acc = 100.0 * correct / total
        
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log metrics
        logger.log_epoch(epoch, train_loss, train_acc, val_loss, val_acc, current_lr)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        epoch_time = time.time() - epoch_start
        
        print(f"{epoch:<8} {train_loss:<12.4f} {train_acc:<12.2f} {val_loss:<12.4f} {val_acc:<12.2f} {epoch_time:<10.1f}s")
        
        # Save best model
        if val_acc > best_val_acc:  # Changed to track accuracy instead of loss
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            
            checkpoint_data = {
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
            
            checkpoint_save_path = run_models_dir / f"siamese_{backbone}_best.pth"
            torch.save(checkpoint_data, checkpoint_save_path)
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config['training']['early_stopping_patience']:
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break
    
    print("\n" + "="*70)
    print("Training complete!")
    print("="*70)
    
    # Save final artifacts
    logger.plot_training_curves()
    
    print(f"\nBest validation accuracy: {best_val_acc:.2f}%")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {checkpoint_save_path}")
    print(f"Logs saved to: {run_logs_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resume Siamese Network training")
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint file')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Additional epochs to train')
    
    args = parser.parse_args()
    
    resume_training(args.checkpoint, args.epochs)
