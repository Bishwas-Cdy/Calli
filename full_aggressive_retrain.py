#!/usr/bin/env python3
"""
FULL RETRAIN with AGGRESSIVE augmentation
This will handle ALL brightness/contrast/style variations
No more bullshit!
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from dataset_aggressive import RanjanaDatasetAGGRESSIVE, get_transforms
from models import EfficientNetModel
from torch.amp import autocast, GradScaler

def full_retrain():
    print("="*70)
    print("FULL AGGRESSIVE RETRAINING - ALL VARIATIONS COVERED")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Create Fine_Tunned folder
    save_dir = Path("models/Fine_Tunned")
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ Created save directory: {save_dir}")
    
    # Load datasets with AGGRESSIVE augmentation
    transform = get_transforms(mean=0.2677, std=0.4220)
    
    print("\nLoading training data with AGGRESSIVE augmentation...")
    train_dataset = RanjanaDatasetAGGRESSIVE(
        root_dir='data/Ranjana_36_classes/1 Training',
        transform=transform,
        is_training=True  # FULL augmentation
    )
    
    print("Loading validation data (no augmentation)...")
    val_dataset = RanjanaDatasetAGGRESSIVE(
        root_dir='data/Ranjana_36_classes/2 Validation',
        transform=transform,
        is_training=False
    )
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    
    print(f"\nTrain samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Create FRESH model
    print("\nCreating fresh model (not loading old weights)...")
    model = EfficientNetModel(num_classes=36, pretrained=True)  # Start with ImageNet weights
    model = model.to(device)
    
    print("✓ Fresh model created")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)
    scaler = GradScaler('cuda')
    
    best_val_acc = 0.0
    patience = 10
    patience_counter = 0
    epochs = 50  # More epochs
    
    print(f"\nStarting AGGRESSIVE training for {epochs} epochs...")
    print("="*70)
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            with autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if (batch_idx + 1) % 200 == 0:
                print(f"Epoch {epoch+1}/{epochs} | Batch {batch_idx+1}/{len(train_loader)} | "
                      f"Loss: {train_loss/(batch_idx+1):.4f} | Acc: {100.*correct/total:.2f}%")
        
        train_acc = 100. * correct / total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                
                with autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * correct / total
        avg_val_loss = val_loss / len(val_loader)
        
        # Step scheduler
        scheduler.step(val_acc)
        
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{epochs} SUMMARY:")
        print(f"  Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
            }, save_dir / 'efficientnet_b0_aggressive_best.pth')
            print(f"  ✅ NEW BEST! Saved model with val_acc: {val_acc:.2f}%")
        else:
            patience_counter += 1
            print(f"  No improvement. Patience: {patience_counter}/{patience}")
        
        print(f"{'='*70}\n")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs")
            break
    
    print("\n" + "="*70)
    print("✅ AGGRESSIVE TRAINING COMPLETE!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {save_dir}/efficientnet_b0_aggressive_best.pth")
    print("="*70)
    print("\nThis model should handle:")
    print("  ✅ Light images (mean ~175)")
    print("  ✅ Medium images (mean ~120-130)")
    print("  ✅ Dark images (mean ~60)")
    print("  ✅ High contrast")
    print("  ✅ Low contrast")
    print("  ✅ Inverted colors")
    print("  ✅ Different handwriting styles")
    print("  ✅ ALL FUCKING VARIATIONS!")
    print("="*70 + "\n")

if __name__ == "__main__":
    full_retrain()
