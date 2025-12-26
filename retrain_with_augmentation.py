#!/usr/bin/env python3
"""
Retrain model with aggressive data augmentation
This will make it robust to different handwriting styles
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from dataset_augmented import RanjanaDatasetAugmented, get_augmented_transforms
from models import EfficientNetModel
from torch.cuda.amp import autocast, GradScaler

def retrain_with_augmentation():
    print("="*70)
    print("RETRAINING MODEL WITH DATA AUGMENTATION")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Load datasets with augmentation
    transform = get_augmented_transforms(mean=0.2677, std=0.4220)
    
    print("\nLoading training data with augmentation...")
    train_dataset = RanjanaDatasetAugmented(
        root_dir='data/Ranjana_36_classes/1 Training',
        transform=transform,
        is_training=True  # Enable augmentation
    )
    
    print("Loading validation data (no augmentation)...")
    val_dataset = RanjanaDatasetAugmented(
        root_dir='data/Ranjana_36_classes/2 Validation',
        transform=transform,
        is_training=False  # No augmentation for validation
    )
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4)
    
    print(f"\nTrain samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Load existing model
    model = EfficientNetModel(num_classes=36, pretrained=False)
    checkpoint = torch.load('models/New_model/efficientnet_b0_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print("\n✓ Loaded existing model weights")
    print("Now fine-tuning with augmentation to handle different styles...")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00005)  # Lower LR for fine-tuning
    scaler = GradScaler()
    
    best_val_acc = 0.0
    epochs = 20  # Fewer epochs for fine-tuning
    
    print(f"\nStarting fine-tuning for {epochs} epochs...")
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
            
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if (batch_idx + 1) % 100 == 0:
                print(f"Epoch {epoch+1}/{epochs} | Batch {batch_idx+1}/{len(train_loader)} | "
                      f"Loss: {train_loss/(batch_idx+1):.4f} | Acc: {100.*correct/total:.2f}%")
        
        train_acc = 100. * correct / total
        
        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * correct / total
        
        print(f"\nEpoch {epoch+1}/{epochs} Summary:")
        print(f"  Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss/len(val_loader):.4f} | Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, 'models/New_model/efficientnet_b0_augmented_best.pth')
            print(f"  ✓ New best model saved! Val Acc: {val_acc:.2f}%")
        
        print("="*70)
    
    print(f"\n✓ Fine-tuning complete!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Saved to: models/New_model/efficientnet_b0_augmented_best.pth")
    print("\nThis model should now be more robust to different handwriting styles!")

if __name__ == "__main__":
    retrain_with_augmentation()
