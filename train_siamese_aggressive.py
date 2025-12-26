#!/usr/bin/env python3
"""
Train Siamese Network on 36 classes with AGGRESSIVE augmentation
Branch 2: Similarity scoring
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from siamese_network import SiameseNetwork, ContrastiveLoss
from siamese_dataset_aggressive import SiamesePairDatasetAGGRESSIVE


def train_epoch(model, dataloader, criterion, optimizer, device, scaler):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (img1, img2, labels) in enumerate(dataloader):
        img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        # Mixed precision training
        with torch.amp.autocast('cuda'):
            emb1, emb2 = model(img1, img2)
            loss = criterion(emb1, emb2, labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item()
        
        # Calculate accuracy (based on distance threshold)
        with torch.no_grad():
            euclidean_distance = torch.nn.functional.pairwise_distance(emb1, emb2)
            predictions = (euclidean_distance > 1.0).float()  # threshold=1.0
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
        
        # Print progress every 50 batches
        if (batch_idx + 1) % 50 == 0:
            current_loss = running_loss / (batch_idx + 1)
            current_acc = 100. * correct / total
            print(f"    Batch {batch_idx+1}/{len(dataloader)} | Loss: {current_loss:.4f} | Acc: {current_acc:.2f}%")
    
    avg_loss = running_loss / len(dataloader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for img1, img2, labels in dataloader:
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            
            with torch.amp.autocast('cuda'):
                emb1, emb2 = model(img1, img2)
                loss = criterion(emb1, emb2, labels)
            
            running_loss += loss.item()
            
            # Calculate accuracy
            euclidean_distance = torch.nn.functional.pairwise_distance(emb1, emb2)
            predictions = (euclidean_distance > 1.0).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    avg_loss = running_loss / len(dataloader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def train_siamese():
    print("="*70)
    print("SIAMESE NETWORK - AGGRESSIVE TRAINING (36 CLASSES)")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Create save directory
    save_dir = Path("models/Fine_Tunned")
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ Save directory: {save_dir}")
    
    # Transforms (normalization only)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.2677], std=[0.4220])
    ])
    
    # Load datasets with AGGRESSIVE augmentation
    print("\nLoading training data with AGGRESSIVE augmentation...")
    train_dataset = SiamesePairDatasetAGGRESSIVE(
        root_dir='data/Ranjana_36_classes/1 Training',
        transform=transform,
        pairs_per_class=150,  # MORE pairs for better coverage
        is_training=True  # AGGRESSIVE augmentation
    )
    
    print("\nLoading validation data (no augmentation)...")
    val_dataset = SiamesePairDatasetAGGRESSIVE(
        root_dir='data/Ranjana_36_classes/2 Validation',
        transform=transform,
        pairs_per_class=75,  # More validation pairs too
        is_training=False  # No augmentation
    )
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    
    print(f"\nTrain pairs: {len(train_dataset)}")
    print(f"Val pairs: {len(val_dataset)}")
    
    # Create model
    print("\nCreating Siamese Network with EfficientNet-B0 backbone...")
    model = SiameseNetwork(backbone='efficientnet_b0', embedding_dim=128, pretrained_path=None)
    model = model.to(device)
    
    print(f"✓ Model created")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Training setup
    criterion = ContrastiveLoss(margin=2.0)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=7, factor=0.5)  # More patience
    scaler = torch.amp.GradScaler('cuda')
    
    best_val_loss = float('inf')
    patience = 15  # More patience for early stopping
    patience_counter = 0
    epochs = 100  # MORE epochs to get it PERFECT
    
    print(f"\nStarting training for {epochs} epochs...")
    print("="*70)
    
    for epoch in range(epochs):
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Step scheduler
        scheduler.step(val_loss)
        
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{epochs}:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'train_loss': train_loss,
                'train_acc': train_acc,
            }, save_dir / 'siamese_efficientnet_b0_aggressive_best.pth')
            print(f"  ✅ NEW BEST! Saved model (val_loss: {val_loss:.4f})")
        else:
            patience_counter += 1
            print(f"  No improvement. Patience: {patience_counter}/{patience}")
        
        print(f"{'='*70}")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break
    
    print("\n" + "="*70)
    print("✅ SIAMESE NETWORK TRAINING COMPLETE!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {save_dir}/siamese_efficientnet_b0_aggressive_best.pth")
    print("="*70)
    print("\nThis Siamese model can now:")
    print("  ✅ Compare handwritten characters for similarity")
    print("  ✅ Handle all brightness variations (dark, medium, light)")
    print("  ✅ Work with Branch 1 (Classification) for complete system")
    print("="*70 + "\n")


if __name__ == "__main__":
    train_siamese()
