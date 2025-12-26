"""
Siamese Pair Dataset Generator
Creates positive and negative pairs for Siamese Network training
"""
import numpy as np
from pathlib import Path
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class SiamesePairDataset(Dataset):
    """
    Dataset for Siamese Network training
    Generates pairs of images with labels (0=similar, 1=dissimilar)
    """
    
    def __init__(self, root_dir, split='train', transform=None, pairs_per_class=100):
        """
        Args:
            root_dir: Path to dataset (e.g., "data/Ranjana 64/1 Training")
            split: 'train', 'val', or 'test'
            transform: Image transformations
            pairs_per_class: Number of positive pairs to generate per class
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.pairs_per_class = pairs_per_class
        
        # Load all image paths organized by class
        self.class_to_images = {}
        
        for class_dir in sorted(self.root_dir.iterdir()):
            if class_dir.is_dir():
                class_id = int(class_dir.name)
                image_paths = list(class_dir.glob('*.png')) + list(class_dir.glob('*.jpg'))
                if len(image_paths) > 0:
                    self.class_to_images[class_id] = image_paths
        
        self.classes = sorted(self.class_to_images.keys())
        self.num_classes = len(self.classes)
        
        print(f"Loaded {self.num_classes} classes from {root_dir}")
        print(f"Total images: {sum(len(imgs) for imgs in self.class_to_images.values())}")
        
        # Generate pairs
        self.pairs = []
        self.labels = []
        self._generate_pairs()
        
        print(f"Generated {len(self.pairs)} pairs ({split} split)")
        print(f"  - Positive pairs (same class): {sum(1 for l in self.labels if l == 0)}")
        print(f"  - Negative pairs (diff class): {sum(1 for l in self.labels if l == 1)}")
    
    def _generate_pairs(self):
        """Generate positive and negative pairs"""
        
        # Generate positive pairs (same class)
        for class_id in self.classes:
            images = self.class_to_images[class_id]
            
            # Need at least 2 images per class to make pairs
            if len(images) < 2:
                continue
            
            for _ in range(self.pairs_per_class):
                # Randomly select two different images from the same class
                img1_path, img2_path = random.sample(images, 2)
                self.pairs.append((img1_path, img2_path))
                self.labels.append(0)  # 0 = similar (same class)
        
        # Generate negative pairs (different classes)
        num_positive = len(self.pairs)
        
        for _ in range(num_positive):
            # Randomly select two different classes
            class1, class2 = random.sample(self.classes, 2)
            
            # Select one random image from each class
            img1_path = random.choice(self.class_to_images[class1])
            img2_path = random.choice(self.class_to_images[class2])
            
            self.pairs.append((img1_path, img2_path))
            self.labels.append(1)  # 1 = dissimilar (different class)
        
        # Shuffle pairs
        combined = list(zip(self.pairs, self.labels))
        random.shuffle(combined)
        self.pairs, self.labels = zip(*combined)
        self.pairs = list(self.pairs)
        self.labels = list(self.labels)
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        """
        Returns:
            img1, img2: Pair of images
            label: 0 for similar, 1 for dissimilar
        """
        img1_path, img2_path = self.pairs[idx]
        label = self.labels[idx]
        
        # Load images
        img1 = Image.open(img1_path).convert('L')  # Grayscale
        img2 = Image.open(img2_path).convert('L')
        
        # Apply transformations
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        
        return img1, img2, torch.tensor(label, dtype=torch.float32)


def get_siamese_data_loaders(root_dir="data/Ranjana 64", batch_size=32, 
                              pairs_per_class=100, num_workers=4):
    """
    Create data loaders for Siamese Network training
    
    Args:
        root_dir: Root directory of dataset
        batch_size: Batch size
        pairs_per_class: Number of positive pairs per class
        num_workers: Number of worker threads
    
    Returns:
        train_loader, val_loader, test_loader
    """
    root_dir = Path(root_dir)
    
    # Data augmentation for training
    train_transform = transforms.Compose([
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.2611], std=[0.4186])  # From dataset stats
    ])
    
    # No augmentation for val/test
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.2611], std=[0.4186])
    ])
    
    # Create datasets
    train_dataset = SiamesePairDataset(
        root_dir / "1 Training",
        split='train',
        transform=train_transform,
        pairs_per_class=pairs_per_class
    )
    
    val_dataset = SiamesePairDataset(
        root_dir / "2 Validation",
        split='val',
        transform=eval_transform,
        pairs_per_class=pairs_per_class // 2  # Fewer pairs for validation
    )
    
    test_dataset = SiamesePairDataset(
        root_dir / "3 Testing",
        split='test',
        transform=eval_transform,
        pairs_per_class=pairs_per_class // 2
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the dataset
    print("Testing Siamese Pair Dataset...")
    
    train_loader, val_loader, test_loader = get_siamese_data_loaders(
        root_dir="data/Ranjana 64",
        batch_size=8,
        pairs_per_class=10  # Small for testing
    )
    
    # Test one batch
    img1, img2, labels = next(iter(train_loader))
    
    print(f"\nBatch shapes:")
    print(f"  Image 1: {img1.shape}")
    print(f"  Image 2: {img2.shape}")
    print(f"  Labels: {labels.shape}")
    print(f"  Label values: {labels}")
    
    print(f"\nDataLoader stats:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    print("\n Siamese dataset test passed!")
