"""
Enhanced dataset with aggressive data augmentation
This will make the model more robust to different handwriting styles
"""
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from pathlib import Path
import random


class RanjanaDatasetAugmented(Dataset):
    """
    Dataset with aggressive augmentation to handle different handwriting styles
    """
    def __init__(self, root_dir, transform=None, is_training=True):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.is_training = is_training
        
        # Collect all image paths and labels
        self.samples = []
        class_folders = sorted([d for d in self.root_dir.iterdir() if d.is_dir()],
                              key=lambda x: int(x.name))
        
        for class_folder in class_folders:
            class_idx = int(class_folder.name) - 1  # 0-indexed
            for img_path in class_folder.glob("*.png"):
                self.samples.append((str(img_path), class_idx))
        
        # Define augmentation transforms
        if is_training:
            self.augmentation = transforms.Compose([
                transforms.RandomAffine(
                    degrees=10,  # Rotate ±10 degrees
                    translate=(0.1, 0.1),  # Shift up to 10%
                    scale=(0.9, 1.1),  # Scale 90%-110%
                    shear=5  # Shear ±5 degrees
                ),
                transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
                # CRITICAL: Add brightness/contrast augmentation
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
                # Random inversion to handle both light and dark backgrounds
                transforms.RandomInvert(p=0.3),
            ])
        else:
            self.augmentation = None
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        img = Image.open(img_path)
        
        # Handle RGBA
        if img.mode == 'RGBA':
            bg = Image.new('RGB', img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[3])
            img = bg.convert('L')
        elif img.mode != 'L':
            img = img.convert('L')
        
        # Resize
        img = img.resize((64, 64), Image.Resampling.LANCZOS)
        
        # Apply augmentation if training
        if self.is_training and self.augmentation:
            img = self.augmentation(img)
        
        # Convert to tensor
        if self.transform:
            img = self.transform(img)
        
        return img, label


def get_augmented_transforms(mean=0.2677, std=0.4220):
    """Get transforms with normalization"""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[mean], std=[std])
    ])
