"""
AGGRESSIVE augmentation dataset - covers ALL possible variations
No more fucking around with partial solutions!
"""
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image, ImageEnhance, ImageOps
from pathlib import Path
import random
import numpy as np


class RanjanaDatasetAGGRESSIVE(Dataset):
    """
    Dataset with EXTREME augmentation to handle ANY handwriting style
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
    
    def aggressive_augment(self, img):
        """Apply EXTREME augmentation"""
        
        # 1. Random brightness - FULL RANGE (0.3 to 2.0)
        if random.random() > 0.3:
            factor = random.uniform(0.3, 2.0)  # Very wide range
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(factor)
        
        # 2. Random contrast - FULL RANGE (0.3 to 2.5)
        if random.random() > 0.3:
            factor = random.uniform(0.3, 2.5)
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(factor)
        
        # 3. Random inversion (50% chance)
        if random.random() > 0.5:
            img = ImageOps.invert(img)
        
        # 4. Random affine transformation
        if random.random() > 0.3:
            img = transforms.RandomAffine(
                degrees=15,  # More rotation
                translate=(0.15, 0.15),  # More translation
                scale=(0.85, 1.15),  # More scaling
                shear=10  # More shear
            )(img)
        
        # 5. Random perspective
        if random.random() > 0.4:
            img = transforms.RandomPerspective(distortion_scale=0.3, p=1.0)(img)
        
        # 6. Random Gaussian blur
        if random.random() > 0.6:
            img = transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))(img)
        
        # 7. Histogram equalization (30% chance) - helps normalize brightness
        if random.random() > 0.7:
            img = ImageOps.equalize(img)
        
        return img
    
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
        
        # Apply AGGRESSIVE augmentation if training
        if self.is_training:
            img = self.aggressive_augment(img)
        
        # Convert to tensor
        if self.transform:
            img = self.transform(img)
        
        return img, label


def get_transforms(mean=0.2677, std=0.4220):
    """Get transforms with normalization"""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[mean], std=[std])
    ])
