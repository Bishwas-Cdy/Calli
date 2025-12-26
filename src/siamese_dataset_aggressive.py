"""
Siamese Dataset with AGGRESSIVE augmentation for 36 classes
"""
import numpy as np
from pathlib import Path
import random
from PIL import Image, ImageEnhance, ImageOps, ImageFilter
import torch
from torch.utils.data import Dataset


class SiamesePairDatasetAGGRESSIVE(Dataset):
    """
    Siamese Dataset with AGGRESSIVE augmentation
    Creates pairs with extreme brightness/contrast variations
    """
    
    def __init__(self, root_dir, transform=None, pairs_per_class=100, is_training=True):
        """
        Args:
            root_dir: Path to dataset (e.g., "data/Ranjana_36_classes/1 Training")
            transform: Standard normalization transform
            pairs_per_class: Number of positive pairs per class
            is_training: If True, apply aggressive augmentation
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.pairs_per_class = pairs_per_class
        self.is_training = is_training
        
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
        
        print(f"Generated {len(self.pairs)} pairs")
        print(f"  - Positive pairs (same class): {sum(1 for l in self.labels if l == 0)}")
        print(f"  - Negative pairs (diff class): {sum(1 for l in self.labels if l == 1)}")
        if is_training:
            print(f"  - AGGRESSIVE augmentation ENABLED")
    
    def _generate_pairs(self):
        """Generate positive and negative pairs"""
        
        # Generate positive pairs (same class)
        for class_id in self.classes:
            images = self.class_to_images[class_id]
            
            if len(images) < 2:
                continue
            
            for _ in range(self.pairs_per_class):
                img1_path, img2_path = random.sample(images, 2)
                self.pairs.append((img1_path, img2_path))
                self.labels.append(0)  # 0 = similar (same class)
        
        # Generate negative pairs (different classes)
        num_positive = len(self.pairs)
        
        for _ in range(num_positive):
            class1, class2 = random.sample(self.classes, 2)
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
    
    def aggressive_augment(self, img):
        """
        AGGRESSIVE augmentation covering ALL brightness/contrast variations
        """
        # 1. Random brightness - FULL RANGE (0.3 to 2.0)
        if random.random() > 0.3:
            factor = random.uniform(0.3, 2.0)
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
        
        # 4. Random Gaussian blur
        if random.random() > 0.7:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
        
        # 5. Random affine transformations
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            img = img.rotate(angle, fillcolor=255)
        
        return img
    
    def load_and_preprocess(self, img_path):
        """Load and preprocess a single image"""
        img = Image.open(img_path)
        
        # Convert to grayscale if needed
        if img.mode != 'L':
            img = img.convert('L')
        
        # Apply aggressive augmentation if training
        if self.is_training:
            img = self.aggressive_augment(img)
        
        # Resize
        img = img.resize((64, 64), Image.Resampling.LANCZOS)
        
        # Apply normalization transform
        if self.transform:
            img = self.transform(img)
        
        return img
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        """
        Returns:
            img1, img2, label
            label = 0 (similar/same class), 1 (dissimilar/different class)
        """
        img1_path, img2_path = self.pairs[idx]
        label = self.labels[idx]
        
        # Load and preprocess both images
        img1 = self.load_and_preprocess(img1_path)
        img2 = self.load_and_preprocess(img2_path)
        
        return img1, img2, torch.tensor(label, dtype=torch.float32)
