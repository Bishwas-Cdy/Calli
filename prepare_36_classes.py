#!/usr/bin/env python3
"""
Prepare dataset with only classes 1-36 for training
This creates a filtered copy of the dataset in a new directory
"""

import os
import shutil
from pathlib import Path
from tqdm import tqdm

# Configuration
SOURCE_DATA_DIR = "data/Ranjana 64"
TARGET_DATA_DIR = "data/Ranjana_36_classes"
MIN_CLASS = 1
MAX_CLASS = 36

def prepare_filtered_dataset():
    """Copy only classes 1-36 to new directory"""
    
    print("=" * 70)
    print("PREPARING 36-CLASS DATASET (Classes 1-36 only)")
    print("=" * 70)
    
    source_path = Path(SOURCE_DATA_DIR)
    target_path = Path(TARGET_DATA_DIR)
    
    # Create target directory
    target_path.mkdir(parents=True, exist_ok=True)
    print(f"\n✓ Created target directory: {target_path}")
    
    # Process each split (train, val, test)
    splits = [
        ("1 Training", "Training"),
        ("2 Validation", "Validation"),
        ("3 Testing", "Testing")
    ]
    
    total_images = 0
    
    for source_split, split_name in splits:
        print(f"\n{'='*70}")
        print(f"Processing {split_name} set...")
        print(f"{'='*70}")
        
        source_split_path = source_path / source_split
        target_split_path = target_path / source_split
        target_split_path.mkdir(parents=True, exist_ok=True)
        
        split_images = 0
        
        # Copy only classes 1-36
        for class_num in tqdm(range(MIN_CLASS, MAX_CLASS + 1), desc=f"Copying {split_name}"):
            source_class_dir = source_split_path / str(class_num)
            target_class_dir = target_split_path / str(class_num)
            
            if not source_class_dir.exists():
                print(f"⚠️  Warning: Class {class_num} not found in {source_split}")
                continue
            
            # Copy entire class directory
            if target_class_dir.exists():
                shutil.rmtree(target_class_dir)
            
            shutil.copytree(source_class_dir, target_class_dir)
            
            # Count images
            num_images = len(list(target_class_dir.glob("*.png"))) + \
                        len(list(target_class_dir.glob("*.jpg"))) + \
                        len(list(target_class_dir.glob("*.jpeg")))
            
            split_images += num_images
        
        total_images += split_images
        print(f"✓ Copied {split_images} images for {split_name}")
    
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"✓ Total images copied: {total_images:,}")
    print(f"✓ Classes: {MIN_CLASS} to {MAX_CLASS} ({MAX_CLASS - MIN_CLASS + 1} classes)")
    print(f"✓ Target directory: {target_path}")
    print(f"\n✅ Dataset preparation complete!")
    print(f"\n📝 Next steps:")
    print(f"   1. Train the model: python src/train.py --model efficientnet_b0 --run-name New_model --config config_36classes.yaml")
    print(f"   2. Monitor training: tail -f logs/New_model/metrics.csv")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    prepare_filtered_dataset()
