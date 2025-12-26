#!/usr/bin/env python3
"""
Deep dive into the 2 failed images
"""

import torch
import sys
from pathlib import Path
from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_and_show_stats(image_path):
    """Show image statistics"""
    img = Image.open(image_path)
    
    print(f"\nOriginal image: {img.mode}, size {img.size}")
    
    if img.mode == 'RGBA':
        bg = Image.new('RGB', img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg.convert('L')
    elif img.mode != 'L':
        img = img.convert('L')
    
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    
    pixels = np.array(img)
    print(f"Resized to 64x64")
    print(f"Pixel mean: {pixels.mean():.2f}")
    print(f"Pixel std: {pixels.std():.2f}")
    print(f"Pixel min: {pixels.min()}")
    print(f"Pixel max: {pixels.max()}")
    
    return img

def analyze_failures():
    print("\n" + "="*70)
    print("ANALYZING FAILED IMAGES")
    print("="*70)
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False)
    checkpoint = torch.load('models/New_model/efficientnet_b0_augmented_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    failed_images = [
        ("Test/Screenshot_27-Oct_16-19-35_30348.png", 5, "Screenshot"),
        ("Test/16:17.png", 4, "16:17"),
    ]
    
    for img_path, expected_class, label in failed_images:
        print("\n" + "="*70)
        print(f"Analyzing: {label} (Expected: Class {expected_class})")
        print("="*70)
        
        processed_img = preprocess_and_show_stats(img_path)
        
        # Compare with training data for expected class
        train_path = Path(f"data/Ranjana_36_classes/1 Training/{expected_class}/{expected_class} (1).png")
        if train_path.exists():
            print(f"\n--- Training Class {expected_class} for comparison ---")
            train_img = preprocess_and_show_stats(train_path)
            
            your_pixels = np.array(processed_img)
            train_pixels = np.array(train_img)
            
            diff = np.abs(your_pixels.astype(float) - train_pixels.astype(float))
            similarity = 100 - (diff.mean() / 255 * 100)
            
            print(f"\nPixel similarity: {similarity:.1f}%")
            print(f"Mean difference: {diff.mean():.2f}")
    
    print("\n" + "="*70)
    print("Let me also check successful images for comparison")
    print("="*70)
    
    success_images = [
        ("Test/Bruhh1.png", 1, "Bruhh1"),
        ("Test/Bruhh2.png", 2, "Bruhh2"),
    ]
    
    for img_path, expected_class, label in success_images:
        print(f"\n{label} (Class {expected_class}) - SUCCESSFUL:")
        processed_img = preprocess_and_show_stats(img_path)
    
    print("\n" + "="*70)
    print("CONCLUSION:")
    print("Compare the pixel statistics between failed and successful images.")
    print("If they're very different, your new images have different quality.")
    print("="*70 + "\n")

if __name__ == "__main__":
    analyze_failures()
