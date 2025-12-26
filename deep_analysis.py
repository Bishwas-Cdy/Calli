#!/usr/bin/env python3
"""
Deep analysis: Compare your Class 3 with training Class 3
Check pixel values, stroke patterns, etc.
"""

import torch
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_and_analyze(image_path, label):
    """Preprocess and return both image and tensor"""
    img = Image.open(image_path)
    original_mode = img.mode
    original_size = img.size
    
    # Step 1: Handle RGBA
    if img.mode == 'RGBA':
        bg = Image.new('RGB', img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg.convert('L')
    elif img.mode != 'L':
        img = img.convert('L')
    
    after_rgba = img.copy()
    
    # Step 2: Resize
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    after_resize = img.copy()
    
    # Step 3: Normalize
    img_array = np.array(img).astype(np.float32) / 255.0
    mean, std = 0.2677, 0.4220
    img_normalized = (img_array - mean) / std
    
    # Convert to tensor
    img_tensor = torch.from_numpy(img_normalized).unsqueeze(0).unsqueeze(0)
    
    print(f"\n{'='*70}")
    print(f"{label}")
    print(f"{'='*70}")
    print(f"Original: {original_mode}, size {original_size}")
    print(f"After RGBA handling: L, size {after_rgba.size}")
    print(f"After resize: L, size {after_resize.size}")
    print(f"\nPixel Statistics (0-255 scale):")
    pixels_255 = np.array(after_resize)
    print(f"  Mean: {pixels_255.mean():.2f}")
    print(f"  Std:  {pixels_255.std():.2f}")
    print(f"  Min:  {pixels_255.min()}")
    print(f"  Max:  {pixels_255.max()}")
    print(f"\nAfter Normalization (mean={mean}, std={std}):")
    print(f"  Mean: {img_normalized.mean():.4f}")
    print(f"  Std:  {img_normalized.std():.4f}")
    print(f"  Min:  {img_normalized.min():.4f}")
    print(f"  Max:  {img_normalized.max():.4f}")
    
    return after_resize, img_tensor

def compare_images():
    print("\n" + "="*70)
    print("DEEP ANALYSIS: YOUR CLASS 3 vs TRAINING CLASS 3")
    print("="*70)
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False)
    checkpoint = torch.load('models/New_model/efficientnet_b0_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Your image
    your_img_path = Path("HandWritten/New 3.png")
    your_img, your_tensor = preprocess_and_analyze(your_img_path, "YOUR CLASS 3 IMAGE")
    
    # Training image
    train_img_path = Path("data/Ranjana_36_classes/1 Training/3/3 (1).png")
    train_img, train_tensor = preprocess_and_analyze(train_img_path, "TRAINING CLASS 3 IMAGE")
    
    # Compare pixel difference
    your_pixels = np.array(your_img)
    train_pixels = np.array(train_img)
    diff = np.abs(your_pixels.astype(float) - train_pixels.astype(float))
    
    print(f"\n{'='*70}")
    print("PIXEL COMPARISON")
    print(f"{'='*70}")
    print(f"Mean absolute difference: {diff.mean():.2f} (out of 255)")
    print(f"Max difference: {diff.max():.2f}")
    print(f"Percentage similar: {100 - (diff.mean()/255*100):.1f}%")
    
    # Test both with model
    print(f"\n{'='*70}")
    print("MODEL PREDICTIONS")
    print(f"{'='*70}")
    
    with torch.no_grad():
        # Your image
        outputs = model(your_tensor.to(device))
        probs = torch.nn.functional.softmax(outputs, dim=1)
        top5_prob, top5_idx = torch.topk(probs[0], 5)
        
        print("\nYOUR IMAGE predictions:")
        for i, (prob, idx) in enumerate(zip(top5_prob, top5_idx), 1):
            class_num = idx.item() + 1
            prob_pct = prob.item() * 100
            marker = "👑" if i == 1 else f" {i}."
            print(f"{marker} Class {class_num:2d}: {prob_pct:6.2f}%")
        
        # Training image
        outputs = model(train_tensor.to(device))
        probs = torch.nn.functional.softmax(outputs, dim=1)
        top5_prob, top5_idx = torch.topk(probs[0], 5)
        
        print("\nTRAINING IMAGE predictions:")
        for i, (prob, idx) in enumerate(zip(top5_prob, top5_idx), 1):
            class_num = idx.item() + 1
            prob_pct = prob.item() * 100
            marker = "👑" if i == 1 else f" {i}."
            print(f"{marker} Class {class_num:2d}: {prob_pct:6.2f}%")
    
    # Create side-by-side comparison
    width = 64 * 4 + 30
    height = 64 + 40
    comparison = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(comparison)
    
    # Place images
    comparison.paste(your_img, (10, 30))
    comparison.paste(train_img, (64 + 20, 30))
    
    # Difference heatmap
    diff_img = Image.fromarray((diff).astype(np.uint8))
    comparison.paste(diff_img, (64*2 + 30, 30))
    
    # Labels
    draw.text((10, 5), "Your Class 3", fill='black')
    draw.text((64 + 20, 5), "Train Class 3", fill='black')
    draw.text((64*2 + 30, 5), "Difference", fill='black')
    
    comparison.save('HandWritten/ANALYSIS_comparison.png')
    print(f"\n✓ Saved visual comparison: HandWritten/ANALYSIS_comparison.png")
    
    print("\n" + "="*70)
    print("CONCLUSION:")
    print("If pixel similarity is high but model prediction is wrong,")
    print("then THE MODEL IS THE PROBLEM!")
    print("="*70 + "\n")

if __name__ == "__main__":
    compare_images()
