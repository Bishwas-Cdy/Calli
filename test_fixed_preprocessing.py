#!/usr/bin/env python3
"""
Fixed preprocessing for handwritten images
Adjusts brightness/contrast to match training data distribution
"""

import torch
import sys
from pathlib import Path
from PIL import Image, ImageOps, ImageEnhance
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_handwritten_fixed(image_path):
    """
    Fixed preprocessing that adjusts brightness to match training data
    Training data has mean ~60-65 (dark strokes on light background)
    """
    img = Image.open(image_path)
    
    # Step 1: Handle RGBA
    if img.mode == 'RGBA':
        bg = Image.new('RGB', img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg.convert('L')
    elif img.mode != 'L':
        img = img.convert('L')
    
    # Step 2: Resize to 64x64
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    
    # Step 3: NORMALIZE BRIGHTNESS TO MATCH TRAINING DATA
    # Convert to numpy for analysis
    img_array = np.array(img).astype(np.float32)
    current_mean = img_array.mean()
    
    # Training data has mean around 60-65
    # If current mean is much higher (lighter), we need to adjust
    target_mean = 65.0  # Target brightness to match training data
    
    print(f"Current mean: {current_mean:.2f}, Target mean: {target_mean:.2f}")
    
    # Method 1: Auto-contrast adjustment
    if abs(current_mean - target_mean) > 30:
        print("  → Applying contrast normalization")
        
        # Calculate adjustment factor
        # If image is too light (high mean), darken it
        if current_mean > target_mean + 30:
            # Image is too light - need to darken
            # Shift the histogram down
            adjustment = (current_mean - target_mean) / 255.0
            img_array = img_array - (adjustment * 255 * 0.5)
            img_array = np.clip(img_array, 0, 255)
            
            # Also increase contrast
            img = Image.fromarray(img_array.astype(np.uint8))
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(1.5)  # Increase contrast
            img_array = np.array(img).astype(np.float32)
        
        # If image is too dark, lighten it
        elif current_mean < target_mean - 30:
            adjustment = (target_mean - current_mean) / 255.0
            img_array = img_array + (adjustment * 255 * 0.5)
            img_array = np.clip(img_array, 0, 255)
            img = Image.fromarray(img_array.astype(np.uint8))
    
    print(f"  → Adjusted mean: {img_array.mean():.2f}")
    
    # Step 4: Convert to tensor and normalize
    img_tensor = torch.from_numpy(img_array / 255.0).float()
    
    mean, std = 0.2677, 0.4220
    img_tensor = (img_tensor - mean) / std
    
    return img_tensor.unsqueeze(0).unsqueeze(0)

def test_with_fixed_preprocessing():
    print("\n" + "="*70)
    print("TESTING WITH FIXED PREPROCESSING")
    print("="*70 + "\n")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False)
    checkpoint = torch.load('models/New_model/efficientnet_b0_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print("✓ Model loaded\n")
    
    # Test your images
    test_images = [
        ("HandWritten/New 3.png", 3, "Class 3"),
        ("HandWritten/2.png", 2, "Class 2"),
        ("HandWritten/1.png", 1, "Class 1"),
    ]
    
    for img_path, expected_class, label in test_images:
        if not Path(img_path).exists():
            print(f"⚠️  Skipping {label} - file not found")
            continue
        
        print(f"\n{'='*70}")
        print(f"Testing: {label} (Expected: Class {expected_class})")
        print(f"{'='*70}")
        
        img_tensor = preprocess_handwritten_fixed(img_path).to(device)
        
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            predicted_class = predicted.item() + 1
            confidence_pct = confidence.item() * 100
        
        if predicted_class == expected_class:
            print(f"\n✅ CORRECT! Predicted: Class {predicted_class} ({confidence_pct:.2f}%)")
        else:
            print(f"\n❌ WRONG! Predicted: Class {predicted_class} ({confidence_pct:.2f}%)")
        
        # Show top 5
        top5_prob, top5_idx = torch.topk(probabilities[0], 5)
        print(f"\nTop 5 predictions:")
        for i, (prob, idx) in enumerate(zip(top5_prob, top5_idx), 1):
            class_num = idx.item() + 1
            prob_pct = prob.item() * 100
            marker = "👑" if i == 1 else f" {i}."
            expected_marker = " ← Expected!" if class_num == expected_class else ""
            print(f"{marker} Class {class_num:2d}: {prob_pct:6.2f}%{expected_marker}")
    
    print("\n" + "="*70 + "\n")

if __name__ == "__main__":
    test_with_fixed_preprocessing()
