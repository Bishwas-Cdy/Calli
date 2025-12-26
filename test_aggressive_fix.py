#!/usr/bin/env python3
"""
Aggressive preprocessing fix using histogram equalization
"""

import torch
import sys
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_aggressive_fix(image_path):
    """
    Aggressive preprocessing that forces image to match training distribution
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
    
    # Step 3: Apply histogram equalization to normalize brightness
    img = ImageOps.equalize(img)
    
    # Step 4: Get current stats
    img_array = np.array(img).astype(np.float32)
    current_mean = img_array.mean()
    current_std = img_array.std()
    
    # Target stats from training data
    target_mean = 65.0
    target_std = 107.0
    
    print(f"Before adjustment: mean={current_mean:.2f}, std={current_std:.2f}")
    
    # Step 5: Match histogram to target distribution
    # Normalize to zero mean, unit variance
    if current_std > 0:
        img_array = (img_array - current_mean) / current_std
        # Scale to target distribution
        img_array = img_array * target_std + target_mean
        # Clip to valid range
        img_array = np.clip(img_array, 0, 255)
    
    print(f"After adjustment: mean={img_array.mean():.2f}, std={img_array.std():.2f}")
    
    # Step 6: Convert to tensor and normalize
    img_tensor = torch.from_numpy(img_array / 255.0).float()
    
    mean_norm, std_norm = 0.2677, 0.4220
    img_tensor = (img_tensor - mean_norm) / std_norm
    
    return img_tensor.unsqueeze(0).unsqueeze(0)

def test_aggressive():
    print("\n" + "="*70)
    print("TESTING WITH AGGRESSIVE HISTOGRAM MATCHING")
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
    
    results = []
    
    for img_path, expected_class, label in test_images:
        if not Path(img_path).exists():
            print(f"⚠️  Skipping {label} - file not found\n")
            continue
        
        print(f"{'='*70}")
        print(f"Testing: {label} (Expected: Class {expected_class})")
        print(f"{'='*70}")
        
        img_tensor = preprocess_aggressive_fix(img_path).to(device)
        
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            predicted_class = predicted.item() + 1
            confidence_pct = confidence.item() * 100
        
        correct = predicted_class == expected_class
        results.append((label, expected_class, predicted_class, confidence_pct, correct))
        
        if correct:
            print(f"✅ CORRECT! Predicted: Class {predicted_class} ({confidence_pct:.2f}%)")
        else:
            print(f"❌ WRONG! Predicted: Class {predicted_class} ({confidence_pct:.2f}%) Expected: Class {expected_class}")
        
        # Show top 5
        top5_prob, top5_idx = torch.topk(probabilities[0], 5)
        print(f"\nTop 5 predictions:")
        for i, (prob, idx) in enumerate(zip(top5_prob, top5_idx), 1):
            class_num = idx.item() + 1
            prob_pct = prob.item() * 100
            marker = "👑" if i == 1 else f" {i}."
            expected_marker = " ← Expected!" if class_num == expected_class else ""
            print(f"{marker} Class {class_num:2d}: {prob_pct:6.2f}%{expected_marker}")
        print()
    
    # Summary
    print("="*70)
    print("SUMMARY")
    print("="*70)
    correct_count = sum(1 for r in results if r[4])
    total = len(results)
    print(f"Correct: {correct_count}/{total} ({correct_count/total*100:.1f}%)")
    for label, expected, predicted, conf, correct in results:
        status = "✅" if correct else "❌"
        print(f"{status} {label}: Expected {expected}, Got {predicted} ({conf:.1f}%)")
    print("="*70 + "\n")

if __name__ == "__main__":
    test_aggressive()
