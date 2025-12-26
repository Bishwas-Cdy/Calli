#!/usr/bin/env python3
"""
CORRECT preprocessing: Invert handwritten images to match training data
"""

import torch
import sys
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_handwritten_CORRECT(image_path):
    """
    CORRECT preprocessing for handwritten images:
    1. Convert to grayscale
    2. Resize
    3. INVERT (white bg + black text -> black bg + white text)
    4. Normalize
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
    
    # Step 3: CHECK IF WE NEED TO INVERT
    # If mean > 127, image is light (white bg), needs inversion
    img_array = np.array(img)
    current_mean = img_array.mean()
    
    print(f"Original mean: {current_mean:.2f}")
    
    if current_mean > 127:
        print("  → Image is light (white bg), INVERTING to match training data")
        img = ImageOps.invert(img)
        img_array = np.array(img)
        print(f"  → After inversion: {img_array.mean():.2f}")
    else:
        print("  → Image is already dark (matches training data)")
    
    # Step 4: Convert to tensor and normalize
    img_tensor = torch.from_numpy(img_array.astype(np.float32) / 255.0).float()
    
    mean, std = 0.2677, 0.4220
    img_tensor = (img_tensor - mean) / std
    
    return img_tensor.unsqueeze(0).unsqueeze(0)

def test_with_inversion():
    print("\n" + "="*70)
    print("TESTING WITH IMAGE INVERSION (CORRECT PREPROCESSING)")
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
        
        img_tensor = preprocess_handwritten_CORRECT(img_path).to(device)
        
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            predicted_class = predicted.item() + 1
            confidence_pct = confidence.item() * 100
        
        correct = predicted_class == expected_class
        results.append((label, expected_class, predicted_class, confidence_pct, correct))
        
        if correct:
            print(f"\n✅ CORRECT! Predicted: Class {predicted_class} ({confidence_pct:.2f}%)")
        else:
            print(f"\n❌ WRONG! Predicted: Class {predicted_class} ({confidence_pct:.2f}%)")
            print(f"   Expected: Class {expected_class}")
        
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
    print("FINAL RESULTS")
    print("="*70)
    correct_count = sum(1 for r in results if r[4])
    total = len(results)
    print(f"\n✨ Accuracy: {correct_count}/{total} ({correct_count/total*100:.1f}%)\n")
    for label, expected, predicted, conf, correct in results:
        status = "✅" if correct else "❌"
        print(f"{status} {label}: Expected Class {expected}, Got Class {predicted} ({conf:.1f}%)")
    print("\n" + "="*70 + "\n")

if __name__ == "__main__":
    test_with_inversion()
